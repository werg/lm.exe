#!/usr/bin/env python3
"""Stage 8A Wave 3 Numerical Frontier Real-OSS Corpus Miner.

Builds strictly 40 brand-new live-verified real-OSS numerical tasks (30 train / 10 dev)
across 40 brand-new unique permissive pinned-SHA OSS repositories under
`runs/stage8a-numerical-engine1-w3/`:

  1. Track 1 — Static Native Rust Numerical Solvers
     (`stage8a_w3_rust_native_solvers`, 12 tasks: 9 train / 3 dev, `NumericalOptLoopEnv`,
      executable `dst://` = compiled static Rust ELF via `rustc -C target-feature=+crt-static`)
  2. Track 2 — E2E Prompt-to-Execution / Code-as-Reasoning Numerical Solvers
     (`stage8a_w3_e2e_code_as_reasoning`, 14 tasks: 10 train / 4 dev, `NumericalOptLoopEnv`,
      minimal/empty `dst://` entry stub + closed-loop multimodal `ImageChunk` visual refinement,
      across Rust / C++ / C / Go / Python)
  3. Track 3 — Numerical Futamura F2/F3 Specializers & Multi-File `lm.pseudo/free`
     (`stage8a_w3_futamura_f23_and_pseudo`, 14 tasks: 11 train / 3 dev):
       - Subtrack 3A: 8 tasks (6 train / 2 dev, `NumericalOptLoopEnv`, paired AB/BA speedup >= 2.0x)
         Numerical Futamura F2/F3 Optimizing Specializers & Compiler-Generators (Rust/C++/C/Go/Python)
       - Subtrack 3B: 6 tasks (5 train / 1 dev, `FreePseudoSpecEnv` `pseudocode_first_patch`)
         Multi-file executable numerical pseudocode (`scratch://fix.pseudo` first, >= 2 `dst://` files)

HARD SYSTEM & RAM GUARDRAILS (30 GiB shared box):
  - Strictly serialized (`--workers 1`), `OMP_NUM_THREADS=1`, `RAYON_NUM_THREADS=1`,
    `CARGO_BUILD_JOBS=1`, `MAKEFLAGS=-j1`, `GOMAXPROCS=1`.
  - Clone-1-verify-1-delete-1 immediately; peak RSS < 1.2 GiB.
  - All `rustc` tasks are stdlib-only single-file or minimal-module (`main.rs` + optional `mod helper;`).
"""
from __future__ import annotations

import os

# HARD SYSTEM & RAM GUARDRAILS (strictly serialized, low thread/RSS footprint)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["CARGO_BUILD_JOBS"] = "1"
os.environ["MAKEFLAGS"] = "-j1"
os.environ["GOMAXPROCS"] = "1"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

import argparse
import base64
from collections import Counter, defaultdict
from contextlib import contextmanager
import copy
import gc
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import resource
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Iterator
import urllib.parse

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.likelihood_opsd_rl import detect_repetition_loop  # noqa: E402
from tinker_multimodal.multi_env import create_interactive_env  # noqa: E402
from tinker_multimodal.numerical_opt_loop_env import KIND as NUMERICAL_OPT_KIND  # noqa: E402
from tinker_multimodal.transform_cli import (  # noqa: E402
    build_native,
    observe as cli_observe,
)
from tinker_multimodal.transform_script import prepare as script_prepare  # noqa: E402

OUT_DIR = REPO_ROOT / "runs/stage8a-numerical-engine1-w3"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536
LINEAGE = "stage8a_numerical_engine1_w3"

TRACK1_NAME = "stage8a_w3_rust_native_solvers"
TRACK2_NAME = "stage8a_w3_e2e_code_as_reasoning"
TRACK3_NAME = "stage8a_w3_futamura_f23_and_pseudo"

STRICT_PERMISSIVE_LICENSES = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Zlib",
    "MPL-2.0",
    "Unlicense",
    "BSL-1.0",
    "CC0-1.0",
})
BUG_COMMENT_RE = re.compile(
    r"(?://\s*BUG:|#\s*BUG:|/\*\s*BUG\b|\bTODO\s*\(\s*bug\s*\)|\bFIXME\s*\(\s*bug\s*\)|\bINTENTIONAL_BUG\b)",
    re.IGNORECASE,
)
SOURCE_CODE_EXTS = frozenset({
    ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh",
    ".rs", ".go", ".py", ".js", ".mjs", ".cjs", ".ts", ".jl", ".f90", ".f",
})


# =============================================================================
# Core Helpers: RSS, Hashing, License, Defect-Tag Guard, Ephemeral Cloning
# =============================================================================

def rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def b64_bytes(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def b64_text(text: str) -> str:
    return b64_bytes(text.encode("utf-8"))


def slug_id(slug: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-")[:26]


def normalize_repo_url(url: str) -> str:
    s = str(url or "").strip().lower()
    s = re.sub(r"^(?:git\+)?https?://", "", s)
    s = re.sub(r"\.git$", "", s).rstrip("/")
    if s and "/" in s and not s.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
        if re.match(r"^[a-z0-9_.-]+/[a-z0-9_.-]+$", s):
            s = "github.com/" + s
    return s


def has_bug_comment(data: bytes | str) -> bool:
    if isinstance(data, (bytes, bytearray)):
        if b"\x00" in data[:4096]:
            return False
        txt = data.decode("utf-8", errors="ignore")
    else:
        txt = str(data)
    return bool(BUG_COMMENT_RE.search(txt))


def has_rep_loop(text: str) -> bool:
    return bool(detect_repetition_loop(text).get("is_loop"))


@contextmanager
def local_tempdir(out_dir: Path, prefix: str = "s8aw3_") -> Iterator[Path]:
    base = out_dir / "_tmp"
    base.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))
    try:
        yield td
    finally:
        shutil.rmtree(td, ignore_errors=True)


def detect_strict_license_from_text(txt: str) -> str | None:
    low = txt.lower()
    if (
        "gnu general public license" in low
        or "gnu lesser general public license" in low
        or "gnu affero general public license" in low
    ):
        return None
    if "mozilla public license" in low and ("version 2.0" in low or "mpl-2.0" in low):
        return "MPL-2.0"
    if "boost software license" in low and ("version 1.0" in low or "bsl-1.0" in low):
        return "BSL-1.0"
    if (
        "the unlicense" in low
        or "unlicense.org" in low
        or "this is free and unencumbered software released into the public domain" in low
    ):
        return "Unlicense"
    if "creative commons zero" in low or "cc0 1.0" in low:
        return "CC0-1.0"
    if "zlib license" in low or (
        "this software is provided 'as-is'" in low
        and "altered source versions must be plainly marked" in low
    ):
        return "Zlib"
    if "apache license" in low and "version 2.0" in low:
        return "Apache-2.0"
    if "permission to use, copy, modify, and/or distribute this software" in low:
        return "ISC"
    if "permission is hereby granted, free of charge" in low or "mit license" in low:
        return "MIT"
    if "redistribution and use in source and binary forms" in low:
        if "neither the name of" in low:
            return "BSD-3-Clause"
        return "BSD-2-Clause"
    return None


def detect_repo_license(repo_dir: Path) -> tuple[str | None, str]:
    cand: list[Path] = []
    for p in sorted(repo_dir.iterdir()):
        if not p.is_file() or p.is_symlink():
            continue
        ln = p.name.lower()
        if any(ln.startswith(x) for x in ("license", "licence", "copying", "unlicense")):
            cand.append(p)
    for p in sorted(repo_dir.iterdir()):
        if not p.is_file() or p.is_symlink():
            continue
        ln = p.name.lower()
        if ln in ("package.json", "cargo.toml", "pyproject.toml", "readme.md", "readme.txt", "readme"):
            cand.append(p)
    for p in cand:
        txt = p.read_text(encoding="utf-8", errors="replace")[:14000]
        if p.name.lower() == "package.json":
            try:
                pl = str(json.loads(txt).get("license") or "").strip()
                if pl in STRICT_PERMISSIVE_LICENSES:
                    return pl, f"Upstream SPDX License: {pl}\nPackage: {repo_dir.name}\n"
            except Exception:
                pass
        if p.name.lower() == "cargo.toml":
            m = re.search(r'^\s*license\s*=\s*"([^"]+)"', txt, re.MULTILINE)
            if m:
                raw_l = m.group(1)
                for tok in re.split(r"\s+OR\s+|/", raw_l):
                    if tok.strip() in STRICT_PERMISSIVE_LICENSES:
                        return tok.strip(), f"Upstream SPDX License: {tok.strip()}\nCrate: {repo_dir.name}\n"
        lic = detect_strict_license_from_text(txt)
        if lic:
            clean = txt.strip() + "\n"
            if has_bug_comment(clean):
                clean = f"Upstream SPDX License: {lic}\nRepository: {repo_dir.name}\n"
            return lic, clean
    return None, ""


@contextmanager
def clone_ephemeral_repo(
    slug: str,
    *,
    out_dir: Path,
    oss_lang: str = "unknown",
    timeout: int = 90,
) -> Iterator[tuple[Path, dict[str, Any], str]]:
    """Clone ONE shallow permissive OSS repo into a temp dir and IMMEDIATELY delete on exit."""
    url = f"https://github.com/{slug}.git"
    with local_tempdir(out_dir, "clone_") as td:
        repo_dir = td / "repo"
        cmd = ["git", "clone", "--depth=1", "--single-branch", "--no-tags", url, str(repo_dir)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"git clone {slug} failed: {proc.stderr.strip()[:220]}")
        commit = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True, timeout=15
        ).strip()
        lic_spdx, lic_text = detect_repo_license(repo_dir)
        if lic_spdx not in STRICT_PERMISSIVE_LICENSES:
            raise RuntimeError(f"{slug}: non-permissive or undetected license ({lic_spdx})")
        prov = {
            "repo": f"https://github.com/{slug}",
            "slug": slug,
            "revision": commit,
            "license": lic_spdx,
            "oss_language": oss_lang,
        }
        yield repo_dir, prov, lic_text


def _collect_repo_snapshot(
    repo_dir: Path,
    *,
    max_files: int = 85,
    max_file_bytes: int = 160_000,
    max_total_bytes: int = 1_500_000,
) -> dict[str, bytes]:
    """Collect a clean real-OSS file snapshot with zero forbidden comment tags and zero symlinks."""
    out: dict[str, bytes] = {}
    total = 0
    # Prioritize real source code files first so >= 6 source files are always captured
    all_files: list[Path] = []
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink() or ".git" in p.parts:
            continue
        if any(x in p.parts for x in ("node_modules", "__pycache__", ".venv", "dist", "target", "vendor", ".github")):
            continue
        all_files.append(p)
    all_files.sort(key=lambda p: (0 if p.suffix.lower() in SOURCE_CODE_EXTS else 1, p.as_posix()))

    for p in all_files:
        if len(out) >= max_files:
            break
        sz = p.stat().st_size
        if sz == 0 or sz > max_file_bytes or total + sz > max_total_bytes:
            continue
        raw = p.read_bytes()
        if b"\x00" in raw[:2048]:
            continue
        if has_bug_comment(raw):
            continue
        rel = p.relative_to(repo_dir).as_posix()
        out[rel] = raw
        total += sz
    return out


def _summarize_repo_code(snap: dict[str, bytes]) -> list[str]:
    all_code = [p for p in sorted(snap.keys()) if Path(p).suffix.lower() in SOURCE_CODE_EXTS]
    non_test = [p for p in all_code if not p.startswith(("test", "tests/", "doc", "docs/"))]
    return non_test + [p for p in all_code if p not in non_test]


def write_artifact_tar_gz(
    name: str,
    files: dict[str, bytes | str | tuple[bytes | str, int]],
    *,
    out_dir: Path,
) -> tuple[str, str, int]:
    """Write deterministic .tar.gz under `out_dir/artifact_store/` and return `(rel_path, sha256, total_bytes)`."""
    store = out_dir / "artifact_store"
    store.mkdir(parents=True, exist_ok=True)
    tar_path = store / f"{name}.tar.gz"
    total_bytes = 0
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
        for rel in sorted(files.keys()):
            val = files[rel]
            mode = 0o644
            if isinstance(val, tuple):
                raw_v, mode = val
            else:
                raw_v = val
            raw = raw_v.encode("utf-8") if isinstance(raw_v, str) else bytes(raw_v)
            if has_bug_comment(raw):
                raise RuntimeError(f"forbidden comment marker found in {name}:{rel}")
            total_bytes += len(raw)
            ti = tarfile.TarInfo(name=rel.lstrip("/"))
            ti.size = len(raw)
            ti.mode = mode
            ti.mtime = 1700000000
            ti.uid = 0
            ti.gid = 0
            ti.uname = "root"
            ti.gname = "root"
            tf.addfile(ti, io.BytesIO(raw))
    rel_tar = tar_path.relative_to(REPO_ROOT).as_posix()
    return rel_tar, sha256_file(tar_path), total_bytes


def observe_cli_case_live(
    target_files: dict[str, bytes | str],
    target_contract: dict[str, Any],
    *,
    out_dir: Path,
    argv: list[str] | None = None,
    stdin_bytes: bytes = b"",
    world_files: dict[str, bytes | str] | None = None,
    stdout_codec: str | None = None,
    compile_stats_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a target in Bubblewrap via `transform_cli.observe` and return a verified case dict."""
    with local_tempdir(out_dir, "obs_") as root:
        for rel, val in target_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(val, str):
                p.write_text(val, encoding="utf-8")
            else:
                p.write_bytes(val)
        t0 = time.perf_counter()
        if target_contract["language"] in ("python", "javascript", "ruby"):
            cand = script_prepare(root, target_contract)
            bin_bytes = 0
        else:
            cand = build_native(root, target_contract)
            bin_bytes = len(cand) if isinstance(cand, (bytes, bytearray)) else 0
        dt = time.perf_counter() - t0
        if compile_stats_out is not None:
            compile_stats_out["compile_s"] = round(dt, 4)
            compile_stats_out["binary_bytes"] = int(bin_bytes)
        wf_enc: dict[str, str] = {}
        for k, v in (world_files or {}).items():
            raw = v.encode("utf-8") if isinstance(v, str) else bytes(v)
            wf_enc[k] = b64_bytes(raw)
        probe_case: dict[str, Any] = {
            "argv": list(argv or []),
            "stdin": b64_bytes(stdin_bytes),
            "files": wf_enc,
        }
        if stdout_codec:
            probe_case["stdout_codec"] = stdout_codec
        actual, _elapsed = cli_observe(probe_case, cand)
        probe_case["expected"] = actual
        return probe_case


def measure_driver_metrics_live(
    candidate_files: dict[str, str],
    locked_driver: dict[str, str],
    driver_contract: dict[str, Any],
    cases: list[dict[str, Any]],
    *,
    out_dir: Path,
    baseline_src_files: dict[str, str] | None = None,
    baseline_subdir: str | None = None,
    compile_stats_out: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run candidate + locked driver inside Bubblewrap and return parsed JSON metrics per case."""
    with local_tempdir(out_dir, "meas_") as root:
        for rel, content in candidate_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        if baseline_src_files and baseline_subdir:
            bdir = root / baseline_subdir
            for rel, content in baseline_src_files.items():
                p = bdir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
        for rel, content in locked_driver.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        t0 = time.perf_counter()
        if driver_contract["language"] in ("python", "javascript", "ruby"):
            cand = script_prepare(root, driver_contract)
            bin_bytes = 0
        else:
            cand = build_native(root, driver_contract)
            bin_bytes = len(cand) if isinstance(cand, (bytes, bytearray)) else 0
        dt = time.perf_counter() - t0
        if compile_stats_out is not None:
            compile_stats_out["compile_s"] = round(dt, 4)
            compile_stats_out["binary_bytes"] = int(bin_bytes)
        results: list[dict[str, Any]] = []
        for case in cases:
            actual, _el = cli_observe(case, cand)
            if int(actual.get("exit", 1)) != 0:
                err = base64.b64decode(actual.get("stderr", "")).decode("utf-8", errors="replace")
                raise RuntimeError(f"driver live measure nonzero exit={actual.get('exit')}: {err[:400]}")
            out = base64.b64decode(actual.get("stdout", "")).decode("utf-8", errors="replace")
            parsed = None
            for line in reversed(out.splitlines()):
                s = line.strip()
                if s.startswith("{") and s.endswith("}"):
                    try:
                        parsed = json.loads(s)
                        break
                    except Exception:
                        continue
            if not isinstance(parsed, dict):
                raise RuntimeError(f"driver live measure missing JSON stdout: {out[:300]}")
            results.append(parsed)
        return results


# =============================================================================
# 4-Axis Global Zero-Leakage & 0-Forbidden-Comment Auditors (29+ Pools!)
# =============================================================================

def _extract_repo_urls_from_obj(obj: Any) -> set[str]:
    urls: set[str] = set()

    def _walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("repo", "oss_repo", "repo_url", "upstream_repo", "git_url", "source_repo", "slug") and isinstance(v, str) and "/" in v:
                    nu = normalize_repo_url(v)
                    if nu.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
                        urls.add(nu)
                elif isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(x, list):
            for it in x:
                _walk(it)

    _walk(obj)
    return urls


def _row_workspace_hash(row: dict[str, Any]) -> str | None:
    v = row.get("verifier") or {}
    if isinstance(row.get("workspace_tar_sha256"), str) and row["workspace_tar_sha256"]:
        return str(row["workspace_tar_sha256"])
    wtar = v.get("workspace_tar_gz") or row.get("workspace_tar_gz")
    if isinstance(wtar, str) and wtar:
        p = Path(wtar)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if p.is_file():
            return sha256_file(p)
        return sha256_bytes(wtar.encode("utf-8"))
    wfiles = v.get("workspace_files") or row.get("workspace_files")
    if isinstance(wfiles, dict) and wfiles:
        return sha256_bytes(json.dumps(wfiles, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return None


def _row_message_hash(row: dict[str, Any]) -> str | None:
    if isinstance(row.get("messages"), list) and row["messages"]:
        return sha256_bytes(json.dumps(row["messages"], sort_keys=True, ensure_ascii=False).encode("utf-8"))
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return sha256_bytes(prompt.strip().encode("utf-8"))
    return None


def load_global_leakage_index(exclude_self_dir: Path) -> dict[str, dict[str, set[str]]]:
    """Stream-scan ALL stage6/7/8a/curriculum corpora, ALL runs/*/dev*.jsonl, ALL runs/eval-*, and prior panels."""
    self_res = exclude_self_dir.resolve()
    pool_files: dict[str, list[Path]] = defaultdict(list)

    for sdir_name in (
        "stage6-unified-clean",
        "stage7-stretch-v1",
        "stage7-weakness-reposcale-v1",
        "stage7-unified-clean",
        "stage8a-numerical-engine1",
        "stage8a-numerical-engine1-w2",
        "curriculum-v17",
    ):
        sdir = REPO_ROOT / "runs" / sdir_name
        if sdir.is_dir() and sdir.resolve() != self_res:
            pool_files[sdir_name].extend(sorted(sdir.glob("*.jsonl")))

    for p in sorted((REPO_ROOT / "runs").glob("*/dev*.jsonl")):
        if p.parent.resolve() != self_res:
            pool_files["all_runs_dev_jsonls"].append(p)

    for d in sorted((REPO_ROOT / "runs").glob("eval-*")):
        if d.is_dir() and d.resolve() != self_res:
            for p in sorted(d.rglob("*.jsonl")):
                pool_files["all_runs_eval_panels"].append(p)

    for single in (
        REPO_ROOT / "runs/alien-lang-bench-v1/benchmark.jsonl",
        REPO_ROOT / "runs/wave31-prolog-forth-ocaml-erlang/eval.jsonl",
    ):
        if single.is_file():
            pool_files[single.parent.name].append(single)

    for pat in (
        "frontier-*", "stage6-*", "stage7-*", "stage8a-*", "stage8b-*",
        "real-polyglot-bench-v2", "wave48*", "wave54*", "wave55*",
    ):
        for d in sorted((REPO_ROOT / "runs").glob(pat)):
            if d.is_dir() and d.resolve() != self_res and d.name not in pool_files:
                for p in sorted(d.glob("*.jsonl")):
                    pool_files[d.name].append(p)

    mp = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
    if mp.is_file():
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        for pools_d in manifest.get("specialists", {}).values():
            for items in pools_d.values():
                for it in items:
                    p = REPO_ROOT / it["path"]
                    if p.is_file():
                        pool_files["specialist_inputs"].append(p)

    index: dict[str, dict[str, set[str]]] = {}
    eval_b = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
    try:
        spec = importlib.util.spec_from_file_location("eval_s5_s8aw3audit", REPO_ROOT / "tools/eval-stage5-operators.py")
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            eval_tasks = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize", "stage8a_numerical"])[0]
            for t in eval_tasks:
                for k in ("id", "task_id", "_eval_id"):
                    if t.get(k):
                        eval_b["ids"].add(str(t[k]))
                eval_b["repo_urls"].update(_extract_repo_urls_from_obj(t))
                if (wh := _row_workspace_hash(t)):
                    eval_b["workspace_hashes"].add(wh)
                if (mh := _row_message_hash(t)):
                    eval_b["message_hashes"].add(mh)
    except Exception:
        pass
    for rname in (
        "stage6-unified-clean",
        "stage7-stretch-v1",
        "stage7-weakness-reposcale-v1",
        "stage7-unified-clean",
        "stage8a-numerical-engine1",
        "stage8a-numerical-engine1-w2",
    ):
        rep_p = REPO_ROOT / "runs" / rname / "report.json"
        if rep_p.is_file():
            try:
                eval_b["repo_urls"].update(_extract_repo_urls_from_obj(json.loads(rep_p.read_text(encoding="utf-8"))))
            except Exception:
                pass
    index["eval_stage5_and_prior_reports"] = eval_b

    seen_files: set[Path] = set()
    for pname, jfiles in sorted(pool_files.items()):
        bucket = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
        for jf in sorted(set(jfiles)):
            if not jf.is_file() or jf in seen_files:
                continue
            seen_files.add(jf)
            try:
                if jf.stat().st_size > 750_000_000:
                    continue
                with jf.open(encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        try:
                            r = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(r, dict):
                            continue
                        for k in ("id", "task_id", "_eval_id", "parent_task_id"):
                            if r.get(k):
                                bucket["ids"].add(str(r[k]))
                        bucket["repo_urls"].update(_extract_repo_urls_from_obj(r))
                        if (wh := _row_workspace_hash(r)):
                            bucket["workspace_hashes"].add(wh)
                        if (mh := _row_message_hash(r)):
                            bucket["message_hashes"].add(mh)
            except Exception:
                continue
        index[pname] = bucket
    return index


def audit_global_zero_leakage(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    *,
    global_index: dict[str, dict[str, set[str]]],
) -> dict[str, Any]:
    def _collect(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        out = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
        for r in rows:
            for k in ("id", "task_id"):
                if r.get(k):
                    out["ids"].add(str(r[k]))
            out["repo_urls"].update(_extract_repo_urls_from_obj(r))
            if (wh := _row_workspace_hash(r)):
                out["workspace_hashes"].add(wh)
            if (mh := _row_message_hash(r)):
                out["message_hashes"].add(mh)
        return out

    tr_i = _collect(train_rows)
    dv_i = _collect(dev_rows)
    tc_i = _collect(teacher_rows)
    all_new = {k: tr_i[k] | dv_i[k] | tc_i[k] for k in ("ids", "repo_urls", "workspace_hashes", "message_hashes")}

    td_ov = {
        "id_overlap": sorted(tr_i["ids"] & dv_i["ids"]),
        "repo_url_overlap": sorted(tr_i["repo_urls"] & dv_i["repo_urls"]),
        "workspace_hash_overlap": sorted(tr_i["workspace_hashes"] & dv_i["workspace_hashes"]),
        "message_hash_overlap": sorted(tr_i["message_hashes"] & dv_i["message_hashes"]),
    }
    global_union = {k: set() for k in ("ids", "repo_urls", "workspace_hashes", "message_hashes")}
    for bucket in global_index.values():
        for k in global_union:
            global_union[k].update(bucket[k])

    gl_ov = {k: sorted(all_new[k] & global_union[k]) for k in global_union}
    # Ensure teacher never leaks dev tasks
    dev_in_teacher = sorted(tc_i["ids"] & dv_i["ids"])
    passed = (
        all(len(v) == 0 for v in td_ov.values())
        and all(len(v) == 0 for v in gl_ov.values())
        and len(dev_in_teacher) == 0
    )
    return {
        "passed": passed,
        "train_repos_count": len(tr_i["repo_urls"]),
        "dev_repos_count": len(dv_i["repo_urls"]),
        "dev_in_teacher_count": len(dev_in_teacher),
        "train_dev_overlaps": {k: len(v) for k, v in td_ov.items()},
        "train_dev_overlap_examples": {k: v[:5] for k, v in td_ov.items()},
        "global_checked_unique": {k: len(v) for k, v in global_union.items()},
        "global_overlaps": {k: len(v) for k, v in gl_ov.items()},
        "global_overlap_examples": {k: v[:5] for k, v in gl_ov.items()},
        "pools_checked": len(global_index),
    }


def audit_zero_bug_comments(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    matches: list[str] = []
    for split, rows in (("train", train_rows), ("dev", dev_rows), ("teacher", teacher_rows)):
        for r in rows:
            tid = r.get("id", "?")
            if isinstance(r.get("prompt"), str) and has_bug_comment(r["prompt"]):
                matches.append(f"{split}:{tid}:prompt")
            v = r.get("verifier") or {}
            if has_bug_comment(json.dumps(v, ensure_ascii=False)):
                matches.append(f"{split}:{tid}:verifier")
            if isinstance(r.get("messages"), list):
                for mi, m in enumerate(r["messages"]):
                    if has_bug_comment(json.dumps(m, ensure_ascii=False)):
                        matches.append(f"{split}:{tid}:msg[{mi}]")
    store_dir = out_dir / "artifact_store"
    archives_checked = 0
    files_checked = 0
    if store_dir.is_dir():
        for tf_path in sorted(store_dir.glob("*.tar.gz")):
            archives_checked += 1
            with tarfile.open(tf_path, "r:gz") as tf:
                for m in tf.getmembers():
                    if not m.isfile() or m.size > 6 * 1024 * 1024:
                        continue
                    files_checked += 1
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    if has_bug_comment(f.read()):
                        matches.append(f"tar:{tf_path.name}:{m.name}")
    return {
        "passed": len(matches) == 0,
        "archives_checked": archives_checked,
        "files_checked": files_checked,
        "bug_comment_matches": len(matches),
        "examples": matches[:20],
    }


# =============================================================================
# GitHub Pure-Numerical Candidate Discovery (Rust/C++/C/Go/Python)
# =============================================================================

def load_or_discover_pools(out_dir: Path, excluded_repos: set[str]) -> dict[str, list[dict[str, Any]]]:
    cache_p = out_dir / "_discovery/numerical_pools_w3.json"
    if cache_p.is_file():
        raw = json.loads(cache_p.read_text(encoding="utf-8"))
        return {
            k: [x for x in v if normalize_repo_url(x["slug"]) not in excluded_repos]
            for k, v in raw.items()
        }
    queries = {
        "t1_rust_cpp_c": [
            "topic:numerical-computing language:rust size:15..4000 stars:>8",
            "topic:scientific-computing language:rust size:15..4000 stars:>10",
            "topic:linear-algebra language:rust size:15..4000 stars:>10",
            "topic:signal-processing language:rust size:15..4000 stars:>10",
            "topic:physics-engine language:rust size:15..4000 stars:>20",
            "topic:linear-algebra language:cpp size:15..4000 stars:>15",
            "topic:numerical-methods language:c size:15..4000 stars:>10",
            "topic:finite-element-method language:cpp size:15..4000 stars:>10",
        ],
        "t2_e2e_physics_num": [
            "topic:differential-equations language:rust size:15..4000 stars:>5",
            "topic:differential-equations language:cpp size:15..4000 stars:>10",
            "topic:fluid-simulation language:cpp size:15..4000 stars:>15",
            "topic:kalman-filter size:15..4000 stars:>15",
            "topic:numerical-analysis language:python size:15..4000 stars:>15",
            "topic:simulation language:rust size:15..4000 stars:>20",
            "topic:interpolation size:15..4000 stars:>10",
            "topic:control-theory size:15..4000 stars:>15",
        ],
        "t3_f23_pseudo": [
            "topic:audio-dsp language:rust size:15..4000 stars:>15",
            "topic:audio-dsp language:cpp size:15..4000 stars:>20",
            "topic:automatic-differentiation size:15..4000 stars:>10",
            "topic:fft language:c size:15..4000 stars:>10",
            "topic:numerical-methods language:go size:15..4000 stars:>5",
            "topic:scientific-computing language:go size:15..4000 stars:>10",
            "topic:optimization language:cpp size:15..4000 stars:>20",
            "topic:sparse-matrix size:15..4000 stars:>5",
        ],
    }
    allowed_langs = {"Rust", "C++", "C", "Go", "Python"}
    pools: dict[str, list[dict[str, Any]]] = {}
    q_count = 0
    for grp, qlist in queries.items():
        grp_items: list[dict[str, Any]] = []
        seen: set[str] = set()
        for q in qlist:
            q_count += 1
            if q_count > 1 and q_count % 20 == 0:
                time.sleep(3.0)
            url = "search/repositories?" + urllib.parse.urlencode({
                "q": q, "sort": "stars", "order": "desc", "per_page": "40", "page": "1",
            })
            try:
                out = subprocess.check_output(["gh", "api", url], text=True, timeout=30)
                for it in json.loads(out).get("items", []):
                    lic = (it.get("license") or {}).get("spdx_id") or ""
                    slug = it.get("full_name") or ""
                    lang = it.get("language") or ""
                    if lic not in STRICT_PERMISSIVE_LICENSES or it.get("fork") or it.get("archived"):
                        continue
                    if lang not in allowed_langs:
                        continue
                    nu = normalize_repo_url(slug)
                    if nu in excluded_repos or nu in seen:
                        continue
                    seen.add(nu)
                    grp_items.append({
                        "slug": slug,
                        "license": lic,
                        "stars": it.get("stargazers_count", 0),
                        "size_kb": it.get("size", 0),
                        "language": lang,
                        "desc": (it.get("description") or "")[:120],
                    })
            except Exception as exc:
                print(f"  [DISCOVER WARN] query `{q}` failed: {str(exc)[:120]}", flush=True)
                continue
        by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in grp_items:
            by_lang[it["language"]].append(it)
        for lg in by_lang:
            by_lang[lg].sort(key=lambda x: (-x["stars"], x["slug"]))
        lang_order = ["Rust", "C++", "C", "Go", "Python"]
        interleaved: list[dict[str, Any]] = []
        max_len = max((len(v) for v in by_lang.values()), default=0)
        for i in range(max_len):
            for lg in lang_order:
                if i < len(by_lang[lg]):
                    interleaved.append(by_lang[lg][i])
        pools[grp] = interleaved
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(pools, indent=2), encoding="utf-8")
    return pools


def _pick_candidates(
    pool_list: list[dict[str, Any]],
    used_repos: set[str],
    *,
    allowed_oss_langs: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Return ordered list of `(slug, oss_lang)` unused pure-numerical OSS repos."""
    skip_words = (
        "awesome-", "interview", "cheatsheet", "discord", "email", "blog",
        "resume", "website", "dotfiles", "tutorial", "course", "book", "slides",
    )
    out: list[tuple[str, str]] = []
    seen_local: set[str] = set()
    for it in pool_list:
        slug = it["slug"]
        lang = str(it.get("language") or "unknown")
        if allowed_oss_langs is not None and lang not in allowed_oss_langs:
            continue
        low = (slug + " " + it.get("desc", "")).lower()
        if any(w in low for w in skip_words):
            continue
        nu = normalize_repo_url(slug)
        if nu in used_repos or nu in seen_local:
            continue
        seen_local.add(nu)
        out.append((slug, lang))
    return out


# =============================================================================
# Live Verification Runner via `create_interactive_env(...)`
# =============================================================================

def format_compact_tool_call(name: str, arguments: Any) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n</tool_call>"


def format_write_files(files: dict[str, str], preamble: str = "") -> str:
    blocks = []
    if preamble.strip():
        blocks.append(preamble.strip())
    for path, content in files.items():
        blocks.append(f'<write_file path="{path}">\n{content}\n</write_file>')
    return "\n\n".join(blocks)


def _clean_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in msgs:
        cm = copy.deepcopy(m)
        if cm.get("role") == "tool":
            c = cm.get("content")
            if isinstance(c, list) and all(isinstance(p, dict) and p.get("type") in ("image_path", "text") for p in c):
                pass
            elif not isinstance(c, str):
                cm["content"] = json.dumps(c, ensure_ascii=False)
        out.append(cm)
    return out


def _assistant_has_loop(msgs: list[dict[str, Any]]) -> bool:
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        c = m.get("content")
        texts: list[str] = []
        if isinstance(c, str):
            texts.append(c)
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict):
                    if p.get("thinking"):
                        texts.append(str(p["thinking"]))
                    if p.get("text"):
                        texts.append(str(p["text"]))
        for t in texts:
            if t and has_rep_loop(t):
                return True
    return False


def run_interactive_live_episode(
    row: dict[str, Any],
    plan_steps: list[dict[str, Any]],
    *,
    out_dir: Path,
    repo_store: Path,
    expect_pass: bool,
    persist_diag_dir: Path | None = None,
    max_turns: int = 20,
) -> dict[str, Any]:
    """Run an episode live through the canonical `create_interactive_env(row, ...)` dispatcher."""
    with local_tempdir(out_dir, "live_env_") as tmp_adir:
        adir = persist_diag_dir if persist_diag_dir is not None else tmp_adir
        adir.mkdir(parents=True, exist_ok=True)
        env = create_interactive_env(
            row,
            artifact_dir=adir,
            max_turns=max_turns,
            obs_role="tool",
            repo_store=repo_store,
        )
        try:
            if hasattr(env, "__enter__"):
                env.__enter__()
            if not getattr(env, "messages", None):
                env.reset()

            final_res = None
            diag_images: list[str] = []
            public_test_scores: list[float] = []
            public_test_rewards: list[dict[str, Any]] = []

            for idx, step_spec in enumerate(plan_steps, 1):
                thinking = str(step_spec.get("thinking") or "").strip() or None
                if "submit" in step_spec:
                    res = env.step(str(step_spec["submit"]), thinking=thinking)
                    final_res = res
                    break
                elif "write_files" in step_spec:
                    wf = format_write_files(step_spec["write_files"], str(step_spec.get("preamble") or ""))
                    res = env.step(wf, thinking=thinking)
                    tr = getattr(res, "tool_result", None) or {}
                    if not tr.get("ok") and not step_spec.get("allow_fail"):
                        raise RuntimeError(f"{row['id']}: step {idx} <write_file> failed: {json.dumps(tr)[:400]}")
                else:
                    tname = str(step_spec["tool"])
                    targs = step_spec.get("args") or {}
                    tc = format_compact_tool_call(tname, targs)
                    res = env.step(tc, thinking=thinking)
                    tr = getattr(res, "tool_result", None) or {}
                    if tname == "repo.run_test":
                        if tr.get("diagnostic_image_path"):
                            diag_images.append(str(tr["diagnostic_image_path"]))
                        if isinstance(tr.get("score"), (int, float)):
                            public_test_scores.append(float(tr["score"]))
                        if isinstance(tr.get("numeric_reward"), dict):
                            public_test_rewards.append(dict(tr["numeric_reward"]))
                    elif not tr.get("ok") and not step_spec.get("allow_fail"):
                        raise RuntimeError(f"{row['id']}: step {idx} tool `{tname}` failed: {json.dumps(tr)[:400]}")
                if getattr(res, "done", False):
                    final_res = res
                    break

            if final_res is None:
                raise RuntimeError(f"{row['id']}: plan finished without episode completion")

            passed = bool(getattr(final_res, "passed", False))
            score = float(getattr(final_res, "reward", 0.0))
            metrics = dict(getattr(final_res, "metrics", None) or {})
            if expect_pass and not passed:
                raise RuntimeError(f"{row['id']}: gold FAILED live verification: score={score} metrics={json.dumps(metrics)[:500]}")
            if not expect_pass and passed:
                raise RuntimeError(f"{row['id']}: negative control UNEXPECTEDLY PASSED: score={score} metrics={json.dumps(metrics)[:500]}")

            raw_segs = list(getattr(env, "handover_segments", None) or [])
            if getattr(env, "messages", None):
                raw_segs.append(list(env.messages))
            segments = [_clean_messages(seg) for seg in raw_segs if seg]
            loops = sum(1 for seg in segments if _assistant_has_loop(seg))
            image_parts = 0
            for seg in segments:
                for m in seg:
                    c = m.get("content")
                    if isinstance(c, list):
                        image_parts += sum(1 for p in c if isinstance(p, dict) and p.get("type") == "image_path")

            telemetry = {
                "total_turns": int(getattr(env, "turn", len(plan_steps))),
                "final_score": round(score, 5),
                "passed": passed,
                "reason": metrics.get("reason"),
                "numeric_reward": metrics.get("numeric_reward"),
                "numeric_metrics": metrics.get("numeric_metrics"),
                "public_test_scores": [round(s, 4) for s in public_test_scores],
                "public_test_rewards": public_test_rewards,
                "diagnostic_images": diag_images,
                "multimodal_image_parts": image_parts,
                "scratch_pseudo_before_dst": metrics.get("scratch_pseudo_before_dst"),
                "patch_delta_passed": (metrics.get("patch_delta_audit") or {}).get("passed")
                if isinstance(metrics.get("patch_delta_audit"), dict) else None,
            }
            return {
                "passed": passed,
                "score": score,
                "loops": loops,
                "segments": segments,
                "telemetry": telemetry,
            }
        finally:
            if hasattr(env, "__exit__"):
                try:
                    env.__exit__(None, None, None)
                except Exception:
                    pass
            elif hasattr(env, "close"):
                try:
                    env.close()
                except Exception:
                    pass


# =============================================================================
# Shared Contract Helpers (Static Rust, C++, C, Go, Python)
# =============================================================================

def _contract_rust(entry: str = "main.rs") -> dict[str, Any]:
    return {
        "language": "rust",
        "entry": entry,
        "build_cmd": [
            "/usr/bin/rustc",
            "-O",
            "-C",
            "target-feature=+crt-static",
            "-C",
            "relocation-model=static",
            "-C",
            "strip=symbols",
            entry,
            "-o",
            "/out/program",
        ],
        "run_interface": {"kind": "cli", "exports": []},
    }


def _contract_py(entry: str) -> dict[str, Any]:
    return {"language": "python", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}


def _contract_c(entry: str, extra_srcs: list[str] | None = None) -> dict[str, Any]:
    srcs = [entry, *(extra_srcs or [])]
    return {
        "language": "c",
        "entry": entry,
        "build_cmd": ["/usr/bin/cc", "-O2", "-static", *srcs, "-o", "/out/program", "-lm"],
        "run_interface": {"kind": "cli", "exports": []},
    }


def _contract_cpp(entry: str, extra_srcs: list[str] | None = None) -> dict[str, Any]:
    srcs = [entry, *(extra_srcs or [])]
    return {
        "language": "cpp",
        "entry": entry,
        "build_cmd": ["/usr/bin/c++", "-O2", "-std=c++17", "-static", *srcs, "-o", "/out/program", "-lm"],
        "run_interface": {"kind": "cli", "exports": []},
    }


def _contract_go(entry: str = "main.go") -> dict[str, Any]:
    return {
        "language": "go",
        "entry": entry,
        "build_cmd": ["/tool/go/bin/go", "build", "-p", "1", "-o", "/out/program", "."],
        "run_interface": {"kind": "cli", "exports": []},
    }


def _make_text_case(stdin_str: str, expected_preview: dict[str, Any]) -> dict[str, Any]:
    return {
        "argv": [],
        "stdin": b64_text(stdin_str),
        "files": {},
        "expected": {"exit": 0, "stdout": b64_text(json.dumps(expected_preview)), "stderr": ""},
    }


def _make_json_case(payload: dict[str, Any], expected_preview: dict[str, Any]) -> dict[str, Any]:
    return _make_text_case(json.dumps(payload, separators=(",", ":")), expected_preview)


def _csr_to_stdin(mode: int, n: int, rows: list[list[tuple[int, float]]], b: list[float], tol: float = 1e-6, max_iters: int = 700) -> str:
    rp = [0]
    ci: list[int] = []
    vs: list[float] = []
    for r in rows:
        for c, v in sorted(r):
            ci.append(c)
            vs.append(v)
        rp.append(len(ci))
    parts = [f"{mode} {n} {len(ci)} {tol:.1e} {max_iters}"]
    parts.append(" ".join(str(x) for x in rp))
    parts.append(" ".join(f"{c} {v:.12g}" for c, v in zip(ci, vs)))
    parts.append(" ".join(f"{x:.12g}" for x in b))
    return "\n".join(parts) + "\n"


def _build_aniso_2d_csr(nx: int, ny: int, ax: float, ay: float, shift: float = 0.02) -> tuple[list[list[tuple[int, float]]], list[float]]:
    n = nx * ny
    rows: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    b = [0.0] * n
    for j in range(ny):
        for i in range(nx):
            idx = j * nx + i
            diag = 2.0 * ax + 2.0 * ay + shift
            rows[idx].append((idx, diag))
            if i > 0:
                rows[idx].append((idx - 1, -ax))
            if i + 1 < nx:
                rows[idx].append((idx + 1, -ax))
            if j > 0:
                rows[idx].append((idx - nx, -ay))
            if j + 1 < ny:
                rows[idx].append((idx + nx, -ay))
            x = (i + 1) / (nx + 1)
            y = (j + 1) / (ny + 1)
            b[idx] = math.sin(math.pi * x) * math.sin(2.0 * math.pi * y) + 0.35 * math.cos(3.0 * math.pi * x)
    return rows, b


def _build_banded7_spd_csr(n: int, c1: float, c2: float, c3: float) -> tuple[list[list[tuple[int, float]]], list[float]]:
    rows: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    b = [math.sin(0.11 * (i + 1)) + 0.25 * math.cos(0.37 * i) for i in range(n)]
    for i in range(n):
        diag = 2.0 * (abs(c1) + abs(c2) + abs(c3)) + 0.015 + 0.002 * (i % 7)
        rows[i].append((i, diag))
        for off, val in ((1, -c1), (2, -c2), (3, -c3)):
            if i - off >= 0:
                rows[i].append((i - off, val))
            if i + off < n:
                rows[i].append((i + off, val))
    return rows, b


def _build_advdiff_2d_csr(nx: int, ny: int, nu: float, vx: float, vy: float) -> tuple[list[list[tuple[int, float]]], list[float]]:
    n = nx * ny
    h = 1.0 / (nx + 1)
    rows: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    b = [0.0] * n
    for j in range(ny):
        for i in range(nx):
            idx = j * nx + i
            d = 4.0 * nu / (h * h) + (abs(vx) + abs(vy)) / h + 1.0
            rows[idx].append((idx, d))
            if i > 0:
                rows[idx].append((idx - 1, -nu / (h * h) - (vx / h if vx > 0 else 0.0)))
            if i + 1 < nx:
                rows[idx].append((idx + 1, -nu / (h * h) + (vx / h if vx < 0 else 0.0)))
            if j > 0:
                rows[idx].append((idx - nx, -nu / (h * h) - (vy / h if vy > 0 else 0.0)))
            if j + 1 < ny:
                rows[idx].append((idx + nx, -nu / (h * h) + (vy / h if vy < 0 else 0.0)))
            b[idx] = 1.0 + 0.5 * math.sin(0.2 * (i + 1) + 0.3 * (j + 1))
    return rows, b


def _build_block2x2_csr(nb: int, alpha: float, beta: float, gamma: float) -> tuple[list[list[tuple[int, float]]], list[float]]:
    n = 2 * nb
    rows: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    b = [0.0] * n
    for k in range(nb):
        i0, i1 = 2 * k, 2 * k + 1
        rows[i0].append((i0, 2.0 * alpha + 0.15))
        rows[i0].append((i1, gamma))
        rows[i1].append((i0, -0.4 * gamma))
        rows[i1].append((i1, 2.0 * beta + 0.25))
        if k > 0:
            rows[i0].append((i0 - 2, -alpha))
            rows[i1].append((i1 - 2, -beta))
        if k + 1 < nb:
            rows[i0].append((i0 + 2, -alpha))
            rows[i1].append((i1 + 2, -beta))
        b[i0] = math.sin(0.15 * (k + 1))
        b[i1] = math.cos(0.21 * (k + 1))
    return rows, b


# =============================================================================
# TRACK 1 — Static Native Rust Numerical Solvers (12 tasks: 9 train / 3 dev)
# =============================================================================

_RUST_KRYLOV_DRIVER = r"""#[path = "main.rs"]
#[allow(dead_code)]
mod candidate;

use std::io::{self, Read};

fn spmv(n: usize, rp: &[usize], ci: &[usize], vs: &[f64], x: &[f64], y: &mut [f64]) {
    for i in 0..n {
        let mut s = 0.0;
        for p in rp[i]..rp[i + 1] {
            s += vs[p] * x[ci[p]];
        }
        y[i] = s;
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(u, v)| u * v).sum()
}

fn norm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn all_finite(a: &[f64]) -> bool {
    a.iter().all(|v| v.is_finite())
}

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let mode: usize = it.next().unwrap().parse().unwrap();
    let n: usize = it.next().unwrap().parse().unwrap();
    let nnz: usize = it.next().unwrap().parse().unwrap();
    let tol: f64 = it.next().unwrap().parse().unwrap();
    let max_iters: usize = it.next().unwrap().parse().unwrap();
    let mut rp = Vec::with_capacity(n + 1);
    for _ in 0..=n {
        rp.push(it.next().unwrap().parse::<usize>().unwrap());
    }
    let mut ci = Vec::with_capacity(nnz);
    let mut vs = Vec::with_capacity(nnz);
    for _ in 0..nnz {
        ci.push(it.next().unwrap().parse::<usize>().unwrap());
        vs.push(it.next().unwrap().parse::<f64>().unwrap());
    }
    let mut b = Vec::with_capacity(n);
    for _ in 0..n {
        b.push(it.next().unwrap().parse::<f64>().unwrap());
    }
    let bn = norm2(&b).max(1e-30);
    let mut x = candidate::warm_start(n, &rp, &ci, &vs, &b);
    if x.len() != n || !all_finite(&x) {
        x = vec![0.0; n];
    }
    let mut ax = vec![0.0; n];
    spmv(n, &rp, &ci, &vs, &x, &mut ax);
    let mut r: Vec<f64> = (0..n).map(|i| b[i] - ax[i]).collect();
    let mut curve: Vec<f64> = vec![norm2(&r) / bn];
    let mut iters: usize = 0;

    if curve[0] <= tol {
        iters = 1;
    } else if mode == 0 {
        // Preconditioned Conjugate Gradient (SPD)
        let mut z = candidate::apply_precond(n, &rp, &ci, &vs, &r);
        if z.len() == n && all_finite(&z) {
            let mut p = z.clone();
            let mut rz = dot(&r, &z);
            let mut ap = vec![0.0; n];
            for k in 1..=max_iters {
                iters = k;
                spmv(n, &rp, &ci, &vs, &p, &mut ap);
                let pap = dot(&p, &ap);
                if !pap.is_finite() || pap.abs() < 1e-30 {
                    break;
                }
                let alpha = rz / pap;
                for i in 0..n {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                }
                let rel = norm2(&r) / bn;
                if curve.len() < 120 {
                    curve.push(rel);
                }
                if rel <= tol {
                    break;
                }
                z = candidate::apply_precond(n, &rp, &ci, &vs, &r);
                if z.len() != n || !all_finite(&z) {
                    break;
                }
                let rz_new = dot(&r, &z);
                if !rz_new.is_finite() || rz.abs() < 1e-30 {
                    break;
                }
                let beta = rz_new / rz;
                for i in 0..n {
                    p[i] = z[i] + beta * p[i];
                }
                rz = rz_new;
            }
        } else {
            iters = max_iters;
        }
    } else if mode == 1 {
        // Right-Preconditioned Restarted GMRES(25)
        let m = 25usize;
        let mut w = vec![0.0; n];
        'outer: while iters < max_iters {
            let beta = norm2(&r);
            if beta / bn <= tol {
                break;
            }
            let mut v: Vec<Vec<f64>> = vec![vec![0.0; n]; m + 1];
            let mut z_basis: Vec<Vec<f64>> = vec![vec![0.0; n]; m];
            for i in 0..n {
                v[0][i] = r[i] / beta;
            }
            let mut h = vec![vec![0.0; m]; m + 1];
            let mut cs = vec![0.0; m];
            let mut sn = vec![0.0; m];
            let mut g = vec![0.0; m + 1];
            g[0] = beta;
            let mut j_done = 0usize;
            for j in 0..m {
                if iters >= max_iters {
                    break;
                }
                iters += 1;
                let zj = candidate::apply_precond(n, &rp, &ci, &vs, &v[j]);
                if zj.len() != n || !all_finite(&zj) {
                    iters = max_iters;
                    break 'outer;
                }
                z_basis[j] = zj;
                spmv(n, &rp, &ci, &vs, &z_basis[j], &mut w);
                for i in 0..=j {
                    let hij = dot(&w, &v[i]);
                    h[i][j] = hij;
                    for k in 0..n {
                        w[k] -= hij * v[i][k];
                    }
                }
                let hnext = norm2(&w);
                h[j + 1][j] = hnext;
                if hnext > 1e-14 {
                    for k in 0..n {
                        v[j + 1][k] = w[k] / hnext;
                    }
                }
                for i in 0..j {
                    let tmp = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
                    h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
                    h[i][j] = tmp;
                }
                let denom = (h[j][j] * h[j][j] + h[j + 1][j] * h[j + 1][j]).sqrt().max(1e-30);
                cs[j] = h[j][j] / denom;
                sn[j] = h[j + 1][j] / denom;
                h[j][j] = cs[j] * h[j][j] + sn[j] * h[j + 1][j];
                h[j + 1][j] = 0.0;
                g[j + 1] = -sn[j] * g[j];
                g[j] = cs[j] * g[j];
                j_done = j + 1;
                let rel = g[j + 1].abs() / bn;
                if curve.len() < 120 {
                    curve.push(rel);
                }
                if rel <= tol {
                    break;
                }
            }
            let mut y = vec![0.0; j_done];
            for i in (0..j_done).rev() {
                let mut s = g[i];
                for k in (i + 1)..j_done {
                    s -= h[i][k] * y[k];
                }
                y[i] = if h[i][i].abs() > 1e-30 { s / h[i][i] } else { 0.0 };
            }
            for j in 0..j_done {
                for k in 0..n {
                    x[k] += y[j] * z_basis[j][k];
                }
            }
            spmv(n, &rp, &ci, &vs, &x, &mut ax);
            for i in 0..n {
                r[i] = b[i] - ax[i];
            }
            if norm2(&r) / bn <= tol {
                break;
            }
        }
    } else {
        // Right-Preconditioned BiCGSTAB
        let r0 = r.clone();
        let mut p = vec![0.0; n];
        let mut v = vec![0.0; n];
        let mut s = vec![0.0; n];
        let mut t = vec![0.0; n];
        let mut rho_old = 1.0;
        let mut alpha = 1.0;
        let mut omega = 1.0;
        for k in 1..=max_iters {
            iters = k;
            let rho = dot(&r0, &r);
            if !rho.is_finite() || rho.abs() < 1e-30 {
                break;
            }
            if k == 1 {
                p.copy_from_slice(&r);
            } else {
                let beta = (rho / rho_old) * (alpha / omega);
                for i in 0..n {
                    p[i] = r[i] + beta * (p[i] - omega * v[i]);
                }
            }
            let y = candidate::apply_precond(n, &rp, &ci, &vs, &p);
            if y.len() != n || !all_finite(&y) {
                iters = max_iters;
                break;
            }
            spmv(n, &rp, &ci, &vs, &y, &mut v);
            let r0v = dot(&r0, &v);
            if !r0v.is_finite() || r0v.abs() < 1e-30 {
                break;
            }
            alpha = rho / r0v;
            for i in 0..n {
                s[i] = r[i] - alpha * v[i];
            }
            let rel_s = norm2(&s) / bn;
            if rel_s <= tol {
                for i in 0..n {
                    x[i] += alpha * y[i];
                }
                if curve.len() < 120 {
                    curve.push(rel_s);
                }
                break;
            }
            let z = candidate::apply_precond(n, &rp, &ci, &vs, &s);
            if z.len() != n || !all_finite(&z) {
                iters = max_iters;
                break;
            }
            spmv(n, &rp, &ci, &vs, &z, &mut t);
            let tt = dot(&t, &t);
            if !tt.is_finite() || tt < 1e-30 {
                break;
            }
            omega = dot(&t, &s) / tt;
            for i in 0..n {
                x[i] += alpha * y[i] + omega * z[i];
                r[i] = s[i] - omega * t[i];
            }
            let rel = norm2(&r) / bn;
            if curve.len() < 120 {
                curve.push(rel);
            }
            if rel <= tol || omega.abs() < 1e-30 {
                break;
            }
            rho_old = rho;
        }
    }

    spmv(n, &rp, &ci, &vs, &x, &mut ax);
    let true_res = norm2(&(0..n).map(|i| b[i] - ax[i]).collect::<Vec<_>>()) / bn;
    if curve.len() < 2 {
        curve.push(true_res);
    }
    print!("{{\"rel_residual\": {:.12e}, \"iters\": {}, \"residual_curve\": [", true_res, iters);
    for (i, c) in curve.iter().enumerate() {
        print!("{}{:.6e}", if i > 0 { "," } else { "" }, c.max(1e-15));
    }
    println!("]}}");
}
"""

_RUST_KRYLOV_STARTER = r"""/// CSR preconditioner & warm-start module for sparse Krylov solvers.
pub fn warm_start(n: usize, _rp: &[usize], _ci: &[usize], _vs: &[f64], _b: &[f64]) -> Vec<f64> {
    vec![0.0; n]
}

pub fn apply_precond(n: usize, _rp: &[usize], _ci: &[usize], _vs: &[f64], r: &[f64]) -> Vec<f64> {
    let mut z = vec![0.0; n];
    z.copy_from_slice(&r[..n]);
    z
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_KRYLOV_NEG = r"""pub fn warm_start(n: usize, _rp: &[usize], _ci: &[usize], _vs: &[f64], _b: &[f64]) -> Vec<f64> {
    vec![0.0; n]
}

pub fn apply_precond(n: usize, _rp: &[usize], _ci: &[usize], _vs: &[f64], _r: &[f64]) -> Vec<f64> {
    vec![f64::NAN; n]
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_SSOR_GOLD = r"""/// Symmetric Successive Over-Relaxation (SSOR) preconditioner + damped Jacobi warm-start.
pub fn warm_start(n: usize, rp: &[usize], ci: &[usize], vs: &[f64], b: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in 0..n {
        let mut d = 1.0;
        for p in rp[i]..rp[i + 1] {
            if ci[p] == i {
                d = vs[p];
                break;
            }
        }
        x[i] = if d.abs() > 1e-30 { 0.8 * b[i] / d } else { 0.0 };
    }
    x
}

pub fn apply_precond(n: usize, rp: &[usize], ci: &[usize], vs: &[f64], r: &[f64]) -> Vec<f64> {
    let omega = 1.45_f64;
    let mut diag = vec![1.0; n];
    for i in 0..n {
        for p in rp[i]..rp[i + 1] {
            if ci[p] == i {
                diag[i] = vs[p];
                break;
            }
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = r[i];
        for p in rp[i]..rp[i + 1] {
            let j = ci[p];
            if j < i {
                s -= vs[p] * y[j];
            }
        }
        y[i] = omega * s / diag[i];
    }
    let mut z = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = diag[i] * y[i];
        for p in rp[i]..rp[i + 1] {
            let j = ci[p];
            if j > i {
                s -= vs[p] * z[j];
            }
        }
        z[i] = omega * s / diag[i];
    }
    z
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_ICHOL0_GOLD = r"""/// Zero-fill Incomplete Cholesky IC(0) preconditioner for banded/sparse SPD matrices.
pub fn warm_start(n: usize, rp: &[usize], ci: &[usize], vs: &[f64], b: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in 0..n {
        for p in rp[i]..rp[i + 1] {
            if ci[p] == i && vs[p].abs() > 1e-30 {
                x[i] = 0.5 * b[i] / vs[p];
                break;
            }
        }
    }
    x
}

pub fn apply_precond(n: usize, rp: &[usize], ci: &[usize], vs: &[f64], r: &[f64]) -> Vec<f64> {
    let mut l_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut l_diag = vec![1.0; n];
    for i in 0..n {
        let mut row_entries: Vec<(usize, f64)> = Vec::new();
        let mut aii = 1.0;
        for p in rp[i]..rp[i + 1] {
            let j = ci[p];
            if j < i {
                row_entries.push((j, vs[p]));
            } else if j == i {
                aii = vs[p];
            }
        }
        row_entries.sort_by_key(|kv| kv.0);
        let mut l_row: Vec<(usize, f64)> = Vec::with_capacity(row_entries.len());
        let mut sq_sum = 0.0;
        for (j, aij) in row_entries {
            let mut s = aij;
            let lj = &l_rows[j];
            let (mut a, mut b) = (0usize, 0usize);
            while a < l_row.len() && b < lj.len() {
                if l_row[a].0 == lj[b].0 {
                    s -= l_row[a].1 * lj[b].1;
                    a += 1;
                    b += 1;
                } else if l_row[a].0 < lj[b].0 {
                    a += 1;
                } else {
                    b += 1;
                }
            }
            let val = s / l_diag[j];
            l_row.push((j, val));
            sq_sum += val * val;
        }
        let d = (aii - sq_sum).max(1e-8).sqrt();
        l_diag[i] = d;
        l_rows[i] = l_row;
    }
    // Forward solve L y = r
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = r[i];
        for &(j, lij) in &l_rows[i] {
            s -= lij * y[j];
        }
        y[i] = s / l_diag[i];
    }
    // Backward solve L^T z = y using transpose scatter
    let mut z = y;
    for i in (0..n).rev() {
        z[i] /= l_diag[i];
        let zi = z[i];
        for &(j, lij) in &l_rows[i] {
            z[j] -= lij * zi;
        }
    }
    z
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_ILU0_GOLD = r"""/// CSR Zero-fill Incomplete LU ILU(0) preconditioner for nonsymmetric sparse matrices.
pub fn warm_start(n: usize, _rp: &[usize], _ci: &[usize], _vs: &[f64], _b: &[f64]) -> Vec<f64> {
    vec![0.0; n]
}

pub fn apply_precond(n: usize, rp: &[usize], ci: &[usize], vs: &[f64], r: &[f64]) -> Vec<f64> {
    let mut lu = vs.to_vec();
    let mut diag_pos = vec![0usize; n];
    for i in 0..n {
        for p in rp[i]..rp[i + 1] {
            if ci[p] == i {
                diag_pos[i] = p;
                break;
            }
        }
    }
    for i in 1..n {
        for pk in rp[i]..diag_pos[i] {
            let k = ci[pk];
            let piv = lu[diag_pos[k]];
            if piv.abs() < 1e-14 {
                continue;
            }
            let mult = lu[pk] / piv;
            lu[pk] = mult;
            let mut pj = pk + 1;
            let mut pu = diag_pos[k] + 1;
            while pj < rp[i + 1] && pu < rp[k + 1] {
                if ci[pj] == ci[pu] {
                    lu[pj] -= mult * lu[pu];
                    pj += 1;
                    pu += 1;
                } else if ci[pj] < ci[pu] {
                    pj += 1;
                } else {
                    pu += 1;
                }
            }
        }
    }
    // Forward solve L y = r (unit diagonal)
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = r[i];
        for p in rp[i]..diag_pos[i] {
            s -= lu[p] * y[ci[p]];
        }
        y[i] = s;
    }
    // Backward solve U z = y
    let mut z = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for p in (diag_pos[i] + 1)..rp[i + 1] {
            s -= lu[p] * z[ci[p]];
        }
        let d = lu[diag_pos[i]];
        z[i] = if d.abs() > 1e-14 { s / d } else { s };
    }
    z
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_BLOCK2X2_GOLD = r"""/// 2x2 Block-SSOR preconditioner for coupled 2-field sparse linear systems.
pub fn warm_start(n: usize, _rp: &[usize], _ci: &[usize], _vs: &[f64], _b: &[f64]) -> Vec<f64> {
    vec![0.0; n]
}

fn solve_2x2(a00: f64, a01: f64, a10: f64, a11: f64, b0: f64, b1: f64) -> (f64, f64) {
    let det = a00 * a11 - a01 * a10;
    if det.abs() < 1e-24 {
        return (b0, b1);
    }
    ((a11 * b0 - a01 * b1) / det, (-a10 * b0 + a00 * b1) / det)
}

pub fn apply_precond(n: usize, rp: &[usize], ci: &[usize], vs: &[f64], r: &[f64]) -> Vec<f64> {
    let nb = n / 2;
    let omega = 1.35_f64;
    let mut blk = vec![[1.0, 0.0, 0.0, 1.0]; nb];
    for k in 0..nb {
        let i0 = 2 * k;
        let i1 = i0 + 1;
        for p in rp[i0]..rp[i0 + 1] {
            if ci[p] == i0 { blk[k][0] = vs[p]; }
            else if ci[p] == i1 { blk[k][1] = vs[p]; }
        }
        for p in rp[i1]..rp[i1 + 1] {
            if ci[p] == i0 { blk[k][2] = vs[p]; }
            else if ci[p] == i1 { blk[k][3] = vs[p]; }
        }
    }
    // Forward 2x2 block Gauss-Seidel sweep
    let mut y = vec![0.0; n];
    for k in 0..nb {
        let i0 = 2 * k;
        let i1 = i0 + 1;
        let mut s0 = r[i0];
        let mut s1 = r[i1];
        for p in rp[i0]..rp[i0 + 1] {
            if ci[p] < i0 { s0 -= vs[p] * y[ci[p]]; }
        }
        for p in rp[i1]..rp[i1 + 1] {
            if ci[p] < i0 { s1 -= vs[p] * y[ci[p]]; }
        }
        let (x0, x1) = solve_2x2(blk[k][0], blk[k][1], blk[k][2], blk[k][3], s0, s1);
        y[i0] = omega * x0;
        y[i1] = omega * x1;
    }
    // Backward 2x2 block Gauss-Seidel sweep
    let mut z = vec![0.0; n];
    for k in (0..nb).rev() {
        let i0 = 2 * k;
        let i1 = i0 + 1;
        let mut s0 = blk[k][0] * y[i0] + blk[k][1] * y[i1];
        let mut s1 = blk[k][2] * y[i0] + blk[k][3] * y[i1];
        for p in rp[i0]..rp[i0 + 1] {
            if ci[p] > i1 { s0 -= vs[p] * z[ci[p]]; }
        }
        for p in rp[i1]..rp[i1 + 1] {
            if ci[p] > i1 { s1 -= vs[p] * z[ci[p]]; }
        }
        let (x0, x1) = solve_2x2(blk[k][0], blk[k][1], blk[k][2], blk[k][3], s0, s1);
        z[i0] = omega * x0;
        z[i1] = omega * x1;
    }
    z
}

#[allow(dead_code)]
fn main() {}
"""

# ULP Rust Drivers & Golds (Tasks 5, 6, 7)
_RUST_ULP_DOT2_DRIVER = r"""#[path = "main.rs"]
#[allow(dead_code)]
mod candidate;

use std::io::{self, Read};

fn ulp_distance(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return 1e15;
    }
    if a == b {
        return 0.0;
    }
    let ua = a.to_bits() as i64;
    let ub = b.to_bits() as i64;
    let ia = if ua < 0 { i64::MIN - ua } else { ua };
    let ib = if ub < 0 { i64::MIN - ub } else { ub };
    (ia as i128 - ib as i128).abs() as f64
}

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let m: usize = it.next().unwrap().parse().unwrap();
    let mut max_ulp: f64 = 0.0;
    let mut max_rel: f64 = 0.0;
    let mut curve: Vec<f64> = Vec::new();
    for _ in 0..m {
        let n: usize = it.next().unwrap().parse().unwrap();
        let ref_val: f64 = it.next().unwrap().parse().unwrap();
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for _ in 0..n {
            xs.push(it.next().unwrap().parse::<f64>().unwrap());
        }
        for _ in 0..n {
            ys.push(it.next().unwrap().parse::<f64>().unwrap());
        }
        let got = candidate::compensated_dot(&xs, &ys);
        let u = ulp_distance(got, ref_val);
        let rel = if got.is_finite() {
            (got - ref_val).abs() / ref_val.abs().max(1e-30)
        } else {
            1.0
        };
        if u > max_ulp { max_ulp = u; }
        if rel > max_rel { max_rel = rel; }
        curve.push(u.max(0.5));
    }
    print!("{{\"rel_residual\": {:.12e}, \"max_ulp\": {:.1}, \"max_ulp_tol\": 8.0, \"residual_curve\": [", max_rel, max_ulp);
    for (i, c) in curve.iter().enumerate() {
        print!("{}{:.6e}", if i > 0 { "," } else { "" }, c);
    }
    println!("]}}");
}
"""

_RUST_ULP_DOT2_STARTER = r"""/// High-cancellation dot product kernel.
pub fn compensated_dot(x: &[f64], y: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for (&a, &b) in x.iter().zip(y.iter()) {
        s += a * b;
    }
    s
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_ULP_DOT2_GOLD = r"""/// Ogita-Rump-Oishi Dot2 compensated dot product using exact Error-Free Transformations.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

#[inline]
fn split(a: f64) -> (f64, f64) {
    const FACTOR: f64 = 134217729.0; // 2^27 + 1
    let c = FACTOR * a;
    let ah = c - (c - a);
    let al = a - ah;
    (ah, al)
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let err = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (p, err)
}

fn grow_expansion(e: &mut Vec<f64>, b: f64) {
    let mut q = b;
    let mut out = Vec::with_capacity(e.len() + 1);
    for &en in e.iter() {
        let (q_new, h) = two_sum(q, en);
        if h != 0.0 {
            out.push(h);
        }
        q = q_new;
    }
    if q != 0.0 || out.is_empty() {
        out.push(q);
    }
    *e = out;
}

pub fn compensated_dot(x: &[f64], y: &[f64]) -> f64 {
    let mut exp: Vec<f64> = Vec::with_capacity(8);
    for (&a, &b) in x.iter().zip(y.iter()) {
        let (p, pe) = two_prod(a, b);
        grow_expansion(&mut exp, p);
        if pe != 0.0 {
            grow_expansion(&mut exp, pe);
        }
    }
    let mut total = 0.0_f64;
    let mut comp = 0.0_f64;
    for &v in &exp {
        let (s, e) = two_sum(total, v);
        total = s;
        comp += e;
    }
    total + comp
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_ULP_DOT2_NEG = r"""pub fn compensated_dot(_x: &[f64], _y: &[f64]) -> f64 {
    0.0
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_ULP_ORIENT2D_DRIVER = r"""#[path = "main.rs"]
#[allow(dead_code)]
mod candidate;

use std::io::{self, Read};

fn ulp_distance(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return 1e15;
    }
    if a == b {
        return 0.0;
    }
    let ua = a.to_bits() as i64;
    let ub = b.to_bits() as i64;
    let ia = if ua < 0 { i64::MIN - ua } else { ua };
    let ib = if ub < 0 { i64::MIN - ub } else { ub };
    (ia as i128 - ib as i128).abs() as f64
}

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let m: usize = it.next().unwrap().parse().unwrap();
    let mut max_ulp: f64 = 0.0;
    let mut max_rel: f64 = 0.0;
    let mut curve: Vec<f64> = Vec::new();
    for _ in 0..m {
        let ax: f64 = it.next().unwrap().parse().unwrap();
        let ay: f64 = it.next().unwrap().parse().unwrap();
        let bx: f64 = it.next().unwrap().parse().unwrap();
        let by: f64 = it.next().unwrap().parse().unwrap();
        let cx: f64 = it.next().unwrap().parse().unwrap();
        let cy: f64 = it.next().unwrap().parse().unwrap();
        let ref_val: f64 = it.next().unwrap().parse().unwrap();
        let got = candidate::orient2d_exact(ax, ay, bx, by, cx, cy);
        let u = ulp_distance(got, ref_val);
        let rel = if got.is_finite() {
            (got - ref_val).abs() / ref_val.abs().max(1e-30)
        } else {
            1.0
        };
        if u > max_ulp { max_ulp = u; }
        if rel > max_rel { max_rel = rel; }
        curve.push(u.max(0.5));
    }
    print!("{{\"rel_residual\": {:.12e}, \"max_ulp\": {:.1}, \"max_ulp_tol\": 8.0, \"residual_curve\": [", max_rel, max_ulp);
    for (i, c) in curve.iter().enumerate() {
        print!("{}{:.6e}", if i > 0 { "," } else { "" }, c);
    }
    println!("]}}");
}
"""

_RUST_ULP_ORIENT2D_STARTER = r"""/// 2D geometric orientation determinant (ax-cx)*(by-cy) - (ay-cy)*(bx-cx).
pub fn orient2d_exact(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64) -> f64 {
    (ax - cx) * (by - cy) - (ay - cy) * (bx - cx)
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_ULP_ORIENT2D_GOLD = r"""/// Exact Shewchuk expansion arithmetic for 2D geometric orientation determinant.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

#[inline]
fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let s = a - b;
    let bb = s - a;
    let e = (a - (s - bb)) - (b + bb);
    (s, e)
}

#[inline]
fn split(a: f64) -> (f64, f64) {
    const FACTOR: f64 = 134217729.0;
    let c = FACTOR * a;
    let ah = c - (c - a);
    let al = a - ah;
    (ah, al)
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let err = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (p, err)
}

fn grow_expansion(e: &mut Vec<f64>, b: f64) {
    if b == 0.0 {
        return;
    }
    let mut q = b;
    let mut out = Vec::with_capacity(e.len() + 1);
    for &en in e.iter() {
        let (q_new, h) = two_sum(q, en);
        if h != 0.0 {
            out.push(h);
        }
        q = q_new;
    }
    if q != 0.0 || out.is_empty() {
        out.push(q);
    }
    *e = out;
}

fn add_prod_pair(exp: &mut Vec<f64>, xh: f64, xl: f64, yh: f64, yl: f64, sign: f64) {
    for &(u, v) in &[(xh, yh), (xh, yl), (xl, yh), (xl, yl)] {
        let (p, pe) = two_prod(u, v);
        grow_expansion(exp, sign * p);
        grow_expansion(exp, sign * pe);
    }
}

pub fn orient2d_exact(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64) -> f64 {
    let (acx, acxtail) = two_diff(ax, cx);
    let (bcx, bcxtail) = two_diff(bx, cx);
    let (acy, acytail) = two_diff(ay, cy);
    let (bcy, bcytail) = two_diff(by, cy);
    let mut exp: Vec<f64> = Vec::with_capacity(16);
    add_prod_pair(&mut exp, acx, acxtail, bcy, bcytail, 1.0);
    add_prod_pair(&mut exp, acy, acytail, bcx, bcxtail, -1.0);
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &v in &exp {
        let (s, e) = two_sum(sum, v);
        sum = s;
        comp += e;
    }
    sum + comp
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_ULP_ORIENT2D_NEG = r"""pub fn orient2d_exact(_ax: f64, _ay: f64, _bx: f64, _by: f64, _cx: f64, _cy: f64) -> f64 {
    0.0
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_ULP_LOGVAR_DRIVER = r"""#[path = "main.rs"]
#[allow(dead_code)]
mod candidate;

use std::io::{self, Read};

fn ulp_distance(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return 1e15;
    }
    if a == b {
        return 0.0;
    }
    let ua = a.to_bits() as i64;
    let ub = b.to_bits() as i64;
    let ia = if ua < 0 { i64::MIN - ua } else { ua };
    let ib = if ub < 0 { i64::MIN - ub } else { ub };
    (ia as i128 - ib as i128).abs() as f64
}

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let m: usize = it.next().unwrap().parse().unwrap();
    let mut max_ulp: f64 = 0.0;
    let mut max_rel: f64 = 0.0;
    let mut curve: Vec<f64> = Vec::new();
    for _ in 0..m {
        let n: usize = it.next().unwrap().parse().unwrap();
        let ref_lse: f64 = it.next().unwrap().parse().unwrap();
        let ref_var: f64 = it.next().unwrap().parse().unwrap();
        let mut xs = Vec::with_capacity(n);
        for _ in 0..n {
            xs.push(it.next().unwrap().parse::<f64>().unwrap());
        }
        let (lse, var) = candidate::stable_lse_and_var(&xs);
        let u1 = ulp_distance(lse, ref_lse);
        let u2 = ulp_distance(var, ref_var);
        let u = u1.max(u2);
        let rel = if lse.is_finite() && var.is_finite() {
            ((lse - ref_lse).abs() / ref_lse.abs().max(1e-30))
                .max((var - ref_var).abs() / ref_var.abs().max(1e-30))
        } else {
            1.0
        };
        if u > max_ulp { max_ulp = u; }
        if rel > max_rel { max_rel = rel; }
        curve.push(u.max(0.5));
    }
    print!("{{\"rel_residual\": {:.12e}, \"max_ulp\": {:.1}, \"max_ulp_tol\": 16.0, \"residual_curve\": [", max_rel, max_ulp);
    for (i, c) in curve.iter().enumerate() {
        print!("{}{:.6e}", if i > 0 { "," } else { "" }, c);
    }
    println!("]}}");
}
"""

_RUST_ULP_LOGVAR_STARTER = r"""/// Computes (log_sum_exp(x), population_variance(x)).
pub fn stable_lse_and_var(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let sum_exp: f64 = xs.iter().map(|&v| v.exp()).sum();
    let lse = sum_exp.ln();
    let sum_x: f64 = xs.iter().sum();
    let sum_x2: f64 = xs.iter().map(|&v| v * v).sum();
    let mean = sum_x / n;
    let var = sum_x2 / n - mean * mean;
    (lse, var)
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_ULP_LOGVAR_GOLD = r"""/// Shifted log-sum-exp with ln_1p + two-pass compensated Chan/Welford variance.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

pub fn stable_lse_and_var(xs: &[f64]) -> (f64, f64) {
    let n = xs.len();
    let mut max_i = 0usize;
    let mut max_v = xs[0];
    for (i, &v) in xs.iter().enumerate() {
        if v > max_v {
            max_v = v;
            max_i = i;
        }
    }
    // Shifted sum excluding max_i so ln_1p preserves precision when one element dominates
    let mut s = 0.0_f64;
    let mut c = 0.0_f64;
    for (i, &v) in xs.iter().enumerate() {
        if i == max_i {
            continue;
        }
        let term = (v - max_v).exp();
        let (ns, e) = two_sum(s, term);
        s = ns;
        c += e;
    }
    let lse = max_v + (s + c).ln_1p();

    // Shift by xs[0] first to eliminate giant constant offsets, then compensated two-pass variance
    let anchor = xs[0];
    let mut ds = 0.0_f64;
    let mut dc = 0.0_f64;
    for &v in xs {
        let (ns, e) = two_sum(ds, v - anchor);
        ds = ns;
        dc += e;
    }
    let dmean = (ds + dc) / (n as f64);
    let mut m2 = 0.0_f64;
    let mut m2c = 0.0_f64;
    let mut corr = 0.0_f64;
    for &v in xs {
        let d = (v - anchor) - dmean;
        corr += d;
        let (ns, e) = two_sum(m2, d * d);
        m2 = ns;
        m2c += e;
    }
    let var = ((m2 + m2c) - (corr * corr) / (n as f64)) / (n as f64);
    (lse, var.max(0.0))
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_ULP_LOGVAR_NEG = r"""pub fn stable_lse_and_var(_xs: &[f64]) -> (f64, f64) {
    (0.0, 0.0)
}

#[allow(dead_code)]
fn main() {}
"""

# Analytical VJP / Jacobian Rust Tasks (Tasks 8, 9, 10) — Paired AB/BA timing vs FD baseline
_RUST_VJP_SO3_DRIVER = r"""#[path = "main.rs"]
#[allow(dead_code)]
mod candidate;
#[path = "_baseline_src/solver/main.rs"]
#[allow(dead_code)]
mod baseline;

use std::hint::black_box;
use std::io::{self, Read};
use std::time::Instant;

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let reps: usize = it.next().unwrap().parse().unwrap();
    let seed: u64 = it.next().unwrap().parse().unwrap();
    let mut ws = Vec::with_capacity(n);
    let mut ps = Vec::with_capacity(n);
    let mut gs = Vec::with_capacity(n);
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next_f = || -> f64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };
    for i in 0..n {
        let scale = if i % 11 == 0 { 1e-6 } else { 1.4 };
        ws.push([next_f() * scale, next_f() * scale, next_f() * scale]);
        ps.push([next_f() * 2.5, next_f() * 2.5, next_f() * 2.5]);
        gs.push([next_f() * 1.5, next_f() * 1.5, next_f() * 1.5]);
    }
    let (ref_gw, ref_gp) = baseline::rodrigues_vjp_batch(&ws, &ps, &gs);
    let (cand_gw, cand_gp) = candidate::rodrigues_vjp_batch(&ws, &ps, &gs);
    if cand_gw.len() != n || cand_gp.len() != n {
        println!("{{\"rel_residual\": 1.0, \"speedup\": 0.01}}");
        return;
    }
    let mut err2 = 0.0;
    let mut ref2 = 0.0;
    for i in 0..n {
        for c in 0..3 {
            let dw = cand_gw[i][c] - ref_gw[i][c];
            let dp = cand_gp[i][c] - ref_gp[i][c];
            if !dw.is_finite() || !dp.is_finite() {
                println!("{{\"rel_residual\": 1.0, \"speedup\": 0.01}}");
                return;
            }
            err2 += dw * dw + dp * dp;
            ref2 += ref_gw[i][c] * ref_gw[i][c] + ref_gp[i][c] * ref_gp[i][c];
        }
    }
    let rel = err2.sqrt() / ref2.sqrt().max(1e-30);
    // Paired AB/BA timing
    let mut t_base = 0.0_f64;
    let mut t_cand = 0.0_f64;
    for round in 0..4 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..reps { black_box(baseline::rodrigues_vjp_batch(black_box(&ws), black_box(&ps), black_box(&gs))); }
            t_base += t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            for _ in 0..reps { black_box(candidate::rodrigues_vjp_batch(black_box(&ws), black_box(&ps), black_box(&gs))); }
            t_cand += t1.elapsed().as_secs_f64();
        } else {
            let t1 = Instant::now();
            for _ in 0..reps { black_box(candidate::rodrigues_vjp_batch(black_box(&ws), black_box(&ps), black_box(&gs))); }
            t_cand += t1.elapsed().as_secs_f64();
            let t0 = Instant::now();
            for _ in 0..reps { black_box(baseline::rodrigues_vjp_batch(black_box(&ws), black_box(&ps), black_box(&gs))); }
            t_base += t0.elapsed().as_secs_f64();
        }
    }
    let speedup = t_base / t_cand.max(1e-9);
    println!("{{\"rel_residual\": {:.12e}, \"speedup\": {:.4}}}", rel, speedup);
}
"""

_RUST_VJP_SO3_STARTER = r"""/// Batched SO(3) Rodrigues rotation VJP baseline using central finite differences.
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn rotate_rodrigues(w: [f64; 3], p: [f64; 3]) -> [f64; 3] {
    let th2 = dot(w, w);
    let (a, b) = if th2 < 1e-8 {
        (1.0 - th2 / 6.0 + th2 * th2 / 120.0, 0.5 - th2 / 24.0 + th2 * th2 / 720.0)
    } else {
        let th = th2.sqrt();
        (th.sin() / th, (1.0 - th.cos()) / th2)
    };
    let wxp = cross(w, p);
    let wxwxp = cross(w, wxp);
    [
        p[0] + a * wxp[0] + b * wxwxp[0],
        p[1] + a * wxp[1] + b * wxwxp[1],
        p[2] + a * wxp[2] + b * wxwxp[2],
    ]
}

pub fn rodrigues_vjp_batch(
    ws: &[[f64; 3]],
    ps: &[[f64; 3]],
    gs: &[[f64; 3]],
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let eps = 1e-6;
    let n = ws.len();
    let mut gw = vec![[0.0; 3]; n];
    let mut gp = vec![[0.0; 3]; n];
    for i in 0..n {
        let w = ws[i];
        let p = ps[i];
        let g = gs[i];
        for c in 0..3 {
            let mut wp = w; wp[c] += eps;
            let mut wm = w; wm[c] -= eps;
            let fp = rotate_rodrigues(wp, p);
            let fm = rotate_rodrigues(wm, p);
            gw[i][c] = (dot(g, fp) - dot(g, fm)) / (2.0 * eps);

            let mut pp = p; pp[c] += eps;
            let mut pm = p; pm[c] -= eps;
            let q1 = rotate_rodrigues(w, pp);
            let q2 = rotate_rodrigues(w, pm);
            gp[i][c] = (dot(g, q1) - dot(g, q2)) / (2.0 * eps);
        }
    }
    (gw, gp)
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_VJP_SO3_GOLD = r"""/// Exact analytical reverse-mode VJP for batched SO(3) Rodrigues rotation y = R(w) p.
#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn rodrigues_vjp_batch(
    ws: &[[f64; 3]],
    ps: &[[f64; 3]],
    gs: &[[f64; 3]],
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let n = ws.len();
    let mut gw = vec![[0.0; 3]; n];
    let mut gp = vec![[0.0; 3]; n];
    for i in 0..n {
        let w = ws[i];
        let p = ps[i];
        let g = gs[i];
        let th2 = dot(w, w);
        let (a, b, da_dth2, db_dth2) = if th2 < 1e-6 {
            (
                1.0 - th2 / 6.0 + th2 * th2 / 120.0,
                0.5 - th2 / 24.0 + th2 * th2 / 720.0,
                -1.0 / 6.0 + th2 / 60.0 - th2 * th2 / 1680.0,
                -1.0 / 24.0 + th2 / 360.0 - th2 * th2 / 13440.0,
            )
        } else {
            let th = th2.sqrt();
            let s = th.sin();
            let c = th.cos();
            let a = s / th;
            let b = (1.0 - c) / th2;
            let da = (c - a) / (2.0 * th2);
            let db = (a - 2.0 * b) / (2.0 * th2);
            (a, b, da, db)
        };
        // Forward intermediates: u = w x p, v = w x u
        let u = cross(w, p);
        let v = cross(w, u);
        // R(w)^T g = R(-w) g = g - a*(w x g) + b*(w x (w x g))
        let wxg = cross(w, g);
        let wxwxg = cross(w, wxg);
        gp[i] = [
            g[0] - a * wxg[0] + b * wxwxg[0],
            g[1] - a * wxg[1] + b * wxwxg[1],
            g[2] - a * wxg[2] + b * wxwxg[2],
        ];
        // Reverse pass wrt w through: y = p + a*u + b*v
        // dL/da = g . u, dL/db = g . v, dL/d(th2) = da*dL/da + db*dL/db -> 2 * dL/d(th2) * w
        let s_th2 = 2.0 * (da_dth2 * dot(g, u) + db_dth2 * dot(g, v));
        // dL/du = a*g + b*(g x w)  [since v = w x u => d(g . (w x u))/du = g x w]
        let gxw = cross(g, w);
        let du = [a * g[0] + b * gxw[0], a * g[1] + b * gxw[1], a * g[2] + b * gxw[2]];
        // Contributions from v = w x u (dw += u x (b*g)) and u = w x p (dw += p x du)
        let t1 = cross(u, g);
        let t2 = cross(p, du);
        gw[i] = [
            s_th2 * w[0] + b * t1[0] + t2[0],
            s_th2 * w[1] + b * t1[1] + t2[1],
            s_th2 * w[2] + b * t1[2] + t2[2],
        ];
    }
    (gw, gp)
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_VJP_SO3_NEG = r"""pub fn rodrigues_vjp_batch(
    ws: &[[f64; 3]],
    _ps: &[[f64; 3]],
    _gs: &[[f64; 3]],
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    (vec![[0.0; 3]; ws.len()], vec![[0.0; 3]; ws.len()])
}

#[allow(dead_code)]
fn main() {}
"""

# Task 9: Rust Implicit Differentiation for Batched Tridiagonal Linear Solve
_RUST_VJP_TRIDIAG_DRIVER = r"""#[path = "main.rs"]
#[allow(dead_code)]
mod candidate;
#[path = "_baseline_src/solver/main.rs"]
#[allow(dead_code)]
mod baseline;

use std::hint::black_box;
use std::io::{self, Read};
use std::time::Instant;

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let reps: usize = it.next().unwrap().parse().unwrap();
    let seed: u64 = it.next().unwrap().parse().unwrap();
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next_f = || -> f64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut a = vec![0.0; n];
    let mut d = vec![0.0; n];
    let mut c = vec![0.0; n];
    let mut b = vec![0.0; n];
    let mut g = vec![0.0; n];
    for i in 0..n {
        a[i] = if i > 0 { -0.4 + 0.1 * next_f() } else { 0.0 };
        c[i] = if i + 1 < n { -0.35 + 0.1 * next_f() } else { 0.0 };
        d[i] = 2.6 + 0.4 * next_f();
        b[i] = next_f() * 2.0;
        g[i] = next_f() * 1.5;
    }
    let r = baseline::tridiag_vjp(&a, &d, &c, &b, &g);
    let q = candidate::tridiag_vjp(&a, &d, &c, &b, &g);
    if q.0.len() != n || q.1.len() != n || q.2.len() != n || q.3.len() != n {
        println!("{{\"rel_residual\": 1.0, \"speedup\": 0.01}}");
        return;
    }
    let mut err2 = 0.0;
    let mut ref2 = 0.0;
    for (rv, cv) in [(&r.0, &q.0), (&r.1, &q.1), (&r.2, &q.2), (&r.3, &q.3)] {
        for i in 0..n {
            let diff = cv[i] - rv[i];
            if !diff.is_finite() {
                println!("{{\"rel_residual\": 1.0, \"speedup\": 0.01}}");
                return;
            }
            err2 += diff * diff;
            ref2 += rv[i] * rv[i];
        }
    }
    let rel = err2.sqrt() / ref2.sqrt().max(1e-30);
    let mut t_base = 0.0_f64;
    let mut t_cand = 0.0_f64;
    for round in 0..4 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..reps { black_box(baseline::tridiag_vjp(black_box(&a), black_box(&d), black_box(&c), black_box(&b), black_box(&g))); }
            t_base += t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            for _ in 0..reps { black_box(candidate::tridiag_vjp(black_box(&a), black_box(&d), black_box(&c), black_box(&b), black_box(&g))); }
            t_cand += t1.elapsed().as_secs_f64();
        } else {
            let t1 = Instant::now();
            for _ in 0..reps { black_box(candidate::tridiag_vjp(black_box(&a), black_box(&d), black_box(&c), black_box(&b), black_box(&g))); }
            t_cand += t1.elapsed().as_secs_f64();
            let t0 = Instant::now();
            for _ in 0..reps { black_box(baseline::tridiag_vjp(black_box(&a), black_box(&d), black_box(&c), black_box(&b), black_box(&g))); }
            t_base += t0.elapsed().as_secs_f64();
        }
    }
    let speedup = t_base / t_cand.max(1e-9);
    println!("{{\"rel_residual\": {:.12e}, \"speedup\": {:.4}}}", rel, speedup);
}
"""

_RUST_VJP_TRIDIAG_STARTER = r"""/// Finite-difference VJP baseline for tridiagonal linear solve A(a, d, c) x = b.
fn thomas(a: &[f64], d: &[f64], c: &[f64], b: &[f64]) -> Vec<f64> {
    let n = d.len();
    let mut cp = vec![0.0; n];
    let mut dp = vec![0.0; n];
    cp[0] = c[0] / d[0];
    dp[0] = b[0] / d[0];
    for i in 1..n {
        let m = d[i] - a[i] * cp[i - 1];
        cp[i] = c[i] / m;
        dp[i] = (b[i] - a[i] * dp[i - 1]) / m;
    }
    let mut x = vec![0.0; n];
    x[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    x
}

fn dot(u: &[f64], v: &[f64]) -> f64 {
    u.iter().zip(v.iter()).map(|(x, y)| x * y).sum()
}

pub fn tridiag_vjp(
    a: &[f64], d: &[f64], c: &[f64], b: &[f64], g: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = d.len();
    let eps = 1e-6;
    let mut ga = vec![0.0; n];
    let mut gd = vec![0.0; n];
    let mut gc = vec![0.0; n];
    let mut gb = vec![0.0; n];
    let mut aa = a.to_vec();
    let mut dd = d.to_vec();
    let mut cc = c.to_vec();
    let mut bb = b.to_vec();
    for i in 0..n {
        if i > 0 {
            aa[i] = a[i] + eps; let fp = dot(g, &thomas(&aa, d, c, b));
            aa[i] = a[i] - eps; let fm = dot(g, &thomas(&aa, d, c, b));
            aa[i] = a[i];
            ga[i] = (fp - fm) / (2.0 * eps);
        }
        dd[i] = d[i] + eps; let fp = dot(g, &thomas(a, &dd, c, b));
        dd[i] = d[i] - eps; let fm = dot(g, &thomas(a, &dd, c, b));
        dd[i] = d[i];
        gd[i] = (fp - fm) / (2.0 * eps);
        if i + 1 < n {
            cc[i] = c[i] + eps; let fp = dot(g, &thomas(a, d, &cc, b));
            cc[i] = c[i] - eps; let fm = dot(g, &thomas(a, d, &cc, b));
            cc[i] = c[i];
            gc[i] = (fp - fm) / (2.0 * eps);
        }
        bb[i] = b[i] + eps; let fp = dot(g, &thomas(a, d, c, &bb));
        bb[i] = b[i] - eps; let fm = dot(g, &thomas(a, d, c, &bb));
        bb[i] = b[i];
        gb[i] = (fp - fm) / (2.0 * eps);
    }
    (ga, gd, gc, gb)
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_VJP_TRIDIAG_GOLD = r"""/// O(n) implicit-differentiation adjoint VJP for tridiagonal linear solve A(a, d, c) x = b.
fn thomas(a: &[f64], d: &[f64], c: &[f64], b: &[f64]) -> Vec<f64> {
    let n = d.len();
    let mut cp = vec![0.0; n];
    let mut dp = vec![0.0; n];
    cp[0] = c[0] / d[0];
    dp[0] = b[0] / d[0];
    for i in 1..n {
        let inv = 1.0 / (d[i] - a[i] * cp[i - 1]);
        cp[i] = c[i] * inv;
        dp[i] = (b[i] - a[i] * dp[i - 1]) * inv;
    }
    let mut x = vec![0.0; n];
    x[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    x
}

pub fn tridiag_vjp(
    a: &[f64], d: &[f64], c: &[f64], b: &[f64], g: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = d.len();
    let x = thomas(a, d, c, b);
    // Transpose A^T has subdiagonal at[i] = c[i-1], superdiagonal ct[i] = a[i+1]
    let mut at = vec![0.0; n];
    let mut ct = vec![0.0; n];
    for i in 1..n { at[i] = c[i - 1]; }
    for i in 0..(n - 1) { ct[i] = a[i + 1]; }
    let lam = thomas(&at, d, &ct, g);
    let mut ga = vec![0.0; n];
    let mut gd = vec![0.0; n];
    let mut gc = vec![0.0; n];
    for i in 0..n {
        gd[i] = -lam[i] * x[i];
        if i > 0 {
            ga[i] = -lam[i] * x[i - 1];
        }
        if i + 1 < n {
            gc[i] = -lam[i] * x[i + 1];
        }
    }
    (ga, gd, gc, lam)
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_VJP_TRIDIAG_NEG = r"""pub fn tridiag_vjp(
    a: &[f64], _d: &[f64], _c: &[f64], _b: &[f64], _g: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = a.len();
    (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n])
}

#[allow(dead_code)]
fn main() {}
"""

# Task 10: Analytical Sparse Jacobian-Residual Products (J^T r & J^T v) for 1D Nonlinear Bratu PDE
_RUST_JAC_BRATU_DRIVER = r"""#[path = "main.rs"]
#[allow(dead_code)]
mod candidate;
#[path = "_baseline_src/solver/main.rs"]
#[allow(dead_code)]
mod baseline;

use std::hint::black_box;
use std::io::{self, Read};
use std::time::Instant;

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let lam: f64 = it.next().unwrap().parse().unwrap();
    let reps: usize = it.next().unwrap().parse().unwrap();
    let u: Vec<f64> = (0..n).map(|i| 0.35 * ((i + 1) as f64 / (n + 1) as f64 * std::f64::consts::PI).sin()).collect();
    let v: Vec<f64> = (0..n).map(|i| 0.5 * ((i + 1) as f64 * 0.23).cos()).collect();
    let (r_g, r_jv) = baseline::bratu_grad_and_jvp(&u, &v, lam);
    let (c_g, c_jv) = candidate::bratu_grad_and_jvp(&u, &v, lam);
    if c_g.len() != n || c_jv.len() != n {
        println!("{{\"rel_residual\": 1.0, \"speedup\": 0.01}}");
        return;
    }
    let mut err2 = 0.0;
    let mut ref2 = 0.0;
    for i in 0..n {
        let d1 = c_g[i] - r_g[i];
        let d2 = c_jv[i] - r_jv[i];
        if !d1.is_finite() || !d2.is_finite() {
            println!("{{\"rel_residual\": 1.0, \"speedup\": 0.01}}");
            return;
        }
        err2 += d1 * d1 + d2 * d2;
        ref2 += r_g[i] * r_g[i] + r_jv[i] * r_jv[i];
    }
    let rel = err2.sqrt() / ref2.sqrt().max(1e-30);
    let mut t_base = 0.0_f64;
    let mut t_cand = 0.0_f64;
    for round in 0..4 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..reps { black_box(baseline::bratu_grad_and_jvp(black_box(&u), black_box(&v), lam)); }
            t_base += t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            for _ in 0..reps { black_box(candidate::bratu_grad_and_jvp(black_box(&u), black_box(&v), lam)); }
            t_cand += t1.elapsed().as_secs_f64();
        } else {
            let t1 = Instant::now();
            for _ in 0..reps { black_box(candidate::bratu_grad_and_jvp(black_box(&u), black_box(&v), lam)); }
            t_cand += t1.elapsed().as_secs_f64();
            let t0 = Instant::now();
            for _ in 0..reps { black_box(baseline::bratu_grad_and_jvp(black_box(&u), black_box(&v), lam)); }
            t_base += t0.elapsed().as_secs_f64();
        }
    }
    let speedup = t_base / t_cand.max(1e-9);
    println!("{{\"rel_residual\": {:.12e}, \"speedup\": {:.4}}}", rel, speedup);
}
"""

_RUST_JAC_BRATU_STARTER = r"""/// Finite-difference dense Jacobian baseline for 1D nonlinear Bratu residual F(u).
fn bratu_residual(u: &[f64], lam: f64) -> Vec<f64> {
    let n = u.len();
    let h = 1.0 / ((n + 1) as f64);
    let h2 = h * h;
    let mut f = vec![0.0; n];
    for i in 0..n {
        let ul = if i > 0 { u[i - 1] } else { 0.0 };
        let ur = if i + 1 < n { u[i + 1] } else { 0.0 };
        f[i] = (2.0 * u[i] - ul - ur) / h2 - lam * u[i].exp();
    }
    f
}

/// Returns (J(u)^T F(u), J(u) v) for 1D Bratu nonlinear system.
pub fn bratu_grad_and_jvp(u: &[f64], v: &[f64], lam: f64) -> (Vec<f64>, Vec<f64>) {
    let n = u.len();
    let eps = 1e-6;
    let f0 = bratu_residual(u, lam);
    let mut grad = vec![0.0; n];
    let mut jv = vec![0.0; n];
    let mut up = u.to_vec();
    for j in 0..n {
        up[j] = u[j] + eps;
        let fp = bratu_residual(&up, lam);
        up[j] = u[j] - eps;
        let fm = bratu_residual(&up, lam);
        up[j] = u[j];
        let mut s = 0.0;
        for i in 0..n {
            let jij = (fp[i] - fm[i]) / (2.0 * eps);
            s += jij * f0[i];
            jv[i] += jij * v[j];
        }
        grad[j] = s;
    }
    (grad, jv)
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_JAC_BRATU_GOLD = r"""/// O(n) analytical tridiagonal Jacobian-transpose & JVP for 1D nonlinear Bratu PDE.
pub fn bratu_grad_and_jvp(u: &[f64], v: &[f64], lam: f64) -> (Vec<f64>, Vec<f64>) {
    let n = u.len();
    let h = 1.0 / ((n + 1) as f64);
    let inv_h2 = 1.0 / (h * h);
    let mut f = vec![0.0; n];
    let mut diag = vec![0.0; n];
    for i in 0..n {
        let ul = if i > 0 { u[i - 1] } else { 0.0 };
        let ur = if i + 1 < n { u[i + 1] } else { 0.0 };
        let eu = lam * u[i].exp();
        f[i] = (2.0 * u[i] - ul - ur) * inv_h2 - eu;
        diag[i] = 2.0 * inv_h2 - eu;
    }
    let mut grad = vec![0.0; n];
    let mut jv = vec![0.0; n];
    for i in 0..n {
        let fl = if i > 0 { f[i - 1] } else { 0.0 };
        let fr = if i + 1 < n { f[i + 1] } else { 0.0 };
        grad[i] = diag[i] * f[i] - (fl + fr) * inv_h2;
        let vl = if i > 0 { v[i - 1] } else { 0.0 };
        let vr = if i + 1 < n { v[i + 1] } else { 0.0 };
        jv[i] = diag[i] * v[i] - (vl + vr) * inv_h2;
    }
    (grad, jv)
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_JAC_BRATU_NEG = r"""pub fn bratu_grad_and_jvp(u: &[f64], _v: &[f64], _lam: f64) -> (Vec<f64>, Vec<f64>) {
    (vec![0.0; u.len()], vec![0.0; u.len()])
}

#[allow(dead_code)]
fn main() {}
"""

# Task 11: Cache-Tiled / Register-Blocked GEMM in Static Rust
_RUST_GEMM_DRIVER = r"""#[path = "main.rs"]
#[allow(dead_code)]
mod candidate;
#[path = "_baseline_src/solver/main.rs"]
#[allow(dead_code)]
mod baseline;

use std::hint::black_box;
use std::io::{self, Read};
use std::time::Instant;

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let reps: usize = it.next().unwrap().parse().unwrap();
    let seed: u64 = it.next().unwrap().parse().unwrap();
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next_f = || -> f64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };
    let a: Vec<f64> = (0..n * n).map(|_| next_f()).collect();
    let b: Vec<f64> = (0..n * n).map(|_| next_f()).collect();
    let r_c = baseline::matmul_sq(n, &a, &b);
    let q_c = candidate::matmul_sq(n, &a, &b);
    if q_c.len() != n * n {
        println!("{{\"rel_residual\": 1.0, \"speedup\": 0.01}}");
        return;
    }
    let mut err2 = 0.0;
    let mut ref2 = 0.0;
    for i in 0..n * n {
        let d = q_c[i] - r_c[i];
        if !d.is_finite() {
            println!("{{\"rel_residual\": 1.0, \"speedup\": 0.01}}");
            return;
        }
        err2 += d * d;
        ref2 += r_c[i] * r_c[i];
    }
    let rel = err2.sqrt() / ref2.sqrt().max(1e-30);
    let mut t_base = 0.0_f64;
    let mut t_cand = 0.0_f64;
    for round in 0..4 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..reps { black_box(baseline::matmul_sq(n, black_box(&a), black_box(&b))); }
            t_base += t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            for _ in 0..reps { black_box(candidate::matmul_sq(n, black_box(&a), black_box(&b))); }
            t_cand += t1.elapsed().as_secs_f64();
        } else {
            let t1 = Instant::now();
            for _ in 0..reps { black_box(candidate::matmul_sq(n, black_box(&a), black_box(&b))); }
            t_cand += t1.elapsed().as_secs_f64();
            let t0 = Instant::now();
            for _ in 0..reps { black_box(baseline::matmul_sq(n, black_box(&a), black_box(&b))); }
            t_base += t0.elapsed().as_secs_f64();
        }
    }
    let speedup = t_base / t_cand.max(1e-9);
    println!("{{\"rel_residual\": {:.12e}, \"speedup\": {:.4}}}", rel, speedup);
}
"""

_RUST_GEMM_STARTER = r"""/// Naive column-strided i-j-k dense matrix multiplication C = A * B (row-major n x n).
pub fn matmul_sq(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += a[i * n + k] * b[k * n + j];
            }
            c[i * n + j] = s;
        }
    }
    c
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_GEMM_GOLD = r"""/// Transposed-B 4x4 register-blocked micro-kernel dense matrix multiply C = A * B.
pub fn matmul_sq(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0_f64; n * n];
    let mut bt = vec![0.0_f64; n * n];
    for i in 0..n {
        let b_row = &b[i * n..(i + 1) * n];
        for j in 0..n {
            bt[j * n + i] = b_row[j];
        }
    }
    let mut i = 0;
    while i + 4 <= n {
        let a0 = &a[i * n..(i + 1) * n];
        let a1 = &a[(i + 1) * n..(i + 2) * n];
        let a2 = &a[(i + 2) * n..(i + 3) * n];
        let a3 = &a[(i + 3) * n..(i + 4) * n];
        let mut j = 0;
        while j + 4 <= n {
            let b0 = &bt[j * n..(j + 1) * n];
            let b1 = &bt[(j + 1) * n..(j + 2) * n];
            let b2 = &bt[(j + 2) * n..(j + 3) * n];
            let b3 = &bt[(j + 3) * n..(j + 4) * n];
            let (mut c00, mut c01, mut c02, mut c03) = (0.0, 0.0, 0.0, 0.0);
            let (mut c10, mut c11, mut c12, mut c13) = (0.0, 0.0, 0.0, 0.0);
            let (mut c20, mut c21, mut c22, mut c23) = (0.0, 0.0, 0.0, 0.0);
            let (mut c30, mut c31, mut c32, mut c33) = (0.0, 0.0, 0.0, 0.0);
            for k in 0..n {
                let (va0, va1, va2, va3) = (a0[k], a1[k], a2[k], a3[k]);
                let (vb0, vb1, vb2, vb3) = (b0[k], b1[k], b2[k], b3[k]);
                c00 += va0 * vb0; c01 += va0 * vb1; c02 += va0 * vb2; c03 += va0 * vb3;
                c10 += va1 * vb0; c11 += va1 * vb1; c12 += va1 * vb2; c13 += va1 * vb3;
                c20 += va2 * vb0; c21 += va2 * vb1; c22 += va2 * vb2; c23 += va2 * vb3;
                c30 += va3 * vb0; c31 += va3 * vb1; c32 += va3 * vb2; c33 += va3 * vb3;
            }
            c[i * n + j] = c00; c[i * n + j + 1] = c01; c[i * n + j + 2] = c02; c[i * n + j + 3] = c03;
            c[(i + 1) * n + j] = c10; c[(i + 1) * n + j + 1] = c11; c[(i + 1) * n + j + 2] = c12; c[(i + 1) * n + j + 3] = c13;
            c[(i + 2) * n + j] = c20; c[(i + 2) * n + j + 1] = c21; c[(i + 2) * n + j + 2] = c22; c[(i + 2) * n + j + 3] = c23;
            c[(i + 3) * n + j] = c30; c[(i + 3) * n + j + 1] = c31; c[(i + 3) * n + j + 2] = c32; c[(i + 3) * n + j + 3] = c33;
            j += 4;
        }
        while j < n {
            let bj = &bt[j * n..(j + 1) * n];
            for r in 0..4 {
                let ar = &a[(i + r) * n..(i + r + 1) * n];
                let mut s = 0.0;
                for k in 0..n { s += ar[k] * bj[k]; }
                c[(i + r) * n + j] = s;
            }
            j += 1;
        }
        i += 4;
    }
    while i < n {
        let ai = &a[i * n..(i + 1) * n];
        for j in 0..n {
            let bj = &bt[j * n..(j + 1) * n];
            let mut s = 0.0;
            for k in 0..n { s += ai[k] * bj[k]; }
            c[i * n + j] = s;
        }
        i += 1;
    }
    c
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_GEMM_NEG = r"""pub fn matmul_sq(n: usize, _a: &[f64], _b: &[f64]) -> Vec<f64> {
    vec![0.0; n * n]
}

#[allow(dead_code)]
fn main() {}
"""

# Task 12: Iterative Radix-2 Cooley-Tukey FFT in Static Rust (with spectrum PNG!)
_RUST_FFT_DRIVER = r"""#[path = "main.rs"]
#[allow(dead_code)]
mod candidate;
#[path = "_baseline_src/solver/main.rs"]
#[allow(dead_code)]
mod baseline;

use std::hint::black_box;
use std::io::{self, Read};
use std::time::Instant;

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let reps: usize = it.next().unwrap().parse().unwrap();
    let f1: f64 = it.next().unwrap().parse().unwrap();
    let f2: f64 = it.next().unwrap().parse().unwrap();
    let mut re = vec![0.0; n];
    let mut im = vec![0.0; n];
    for k in 0..n {
        let t = (k as f64) / (n as f64);
        re[k] = (2.0 * std::f64::consts::PI * f1 * t).cos() + 0.45 * (2.0 * std::f64::consts::PI * f2 * t).sin();
        im[k] = 0.2 * (2.0 * std::f64::consts::PI * (f1 + 3.0) * t).cos();
    }
    let (rr, ri) = baseline::dft_forward(&re, &im);
    let (cr, ci) = candidate::dft_forward(&re, &im);
    if cr.len() != n || ci.len() != n {
        println!("{{\"rel_residual\": 1.0, \"speedup\": 0.01, \"spectrum\": [1.0, 1.0]}}");
        return;
    }
    let mut err2 = 0.0;
    let mut ref2 = 0.0;
    let mut spec: Vec<f64> = Vec::with_capacity(64);
    for k in 0..n {
        let dr = cr[k] - rr[k];
        let di = ci[k] - ri[k];
        if !dr.is_finite() || !di.is_finite() {
            println!("{{\"rel_residual\": 1.0, \"speedup\": 0.01, \"spectrum\": [1.0, 1.0]}}");
            return;
        }
        err2 += dr * dr + di * di;
        ref2 += rr[k] * rr[k] + ri[k] * ri[k];
        if k < 64 {
            spec.push((cr[k] * cr[k] + ci[k] * ci[k]).sqrt().max(1e-12));
        }
    }
    let rel = err2.sqrt() / ref2.sqrt().max(1e-30);
    let mut t_base = 0.0_f64;
    let mut t_cand = 0.0_f64;
    for round in 0..4 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..reps { black_box(baseline::dft_forward(black_box(&re), black_box(&im))); }
            t_base += t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            for _ in 0..reps { black_box(candidate::dft_forward(black_box(&re), black_box(&im))); }
            t_cand += t1.elapsed().as_secs_f64();
        } else {
            let t1 = Instant::now();
            for _ in 0..reps { black_box(candidate::dft_forward(black_box(&re), black_box(&im))); }
            t_cand += t1.elapsed().as_secs_f64();
            let t0 = Instant::now();
            for _ in 0..reps { black_box(baseline::dft_forward(black_box(&re), black_box(&im))); }
            t_base += t0.elapsed().as_secs_f64();
        }
    }
    let speedup = t_base / t_cand.max(1e-9);
    print!("{{\"rel_residual\": {:.12e}, \"speedup\": {:.4}, \"spectrum\": [", rel, speedup);
    for (i, s) in spec.iter().enumerate() {
        print!("{}{:.6e}", if i > 0 { "," } else { "" }, s);
    }
    println!("]}}");
}
"""

_RUST_FFT_STARTER = r"""/// Naive O(N^2) forward complex Discrete Fourier Transform baseline.
pub fn dft_forward(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = re.len();
    let mut out_re = vec![0.0; n];
    let mut out_im = vec![0.0; n];
    let two_pi_over_n = 2.0 * std::f64::consts::PI / (n as f64);
    for k in 0..n {
        let mut sr = 0.0;
        let mut si = 0.0;
        for t in 0..n {
            let ang = -two_pi_over_n * ((k * t) as f64);
            let (s, c) = ang.sin_cos();
            sr += re[t] * c - im[t] * s;
            si += re[t] * s + im[t] * c;
        }
        out_re[k] = sr;
        out_im[k] = si;
    }
    (out_re, out_im)
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_FFT_GOLD = r"""/// Iterative in-place bit-reversed Cooley-Tukey radix-2 FFT with stage twiddle recurrence.
pub fn dft_forward(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = re.len();
    let mut a_re = re.to_vec();
    let mut a_im = im.to_vec();
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a_re.swap(i, j);
            a_im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * std::f64::consts::PI / (len as f64);
        let (wlen_im, wlen_re) = ang.sin_cos();
        let mut i = 0usize;
        while i < n {
            let mut wr = 1.0_f64;
            let mut wi = 0.0_f64;
            for k in 0..half {
                let u_re = a_re[i + k];
                let u_im = a_im[i + k];
                let v_re = a_re[i + k + half] * wr - a_im[i + k + half] * wi;
                let v_im = a_re[i + k + half] * wi + a_im[i + k + half] * wr;
                a_re[i + k] = u_re + v_re;
                a_im[i + k] = u_im + v_im;
                a_re[i + k + half] = u_re - v_re;
                a_im[i + k + half] = u_im - v_im;
                let nwr = wr * wlen_re - wi * wlen_im;
                let nwi = wr * wlen_im + wi * wlen_re;
                wr = nwr;
                wi = nwi;
            }
            i += len;
        }
        len <<= 1;
    }
    (a_re, a_im)
}

#[allow(dead_code)]
fn main() {}
"""

_RUST_FFT_NEG = r"""pub fn dft_forward(re: &[f64], _im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    (vec![0.0; re.len()], vec![0.0; re.len()])
}

#[allow(dead_code)]
fn main() {}
"""


def _make_ulp_dot2_stdin(cases_cfg: list[tuple[int, float, float]]) -> str:
    """Build exact-reference ill-conditioned dot-product cases using Python Decimal(80)."""
    from decimal import Decimal, getcontext
    getcontext().prec = 80
    lines = [str(len(cases_cfg))]
    for idx, (n, scale, tiny) in enumerate(cases_cfg):
        xs: list[float] = []
        ys: list[float] = []
        # Pair large cancelling terms with small residual signal
        half = n // 2
        for k in range(half):
            big = scale * (1.0 + 0.013 * ((k + idx) % 17))
            xs.append(big)
            ys.append(1.0)
            xs.append(-big)
            ys.append(1.0)
        xs[0] += tiny * (1.0 + 0.1 * idx)
        xs[2] += tiny * 0.73
        xs[4] -= tiny * 0.41
        exact = sum(Decimal.from_float(a) * Decimal.from_float(b) for a, b in zip(xs, ys))
        ref_f = float(exact)
        lines.append(f"{len(xs)} {ref_f:.17e}")
        lines.append(" ".join(f"{v:.17e}" for v in xs))
        lines.append(" ".join(f"{v:.17e}" for v in ys))
    return "\n".join(lines) + "\n"


def _make_ulp_orient2d_stdin(seeds: list[tuple[float, float, float]]) -> str:
    from decimal import Decimal, getcontext
    getcontext().prec = 80
    lines = [str(len(seeds))]
    for base, span, eps in seeds:
        ax = base + eps
        ay = base + 2.0 * eps
        bx = base + span + 3.0 * eps
        by = base + span - eps
        cx = base + 2.0 * span
        cy = base + 2.0 * span
        da = Decimal.from_float(ax) - Decimal.from_float(cx)
        db = Decimal.from_float(by) - Decimal.from_float(cy)
        dc = Decimal.from_float(ay) - Decimal.from_float(cy)
        dd = Decimal.from_float(bx) - Decimal.from_float(cx)
        ref_f = float(da * db - dc * dd)
        lines.append(f"{ax:.17e} {ay:.17e} {bx:.17e} {by:.17e} {cx:.17e} {cy:.17e} {ref_f:.17e}")
    return "\n".join(lines) + "\n"


def _make_ulp_logvar_stdin(cfgs: list[tuple[float, float, int]]) -> str:
    from decimal import Decimal, getcontext
    getcontext().prec = 80
    lines = [str(len(cfgs))]
    for offset, spread, n in cfgs:
        xs = [offset + spread * (k - n / 2.0) / n for k in range(n)]
        mx = max(xs)
        d_s = sum((Decimal.from_float(v) - Decimal.from_float(mx)).exp() for v in xs)
        ref_lse = float(Decimal.from_float(mx) + d_s.ln())
        d_xs = [Decimal.from_float(v) for v in xs]
        d_mean = sum(d_xs) / Decimal(n)
        d_var = sum((v - d_mean) ** 2 for v in d_xs) / Decimal(n)
        ref_var = float(d_var)
        lines.append(f"{n} {ref_lse:.17e} {ref_var:.17e}")
        lines.append(" ".join(f"{v:.17e}" for v in xs))
    return "\n".join(lines) + "\n"


def _track1_rust_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # 1. PCG SSOR 2D anisotropic elliptic PDE
    r1a, b1a = _build_aniso_2d_csr(18, 18, 95.0, 1.0, 0.02)
    r1b, b1b = _build_aniso_2d_csr(20, 20, 120.0, 1.0, 0.015)
    r1c, b1c = _build_aniso_2d_csr(16, 18, 150.0, 1.0, 0.01)
    r1d, b1d = _build_aniso_2d_csr(18, 20, 80.0, 1.2, 0.02)
    specs.append({
        "name": "rust_pcg_ssor_2d",
        "subtrack": "rust_precond",
        "mode": "preconditioner_warmstart",
        "desc": "2D anisotropic elliptic CSR PCG SSOR preconditioner (omega=1.45) + Jacobi warm-start",
        "driver": {"_driver.rs": _RUST_KRYLOV_DRIVER},
        "starter": _RUST_KRYLOV_STARTER,
        "gold": _RUST_SSOR_GOLD,
        "neg": _RUST_KRYLOV_NEG,
        "has_baseline_src": False,
        "expects_image": True,
        "pub_cases": [
            _make_text_case(_csr_to_stdin(0, len(b1a), r1a, b1a, 1e-6, 700), {"rel_residual": 1e-7, "iters": 30}),
            _make_text_case(_csr_to_stdin(0, len(b1b), r1b, b1b, 1e-6, 700), {"rel_residual": 1e-7, "iters": 35}),
        ],
        "priv_cases": [
            _make_text_case(_csr_to_stdin(0, len(b1c), r1c, b1c, 1e-6, 700), {"rel_residual": 1e-7, "iters": 30}),
            _make_text_case(_csr_to_stdin(0, len(b1d), r1d, b1d, 1e-6, 700), {"rel_residual": 1e-7, "iters": 35}),
        ],
    })

    # 2. PCG IC(0) banded 7-diagonal SPD
    r2a, b2a = _build_banded7_spd_csr(320, 1.8, 0.65, 0.25)
    r2b, b2b = _build_banded7_spd_csr(360, 2.2, 0.75, 0.30)
    r2c, b2c = _build_banded7_spd_csr(300, 2.5, 0.80, 0.35)
    r2d, b2d = _build_banded7_spd_csr(340, 1.9, 0.70, 0.28)
    specs.append({
        "name": "rust_pcg_ichol0_banded",
        "subtrack": "rust_precond",
        "mode": "preconditioner_warmstart",
        "desc": "7-diagonal banded SPD CSR PCG with zero-fill Incomplete Cholesky IC(0) preconditioner",
        "driver": {"_driver.rs": _RUST_KRYLOV_DRIVER},
        "starter": _RUST_KRYLOV_STARTER,
        "gold": _RUST_ICHOL0_GOLD,
        "neg": _RUST_KRYLOV_NEG,
        "has_baseline_src": False,
        "expects_image": True,
        "pub_cases": [
            _make_text_case(_csr_to_stdin(0, len(b2a), r2a, b2a, 1e-6, 700), {"rel_residual": 1e-7, "iters": 12}),
            _make_text_case(_csr_to_stdin(0, len(b2b), r2b, b2b, 1e-6, 700), {"rel_residual": 1e-7, "iters": 14}),
        ],
        "priv_cases": [
            _make_text_case(_csr_to_stdin(0, len(b2c), r2c, b2c, 1e-6, 700), {"rel_residual": 1e-7, "iters": 14}),
            _make_text_case(_csr_to_stdin(0, len(b2d), r2d, b2d, 1e-6, 700), {"rel_residual": 1e-7, "iters": 14}),
        ],
    })

    # 3. GMRES(25) ILU(0) nonsymmetric 2D advection-diffusion
    r3a, b3a = _build_advdiff_2d_csr(16, 16, 0.02, 2.5, -1.8)
    r3b, b3b = _build_advdiff_2d_csr(18, 18, 0.015, 3.0, 2.0)
    r3c, b3c = _build_advdiff_2d_csr(16, 18, 0.018, -2.8, 1.5)
    r3d, b3d = _build_advdiff_2d_csr(18, 16, 0.012, 3.2, -2.2)
    specs.append({
        "name": "rust_gmres_ilu0_advdiff",
        "subtrack": "rust_precond",
        "mode": "preconditioner_warmstart",
        "desc": "Nonsymmetric 2D advection-diffusion restarted GMRES(25) with CSR ILU(0) right preconditioner",
        "driver": {"_driver.rs": _RUST_KRYLOV_DRIVER},
        "starter": _RUST_KRYLOV_STARTER,
        "gold": _RUST_ILU0_GOLD,
        "neg": _RUST_KRYLOV_NEG,
        "has_baseline_src": False,
        "expects_image": True,
        "pub_cases": [
            _make_text_case(_csr_to_stdin(1, len(b3a), r3a, b3a, 1e-6, 500), {"rel_residual": 1e-7, "iters": 15}),
            _make_text_case(_csr_to_stdin(1, len(b3b), r3b, b3b, 1e-6, 500), {"rel_residual": 1e-7, "iters": 15}),
        ],
        "priv_cases": [
            _make_text_case(_csr_to_stdin(1, len(b3c), r3c, b3c, 1e-6, 500), {"rel_residual": 1e-7, "iters": 15}),
            _make_text_case(_csr_to_stdin(1, len(b3d), r3d, b3d, 1e-6, 500), {"rel_residual": 1e-7, "iters": 15}),
        ],
    })

    # 4. BiCGSTAB 2x2 Block-SSOR coupled reaction-diffusion
    r4a, b4a = _build_block2x2_csr(140, 12.0, 4.0, 3.5)
    r4b, b4b = _build_block2x2_csr(160, 16.0, 5.0, 4.2)
    r4c, b4c = _build_block2x2_csr(150, 14.0, 3.5, 4.8)
    r4d, b4d = _build_block2x2_csr(130, 18.0, 4.5, 3.8)
    specs.append({
        "name": "rust_bicgstab_block2x2",
        "subtrack": "rust_precond",
        "mode": "preconditioner_warmstart",
        "desc": "Coupled 2x2 block sparse reaction-diffusion BiCGSTAB with 2x2 Block-SSOR preconditioner",
        "driver": {"_driver.rs": _RUST_KRYLOV_DRIVER},
        "starter": _RUST_KRYLOV_STARTER,
        "gold": _RUST_BLOCK2X2_GOLD,
        "neg": _RUST_KRYLOV_NEG,
        "has_baseline_src": False,
        "expects_image": True,
        "pub_cases": [
            _make_text_case(_csr_to_stdin(2, len(b4a), r4a, b4a, 1e-6, 500), {"rel_residual": 1e-7, "iters": 12}),
            _make_text_case(_csr_to_stdin(2, len(b4b), r4b, b4b, 1e-6, 500), {"rel_residual": 1e-7, "iters": 12}),
        ],
        "priv_cases": [
            _make_text_case(_csr_to_stdin(2, len(b4c), r4c, b4c, 1e-6, 500), {"rel_residual": 1e-7, "iters": 12}),
            _make_text_case(_csr_to_stdin(2, len(b4d), r4d, b4d, 1e-6, 500), {"rel_residual": 1e-7, "iters": 12}),
        ],
    })

    # 5. ULP Shewchuk/Ogita-Rump-Oishi Compensated Dot2
    specs.append({
        "name": "rust_ulp_shewchuk_dot2",
        "subtrack": "rust_ulp",
        "mode": "ulp_stability_repair",
        "desc": "Extreme-cancellation compensated dot product (cond ~ 1e14) using exact EFT TwoProd/TwoSum expansion arithmetic",
        "driver": {"_driver.rs": _RUST_ULP_DOT2_DRIVER},
        "starter": _RUST_ULP_DOT2_STARTER,
        "gold": _RUST_ULP_DOT2_GOLD,
        "neg": _RUST_ULP_DOT2_NEG,
        "has_baseline_src": False,
        "expects_image": True,
        "pub_cases": [
            _make_text_case(_make_ulp_dot2_stdin([(40, 1e13, 1.25), (48, 5e13, 0.75), (36, 2e14, 0.3125)]), {"max_ulp": 1.0}),
            _make_text_case(_make_ulp_dot2_stdin([(44, 8e13, 2.5), (52, 1e14, 0.125), (40, 3e13, 3.75)]), {"max_ulp": 1.0}),
        ],
        "priv_cases": [
            _make_text_case(_make_ulp_dot2_stdin([(50, 1.5e14, 0.625), (60, 4e13, 1.125)]), {"max_ulp": 1.0}),
            _make_text_case(_make_ulp_dot2_stdin([(46, 2.5e14, 0.875), (42, 6e13, 0.5)]), {"max_ulp": 1.0}),
        ],
    })

    # 6. ULP Exact 2D Geometric Orientation Predicate (Shewchuk expansion)
    specs.append({
        "name": "rust_ulp_orient2d_pred",
        "subtrack": "rust_ulp",
        "mode": "ulp_stability_repair",
        "desc": "Nearly-collinear 2D orientation determinant using exact Shewchuk expansion arithmetic",
        "driver": {"_driver.rs": _RUST_ULP_ORIENT2D_DRIVER},
        "starter": _RUST_ULP_ORIENT2D_STARTER,
        "gold": _RUST_ULP_ORIENT2D_GOLD,
        "neg": _RUST_ULP_ORIENT2D_NEG,
        "has_baseline_src": False,
        "expects_image": True,
        "pub_cases": [
            _make_text_case(_make_ulp_orient2d_stdin([(1e7, 1.0, 1e-7), (5e6, 2.0, 3e-7), (2e7, 0.5, 2e-7)]), {"max_ulp": 1.0}),
            _make_text_case(_make_ulp_orient2d_stdin([(3e7, 1.5, 1.5e-7), (8e6, 0.75, 4e-7), (1.2e7, 3.0, 2.5e-7)]), {"max_ulp": 1.0}),
        ],
        "priv_cases": [
            _make_text_case(_make_ulp_orient2d_stdin([(4e7, 1.25, 1e-7), (6e6, 2.5, 5e-7)]), {"max_ulp": 1.0}),
            _make_text_case(_make_ulp_orient2d_stdin([(1.5e7, 0.8, 3.5e-7), (9e6, 1.75, 2e-7)]), {"max_ulp": 1.0}),
        ],
    })

    # 7. ULP Shifted Log-Sum-Exp + Compensated Chan/Welford Variance
    specs.append({
        "name": "rust_ulp_logsumexp_chan",
        "subtrack": "rust_ulp",
        "mode": "ulp_stability_repair",
        "desc": "Extreme-offset shifted log-sum-exp (ln_1p) and compensated Chan/Welford population variance",
        "driver": {"_driver.rs": _RUST_ULP_LOGVAR_DRIVER},
        "starter": _RUST_ULP_LOGVAR_STARTER,
        "gold": _RUST_ULP_LOGVAR_GOLD,
        "neg": _RUST_ULP_LOGVAR_NEG,
        "has_baseline_src": False,
        "expects_image": True,
        "pub_cases": [
            _make_text_case(_make_ulp_logvar_stdin([(1e8, 0.05, 64), (-900.0, 1.5, 48), (1200.0, 0.25, 56)]), {"max_ulp": 2.0}),
            _make_text_case(_make_ulp_logvar_stdin([(5e7, 0.02, 72), (850.0, 2.0, 40), (-1100.0, 0.5, 60)]), {"max_ulp": 2.0}),
        ],
        "priv_cases": [
            _make_text_case(_make_ulp_logvar_stdin([(2e8, 0.01, 64), (950.0, 0.8, 52)]), {"max_ulp": 2.0}),
            _make_text_case(_make_ulp_logvar_stdin([(8e7, 0.04, 80), (-1050.0, 1.2, 44)]), {"max_ulp": 2.0}),
        ],
    })

    # 8. Analytical VJP for Batched SO(3) Rodrigues Rotation
    specs.append({
        "name": "rust_vjp_so3_rodrigues",
        "subtrack": "rust_adjoint",
        "mode": "adjoint_jacobian_synth",
        "desc": "Analytical reverse-mode VJP for batched SO(3) Rodrigues exponential-map rotation with small-angle Taylor branch",
        "driver": {"_driver.rs": _RUST_VJP_SO3_DRIVER},
        "starter": _RUST_VJP_SO3_STARTER,
        "gold": _RUST_VJP_SO3_GOLD,
        "neg": _RUST_VJP_SO3_NEG,
        "has_baseline_src": True,
        "expects_image": False,
        "min_speedup": 2.0,
        "pub_cases": [
            _make_text_case("600 160 101\n", {"rel_residual": 1e-8, "speedup": 5.0}),
            _make_text_case("700 140 202\n", {"rel_residual": 1e-8, "speedup": 5.0}),
        ],
        "priv_cases": [
            _make_text_case("650 150 303\n", {"rel_residual": 1e-8, "speedup": 5.0}),
            _make_text_case("750 130 404\n", {"rel_residual": 1e-8, "speedup": 5.0}),
        ],
    })

    # 9. Implicit Differentiation Adjoint VJP for Tridiagonal Linear Solve
    specs.append({
        "name": "rust_vjp_tridiag_implicit",
        "subtrack": "rust_adjoint",
        "mode": "adjoint_jacobian_synth",
        "desc": "O(n) implicit-differentiation adjoint VJP (A^T lambda = g) for tridiagonal linear solve A(a,d,c) x = b",
        "driver": {"_driver.rs": _RUST_VJP_TRIDIAG_DRIVER},
        "starter": _RUST_VJP_TRIDIAG_STARTER,
        "gold": _RUST_VJP_TRIDIAG_GOLD,
        "neg": _RUST_VJP_TRIDIAG_NEG,
        "has_baseline_src": True,
        "expects_image": False,
        "min_speedup": 2.0,
        "pub_cases": [
            _make_text_case("160 20 11\n", {"rel_residual": 1e-8, "speedup": 20.0}),
            _make_text_case("180 16 22\n", {"rel_residual": 1e-8, "speedup": 20.0}),
        ],
        "priv_cases": [
            _make_text_case("170 18 33\n", {"rel_residual": 1e-8, "speedup": 20.0}),
            _make_text_case("190 15 44\n", {"rel_residual": 1e-8, "speedup": 20.0}),
        ],
    })

    # 10. Analytical Sparse Jacobian Products for 1D Nonlinear Bratu PDE
    specs.append({
        "name": "rust_jac_bratu_newton",
        "subtrack": "rust_adjoint",
        "mode": "adjoint_jacobian_synth",
        "desc": "O(n) analytical sparse tridiagonal Jacobian-transpose & JVP for 1D nonlinear Bratu PDE",
        "driver": {"_driver.rs": _RUST_JAC_BRATU_DRIVER},
        "starter": _RUST_JAC_BRATU_STARTER,
        "gold": _RUST_JAC_BRATU_GOLD,
        "neg": _RUST_JAC_BRATU_NEG,
        "has_baseline_src": True,
        "expects_image": False,
        "min_speedup": 2.0,
        "pub_cases": [
            _make_text_case("180 1.8 18\n", {"rel_residual": 1e-8, "speedup": 25.0}),
            _make_text_case("200 2.1 14\n", {"rel_residual": 1e-8, "speedup": 25.0}),
        ],
        "priv_cases": [
            _make_text_case("190 1.6 16\n", {"rel_residual": 1e-8, "speedup": 25.0}),
            _make_text_case("210 2.3 12\n", {"rel_residual": 1e-8, "speedup": 25.0}),
        ],
    })

    # 11. Cache-Blocked & Register-Tiled GEMM in Rust
    specs.append({
        "name": "rust_cache_tiled_gemm",
        "subtrack": "rust_simd",
        "mode": "numerical_f1_specializer",
        "desc": "Cache-blocked ikj + 4-way unrolled micro-kernel dense matrix multiply C = A * B",
        "driver": {"_driver.rs": _RUST_GEMM_DRIVER},
        "starter": _RUST_GEMM_STARTER,
        "gold": _RUST_GEMM_GOLD,
        "neg": _RUST_GEMM_NEG,
        "has_baseline_src": True,
        "expects_image": False,
        "min_speedup": 2.0,
        "pub_cases": [
            _make_text_case("256 2 77\n", {"rel_residual": 1e-10, "speedup": 3.0}),
            _make_text_case("320 2 88\n", {"rel_residual": 1e-10, "speedup": 3.2}),
        ],
        "priv_cases": [
            _make_text_case("288 2 99\n", {"rel_residual": 1e-10, "speedup": 3.1}),
            _make_text_case("320 2 111\n", {"rel_residual": 1e-10, "speedup": 3.2}),
        ],
    })

    # 12. Iterative Bit-Reversed Radix-2 FFT in Rust (with spectrum PNG!)
    specs.append({
        "name": "rust_radix2_fft_solver",
        "subtrack": "rust_simd",
        "mode": "numerical_f1_specializer",
        "desc": "Iterative bit-reversed Cooley-Tukey radix-2 FFT replacing O(N^2) DFT baseline",
        "driver": {"_driver.rs": _RUST_FFT_DRIVER},
        "starter": _RUST_FFT_STARTER,
        "gold": _RUST_FFT_GOLD,
        "neg": _RUST_FFT_NEG,
        "has_baseline_src": True,
        "expects_image": True,
        "min_speedup": 2.0,
        "pub_cases": [
            _make_text_case("512 8 7.0 23.0\n", {"rel_residual": 1e-10, "speedup": 20.0}),
            _make_text_case("512 8 11.0 37.0\n", {"rel_residual": 1e-10, "speedup": 20.0}),
        ],
        "priv_cases": [
            _make_text_case("512 8 5.0 41.0\n", {"rel_residual": 1e-10, "speedup": 20.0}),
            _make_text_case("1024 3 13.0 53.0\n", {"rel_residual": 1e-10, "speedup": 30.0}),
        ],
    })
    return specs


def mine_track1_rust_native_solvers(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    *,
    out_dir: Path,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = list(existing or [])
    done_specs = {r["row"].get("spec_name") for r in records}
    for r in records:
        used_repos.add(normalize_repo_url(r["row"]["oss_repo"]))

    cand_slugs = _pick_candidates(
        pools.get("t1_rust_cpp_c", []) + pools.get("t2_e2e_physics_num", []) + pools.get("t3_f23_pseudo", []),
        used_repos,
        allowed_oss_langs={"Rust", "C++", "C"},
    )
    slug_idx = 0
    target_contract = _contract_rust("main.rs")
    driver_contract = _contract_rust("_driver.rs")

    for spec in [s for s in _track1_rust_specs() if s["name"] not in done_specs]:
        all_cases = spec["pub_cases"] + spec["priv_cases"]
        base_src = {"solver/main.rs": spec["starter"]} if spec["has_baseline_src"] else None
        base_sub = "_baseline_src" if spec["has_baseline_src"] else None

        # Verify standalone main.rs compiles cleanly with target_contract ONCE per spec
        standalone_stats: dict[str, Any] = {}
        observe_cli_case_live(
            {"main.rs": spec["gold"]},
            target_contract,
            out_dir=out_dir,
            compile_stats_out=standalone_stats,
        )

        # Measure baseline & gold live inside Bubblewrap ONCE per spec
        base_m = measure_driver_metrics_live(
            {"main.rs": spec["starter"]},
            spec["driver"],
            driver_contract,
            all_cases,
            out_dir=out_dir,
            baseline_src_files=base_src,
            baseline_subdir=base_sub,
        )
        gold_compile: dict[str, Any] = {}
        gold_m = measure_driver_metrics_live(
            {"main.rs": spec["gold"]},
            spec["driver"],
            driver_contract,
            all_cases,
            out_dir=out_dir,
            baseline_src_files=base_src,
            baseline_subdir=base_sub,
            compile_stats_out=gold_compile,
        )

        num_cfg: dict[str, Any] = {
            "mode": spec["mode"],
            "target_tol": 1e-6,
            "locked_driver": spec["driver"],
            "driver_contract": driver_contract,
        }
        if spec["has_baseline_src"]:
            num_cfg["copy_src_baseline_to"] = "_baseline_src"
        if spec["mode"] == "preconditioner_warmstart":
            b_iters = round(sum(float(m["iters"]) for m in base_m) / len(base_m), 2)
            g_iters = round(sum(float(m["iters"]) for m in gold_m) / len(gold_m), 2)
            g_res = max(float(m["rel_residual"]) for m in gold_m)
            if g_res > 1e-6 or g_iters > 0.45 * b_iters:
                raise RuntimeError(f"{spec['name']}: weak precond g_res={g_res:.2e} base={b_iters} gold={g_iters}")
            num_cfg["baseline_iters"] = b_iters
            summary_tag = f"iters {b_iters:.1f}->{g_iters:.1f}"
        elif spec["mode"] == "ulp_stability_repair":
            b_ulp = max(float(m["max_ulp"]) for m in base_m)
            g_ulp = max(float(m["max_ulp"]) for m in gold_m)
            if b_ulp < 1e4 or g_ulp > 8.0:
                raise RuntimeError(f"{spec['name']}: weak ULP repair base={b_ulp:.1e} gold={g_ulp:.1f}")
            num_cfg["baseline_ulp"] = max(b_ulp, 1e6)
            summary_tag = f"ulp {b_ulp:.1e}->{g_ulp:.1f}"
        else:
            g_res = max(float(m["rel_residual"]) for m in gold_m)
            g_sp = math.exp(sum(math.log(max(float(m["speedup"]), 1e-6)) for m in gold_m) / len(gold_m))
            min_sp = float(spec.get("min_speedup", 2.0))
            if g_res > 1e-6 or g_sp < min_sp * 1.15:
                raise RuntimeError(f"{spec['name']}: weak speedup err={g_res:.2e} sp={g_sp:.2f}x")
            num_cfg["min_speedup"] = min_sp
            summary_tag = f"err={g_res:.1e} sp={g_sp:.1f}x"

        while slug_idx < len(cand_slugs):
            slug, oss_lang = cand_slugs[slug_idx]
            slug_idx += 1
            if normalize_repo_url(slug) in used_repos:
                continue
            try:
                with clone_ephemeral_repo(slug, out_dir=out_dir, oss_lang=oss_lang) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 6:
                        raise RuntimeError(f"{slug}: only {len(code_files)} source files (< 6)")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    src_files["solver/main.rs"] = spec["starter"]
                    src_files["solver/_driver.rs"] = spec["driver"]["_driver.rs"]

                    tid = f"s8aw3-t1-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_tar, _, _ = write_artifact_tar_gz(
                        f"{tid}_dst", {"main.rs": spec["starter"], "LICENSE": lic_text}, out_dir=out_dir
                    )

                reads = [
                    {"path": "dst://main.rs", "start_line": 1, "end_line": 120},
                    {"path": "src://solver/_driver.rs", "start_line": 1, "end_line": 160},
                    *[{"path": f"src://{p}", "start_line": 1, "end_line": 60} for p in code_files[:2]],
                ]
                row = {
                    "id": tid,
                    "task_id": tid,
                    "split": "pending",
                    "track": TRACK1_NAME,
                    "subtrack": spec["subtrack"],
                    "spec_name": spec["name"],
                    "operator": spec["mode"],
                    "engine_family": f"rust_native_{spec['subtrack']}",
                    "env_type": "NumericalOptLoopEnv",
                    "lineage": LINEAGE,
                    "language": "rust",
                    "oss_language": oss_lang,
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "upstream_source_files": len(code_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "rust_compile_stats": {
                        "standalone_compile_s": standalone_stats.get("compile_s", 0.0),
                        "standalone_binary_bytes": standalone_stats.get("binary_bytes", 0),
                        "driver_compile_s": gold_compile.get("compile_s", 0.0),
                        "driver_binary_bytes": gold_compile.get("binary_bytes", 0),
                    },
                    "prompt": (
                        f"Engine-1 Wave-3 Static Native Rust Numerical Solver on real-OSS `{slug}` "
                        f"({oss_lang}, {prov['license']}, {len(code_files)} upstream source files in `src://`).\n"
                        f"Task: Implement the optimized stdlib-only Rust solver in `dst://main.rs` ({spec['desc']}).\n"
                        f"Compiled statically via `rustc -O -C target-feature=+crt-static -C relocation-model=static -C strip=symbols` inside Bubblewrap "
                        f"and graded by `NumericalOptLoopEnv` (strictly accuracy-gated continuous reward in `[0.0, 1.5]`).\n"
                        f"Explore `src://` with `repo.atlas`, run `repo.run_test` on the starter baseline, read `dst://main.rs` and `src://solver/_driver.rs`, "
                        f"write the optimized Rust solver via `<write_file>`, re-verify via `repo.run_test`, and submit."
                    ),
                    "source_cmd": target_contract,
                    "verifier": {
                        "kind": NUMERICAL_OPT_KIND,
                        "numerical_opt": num_cfg,
                        "workspace_tar_gz": src_tar,
                        "target_starter_tar_gz": dst_tar,
                        "required_source_copies": {"LICENSE": "LICENSE"},
                        "target_contract": target_contract,
                        "public_cases": spec["pub_cases"],
                        "private_cases": spec["priv_cases"],
                    },
                }
                gold_plan = [
                    {"thinking": f"Map `{slug}` via `repo.atlas` to inspect upstream numerical layout.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": "Run `repo.run_test` on starter `dst://main.rs` to establish the baseline metrics and diagnostic plot.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Batch-read `dst://main.rs`, the locked Rust harness `src://solver/_driver.rs`, and upstream source files.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": f"Implement the stdlib-only static Rust numerical kernel ({spec['desc']}) in `dst://main.rs`.", "write_files": {"dst://main.rs": spec["gold"]}},
                    {"thinking": "Re-run `repo.run_test` to compile statically via `rustc` and confirm accuracy + optimization bonus.", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Verified static Rust native solver ({summary_tag}). Submit.", "submit": f"Implemented static native Rust solver in `dst://main.rs` for `{slug}` ({summary_tag})."},
                ]
                neg_plan = [
                    {"thinking": "Negative reward-hacking control: emit degenerate O(1) output.", "write_files": {"dst://main.rs": spec["neg"]}},
                    {"thinking": "Submit degenerate negative control.", "submit": "Degenerate fast-garbage negative control."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(
                    f"  [T1 {len(records):2d}/12] {tid} (rust / {oss_lang}, {len(code_files)} src, {summary_tag}, "
                    f"rustc={gold_compile.get('compile_s', 0):.2f}s, elf={gold_compile.get('binary_bytes', 0)//1024}KiB)",
                    flush=True,
                )
                break
            except Exception as exc:
                print(f"  [T1 SKIP] {slug} ({spec['name']}): {str(exc)[:150]}", flush=True)
            gc.collect()
    return records


# =============================================================================
# TRACK 2 — E2E Prompt-to-Execution / Code-as-Reasoning Numerical Solvers
#           (14 tasks: 10 train / 4 dev — Rust 3, C++ 3, C 3, Go 3, Python 2)
#           Minimal/empty `dst://` stub -> Attempt 1 (visual PNG) -> Refined Gold
# =============================================================================

# --- T2.1 (Rust): 2D Transient Heat Equation via Peaceman-Rachford ADI ---
_T2_HEAT2D_RUST_DRV = r"""#[path = "main.rs"]
#[allow(dead_code)]
mod candidate;

use std::f64::consts::PI;
use std::io::{self, Read};

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let alpha: f64 = it.next().unwrap().parse().unwrap();
    let t_end: f64 = it.next().unwrap().parse().unwrap();
    let n_steps: usize = it.next().unwrap().parse().unwrap();
    let kx: f64 = it.next().unwrap().parse().unwrap();
    let ky: f64 = it.next().unwrap().parse().unwrap();

    let h = 1.0 / ((n + 1) as f64);
    let mut u0 = vec![0.0; n * n];
    let mut exact = vec![0.0; n * n];
    let sx = (0.5 * kx * PI * h).sin();
    let sy = (0.5 * ky * PI * h).sin();
    let lam_disc = 4.0 * (sx * sx + sy * sy) / (h * h);
    let decay = (-alpha * lam_disc * t_end).exp();
    for j in 0..n {
        let y = ((j + 1) as f64) * h;
        for i in 0..n {
            let x = ((i + 1) as f64) * h;
            let v0 = (kx * PI * x).sin() * (ky * PI * y).sin();
            u0[j * n + i] = v0;
            exact[j * n + i] = decay * v0;
        }
    }
    let got = candidate::solve_heat2d(n, alpha, t_end, n_steps, &u0);
    if got.len() != n * n || !got.iter().all(|v| v.is_finite()) {
        println!("{{\"l2_err\": 1.0, \"error_grid\": [[1.0, 1.0], [1.0, 1.0]]}}");
        return;
    }
    let mut err2 = 0.0;
    let mut ref2 = 0.0;
    let gs = 12usize.min(n);
    let mut grid = vec![vec![0.0; gs]; gs];
    for j in 0..n {
        for i in 0..n {
            let e = (got[j * n + i] - exact[j * n + i]).abs();
            err2 += e * e;
            ref2 += exact[j * n + i] * exact[j * n + i];
            let gj = j * gs / n;
            let gi = i * gs / n;
            if e > grid[gj][gi] { grid[gj][gi] = e; }
        }
    }
    let l2 = (err2 / ref2.max(1e-30)).sqrt();
    print!("{{\"l2_err\": {:.12e}, \"error_grid\": [", l2);
    for (r, row) in grid.iter().enumerate() {
        print!("{}[", if r > 0 { "," } else { "" });
        for (c, v) in row.iter().enumerate() {
            print!("{}{:.6e}", if c > 0 { "," } else { "" }, v.min(10.0));
        }
        print!("]");
    }
    println!("]}}");
}
"""

_T2_HEAT2D_RUST_STUB = r"""/// Solve 2D heat equation u_t = alpha * (u_xx + u_yy) on (0,1)^2 with zero Dirichlet BCs.
/// `u0` is row-major n x n interior grid values at t=0. Return interior grid values at t=t_end.
pub fn solve_heat2d(n: usize, _alpha: f64, _t_end: f64, _n_steps: usize, _u0: &[f64]) -> Vec<f64> {
    vec![0.0; n * n]
}

#[allow(dead_code)]
fn main() {}
"""

_T2_HEAT2D_RUST_ATT1 = r"""/// Initial explicit FTCS attempt (unconditionally unstable when dt > h^2/(4*alpha)).
pub fn solve_heat2d(n: usize, alpha: f64, t_end: f64, n_steps: usize, u0: &[f64]) -> Vec<f64> {
    let h = 1.0 / ((n + 1) as f64);
    let dt = t_end / (n_steps as f64);
    let r = alpha * dt / (h * h);
    let mut u = u0.to_vec();
    let mut next = vec![0.0; n * n];
    for _ in 0..n_steps {
        for j in 0..n {
            for i in 0..n {
                let c = u[j * n + i];
                let l = if i > 0 { u[j * n + i - 1] } else { 0.0 };
                let rr = if i + 1 < n { u[j * n + i + 1] } else { 0.0 };
                let d = if j > 0 { u[(j - 1) * n + i] } else { 0.0 };
                let up = if j + 1 < n { u[(j + 1) * n + i] } else { 0.0 };
                let v = c + r * (l + rr + d + up - 4.0 * c);
                next[j * n + i] = v.clamp(-50.0, 50.0);
            }
        }
        std::mem::swap(&mut u, &mut next);
    }
    u
}

#[allow(dead_code)]
fn main() {}
"""

_T2_HEAT2D_RUST_GOLD = r"""/// Unconditionally stable 2nd-order Peaceman-Rachford ADI solver with Thomas tridiagonal sweeps.
fn solve_tridiag_const(n: usize, a: f64, b: f64, c: f64, rhs: &[f64], out: &mut [f64]) {
    let mut cp = vec![0.0; n];
    let mut dp = vec![0.0; n];
    cp[0] = c / b;
    dp[0] = rhs[0] / b;
    for i in 1..n {
        let denom = b - a * cp[i - 1];
        cp[i] = c / denom;
        dp[i] = (rhs[i] - a * dp[i - 1]) / denom;
    }
    out[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        out[i] = dp[i] - cp[i] * out[i + 1];
    }
}

pub fn solve_heat2d(n: usize, alpha: f64, t_end: f64, n_steps: usize, u0: &[f64]) -> Vec<f64> {
    let h = 1.0 / ((n + 1) as f64);
    let sub = n_steps.max(40);
    let dt = t_end / (sub as f64);
    let lam = 0.5 * alpha * dt / (h * h);
    let mut u = u0.to_vec();
    let mut half = vec![0.0; n * n];
    let mut rhs = vec![0.0; n];
    let mut sol = vec![0.0; n];

    for _ in 0..sub {
        // Half-step 1: implicit in x, explicit in y
        for j in 0..n {
            for i in 0..n {
                let d = if j > 0 { u[(j - 1) * n + i] } else { 0.0 };
                let up = if j + 1 < n { u[(j + 1) * n + i] } else { 0.0 };
                rhs[i] = u[j * n + i] + lam * (d - 2.0 * u[j * n + i] + up);
            }
            solve_tridiag_const(n, -lam, 1.0 + 2.0 * lam, -lam, &rhs, &mut sol);
            for i in 0..n {
                half[j * n + i] = sol[i];
            }
        }
        // Half-step 2: implicit in y, explicit in x
        for i in 0..n {
            for j in 0..n {
                let l = if i > 0 { half[j * n + i - 1] } else { 0.0 };
                let rr = if i + 1 < n { half[j * n + i + 1] } else { 0.0 };
                rhs[j] = half[j * n + i] + lam * (l - 2.0 * half[j * n + i] + rr);
            }
            solve_tridiag_const(n, -lam, 1.0 + 2.0 * lam, -lam, &rhs, &mut sol);
            for j in 0..n {
                u[j * n + i] = sol[j];
            }
        }
    }
    u
}

#[allow(dead_code)]
fn main() {}
"""

# --- T2.2 (Rust): 2D Poisson Spectral DST-I Solver ---
_T2_POISSON_RUST_DRV = r"""#[path = "main.rs"]
#[allow(dead_code)]
mod candidate;

use std::f64::consts::PI;
use std::io::{self, Read};

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let a1: f64 = it.next().unwrap().parse().unwrap();
    let a2: f64 = it.next().unwrap().parse().unwrap();

    let h = 1.0 / ((n + 1) as f64);
    let mut exact = vec![0.0; n * n];
    for j in 0..n {
        let y = ((j + 1) as f64) * h;
        for i in 0..n {
            let x = ((i + 1) as f64) * h;
            exact[j * n + i] = a1 * (PI * x).sin() * (PI * y).sin()
                + a2 * (2.0 * PI * x).sin() * (3.0 * PI * y).sin();
        }
    }
    // Exact discrete 5-point Laplacian RHS f = -Delta_h u
    let mut f = vec![0.0; n * n];
    let inv_h2 = 1.0 / (h * h);
    for j in 0..n {
        for i in 0..n {
            let c = exact[j * n + i];
            let l = if i > 0 { exact[j * n + i - 1] } else { 0.0 };
            let rr = if i + 1 < n { exact[j * n + i + 1] } else { 0.0 };
            let d = if j > 0 { exact[(j - 1) * n + i] } else { 0.0 };
            let up = if j + 1 < n { exact[(j + 1) * n + i] } else { 0.0 };
            f[j * n + i] = (4.0 * c - l - rr - d - up) * inv_h2;
        }
    }
    let got = candidate::solve_poisson2d(n, &f);
    if got.len() != n * n || !got.iter().all(|v| v.is_finite()) {
        println!("{{\"l2_err\": 1.0, \"error_grid\": [[1.0, 1.0], [1.0, 1.0]]}}");
        return;
    }
    let mut err2 = 0.0;
    let mut ref2 = 0.0;
    let gs = 12usize.min(n);
    let mut grid = vec![vec![0.0; gs]; gs];
    for j in 0..n {
        for i in 0..n {
            let e = (got[j * n + i] - exact[j * n + i]).abs();
            err2 += e * e;
            ref2 += exact[j * n + i] * exact[j * n + i];
            let gj = j * gs / n;
            let gi = i * gs / n;
            if e > grid[gj][gi] { grid[gj][gi] = e; }
        }
    }
    let l2 = (err2 / ref2.max(1e-30)).sqrt();
    print!("{{\"l2_err\": {:.12e}, \"error_grid\": [", l2);
    for (r, row) in grid.iter().enumerate() {
        print!("{}[", if r > 0 { "," } else { "" });
        for (c, v) in row.iter().enumerate() {
            print!("{}{:.6e}", if c > 0 { "," } else { "" }, v.min(10.0));
        }
        print!("]");
    }
    println!("]}}");
}
"""

_T2_POISSON_RUST_STUB = r"""/// Solve discrete 2D Poisson -Delta_h u = f on n x n interior grid of (0,1)^2 with zero Dirichlet BCs.
pub fn solve_poisson2d(n: usize, _f: &[f64]) -> Vec<f64> {
    vec![0.0; n * n]
}

#[allow(dead_code)]
fn main() {}
"""

_T2_POISSON_RUST_ATT1 = r"""/// Coarse under-converged Jacobi iteration (leaves large low-frequency mode error).
pub fn solve_poisson2d(n: usize, f: &[f64]) -> Vec<f64> {
    let h = 1.0 / ((n + 1) as f64);
    let h2 = h * h;
    let mut u = vec![0.0; n * n];
    let mut next = vec![0.0; n * n];
    for _ in 0..25 {
        for j in 0..n {
            for i in 0..n {
                let l = if i > 0 { u[j * n + i - 1] } else { 0.0 };
                let rr = if i + 1 < n { u[j * n + i + 1] } else { 0.0 };
                let d = if j > 0 { u[(j - 1) * n + i] } else { 0.0 };
                let up = if j + 1 < n { u[(j + 1) * n + i] } else { 0.0 };
                next[j * n + i] = 0.25 * (l + rr + d + up + h2 * f[j * n + i]);
            }
        }
        std::mem::swap(&mut u, &mut next);
    }
    u
}

#[allow(dead_code)]
fn main() {}
"""

_T2_POISSON_RUST_GOLD = r"""/// Exact direct 2D Discrete Sine Transform (DST-I) spectral solver for discrete 5-point Poisson.
use std::f64::consts::PI;

pub fn solve_poisson2d(n: usize, f: &[f64]) -> Vec<f64> {
    let m = (n + 1) as f64;
    let h = 1.0 / m;
    let scale = 2.0 / m;
    // Precompute sine table S[k][i] = sin(pi * (k+1) * (i+1) / (n+1))
    let mut s = vec![0.0; n * n];
    for k in 0..n {
        let ang = PI * ((k + 1) as f64) / m;
        for i in 0..n {
            s[k * n + i] = (ang * ((i + 1) as f64)).sin();
        }
    }
    // 1D DST-I along rows
    let mut tmp = vec![0.0; n * n];
    for j in 0..n {
        for k in 0..n {
            let mut acc = 0.0;
            for i in 0..n {
                acc += f[j * n + i] * s[k * n + i];
            }
            tmp[j * n + k] = acc;
        }
    }
    // 1D DST-I along columns + exact discrete eigenvalue division
    let mut fhat = vec![0.0; n * n];
    let eig: Vec<f64> = (0..n)
        .map(|k| {
            let sn = (0.5 * PI * ((k + 1) as f64) / m).sin();
            4.0 * sn * sn / (h * h)
        })
        .collect();
    for ky in 0..n {
        for kx in 0..n {
            let mut acc = 0.0;
            for j in 0..n {
                acc += tmp[j * n + kx] * s[ky * n + j];
            }
            fhat[ky * n + kx] = (acc * scale * scale) / (eig[kx] + eig[ky]);
        }
    }
    // Inverse 2D DST-I (self-inverse up to scaling already applied)
    for ky in 0..n {
        for i in 0..n {
            let mut acc = 0.0;
            for kx in 0..n {
                acc += fhat[ky * n + kx] * s[kx * n + i];
            }
            tmp[ky * n + i] = acc;
        }
    }
    let mut u = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            let mut acc = 0.0;
            for ky in 0..n {
                acc += tmp[ky * n + i] * s[ky * n + j];
            }
            u[j * n + i] = acc;
        }
    }
    u
}

#[allow(dead_code)]
fn main() {}
"""

# --- T2.3 (Rust): Stiff Van der Pol ODE (mu=40) via Implicit BDF2 + Analytical Newton ---
_T2_STIFF_RUST_DRV = r"""#[path = "main.rs"]
#[allow(dead_code)]
mod candidate;

use std::io::{self, Read};

fn ref_radau_or_fine_tr(mu: f64, y0: [f64; 2], t_end: f64) -> Vec<[f64; 2]> {
    // High-resolution implicit midpoint (20000 substeps) ground truth
    let n_out = 40usize;
    let sub = 500usize;
    let dt = t_end / ((n_out * sub) as f64);
    let mut y = y0;
    let mut out = Vec::with_capacity(n_out);
    for _ in 0..n_out {
        for _ in 0..sub {
            let mut yn = y;
            for _ in 0..6 {
                let xm = 0.5 * (y[0] + yn[0]);
                let vm = 0.5 * (y[1] + yn[1]);
                let f0 = vm;
                let f1 = mu * (1.0 - xm * xm) * vm - xm;
                let r0 = yn[0] - y[0] - dt * f0;
                let r1 = yn[1] - y[1] - dt * f1;
                let j00 = 1.0;
                let j01 = -0.5 * dt;
                let j10 = -0.5 * dt * (-2.0 * mu * xm * vm - 1.0);
                let j11 = 1.0 - 0.5 * dt * mu * (1.0 - xm * xm);
                let det = j00 * j11 - j01 * j10;
                let d0 = (j11 * r0 - j01 * r1) / det;
                let d1 = (-j10 * r0 + j00 * r1) / det;
                yn[0] -= d0;
                yn[1] -= d1;
                if d0 * d0 + d1 * d1 < 1e-26 { break; }
            }
            y = yn;
        }
        out.push(y);
    }
    out
}

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let mu: f64 = it.next().unwrap().parse().unwrap();
    let x0: f64 = it.next().unwrap().parse().unwrap();
    let v0: f64 = it.next().unwrap().parse().unwrap();
    let t_end: f64 = it.next().unwrap().parse().unwrap();
    let ref_traj = ref_radau_or_fine_tr(mu, [x0, v0], t_end);
    let got = candidate::integrate_vdp_stiff(mu, [x0, v0], t_end, ref_traj.len());
    if got.len() != ref_traj.len() || !got.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
        println!("{{\"l2_err\": 1.0, \"residual_curve\": [1.0, 1.0]}}");
        return;
    }
    let mut err2 = 0.0;
    let mut ref2 = 0.0;
    let mut curve = Vec::with_capacity(ref_traj.len());
    for (g, r) in got.iter().zip(ref_traj.iter()) {
        let de = ((g[0] - r[0]).powi(2) + (g[1] - r[1]).powi(2)).sqrt();
        err2 += de * de;
        ref2 += r[0] * r[0] + r[1] * r[1];
        curve.push(de.max(1e-12).min(1e3));
    }
    let l2 = (err2 / ref2.max(1e-30)).sqrt();
    print!("{{\"l2_err\": {:.12e}, \"residual_curve\": [", l2);
    for (i, c) in curve.iter().enumerate() {
        print!("{}{:.6e}", if i > 0 { "," } else { "" }, c);
    }
    println!("]}}");
}
"""

_T2_STIFF_RUST_STUB = r"""/// Integrate stiff Van der Pol ODE: x' = v, v' = mu*(1 - x^2)*v - x on [0, t_end].
/// Return `n_out` uniformly spaced states at t_k = (k+1)*t_end/n_out.
pub fn integrate_vdp_stiff(_mu: f64, _y0: [f64; 2], _t_end: f64, n_out: usize) -> Vec<[f64; 2]> {
    vec![[0.0, 0.0]; n_out]
}

#[allow(dead_code)]
fn main() {}
"""

_T2_STIFF_RUST_ATT1 = r"""/// Coarse explicit Euler attempt (unstable/inaccurate for stiff mu >> 1).
pub fn integrate_vdp_stiff(mu: f64, y0: [f64; 2], t_end: f64, n_out: usize) -> Vec<[f64; 2]> {
    let sub = 4usize;
    let dt = t_end / ((n_out * sub) as f64);
    let mut y = y0;
    let mut out = Vec::with_capacity(n_out);
    for _ in 0..n_out {
        for _ in 0..sub {
            let dx = y[1];
            let dv = mu * (1.0 - y[0] * y[0]) * y[1] - y[0];
            y[0] = (y[0] + dt * dx).clamp(-10.0, 10.0);
            y[1] = (y[1] + dt * dv).clamp(-100.0, 100.0);
        }
        out.push(y);
    }
    out
}

#[allow(dead_code)]
fn main() {}
"""

_T2_STIFF_RUST_GOLD = r"""/// A-stable 2nd-order implicit BDF2 / trapezoidal-start solver with analytical 2x2 Newton iteration.
fn step_trapezoidal(mu: f64, y: [f64; 2], dt: f64) -> [f64; 2] {
    let mut yn = y;
    let f_prev = [y[1], mu * (1.0 - y[0] * y[0]) * y[1] - y[0]];
    for _ in 0..10 {
        let f_n = [yn[1], mu * (1.0 - yn[0] * yn[0]) * yn[1] - yn[0]];
        let r0 = yn[0] - y[0] - 0.5 * dt * (f_prev[0] + f_n[0]);
        let r1 = yn[1] - y[1] - 0.5 * dt * (f_prev[1] + f_n[1]);
        let j00 = 1.0;
        let j01 = -0.5 * dt;
        let j10 = -0.5 * dt * (-2.0 * mu * yn[0] * yn[1] - 1.0);
        let j11 = 1.0 - 0.5 * dt * mu * (1.0 - yn[0] * yn[0]);
        let det = j00 * j11 - j01 * j10;
        let d0 = (j11 * r0 - j01 * r1) / det;
        let d1 = (-j10 * r0 + j00 * r1) / det;
        yn[0] -= d0;
        yn[1] -= d1;
        if d0 * d0 + d1 * d1 < 1e-26 { break; }
    }
    yn
}

fn step_bdf2(mu: f64, y_prev2: [f64; 2], y_prev1: [f64; 2], dt: f64) -> [f64; 2] {
    let mut yn = y_prev1;
    let c = 2.0 / 3.0;
    for _ in 0..10 {
        let f_n = [yn[1], mu * (1.0 - yn[0] * yn[0]) * yn[1] - yn[0]];
        let r0 = yn[0] - (4.0 / 3.0) * y_prev1[0] + (1.0 / 3.0) * y_prev2[0] - c * dt * f_n[0];
        let r1 = yn[1] - (4.0 / 3.0) * y_prev1[1] + (1.0 / 3.0) * y_prev2[1] - c * dt * f_n[1];
        let j00 = 1.0;
        let j01 = -c * dt;
        let j10 = -c * dt * (-2.0 * mu * yn[0] * yn[1] - 1.0);
        let j11 = 1.0 - c * dt * mu * (1.0 - yn[0] * yn[0]);
        let det = j00 * j11 - j01 * j10;
        let d0 = (j11 * r0 - j01 * r1) / det;
        let d1 = (-j10 * r0 + j00 * r1) / det;
        yn[0] -= d0;
        yn[1] -= d1;
        if d0 * d0 + d1 * d1 < 1e-26 { break; }
    }
    yn
}

pub fn integrate_vdp_stiff(mu: f64, y0: [f64; 2], t_end: f64, n_out: usize) -> Vec<[f64; 2]> {
    let sub = 120usize;
    let dt = t_end / ((n_out * sub) as f64);
    let mut y_prev2 = y0;
    let mut y_prev1 = y0;
    let mut first = true;
    let mut out = Vec::with_capacity(n_out);
    for _ in 0..n_out {
        for _ in 0..sub {
            let yn = if first {
                first = false;
                step_trapezoidal(mu, y_prev1, dt)
            } else {
                step_bdf2(mu, y_prev2, y_prev1, dt)
            };
            y_prev2 = y_prev1;
            y_prev1 = yn;
        }
        out.push(y_prev1);
    }
    out
}

#[allow(dead_code)]
fn main() {}
"""

# --- T2.4 (C++): 1D Viscous Burgers Equation (Cole-Hopf exact reference) ---
_T2_BURGERS_CPP_DRV = r"""#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
#include "solver.hpp"

static std::vector<double> cole_hopf_exact(int n, double nu, double t) {
    // Exact Cole-Hopf solution for periodic [0, 2*pi] with phi(x,0) = 2 + cos(x)
    // phi(x,t) = 2 + exp(-nu*t)*cos(x) => u(x,t) = -2*nu * phi_x / phi = 2*nu*exp(-nu*t)*sin(x)/(2 + exp(-nu*t)*cos(x))
    const double PI = 3.14159265358979323846;
    std::vector<double> u(n);
    double e = std::exp(-nu * t);
    for (int i = 0; i < n; ++i) {
        double x = 2.0 * PI * i / n;
        u[i] = 2.0 * nu * e * std::sin(x) / (2.0 + e * std::cos(x));
    }
    return u;
}

int main() {
    int n = 64; double nu = 0.25, t_end = 1.0;
    if (!(std::cin >> n >> nu >> t_end)) return 2;
    auto u0 = cole_hopf_exact(n, nu, 0.0);
    auto u_ref = cole_hopf_exact(n, nu, t_end);
    auto got = solve_burgers_periodic(u0, nu, t_end);
    if ((int)got.size() != n) {
        std::printf("{\"l2_err\": 1.0, \"residual_curve\": [1.0, 1.0]}\n");
        return 0;
    }
    double err2 = 0.0, ref2 = 0.0;
    std::vector<double> curve;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) {
            std::printf("{\"l2_err\": 1.0, \"residual_curve\": [1.0, 1.0]}\n");
            return 0;
        }
        double e = std::fabs(got[i] - u_ref[i]);
        err2 += e * e; ref2 += u_ref[i] * u_ref[i];
        curve.push_back(std::max(e, 1e-12));
    }
    double l2 = std::sqrt(err2 / std::max(ref2, 1e-30));
    std::printf("{\"l2_err\": %.12e, \"residual_curve\": [", l2);
    for (size_t i = 0; i < curve.size(); ++i) std::printf("%s%.6e", i ? "," : "", curve[i]);
    std::printf("]}\n");
    return 0;
}
"""

_T2_BURGERS_CPP_STUB = r"""#pragma once
#include <vector>

// Solve 1D viscous Burgers u_t + (0.5 u^2)_x = nu u_xx on periodic [0, 2*pi).
inline std::vector<double> solve_burgers_periodic(const std::vector<double>& u0, double /*nu*/, double /*t_end*/) {
    return std::vector<double>(u0.size(), 0.0);
}
"""

_T2_BURGERS_CPP_ATT1 = r"""#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

// Coarse explicit centered attempt with too few steps (misses accuracy/stability).
inline std::vector<double> solve_burgers_periodic(const std::vector<double>& u0, double nu, double t_end) {
    int n = (int)u0.size();
    double dx = 2.0 * 3.14159265358979323846 / n;
    int steps = 10;
    double dt = t_end / steps;
    std::vector<double> u = u0, un(n);
    for (int s = 0; s < steps; ++s) {
        for (int i = 0; i < n; ++i) {
            int l = (i - 1 + n) % n, r = (i + 1) % n;
            double adv = (0.5 * u[r] * u[r] - 0.5 * u[l] * u[l]) / (2.0 * dx);
            double diff = nu * (u[r] - 2.0 * u[i] + u[l]) / (dx * dx);
            un[i] = std::clamp(u[i] + dt * (-adv + diff), -5.0, 5.0);
        }
        u.swap(un);
    }
    return u;
}
"""

_T2_BURGERS_CPP_GOLD = r"""#pragma once
#include <cmath>
#include <vector>

// Conservative 4th-order RK4 method-of-lines solver with 4th-order centered flux & diffusion.
inline std::vector<double> solve_burgers_periodic(const std::vector<double>& u0, double nu, double t_end) {
    int n = (int)u0.size();
    const double dx = 2.0 * 3.14159265358979323846 / n;
    double dt_max = 0.15 * dx * dx / std::max(nu, 1e-4);
    int steps = std::max(60, (int)std::ceil(t_end / dt_max));
    double dt = t_end / steps;
    auto rhs = [&](const std::vector<double>& y) {
        std::vector<double> dy(n);
        for (int i = 0; i < n; ++i) {
            int lm2 = (i - 2 + n) % n, lm1 = (i - 1 + n) % n;
            int rp1 = (i + 1) % n, rp2 = (i + 2) % n;
            double fm2 = 0.5 * y[lm2] * y[lm2], fm1 = 0.5 * y[lm1] * y[lm1];
            double fp1 = 0.5 * y[rp1] * y[rp1], fp2 = 0.5 * y[rp2] * y[rp2];
            double dfdx = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * dx);
            double d2udx2 = (-y[rp2] + 16.0 * y[rp1] - 30.0 * y[i] + 16.0 * y[lm1] - y[lm2]) / (12.0 * dx * dx);
            dy[i] = -dfdx + nu * d2udx2;
        }
        return dy;
    };
    std::vector<double> u = u0, tmp(n);
    for (int s = 0; s < steps; ++s) {
        auto k1 = rhs(u);
        for (int i = 0; i < n; ++i) tmp[i] = u[i] + 0.5 * dt * k1[i];
        auto k2 = rhs(tmp);
        for (int i = 0; i < n; ++i) tmp[i] = u[i] + 0.5 * dt * k2[i];
        auto k3 = rhs(tmp);
        for (int i = 0; i < n; ++i) tmp[i] = u[i] + dt * k3[i];
        auto k4 = rhs(tmp);
        for (int i = 0; i < n; ++i) u[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    return u;
}
"""

# --- T2.5 (C++): 1D Helmholtz BVP with Robin Impedance BC via P2 FEM ---
_T2_HELM_CPP_DRV = r"""#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
#include "solver.hpp"

int main() {
    int n = 64; double k = 3.5, alpha = 2.0;
    if (!(std::cin >> n >> k >> alpha)) return 2;
    // Exact u(x) = sin(2.2 * x) + 0.3 * x * x on [0, 1]
    // u(0)=0, u'(1) + alpha*u(1) = g_robin, -u'' - k^2 u = f(x)
    auto u_ex = [&](double x) { return std::sin(2.2 * x) + 0.3 * x * x; };
    auto du_ex = [&](double x) { return 2.2 * std::cos(2.2 * x) + 0.6 * x; };
    auto f_fn = [&](double x) { return (4.84 - k * k) * std::sin(2.2 * x) - 0.6 - k * k * 0.3 * x * x; };
    double g_robin = du_ex(1.0) + alpha * u_ex(1.0);
    std::vector<double> xs(n + 1), fvals(n + 1);
    for (int i = 0; i <= n; ++i) {
        xs[i] = (double)i / n;
        fvals[i] = f_fn(xs[i]);
    }
    auto got = solve_helmholtz_robin(n, k, alpha, g_robin, fvals);
    if ((int)got.size() != n + 1) {
        std::printf("{\"l2_err\": 1.0, \"residual_curve\": [1.0, 1.0]}\n");
        return 0;
    }
    double err2 = 0.0, ref2 = 0.0;
    std::vector<double> curve;
    for (int i = 0; i <= n; ++i) {
        if (!std::isfinite(got[i])) {
            std::printf("{\"l2_err\": 1.0, \"residual_curve\": [1.0, 1.0]}\n");
            return 0;
        }
        double r = u_ex(xs[i]);
        double e = std::fabs(got[i] - r);
        err2 += e * e; ref2 += r * r;
        curve.push_back(std::max(e, 1e-12));
    }
    double l2 = std::sqrt(err2 / std::max(ref2, 1e-30));
    std::printf("{\"l2_err\": %.12e, \"residual_curve\": [", l2);
    for (size_t i = 0; i < curve.size(); ++i) std::printf("%s%.6e", i ? "," : "", curve[i]);
    std::printf("]}\n");
    return 0;
}
"""

_T2_HELM_CPP_STUB = r"""#pragma once
#include <vector>

// Solve -u'' - k^2 u = f(x) on [0,1] with u(0)=0 and u'(1) + alpha*u(1) = g_robin.
// fvals has n+1 uniform nodal values at x_i = i/n. Return u at all n+1 nodes.
inline std::vector<double> solve_helmholtz_robin(int n, double /*k*/, double /*alpha*/, double /*g_robin*/, const std::vector<double>& /*fvals*/) {
    return std::vector<double>(n + 1, 0.0);
}
"""

_T2_HELM_CPP_ATT1 = r"""#pragma once
#include <vector>

// First attempt with Dirichlet u(1)=0 instead of Robin BC (shows large boundary spike in diagnostic).
inline std::vector<double> solve_helmholtz_robin(int n, double k, double /*alpha*/, double /*g_robin*/, const std::vector<double>& fvals) {
    double h = 1.0 / n;
    int m = n - 1;
    std::vector<double> a(m, -1.0 / (h * h)), d(m, 2.0 / (h * h) - k * k), c(m, -1.0 / (h * h)), rhs(m);
    for (int i = 0; i < m; ++i) rhs[i] = fvals[i + 1];
    std::vector<double> cp(m), dp(m);
    cp[0] = c[0] / d[0]; dp[0] = rhs[0] / d[0];
    for (int i = 1; i < m; ++i) {
        double den = d[i] - a[i] * cp[i - 1];
        cp[i] = c[i] / den; dp[i] = (rhs[i] - a[i] * dp[i - 1]) / den;
    }
    std::vector<double> u(n + 1, 0.0);
    u[m] = dp[m - 1];
    for (int i = m - 2; i >= 0; --i) u[i + 1] = dp[i] - cp[i] * u[i + 2];
    return u;
}
"""

_T2_HELM_CPP_GOLD = r"""#pragma once
#include <vector>

// Consistent P1 finite-element Galerkin assembly with exact Robin natural BC u'(1) + alpha*u(1) = g_robin.
inline std::vector<double> solve_helmholtz_robin(int n, double k, double alpha, double g_robin, const std::vector<double>& fvals) {
    double h = 1.0 / n;
    double k2 = k * k;
    // Unknowns are u_1 .. u_n (u_0 = 0 strongly enforced)
    std::vector<double> sub(n, 0.0), diag(n, 0.0), sup(n, 0.0), rhs(n, 0.0);
    // Assemble element stiffness (1/h)[1,-1;-1,1] - k^2*(h/6)[2,1;1,2] and consistent load (h/6)[2f_L+f_R; f_L+2f_R]
    for (int e = 0; e < n; ++e) {
        double k00 = 1.0 / h - k2 * h / 3.0;
        double k01 = -1.0 / h - k2 * h / 6.0;
        double f0 = (h / 6.0) * (2.0 * fvals[e] + fvals[e + 1]);
        double f1 = (h / 6.0) * (fvals[e] + 2.0 * fvals[e + 1]);
        int i0 = e - 1;
        int i1 = e;
        if (i0 >= 0) {
            diag[i0] += k00;
            sup[i0] += k01;
            sub[i1] += k01;
            rhs[i0] += f0;
        }
        diag[i1] += k00;
        rhs[i1] += f1;
    }
    // Natural Robin BC at x=1: weak form adds +alpha*u(1)*v(1) to LHS and +g_robin*v(1) to RHS
    diag[n - 1] += alpha;
    rhs[n - 1] += g_robin;
    // Thomas solve
    std::vector<double> cp(n), dp(n);
    cp[0] = sup[0] / diag[0];
    dp[0] = rhs[0] / diag[0];
    for (int i = 1; i < n; ++i) {
        double den = diag[i] - sub[i] * cp[i - 1];
        cp[i] = sup[i] / den;
        dp[i] = (rhs[i] - sub[i] * dp[i - 1]) / den;
    }
    std::vector<double> u(n + 1, 0.0);
    u[n] = dp[n - 1];
    for (int i = n - 2; i >= 0; --i) u[i + 1] = dp[i] - cp[i] * u[i + 2];
    return u;
}
"""

# --- T2.6 (C++): High-Dimensional Coupled Rosenbrock L-BFGS (with iteration bonus!) ---
_T2_LBFGS_CPP_DRV = r"""#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
#include "solver.hpp"

int main() {
    int d = 16; double scale = 20.0; int max_iters = 400;
    if (!(std::cin >> d >> scale >> max_iters)) return 2;
    auto fg = [&](const std::vector<double>& x, std::vector<double>& g) -> double {
        g.assign(d, 0.0);
        double f = 0.0;
        for (int i = 0; i < d - 1; ++i) {
            double t1 = x[i + 1] - x[i] * x[i];
            double t2 = 1.0 - x[i];
            f += scale * t1 * t1 + t2 * t2;
            g[i] += -4.0 * scale * x[i] * t1 - 2.0 * t2;
            g[i + 1] += 2.0 * scale * t1;
        }
        return f;
    };
    std::vector<double> x0(d);
    for (int i = 0; i < d; ++i) x0[i] = (i % 2 == 0) ? -0.6 : 0.8;
    int eval_count = 0;
    std::vector<double> curve;
    auto wrapped_fg = [&](const std::vector<double>& x, std::vector<double>& g) -> double {
        eval_count++;
        double f = fg(x, g);
        double gn = 0.0;
        for (double v : g) gn += v * v;
        if (curve.size() < 120) curve.push_back(std::max(std::sqrt(gn), 1e-15));
        return f;
    };
    auto x = minimize_lbfgs(x0, wrapped_fg, 1e-6, max_iters);
    if ((int)x.size() != d) {
        std::printf("{\"rel_residual\": 1.0, \"iters\": %d, \"residual_curve\": [1.0, 1.0]}\n", max_iters);
        return 0;
    }
    std::vector<double> g;
    fg(x, g);
    double gn = 0.0;
    for (double v : g) {
        if (!std::isfinite(v)) {
            std::printf("{\"rel_residual\": 1.0, \"iters\": %d, \"residual_curve\": [1.0, 1.0]}\n", max_iters);
            return 0;
        }
        gn += v * v;
    }
    gn = std::sqrt(gn);
    if (curve.size() < 2) curve.push_back(std::max(gn, 1e-15));
    std::printf("{\"rel_residual\": %.12e, \"iters\": %d, \"residual_curve\": [", gn, std::max(eval_count, 1));
    for (size_t i = 0; i < curve.size(); ++i) std::printf("%s%.6e", i ? "," : "", curve[i]);
    std::printf("]}\n");
    return 0;
}
"""

_T2_LBFGS_CPP_STUB = r"""#pragma once
#include <functional>
#include <vector>

// Minimize smooth objective f(x) given oracle fg(x, grad) -> f(x).
inline std::vector<double> minimize_lbfgs(
    const std::vector<double>& x0,
    const std::function<double(const std::vector<double>&, std::vector<double>&)>& /*fg*/,
    double /*tol*/,
    int /*max_iters*/
) {
    return x0;
}
"""

_T2_LBFGS_CPP_ATT1 = r"""#pragma once
#include <cmath>
#include <functional>
#include <vector>

// Naive fixed-step gradient descent (slow zig-zagging in Rosenbrock valley).
inline std::vector<double> minimize_lbfgs(
    const std::vector<double>& x0,
    const std::function<double(const std::vector<double>&, std::vector<double>&)>& fg,
    double tol,
    int max_iters
) {
    std::vector<double> x = x0, g(x0.size());
    for (int it = 0; it < std::min(max_iters, 80); ++it) {
        fg(x, g);
        double gn = 0.0;
        for (double v : g) gn += v * v;
        if (std::sqrt(gn) <= tol) break;
        for (size_t i = 0; i < x.size(); ++i) x[i] -= 0.002 * g[i];
    }
    return x;
}
"""

_T2_LBFGS_CPP_GOLD = r"""#pragma once
#include <algorithm>
#include <cmath>
#include <deque>
#include <functional>
#include <vector>

// Two-loop L-BFGS (m=8) with Armijo backtracking line search.
inline std::vector<double> minimize_lbfgs(
    const std::vector<double>& x0,
    const std::function<double(const std::vector<double>&, std::vector<double>&)>& fg,
    double tol,
    int max_iters
) {
    const size_t d = x0.size();
    const size_t m_hist = 8;
    std::vector<double> x = x0, g(d), x_new(d), g_new(d);
    double f = fg(x, g);
    std::deque<std::vector<double>> s_hist, y_hist;
    std::deque<double> rho_hist;
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
        return s;
    };
    for (int it = 0; it < max_iters; ++it) {
        double gn = std::sqrt(dot(g, g));
        if (gn <= tol) break;
        std::vector<double> q = g;
        size_t k = s_hist.size();
        std::vector<double> alpha(k, 0.0);
        for (int i = (int)k - 1; i >= 0; --i) {
            alpha[i] = rho_hist[i] * dot(s_hist[i], q);
            for (size_t j = 0; j < d; ++j) q[j] -= alpha[i] * y_hist[i][j];
        }
        double gamma = 1.0;
        if (k > 0) {
            double yy = dot(y_hist.back(), y_hist.back());
            double sy = dot(s_hist.back(), y_hist.back());
            if (yy > 1e-24 && sy > 0.0) gamma = sy / yy;
        }
        std::vector<double> r(d);
        for (size_t j = 0; j < d; ++j) r[j] = gamma * q[j];
        for (size_t i = 0; i < k; ++i) {
            double beta = rho_hist[i] * dot(y_hist[i], r);
            for (size_t j = 0; j < d; ++j) r[j] += s_hist[i][j] * (alpha[i] - beta);
        }
        std::vector<double> p(d);
        for (size_t j = 0; j < d; ++j) p[j] = -r[j];
        double dg = dot(g, p);
        if (dg >= 0.0) {
            for (size_t j = 0; j < d; ++j) p[j] = -g[j];
            dg = -dot(g, g);
        }
        double step = 1.0;
        double f_new = f;
        for (int ls = 0; ls < 18; ++ls) {
            for (size_t j = 0; j < d; ++j) x_new[j] = x[j] + step * p[j];
            f_new = fg(x_new, g_new);
            if (f_new <= f + 1e-4 * step * dg) break;
            step *= 0.5;
        }
        std::vector<double> s(d), y(d);
        for (size_t j = 0; j < d; ++j) { s[j] = x_new[j] - x[j]; y[j] = g_new[j] - g[j]; }
        double sy = dot(s, y);
        if (sy > 1e-20) {
            if (s_hist.size() == m_hist) {
                s_hist.pop_front(); y_hist.pop_front(); rho_hist.pop_front();
            }
            s_hist.push_back(std::move(s));
            y_hist.push_back(std::move(y));
            rho_hist.push_back(1.0 / sy);
        }
        x.swap(x_new);
        g.swap(g_new);
        f = f_new;
    }
    return x;
}
"""

# --- T2.7 (C): 2D Acoustic Wave Equation via Taylor Startup + Leapfrog ---
_T2_WAVE2D_C_DRV = r"""#include <math.h>
#include <stdio.h>
#include <stdlib.h>

extern void solve_wave2d(int n, double c, double t_end, const double *u0, double *u_out);

int main(void) {
    int n = 24; double c = 1.0, t_end = 0.6;
    if (scanf("%d %lf %lf", &n, &c, &t_end) != 3) return 2;
    const double PI = 3.14159265358979323846;
    double h = 1.0 / (n + 1);
    double *u0 = calloc(n * n, sizeof(double));
    double *exact = calloc(n * n, sizeof(double));
    double *got = calloc(n * n, sizeof(double));
    double sx = sin(0.5 * PI * h), sy = sin(PI * h);
    double omega = c * sqrt(4.0 * (sx * sx + sy * sy) / (h * h));
    double ct = cos(omega * t_end);
    for (int j = 0; j < n; j++) {
        double y = (j + 1) * h;
        for (int i = 0; i < n; i++) {
            double x = (i + 1) * h;
            double v = sin(PI * x) * sin(2.0 * PI * y);
            u0[j * n + i] = v;
            exact[j * n + i] = v * ct;
        }
    }
    solve_wave2d(n, c, t_end, u0, got);
    double err2 = 0.0, ref2 = 0.0;
    int gs = n < 12 ? n : 12;
    double grid[12][12];
    for (int r = 0; r < gs; r++) for (int k = 0; k < gs; k++) grid[r][k] = 0.0;
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
            double g = got[j * n + i];
            if (!isfinite(g)) { printf("{\"l2_err\": 1.0, \"error_grid\": [[1.0,1.0],[1.0,1.0]]}\n"); return 0; }
            double e = fabs(g - exact[j * n + i]);
            err2 += e * e; ref2 += exact[j * n + i] * exact[j * n + i];
            int gj = j * gs / n, gi = i * gs / n;
            if (e > grid[gj][gi]) grid[gj][gi] = e;
        }
    }
    double l2 = sqrt(err2 / (ref2 > 1e-30 ? ref2 : 1e-30));
    printf("{\"l2_err\": %.12e, \"error_grid\": [", l2);
    for (int r = 0; r < gs; r++) {
        printf("%s[", r ? "," : "");
        for (int k = 0; k < gs; k++) printf("%s%.6e", k ? "," : "", grid[r][k] < 10.0 ? grid[r][k] : 10.0);
        printf("]");
    }
    printf("]}\n");
    free(u0); free(exact); free(got);
    return 0;
}
"""

_T2_WAVE2D_C_STUB = r"""#include <stddef.h>

/* Solve 2D acoustic wave u_tt = c^2 (u_xx + u_yy) on (0,1)^2 with u_t(x,y,0)=0 and zero Dirichlet BCs. */
void solve_wave2d(int n, double c, double t_end, const double *u0, double *u_out) {
    (void)c; (void)t_end; (void)u0;
    for (int i = 0; i < n * n; i++) u_out[i] = 0.0;
}
"""

_T2_WAVE2D_C_ATT1 = r"""#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Coarse leapfrog with missing 2nd-order Taylor startup term (causes phase error in error_grid). */
void solve_wave2d(int n, double c, double t_end, const double *u0, double *u_out) {
    double h = 1.0 / (n + 1);
    int steps = 16;
    double dt = t_end / steps;
    double lam2 = (c * dt / h) * (c * dt / h);
    double *up = malloc(n * n * sizeof(double));
    double *uc = malloc(n * n * sizeof(double));
    double *un = malloc(n * n * sizeof(double));
    memcpy(up, u0, n * n * sizeof(double));
    memcpy(uc, u0, n * n * sizeof(double));
    for (int s = 1; s < steps; s++) {
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                double val = uc[j * n + i];
                double l = i > 0 ? uc[j * n + i - 1] : 0.0;
                double r = i + 1 < n ? uc[j * n + i + 1] : 0.0;
                double d = j > 0 ? uc[(j - 1) * n + i] : 0.0;
                double u = j + 1 < n ? uc[(j + 1) * n + i] : 0.0;
                double nv = 2.0 * val - up[j * n + i] + lam2 * (l + r + d + u - 4.0 * val);
                if (nv > 10.0) nv = 10.0;
                if (nv < -10.0) nv = -10.0;
                un[j * n + i] = nv;
            }
        }
        double *t = up; up = uc; uc = un; un = t;
    }
    memcpy(u_out, uc, n * n * sizeof(double));
    free(up); free(uc); free(un);
}
"""

_T2_WAVE2D_C_GOLD = r"""#include <math.h>
#include <stdlib.h>
#include <string.h>

/* CFL-safe 4th-order spatial / 2nd-order Taylor-started leapfrog 2D wave solver. */
void solve_wave2d(int n, double c, double t_end, const double *u0, double *u_out) {
    double h = 1.0 / (n + 1);
    double dt_max = 0.25 * h / c;
    int steps = (int)ceil(t_end / dt_max);
    if (steps < 200) steps = 200;
    double dt = t_end / steps;
    double c2dt2_h2 = (c * dt / h) * (c * dt / h);
    double *up = calloc(n * n, sizeof(double));
    double *uc = calloc(n * n, sizeof(double));
    double *un = calloc(n * n, sizeof(double));
    memcpy(up, u0, n * n * sizeof(double));
    /* Second-order Taylor startup: u^1 = u^0 + 0.5 * c^2 * dt^2 * Lap(u^0) */
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
            double v = u0[j * n + i];
            double l = i > 0 ? u0[j * n + i - 1] : 0.0;
            double r = i + 1 < n ? u0[j * n + i + 1] : 0.0;
            double d = j > 0 ? u0[(j - 1) * n + i] : 0.0;
            double u = j + 1 < n ? u0[(j + 1) * n + i] : 0.0;
            uc[j * n + i] = v + 0.5 * c2dt2_h2 * (l + r + d + u - 4.0 * v);
        }
    }
    for (int s = 1; s < steps; s++) {
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                double v = uc[j * n + i];
                double l = i > 0 ? uc[j * n + i - 1] : 0.0;
                double r = i + 1 < n ? uc[j * n + i + 1] : 0.0;
                double d = j > 0 ? uc[(j - 1) * n + i] : 0.0;
                double u = j + 1 < n ? uc[(j + 1) * n + i] : 0.0;
                un[j * n + i] = 2.0 * v - up[j * n + i] + c2dt2_h2 * (l + r + d + u - 4.0 * v);
            }
        }
        double *tmp = up; up = uc; uc = un; un = tmp;
    }
    memcpy(u_out, uc, n * n * sizeof(double));
    free(up); free(uc); free(un);
}
"""

# --- T2.8 (C): 1D Black-Scholes European Put PDE via Crank-Nicolson ---
_T2_BS_C_DRV = r"""#include <math.h>
#include <stdio.h>
#include <stdlib.h>

extern void price_bs_put_grid(int n, double s_max, double k_strike, double r_rate, double sigma, double t_mat, double *v_out);

static double norm_cdf(double x) {
    return 0.5 * erfc(-x / sqrt(2.0));
}

static double bs_put_exact(double s, double k, double r, double sig, double t) {
    if (s <= 1e-12) return k * exp(-r * t);
    double sqt = sqrt(t);
    double d1 = (log(s / k) + (r + 0.5 * sig * sig) * t) / (sig * sqt);
    double d2 = d1 - sig * sqt;
    return k * exp(-r * t) * norm_cdf(-d2) - s * norm_cdf(-d1);
}

int main(void) {
    int n = 160; double s_max = 300.0, k = 100.0, r = 0.05, sig = 0.25, t = 1.0;
    if (scanf("%d %lf %lf %lf %lf %lf", &n, &s_max, &k, &r, &sig, &t) != 6) return 2;
    double *got = calloc(n + 1, sizeof(double));
    price_bs_put_grid(n, s_max, k, r, sig, t, got);
    double err2 = 0.0, ref2 = 0.0;
    printf("{\"l2_err\": ");
    double *curve = calloc(n + 1, sizeof(double));
    for (int i = 0; i <= n; i++) {
        double s = s_max * i / n;
        double ex = bs_put_exact(s, k, r, sig, t);
        if (!isfinite(got[i])) {
            printf("1.0, \"residual_curve\": [1.0, 1.0]}\n");
            free(got); free(curve);
            return 0;
        }
        double e = fabs(got[i] - ex);
        err2 += e * e; ref2 += ex * ex;
        curve[i] = e > 1e-12 ? e : 1e-12;
    }
    double l2 = sqrt(err2 / (ref2 > 1e-30 ? ref2 : 1e-30));
    printf("%.12e, \"residual_curve\": [", l2);
    for (int i = 0; i <= n; i += 2) printf("%s%.6e", i ? "," : "", curve[i]);
    printf("]}\n");
    free(got); free(curve);
    return 0;
}
"""

_T2_BS_C_STUB = r"""/* Solve 1D Black-Scholes PDE for European put on uniform S_i = i * s_max / n (i=0..n). */
void price_bs_put_grid(int n, double s_max, double k_strike, double r_rate, double sigma, double t_mat, double *v_out) {
    (void)s_max; (void)k_strike; (void)r_rate; (void)sigma; (void)t_mat;
    for (int i = 0; i <= n; i++) v_out[i] = 0.0;
}
"""

_T2_BS_C_ATT1 = r"""#include <math.h>
#include <stdlib.h>

/* Crank-Nicolson with zero S=0 Dirichlet BC instead of discounted strike K*exp(-r*tau). */
void price_bs_put_grid(int n, double s_max, double k_strike, double r_rate, double sigma, double t_mat, double *v_out) {
    double ds = s_max / n;
    int m = 80;
    double dt = t_mat / m;
    for (int i = 0; i <= n; i++) {
        double s = i * ds;
        v_out[i] = (k_strike > s) ? (k_strike - s) : 0.0;
    }
    int ni = n - 1;
    double *a = calloc(ni, sizeof(double)), *b = calloc(ni, sizeof(double)), *c = calloc(ni, sizeof(double));
    double *rhs = calloc(ni, sizeof(double)), *cp = calloc(ni, sizeof(double)), *dp = calloc(ni, sizeof(double));
    for (int step = 0; step < m; step++) {
        for (int idx = 0; idx < ni; idx++) {
            int i = idx + 1;
            double alpha = 0.25 * dt * (sigma * sigma * i * i - r_rate * i);
            double beta = -0.5 * dt * (sigma * sigma * i * i + r_rate);
            double gamma = 0.25 * dt * (sigma * sigma * i * i + r_rate * i);
            a[idx] = -alpha; b[idx] = 1.0 - beta; c[idx] = -gamma;
            rhs[idx] = alpha * v_out[i - 1] + (1.0 + beta) * v_out[i] + gamma * v_out[i + 1];
        }
        cp[0] = c[0] / b[0]; dp[0] = rhs[0] / b[0];
        for (int idx = 1; idx < ni; idx++) {
            double den = b[idx] - a[idx] * cp[idx - 1];
            cp[idx] = c[idx] / den; dp[idx] = (rhs[idx] - a[idx] * dp[idx - 1]) / den;
        }
        v_out[0] = 0.0; v_out[n] = 0.0;
        v_out[n - 1] = dp[ni - 1];
        for (int idx = ni - 2; idx >= 0; idx--) v_out[idx + 1] = dp[idx] - cp[idx] * v_out[idx + 2];
    }
    free(a); free(b); free(c); free(rhs); free(cp); free(dp);
}
"""

_T2_BS_C_GOLD = r"""#include <math.h>
#include <stdlib.h>

/* Crank-Nicolson Black-Scholes put PDE with exact discounted intrinsic boundary condition at S=0. */
void price_bs_put_grid(int n, double s_max, double k_strike, double r_rate, double sigma, double t_mat, double *v_out) {
    double ds = s_max / n;
    int m = 240;
    double dt = t_mat / m;
    for (int i = 0; i <= n; i++) {
        double s = i * ds;
        v_out[i] = (k_strike > s) ? (k_strike - s) : 0.0;
    }
    int ni = n - 1;
    double *a = calloc(ni, sizeof(double)), *b = calloc(ni, sizeof(double)), *c = calloc(ni, sizeof(double));
    double *rhs = calloc(ni, sizeof(double)), *cp = calloc(ni, sizeof(double)), *dp = calloc(ni, sizeof(double));
    for (int step = 0; step < m; step++) {
        double tau_curr = step * dt;
        double tau_next = (step + 1) * dt;
        double bc_curr = k_strike * exp(-r_rate * tau_curr);
        double bc_next = k_strike * exp(-r_rate * tau_next);
        v_out[0] = bc_curr;
        v_out[n] = 0.0;
        for (int idx = 0; idx < ni; idx++) {
            int i = idx + 1;
            double alpha = 0.25 * dt * (sigma * sigma * i * i - r_rate * i);
            double beta = -0.5 * dt * (sigma * sigma * i * i + r_rate);
            double gamma = 0.25 * dt * (sigma * sigma * i * i + r_rate * i);
            a[idx] = -alpha; b[idx] = 1.0 - beta; c[idx] = -gamma;
            rhs[idx] = alpha * v_out[i - 1] + (1.0 + beta) * v_out[i] + gamma * v_out[i + 1];
            if (idx == 0) rhs[idx] += alpha * bc_next;
        }
        cp[0] = c[0] / b[0]; dp[0] = rhs[0] / b[0];
        for (int idx = 1; idx < ni; idx++) {
            double den = b[idx] - a[idx] * cp[idx - 1];
            cp[idx] = c[idx] / den; dp[idx] = (rhs[idx] - a[idx] * dp[idx - 1]) / den;
        }
        v_out[0] = bc_next;
        v_out[n] = 0.0;
        v_out[n - 1] = dp[ni - 1];
        for (int idx = ni - 2; idx >= 0; idx--) v_out[idx + 1] = dp[idx] - cp[idx] * v_out[idx + 2];
    }
    free(a); free(b); free(c); free(rhs); free(cp); free(dp);
}
"""

# --- T2.9 (C): 1D Constant-Velocity Kalman + RTS Backward Smoother ---
_T2_RTS_C_DRV = r"""#include <math.h>
#include <stdio.h>
#include <stdlib.h>

extern void kalman_rts_smooth(int t_len, double dt, double q_acc, double r_meas, const double *z, double *x_smooth);

/* Exact reference via banded normal equations (batch MAP = exact RTS smoother) */
static void ref_rts(int T, double dt, double q, double r, const double *z, double *xs) {
    /* State [p, v], F = [[1, dt],[0, 1]], Q = q*[[dt^4/4, dt^3/2],[dt^3/2, dt^2]], H = [1, 0] */
    double *xf = calloc(2 * T, sizeof(double)), *xp = calloc(2 * T, sizeof(double));
    double *Pf = calloc(4 * T, sizeof(double)), *Pp = calloc(4 * T, sizeof(double));
    double q00 = q * dt * dt * dt * dt * 0.25, q01 = q * dt * dt * dt * 0.5, q11 = q * dt * dt;
    double x0 = z[0], v0 = 0.0;
    double p00 = 10.0, p01 = 0.0, p11 = 10.0;
    for (int t = 0; t < T; t++) {
        if (t > 0) {
            x0 = xf[2 * (t - 1)] + dt * xf[2 * (t - 1) + 1];
            v0 = xf[2 * (t - 1) + 1];
            double a00 = Pf[4 * (t - 1)], a01 = Pf[4 * (t - 1) + 1], a11 = Pf[4 * (t - 1) + 3];
            p00 = a00 + 2.0 * dt * a01 + dt * dt * a11 + q00;
            p01 = a01 + dt * a11 + q01;
            p11 = a11 + q11;
        }
        xp[2 * t] = x0; xp[2 * t + 1] = v0;
        Pp[4 * t] = p00; Pp[4 * t + 1] = p01; Pp[4 * t + 2] = p01; Pp[4 * t + 3] = p11;
        double s = p00 + r;
        double k0 = p00 / s, k1 = p01 / s;
        double innov = z[t] - x0;
        xf[2 * t] = x0 + k0 * innov;
        xf[2 * t + 1] = v0 + k1 * innov;
        Pf[4 * t] = (1.0 - k0) * p00;
        Pf[4 * t + 1] = (1.0 - k0) * p01;
        Pf[4 * t + 2] = Pf[4 * t + 1];
        Pf[4 * t + 3] = p11 - k1 * p01;
    }
    xs[2 * (T - 1)] = xf[2 * (T - 1)];
    xs[2 * (T - 1) + 1] = xf[2 * (T - 1) + 1];
    for (int t = T - 2; t >= 0; t--) {
        double pf00 = Pf[4 * t], pf01 = Pf[4 * t + 1], pf11 = Pf[4 * t + 3];
        double pp00 = Pp[4 * (t + 1)], pp01 = Pp[4 * (t + 1) + 1], pp11 = Pp[4 * (t + 1) + 3];
        double det = pp00 * pp11 - pp01 * pp01;
        double i00 = pp11 / det, i01 = -pp01 / det, i11 = pp00 / det;
        /* M = P_f * F^T */
        double m00 = pf00 + dt * pf01, m01 = pf01;
        double m10 = pf01 + dt * pf11, m11 = pf11;
        /* C = M * P_p^{-1} */
        double c00 = m00 * i00 + m01 * i01, c01 = m00 * i01 + m01 * i11;
        double c10 = m10 * i00 + m11 * i01, c11 = m10 * i01 + m11 * i11;
        double d0 = xs[2 * (t + 1)] - xp[2 * (t + 1)];
        double d1 = xs[2 * (t + 1) + 1] - xp[2 * (t + 1) + 1];
        xs[2 * t] = xf[2 * t] + c00 * d0 + c01 * d1;
        xs[2 * t + 1] = xf[2 * t + 1] + c10 * d0 + c11 * d1;
    }
    free(xf); free(xp); free(Pf); free(Pp);
}

int main(void) {
    int T = 40; double dt = 0.2, q = 0.5, r = 1.2;
    if (scanf("%d %lf %lf %lf", &T, &dt, &q, &r) != 4) return 2;
    double *z = calloc(T, sizeof(double));
    for (int t = 0; t < T; t++) scanf("%lf", &z[t]);
    double *ref = calloc(2 * T, sizeof(double));
    double *got = calloc(2 * T, sizeof(double));
    ref_rts(T, dt, q, r, z, ref);
    kalman_rts_smooth(T, dt, q, r, z, got);
    double err2 = 0.0, ref2 = 0.0;
    double *curve = calloc(T, sizeof(double));
    for (int t = 0; t < T; t++) {
        if (!isfinite(got[2 * t]) || !isfinite(got[2 * t + 1])) {
            printf("{\"l2_err\": 1.0, \"residual_curve\": [1.0, 1.0]}\n");
            free(z); free(ref); free(got); free(curve);
            return 0;
        }
        double dp = got[2 * t] - ref[2 * t], dv = got[2 * t + 1] - ref[2 * t + 1];
        err2 += dp * dp + dv * dv;
        ref2 += ref[2 * t] * ref[2 * t] + ref[2 * t + 1] * ref[2 * t + 1];
        curve[t] = sqrt(dp * dp + dv * dv);
        if (curve[t] < 1e-12) curve[t] = 1e-12;
    }
    double l2 = sqrt(err2 / (ref2 > 1e-30 ? ref2 : 1e-30));
    printf("{\"l2_err\": %.12e, \"residual_curve\": [", l2);
    for (int t = 0; t < T; t++) printf("%s%.6e", t ? "," : "", curve[t]);
    printf("]}\n");
    free(z); free(ref); free(got); free(curve);
    return 0;
}
"""

_T2_RTS_C_STUB = r"""/* Forward Kalman filter + Rauch-Tung-Striebel (RTS) backward smoother for 1D constant-velocity model.
 * Output `x_smooth` has length 2*t_len storing interleaved (position_t, velocity_t).
 * Initial prior: x0 = [z[0], 0], P0 = diag(10, 10); Q = q_acc*[[dt^4/4, dt^3/2],[dt^3/2, dt^2]], H = [1, 0]. */
void kalman_rts_smooth(int t_len, double dt, double q_acc, double r_meas, const double *z, double *x_smooth) {
    (void)dt; (void)q_acc; (void)r_meas; (void)z;
    for (int i = 0; i < 2 * t_len; i++) x_smooth[i] = 0.0;
}
"""

_T2_RTS_C_ATT1 = r"""#include <stdlib.h>

/* Forward-only Kalman filter without RTS backward smoothing pass (causes lag error in diagnostic curve). */
void kalman_rts_smooth(int T, double dt, double q, double r, const double *z, double *xs) {
    double q00 = q * dt * dt * dt * dt * 0.25, q01 = q * dt * dt * dt * 0.5, q11 = q * dt * dt;
    double x0 = z[0], v0 = 0.0, p00 = 10.0, p01 = 0.0, p11 = 10.0;
    for (int t = 0; t < T; t++) {
        if (t > 0) {
            x0 = x0 + dt * v0;
            double np00 = p00 + 2.0 * dt * p01 + dt * dt * p11 + q00;
            double np01 = p01 + dt * p11 + q01;
            double np11 = p11 + q11;
            p00 = np00; p01 = np01; p11 = np11;
        }
        double s = p00 + r, k0 = p00 / s, k1 = p01 / s, inn = z[t] - x0;
        x0 += k0 * inn; v0 += k1 * inn;
        double np00 = (1.0 - k0) * p00, np01 = (1.0 - k0) * p01, np11 = p11 - k1 * p01;
        p00 = np00; p01 = np01; p11 = np11;
        xs[2 * t] = x0; xs[2 * t + 1] = v0;
    }
}
"""

_T2_RTS_C_GOLD = r"""#include <stdlib.h>

/* Exact Forward Kalman Filter + Rauch-Tung-Striebel (RTS) Backward Smoother. */
void kalman_rts_smooth(int T, double dt, double q, double r, const double *z, double *xs) {
    double *xf = calloc(2 * T, sizeof(double)), *xp = calloc(2 * T, sizeof(double));
    double *Pf = calloc(4 * T, sizeof(double)), *Pp = calloc(4 * T, sizeof(double));
    double q00 = q * dt * dt * dt * dt * 0.25, q01 = q * dt * dt * dt * 0.5, q11 = q * dt * dt;
    double x0 = z[0], v0 = 0.0, p00 = 10.0, p01 = 0.0, p11 = 10.0;
    for (int t = 0; t < T; t++) {
        if (t > 0) {
            x0 = xf[2 * (t - 1)] + dt * xf[2 * (t - 1) + 1];
            v0 = xf[2 * (t - 1) + 1];
            double a00 = Pf[4 * (t - 1)], a01 = Pf[4 * (t - 1) + 1], a11 = Pf[4 * (t - 1) + 3];
            p00 = a00 + 2.0 * dt * a01 + dt * dt * a11 + q00;
            p01 = a01 + dt * a11 + q01;
            p11 = a11 + q11;
        }
        xp[2 * t] = x0; xp[2 * t + 1] = v0;
        Pp[4 * t] = p00; Pp[4 * t + 1] = p01; Pp[4 * t + 2] = p01; Pp[4 * t + 3] = p11;
        double s = p00 + r, k0 = p00 / s, k1 = p01 / s, inn = z[t] - x0;
        xf[2 * t] = x0 + k0 * inn; xf[2 * t + 1] = v0 + k1 * inn;
        Pf[4 * t] = (1.0 - k0) * p00; Pf[4 * t + 1] = (1.0 - k0) * p01;
        Pf[4 * t + 2] = Pf[4 * t + 1]; Pf[4 * t + 3] = p11 - k1 * p01;
    }
    xs[2 * (T - 1)] = xf[2 * (T - 1)];
    xs[2 * (T - 1) + 1] = xf[2 * (T - 1) + 1];
    for (int t = T - 2; t >= 0; t--) {
        double pf00 = Pf[4 * t], pf01 = Pf[4 * t + 1], pf11 = Pf[4 * t + 3];
        double pp00 = Pp[4 * (t + 1)], pp01 = Pp[4 * (t + 1) + 1], pp11 = Pp[4 * (t + 1) + 3];
        double det = pp00 * pp11 - pp01 * pp01;
        double i00 = pp11 / det, i01 = -pp01 / det, i11 = pp00 / det;
        double m00 = pf00 + dt * pf01, m01 = pf01;
        double m10 = pf01 + dt * pf11, m11 = pf11;
        double c00 = m00 * i00 + m01 * i01, c01 = m00 * i01 + m01 * i11;
        double c10 = m10 * i00 + m11 * i01, c11 = m10 * i01 + m11 * i11;
        double d0 = xs[2 * (t + 1)] - xp[2 * (t + 1)];
        double d1 = xs[2 * (t + 1) + 1] - xp[2 * (t + 1) + 1];
        xs[2 * t] = xf[2 * t] + c00 * d0 + c01 * d1;
        xs[2 * t + 1] = xf[2 * t + 1] + c10 * d0 + c11 * d1;
    }
    free(xf); free(xp); free(Pf); free(Pp);
}
"""

# --- T2.10 (Go): Planar Kepler Orbit 4th-Order Yoshida Symplectic Integrator ---
_T2_SYMP_GO_DRV = r"""package main

import (
	"fmt"
	"math"
)

func keplerEnergy(s [4]float64) float64 {
	r := math.Hypot(s[0], s[1])
	return 0.5*(s[2]*s[2]+s[3]*s[3]) - 1.0/r
}

func main() {
	var e float64
	var periods int
	if _, err := fmt.Scan(&e, &periods); err != nil {
		return
	}
	// Start at perihelion: x = 1-e, y = 0, vx = 0, vy = sqrt((1+e)/(1-e)), period T = 2*pi
	init := [4]float64{1.0 - e, 0.0, 0.0, math.Sqrt((1.0 + e) / (1.0 - e))}
	e0 := keplerEnergy(init)
	tEnd := float64(periods) * 2.0 * math.Pi
	traj := IntegrateKeplerSymplectic(init, tEnd, periods*4)
	if len(traj) != periods*4 {
		fmt.Printf("{\"l2_err\": 1.0, \"residual_curve\": [1.0, 1.0]}\n")
		return
	}
	curve := make([]float64, len(traj))
	maxEDrift := 0.0
	for i, s := range traj {
		for _, v := range s {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				fmt.Printf("{\"l2_err\": 1.0, \"residual_curve\": [1.0, 1.0]}\n")
				return
			}
		}
		ed := math.Abs(keplerEnergy(s)-e0) / math.Max(math.Abs(e0), 1e-12)
		if ed > maxEDrift {
			maxEDrift = ed
		}
		curve[i] = math.Max(ed, 1e-14)
	}
	last := traj[len(traj)-1]
	posErr := math.Hypot(last[0]-init[0], last[1]-init[1])
	l2 := math.Max(posErr, maxEDrift)
	fmt.Printf("{\"l2_err\": %.12e, \"residual_curve\": [", l2)
	for i, c := range curve {
		if i > 0 {
			fmt.Print(",")
		}
		fmt.Printf("%.6e", c)
	}
	fmt.Println("]}")
}
"""

_T2_SYMP_GO_STUB = r"""package main

// IntegrateKeplerSymplectic integrates planar Kepler motion r'' = -r / |r|^3 on [0, tEnd].
// Returns `nOut` states [x, y, vx, vy] at t_k = (k+1)*tEnd/nOut.
func IntegrateKeplerSymplectic(init [4]float64, tEnd float64, nOut int) [][4]float64 {
	return make([][4]float64, nOut)
}
"""

_T2_SYMP_GO_ATT1 = r"""package main

import "math"

// Explicit Euler attempt (exhibits severe secular Hamiltonian energy drift).
func IntegrateKeplerSymplectic(init [4]float64, tEnd float64, nOut int) [][4]float64 {
	sub := 20
	dt := tEnd / float64(nOut*sub)
	s := init
	out := make([][4]float64, nOut)
	for k := 0; k < nOut; k++ {
		for j := 0; j < sub; j++ {
			r := math.Hypot(s[0], s[1])
			invR3 := 1.0 / (r * r * r)
			ax, ay := -s[0]*invR3, -s[1]*invR3
			s[0] += dt * s[2]
			s[1] += dt * s[3]
			s[2] += dt * ax
			s[3] += dt * ay
		}
		out[k] = s
	}
	return out
}
"""

_T2_SYMP_GO_GOLD = r"""package main

import "math"

// 4th-order Yoshida symplectic composition integrator preserving Hamiltonian energy & angular momentum.
func IntegrateKeplerSymplectic(init [4]float64, tEnd float64, nOut int) [][4]float64 {
	cbrt2 := math.Cbrt(2.0)
	w1 := 1.0 / (2.0 - cbrt2)
	w0 := -cbrt2 * w1
	c1 := 0.5 * w1
	c2 := 0.5 * (w0 + w1)
	d1 := w1
	d2 := w0

	sub := 120
	dt := tEnd / float64(nOut*sub)
	s := init
	out := make([][4]float64, nOut)
	kick := func(h float64) {
		r2 := s[0]*s[0] + s[1]*s[1]
		invR3 := 1.0 / (r2 * math.Sqrt(r2))
		s[2] -= h * s[0] * invR3
		s[3] -= h * s[1] * invR3
	}
	drift := func(h float64) {
		s[0] += h * s[2]
		s[1] += h * s[3]
	}
	for k := 0; k < nOut; k++ {
		for j := 0; j < sub; j++ {
			drift(c1 * dt)
			kick(d1 * dt)
			drift(c2 * dt)
			kick(d2 * dt)
			drift(c2 * dt)
			kick(d1 * dt)
			drift(c1 * dt)
		}
		out[k] = s
	}
	return out
}
"""

# --- T2.11 (Go): Composite Gauss-Legendre Quadrature Derived from Scratch ---
_T2_QUAD_GO_DRV = r"""package main

import (
	"fmt"
	"math"
)

func main() {
	var freq, decay float64
	if _, err := fmt.Scan(&freq, &decay); err != nil {
		return
	}
	// Integral_0^1 exp(-decay*x)*cos(freq*x) dx = (decay*(1 - e^{-decay}cos(freq)) + freq*e^{-decay}sin(freq))/(decay^2 + freq^2)
	f := func(x float64) float64 {
		return math.Exp(-decay*x)*math.Cos(freq*x) + 1.0/(1.0+25.0*x*x)
	}
	ex1 := (decay*(1.0-math.Exp(-decay)*math.Cos(freq)) + freq*math.Exp(-decay)*math.Sin(freq)) / (decay*decay + freq*freq)
	ex2 := math.Atan(5.0) / 5.0
	exact := ex1 + ex2

	curve := make([]float64, 0, 6)
	var finalVal float64
	for _, panels := range []int{1, 2, 4, 8, 12, 16} {
		v := GaussLegendreComposite(f, 0.0, 1.0, panels, 12)
		if math.IsNaN(v) || math.IsInf(v, 0) {
			fmt.Printf("{\"l2_err\": 1.0, \"residual_curve\": [1.0, 1.0]}\n")
			return
		}
		err := math.Abs(v-exact) / math.Max(math.Abs(exact), 1e-12)
		curve = append(curve, math.Max(err, 1e-15))
		finalVal = v
	}
	l2 := math.Abs(finalVal-exact) / math.Max(math.Abs(exact), 1e-12)
	fmt.Printf("{\"l2_err\": %.12e, \"residual_curve\": [", l2)
	for i, c := range curve {
		if i > 0 {
			fmt.Print(",")
		}
		fmt.Printf("%.6e", c)
	}
	fmt.Println("]}")
}
"""

_T2_QUAD_GO_STUB = r"""package main

// GaussLegendreComposite integrates f on [a, b] using `panels` subintervals with `order`-point Gauss-Legendre rule.
func GaussLegendreComposite(f func(float64) float64, a, b float64, panels, order int) float64 {
	return 0.0
}
"""

_T2_QUAD_GO_ATT1 = r"""package main

// Low-order composite trapezoidal rule (O(h^2) convergence stalls far above 1e-10).
func GaussLegendreComposite(f func(float64) float64, a, b float64, panels, order int) float64 {
	n := panels
	if n < 1 {
		n = 1
	}
	h := (b - a) / float64(n)
	s := 0.5 * (f(a) + f(b))
	for i := 1; i < n; i++ {
		s += f(a + float64(i)*h)
	}
	return s * h
}
"""

_T2_QUAD_GO_GOLD = r"""package main

import "math"

// Exact n-point Gauss-Legendre nodes/weights via Newton-Raphson + Bonnet recurrence, then composite quadrature.
func gaussLegendreNodesWeights(n int) ([]float64, []float64) {
	xs := make([]float64, n)
	ws := make([]float64, n)
	m := (n + 1) / 2
	for i := 0; i < m; i++ {
		z := math.Cos(math.Pi * (float64(i) + 0.75) / (float64(n) + 0.5))
		var pp float64
		for it := 0; it < 20; it++ {
			p1 := 1.0
			p2 := 0.0
			for j := 1; j <= n; j++ {
				p3 := p2
				p2 = p1
				p1 = ((2.0*float64(j)-1.0)*z*p2 - float64(j-1)*p3) / float64(j)
			}
			pp = float64(n) * (z*p1 - p2) / (z*z - 1.0)
			dz := p1 / pp
			z -= dz
			if math.Abs(dz) < 1e-15 {
				break
			}
		}
		xs[i] = -z
		xs[n-1-i] = z
		w := 2.0 / ((1.0 - z*z) * pp * pp)
		ws[i] = w
		ws[n-1-i] = w
	}
	return xs, ws
}

func GaussLegendreComposite(f func(float64) float64, a, b float64, panels, order int) float64 {
	if panels < 1 {
		panels = 1
	}
	if order < 2 {
		order = 2
	}
	nodes, weights := gaussLegendreNodesWeights(order)
	h := (b - a) / float64(panels)
	total := 0.0
	for p := 0; p < panels; p++ {
		left := a + float64(p)*h
		mid := left + 0.5*h
		half := 0.5 * h
		sub := 0.0
		for i := 0; i < order; i++ {
			sub += weights[i] * f(mid+half*nodes[i])
		}
		total += half * sub
	}
	return total
}
"""

# --- T2.12 (Go): Variable-Coefficient 1D BVP via Chebyshev Spectral Collocation ---
_T2_CHEB_GO_DRV = r"""package main

import (
	"fmt"
	"math"
)

func main() {
	var freq, c1 float64
	if _, err := fmt.Scan(&freq, &c1); err != nil {
		return
	}
	// Variable-coeff BVP on [-1,1]: -((1 + c1*x^2) u')' + (2 + x^2) u = f(x), u(-1)=u(1)=0
	// Exact u(x) = (1 - x^2) * cos(freq * x)
	pFn := func(x float64) float64 { return 1.0 + c1*x*x }
	dpFn := func(x float64) float64 { return 2.0 * c1 * x }
	qFn := func(x float64) float64 { return 2.0 + x*x }
	uEx := func(x float64) float64 { return (1.0 - x*x) * math.Cos(freq*x) }
	duEx := func(x float64) float64 { return -2.0*x*math.Cos(freq*x) - freq*(1.0-x*x)*math.Sin(freq*x) }
	d2uEx := func(x float64) float64 {
		return (-2.0-freq*freq*(1.0-x*x))*math.Cos(freq*x) + 4.0*freq*x*math.Sin(freq*x)
	}
	fFn := func(x float64) float64 { return -pFn(x)*d2uEx(x) - dpFn(x)*duEx(x) + qFn(x)*uEx(x) }

	n := 24
	xs, got := SolveChebyshevBVP(n, pFn, dpFn, qFn, fFn)
	if len(xs) != n+1 || len(got) != n+1 {
		fmt.Printf("{\"l2_err\": 1.0, \"residual_curve\": [1.0, 1.0]}\n")
		return
	}
	err2, ref2 := 0.0, 0.0
	curve := make([]float64, n+1)
	for i := 0; i <= n; i++ {
		if math.IsNaN(got[i]) || math.IsInf(got[i], 0) {
			fmt.Printf("{\"l2_err\": 1.0, \"residual_curve\": [1.0, 1.0]}\n")
			return
		}
		r := uEx(xs[i])
		e := math.Abs(got[i] - r)
		err2 += e * e
		ref2 += r * r
		curve[i] = math.Max(e, 1e-14)
	}
	l2 := math.Sqrt(err2 / math.Max(ref2, 1e-30))
	fmt.Printf("{\"l2_err\": %.12e, \"residual_curve\": [", l2)
	for i, c := range curve {
		if i > 0 {
			fmt.Print(",")
		}
		fmt.Printf("%.6e", c)
	}
	fmt.Println("]}")
}
"""

_T2_CHEB_GO_STUB = r"""package main

// SolveChebyshevBVP solves -(p(x) u')' + q(x) u = f(x) on [-1,1] with u(-1)=u(1)=0.
// Returns (nodes, u_values) of length n+1 on [-1, 1].
func SolveChebyshevBVP(n int, p, dp, q, f func(float64) float64) ([]float64, []float64) {
	return make([]float64, n+1), make([]float64, n+1)
}
"""

_T2_CHEB_GO_ATT1 = r"""package main

// Coarse 2nd-order finite-difference attempt on uniform grid (only ~1e-2 accuracy, not spectral).
func SolveChebyshevBVP(n int, p, dp, q, f func(float64) float64) ([]float64, []float64) {
	xs := make([]float64, n+1)
	h := 2.0 / float64(n)
	for i := 0; i <= n; i++ {
		xs[i] = -1.0 + float64(i)*h
	}
	u := make([]float64, n+1)
	// Rough damped Jacobi
	un := make([]float64, n+1)
	for it := 0; it < 20; it++ {
		for i := 1; i < n; i++ {
			x := xs[i]
			diag := 2.0*p(x)/(h*h) + q(x)
			rhs := f(x) + (p(x)/(h*h)+dp(x)/(2*h))*u[i+1] + (p(x)/(h*h)-dp(x)/(2*h))*u[i-1]
			un[i] = 0.5*u[i] + 0.5*rhs/diag
		}
		copy(u, un)
	}
	return xs, u
}
"""

_T2_CHEB_GO_GOLD = r"""package main

import "math"

// Chebyshev-Gauss-Lobatto spectral collocation with exact differentiation matrix D, D^2 and pivoted Gaussian elimination.
func SolveChebyshevBVP(n int, p, dp, q, f func(float64) float64) ([]float64, []float64) {
	xs := make([]float64, n+1)
	c := make([]float64, n+1)
	for i := 0; i <= n; i++ {
		xs[i] = math.Cos(math.Pi * float64(i) / float64(n))
		c[i] = 1.0
		if i == 0 || i == n {
			c[i] = 2.0
		}
		if i%2 == 1 {
			c[i] = -c[i]
		}
	}
	m := n + 1
	D := make([][]float64, m)
	for i := 0; i < m; i++ {
		D[i] = make([]float64, m)
	}
	for i := 0; i < m; i++ {
		sum := 0.0
		for j := 0; j < m; j++ {
			if i != j {
				D[i][j] = (c[i] / c[j]) / (xs[i] - xs[j])
				sum += D[i][j]
			}
		}
		D[i][i] = -sum
	}
	D2 := make([][]float64, m)
	for i := 0; i < m; i++ {
		D2[i] = make([]float64, m)
		for j := 0; j < m; j++ {
			s := 0.0
			for k := 0; k < m; k++ {
				s += D[i][k] * D[k][j]
			}
			D2[i][j] = s
		}
	}
	// Assemble interior (n-1) x (n-1) linear system
	ni := n - 1
	A := make([][]float64, ni)
	b := make([]float64, ni)
	for r := 0; r < ni; r++ {
		i := r + 1
		x := xs[i]
		px, dpx, qx := p(x), dp(x), q(x)
		A[r] = make([]float64, ni)
		for col := 0; col < ni; col++ {
			j := col + 1
			val := -px*D2[i][j] - dpx*D[i][j]
			if i == j {
				val += qx
			}
			A[r][col] = val
		}
		b[r] = f(x)
	}
	// Partial-pivoting Gaussian elimination
	for k := 0; k < ni; k++ {
		piv := k
		for i := k + 1; i < ni; i++ {
			if math.Abs(A[i][k]) > math.Abs(A[piv][k]) {
				piv = i
			}
		}
		A[k], A[piv] = A[piv], A[k]
		b[k], b[piv] = b[piv], b[k]
		for i := k + 1; i < ni; i++ {
			fac := A[i][k] / A[k][k]
			for j := k; j < ni; j++ {
				A[i][j] -= fac * A[k][j]
			}
			b[i] -= fac * b[k]
		}
	}
	u := make([]float64, m)
	for i := ni - 1; i >= 0; i-- {
		s := b[i]
		for j := i + 1; j < ni; j++ {
			s -= A[i][j] * u[j+1]
		}
		u[i+1] = s / A[i][i]
	}
	return xs, u
}
"""

# --- T2.13 (Python): Nonlinear Multi-Exponential Spectroscopy via Levenberg-Marquardt ---
_T2_LM_PY_DRV = r"""import json, math, sys
from solver import fit_damped_exp_lm

cfg = json.loads(sys.stdin.read())
ts = cfg["ts"]
p_true = cfg["p_true"]
p0 = cfg["p0"]
ys = [p_true[0] * math.exp(-p_true[1] * t) * math.cos(p_true[2] * t) + p_true[3] * math.exp(-p_true[4] * t) for t in ts]

res = fit_damped_exp_lm(ts, ys, p0, max_iters=200, tol=1e-9)
if not isinstance(res, dict) or "params" not in res or len(res["params"]) != 5:
    print(json.dumps({"rel_residual": 1.0, "iters": 200, "residual_curve": [1.0, 1.0]}))
    sys.exit(0)
p = [float(v) for v in res["params"]]
if not all(math.isfinite(v) for v in p):
    print(json.dumps({"rel_residual": 1.0, "iters": 200, "residual_curve": [1.0, 1.0]}))
    sys.exit(0)
err2 = sum((p[0]*math.exp(-p[1]*t)*math.cos(p[2]*t) + p[3]*math.exp(-p[4]*t) - y)**2 for t, y in zip(ts, ys))
ref2 = sum(y*y for y in ys)
rel = math.sqrt(err2 / max(ref2, 1e-30))
iters = int(res.get("iters", 200))
curve = [max(float(c), 1e-15) for c in (res.get("residual_curve") or [1.0, rel])[:120]]
if len(curve) < 2:
    curve.append(max(rel, 1e-15))
print(json.dumps({"rel_residual": rel, "iters": max(iters, 1), "residual_curve": curve}))
"""

_T2_LM_PY_STUB = r"""# Fit y(t) = a1*exp(-k1*t)*cos(w*t) + a2*exp(-k2*t) with params [a1, k1, w, a2, k2].
def fit_damped_exp_lm(ts, ys, p0, max_iters=200, tol=1e-9):
    return {"params": list(p0), "iters": max_iters, "residual_curve": [1.0, 1.0]}
"""

_T2_LM_PY_ATT1 = r"""import math

# First attempt: fixed tiny-step gradient descent (stalls far from minimum).
def fit_damped_exp_lm(ts, ys, p0, max_iters=200, tol=1e-9):
    p = list(p0)
    curve = []
    for it in range(1, 41):
        g = [0.0] * 5
        r2 = 0.0
        for t, y in zip(ts, ys):
            e1 = math.exp(-p[1] * t)
            c1 = math.cos(p[2] * t)
            s1 = math.sin(p[2] * t)
            e2 = math.exp(-p[4] * t)
            r = p[0] * e1 * c1 + p[3] * e2 - y
            r2 += r * r
            g[0] += r * (e1 * c1)
            g[1] += r * (-p[0] * t * e1 * c1)
            g[2] += r * (-p[0] * t * e1 * s1)
            g[3] += r * e2
            g[4] += r * (-p[3] * t * e2)
        curve.append(math.sqrt(r2))
        for j in range(5):
            p[j] -= 1e-4 * g[j]
    return {"params": p, "iters": 200, "residual_curve": curve}
"""

_T2_LM_PY_GOLD = r"""import math

def _solve_5x5(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for k in range(n):
        piv = max(range(k, n), key=lambda i: abs(M[i][k]))
        M[k], M[piv] = M[piv], M[k]
        d = M[k][k]
        if abs(d) < 1e-24:
            return [0.0] * n
        for i in range(k + 1, n):
            fac = M[i][k] / d
            for j in range(k, n + 1):
                M[i][j] -= fac * M[k][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x

def fit_damped_exp_lm(ts, ys, p0, max_iters=200, tol=1e-9):
    p = [float(v) for v in p0]
    lam = 1e-2
    curve = []
    def eval_res(pv):
        rs = []
        for t, y in zip(ts, ys):
            rs.append(pv[0] * math.exp(-pv[1] * t) * math.cos(pv[2] * t) + pv[3] * math.exp(-pv[4] * t) - y)
        return rs
    r = eval_res(p)
    cost = 0.5 * sum(v * v for v in r)
    curve.append(math.sqrt(2.0 * cost))
    iters = 0
    for it in range(1, max_iters + 1):
        iters = it
        if math.sqrt(2.0 * cost) <= tol:
            break
        jtj = [[0.0] * 5 for _ in range(5)]
        jtr = [0.0] * 5
        for idx, t in enumerate(ts):
            e1 = math.exp(-p[1] * t)
            c1 = math.cos(p[2] * t)
            s1 = math.sin(p[2] * t)
            e2 = math.exp(-p[4] * t)
            jrow = (e1 * c1, -p[0] * t * e1 * c1, -p[0] * t * e1 * s1, e2, -p[3] * t * e2)
            ri = r[idx]
            for a in range(5):
                jtr[a] -= jrow[a] * ri
                for b in range(a, 5):
                    jtj[a][b] += jrow[a] * jrow[b]
        for a in range(5):
            for b in range(a):
                jtj[a][b] = jtj[b][a]
        accepted = False
        for _ in range(12):
            A = [[jtj[a][b] + (lam * max(jtj[a][a], 1e-6) if a == b else 0.0) for b in range(5)] for a in range(5)]
            dp = _solve_5x5(A, jtr)
            p_try = [p[j] + dp[j] for j in range(5)]
            r_try = eval_res(p_try)
            c_try = 0.5 * sum(v * v for v in r_try)
            if c_try < cost:
                p, r, cost = p_try, r_try, c_try
                lam = max(lam * 0.3, 1e-12)
                accepted = True
                break
            lam = min(lam * 5.0, 1e10)
        curve.append(math.sqrt(2.0 * cost))
        if not accepted or math.sqrt(2.0 * cost) <= tol:
            break
    return {"params": p, "iters": iters, "residual_curve": curve}
"""

# --- T2.14 (Python): 2D Incompressible Taylor-Green Vortex Pseudo-Spectral Solver ---
_T2_NS2D_PY_DRV = r"""import cmath, json, math, sys
from solver import solve_taylor_green_2d

def _fft1d(a, inv=False):
    n = len(a)
    res = list(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            res[i], res[j] = res[j], res[i]
    length = 2
    while length <= n:
        ang = (2.0 if inv else -2.0) * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        half = length >> 1
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = res[i + k]
                v = res[i + k + half] * w
                res[i + k] = u + v
                res[i + k + half] = u - v
                w *= wlen
        length <<= 1
    if inv:
        inv_n = 1.0 / n
        res = [x * inv_n for x in res]
    return res

def _fft2d(mat, inv=False):
    n = len(mat)
    rows = [_fft1d(r, inv) for r in mat]
    cols = [_fft1d([rows[i][j] for i in range(n)], inv) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]

cfg = json.loads(sys.stdin.read())
n = int(cfg["n"])
nu = float(cfg["nu"])
t_end = float(cfg["t_end"])
kmode = int(cfg["kmode"])

decay = math.exp(-2.0 * (kmode ** 2) * nu * t_end)
w0 = [[2.0 * kmode * math.cos(kmode * 2.0 * math.pi * i / n) * math.cos(kmode * 2.0 * math.pi * j / n) for j in range(n)] for i in range(n)]
w_ex = [[w0[i][j] * decay for j in range(n)] for i in range(n)]

got = solve_taylor_green_2d(w0, nu, t_end)
if not isinstance(got, list) or len(got) != n or any(not isinstance(r, list) or len(r) != n for r in got):
    print(json.dumps({"l2_err": 1.0, "error_grid": [[1.0, 1.0], [1.0, 1.0]], "spectrum": [1.0, 1.0]}))
    sys.exit(0)
err2 = 0.0
ref2 = 0.0
eg = []
for i in range(n):
    erow = []
    for j in range(n):
        v = float(got[i][j])
        if not math.isfinite(v):
            print(json.dumps({"l2_err": 1.0, "error_grid": [[1.0, 1.0], [1.0, 1.0]], "spectrum": [1.0, 1.0]}))
            sys.exit(0)
        e = abs(v - w_ex[i][j])
        err2 += e * e
        ref2 += w_ex[i][j] ** 2
        erow.append(min(e, 10.0))
    eg.append(erow)
l2 = math.sqrt(err2 / max(ref2, 1e-30))
spec2d = _fft2d([[complex(float(got[i][j]), 0.0) for j in range(n)] for i in range(n)], False)
spec = [max(abs(spec2d[k][k]) / (n * n), 1e-14) for k in range(n // 2)]
print(json.dumps({"l2_err": l2, "error_grid": eg, "spectrum": spec}))
"""

_T2_NS2D_PY_STUB = r"""# Solve 2D periodic vorticity-streamfunction Navier-Stokes on [0, 2*pi)^2.
def solve_taylor_green_2d(w0, nu, t_end):
    n = len(w0)
    return [[0.0] * n for _ in range(n)]
"""

_T2_NS2D_PY_ATT1 = r"""import math

def _fft1d(a, inv=False):
    n = len(a)
    res = list(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            res[i], res[j] = res[j], res[i]
    length = 2
    while length <= n:
        ang = (2.0 if inv else -2.0) * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        half = length >> 1
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = res[i + k]
                v = res[i + k + half] * w
                res[i + k] = u + v
                res[i + k + half] = u - v
                w *= wlen
        length <<= 1
    if inv:
        inv_n = 1.0 / n
        res = [x * inv_n for x in res]
    return res

def _fft2d(mat, inv=False):
    n = len(mat)
    rows = [_fft1d(r, inv) for r in mat]
    cols = [_fft1d([rows[i][j] for i in range(n)], inv) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]

# Coarse explicit Euler without dealiasing (introduces large explicit time-stepping error).
def solve_taylor_green_2d(w0, nu, t_end):
    n = len(w0)
    w = [[float(w0[i][j]) for j in range(n)] for i in range(n)]
    ks = [i if i < n // 2 else i - n for i in range(n)]
    steps = 4
    dt = t_end / steps
    for _ in range(steps):
        wh = _fft2d([[complex(w[i][j], 0.0) for j in range(n)] for i in range(n)], False)
        lap_h = [[-(ks[i] ** 2 + ks[j] ** 2) * wh[i][j] for j in range(n)] for i in range(n)]
        lap = _fft2d(lap_h, True)
        w = [[max(-20.0, min(20.0, w[i][j] + dt * nu * lap[i][j].real)) for j in range(n)] for i in range(n)]
    return w
"""

_T2_NS2D_PY_GOLD = r"""import math

def _fft1d(a, inv=False):
    n = len(a)
    res = list(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            res[i], res[j] = res[j], res[i]
    length = 2
    while length <= n:
        ang = (2.0 if inv else -2.0) * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        half = length >> 1
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = res[i + k]
                v = res[i + k + half] * w
                res[i + k] = u + v
                res[i + k + half] = u - v
                w *= wlen
        length <<= 1
    if inv:
        inv_n = 1.0 / n
        res = [x * inv_n for x in res]
    return res

def _fft2d(mat, inv=False):
    n = len(mat)
    rows = [_fft1d(r, inv) for r in mat]
    cols = [_fft1d([rows[i][j] for i in range(n)], inv) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]

# 2/3-dealiased pseudo-spectral vorticity-streamfunction RK2 + exact integrating-factor diffusion (stdlib-only).
def solve_taylor_green_2d(w0, nu, t_end):
    n = len(w0)
    ks = [i if i < n // 2 else i - n for i in range(n)]
    k2 = [[ks[i] ** 2 + ks[j] ** 2 for j in range(n)] for i in range(n)]
    cutoff = n / 3.0
    dealias = [[(abs(ks[i]) < cutoff and abs(ks[j]) < cutoff) for j in range(n)] for i in range(n)]
    steps = max(24, int(math.ceil(t_end / 0.02)))
    dt = t_end / steps
    exp_half = [[math.exp(-0.5 * nu * k2[i][j] * dt) for j in range(n)] for i in range(n)]
    exp_full = [[math.exp(-nu * k2[i][j] * dt) for j in range(n)] for i in range(n)]

    def nonlinear_hat(wh):
        psih = [[0.0j if k2[i][j] == 0 else wh[i][j] / k2[i][j] for j in range(n)] for i in range(n)]
        u = _fft2d([[1j * ks[j] * psih[i][j] for j in range(n)] for i in range(n)], True)
        v = _fft2d([[-1j * ks[i] * psih[i][j] for j in range(n)] for i in range(n)], True)
        wx = _fft2d([[1j * ks[i] * wh[i][j] for j in range(n)] for i in range(n)], True)
        wy = _fft2d([[1j * ks[j] * wh[i][j] for j in range(n)] for i in range(n)], True)
        adv = [[complex(-(u[i][j].real * wx[i][j].real + v[i][j].real * wy[i][j].real), 0.0) for j in range(n)] for i in range(n)]
        nl = _fft2d(adv, False)
        return [[nl[i][j] if dealias[i][j] else 0.0j for j in range(n)] for i in range(n)]

    wh = _fft2d([[complex(float(w0[i][j]), 0.0) for j in range(n)] for i in range(n)], False)
    for _ in range(steps):
        k1 = nonlinear_hat(wh)
        wh_mid = [[(wh[i][j] + 0.5 * dt * k1[i][j]) * exp_half[i][j] for j in range(n)] for i in range(n)]
        k2_nl = nonlinear_hat(wh_mid)
        wh = [[wh[i][j] * exp_full[i][j] + dt * k2_nl[i][j] * exp_half[i][j] for j in range(n)] for i in range(n)]
    w_fin = _fft2d(wh, True)
    return [[w_fin[i][j].real for j in range(n)] for i in range(n)]
"""


def _track2_e2e_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # 1. Rust: 2D Heat ADI
    specs.append({
        "name": "e2e_heat2d_adi_rust", "subtrack": "e2e_rust_pde", "lang": "rust",
        "mode": "visual_residual_debug", "tol": 2e-3,
        "desc": "2D transient heat equation u_t = alpha*(u_xx + u_yy) with zero Dirichlet BCs via Peaceman-Rachford ADI",
        "edit_file": "main.rs", "driver_file": "_driver.rs",
        "driver": {"_driver.rs": _T2_HEAT2D_RUST_DRV},
        "target_contract": _contract_rust("main.rs"), "driver_contract": _contract_rust("_driver.rs"),
        "stub": _T2_HEAT2D_RUST_STUB, "attempt1": _T2_HEAT2D_RUST_ATT1, "gold": _T2_HEAT2D_RUST_GOLD,
        "diag_note": "The 2D error_grid PNG reveals CFL instability blowup from explicit FTCS. Deriving Peaceman-Rachford ADI with exact Thomas tridiagonal sweeps gives unconditional stability and 2nd-order accuracy.",
        "pub_cases": [
            _make_text_case("24 0.08 0.25 12 1 2\n", {"l2_err": 1e-4}),
            _make_text_case("28 0.10 0.20 10 2 1\n", {"l2_err": 1e-4}),
        ],
        "priv_cases": [
            _make_text_case("26 0.06 0.30 14 1 1\n", {"l2_err": 1e-4}),
            _make_text_case("30 0.09 0.22 12 2 2\n", {"l2_err": 1e-4}),
        ],
    })

    # 2. Rust: 2D Poisson Spectral DST-I
    specs.append({
        "name": "e2e_poisson2d_dst_rust", "subtrack": "e2e_rust_spectral", "lang": "rust",
        "mode": "visual_residual_debug", "tol": 1e-6,
        "desc": "2D discrete Poisson -Delta_h u = f on (0,1)^2 with zero Dirichlet BCs via direct 2D DST-I spectral transform",
        "edit_file": "main.rs", "driver_file": "_driver.rs",
        "driver": {"_driver.rs": _T2_POISSON_RUST_DRV},
        "target_contract": _contract_rust("main.rs"), "driver_contract": _contract_rust("_driver.rs"),
        "stub": _T2_POISSON_RUST_STUB, "attempt1": _T2_POISSON_RUST_ATT1, "gold": _T2_POISSON_RUST_GOLD,
        "diag_note": "The 2D error_grid PNG shows smooth low-frequency interior error remaining after 25 Jacobi sweeps. Switching to exact 2D DST-I diagonalization divides by exact discrete eigenvalues 4*sin^2(pi*k/(2(n+1)))/h^2.",
        "pub_cases": [
            _make_text_case("24 1.2 -0.6\n", {"l2_err": 1e-10}),
            _make_text_case("28 0.8 0.9\n", {"l2_err": 1e-10}),
        ],
        "priv_cases": [
            _make_text_case("26 -1.1 0.5\n", {"l2_err": 1e-10}),
            _make_text_case("30 1.5 -0.7\n", {"l2_err": 1e-10}),
        ],
    })

    # 3. Rust: Stiff Van der Pol ODE via BDF2 + Newton
    specs.append({
        "name": "e2e_stiff_vdp_bdf2_rust", "subtrack": "e2e_rust_ode", "lang": "rust",
        "mode": "visual_residual_debug", "tol": 2e-3,
        "desc": "Stiff Van der Pol relaxation oscillator (mu=25..40) via A-stable implicit BDF2 with analytical 2x2 Newton solves",
        "edit_file": "main.rs", "driver_file": "_driver.rs",
        "driver": {"_driver.rs": _T2_STIFF_RUST_DRV},
        "target_contract": _contract_rust("main.rs"), "driver_contract": _contract_rust("_driver.rs"),
        "stub": _T2_STIFF_RUST_STUB, "attempt1": _T2_STIFF_RUST_ATT1, "gold": _T2_STIFF_RUST_GOLD,
        "diag_note": "The residual_curve PNG shows severe stiff overshoot/clamping from explicit Euler. Deriving A-stable BDF2 with trapezoidal startup and analytical 2x2 Newton resolves the stiff manifold accurately.",
        "pub_cases": [
            _make_text_case("25.0 2.0 0.0 8.0\n", {"l2_err": 1e-4}),
            _make_text_case("35.0 1.8 -0.2 6.0\n", {"l2_err": 1e-4}),
        ],
        "priv_cases": [
            _make_text_case("30.0 1.9 0.1 7.0\n", {"l2_err": 1e-4}),
            _make_text_case("40.0 2.0 0.0 6.5\n", {"l2_err": 1e-4}),
        ],
    })

    # 4. C++: 1D Viscous Burgers Periodic (Cole-Hopf exact)
    specs.append({
        "name": "e2e_burgers1d_cpp", "subtrack": "e2e_cpp_pde", "lang": "cpp",
        "mode": "visual_residual_debug", "tol": 1e-4,
        "desc": "1D periodic viscous Burgers equation u_t + (0.5 u^2)_x = nu u_xx via 4th-order conservative method-of-lines RK4",
        "edit_file": "solver.hpp", "driver_file": "main.cpp",
        "driver": {"main.cpp": _T2_BURGERS_CPP_DRV},
        "target_contract": _contract_cpp("main.cpp"), "driver_contract": _contract_cpp("main.cpp"),
        "stub": _T2_BURGERS_CPP_STUB, "attempt1": _T2_BURGERS_CPP_ATT1, "gold": _T2_BURGERS_CPP_GOLD,
        "diag_note": "The residual_curve PNG shows large spatial error from coarse explicit stepping. Upgrading to 4th-order conservative flux + 4th-order Laplacian with CFL-safe RK4 achieves <1e-5 L2 error vs Cole-Hopf exact.",
        "pub_cases": [
            _make_text_case("64 0.25 1.0\n", {"l2_err": 1e-5}),
            _make_text_case("64 0.18 1.2\n", {"l2_err": 1e-5}),
        ],
        "priv_cases": [
            _make_text_case("72 0.22 0.9\n", {"l2_err": 1e-5}),
            _make_text_case("80 0.15 1.1\n", {"l2_err": 1e-5}),
        ],
    })

    # 5. C++: 1D Helmholtz BVP with Robin Impedance BC (P1 FEM)
    specs.append({
        "name": "e2e_helmholtz_robin_cpp", "subtrack": "e2e_cpp_fem", "lang": "cpp",
        "mode": "visual_residual_debug", "tol": 1e-3,
        "desc": "1D Helmholtz BVP -u'' - k^2 u = f(x) with Robin impedance BC u'(1) + alpha*u(1) = g via consistent P1 Galerkin FEM",
        "edit_file": "solver.hpp", "driver_file": "main.cpp",
        "driver": {"main.cpp": _T2_HELM_CPP_DRV},
        "target_contract": _contract_cpp("main.cpp"), "driver_contract": _contract_cpp("main.cpp"),
        "stub": _T2_HELM_CPP_STUB, "attempt1": _T2_HELM_CPP_ATT1, "gold": _T2_HELM_CPP_GOLD,
        "diag_note": "The residual_curve PNG spikes sharply near x=1 because u(1)=0 ignored the Robin impedance BC. Consistent P1 Galerkin FEM adds +alpha*u(1) to the last diagonal and +g_robin to RHS.",
        "pub_cases": [
            _make_text_case("80 3.2 2.0\n", {"l2_err": 1e-4}),
            _make_text_case("96 4.1 1.5\n", {"l2_err": 1e-4}),
        ],
        "priv_cases": [
            _make_text_case("88 2.7 2.5\n", {"l2_err": 1e-4}),
            _make_text_case("100 3.8 1.8\n", {"l2_err": 1e-4}),
        ],
    })

    # 6. C++: High-Dimensional Coupled Rosenbrock L-BFGS (with iteration optimization bonus!)
    specs.append({
        "name": "e2e_lbfgs_rosenbrock_cpp", "subtrack": "e2e_cpp_opt", "lang": "cpp",
        "mode": "preconditioner_warmstart", "tol": 1e-5, "baseline_iters": 400.0,
        "desc": "High-dimensional coupled Rosenbrock minimization from scratch via two-loop L-BFGS (m=8) with Armijo backtracking",
        "edit_file": "solver.hpp", "driver_file": "main.cpp",
        "driver": {"main.cpp": _T2_LBFGS_CPP_DRV},
        "target_contract": _contract_cpp("main.cpp"), "driver_contract": _contract_cpp("main.cpp"),
        "stub": _T2_LBFGS_CPP_STUB, "attempt1": _T2_LBFGS_CPP_ATT1, "gold": _T2_LBFGS_CPP_GOLD,
        "diag_note": "The residual_curve PNG shows slow plateauing gradient norm under fixed-step GD. Implementing two-loop L-BFGS (m=8) with Armijo backtracking drops the gradient norm below 1e-6 in far fewer oracle evaluations.",
        "pub_cases": [
            _make_text_case("12 10.0 400\n", {"rel_residual": 1e-7, "iters": 90}),
            _make_text_case("14 12.0 400\n", {"rel_residual": 1e-7, "iters": 110}),
        ],
        "priv_cases": [
            _make_text_case("10 15.0 400\n", {"rel_residual": 1e-7, "iters": 100}),
            _make_text_case("16 8.0 400\n", {"rel_residual": 1e-7, "iters": 100}),
        ],
    })

    # 7. C: 2D Acoustic Wave Equation (Taylor startup + Leapfrog)
    specs.append({
        "name": "e2e_wave2d_leapfrog_c", "subtrack": "e2e_c_pde", "lang": "c",
        "mode": "visual_residual_debug", "tol": 3e-3,
        "desc": "2D acoustic wave equation u_tt = c^2*(u_xx + u_yy) via 2nd-order Taylor startup and CFL-safe leapfrog integration",
        "edit_file": "solver.c", "driver_file": "main.c",
        "driver": {"main.c": _T2_WAVE2D_C_DRV},
        "target_contract": _contract_c("main.c", ["solver.c"]), "driver_contract": _contract_c("main.c", ["solver.c"]),
        "stub": _T2_WAVE2D_C_STUB, "attempt1": _T2_WAVE2D_C_ATT1, "gold": _T2_WAVE2D_C_GOLD,
        "diag_note": "The 2D error_grid PNG reveals standing-wave phase error and CFL instability. Adding the 2nd-order Taylor startup u^1 = u^0 + 0.5*c^2*dt^2*Lap(u^0) with CFL-safe dt <= 0.25*h/c matches the analytical mode.",
        "pub_cases": [
            _make_text_case("28 1.0 0.55\n", {"l2_err": 1e-3}),
            _make_text_case("32 1.2 0.45\n", {"l2_err": 1e-3}),
        ],
        "priv_cases": [
            _make_text_case("30 0.9 0.65\n", {"l2_err": 1e-3}),
            _make_text_case("32 1.1 0.50\n", {"l2_err": 1e-3}),
        ],
    })

    # 8. C: 1D Black-Scholes European Put PDE (Crank-Nicolson)
    specs.append({
        "name": "e2e_black_scholes_cn_c", "subtrack": "e2e_c_finance", "lang": "c",
        "mode": "visual_residual_debug", "tol": 2e-3,
        "desc": "1D Black-Scholes European put PDE via Crank-Nicolson Thomas tridiagonal solver with discounted intrinsic S=0 BC",
        "edit_file": "solver.c", "driver_file": "main.c",
        "driver": {"main.c": _T2_BS_C_DRV},
        "target_contract": _contract_c("main.c", ["solver.c"]), "driver_contract": _contract_c("main.c", ["solver.c"]),
        "stub": _T2_BS_C_STUB, "attempt1": _T2_BS_C_ATT1, "gold": _T2_BS_C_GOLD,
        "diag_note": "The residual_curve PNG exhibits a huge spike at S=0 caused by enforcing V(0,tau)=0 instead of V(0,tau)=K*exp(-r*tau). Injecting the exact discounted strike boundary condition into Crank-Nicolson fixes the grid.",
        "pub_cases": [
            _make_text_case("160 300.0 100.0 0.05 0.25 1.0\n", {"l2_err": 2e-4}),
            _make_text_case("160 300.0 95.0 0.04 0.30 0.75\n", {"l2_err": 2e-4}),
        ],
        "priv_cases": [
            _make_text_case("180 320.0 105.0 0.06 0.22 1.25\n", {"l2_err": 2e-4}),
            _make_text_case("160 280.0 90.0 0.03 0.28 0.50\n", {"l2_err": 2e-4}),
        ],
    })

    # 9. C: Kalman Filter + RTS Backward Smoother
    def _rts_case(t_len: int, dt: float, q: float, r: float, seed: int) -> str:
        zs = [0.4 * t * dt + 1.5 * math.sin(0.25 * t + seed) + 0.35 * math.cos(1.7 * t + 2 * seed) for t in range(t_len)]
        return f"{t_len} {dt} {q} {r}\n" + " ".join(f"{z:.8f}" for z in zs) + "\n"

    specs.append({
        "name": "e2e_kalman_rts_c", "subtrack": "e2e_c_filter", "lang": "c",
        "mode": "visual_residual_debug", "tol": 1e-6,
        "desc": "1D constant-velocity Forward Kalman Filter + Rauch-Tung-Striebel (RTS) backward state smoother",
        "edit_file": "solver.c", "driver_file": "main.c",
        "driver": {"main.c": _T2_RTS_C_DRV},
        "target_contract": _contract_c("main.c", ["solver.c"]), "driver_contract": _contract_c("main.c", ["solver.c"]),
        "stub": _T2_RTS_C_STUB, "attempt1": _T2_RTS_C_ATT1, "gold": _T2_RTS_C_GOLD,
        "diag_note": "The residual_curve PNG shows large filtering lag on early/middle timesteps that drops to 0 only at the final step. Adding the RTS backward smoother gain C_t = P_f[t] F^T P_p[t+1]^{-1} eliminates all lag error.",
        "pub_cases": [
            _make_text_case(_rts_case(40, 0.2, 0.5, 1.2, 1), {"l2_err": 1e-10}),
            _make_text_case(_rts_case(45, 0.15, 0.8, 0.9, 2), {"l2_err": 1e-10}),
        ],
        "priv_cases": [
            _make_text_case(_rts_case(50, 0.25, 0.4, 1.5, 3), {"l2_err": 1e-10}),
            _make_text_case(_rts_case(36, 0.2, 0.6, 1.0, 4), {"l2_err": 1e-10}),
        ],
    })

    # 10. Go: 4th-Order Yoshida Symplectic Kepler Orbit Integrator
    specs.append({
        "name": "e2e_symplectic_kepler_go", "subtrack": "e2e_go_ode", "lang": "go",
        "mode": "visual_residual_debug", "tol": 1e-4,
        "desc": "Planar Kepler gravitational orbit integration over multi-period trajectories via 4th-order Yoshida symplectic composition",
        "edit_file": "solver.go", "driver_file": "main.go",
        "driver": {"main.go": _T2_SYMP_GO_DRV},
        "target_contract": _contract_go("main.go"), "driver_contract": _contract_go("main.go"),
        "stub": _T2_SYMP_GO_STUB, "attempt1": _T2_SYMP_GO_ATT1, "gold": _T2_SYMP_GO_GOLD,
        "diag_note": "The residual_curve PNG shows monotonic secular Hamiltonian energy drift under explicit Euler. Deriving the 4th-order Yoshida drift-kick composition bounds energy error to <1e-7 across all orbits.",
        "pub_cases": [
            _make_text_case("0.35 6\n", {"l2_err": 1e-6}),
            _make_text_case("0.45 5\n", {"l2_err": 1e-6}),
        ],
        "priv_cases": [
            _make_text_case("0.30 8\n", {"l2_err": 1e-6}),
            _make_text_case("0.50 4\n", {"l2_err": 1e-6}),
        ],
    })

    # 11. Go: Composite Gauss-Legendre Quadrature from Scratch
    specs.append({
        "name": "e2e_gauss_legendre_go", "subtrack": "e2e_go_quad", "lang": "go",
        "mode": "visual_residual_debug", "tol": 1e-10,
        "desc": "High-order composite Gauss-Legendre quadrature computing Legendre roots & weights from scratch via Newton + Bonnet recurrence",
        "edit_file": "solver.go", "driver_file": "main.go",
        "driver": {"main.go": _T2_QUAD_GO_DRV},
        "target_contract": _contract_go("main.go"), "driver_contract": _contract_go("main.go"),
        "stub": _T2_QUAD_GO_STUB, "attempt1": _T2_QUAD_GO_ATT1, "gold": _T2_QUAD_GO_GOLD,
        "diag_note": "The residual_curve PNG shows slow O(h^2) trapezoidal decay stalling near 1e-3. Deriving exact Newton-Legendre nodes/weights yields super-exponential convergence down to ~1e-15.",
        "pub_cases": [
            _make_text_case("14.0 1.2\n", {"l2_err": 1e-13}),
            _make_text_case("18.0 0.8\n", {"l2_err": 1e-13}),
        ],
        "priv_cases": [
            _make_text_case("11.0 2.0\n", {"l2_err": 1e-13}),
            _make_text_case("22.0 1.5\n", {"l2_err": 1e-13}),
        ],
    })

    # 12. Go: Variable-Coefficient 1D BVP via Chebyshev Spectral Collocation
    specs.append({
        "name": "e2e_chebyshev_bvp_go", "subtrack": "e2e_go_spectral", "lang": "go",
        "mode": "visual_residual_debug", "tol": 1e-8,
        "desc": "Variable-coefficient 1D Sturm-Liouville BVP -(p(x)u')' + q(x)u = f(x) via Chebyshev-Gauss-Lobatto spectral collocation",
        "edit_file": "solver.go", "driver_file": "main.go",
        "driver": {"main.go": _T2_CHEB_GO_DRV},
        "target_contract": _contract_go("main.go"), "driver_contract": _contract_go("main.go"),
        "stub": _T2_CHEB_GO_STUB, "attempt1": _T2_CHEB_GO_ATT1, "gold": _T2_CHEB_GO_GOLD,
        "diag_note": "The residual_curve PNG shows large uniform-grid finite-difference error. Deriving Chebyshev-Gauss-Lobatto nodes, exact differentiation matrices D and D^2, and pivoted Gaussian elimination hits spectral accuracy (<1e-11).",
        "pub_cases": [
            _make_text_case("2.5 0.6\n", {"l2_err": 1e-11}),
            _make_text_case("3.2 0.9\n", {"l2_err": 1e-11}),
        ],
        "priv_cases": [
            _make_text_case("2.1 1.2\n", {"l2_err": 1e-11}),
            _make_text_case("3.8 0.4\n", {"l2_err": 1e-11}),
        ],
    })

    # 13. Python: Nonlinear Damped-Sinusoid Spectroscopy via Levenberg-Marquardt (with iteration bonus!)
    ts_grid = [round(0.08 * i, 4) for i in range(45)]
    specs.append({
        "name": "e2e_lm_spectroscopy_py", "subtrack": "e2e_py_opt", "lang": "python",
        "mode": "preconditioner_warmstart", "tol": 1e-6, "baseline_iters": 200.0,
        "desc": "Nonlinear damped-sinusoid + exponential spectroscopy fitting via Levenberg-Marquardt with analytical Jacobian & adaptive damping",
        "edit_file": "solver.py", "driver_file": "driver.py",
        "driver": {"driver.py": _T2_LM_PY_DRV},
        "target_contract": _contract_py("driver.py"), "driver_contract": _contract_py("driver.py"),
        "stub": _T2_LM_PY_STUB, "attempt1": _T2_LM_PY_ATT1, "gold": _T2_LM_PY_GOLD,
        "diag_note": "The residual_curve PNG stalls high under tiny-step GD. Implementing Levenberg-Marquardt with analytical 5-parameter Jacobian and adaptive trust-region damping converges in <20 iterations.",
        "pub_cases": [
            _make_json_case({"ts": ts_grid, "p_true": [2.2, 0.55, 3.1, 1.3, 0.25], "p0": [1.7, 0.8, 2.8, 1.0, 0.4]}, {"rel_residual": 1e-10, "iters": 15}),
            _make_json_case({"ts": ts_grid, "p_true": [1.8, 0.40, 2.6, 1.6, 0.35], "p0": [1.4, 0.65, 2.3, 1.2, 0.5]}, {"rel_residual": 1e-10, "iters": 15}),
        ],
        "priv_cases": [
            _make_json_case({"ts": ts_grid, "p_true": [2.5, 0.65, 3.4, 0.9, 0.20], "p0": [2.0, 0.9, 3.0, 0.7, 0.35]}, {"rel_residual": 1e-10, "iters": 15}),
            _make_json_case({"ts": ts_grid, "p_true": [1.5, 0.48, 2.9, 1.9, 0.30], "p0": [1.2, 0.7, 2.6, 1.5, 0.45]}, {"rel_residual": 1e-10, "iters": 15}),
        ],
    })

    # 14. Python: 2D Incompressible Taylor-Green Vortex Pseudo-Spectral Navier-Stokes
    specs.append({
        "name": "e2e_navier_stokes_2d_py", "subtrack": "e2e_py_pde", "lang": "python",
        "mode": "visual_residual_debug", "tol": 1e-4,
        "desc": "2D periodic incompressible Taylor-Green vortex Navier-Stokes via 2/3-dealiased pseudo-spectral RK2 + exact integrating-factor diffusion",
        "edit_file": "solver.py", "driver_file": "driver.py",
        "driver": {"driver.py": _T2_NS2D_PY_DRV},
        "target_contract": _contract_py("driver.py"), "driver_contract": _contract_py("driver.py"),
        "stub": _T2_NS2D_PY_STUB, "attempt1": _T2_NS2D_PY_ATT1, "gold": _T2_NS2D_PY_GOLD,
        "diag_note": "The error_grid and spectrum PNGs expose high-wavenumber aliasing and explicit diffusion error. Adding the 2/3 Orszag dealiasing mask and exact exponential integrating-factor RK2 matches the analytical Taylor-Green decay.",
        "pub_cases": [
            _make_json_case({"n": 16, "nu": 0.08, "t_end": 0.4, "kmode": 2}, {"l2_err": 1e-6}),
            _make_json_case({"n": 16, "nu": 0.05, "t_end": 0.5, "kmode": 1}, {"l2_err": 1e-6}),
        ],
        "priv_cases": [
            _make_json_case({"n": 16, "nu": 0.10, "t_end": 0.35, "kmode": 2}, {"l2_err": 1e-6}),
            _make_json_case({"n": 16, "nu": 0.06, "t_end": 0.45, "kmode": 3}, {"l2_err": 1e-6}),
        ],
    })
    return specs


def mine_track2_e2e_code_as_reasoning(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    *,
    out_dir: Path,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = list(existing or [])
    done_specs = {r["row"].get("spec_name") for r in records}
    for r in records:
        used_repos.add(normalize_repo_url(r["row"]["oss_repo"]))

    cand_slugs = _pick_candidates(
        pools.get("t2_e2e_physics_num", []) + pools.get("t1_rust_cpp_c", []) + pools.get("t3_f23_pseudo", []),
        used_repos,
    )
    slug_idx = 0

    for spec in [s for s in _track2_e2e_specs() if s["name"] not in done_specs]:
        all_cases = spec["pub_cases"] + spec["priv_cases"]
        ef = spec["edit_file"]
        df = spec["driver_file"]
        # Verify attempt1 fails (and emits diagnostic arrays) and gold passes ONCE per spec
        att1_m = measure_driver_metrics_live(
            {ef: spec["attempt1"]}, spec["driver"], spec["driver_contract"], spec["pub_cases"], out_dir=out_dir
        )
        gold_compile: dict[str, Any] = {}
        gold_m = measure_driver_metrics_live(
            {ef: spec["gold"]}, spec["driver"], spec["driver_contract"], all_cases,
            out_dir=out_dir, compile_stats_out=gold_compile,
        )
        err_key = "rel_residual" if "rel_residual" in gold_m[0] else "l2_err"
        att1_err = max(float(m[err_key]) for m in att1_m)
        gold_err = max(float(m[err_key]) for m in gold_m)
        if att1_err <= spec["tol"] or gold_err > spec["tol"]:
            raise RuntimeError(f"{spec['name']}: bad margin att1={att1_err:.2e} gold={gold_err:.2e} tol={spec['tol']:.2e}")
        if not any(any(k in m for k in ("error_grid", "residual_curve", "spectrum")) for m in att1_m):
            raise RuntimeError(f"{spec['name']}: attempt1 emitted no visual diagnostic array")

        if spec["lang"] == "rust":
            standalone_stats: dict[str, Any] = {}
            observe_cli_case_live({"main.rs": spec["gold"]}, spec["target_contract"], out_dir=out_dir, compile_stats_out=standalone_stats)
        else:
            standalone_stats = {}

        while slug_idx < len(cand_slugs):
            slug, oss_lang = cand_slugs[slug_idx]
            slug_idx += 1
            if normalize_repo_url(slug) in used_repos:
                continue
            try:
                with clone_ephemeral_repo(slug, out_dir=out_dir, oss_lang=oss_lang) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 6:
                        raise RuntimeError(f"{slug}: only {len(code_files)} source files (< 6)")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    src_files[f"solver/{df}"] = spec["driver"][df]

                    tid = f"s8aw3-t2-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_starter: dict[str, bytes | str] = {ef: spec["stub"], "LICENSE": lic_text}
                    if df != ef and spec["lang"] != "rust":
                        # Include read-only starter harness in dst when target_contract entry == df
                        dst_starter[df] = spec["driver"][df]
                    dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

                num_cfg: dict[str, Any] = {
                    "mode": spec["mode"],
                    "target_tol": spec["tol"],
                    "locked_driver": spec["driver"],
                    "driver_contract": spec["driver_contract"],
                }
                if "baseline_iters" in spec:
                    num_cfg["baseline_iters"] = spec["baseline_iters"]

                reads = [
                    {"path": f"dst://{ef}", "start_line": 1, "end_line": 60},
                    {"path": f"src://solver/{df}", "start_line": 1, "end_line": 140},
                    *[{"path": f"src://{p}", "start_line": 1, "end_line": 60} for p in code_files[:2]],
                ]
                row = {
                    "id": tid,
                    "task_id": tid,
                    "split": "pending",
                    "track": TRACK2_NAME,
                    "subtrack": spec["subtrack"],
                    "spec_name": spec["name"],
                    "operator": "e2e_code_as_reasoning",
                    "engine_family": f"e2e_reasoning_{spec['lang']}",
                    "env_type": "NumericalOptLoopEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "oss_language": oss_lang,
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "upstream_source_files": len(code_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 Wave-3 E2E Code-as-Reasoning Numerical Solver on real-OSS `{slug}` "
                        f"({oss_lang}, {prov['license']}, {len(code_files)} upstream source files in `src://`).\n"
                        f"Problem: Derive and implement from scratch in the minimal entry stub `dst://{ef}` ({spec['lang']}) "
                        f"a full numerical solver for: {spec['desc']}.\n"
                        f"No pre-written solver skeleton is provided in `dst://{ef}`. Derive the mathematical discretization, "
                        f"write your implementation via `<write_file>`, run `repo.run_test` to inspect the rendered visual diagnostic plot "
                        f"(`error_grid` / `residual_curve` / `spectrum`), refine the formulation until `tol <= {spec['tol']:.1e}` passes, and submit."
                    ),
                    "source_cmd": spec["target_contract"],
                    "verifier": {
                        "kind": NUMERICAL_OPT_KIND,
                        "numerical_opt": num_cfg,
                        "workspace_tar_gz": src_tar,
                        "target_starter_tar_gz": dst_tar,
                        "required_source_copies": {"LICENSE": "LICENSE"},
                        "target_contract": spec["target_contract"],
                        "public_cases": spec["pub_cases"],
                        "private_cases": spec["priv_cases"],
                    },
                }
                if spec["lang"] == "rust":
                    row["rust_compile_stats"] = {
                        "standalone_compile_s": standalone_stats.get("compile_s", 0.0),
                        "standalone_binary_bytes": standalone_stats.get("binary_bytes", 0),
                        "driver_compile_s": gold_compile.get("compile_s", 0.0),
                        "driver_binary_bytes": gold_compile.get("binary_bytes", 0),
                    }
                gold_plan = [
                    {"thinking": f"Explore real-OSS `{slug}` via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": f"Batch-read the empty entry stub `dst://{ef}`, the evaluation harness `src://solver/{df}`, and upstream `{slug}` code.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": f"Draft an initial baseline discretization from scratch in `dst://{ef}` to probe convergence behavior.", "write_files": {f"dst://{ef}": spec["attempt1"]}},
                    {"thinking": "Run `repo.run_test` to observe numerical error metrics and inspect the rendered diagnostic plot.", "tool": "repo.run_test", "args": {}},
                    {"thinking": spec["diag_note"], "write_files": {f"dst://{ef}": spec["gold"]}},
                    {"thinking": "Re-run `repo.run_test` to confirm the refined solver meets tolerance and inspect the clean diagnostic plot.", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Verified E2E solver from scratch (err={gold_err:.2e} <= {spec['tol']:.1e}). Submit.", "submit": f"Derived and implemented {spec['desc']} from scratch in `dst://{ef}` for `{slug}` (err={gold_err:.2e})."},
                ]
                neg_plan = [
                    {"thinking": "Negative control: leave empty stub unchanged.", "write_files": {f"dst://{ef}": spec["stub"]}},
                    {"thinking": "Submit empty stub.", "submit": "Empty stub negative control."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(
                    f"  [T2 {len(records):2d}/14] {tid} ({spec['lang']} / {oss_lang}, {len(code_files)} src, att1={att1_err:.1e} -> gold={gold_err:.1e})",
                    flush=True,
                )
                break
            except Exception as exc:
                print(f"  [T2 SKIP] {slug} ({spec['name']}): {str(exc)[:150]}", flush=True)
            gc.collect()
    return records


# =============================================================================
# TRACK 3A — Numerical Futamura F2/F3 Optimizing Specializers & Compiler-Generators
#            (8 tasks: 6 train / 2 dev — Rust 2, C++ 2, C 2, Go 1, Python 1)
#            `NumericalOptLoopEnv`, paired AB/BA speedup >= 2.0x
# =============================================================================

# --- T3A.1 (Rust): 2D Stencil DSL Futamura F2 Specializer ---
_T3A_STENCIL_RUST_DRV = r"""#[path = "main.rs"]
#[allow(dead_code)]
mod candidate;
#[path = "_baseline_src/kernels/main.rs"]
#[allow(dead_code)]
mod baseline;

use std::hint::black_box;
use std::io::{self, Read};
use std::time::Instant;

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let nx: usize = it.next().unwrap().parse().unwrap();
    let ny: usize = it.next().unwrap().parse().unwrap();
    let reps: usize = it.next().unwrap().parse().unwrap();
    let n_ops: usize = it.next().unwrap().parse().unwrap();
    let mut spec: Vec<(i32, i32, f64)> = Vec::with_capacity(n_ops);
    for _ in 0..n_ops {
        let dx: i32 = it.next().unwrap().parse().unwrap();
        let dy: i32 = it.next().unwrap().parse().unwrap();
        let w: f64 = it.next().unwrap().parse().unwrap();
        spec.push((dx, dy, w));
    }
    let grid: Vec<f64> = (0..nx * ny)
        .map(|k| ((k as f64) * 0.13).sin() + 0.5 * ((k as f64) * 0.07).cos())
        .collect();

    let base_plan = baseline::specialize_stencil(&spec);
    let cand_plan = candidate::specialize_stencil(&spec);
    let r_out = baseline::exec_stencil(&base_plan, nx, ny, &grid);
    let c_out = candidate::exec_stencil(&cand_plan, nx, ny, &grid);
    if c_out.len() != nx * ny {
        println!("{{\"rel_residual\": 1.0, \"speedup\": 0.01}}");
        return;
    }
    let mut err2 = 0.0;
    let mut ref2 = 0.0;
    for i in 0..nx * ny {
        let d = c_out[i] - r_out[i];
        if !d.is_finite() {
            println!("{{\"rel_residual\": 1.0, \"speedup\": 0.01}}");
            return;
        }
        err2 += d * d;
        ref2 += r_out[i] * r_out[i];
    }
    let rel = err2.sqrt() / ref2.sqrt().max(1e-30);
    let mut t_base = 0.0_f64;
    let mut t_cand = 0.0_f64;
    for round in 0..4 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..reps { black_box(baseline::exec_stencil(black_box(&base_plan), nx, ny, black_box(&grid))); }
            t_base += t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            for _ in 0..reps { black_box(candidate::exec_stencil(black_box(&cand_plan), nx, ny, black_box(&grid))); }
            t_cand += t1.elapsed().as_secs_f64();
        } else {
            let t1 = Instant::now();
            for _ in 0..reps { black_box(candidate::exec_stencil(black_box(&cand_plan), nx, ny, black_box(&grid))); }
            t_cand += t1.elapsed().as_secs_f64();
            let t0 = Instant::now();
            for _ in 0..reps { black_box(baseline::exec_stencil(black_box(&base_plan), nx, ny, black_box(&grid))); }
            t_base += t0.elapsed().as_secs_f64();
        }
    }
    let speedup = t_base / t_cand.max(1e-9);
    println!("{{\"rel_residual\": {:.12e}, \"speedup\": {:.4}}}", rel, speedup);
}
"""

_T3A_STENCIL_RUST_STARTER = r"""/// Generic 2D stencil DSL interpreter (stores raw unmerged taps and checks bounds per tap/cell).
pub struct StencilProgram {
    pub taps: Vec<(i32, i32, f64)>,
}

pub fn specialize_stencil(raw_taps: &[(i32, i32, f64)]) -> StencilProgram {
    StencilProgram { taps: raw_taps.to_vec() }
}

pub fn exec_stencil(prog: &StencilProgram, nx: usize, ny: usize, grid: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; nx * ny];
    for y in 0..ny {
        for x in 0..nx {
            let mut acc = 0.0;
            for &(dx, dy, w) in &prog.taps {
                let xx = x as i32 + dx;
                let yy = y as i32 + dy;
                if xx >= 0 && xx < nx as i32 && yy >= 0 && yy < ny as i32 {
                    acc += w * grid[(yy as usize) * nx + (xx as usize)];
                }
            }
            out[y * nx + x] = acc;
        }
    }
    out
}

#[allow(dead_code)]
fn main() {}
"""

_T3A_STENCIL_RUST_GOLD = r"""/// Futamura F2 2D stencil specializer: merges duplicate taps, prunes zeros, folds symmetric pairs,
/// and compiles a branch-free interior kernel + narrow boundary halo pass.
use std::collections::BTreeMap;

pub struct StencilProgram {
    pub taps: Vec<(i32, i32, f64)>,
    pub radius_x: usize,
    pub radius_y: usize,
    pub is_5pt: bool,
    pub w_c: f64,
    pub w_l: f64,
    pub w_r: f64,
    pub w_d: f64,
    pub w_u: f64,
}

pub fn specialize_stencil(raw_taps: &[(i32, i32, f64)]) -> StencilProgram {
    let mut merged: BTreeMap<(i32, i32), f64> = BTreeMap::new();
    for &(dx, dy, w) in raw_taps {
        *merged.entry((dx, dy)).or_insert(0.0) += w;
    }
    let mut taps: Vec<(i32, i32, f64)> = Vec::new();
    let mut rx = 0usize;
    let mut ry = 0usize;
    let mut is_5pt = true;
    let (mut wc, mut wl, mut wr, mut wd, mut wu) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for ((dx, dy), w) in merged {
        if w.abs() < 1e-15 { continue; }
        rx = rx.max(dx.unsigned_abs() as usize);
        ry = ry.max(dy.unsigned_abs() as usize);
        match (dx, dy) {
            (0, 0) => wc = w,
            (-1, 0) => wl = w,
            (1, 0) => wr = w,
            (0, -1) => wd = w,
            (0, 1) => wu = w,
            _ => is_5pt = false,
        }
        taps.push((dx, dy, w));
    }
    StencilProgram { taps, radius_x: rx, radius_y: ry, is_5pt, w_c: wc, w_l: wl, w_r: wr, w_d: wd, w_u: wu }
}

pub fn exec_stencil(prog: &StencilProgram, nx: usize, ny: usize, grid: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; nx * ny];
    let rx = prog.radius_x.min(nx / 2);
    let ry = prog.radius_y.min(ny / 2);

    // Specialized branch-free interior kernel
    if prog.is_5pt && nx > 2 && ny > 2 {
        let (wc, wl, wr, wd, wu) = (prog.w_c, prog.w_l, prog.w_r, prog.w_d, prog.w_u);
        for y in 1..(ny - 1) {
            let row_m = &grid[(y - 1) * nx..y * nx];
            let row_c = &grid[y * nx..(y + 1) * nx];
            let row_p = &grid[(y + 1) * nx..(y + 2) * nx];
            let dst = &mut out[y * nx..(y + 1) * nx];
            for x in 1..(nx - 1) {
                dst[x] = wc * row_c[x] + wl * row_c[x - 1] + wr * row_c[x + 1] + wd * row_m[x] + wu * row_p[x];
            }
        }
    } else if nx > 2 * rx && ny > 2 * ry {
        let taps = &prog.taps;
        for y in ry..(ny - ry) {
            let base_y = y * nx;
            for &(dx, dy, w) in taps {
                let src_y = ((y as isize + dy as isize) as usize) * nx;
                let dst = &mut out[base_y..base_y + nx];
                for x in rx..(nx - rx) {
                    let sx = (x as isize + dx as isize) as usize;
                    dst[x] += w * grid[src_y + sx];
                }
            }
        }
    }

    // Boundary halo cells only
    let eval_cell = |x: usize, y: usize| -> f64 {
        let mut acc = 0.0;
        for &(dx, dy, w) in &prog.taps {
            let xx = x as i32 + dx;
            let yy = y as i32 + dy;
            if xx >= 0 && xx < nx as i32 && yy >= 0 && yy < ny as i32 {
                acc += w * grid[(yy as usize) * nx + (xx as usize)];
            }
        }
        acc
    };
    for y in 0..ny {
        if y < ry || y >= ny - ry {
            for x in 0..nx { out[y * nx + x] = eval_cell(x, y); }
        } else {
            for x in 0..rx { out[y * nx + x] = eval_cell(x, y); }
            for x in (nx - rx)..nx { out[y * nx + x] = eval_cell(x, y); }
        }
    }
    out
}

#[allow(dead_code)]
fn main() {}
"""

_T3A_STENCIL_RUST_NEG = r"""pub struct StencilProgram;
pub fn specialize_stencil(_raw_taps: &[(i32, i32, f64)]) -> StencilProgram { StencilProgram }
pub fn exec_stencil(_prog: &StencilProgram, nx: usize, ny: usize, _grid: &[f64]) -> Vec<f64> { vec![0.0; nx * ny] }
#[allow(dead_code)]
fn main() {}
"""

# --- T3A.2 (Rust): AD Expression-Graph Futamura F2/F3 Compiler-Generator ---
_T3A_ADGRAPH_RUST_DRV = r"""#[path = "main.rs"]
#[allow(dead_code)]
mod candidate;
#[path = "_baseline_src/kernels/main.rs"]
#[allow(dead_code)]
mod baseline;

use std::hint::black_box;
use std::io::{self, Read};
use std::time::Instant;

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let n_pts: usize = it.next().unwrap().parse().unwrap();
    let reps: usize = it.next().unwrap().parse().unwrap();
    let n_nodes: usize = it.next().unwrap().parse().unwrap();
    let mut graph_src: Vec<(String, String, String, String, f64)> = Vec::with_capacity(n_nodes);
    for _ in 0..n_nodes {
        let name = it.next().unwrap().to_string();
        let op = it.next().unwrap().to_string();
        let a = it.next().unwrap().to_string();
        let b = it.next().unwrap().to_string();
        let c: f64 = it.next().unwrap().parse().unwrap();
        graph_src.push((name, op, a, b, c));
    }
    let out_name = it.next().unwrap().to_string();
    let pts: Vec<[f64; 4]> = (0..n_pts)
        .map(|k| {
            let t = 0.1 + 0.01 * (k as f64);
            [t.sin() + 1.2, t.cos() + 1.3, (0.7 * t).sin() + 1.1, 0.5 + 0.2 * (0.3 * t).cos()]
        })
        .collect();

    let base_plan = baseline::compile_ad_graph(&graph_src, &out_name);
    let cand_plan = candidate::compile_ad_graph(&graph_src, &out_name);
    let r_out = baseline::eval_grad_batch(&base_plan, &pts);
    let c_out = candidate::eval_grad_batch(&cand_plan, &pts);
    if c_out.len() != n_pts {
        println!("{{\"rel_residual\": 1.0, \"speedup\": 0.01}}");
        return;
    }
    let mut err2 = 0.0;
    let mut ref2 = 0.0;
    for i in 0..n_pts {
        for j in 0..5 {
            let d = c_out[i][j] - r_out[i][j];
            if !d.is_finite() {
                println!("{{\"rel_residual\": 1.0, \"speedup\": 0.01}}");
                return;
            }
            err2 += d * d;
            ref2 += r_out[i][j] * r_out[i][j];
        }
    }
    let rel = err2.sqrt() / ref2.sqrt().max(1e-30);
    let mut t_base = 0.0_f64;
    let mut t_cand = 0.0_f64;
    for round in 0..4 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..reps { black_box(baseline::eval_grad_batch(black_box(&base_plan), black_box(&pts))); }
            t_base += t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            for _ in 0..reps { black_box(candidate::eval_grad_batch(black_box(&cand_plan), black_box(&pts))); }
            t_cand += t1.elapsed().as_secs_f64();
        } else {
            let t1 = Instant::now();
            for _ in 0..reps { black_box(candidate::eval_grad_batch(black_box(&cand_plan), black_box(&pts))); }
            t_cand += t1.elapsed().as_secs_f64();
            let t0 = Instant::now();
            for _ in 0..reps { black_box(baseline::eval_grad_batch(black_box(&base_plan), black_box(&pts))); }
            t_base += t0.elapsed().as_secs_f64();
        }
    }
    let speedup = t_base / t_cand.max(1e-9);
    println!("{{\"rel_residual\": {:.12e}, \"speedup\": {:.4}}}", rel, speedup);
}
"""

_T3A_ADGRAPH_RUST_STARTER = r"""/// Generic string-keyed reverse-mode AD expression-graph interpreter.
use std::collections::HashMap;

pub struct AdProgram {
    pub nodes: Vec<(String, String, String, String, f64)>,
    pub out_name: String,
}

pub fn compile_ad_graph(nodes: &[(String, String, String, String, f64)], out_name: &str) -> AdProgram {
    AdProgram { nodes: nodes.to_vec(), out_name: out_name.to_string() }
}

pub fn eval_grad_batch(prog: &AdProgram, pts: &[[f64; 4]]) -> Vec<[f64; 5]> {
    let mut res = Vec::with_capacity(pts.len());
    for p in pts {
        let mut val: HashMap<String, f64> = HashMap::new();
        val.insert("x0".to_string(), p[0]);
        val.insert("x1".to_string(), p[1]);
        val.insert("x2".to_string(), p[2]);
        val.insert("x3".to_string(), p[3]);
        for (name, op, a, b, c) in &prog.nodes {
            let v = match op.as_str() {
                "const" => *c,
                "add" => val[a] + val[b],
                "sub" => val[a] - val[b],
                "mul" => val[a] * val[b],
                "sin" => val[a].sin(),
                "exp" => val[a].exp(),
                "sq" => val[a] * val[a],
                _ => 0.0,
            };
            val.insert(name.clone(), v);
        }
        let mut adj: HashMap<String, f64> = HashMap::new();
        adj.insert(prog.out_name.clone(), 1.0);
        for (name, op, a, b, _c) in prog.nodes.iter().rev() {
            let g = *adj.get(name).unwrap_or(&0.0);
            if g == 0.0 { continue; }
            match op.as_str() {
                "add" => { *adj.entry(a.clone()).or_insert(0.0) += g; *adj.entry(b.clone()).or_insert(0.0) += g; }
                "sub" => { *adj.entry(a.clone()).or_insert(0.0) += g; *adj.entry(b.clone()).or_insert(0.0) -= g; }
                "mul" => {
                    let va = val[a]; let vb = val[b];
                    *adj.entry(a.clone()).or_insert(0.0) += g * vb;
                    *adj.entry(b.clone()).or_insert(0.0) += g * va;
                }
                "sin" => { *adj.entry(a.clone()).or_insert(0.0) += g * val[a].cos(); }
                "exp" => { *adj.entry(a.clone()).or_insert(0.0) += g * val[name]; }
                "sq" => { *adj.entry(a.clone()).or_insert(0.0) += g * 2.0 * val[a]; }
                _ => {}
            }
        }
        res.push([
            val[&prog.out_name],
            *adj.get("x0").unwrap_or(&0.0),
            *adj.get("x1").unwrap_or(&0.0),
            *adj.get("x2").unwrap_or(&0.0),
            *adj.get("x3").unwrap_or(&0.0),
        ]);
    }
    res
}

#[allow(dead_code)]
fn main() {}
"""

_T3A_ADGRAPH_RUST_GOLD = r"""/// Futamura F2/F3 AD Graph Compiler-Generator: lowers string-keyed DAG into constant-folded,
/// dead-node-eliminated, flat integer-register bytecode with zero heap allocations per sample.
use std::collections::HashMap;

#[derive(Clone, Copy)]
enum Op { Const(f64), Add, Sub, Mul, Sin, Exp, Sq }

#[derive(Clone, Copy)]
struct Inst { dst: usize, op: Op, a: usize, b: usize }

pub struct AdProgram {
    insts: Vec<Inst>,
    n_regs: usize,
    out_reg: usize,
}

pub fn compile_ad_graph(nodes: &[(String, String, String, String, f64)], out_name: &str) -> AdProgram {
    let mut sym: HashMap<String, usize> = HashMap::new();
    sym.insert("x0".to_string(), 0);
    sym.insert("x1".to_string(), 1);
    sym.insert("x2".to_string(), 2);
    sym.insert("x3".to_string(), 3);
    let mut const_val: HashMap<usize, f64> = HashMap::new();
    let mut raw_insts: Vec<Inst> = Vec::with_capacity(nodes.len());
    let mut next_reg = 4usize;

    for (name, op, a, b, c) in nodes {
        let ra = *sym.get(a).unwrap_or(&0);
        let rb = *sym.get(b).unwrap_or(&0);
        let dst = next_reg;
        next_reg += 1;
        sym.insert(name.clone(), dst);
        let folded: Option<f64> = match op.as_str() {
            "const" => Some(*c),
            "add" => const_val.get(&ra).and_then(|x| const_val.get(&rb).map(|y| x + y)),
            "sub" => const_val.get(&ra).and_then(|x| const_val.get(&rb).map(|y| x - y)),
            "mul" => const_val.get(&ra).and_then(|x| const_val.get(&rb).map(|y| x * y)),
            "sin" => const_val.get(&ra).map(|x| x.sin()),
            "exp" => const_val.get(&ra).map(|x| x.exp()),
            "sq" => const_val.get(&ra).map(|x| x * x),
            _ => Some(0.0),
        };
        if let Some(cv) = folded {
            const_val.insert(dst, cv);
            raw_insts.push(Inst { dst, op: Op::Const(cv), a: 0, b: 0 });
        } else {
            let iop = match op.as_str() {
                "add" => Op::Add,
                "sub" => Op::Sub,
                "mul" => Op::Mul,
                "sin" => Op::Sin,
                "exp" => Op::Exp,
                "sq" => Op::Sq,
                _ => Op::Const(0.0),
            };
            raw_insts.push(Inst { dst, op: iop, a: ra, b: rb });
        }
    }
    let out_reg = *sym.get(out_name).unwrap_or(&0);
    // Dead-code elimination backward from out_reg
    let mut live = vec![false; next_reg];
    live[out_reg] = true;
    for inst in raw_insts.iter().rev() {
        if live[inst.dst] {
            match inst.op {
                Op::Const(_) => {}
                Op::Add | Op::Sub | Op::Mul => { live[inst.a] = true; live[inst.b] = true; }
                Op::Sin | Op::Exp | Op::Sq => { live[inst.a] = true; }
            }
        }
    }
    let insts: Vec<Inst> = raw_insts.into_iter().filter(|ins| live[ins.dst]).collect();
    AdProgram { insts, n_regs: next_reg, out_reg }
}

pub fn eval_grad_batch(prog: &AdProgram, pts: &[[f64; 4]]) -> Vec<[f64; 5]> {
    let mut res = Vec::with_capacity(pts.len());
    let mut vals = vec![0.0_f64; prog.n_regs];
    let mut adj = vec![0.0_f64; prog.n_regs];
    for p in pts {
        vals[0] = p[0]; vals[1] = p[1]; vals[2] = p[2]; vals[3] = p[3];
        for ins in &prog.insts {
            vals[ins.dst] = match ins.op {
                Op::Const(c) => c,
                Op::Add => vals[ins.a] + vals[ins.b],
                Op::Sub => vals[ins.a] - vals[ins.b],
                Op::Mul => vals[ins.a] * vals[ins.b],
                Op::Sin => vals[ins.a].sin(),
                Op::Exp => vals[ins.a].exp(),
                Op::Sq => { let v = vals[ins.a]; v * v }
            };
        }
        adj.fill(0.0);
        adj[prog.out_reg] = 1.0;
        for ins in prog.insts.iter().rev() {
            let g = adj[ins.dst];
            if g == 0.0 { continue; }
            match ins.op {
                Op::Const(_) => {}
                Op::Add => { adj[ins.a] += g; adj[ins.b] += g; }
                Op::Sub => { adj[ins.a] += g; adj[ins.b] -= g; }
                Op::Mul => { adj[ins.a] += g * vals[ins.b]; adj[ins.b] += g * vals[ins.a]; }
                Op::Sin => { adj[ins.a] += g * vals[ins.a].cos(); }
                Op::Exp => { adj[ins.a] += g * vals[ins.dst]; }
                Op::Sq => { adj[ins.a] += g * 2.0 * vals[ins.a]; }
            }
        }
        res.push([vals[prog.out_reg], adj[0], adj[1], adj[2], adj[3]]);
    }
    res
}

#[allow(dead_code)]
fn main() {}
"""

_T3A_ADGRAPH_RUST_NEG = r"""pub struct AdProgram;
pub fn compile_ad_graph(_nodes: &[(String, String, String, String, f64)], _out_name: &str) -> AdProgram { AdProgram }
pub fn eval_grad_batch(_prog: &AdProgram, pts: &[[f64; 4]]) -> Vec<[f64; 5]> { vec![[0.0; 5]; pts.len()] }
#[allow(dead_code)]
fn main() {}
"""

# --- T3A.3 (C++): Sparse COO/CSR Pattern Futamura F2 Specializer ---
_T3A_CSR_CPP_DRV = r"""#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <utility>
#include <vector>
#include "specializer.hpp"

struct BaseSpmvPlan {
    int n;
    std::vector<std::map<int, double>> rows;
};

static BaseSpmvPlan base_specialize_spmv(int n, const std::vector<int>& ri, const std::vector<int>& ci, const std::vector<double>& vs) {
    BaseSpmvPlan p;
    p.n = n;
    p.rows.resize(n);
    for (size_t k = 0; k < ri.size(); ++k) p.rows[ri[k]][ci[k]] += vs[k];
    return p;
}

static std::vector<double> base_exec_spmv(const BaseSpmvPlan& p, const std::vector<double>& x) {
    std::vector<double> y(p.n, 0.0);
    for (int i = 0; i < p.n; ++i) {
        double s = 0.0;
        for (const auto& kv : p.rows[i]) s += kv.second * x[kv.first];
        y[i] = s;
    }
    return y;
}

int main() {
    int n = 0, nnz = 0, reps = 100;
    if (!(std::cin >> n >> nnz >> reps)) return 2;
    std::vector<int> ri(nnz), ci(nnz);
    std::vector<double> vs(nnz);
    for (int k = 0; k < nnz; ++k) std::cin >> ri[k] >> ci[k] >> vs[k];
    std::vector<double> x(n);
    for (int i = 0; i < n; ++i) x[i] = std::sin(0.17 * (i + 1)) + 0.3 * std::cos(0.41 * i);

    auto bp = base_specialize_spmv(n, ri, ci, vs);
    auto cp = specialize_spmv(n, ri, ci, vs);
    auto ry = base_exec_spmv(bp, x);
    auto cy = exec_spmv(cp, x);
    if ((int)cy.size() != n) { std::printf("{\"rel_residual\": 1.0, \"speedup\": 0.01}\n"); return 0; }
    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = cy[i] - ry[i];
        if (!std::isfinite(d)) { std::printf("{\"rel_residual\": 1.0, \"speedup\": 0.01}\n"); return 0; }
        err2 += d * d; ref2 += ry[i] * ry[i];
    }
    double rel = std::sqrt(err2) / std::max(std::sqrt(ref2), 1e-30);
    volatile double sink = 0.0;
    double tb = 0.0, tc = 0.0;
    for (int rd = 0; rd < 4; ++rd) {
        if (rd % 2 == 0) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) { auto y = base_exec_spmv(bp, x); sink += y[r % n]; }
            tb += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            auto t1 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) { auto y = exec_spmv(cp, x); sink += y[r % n]; }
            tc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        } else {
            auto t1 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) { auto y = exec_spmv(cp, x); sink += y[r % n]; }
            tc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) { auto y = base_exec_spmv(bp, x); sink += y[r % n]; }
            tb += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
    }
    (void)sink;
    std::printf("{\"rel_residual\": %.12e, \"speedup\": %.4f}\n", rel, tb / std::max(tc, 1e-9));
    return 0;
}
"""

_T3A_CSR_CPP_STARTER = r"""#include <map>
#include <vector>

struct SpmvPlan {
    int n;
    std::vector<std::map<int, double>> rows;
};

inline SpmvPlan specialize_spmv(int n, const std::vector<int>& ri, const std::vector<int>& ci, const std::vector<double>& vs) {
    SpmvPlan p;
    p.n = n;
    p.rows.resize(n);
    for (size_t k = 0; k < ri.size(); ++k) p.rows[ri[k]][ci[k]] += vs[k];
    return p;
}

inline std::vector<double> exec_spmv(const SpmvPlan& p, const std::vector<double>& x) {
    std::vector<double> y(p.n, 0.0);
    for (int i = 0; i < p.n; ++i) {
        double s = 0.0;
        for (const auto& kv : p.rows[i]) s += kv.second * x[kv.first];
        y[i] = s;
    }
    return y;
}
"""

_T3A_CSR_CPP_GOLD = r"""#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

struct SpmvPlan {
    int n;
    std::vector<int> rp;
    std::vector<int> ci;
    std::vector<double> vs;
};

inline SpmvPlan specialize_spmv(int n, const std::vector<int>& ri, const std::vector<int>& ci_in, const std::vector<double>& vs_in) {
    std::vector<std::vector<std::pair<int, double>>> tmp(n);
    for (size_t k = 0; k < ri.size(); ++k) tmp[ri[k]].push_back({ci_in[k], vs_in[k]});
    SpmvPlan p;
    p.n = n;
    p.rp.resize(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        auto& row = tmp[i];
        std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t k = 0; k < row.size(); ) {
            int col = row[k].first;
            double acc = row[k].second;
            ++k;
            while (k < row.size() && row[k].first == col) { acc += row[k].second; ++k; }
            if (std::fabs(acc) > 1e-15) {
                p.ci.push_back(col);
                p.vs.push_back(acc);
            }
        }
        p.rp[i + 1] = (int)p.ci.size();
    }
    return p;
}

inline std::vector<double> exec_spmv(const SpmvPlan& p, const std::vector<double>& x) {
    std::vector<double> y(p.n, 0.0);
    const int* rp = p.rp.data();
    const int* ci = p.ci.data();
    const double* vs = p.vs.data();
    const double* xp = x.data();
    for (int i = 0; i < p.n; ++i) {
        int b = rp[i], e = rp[i + 1];
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        int k = b;
        for (; k + 4 <= e; k += 4) {
            s0 += vs[k] * xp[ci[k]];
            s1 += vs[k + 1] * xp[ci[k + 1]];
            s2 += vs[k + 2] * xp[ci[k + 2]];
            s3 += vs[k + 3] * xp[ci[k + 3]];
        }
        double s = (s0 + s1) + (s2 + s3);
        for (; k < e; ++k) s += vs[k] * xp[ci[k]];
        y[i] = s;
    }
    return y;
}
"""

_T3A_CSR_CPP_NEG = r"""#include <vector>
struct SpmvPlan { int n; };
inline SpmvPlan specialize_spmv(int n, const std::vector<int>&, const std::vector<int>&, const std::vector<double>&) { return SpmvPlan{n}; }
inline std::vector<double> exec_spmv(const SpmvPlan& p, const std::vector<double>&) { return std::vector<double>(p.n, 0.0); }
"""

# --- T3A.4 (C++): Runge-Kutta Butcher Tableau Futamura F2 Specializer ---
_T3A_RK_CPP_DRV = r"""#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <utility>
#include <vector>
#include "specializer.hpp"

struct BaseRkPlan { int s; std::vector<double> A, b, c; };

static std::vector<double> base_eval_rhs(const std::vector<double>& y) {
    int d = (int)y.size();
    std::vector<double> dy(d, 0.0);
    for (int i = 0; i < d; ++i) {
        double prev = (i > 0) ? y[i - 1] : 0.0;
        double next = (i + 1 < d) ? y[i + 1] : 0.0;
        dy[i] = -0.6 * y[i] + 0.25 * (prev + next) - 0.1 * y[i] * y[i] * y[i];
    }
    return dy;
}

static std::vector<double> base_integrate_tableau(const BaseRkPlan& p, const std::vector<double>& y0, double dt, int steps) {
    int d = (int)y0.size();
    std::vector<double> y = y0;
    for (int step = 0; step < steps; ++step) {
        std::vector<std::vector<double>> K(p.s);
        for (int i = 0; i < p.s; ++i) {
            std::vector<double> yi = y;
            for (int j = 0; j < p.s; ++j) {
                double aij = p.A[i * p.s + j];
                if (j < i) {
                    for (int k = 0; k < d; ++k) yi[k] += dt * aij * K[j][k];
                }
            }
            K[i] = base_eval_rhs(yi);
        }
        for (int i = 0; i < p.s; ++i)
            for (int k = 0; k < d; ++k) y[k] += dt * p.b[i] * K[i][k];
    }
    return y;
}

int main() {
    int s = 0, d = 0, steps = 0, reps = 10;
    double dt = 0.01;
    if (!(std::cin >> s >> d >> steps >> dt >> reps)) return 2;
    std::vector<double> A(s * s), b(s), c(s);
    for (int i = 0; i < s * s; ++i) std::cin >> A[i];
    for (int i = 0; i < s; ++i) std::cin >> b[i];
    for (int i = 0; i < s; ++i) std::cin >> c[i];
    std::vector<double> y0(d);
    for (int i = 0; i < d; ++i) y0[i] = 0.5 * std::sin(0.3 * (i + 1)) + 0.2;

    BaseRkPlan bp{s, A, b, c};
    auto cp = specialize_tableau(s, A, b, c);
    auto ry = base_integrate_tableau(bp, y0, dt, steps);
    auto cy = integrate_tableau(cp, y0, dt, steps);
    if ((int)cy.size() != d) { std::printf("{\"rel_residual\": 1.0, \"speedup\": 0.01}\n"); return 0; }
    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < d; ++i) {
        double diff = cy[i] - ry[i];
        if (!std::isfinite(diff)) { std::printf("{\"rel_residual\": 1.0, \"speedup\": 0.01}\n"); return 0; }
        err2 += diff * diff; ref2 += ry[i] * ry[i];
    }
    double rel = std::sqrt(err2) / std::max(std::sqrt(ref2), 1e-30);
    volatile double sink = 0.0;
    double tb = 0.0, tc = 0.0;
    for (int rd = 0; rd < 4; ++rd) {
        if (rd % 2 == 0) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) { auto y = base_integrate_tableau(bp, y0, dt, steps); sink += y[0]; }
            tb += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            auto t1 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) { auto y = integrate_tableau(cp, y0, dt, steps); sink += y[0]; }
            tc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        } else {
            auto t1 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) { auto y = integrate_tableau(cp, y0, dt, steps); sink += y[0]; }
            tc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) { auto y = base_integrate_tableau(bp, y0, dt, steps); sink += y[0]; }
            tb += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
    }
    (void)sink;
    std::printf("{\"rel_residual\": %.12e, \"speedup\": %.4f}\n", rel, tb / std::max(tc, 1e-9));
    return 0;
}
"""

_T3A_RK_CPP_STARTER = r"""#include <cmath>
#include <vector>

struct RkPlan {
    int s;
    std::vector<double> A, b, c;
};

inline RkPlan specialize_tableau(int s, const std::vector<double>& A, const std::vector<double>& b, const std::vector<double>& c) {
    return RkPlan{s, A, b, c};
}

inline std::vector<double> eval_ode_rhs(const std::vector<double>& y) {
    int d = (int)y.size();
    std::vector<double> dy(d, 0.0);
    for (int i = 0; i < d; ++i) {
        double prev = (i > 0) ? y[i - 1] : 0.0;
        double next = (i + 1 < d) ? y[i + 1] : 0.0;
        dy[i] = -0.6 * y[i] + 0.25 * (prev + next) - 0.1 * y[i] * y[i] * y[i];
    }
    return dy;
}

inline std::vector<double> integrate_tableau(const RkPlan& p, const std::vector<double>& y0, double dt, int steps) {
    int d = (int)y0.size();
    std::vector<double> y = y0;
    for (int step = 0; step < steps; ++step) {
        std::vector<std::vector<double>> K(p.s);
        for (int i = 0; i < p.s; ++i) {
            std::vector<double> yi = y;
            for (int j = 0; j < p.s; ++j) {
                double aij = p.A[i * p.s + j];
                if (j < i) {
                    for (int k = 0; k < d; ++k) yi[k] += dt * aij * K[j][k];
                }
            }
            K[i] = eval_ode_rhs(yi);
        }
        for (int i = 0; i < p.s; ++i) {
            for (int k = 0; k < d; ++k) y[k] += dt * p.b[i] * K[i][k];
        }
    }
    return y;
}
"""

_T3A_RK_CPP_GOLD = r"""#include <cmath>
#include <utility>
#include <vector>

struct RkPlan {
    int s;
    std::vector<std::vector<std::pair<int, double>>> stage_nz;
    std::vector<std::pair<int, double>> b_nz;
};

inline RkPlan specialize_tableau(int s, const std::vector<double>& A, const std::vector<double>& b, const std::vector<double>& /*c*/) {
    RkPlan p;
    p.s = s;
    p.stage_nz.resize(s);
    for (int i = 0; i < s; ++i) {
        for (int j = 0; j < i; ++j) {
            double v = A[i * s + j];
            if (std::fabs(v) > 1e-15) p.stage_nz[i].push_back({j, v});
        }
        if (std::fabs(b[i]) > 1e-15) p.b_nz.push_back({i, b[i]});
    }
    return p;
}

inline void eval_ode_rhs_inplace(int d, const double* y, double* dy) {
    if (d <= 0) return;
    double y0 = y[0];
    dy[0] = -0.6 * y0 + 0.25 * (d > 1 ? y[1] : 0.0) - 0.1 * y0 * y0 * y0;
    for (int i = 1; i < d - 1; ++i) {
        double yi = y[i];
        dy[i] = -0.6 * yi + 0.25 * (y[i - 1] + y[i + 1]) - 0.1 * yi * yi * yi;
    }
    if (d > 1) {
        double yl = y[d - 1];
        dy[d - 1] = -0.6 * yl + 0.25 * y[d - 2] - 0.1 * yl * yl * yl;
    }
}

inline std::vector<double> integrate_tableau(const RkPlan& p, const std::vector<double>& y0, double dt, int steps) {
    const int d = (int)y0.size();
    std::vector<double> y = y0;
    std::vector<double> yi(d);
    std::vector<double> K(p.s * d);
    double* yp = y.data();
    double* yip = yi.data();
    double* Kp = K.data();
    for (int step = 0; step < steps; ++step) {
        for (int i = 0; i < p.s; ++i) {
            const auto& deps = p.stage_nz[i];
            if (deps.empty()) {
                eval_ode_rhs_inplace(d, yp, Kp + i * d);
            } else if (deps.size() == 1) {
                const double w0 = dt * deps[0].second;
                const double* k0 = Kp + deps[0].first * d;
                for (int k = 0; k < d; ++k) yip[k] = yp[k] + w0 * k0[k];
                eval_ode_rhs_inplace(d, yip, Kp + i * d);
            } else {
                for (int k = 0; k < d; ++k) yip[k] = yp[k];
                for (const auto& kv : deps) {
                    const double w = dt * kv.second;
                    const double* kj = Kp + kv.first * d;
                    for (int k = 0; k < d; ++k) yip[k] += w * kj[k];
                }
                eval_ode_rhs_inplace(d, yip, Kp + i * d);
            }
        }
        for (const auto& kv : p.b_nz) {
            const double w = dt * kv.second;
            const double* ki = Kp + kv.first * d;
            for (int k = 0; k < d; ++k) yp[k] += w * ki[k];
        }
    }
    return y;
}
"""

_T3A_RK_CPP_NEG = r"""#include <vector>
struct RkPlan { int s; };
inline RkPlan specialize_tableau(int s, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&) { return RkPlan{s}; }
inline std::vector<double> integrate_tableau(const RkPlan&, const std::vector<double>& y0, double, int) { return std::vector<double>(y0.size(), 0.0); }
"""

# --- T3A.5 (C): Chebyshev / Polynomial Expression-Tree Futamura F2/F3 Specializer ---
_T3A_CHEB_C_DRV = r"""#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct { int kind; int deg; double c; } PolyTerm;
typedef struct CompiledPoly CompiledPoly;

extern CompiledPoly* cand_specialize(int n_terms, const PolyTerm *terms);
extern void cand_eval_batch(const CompiledPoly *p, int m, const double *xs, double *out);
extern void cand_free(CompiledPoly *p);

static double base_eval_one(int n_terms, const PolyTerm *terms, double x) {
    double s = 0.0;
    for (int i = 0; i < n_terms; i++) {
        if (terms[i].kind == 0) {
            s += terms[i].c * pow(x, (double)terms[i].deg);
        } else {
            s += terms[i].c * cos((double)terms[i].deg * acos(x));
        }
    }
    return s;
}

static void base_eval_batch(int n_terms, const PolyTerm *terms, int m, const double *xs, double *out) {
    for (int i = 0; i < m; i++) out[i] = base_eval_one(n_terms, terms, xs[i]);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(void) {
    int n_terms = 0, m = 0, reps = 20;
    if (scanf("%d %d %d", &n_terms, &m, &reps) != 3) return 2;
    PolyTerm *terms = calloc(n_terms, sizeof(PolyTerm));
    for (int i = 0; i < n_terms; i++) scanf("%d %d %lf", &terms[i].kind, &terms[i].deg, &terms[i].c);
    double *xs = calloc(m, sizeof(double));
    double *ry = calloc(m, sizeof(double));
    double *cy = calloc(m, sizeof(double));
    for (int i = 0; i < m; i++) xs[i] = -0.95 + 1.9 * i / (m - 1);

    CompiledPoly *cp = cand_specialize(n_terms, terms);
    base_eval_batch(n_terms, terms, m, xs, ry);
    cand_eval_batch(cp, m, xs, cy);
    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < m; i++) {
        if (!isfinite(cy[i])) { printf("{\"rel_residual\": 1.0, \"speedup\": 0.01}\n"); return 0; }
        double d = cy[i] - ry[i];
        err2 += d * d; ref2 += ry[i] * ry[i];
    }
    double rel = sqrt(err2) / (sqrt(ref2) > 1e-30 ? sqrt(ref2) : 1e-30);
    double tb = 0.0, tc = 0.0;
    volatile double sink = 0.0;
    for (int rd = 0; rd < 4; rd++) {
        if (rd % 2 == 0) {
            double t0 = now_s();
            for (int r = 0; r < reps; r++) { base_eval_batch(n_terms, terms, m, xs, ry); sink += ry[r % m]; }
            tb += now_s() - t0;
            double t1 = now_s();
            for (int r = 0; r < reps; r++) { cand_eval_batch(cp, m, xs, cy); sink += cy[r % m]; }
            tc += now_s() - t1;
        } else {
            double t1 = now_s();
            for (int r = 0; r < reps; r++) { cand_eval_batch(cp, m, xs, cy); sink += cy[r % m]; }
            tc += now_s() - t1;
            double t0 = now_s();
            for (int r = 0; r < reps; r++) { base_eval_batch(n_terms, terms, m, xs, ry); sink += ry[r % m]; }
            tb += now_s() - t0;
        }
    }
    (void)sink;
    printf("{\"rel_residual\": %.12e, \"speedup\": %.4f}\n", rel, tb / (tc > 1e-9 ? tc : 1e-9));
    cand_free(cp); free(terms); free(xs); free(ry); free(cy);
    return 0;
}
"""

_T3A_CHEB_C_STARTER = r"""#include <math.h>
#include <stdlib.h>

typedef struct { int kind; int deg; double c; } PolyTerm;
typedef struct CompiledPoly { int n_terms; PolyTerm *terms; } CompiledPoly;

CompiledPoly* cand_specialize(int n_terms, const PolyTerm *terms) {
    CompiledPoly *p = calloc(1, sizeof(CompiledPoly));
    p->n_terms = n_terms;
    p->terms = calloc(n_terms, sizeof(PolyTerm));
    for (int i = 0; i < n_terms; i++) p->terms[i] = terms[i];
    return p;
}

void cand_eval_batch(const CompiledPoly *p, int m, const double *xs, double *out) {
    for (int i = 0; i < m; i++) {
        double x = xs[i], s = 0.0;
        for (int k = 0; k < p->n_terms; k++) {
            if (p->terms[k].kind == 0) s += p->terms[k].c * pow(x, (double)p->terms[k].deg);
            else s += p->terms[k].c * cos((double)p->terms[k].deg * acos(x));
        }
        out[i] = s;
    }
}

void cand_free(CompiledPoly *p) { free(p->terms); free(p); }
"""

_T3A_CHEB_C_GOLD = r"""#include <stdlib.h>

typedef struct { int kind; int deg; double c; } PolyTerm;
typedef struct CompiledPoly {
    int max_mono;
    double *mono;
    int max_cheb;
    double *cheb;
} CompiledPoly;

/* Futamura F2/F3 specializer: merges all monomial terms into Horner table & all Chebyshev terms into Clenshaw table. */
CompiledPoly* cand_specialize(int n_terms, const PolyTerm *terms) {
    int mm = -1, mc = -1;
    for (int i = 0; i < n_terms; i++) {
        if (terms[i].kind == 0 && terms[i].deg > mm) mm = terms[i].deg;
        if (terms[i].kind == 1 && terms[i].deg > mc) mc = terms[i].deg;
    }
    CompiledPoly *p = calloc(1, sizeof(CompiledPoly));
    p->max_mono = mm;
    p->max_cheb = mc;
    if (mm >= 0) p->mono = calloc(mm + 1, sizeof(double));
    if (mc >= 0) p->cheb = calloc(mc + 1, sizeof(double));
    for (int i = 0; i < n_terms; i++) {
        if (terms[i].kind == 0) p->mono[terms[i].deg] += terms[i].c;
        else p->cheb[terms[i].deg] += terms[i].c;
    }
    return p;
}

void cand_eval_batch(const CompiledPoly *p, int m, const double *xs, double *out) {
    const int mm = p->max_mono, mc = p->max_cheb;
    const double *mono = p->mono, *cheb = p->cheb;
    for (int i = 0; i < m; i++) {
        double x = xs[i];
        double acc = 0.0;
        if (mm >= 0) {
            double h = mono[mm];
            for (int d = mm - 1; d >= 0; d--) h = h * x + mono[d];
            acc += h;
        }
        if (mc >= 0) {
            /* Clenshaw recurrence for sum_{k=0}^{mc} cheb[k] T_k(x) */
            double b2 = 0.0, b1 = 0.0, two_x = 2.0 * x;
            for (int k = mc; k >= 1; k--) {
                double b0 = cheb[k] + two_x * b1 - b2;
                b2 = b1; b1 = b0;
            }
            acc += cheb[0] + x * b1 - b2;
        }
        out[i] = acc;
    }
}

void cand_free(CompiledPoly *p) { free(p->mono); free(p->cheb); free(p); }
"""

_T3A_CHEB_C_NEG = r"""#include <stdlib.h>
typedef struct { int kind; int deg; double c; } PolyTerm;
typedef struct CompiledPoly { int dummy; } CompiledPoly;
CompiledPoly* cand_specialize(int n_terms, const PolyTerm *terms) { (void)n_terms; (void)terms; return calloc(1, sizeof(CompiledPoly)); }
void cand_eval_batch(const CompiledPoly *p, int m, const double *xs, double *out) { (void)p; (void)xs; for (int i = 0; i < m; i++) out[i] = 0.0; }
void cand_free(CompiledPoly *p) { free(p); }
"""

# --- T3A.6 (C): Modular DSP FIR+IIR Biquad Filter-Graph Futamura F2 Specializer ---
_T3A_DSP_C_DRV = r"""#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { int type; double c[6]; } FilterNode; /* type 0: gain c[0]; type 1: biquad b0,b1,b2,a1,a2 */
typedef struct CompiledGraph CompiledGraph;

extern CompiledGraph* dsp_specialize(int n_nodes, const FilterNode *nodes);
extern void dsp_run(const CompiledGraph *g, int n_samples, const double *in, double *out);
extern void dsp_free(CompiledGraph *g);

static void base_run(int n_nodes, const FilterNode *nodes, int n, const double *in, double *out) {
    double *cur = calloc(n, sizeof(double));
    memcpy(cur, in, n * sizeof(double));
    for (int k = 0; k < n_nodes; k++) {
        double *nxt = calloc(n, sizeof(double));
        if (nodes[k].type == 0) {
            double g = nodes[k].c[0];
            for (int i = 0; i < n; i++) nxt[i] = g * cur[i];
        } else {
            double b0 = nodes[k].c[0], b1 = nodes[k].c[1], b2 = nodes[k].c[2], a1 = nodes[k].c[3], a2 = nodes[k].c[4];
            double x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0;
            for (int i = 0; i < n; i++) {
                double x0 = cur[i];
                double y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
                x2 = x1; x1 = x0; y2 = y1; y1 = y0;
                nxt[i] = y0;
            }
        }
        free(cur);
        cur = nxt;
    }
    memcpy(out, cur, n * sizeof(double));
    free(cur);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(void) {
    int n_nodes = 0, n_samp = 0, reps = 20;
    if (scanf("%d %d %d", &n_nodes, &n_samp, &reps) != 3) return 2;
    FilterNode *nodes = calloc(n_nodes, sizeof(FilterNode));
    for (int k = 0; k < n_nodes; k++) {
        scanf("%d %lf %lf %lf %lf %lf", &nodes[k].type, &nodes[k].c[0], &nodes[k].c[1], &nodes[k].c[2], &nodes[k].c[3], &nodes[k].c[4]);
    }
    double *in = calloc(n_samp, sizeof(double));
    double *ry = calloc(n_samp, sizeof(double));
    double *cy = calloc(n_samp, sizeof(double));
    for (int i = 0; i < n_samp; i++) in[i] = sin(0.05 * i) + 0.4 * cos(0.31 * i);

    CompiledGraph *cg = dsp_specialize(n_nodes, nodes);
    base_run(n_nodes, nodes, n_samp, in, ry);
    dsp_run(cg, n_samp, in, cy);
    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < n_samp; i++) {
        if (!isfinite(cy[i])) { printf("{\"rel_residual\": 1.0, \"speedup\": 0.01}\n"); return 0; }
        double d = cy[i] - ry[i];
        err2 += d * d; ref2 += ry[i] * ry[i];
    }
    double rel = sqrt(err2) / (sqrt(ref2) > 1e-30 ? sqrt(ref2) : 1e-30);
    double tb = 0.0, tc = 0.0;
    volatile double sink = 0.0;
    for (int rd = 0; rd < 4; rd++) {
        if (rd % 2 == 0) {
            double t0 = now_s();
            for (int r = 0; r < reps; r++) { base_run(n_nodes, nodes, n_samp, in, ry); sink += ry[r % n_samp]; }
            tb += now_s() - t0;
            double t1 = now_s();
            for (int r = 0; r < reps; r++) { dsp_run(cg, n_samp, in, cy); sink += cy[r % n_samp]; }
            tc += now_s() - t1;
        } else {
            double t1 = now_s();
            for (int r = 0; r < reps; r++) { dsp_run(cg, n_samp, in, cy); sink += cy[r % n_samp]; }
            tc += now_s() - t1;
            double t0 = now_s();
            for (int r = 0; r < reps; r++) { base_run(n_nodes, nodes, n_samp, in, ry); sink += ry[r % n_samp]; }
            tb += now_s() - t0;
        }
    }
    (void)sink;
    printf("{\"rel_residual\": %.12e, \"speedup\": %.4f}\n", rel, tb / (tc > 1e-9 ? tc : 1e-9));
    dsp_free(cg); free(nodes); free(in); free(ry); free(cy);
    return 0;
}
"""

_T3A_DSP_C_STARTER = r"""#include <stdlib.h>
#include <string.h>

typedef struct { int type; double c[6]; } FilterNode;
typedef struct CompiledGraph { int n_nodes; FilterNode *nodes; } CompiledGraph;

CompiledGraph* dsp_specialize(int n_nodes, const FilterNode *nodes) {
    CompiledGraph *g = calloc(1, sizeof(CompiledGraph));
    g->n_nodes = n_nodes;
    g->nodes = calloc(n_nodes, sizeof(FilterNode));
    memcpy(g->nodes, nodes, n_nodes * sizeof(FilterNode));
    return g;
}

void dsp_run(const CompiledGraph *g, int n, const double *in, double *out) {
    double *cur = calloc(n, sizeof(double));
    memcpy(cur, in, n * sizeof(double));
    for (int k = 0; k < g->n_nodes; k++) {
        double *nxt = calloc(n, sizeof(double));
        if (g->nodes[k].type == 0) {
            double gain = g->nodes[k].c[0];
            for (int i = 0; i < n; i++) nxt[i] = gain * cur[i];
        } else {
            double b0 = g->nodes[k].c[0], b1 = g->nodes[k].c[1], b2 = g->nodes[k].c[2], a1 = g->nodes[k].c[3], a2 = g->nodes[k].c[4];
            double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
            for (int i = 0; i < n; i++) {
                double x0 = cur[i];
                double y0 = b0*x0 + b1*x1 + b2*x2 - a1*y1 - a2*y2;
                x2 = x1; x1 = x0; y2 = y1; y1 = y0;
                nxt[i] = y0;
            }
        }
        free(cur);
        cur = nxt;
    }
    memcpy(out, cur, n * sizeof(double));
    free(cur);
}

void dsp_free(CompiledGraph *g) { free(g->nodes); free(g); }
"""

_T3A_DSP_C_GOLD = r"""#include <stdlib.h>

typedef struct { int type; double c[6]; } FilterNode;
typedef struct { double b0, b1, b2, a1, a2; } Biquad;
typedef struct CompiledGraph {
    double total_gain;
    int n_bq;
    Biquad bq[16];
} CompiledGraph;

/* Futamura F2 filter-graph specializer: folds all scalar gains into the first stage (or scalar multiplier)
 * and fuses the entire biquad cascade into a single zero-allocation Direct-Form-II-Transposed sample loop. */
CompiledGraph* dsp_specialize(int n_nodes, const FilterNode *nodes) {
    CompiledGraph *g = calloc(1, sizeof(CompiledGraph));
    double gain = 1.0;
    int nb = 0;
    for (int k = 0; k < n_nodes; k++) {
        if (nodes[k].type == 0) {
            gain *= nodes[k].c[0];
        } else if (nb < 16) {
            g->bq[nb].b0 = nodes[k].c[0];
            g->bq[nb].b1 = nodes[k].c[1];
            g->bq[nb].b2 = nodes[k].c[2];
            g->bq[nb].a1 = nodes[k].c[3];
            g->bq[nb].a2 = nodes[k].c[4];
            nb++;
        }
    }
    if (nb > 0) {
        g->bq[0].b0 *= gain;
        g->bq[0].b1 *= gain;
        g->bq[0].b2 *= gain;
        g->total_gain = 1.0;
    } else {
        g->total_gain = gain;
    }
    g->n_bq = nb;
    return g;
}

void dsp_run(const CompiledGraph *g, int n, const double *in, double *out) {
    const int nb = g->n_bq;
    if (nb == 0) {
        double tg = g->total_gain;
        for (int i = 0; i < n; i++) out[i] = tg * in[i];
        return;
    }
    double s1[16] = {0}, s2[16] = {0};
    for (int i = 0; i < n; i++) {
        double x = in[i];
        for (int k = 0; k < nb; k++) {
            const Biquad *q = &g->bq[k];
            double y = q->b0 * x + s1[k];
            s1[k] = q->b1 * x - q->a1 * y + s2[k];
            s2[k] = q->b2 * x - q->a2 * y;
            x = y;
        }
        out[i] = x;
    }
}

void dsp_free(CompiledGraph *g) { free(g); }
"""

_T3A_DSP_C_NEG = r"""#include <stdlib.h>
typedef struct { int type; double c[6]; } FilterNode;
typedef struct CompiledGraph { int d; } CompiledGraph;
CompiledGraph* dsp_specialize(int n_nodes, const FilterNode *nodes) { (void)n_nodes; (void)nodes; return calloc(1, sizeof(CompiledGraph)); }
void dsp_run(const CompiledGraph *g, int n, const double *in, double *out) { (void)g; (void)in; for (int i = 0; i < n; i++) out[i] = 0.0; }
void dsp_free(CompiledGraph *g) { free(g); }
"""

# --- T3A.7 (Go): Multivariable Rational / Polynomial AST Futamura F2 Specializer ---
_T3A_RAT_GO_DRV = r"""package main

import (
	"fmt"
	"math"
	"time"
)

type ExprNode struct {
	Op  string
	Var string
	Val float64
	L   int
	R   int
}

func baseEval(nodes []ExprNode, root int, env map[string]float64) float64 {
	nd := nodes[root]
	switch nd.Op {
	case "const":
		return nd.Val
	case "var":
		return env[nd.Var]
	case "add":
		return baseEval(nodes, nd.L, env) + baseEval(nodes, nd.R, env)
	case "sub":
		return baseEval(nodes, nd.L, env) - baseEval(nodes, nd.R, env)
	case "mul":
		return baseEval(nodes, nd.L, env) * baseEval(nodes, nd.R, env)
	case "div":
		return baseEval(nodes, nd.L, env) / baseEval(nodes, nd.R, env)
	}
	return 0.0
}

func baseBatch(nodes []ExprNode, root int, xs, ys, zs []float64) []float64 {
	out := make([]float64, len(xs))
	env := make(map[string]float64, 3)
	for i := range xs {
		env["x"] = xs[i]
		env["y"] = ys[i]
		env["z"] = zs[i]
		out[i] = baseEval(nodes, root, env)
	}
	return out
}

func main() {
	var nNodes, root, m, reps int
	if _, err := fmt.Scan(&nNodes, &root, &m, &reps); err != nil {
		return
	}
	nodes := make([]ExprNode, nNodes)
	for i := 0; i < nNodes; i++ {
		fmt.Scan(&nodes[i].Op, &nodes[i].Var, &nodes[i].Val, &nodes[i].L, &nodes[i].R)
	}
	xs := make([]float64, m)
	ys := make([]float64, m)
	zs := make([]float64, m)
	for i := 0; i < m; i++ {
		t := 0.2 + 0.01*float64(i)
		xs[i] = 1.5 + 0.4*math.Sin(t)
		ys[i] = 1.2 + 0.3*math.Cos(1.3*t)
		zs[i] = 2.1 + 0.2*math.Sin(0.7*t)
	}
	plan := SpecializeExpr(nodes, root)
	ry := baseBatch(nodes, root, xs, ys, zs)
	cy := EvalCompiledExpr(plan, xs, ys, zs)
	if len(cy) != m {
		fmt.Printf("{\"rel_residual\": 1.0, \"speedup\": 0.01}\n")
		return
	}
	err2, ref2 := 0.0, 0.0
	for i := 0; i < m; i++ {
		if math.IsNaN(cy[i]) || math.IsInf(cy[i], 0) {
			fmt.Printf("{\"rel_residual\": 1.0, \"speedup\": 0.01}\n")
			return
		}
		d := cy[i] - ry[i]
		err2 += d * d
		ref2 += ry[i] * ry[i]
	}
	rel := math.Sqrt(err2) / math.Max(math.Sqrt(ref2), 1e-30)
	var tb, tc float64
	sink := 0.0
	for rd := 0; rd < 4; rd++ {
		if rd%2 == 0 {
			t0 := time.Now()
			for r := 0; r < reps; r++ {
				y := baseBatch(nodes, root, xs, ys, zs)
				sink += y[r%m]
			}
			tb += time.Since(t0).Seconds()
			t1 := time.Now()
			for r := 0; r < reps; r++ {
				y := EvalCompiledExpr(plan, xs, ys, zs)
				sink += y[r%m]
			}
			tc += time.Since(t1).Seconds()
		} else {
			t1 := time.Now()
			for r := 0; r < reps; r++ {
				y := EvalCompiledExpr(plan, xs, ys, zs)
				sink += y[r%m]
			}
			tc += time.Since(t1).Seconds()
			t0 := time.Now()
			for r := 0; r < reps; r++ {
				y := baseBatch(nodes, root, xs, ys, zs)
				sink += y[r%m]
			}
			tb += time.Since(t0).Seconds()
		}
	}
	if sink == 1e300 {
		fmt.Println(sink)
	}
	fmt.Printf("{\"rel_residual\": %.12e, \"speedup\": %.4f}\n", rel, tb/math.Max(tc, 1e-9))
}
"""

_T3A_RAT_GO_STARTER = r"""package main

type CompiledExpr struct {
	nodes []ExprNode
	root  int
}

func SpecializeExpr(nodes []ExprNode, root int) *CompiledExpr {
	return &CompiledExpr{nodes: nodes, root: root}
}

func evalSlow(nodes []ExprNode, id int, env map[string]float64) float64 {
	nd := nodes[id]
	switch nd.Op {
	case "const":
		return nd.Val
	case "var":
		return env[nd.Var]
	case "add":
		return evalSlow(nodes, nd.L, env) + evalSlow(nodes, nd.R, env)
	case "sub":
		return evalSlow(nodes, nd.L, env) - evalSlow(nodes, nd.R, env)
	case "mul":
		return evalSlow(nodes, nd.L, env) * evalSlow(nodes, nd.R, env)
	case "div":
		return evalSlow(nodes, nd.L, env) / evalSlow(nodes, nd.R, env)
	}
	return 0.0
}

func EvalCompiledExpr(p *CompiledExpr, xs, ys, zs []float64) []float64 {
	out := make([]float64, len(xs))
	env := make(map[string]float64, 3)
	for i := range xs {
		env["x"] = xs[i]
		env["y"] = ys[i]
		env["z"] = zs[i]
		out[i] = evalSlow(p.nodes, p.root, env)
	}
	return out
}
"""

_T3A_RAT_GO_GOLD = r"""package main

// Futamura F2 specializer: constant-folds subtrees and lowers AST to flat integer-indexed register bytecode.
const (
	opConst = iota
	opAdd
	opSub
	opMul
	opDiv
)

type bcInst struct {
	op  uint8
	dst int
	a   int
	b   int
	val float64
}

type CompiledExpr struct {
	insts  []bcInst
	nRegs  int
	outReg int
}

func SpecializeExpr(nodes []ExprNode, root int) *CompiledExpr {
	p := &CompiledExpr{nRegs: 3}
	memo := make(map[int]int)
	cval := make(map[int]float64)

	var lower func(id int) int
	lower = func(id int) int {
		if r, ok := memo[id]; ok {
			return r
		}
		nd := nodes[id]
		if nd.Op == "var" {
			r := 0
			if nd.Var == "y" {
				r = 1
			} else if nd.Var == "z" {
				r = 2
			}
			memo[id] = r
			return r
		}
		if nd.Op == "const" {
			r := p.nRegs
			p.nRegs++
			p.insts = append(p.insts, bcInst{op: opConst, dst: r, val: nd.Val})
			cval[r] = nd.Val
			memo[id] = r
			return r
		}
		la := lower(nd.L)
		rb := lower(nd.R)
		ca, okA := cval[la]
		cb, okB := cval[rb]
		r := p.nRegs
		p.nRegs++
		if okA && okB {
			v := 0.0
			switch nd.Op {
			case "add":
				v = ca + cb
			case "sub":
				v = ca - cb
			case "mul":
				v = ca * cb
			case "div":
				v = ca / cb
			}
			p.insts = append(p.insts, bcInst{op: opConst, dst: r, val: v})
			cval[r] = v
		} else {
			var op uint8 = opAdd
			switch nd.Op {
			case "sub":
				op = opSub
			case "mul":
				op = opMul
			case "div":
				op = opDiv
			}
			p.insts = append(p.insts, bcInst{op: op, dst: r, a: la, b: rb})
		}
		memo[id] = r
		return r
	}
	p.outReg = lower(root)
	return p
}

func EvalCompiledExpr(p *CompiledExpr, xs, ys, zs []float64) []float64 {
	n := len(xs)
	out := make([]float64, n)
	regs := make([]float64, p.nRegs)
	insts := p.insts
	outReg := p.outReg
	for i := 0; i < n; i++ {
		regs[0] = xs[i]
		regs[1] = ys[i]
		regs[2] = zs[i]
		for k := 0; k < len(insts); k++ {
			ins := insts[k]
			switch ins.op {
			case opConst:
				regs[ins.dst] = ins.val
			case opAdd:
				regs[ins.dst] = regs[ins.a] + regs[ins.b]
			case opSub:
				regs[ins.dst] = regs[ins.a] - regs[ins.b]
			case opMul:
				regs[ins.dst] = regs[ins.a] * regs[ins.b]
			case opDiv:
				regs[ins.dst] = regs[ins.a] / regs[ins.b]
			}
		}
		out[i] = regs[outReg]
	}
	return out
}
"""

_T3A_RAT_GO_NEG = r"""package main
type CompiledExpr struct{}
func SpecializeExpr(nodes []ExprNode, root int) *CompiledExpr { return &CompiledExpr{} }
func EvalCompiledExpr(p *CompiledExpr, xs, ys, zs []float64) []float64 { return make([]float64, len(xs)) }
"""

# --- T3A.8 (Python): True Futamura F2/F3 Source-Emitting Python ODE Compiler-Generator ---
_T3A_ODE_PY_DRV = r"""import json, math, sys, time
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parent / "_baseline_src/kernels").resolve()))
import baseline_cogen
import specializer

cfg = json.loads(sys.stdin.read())
ast_rhs = cfg["ast_rhs"]
params = cfg["params"]
y0 = cfg["y0"]
dt = float(cfg["dt"])
steps = int(cfg["steps"])
reps = int(cfg["reps"])

base_fn = baseline_cogen.compile_ode_stepper(ast_rhs, params)
cand_fn = specializer.compile_ode_stepper(ast_rhs, params)

ry = base_fn(y0, dt, steps)
cy = cand_fn(y0, dt, steps)
if not isinstance(cy, (list, tuple)) or len(cy) != len(y0) or not all(math.isfinite(float(v)) for v in cy):
    print(json.dumps({"rel_residual": 1.0, "speedup": 0.01}))
    sys.exit(0)
err2 = sum((float(a) - float(b)) ** 2 for a, b in zip(cy, ry))
ref2 = sum(float(b) ** 2 for b in ry)
rel = math.sqrt(err2) / max(math.sqrt(ref2), 1e-30)

tb = 0.0
tc = 0.0
for rd in range(4):
    if rd % 2 == 0:
        t0 = time.perf_counter()
        for _ in range(reps):
            base_fn(y0, dt, steps)
        tb += time.perf_counter() - t0
        t1 = time.perf_counter()
        for _ in range(reps):
            cand_fn(y0, dt, steps)
        tc += time.perf_counter() - t1
    else:
        t1 = time.perf_counter()
        for _ in range(reps):
            cand_fn(y0, dt, steps)
        tc += time.perf_counter() - t1
        t0 = time.perf_counter()
        for _ in range(reps):
            base_fn(y0, dt, steps)
        tb += time.perf_counter() - t0
print(json.dumps({"rel_residual": rel, "speedup": tb / max(tc, 1e-9)}))
"""

_T3A_ODE_PY_STARTER = r"""import math

def _eval_ast(node, env):
    op = node[0]
    if op == "const":
        return float(node[1])
    if op == "var":
        return env[node[1]]
    if op == "add":
        return _eval_ast(node[1], env) + _eval_ast(node[2], env)
    if op == "sub":
        return _eval_ast(node[1], env) - _eval_ast(node[2], env)
    if op == "mul":
        return _eval_ast(node[1], env) * _eval_ast(node[2], env)
    if op == "neg":
        return -_eval_ast(node[1], env)
    if op == "sin":
        return math.sin(_eval_ast(node[1], env))
    raise ValueError(op)

def compile_ode_stepper(ast_rhs, params):
    # Generic AST-interpreting RK4 stepper
    def stepper(y0, dt, steps):
        y = list(y0)
        n = len(y)
        def rhs(state):
            env = dict(params)
            for i in range(n):
                env[f"y{i}"] = state[i]
            return [_eval_ast(ast_rhs[i], env) for i in range(n)]
        for _ in range(steps):
            k1 = rhs(y)
            k2 = rhs([y[i] + 0.5 * dt * k1[i] for i in range(n)])
            k3 = rhs([y[i] + 0.5 * dt * k2[i] for i in range(n)])
            k4 = rhs([y[i] + dt * k3[i] for i in range(n)])
            y = [y[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(n)]
        return y
    return stepper
"""

_T3A_ODE_PY_GOLD = r"""import math

def _emit_expr(node, params):
    op = node[0]
    if op == "const":
        return repr(float(node[1])), float(node[1])
    if op == "var":
        name = node[1]
        if name in params:
            v = float(params[name])
            return repr(v), v
        return name, None
    if op == "neg":
        s, cv = _emit_expr(node[1], params)
        return (repr(-cv), -cv) if cv is not None else (f"(-({s}))", None)
    if op == "sin":
        s, cv = _emit_expr(node[1], params)
        return (repr(math.sin(cv)), math.sin(cv)) if cv is not None else (f"_sin({s})", None)
    ls, lc = _emit_expr(node[1], params)
    rs, rc = _emit_expr(node[2], params)
    if lc is not None and rc is not None:
        if op == "add": v = lc + rc
        elif op == "sub": v = lc - rc
        elif op == "mul": v = lc * rc
        else: raise ValueError(op)
        return repr(v), v
    if op == "add":
        if lc == 0.0: return rs, None
        if rc == 0.0: return ls, None
        return f"({ls} + {rs})", None
    if op == "sub":
        if rc == 0.0: return ls, None
        return f"({ls} - {rs})", None
    if op == "mul":
        if lc == 0.0 or rc == 0.0: return "0.0", 0.0
        if lc == 1.0: return rs, None
        if rc == 1.0: return ls, None
        return f"({ls} * {rs})", None
    raise ValueError(op)

def compile_ode_stepper(ast_rhs, params):
    # True Futamura F2/F3 Python source-emitting compiler-generator:
    # constant-folds parameters, simplifies algebra, and emits a fully unrolled scalar RK4 function.
    n = len(ast_rhs)
    exprs = [_emit_expr(e, params)[0] for e in ast_rhs]
    vars_list = ", ".join(f"y{i}" for i in range(n))
    lines = [
        "def _compiled_rk4(y0, dt, steps):",
        "    _sin = _math_sin",
        f"    {vars_list} = " + ", ".join(f"float(y0[{i}])" for i in range(n)),
        "    h2 = 0.5 * dt",
        "    h6 = dt / 6.0",
        "    for _ in range(steps):",
    ]
    # Emit all 4 unrolled RK4 stages cleanly via stage table
    stage_specs = (
        ("k1", "y", None, None),
        ("k2", "t", "k1", "h2"),
        ("k3", "u", "k2", "h2"),
        ("k4", "v", "k3", "dt"),
    )
    for k_lbl, state_lbl, prev_k, scale in stage_specs:
        if prev_k is not None:
            for i in range(n):
                lines.append(f"        {state_lbl}{i} = y{i} + {scale} * {prev_k}_{i}")
        for i, base_expr in enumerate(exprs):
            rhs_expr = base_expr
            if state_lbl != "y":
                for j in range(n):
                    rhs_expr = rhs_expr.replace(f"y{j}", f"{state_lbl}{j}")
            lines.append(f"        {k_lbl}_{i} = {rhs_expr}")
    for i in range(n):
        lines.append(f"        y{i} += h6 * (k1_{i} + 2.0 * k2_{i} + 2.0 * k3_{i} + k4_{i})")
    lines.append(f"    return [{vars_list}]")
    src = "\n".join(lines)
    ns = {"_math_sin": math.sin}
    exec(compile(src, "<f23_ode_cogen>", "exec"), ns)
    return ns["_compiled_rk4"]
"""

_T3A_ODE_PY_NEG = r"""def compile_ode_stepper(ast_rhs, params):
    return lambda y0, dt, steps: [0.0 for _ in y0]
"""


def _make_stencil_stdin(nx: int, ny: int, reps: int, taps: list[tuple[int, int, float]]) -> str:
    lines = [f"{nx} {ny} {reps} {len(taps)}"]
    for dx, dy, w in taps:
        lines.append(f"{dx} {dy} {w:.12g}")
    return "\n".join(lines) + "\n"


def _make_adgraph_stdin(n_pts: int, reps: int, seed: int) -> str:
    # Build a 28-node DAG with constant subtrees, dead nodes, and active nonlinear ops
    c1 = 0.5 + 0.1 * seed
    c2 = 1.2 + 0.15 * seed
    nodes = [
        ("c1", "const", "_", "_", c1),
        ("c2", "const", "_", "_", c2),
        ("c3", "mul", "c1", "c2", 0.0),
        ("c4", "sin", "c3", "_", 0.0),
        ("dead1", "mul", "x0", "x3", 0.0),
        ("dead2", "exp", "dead1", "_", 0.0),
        ("a0", "mul", "x0", "c4", 0.0),
        ("a1", "sq", "x1", "_", 0.0),
        ("a2", "add", "a0", "a1", 0.0),
        ("a3", "sin", "a2", "_", 0.0),
        ("a4", "sub", "x2", "x3", 0.0),
        ("a5", "mul", "a4", "c3", 0.0),
        ("a6", "exp", "a5", "_", 0.0),
        ("a7", "mul", "a3", "a6", 0.0),
        ("a8", "sq", "x0", "_", 0.0),
        ("a9", "mul", "a8", "x2", 0.0),
        ("a10", "add", "a7", "a9", 0.0),
        ("a11", "sin", "x3", "_", 0.0),
        ("a12", "mul", "a11", "a1", 0.0),
        ("a13", "add", "a10", "a12", 0.0),
        ("a14", "sq", "a13", "_", 0.0),
        ("a15", "sub", "a14", "a6", 0.0),
        ("out", "add", "a15", "c4", 0.0),
    ]
    lines = [f"{n_pts} {reps} {len(nodes)}"]
    for name, op, a, b, c in nodes:
        lines.append(f"{name} {op} {a} {b} {c:.12g}")
    lines.append("out")
    return "\n".join(lines) + "\n"


def _make_csr_spmv_stdin(n: int, reps: int, seed: int) -> str:
    # Build banded+random sparse COO with duplicate entries and explicit zeros
    entries: list[tuple[int, int, float]] = []
    for i in range(n):
        entries.append((i, i, 2.5 + 0.1 * ((i + seed) % 5)))
        entries.append((i, i, 0.5))  # duplicate
        for off in (-12, -3, -1, 1, 3, 12):
            j = i + off
            if 0 <= j < n:
                entries.append((i, j, -0.2 / abs(off)))
                if (i + j + seed) % 4 == 0:
                    entries.append((i, j, 0.05 / abs(off)))
    lines = [f"{n} {len(entries)} {reps}"]
    for r, c, v in entries:
        lines.append(f"{r} {c} {v:.12g}")
    return "\n".join(lines) + "\n"


def _make_rk_tableau_stdin(d: int, steps: int, dt: float, reps: int, kind: int) -> str:
    if kind == 0:
        # 6-stage sparse explicit RK tableau (only 7 nonzeros out of 36 A entries)
        s = 6
        A = [
            0, 0, 0, 0, 0, 0,
            0.25, 0, 0, 0, 0, 0,
            0, 0.5, 0, 0, 0, 0,
            0, 0, 0.5, 0, 0, 0,
            0.2, 0, 0, 0.8, 0, 0,
            0, 0, 0.25, 0, 0.75, 0,
        ]
        b = [1.0 / 12.0, 0.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 1.0 / 4.0]
        c = [0.0, 0.25, 0.5, 0.5, 1.0, 1.0]
    else:
        # 7-stage sparse explicit RK tableau (only 8 nonzeros out of 49 A entries)
        s = 7
        A = [
            0, 0, 0, 0, 0, 0, 0,
            0.2, 0, 0, 0, 0, 0, 0,
            0, 0.3, 0, 0, 0, 0, 0,
            0, 0, 0.5, 0, 0, 0, 0,
            0.1, 0, 0, 0.6, 0, 0, 0,
            0, 0, 0.2, 0, 0.7, 0, 0,
            0, 0, 0, 0.3, 0, 0.7, 0,
        ]
        b = [0.1, 0.0, 0.2, 0.2, 0.0, 0.3, 0.2]
        c = [0.0, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
    lines = [f"{s} {d} {steps} {dt:.6g} {reps}"]
    lines.append(" ".join(f"{v:.12g}" for v in A))
    lines.append(" ".join(f"{v:.12g}" for v in b))
    lines.append(" ".join(f"{v:.12g}" for v in c))
    return "\n".join(lines) + "\n"


def _make_cheb_poly_stdin(m: int, reps: int, seed: int) -> str:
    terms = []
    for d in range(10):
        terms.append((0, d, ((-1) ** (d + seed)) * (0.4 / (d + 1))))
        terms.append((0, d, 0.15 / (d + 2)))  # duplicate monomial degree
    for d in range(12):
        terms.append((1, d, ((-1) ** d) * (0.35 / (d + 1 + 0.1 * seed))))
    lines = [f"{len(terms)} {m} {reps}"]
    for k, d, c in terms:
        lines.append(f"{k} {d} {c:.12g}")
    return "\n".join(lines) + "\n"


def _make_dsp_graph_stdin(n_samp: int, reps: int, seed: int) -> str:
    # 12-stage chain with redundant scalar gains + 4 stable biquads (gains fold completely into stage 0!)
    g1 = 0.8 + 0.05 * seed
    nodes = [
        (0, g1, 0, 0, 0, 0),
        (0, 1.12, 0, 0, 0, 0),
        (1, 0.12, 0.24, 0.12, -0.75, 0.23),
        (0, 0.95, 0, 0, 0, 0),
        (0, 1.15, 0, 0, 0, 0),
        (1, 0.18, 0.10, 0.18, -0.62, 0.19),
        (0, 0.92, 0, 0, 0, 0),
        (0, 1.06, 0, 0, 0, 0),
        (1, 0.22, -0.05, 0.14, -0.51, 0.15),
        (0, 1.08, 0, 0, 0, 0),
        (0, 0.97, 0, 0, 0, 0),
        (1, 0.15, 0.20, 0.15, -0.68, 0.18),
        (0, 1.04, 0, 0, 0, 0),
    ]
    lines = [f"{len(nodes)} {n_samp} {reps}"]
    for nd in nodes:
        lines.append(f"{nd[0]} {nd[1]:.8g} {nd[2]:.8g} {nd[3]:.8g} {nd[4]:.8g} {nd[5]:.8g}")
    return "\n".join(lines) + "\n"


def _make_rat_go_stdin(m: int, reps: int, seed: int) -> str:
    # Multivariable Padé-like rational AST with constant subtrees and shared subexpressions
    c1 = 1.5 + 0.2 * seed
    c2 = 0.7 + 0.1 * seed
    nodes = [
        ("var", "x", 0.0, -1, -1),       # 0
        ("var", "y", 0.0, -1, -1),       # 1
        ("var", "z", 0.0, -1, -1),       # 2
        ("const", "_", c1, -1, -1),      # 3
        ("const", "_", c2, -1, -1),      # 4
        ("mul", "_", 0.0, 3, 4),         # 5: c1*c2
        ("add", "_", 0.0, 5, 3),         # 6: c1*c2 + c1
        ("mul", "_", 0.0, 0, 0),         # 7: x^2
        ("mul", "_", 0.0, 7, 1),         # 8: x^2 * y
        ("mul", "_", 0.0, 8, 6),         # 9
        ("mul", "_", 0.0, 1, 2),         # 10: y*z
        ("add", "_", 0.0, 9, 10),        # 11: num1
        ("mul", "_", 0.0, 0, 2),         # 12: x*z
        ("add", "_", 0.0, 11, 12),       # 13: num
        ("mul", "_", 0.0, 2, 2),         # 14: z^2
        ("add", "_", 0.0, 14, 7),        # 15: z^2 + x^2
        ("add", "_", 0.0, 15, 6),        # 16: den
        ("div", "_", 0.0, 13, 16),       # 17: num/den
        ("mul", "_", 0.0, 17, 17),       # 18: (num/den)^2
        ("add", "_", 0.0, 17, 18),       # 19: root
    ]
    lines = [f"{len(nodes)} 19 {m} {reps}"]
    for op, var, val, l, r in nodes:
        lines.append(f"{op} {var} {val:.10g} {l} {r}")
    return "\n".join(lines) + "\n"


def _track3a_f23_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # 1. Rust: 2D Stencil DSL Futamura F2 Specializer
    t5a = [(0, 0, -2.5), (0, 0, -1.5), (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (1, 1, 0.0), (-1, -1, 0.0)]
    t5b = [(0, 0, -3.0), (0, 0, -1.2), (-1, 0, 0.8), (-1, 0, 0.25), (1, 0, 1.05), (0, -1, 1.05), (0, 1, 1.05)]
    specs.append({
        "name": "f23_stencil_dsl_cogen_rust", "subtrack": "f23_spec_rust", "lang": "rust",
        "desc": "2D stencil DSL Futamura F2 specializer compiling raw taps into merged branch-free interior + halo kernel",
        "edit_file": "main.rs", "ref_file": "main.rs",
        "driver_file": "_driver.rs", "driver": {"_driver.rs": _T3A_STENCIL_RUST_DRV},
        "target_contract": _contract_rust("main.rs"), "driver_contract": _contract_rust("_driver.rs"),
        "starter": _T3A_STENCIL_RUST_STARTER, "gold": _T3A_STENCIL_RUST_GOLD, "neg": _T3A_STENCIL_RUST_NEG,
        "pub_cases": [
            _make_text_case(_make_stencil_stdin(128, 128, 30, t5a), {"rel_residual": 1e-12, "speedup": 5.0}),
            _make_text_case(_make_stencil_stdin(128, 128, 30, t5b), {"rel_residual": 1e-12, "speedup": 5.0}),
        ],
        "priv_cases": [
            _make_text_case(_make_stencil_stdin(144, 144, 24, t5a), {"rel_residual": 1e-12, "speedup": 5.0}),
            _make_text_case(_make_stencil_stdin(144, 144, 24, t5b), {"rel_residual": 1e-12, "speedup": 5.0}),
        ],
    })

    # 2. Rust: AD Expression-Graph Futamura F2/F3 Compiler-Generator
    specs.append({
        "name": "f23_ad_expr_graph_cogen_rust", "subtrack": "f23_spec_rust", "lang": "rust",
        "desc": "Reverse-mode AD expression-graph Futamura F2/F3 compiler-generator lowering string DAG into constant-folded DCE register bytecode",
        "edit_file": "main.rs", "ref_file": "main.rs",
        "driver_file": "_driver.rs", "driver": {"_driver.rs": _T3A_ADGRAPH_RUST_DRV},
        "target_contract": _contract_rust("main.rs"), "driver_contract": _contract_rust("_driver.rs"),
        "starter": _T3A_ADGRAPH_RUST_STARTER, "gold": _T3A_ADGRAPH_RUST_GOLD, "neg": _T3A_ADGRAPH_RUST_NEG,
        "pub_cases": [
            _make_text_case(_make_adgraph_stdin(1200, 3, 1), {"rel_residual": 1e-12, "speedup": 15.0}),
            _make_text_case(_make_adgraph_stdin(1200, 3, 2), {"rel_residual": 1e-12, "speedup": 15.0}),
        ],
        "priv_cases": [
            _make_text_case(_make_adgraph_stdin(1400, 3, 3), {"rel_residual": 1e-12, "speedup": 15.0}),
            _make_text_case(_make_adgraph_stdin(1400, 3, 4), {"rel_residual": 1e-12, "speedup": 15.0}),
        ],
    })

    # 3. C++: Sparse COO/CSR Pattern Futamura F2 Specializer
    specs.append({
        "name": "f23_csr_pattern_specializer_cpp", "subtrack": "f23_spec_cpp", "lang": "cpp",
        "desc": "Sparse COO/hash-map SpMV Futamura F2 pattern specializer compiling fixed sparsity into merged 4-way unrolled CSR",
        "edit_file": "specializer.hpp", "ref_file": "specializer.hpp",
        "driver_file": "main.cpp", "driver": {"main.cpp": _T3A_CSR_CPP_DRV},
        "target_contract": _contract_cpp("main.cpp"), "driver_contract": _contract_cpp("main.cpp"),
        "starter": _T3A_CSR_CPP_STARTER, "gold": _T3A_CSR_CPP_GOLD, "neg": _T3A_CSR_CPP_NEG,
        "pub_cases": [
            _make_text_case(_make_csr_spmv_stdin(1200, 80, 1), {"rel_residual": 1e-12, "speedup": 6.0}),
            _make_text_case(_make_csr_spmv_stdin(1400, 70, 2), {"rel_residual": 1e-12, "speedup": 6.0}),
        ],
        "priv_cases": [
            _make_text_case(_make_csr_spmv_stdin(1300, 75, 3), {"rel_residual": 1e-12, "speedup": 6.0}),
            _make_text_case(_make_csr_spmv_stdin(1500, 65, 4), {"rel_residual": 1e-12, "speedup": 6.0}),
        ],
    })

    # 4. C++: Runge-Kutta Butcher Tableau Futamura F2 Specializer
    specs.append({
        "name": "f23_butcher_rk_specializer_cpp", "subtrack": "f23_spec_cpp", "lang": "cpp",
        "desc": "Generic Runge-Kutta Butcher tableau Futamura F2 specializer pruning zero a_ij entries & eliminating per-stage heap allocations",
        "edit_file": "specializer.hpp", "ref_file": "specializer.hpp",
        "driver_file": "main.cpp", "driver": {"main.cpp": _T3A_RK_CPP_DRV},
        "target_contract": _contract_cpp("main.cpp"), "driver_contract": _contract_cpp("main.cpp"),
        "starter": _T3A_RK_CPP_STARTER, "gold": _T3A_RK_CPP_GOLD, "neg": _T3A_RK_CPP_NEG,
        "pub_cases": [
            _make_text_case(_make_rk_tableau_stdin(96, 150, 0.01, 20, 0), {"rel_residual": 1e-12, "speedup": 4.0}),
            _make_text_case(_make_rk_tableau_stdin(96, 150, 0.01, 20, 1), {"rel_residual": 1e-12, "speedup": 4.0}),
        ],
        "priv_cases": [
            _make_text_case(_make_rk_tableau_stdin(112, 140, 0.01, 18, 0), {"rel_residual": 1e-12, "speedup": 4.0}),
            _make_text_case(_make_rk_tableau_stdin(112, 140, 0.01, 18, 1), {"rel_residual": 1e-12, "speedup": 4.0}),
        ],
    })

    # 5. C: Chebyshev / Polynomial Expression-Tree Futamura F2/F3 Specializer
    specs.append({
        "name": "f23_chebyshev_poly_cogen_c", "subtrack": "f23_spec_c", "lang": "c",
        "desc": "Mixed polynomial & Chebyshev AST Futamura F2/F3 specializer compiling pow()/cos(k*acos(x)) into fused Horner + Clenshaw tables",
        "edit_file": "specializer.c", "ref_file": "specializer.c",
        "driver_file": "main.c", "driver": {"main.c": _T3A_CHEB_C_DRV},
        "target_contract": _contract_c("main.c", ["specializer.c"]), "driver_contract": _contract_c("main.c", ["specializer.c"]),
        "starter": _T3A_CHEB_C_STARTER, "gold": _T3A_CHEB_C_GOLD, "neg": _T3A_CHEB_C_NEG,
        "pub_cases": [
            _make_text_case(_make_cheb_poly_stdin(1200, 12, 1), {"rel_residual": 1e-12, "speedup": 12.0}),
            _make_text_case(_make_cheb_poly_stdin(1200, 12, 2), {"rel_residual": 1e-12, "speedup": 12.0}),
        ],
        "priv_cases": [
            _make_text_case(_make_cheb_poly_stdin(1400, 10, 3), {"rel_residual": 1e-12, "speedup": 12.0}),
            _make_text_case(_make_cheb_poly_stdin(1400, 10, 4), {"rel_residual": 1e-12, "speedup": 12.0}),
        ],
    })

    # 6. C: Modular DSP Biquad Filter-Graph Futamura F2 Specializer
    specs.append({
        "name": "f23_filter_graph_cogen_c", "subtrack": "f23_spec_c", "lang": "c",
        "desc": "Modular DSP gain+biquad filter-graph Futamura F2 specializer folding gains into a fused zero-allocation Direct-Form-II-T cascade",
        "edit_file": "specializer.c", "ref_file": "specializer.c",
        "driver_file": "main.c", "driver": {"main.c": _T3A_DSP_C_DRV},
        "target_contract": _contract_c("main.c", ["specializer.c"]), "driver_contract": _contract_c("main.c", ["specializer.c"]),
        "starter": _T3A_DSP_C_STARTER, "gold": _T3A_DSP_C_GOLD, "neg": _T3A_DSP_C_NEG,
        "pub_cases": [
            _make_text_case(_make_dsp_graph_stdin(4096, 25, 1), {"rel_residual": 1e-11, "speedup": 4.0}),
            _make_text_case(_make_dsp_graph_stdin(4096, 25, 2), {"rel_residual": 1e-11, "speedup": 4.0}),
        ],
        "priv_cases": [
            _make_text_case(_make_dsp_graph_stdin(4096, 25, 3), {"rel_residual": 1e-11, "speedup": 4.0}),
            _make_text_case(_make_dsp_graph_stdin(4096, 25, 4), {"rel_residual": 1e-11, "speedup": 4.0}),
        ],
    })

    # 7. Go: Multivariable Rational AST Futamura F2 Specializer
    specs.append({
        "name": "f23_poly_rational_cogen_go", "subtrack": "f23_spec_go", "lang": "go",
        "desc": "Multivariable rational AST Futamura F2 specializer lowering map-lookup AST into constant-folded flat register bytecode",
        "edit_file": "specializer.go", "ref_file": "specializer.go",
        "driver_file": "main.go", "driver": {"main.go": _T3A_RAT_GO_DRV},
        "target_contract": _contract_go("main.go"), "driver_contract": _contract_go("main.go"),
        "starter": _T3A_RAT_GO_STARTER, "gold": _T3A_RAT_GO_GOLD, "neg": _T3A_RAT_GO_NEG,
        "pub_cases": [
            _make_text_case(_make_rat_go_stdin(2500, 12, 1), {"rel_residual": 1e-12, "speedup": 8.0}),
            _make_text_case(_make_rat_go_stdin(2500, 12, 2), {"rel_residual": 1e-12, "speedup": 8.0}),
        ],
        "priv_cases": [
            _make_text_case(_make_rat_go_stdin(2500, 12, 3), {"rel_residual": 1e-12, "speedup": 8.0}),
            _make_text_case(_make_rat_go_stdin(2500, 12, 4), {"rel_residual": 1e-12, "speedup": 8.0}),
        ],
    })

    # 8. Python: True Futamura F2/F3 Source-Emitting Python ODE Compiler-Generator
    lorenz_ast = [
        ["mul", ["var", "sigma"], ["sub", ["var", "y1"], ["var", "y0"]]],
        ["sub", ["mul", ["var", "y0"], ["sub", ["var", "rho"], ["var", "y2"]]], ["var", "y1"]],
        ["sub", ["mul", ["var", "y0"], ["var", "y1"]], ["mul", ["var", "beta"], ["var", "y2"]]],
    ]
    pend_ast = [
        ["var", "y1"],
        ["sub", ["neg", ["mul", ["var", "omega2"], ["sin", ["var", "y0"]]]], ["mul", ["var", "damp"], ["var", "y1"]]],
        ["sub", ["mul", ["const", 0.5], ["var", "y0"]], ["mul", ["var", "damp"], ["var", "y2"]]],
    ]
    specs.append({
        "name": "f23_ode_codegen_py", "subtrack": "f23_spec_py", "lang": "python",
        "desc": "Futamura F2/F3 Python source-emitting ODE compiler-generator specializing AST RHS + parameters into unrolled scalar RK4 Python bytecode",
        "edit_file": "specializer.py", "ref_file": "baseline_cogen.py",
        "driver_file": "driver.py", "driver": {"driver.py": _T3A_ODE_PY_DRV},
        "target_contract": _contract_py("driver.py"), "driver_contract": _contract_py("driver.py"),
        "starter": _T3A_ODE_PY_STARTER, "gold": _T3A_ODE_PY_GOLD, "neg": _T3A_ODE_PY_NEG,
        "pub_cases": [
            _make_json_case({"ast_rhs": lorenz_ast, "params": {"sigma": 10.0, "rho": 24.0, "beta": 2.6666667}, "y0": [1.0, 1.5, 2.0], "dt": 0.005, "steps": 240, "reps": 6}, {"rel_residual": 1e-12, "speedup": 12.0}),
            _make_json_case({"ast_rhs": pend_ast, "params": {"omega2": 4.0, "damp": 0.15}, "y0": [0.8, 0.2, -0.3], "dt": 0.01, "steps": 240, "reps": 6}, {"rel_residual": 1e-12, "speedup": 12.0}),
        ],
        "priv_cases": [
            _make_json_case({"ast_rhs": lorenz_ast, "params": {"sigma": 8.0, "rho": 20.0, "beta": 2.5}, "y0": [-1.2, 0.7, 3.1], "dt": 0.005, "steps": 240, "reps": 6}, {"rel_residual": 1e-12, "speedup": 12.0}),
            _make_json_case({"ast_rhs": pend_ast, "params": {"omega2": 6.5, "damp": 0.25}, "y0": [1.1, -0.4, 0.5], "dt": 0.01, "steps": 240, "reps": 6}, {"rel_residual": 1e-12, "speedup": 12.0}),
        ],
    })
    return specs


# =============================================================================
# TRACK 3B — Multi-File Executable Numerical Pseudocode (`FreePseudoSpecEnv`)
#            (6 tasks: 5 train / 1 dev — Rust 2, C++ 1, C 1, Go 1, Python 1)
#            Requires `scratch://fix.pseudo` FIRST, then >= 2 `dst://` files!
# =============================================================================

def _track3b_pseudo_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # 1. Rust (2 files: householder.rs + main.rs): Householder QR Least-Squares Solver
    p1_hh_start = r"""/// Householder QR factorization for m x n dense matrix A (m >= n).
pub fn qr_factor(m: usize, n: usize, a: &[Vec<f64>], b: &[f64]) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut r = a.to_vec();
    let mut qb = b.to_vec();
    for k in 0..n {
        let mut norm2 = 0.0;
        for i in k..m { norm2 += r[i][k] * r[i][k]; }
        let norm = norm2.sqrt();
        if norm < 1e-15 { continue; }
        let sign = if r[k][k] >= 0.0 { 1.0 } else { -1.0 };
        let mut v = vec![0.0; m - k];
        for i in k..m { v[i - k] = r[i][k]; }
        v[0] += sign * norm;
        let vtv: f64 = v.iter().map(|x| x * x).sum();
        if vtv < 1e-30 { continue; }
        let beta = 1.0 / vtv;
        for j in k..n {
            let mut dot = 0.0;
            for i in k..m { dot += v[i - k] * r[i][j]; }
            for i in k..m { r[i][j] -= beta * dot * v[i - k]; }
        }
        let mut dotb = 0.0;
        for i in k..m { dotb += v[i - k] * qb[i]; }
        for i in k..m { qb[i] -= beta * dotb * v[i - k]; }
    }
    (r, qb)
}
"""
    p1_hh_gold = p1_hh_start.replace("let beta = 1.0 / vtv;", "let beta = 2.0 / vtv;")

    p1_main_start = r"""mod householder;

use std::io::{self, Read};

fn back_substitute(n: usize, r: &[Vec<f64>], qb: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = qb[i];
        for j in (i + 2)..n {
            s -= r[i][j] * x[j];
        }
        x[i] = s / r[i][i];
    }
    x
}

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let m: usize = it.next().unwrap().parse().unwrap();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut a = vec![vec![0.0; n]; m];
    for i in 0..m {
        for j in 0..n { a[i][j] = it.next().unwrap().parse().unwrap(); }
    }
    let mut b = vec![0.0; m];
    for i in 0..m { b[i] = it.next().unwrap().parse().unwrap(); }
    let (r, qb) = householder::qr_factor(m, n, &a, &b);
    let x = back_substitute(n, &r, &qb);
    print!("{{\"x\":[");
    for (i, v) in x.iter().enumerate() {
        print!("{}{:.6}", if i > 0 { "," } else { "" }, v);
    }
    println!("]}}");
}
"""
    p1_main_gold = p1_main_start.replace("for j in (i + 2)..n {", "for j in (i + 1)..n {")
    p1_pseudo = (
        "ROOT_CAUSE:\n"
        "In householder.rs, the Householder reflector scale uses beta = 1.0 / (v^T v) instead of 2.0 / (v^T v), "
        "breaking orthogonality of H = I - 2 v v^T / (v^T v). In main.rs, back_substitute starts the upper-triangular "
        "subtraction loop at j = i + 2 instead of j = i + 1, dropping the superdiagonal term R[i][i+1]*x[i+1].\n\n"
        "DELTA:\n"
        "1. IN householder.rs, UPDATE reflector scaling to SET beta = 2.0 / vtv.\n"
        "2. IN main.rs, UPDATE back_substitute loop bounds to iterate FOR j from i + 1 to n - 1.\n\n"
        "INVARIANTS:\n"
        "- MUST preserve orthogonal reflector H^T H = I so R is upper triangular and ||Q^T b||_2 = ||b||_2.\n"
        "- MUST satisfy normal equations A^T (A x - b) = 0 to machine precision.\n"
    )
    specs.append({
        "name": "w3_pseudo_qr_lsq_rust", "subtrack": "pseudo_patch_rust", "lang": "rust",
        "desc": "multi-file Rust Householder QR least-squares solver with halved reflector scale in householder.rs and skipped superdiagonal in main.rs",
        "edit_files": ["householder.rs", "main.rs"],
        "starter_files": {"householder.rs": p1_hh_start, "main.rs": p1_main_start},
        "gold_files": {"householder.rs": p1_hh_gold, "main.rs": p1_main_gold},
        "fix_pseudo": p1_pseudo, "target_contract": _contract_rust("main.rs"),
        "raw_inputs": [
            "5 3\n1 1 1\n1 2 4\n1 3 9\n1 4 16\n1 5 25\n2.1 5.9 12.2 20.8 32.1\n",
            "5 3\n1 0 1\n1 1 2\n1 2 5\n1 3 10\n1 4 17\n1.5 3.1 6.8 12.4 20.1\n",
            "4 3\n2 1 0\n1 3 1\n0 1 2\n1 1 1\n4.0 7.0 5.0 4.5\n",
            "6 3\n1 -2 4\n1 -1 1\n1 0 0\n1 1 1\n1 2 4\n1 3 9\n9.2 3.1 1.0 2.9 9.1 19.0\n",
        ],
    })

    # 2. Rust (2 files: hamiltonian.rs + main.rs): Symplectic Velocity-Verlet Anharmonic Oscillator
    p2_ham_start = r"""/// Duffing anharmonic potential V(q) = 0.5*k*q^2 + 0.25*alpha*q^4 and force F(q) = -dV/dq.
pub fn force(q: f64, k: f64, alpha: f64) -> f64 {
    k * q + alpha * q * q * q
}

pub fn energy(q: f64, p: f64, k: f64, alpha: f64) -> f64 {
    0.5 * p * p + 0.5 * k * q * q + 0.25 * alpha * q * q * q * q
}
"""
    p2_ham_gold = p2_ham_start.replace("k * q + alpha * q * q * q", "-(k * q + alpha * q * q * q)")

    p2_main_start = r"""mod hamiltonian;

use std::io::{self, Read};

fn integrate_verlet(mut q: f64, mut p: f64, k: f64, alpha: f64, dt: f64, steps: usize) -> (f64, f64, f64) {
    let mut a = hamiltonian::force(q, k, alpha);
    for _ in 0..steps {
        q += dt * p;
        let a_new = hamiltonian::force(q, k, alpha);
        p += 0.5 * dt * (a + a_new);
        a = a_new;
    }
    let e = hamiltonian::energy(q, p, k, alpha);
    (q, p, e)
}

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let mut it = raw.split_whitespace();
    let q0: f64 = it.next().unwrap().parse().unwrap();
    let p0: f64 = it.next().unwrap().parse().unwrap();
    let k: f64 = it.next().unwrap().parse().unwrap();
    let alpha: f64 = it.next().unwrap().parse().unwrap();
    let dt: f64 = it.next().unwrap().parse().unwrap();
    let steps: usize = it.next().unwrap().parse().unwrap();
    let (q, p, e) = integrate_verlet(q0, p0, k, alpha, dt, steps);
    println!("{{\"q\":{:.6},\"p\":{:.6},\"energy\":{:.6}}}", q, p, e);
}
"""
    p2_main_gold = p2_main_start.replace("q += dt * p;", "q += dt * p + 0.5 * dt * dt * a;")
    p2_pseudo = (
        "ROOT_CAUSE:\n"
        "In hamiltonian.rs, force returns +dV/dq instead of restoring force -dV/dq = -(k*q + alpha*q^3), causing "
        "exponential blowup. In main.rs, Velocity-Verlet position update omits the 0.5*dt^2*a acceleration term, "
        "degrading the integrator to 1st-order and breaking symplectic energy conservation.\n\n"
        "DELTA:\n"
        "1. IN hamiltonian.rs, NEGATE the force expression to RETURN -(k * q + alpha * q * q * q).\n"
        "2. IN main.rs, UPDATE position step to SET q += dt * p + 0.5 * dt * dt * a.\n\n"
        "INVARIANTS:\n"
        "- MUST satisfy F(q) = -dV/dq for the Duffing Hamiltonian H = 0.5*p^2 + 0.5*k*q^2 + 0.25*alpha*q^4.\n"
        "- MUST conserve total Hamiltonian energy within O(dt^2) over long trajectories.\n"
    )
    specs.append({
        "name": "w3_pseudo_verlet_rust", "subtrack": "pseudo_patch_rust", "lang": "rust",
        "desc": "multi-file Rust Velocity-Verlet Duffing oscillator with inverted force sign in hamiltonian.rs and missing 0.5*dt^2*a drift term in main.rs",
        "edit_files": ["hamiltonian.rs", "main.rs"],
        "starter_files": {"hamiltonian.rs": p2_ham_start, "main.rs": p2_main_start},
        "gold_files": {"hamiltonian.rs": p2_ham_gold, "main.rs": p2_main_gold},
        "fix_pseudo": p2_pseudo, "target_contract": _contract_rust("main.rs"),
        "raw_inputs": [
            "1.0 0.0 2.0 0.5 0.01 400\n",
            "0.8 0.5 1.5 0.3 0.01 500\n",
            "1.2 -0.3 3.0 0.4 0.005 600\n",
            "0.6 0.9 2.5 0.8 0.01 350\n",
        ],
    })

    # 3. C++ (2 files: chol.hpp + main.cpp): Cholesky L L^T = A Factorization & Solve
    p3_chol_start = r"""#pragma once
#include <cmath>
#include <vector>

inline std::vector<std::vector<double>> cholesky_lower(const std::vector<std::vector<double>>& A) {
    int n = (int)A.size();
    std::vector<std::vector<double>> L(n, std::vector<double>(n, 0.0));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i][j];
            for (int k = 0; k < j - 1; ++k) s -= L[i][k] * L[j][k];
            if (i == j) L[i][j] = std::sqrt(std::max(s, 1e-18));
            else L[i][j] = s / L[j][j];
        }
    }
    return L;
}
"""
    p3_chol_gold = p3_chol_start.replace("for (int k = 0; k < j - 1; ++k)", "for (int k = 0; k < j; ++k)")

    p3_main_start = r"""#include <cstdio>
#include <iostream>
#include <vector>
#include "chol.hpp"

int main() {
    int n = 0;
    if (!(std::cin >> n)) return 2;
    std::vector<std::vector<double>> A(n, std::vector<double>(n));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) std::cin >> A[i][j];
    std::vector<double> b(n);
    for (int i = 0; i < n; ++i) std::cin >> b[i];
    auto L = cholesky_lower(A);
    std::vector<double> y(n, 0.0), x(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int j = 0; j < i; ++j) s -= L[i][j] * y[j];
        y[i] = s / L[i][i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int j = i + 1; j < n; ++j) s -= L[i][j] * x[j];
        x[i] = s / L[i][i];
    }
    std::printf("{\"x\":[");
    for (int i = 0; i < n; ++i) std::printf("%s%.6f", i ? "," : "", x[i]);
    std::printf("]}\n");
    return 0;
}
"""
    p3_main_gold = p3_main_start.replace("s -= L[i][j] * x[j];", "s -= L[j][i] * x[j];")
    p3_pseudo = (
        "ROOT_CAUSE:\n"
        "In chol.hpp, the Cholesky inner dot-product loop terminates at k < j - 1 instead of k < j, omitting the "
        "(j-1)-th inner-product term for all j >= 1. In main.cpp, backward substitution for L^T x = y indexes "
        "L[i][j] (which is zero above the diagonal) instead of the transposed entry L[j][i].\n\n"
        "DELTA:\n"
        "1. IN chol.hpp, UPDATE the inner summation loop bound to iterate FOR k from 0 to j - 1 (k < j).\n"
        "2. IN main.cpp, UPDATE backward substitution to subtract L[j][i] * x[j] instead of L[i][j] * x[j].\n\n"
        "INVARIANTS:\n"
        "- MUST satisfy L * L^T = A for symmetric positive definite A.\n"
        "- MUST satisfy A * x = b to machine precision after forward and backward triangular solves.\n"
    )
    specs.append({
        "name": "w3_pseudo_cholesky_cpp", "subtrack": "pseudo_patch_cpp", "lang": "cpp",
        "desc": "multi-file C++ Cholesky SPD solver with truncated inner dot-product in chol.hpp and untransposed L[i][j] in main.cpp",
        "edit_files": ["chol.hpp", "main.cpp"],
        "starter_files": {"chol.hpp": p3_chol_start, "main.cpp": p3_main_start},
        "gold_files": {"chol.hpp": p3_chol_gold, "main.cpp": p3_main_gold},
        "fix_pseudo": p3_pseudo, "target_contract": _contract_cpp("main.cpp"),
        "raw_inputs": [
            "3\n4 2 1\n2 5 2\n1 2 6\n7 9 9\n",
            "4\n6 2 1 0\n2 5 2 1\n1 2 7 2\n0 1 2 5\n9 10 12 8\n",
            "3\n9 3 1\n3 5 2\n1 2 4\n13 10 7\n",
            "4\n5 1 1 1\n1 6 2 1\n1 2 7 2\n1 1 2 8\n8 10 12 12\n",
        ],
    })

    # 4. C (2 files: fft.c + main.c): Radix-2 FFT Circular Convolution
    p4_fft_start = r"""#include <math.h>

void fft_radix2(int n, double *re, double *im, int inverse) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const double PI = 3.14159265358979323846;
    for (int len = 2; len <= n; len <<= 1) {
        double ang = -2.0 * PI / len;
        (void)inverse;
        double wlen_r = cos(ang), wlen_i = sin(ang);
        for (int i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            int half = len >> 1;
            for (int k = 0; k < half; k++) {
                double ur = re[i + k], ui = im[i + k];
                double vr = re[i + k + half] * wr - im[i + k + half] * wi;
                double vi = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = ur + vr; im[i + k] = ui + vi;
                re[i + k + half] = ur - vr; im[i + k + half] = ui - vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}
"""
    p4_fft_gold = p4_fft_start.replace(
        "double ang = -2.0 * PI / len;\n        (void)inverse;",
        "double ang = (inverse ? 2.0 : -2.0) * PI / len;",
    )

    p4_main_start = r"""#include <stdio.h>
#include <stdlib.h>

extern void fft_radix2(int n, double *re, double *im, int inverse);

int main(void) {
    int n = 0;
    if (scanf("%d", &n) != 1) return 2;
    double *ar = calloc(n, sizeof(double)), *ai = calloc(n, sizeof(double));
    double *br = calloc(n, sizeof(double)), *bi = calloc(n, sizeof(double));
    for (int i = 0; i < n; i++) scanf("%lf", &ar[i]);
    for (int i = 0; i < n; i++) scanf("%lf", &br[i]);
    fft_radix2(n, ar, ai, 0);
    fft_radix2(n, br, bi, 0);
    for (int i = 0; i < n; i++) {
        double cr = ar[i] * br[i] - ai[i] * bi[i];
        double ci = ar[i] * bi[i] + ai[i] * br[i];
        ar[i] = cr; ai[i] = ci;
    }
    fft_radix2(n, ar, ai, 1);
    printf("{\"conv\":[");
    for (int i = 0; i < n; i++) printf("%s%.6f", i ? "," : "", ar[i]);
    printf("]}\n");
    free(ar); free(ai); free(br); free(bi);
    return 0;
}
"""
    p4_main_gold = p4_main_start.replace(
        'printf("%s%.6f", i ? "," : "", ar[i]);',
        'printf("%s%.6f", i ? "," : "", ar[i] / (double)n);',
    )
    p4_pseudo = (
        "ROOT_CAUSE:\n"
        "In fft.c, fft_radix2 ignores the inverse flag and always uses -2*pi/len for twiddle angles, applying "
        "a second forward DFT instead of an inverse DFT. In main.c, the inverse FFT output is never divided by N, "
        "leaving circular convolution scaled by N.\n\n"
        "DELTA:\n"
        "1. IN fft.c, SET twiddle angle sign to +2*pi/len WHEN inverse is nonzero and -2*pi/len otherwise.\n"
        "2. IN main.c, NORMALIZE each inverse FFT output element by dividing by N.\n\n"
        "INVARIANTS:\n"
        "- MUST satisfy IFFT(FFT(a) * FFT(b)) == circular_convolution(a, b) for any power-of-two N.\n"
        "- MUST satisfy Parseval's identity and exact unit-impulse convolution.\n"
    )
    specs.append({
        "name": "w3_pseudo_fft_conv_c", "subtrack": "pseudo_patch_c", "lang": "c",
        "desc": "multi-file C radix-2 FFT circular convolution with wrong inverse twiddle sign in fft.c and missing 1/N normalization in main.c",
        "edit_files": ["fft.c", "main.c"],
        "starter_files": {"fft.c": p4_fft_start, "main.c": p4_main_start},
        "gold_files": {"fft.c": p4_fft_gold, "main.c": p4_main_gold},
        "fix_pseudo": p4_pseudo, "target_contract": _contract_c("main.c", ["fft.c"]),
        "raw_inputs": [
            "8\n1 2 3 4 0 0 0 0\n2 -1 0.5 0 0 0 0 0\n",
            "8\n0.5 1.5 -0.5 2.0 1.0 0 0 0\n1 1 -1 0.5 0 0 0 0\n",
            "4\n1 3 2 4\n2 0 -1 1\n",
            "8\n3 -1 2 0 1 -2 0.5 1.5\n0.5 0.5 0 0 0 0 0 0\n",
        ],
    })

    # 5. Go (2 files: tridiag.go + main.go): Natural Cubic Spline + Exact Piecewise Integral
    p5_tri_start = r"""package main

// SolveTridiag solves tridiagonal system a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i].
func SolveTridiag(a, b, c, d []float64) []float64 {
	n := len(d)
	cp := make([]float64, n)
	dp := make([]float64, n)
	cp[0] = c[0] / b[0]
	dp[0] = d[0] / b[0]
	for i := 1; i < n; i++ {
		denom := b[i] - a[i]*c[i-1]
		cp[i] = c[i] / denom
		dp[i] = (d[i] - a[i]*dp[i-1]) / denom
	}
	x := make([]float64, n)
	x[n-1] = dp[n-1]
	for i := n - 2; i >= 0; i-- {
		x[i] = dp[i] - cp[i]*x[i+1]
	}
	return x
}
"""
    p5_tri_gold = p5_tri_start.replace("denom := b[i] - a[i]*c[i-1]", "denom := b[i] - a[i]*cp[i-1]")

    p5_main_start = r"""package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
)

type SplineIn struct {
	Xs []float64 `json:"xs"`
	Ys []float64 `json:"ys"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var inp SplineIn
	_ = json.Unmarshal(raw, &inp)
	xs, ys := inp.Xs, inp.Ys
	n := len(xs) - 1
	h := make([]float64, n)
	for i := 0; i < n; i++ {
		h[i] = xs[i+1] - xs[i]
	}
	m := make([]float64, n+1)
	if n > 1 {
		k := n - 1
		a := make([]float64, k)
		b := make([]float64, k)
		c := make([]float64, k)
		rhs := make([]float64, k)
		for i := 0; i < k; i++ {
			a[i] = h[i]
			b[i] = 2.0 * (h[i] + h[i+1])
			c[i] = h[i+1]
			rhs[i] = 6.0 * ((ys[i+2]-ys[i+1])/h[i+1] - (ys[i+1]-ys[i])/h[i])
		}
		inner := SolveTridiag(a, b, c, rhs)
		for i := 0; i < k; i++ {
			m[i+1] = inner[i]
		}
	}
	// Exact integral of natural cubic spline over [xs[0], xs[n]]:
	// sum_i [ 0.5*h_i*(y_i + y_{i+1}) - (h_i^3 / 24)*(m_i + m_{i+1}) ]
	area := 0.0
	for i := 0; i < n; i++ {
		area += 0.5*h[i]*(ys[i]+ys[i+1]) + (h[i]*h[i]/12.0)*(m[i]+m[i+1])
	}
	fmt.Printf("{\"integral\":%.6f,\"m1\":%.6f}\n", math.Round(area*1e6)/1e6, math.Round(m[1]*1e6)/1e6)
}
"""
    p5_main_gold = p5_main_start.replace(
        "+ (h[i]*h[i]/12.0)*(m[i]+m[i+1])",
        "- (h[i]*h[i]*h[i]/24.0)*(m[i]+m[i+1])",
    )
    p5_pseudo = (
        "ROOT_CAUSE:\n"
        "In tridiag.go, Thomas forward elimination computes denom = b[i] - a[i]*c[i-1] using the unreduced "
        "superdiagonal c[i-1] instead of the reduced multiplier cp[i-1]. In main.go, the spline segment integral "
        "adds +(h_i^2 / 12)*(m_i + m_{i+1}) instead of subtracting -(h_i^3 / 24)*(m_i + m_{i+1}).\n\n"
        "DELTA:\n"
        "1. IN tridiag.go, UPDATE Thomas forward elimination to SET denom = b[i] - a[i] * cp[i - 1].\n"
        "2. IN main.go, UPDATE the segment integral formula to SUBTRACT (h[i]^3 / 24.0) * (m[i] + m[i+1]).\n\n"
        "INVARIANTS:\n"
        "- MUST satisfy C^2 natural cubic spline moment equations with M_0 = M_n = 0.\n"
        "- MUST integrate exact cubic polynomials over non-uniform knot grids to machine precision.\n"
    )
    specs.append({
        "name": "w3_pseudo_spline_integ_go", "subtrack": "pseudo_patch_go", "lang": "go",
        "desc": "multi-file Go natural cubic spline integrator with wrong Thomas pivot c[i-1] in tridiag.go and wrong moment integral term in main.go",
        "edit_files": ["tridiag.go", "main.go"],
        "starter_files": {"tridiag.go": p5_tri_start, "main.go": p5_main_start},
        "gold_files": {"tridiag.go": p5_tri_gold, "main.go": p5_main_gold},
        "fix_pseudo": p5_pseudo, "target_contract": _contract_go("main.go"),
        "inputs": [
            {"xs": [0.0, 0.8, 2.0, 3.5, 5.0], "ys": [1.0, 2.2, 1.4, 3.1, 2.0]},
            {"xs": [0.0, 1.0, 2.5, 4.0], "ys": [0.5, 1.8, 0.9, 2.4]},
            {"xs": [-1.0, 0.0, 1.2, 2.4, 3.0], "ys": [2.0, 0.5, 1.7, 0.8, 1.9]},
            {"xs": [0.0, 0.5, 1.5, 3.0, 4.5], "ys": [0.2, 1.1, 2.3, 1.5, 2.8]},
        ],
    })

    # 6. Python (2 files: jacobian.py + solver.py): Gauss-Newton Nonlinear Exponential Decay Fit
    p6_jac_start = r"""import math

def residuals_and_jacobian(ts, ys, params):
    # Model: f(t; a, k, c) = a * exp(-k * t) + c
    a, k, c = params
    res = []
    jac = []
    for t, y in zip(ts, ys):
        e = math.exp(-k * t)
        res.append(a * e + c - y)
        jac.append([e, a * t * e, 1.0])
    return res, jac
"""
    p6_jac_gold = p6_jac_start.replace("[e, a * t * e, 1.0]", "[e, -a * t * e, 1.0]")

    p6_sol_start = r"""import json, sys
from jacobian import residuals_and_jacobian

def solve_3x3(A, b):
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for k in range(3):
        piv = max(range(k, 3), key=lambda i: abs(M[i][k]))
        M[k], M[piv] = M[piv], M[k]
        for i in range(k + 1, 3):
            fac = M[i][k] / M[k][k]
            for j in range(k, 4):
                M[i][j] -= fac * M[k][j]
    x = [0.0] * 3
    for i in range(2, -1, -1):
        x[i] = (M[i][3] - sum(M[i][j] * x[j] for j in range(i + 1, 3))) / M[i][i]
    return x

def gauss_newton(ts, ys, p0):
    p = [float(v) for v in p0]
    for _ in range(30):
        r, J = residuals_and_jacobian(ts, ys, p)
        jtj = [[sum(J[n][i] * J[n][j] for n in range(len(ts))) for j in range(3)] for i in range(3)]
        jtr = [-sum(J[n][i] * r[n] for n in range(len(ts))) for i in range(3)]
        for i in range(3):
            jtj[i][i] += 1e-9
        dp = solve_3x3(jtj, jtr)
        p = [p[i] - dp[i] for i in range(3)]
        if sum(v * v for v in dp) < 1e-18:
            break
    return [round(v, 5) for v in p]

d = json.loads(sys.stdin.read())
print(json.dumps({"params": gauss_newton(d["ts"], d["ys"], d["p0"])}))
"""
    p6_sol_gold = p6_sol_start.replace("p = [p[i] - dp[i] for i in range(3)]", "p = [p[i] + dp[i] for i in range(3)]")
    p6_pseudo = (
        "ROOT_CAUSE:\n"
        "In jacobian.py, the partial derivative df/dk = -a*t*exp(-k*t) drops the chain-rule negative sign. "
        "In solver.py, because jtr already stores -J^T r, the Gauss-Newton step dp satisfies (J^T J) dp = -J^T r "
        "and MUST be added (p + dp), whereas the code subtracts dp (p - dp), moving uphill.\n\n"
        "DELTA:\n"
        "1. IN jacobian.py, NEGATE the k-derivative entry to SET d/dk = -a * t * exp(-k * t).\n"
        "2. IN solver.py, UPDATE the Gauss-Newton parameter step to SET p[i] = p[i] + dp[i].\n\n"
        "INVARIANTS:\n"
        "- MUST match exact analytical Jacobian J = [exp(-k*t), -a*t*exp(-k*t), 1].\n"
        "- MUST descend 0.5*||r(p)||^2 quadratically to the exact nonlinear least-squares parameters.\n"
    )
    def _exp_data(a: float, k: float, c: float, p0: list[float]) -> dict[str, Any]:
        ts = [round(0.25 * i, 4) for i in range(12)]
        ys = [round(a * math.exp(-k * t) + c, 8) for t in ts]
        return {"ts": ts, "ys": ys, "p0": p0}

    specs.append({
        "name": "w3_pseudo_gauss_newton_py", "subtrack": "pseudo_patch_py", "lang": "python",
        "desc": "multi-file Python Gauss-Newton exponential decay fitter with wrong d/dk sign in jacobian.py and inverted step sign in solver.py",
        "edit_files": ["jacobian.py", "solver.py"],
        "starter_files": {"jacobian.py": p6_jac_start, "solver.py": p6_sol_start},
        "gold_files": {"jacobian.py": p6_jac_gold, "solver.py": p6_sol_gold},
        "fix_pseudo": p6_pseudo, "target_contract": _contract_py("solver.py"),
        "inputs": [
            _exp_data(3.2, 0.65, 0.8, [2.6, 0.5, 0.5]),
            _exp_data(2.4, 0.90, 1.1, [2.0, 0.7, 0.8]),
            _exp_data(4.5, 0.45, 0.4, [3.8, 0.35, 0.2]),
            _exp_data(1.9, 1.15, 0.6, [1.5, 0.9, 0.4]),
        ],
    })
    return specs


def mine_track3_futamura_and_pseudo(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    *,
    out_dir: Path,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = list(existing or [])
    done_specs = {r["row"].get("spec_name") for r in records}
    for r in records:
        used_repos.add(normalize_repo_url(r["row"]["oss_repo"]))

    cand_slugs = _pick_candidates(
        pools.get("t3_f23_pseudo", []) + pools.get("t1_rust_cpp_c", []) + pools.get("t2_e2e_physics_num", []),
        used_repos,
    )
    slug_idx = 0

    # --- Subtrack 3A: 8 Futamura F2/F3 Optimizing Specializers & Compiler-Generators ---
    for spec in [s for s in _track3a_f23_specs() if s["name"] not in done_specs]:
        all_cases = spec["pub_cases"] + spec["priv_cases"]
        ef = spec["edit_file"]
        df = spec["driver_file"]
        base_src = {f"kernels/{spec['ref_file']}": spec["starter"]}
        gold_compile: dict[str, Any] = {}
        gold_m = measure_driver_metrics_live(
            {ef: spec["gold"]},
            spec["driver"],
            spec["driver_contract"],
            all_cases,
            out_dir=out_dir,
            baseline_src_files=base_src,
            baseline_subdir="_baseline_src",
            compile_stats_out=gold_compile,
        )
        g_err = max(float(m["rel_residual"]) for m in gold_m)
        g_sp = math.exp(sum(math.log(max(float(m["speedup"]), 1e-6)) for m in gold_m) / len(gold_m))
        if g_err > 1e-6 or g_sp < 2.2:
            raise RuntimeError(f"{spec['name']}: weak F2/F3 specializer err={g_err:.2e} sp={g_sp:.2f}x")

        if spec["lang"] == "rust":
            standalone_stats: dict[str, Any] = {}
            observe_cli_case_live({"main.rs": spec["gold"]}, spec["target_contract"], out_dir=out_dir, compile_stats_out=standalone_stats)
        else:
            standalone_stats = {}

        while slug_idx < len(cand_slugs):
            slug, oss_lang = cand_slugs[slug_idx]
            slug_idx += 1
            if normalize_repo_url(slug) in used_repos:
                continue
            try:
                with clone_ephemeral_repo(slug, out_dir=out_dir, oss_lang=oss_lang) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 6:
                        raise RuntimeError(f"{slug}: only {len(code_files)} source files (< 6)")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    src_files[f"kernels/{spec['ref_file']}"] = spec["starter"]
                    src_files[f"kernels/{df}"] = spec["driver"][df]

                    tid = f"s8aw3-t3a-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_starter: dict[str, bytes | str] = {ef: spec["starter"], "LICENSE": lic_text}
                    if df != ef and spec["lang"] != "rust":
                        dst_starter[df] = spec["driver"][df]
                    dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

                reads = [
                    {"path": f"dst://{ef}", "start_line": 1, "end_line": 110},
                    {"path": f"src://kernels/{df}", "start_line": 1, "end_line": 120},
                    *[{"path": f"src://{p}", "start_line": 1, "end_line": 60} for p in code_files[:2]],
                ]
                row = {
                    "id": tid,
                    "task_id": tid,
                    "split": "pending",
                    "track": TRACK3_NAME,
                    "subtrack": spec["subtrack"],
                    "spec_name": spec["name"],
                    "operator": "numerical_f23_specializer",
                    "engine_family": f"numerical_f23_{spec['lang']}",
                    "env_type": "NumericalOptLoopEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "oss_language": oss_lang,
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "upstream_source_files": len(code_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 Wave-3 Numerical Futamura F2/F3 Specializer / Compiler-Generator on real-OSS `{slug}` "
                        f"({oss_lang}, {prov['license']}, {len(code_files)} upstream source files in `src://`).\n"
                        f"Task: Write a staging specializer/codegen in `dst://{ef}` ({spec['lang']}) for: {spec['desc']}.\n"
                        f"Your specializer receives a fixed runtime numerical program/structure at staging time and compiles/emits "
                        f"a specialized fast representation or generated code achieving paired AB/BA `speedup >= 2.0x` over the "
                        f"generic interpreter in `src://kernels/` while maintaining `rel_residual <= 1e-6`.\n"
                        f"Run `repo.run_test`, read `dst://{ef}` and `src://kernels/`, write the Futamura F2/F3 specializer via `<write_file>`, "
                        f"re-verify via `repo.run_test`, and submit."
                    ),
                    "source_cmd": spec["target_contract"],
                    "verifier": {
                        "kind": NUMERICAL_OPT_KIND,
                        "numerical_opt": {
                            "mode": "numerical_f1_specializer",
                            "target_tol": 1e-6,
                            "min_speedup": 2.0,
                            "copy_src_baseline_to": "_baseline_src",
                            "locked_driver": spec["driver"],
                            "driver_contract": spec["driver_contract"],
                        },
                        "workspace_tar_gz": src_tar,
                        "target_starter_tar_gz": dst_tar,
                        "required_source_copies": {"LICENSE": "LICENSE"},
                        "target_contract": spec["target_contract"],
                        "public_cases": spec["pub_cases"],
                        "private_cases": spec["priv_cases"],
                    },
                }
                if spec["lang"] == "rust":
                    row["rust_compile_stats"] = {
                        "standalone_compile_s": standalone_stats.get("compile_s", 0.0),
                        "standalone_binary_bytes": standalone_stats.get("binary_bytes", 0),
                        "driver_compile_s": gold_compile.get("compile_s", 0.0),
                        "driver_binary_bytes": gold_compile.get("binary_bytes", 0),
                    }
                gold_plan = [
                    {"thinking": f"Map `{slug}` via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": "Run `repo.run_test` on the generic interpreter baseline (~1.0x speedup fails the >= 2.0x Futamura F2/F3 gate).", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Batch-read `dst://{ef}`, the paired AB/BA driver, and upstream `{slug}` files.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": f"Implement the Futamura F2/F3 specializer/compiler-generator in `dst://{ef}`.", "write_files": {f"dst://{ef}": spec["gold"]}},
                    {"thinking": "Re-run `repo.run_test` to confirm `rel_residual <= 1e-6` and paired AB/BA `speedup >= 2.0x`.", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Verified Futamura F2/F3 specializer (err={g_err:.2e}, speedup={g_sp:.1f}x). Submit.", "submit": f"Implemented Futamura F2/F3 specializer in `dst://{ef}` for `{slug}` (err={g_err:.2e}, speedup={g_sp:.1f}x)."},
                ]
                neg_plan = [
                    {"thinking": "Negative fast-garbage reward-hacking control: emit zeros.", "write_files": {f"dst://{ef}": spec["neg"]}},
                    {"thinking": "Submit fast-garbage specializer.", "submit": "Fast-garbage specializer negative control."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(
                    f"  [T3A {len(records):2d}/14] {tid} ({spec['lang']} / {oss_lang}, {len(code_files)} src, err={g_err:.1e}, sp={g_sp:.1f}x)",
                    flush=True,
                )
                break
            except Exception as exc:
                print(f"  [T3A SKIP] {slug} ({spec['name']}): {str(exc)[:150]}", flush=True)
            gc.collect()

    # --- Subtrack 3B: 6 Multi-File Numerical `lm.pseudo/free` (`FreePseudoSpecEnv`) ---
    for spec in [s for s in _track3b_pseudo_specs() if s["name"] not in done_specs]:
        gold_cases: list[dict[str, Any]] = []
        compile_stats: dict[str, Any] = {}
        raw_inps = spec.get("raw_inputs")
        if raw_inps is not None:
            for raw_s in raw_inps:
                gold_cases.append(observe_cli_case_live(
                    spec["gold_files"], spec["target_contract"], out_dir=out_dir,
                    stdin_bytes=raw_s.encode("utf-8"), stdout_codec="json",
                    compile_stats_out=compile_stats,
                ))
        else:
            for inp_obj in spec["inputs"]:
                gold_cases.append(observe_cli_case_live(
                    spec["gold_files"], spec["target_contract"], out_dir=out_dir,
                    stdin_bytes=json.dumps(inp_obj).encode("utf-8"), stdout_codec="json",
                    compile_stats_out=compile_stats,
                ))
        st_case0 = observe_cli_case_live(
            spec["starter_files"], spec["target_contract"], out_dir=out_dir,
            stdin_bytes=base64.b64decode(gold_cases[0]["stdin"]), stdout_codec="json",
        )
        if st_case0["expected"]["stdout"] == gold_cases[0]["expected"]["stdout"]:
            raise RuntimeError(f"{spec['name']}: starter matched gold on case 0")

        while slug_idx < len(cand_slugs):
            slug, oss_lang = cand_slugs[slug_idx]
            slug_idx += 1
            if normalize_repo_url(slug) in used_repos:
                continue
            try:
                with clone_ephemeral_repo(slug, out_dir=out_dir, oss_lang=oss_lang) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 6:
                        raise RuntimeError(f"{slug}: only {len(code_files)} source files (< 6)")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    for ef, ec in spec["starter_files"].items():
                        src_files[f"solver/{ef}"] = ec

                    tid = f"s8aw3-t3b-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_starter = {**spec["starter_files"], "LICENSE": lic_text}
                    dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

                efiles = spec["edit_files"]
                reads = [
                    *[{"path": f"dst://{ef}", "start_line": 1, "end_line": 110} for ef in efiles],
                    *[{"path": f"src://{p}", "start_line": 1, "end_line": 60} for p in code_files[:2]],
                ]
                dst_patch_map = {f"dst://{ef}": spec["gold_files"][ef] for ef in efiles}
                ef_list_str = ", ".join(f"`dst://{ef}`" for ef in efiles)
                row = {
                    "id": tid,
                    "task_id": tid,
                    "split": "pending",
                    "track": TRACK3_NAME,
                    "subtrack": spec["subtrack"],
                    "spec_name": spec["name"],
                    "operator": "pseudocode_first_patch",
                    "frontier_s2_mode": "pseudocode_first_patch",
                    "engine_family": f"numerical_free_pseudo_w3_{spec['lang']}",
                    "env_type": "FreePseudoSpecEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "oss_language": oss_lang,
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "upstream_source_files": len(code_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 Wave-3 Multi-File Numerical Pseudocode-First Patch (`lm.pseudo/free` Mode 4: `pseudocode_first_patch`) "
                        f"on real-OSS `{slug}` ({oss_lang}, {prov['license']}, {len(code_files)} upstream source files in `src://`).\n"
                        f"Target files {ef_list_str} implement a {spec['desc']} with coordinated defects across files.\n"
                        f"Workflow:\n"
                        f"1. Explore `src://` via `repo.atlas`, run `repo.run_test`, and batch-read {ef_list_str} and upstream `{slug}` files.\n"
                        f"2. BEFORE editing any file in `dst://`, write a concise mathematical delta in `scratch://fix.pseudo` "
                        f"containing `ROOT_CAUSE`, `DELTA`, and `INVARIANTS` (no raw source-language code fences).\n"
                        f"3. Materialize the coordinated numerical patch across {ef_list_str} via `<write_file>`, verify via `repo.run_test`, and submit."
                    ),
                    "source_cmd": spec["target_contract"],
                    "verifier": {
                        "kind": "repo_transform_cli",
                        "frontier_s2_mode": "pseudocode_first_patch",
                        "workspace_tar_gz": src_tar,
                        "target_starter_tar_gz": dst_tar,
                        "required_source_copies": {"LICENSE": "LICENSE"},
                        "target_contract": spec["target_contract"],
                        "public_cases": gold_cases[:2],
                        "private_cases": gold_cases[2:],
                    },
                }
                if spec["lang"] == "rust":
                    row["rust_compile_stats"] = {
                        "standalone_compile_s": compile_stats.get("compile_s", 0.0),
                        "standalone_binary_bytes": compile_stats.get("binary_bytes", 0),
                    }
                gold_plan = [
                    {"thinking": f"Map `{slug}` via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": "Run `repo.run_test` on starter `dst://` to observe the failing multi-file numerical output.", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Batch-read {ef_list_str} and upstream `{slug}` code in parallel to diagnose the cross-file numerical defects.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": "Express the cross-file mathematical fix FIRST in `scratch://fix.pseudo` (`ROOT_CAUSE`, `DELTA`, `INVARIANTS`) before editing `dst://`.", "write_files": {"scratch://fix.pseudo": spec["fix_pseudo"]}},
                    {"thinking": f"Materialize the coordinated numerical fix across {ef_list_str}.", "write_files": dst_patch_map},
                    {"thinking": "Run `repo.run_test` to confirm both the `scratch://fix.pseudo` audit and all multi-file numerical test cases pass.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Pseudocode-first delta audit and all multi-file numerical tests passed. Submit.", "submit": f"Wrote mathematical delta in `scratch://fix.pseudo` first, then patched {ef_list_str} for `{slug}` and verified via `repo.run_test`."},
                ]
                neg_plan = [
                    {"thinking": "Negative control: patch dst:// directly WITHOUT writing scratch://fix.pseudo first.", "write_files": dst_patch_map},
                    {"thinking": "Submit without scratch://fix.pseudo.", "submit": "Negative control omitting scratch://fix.pseudo."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(
                    f"  [T3B {len(records):2d}/14] {tid} ({spec['lang']} / {oss_lang}, {len(code_files)} src, {len(efiles)} files, FreePseudoSpecEnv)",
                    flush=True,
                )
                break
            except Exception as exc:
                print(f"  [T3B SKIP] {slug} ({spec['name']}): {str(exc)[:150]}", flush=True)
            gc.collect()
    return records


# =============================================================================
# Stratified Repo-Disjoint Splitter + Checkpoints + Main Pipeline
# =============================================================================

def assign_repo_disjoint_splits(
    track_records: list[dict[str, Any]],
    *,
    dev_target: int,
    stratify_key: str = "subtrack",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in track_records:
        by_sub[str(rec["row"].get(stratify_key) or "default")].append(rec)
    for k in by_sub:
        by_sub[k].sort(key=lambda r: r["row"]["id"])

    dev_recs: list[dict[str, Any]] = []
    train_recs: list[dict[str, Any]] = []
    buckets = sorted(by_sub.keys())
    taken_ids: set[str] = set()
    ptrs = {b: 0 for b in buckets}
    made = True
    while len(dev_recs) < dev_target and made:
        made = False
        for b in buckets:
            if len(dev_recs) >= dev_target:
                break
            lst = by_sub[b]
            ptr = ptrs[b]
            if ptr < len(lst) and (len(lst) - (ptr + 1) >= 1 or len(lst) == 1):
                rec = lst[ptr]
                ptrs[b] = ptr + 1
                taken_ids.add(rec["row"]["id"])
                dev_recs.append(rec)
                made = True

    for rec in track_records:
        if rec["row"]["id"] in taken_ids:
            rec["row"]["split"] = "dev"
        else:
            rec["row"]["split"] = "train"
            train_recs.append(rec)
    return train_recs, dev_recs


def _assistant_text_len(tokenizer: Any, msg: dict[str, Any]) -> int:
    c = msg.get("content")
    if isinstance(c, list):
        txt = "\n".join(str(p.get("thinking") or p.get("text") or "") for p in c if isinstance(p, dict))
    else:
        txt = str(c or "")
    return len(tokenizer.encode(txt, add_special_tokens=False))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("wb") as fh:
        for r in rows:
            line = (json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8")
            fh.write(line)
            h.update(line)
    return h.hexdigest()


def _save_track_ckpt(out_dir: Path, tnum: str, recs: list[dict[str, Any]]) -> None:
    d = out_dir / "_checkpoints"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"track{tnum}.json").write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")


def _load_track_ckpt(out_dir: Path, tnum: str) -> list[dict[str, Any]] | None:
    p = out_dir / "_checkpoints" / f"track{tnum}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--tracks", type=str, default="1,2,3")
    parser.add_argument("--workers", type=int, default=1, help="Strictly serialized (=1)")
    parser.add_argument("--resume", action="store_true", help="Reuse cached per-track mined checkpoints")
    parser.add_argument("--topup", action="store_true", help="Keep checkpointed tasks and top up any track below target")
    args = parser.parse_args()

    if args.workers != 1:
        print(f"[WARN] Forcing --workers 1 (got {args.workers}) for 30 GiB RAM safety.", flush=True)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_store = out_dir / "repo-artifacts"
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    wanted = [t.strip() for t in args.tracks.split(",") if t.strip() in ("1", "2", "3")]

    print(f"[1/6] Loading 4-axis global leakage index incl. Stage 8A Wave 1+2 (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_global_leakage_index(exclude_self_dir=out_dir)
    used_repos: set[str] = set()
    for b in global_index.values():
        used_repos.update(b["repo_urls"])
    print(f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    pools = load_or_discover_pools(out_dir, used_repos)
    print(
        "      Discovered candidate pools: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(pools.items())),
        flush=True,
    )

    print(f"[2/6] Mining Stage 8A Wave 3 tracks {wanted} strictly serialized (clone-1-delete-1)...", flush=True)
    track_totals = {"1": 12, "2": 14, "3": 14}
    by_track_recs: dict[str, list[dict[str, Any]]] = {}

    if args.resume or args.topup:
        for tnum in wanted:
            pre_cached = _load_track_ckpt(out_dir, tnum)
            if pre_cached:
                for r in pre_cached:
                    used_repos.add(normalize_repo_url(r["row"]["oss_repo"]))

    for tnum in wanted:
        cached = _load_track_ckpt(out_dir, tnum) if (args.resume or args.topup) else None
        if cached is not None and not (args.topup and len(cached) < track_totals[tnum]):
            recs = cached
            for r in recs:
                used_repos.add(normalize_repo_url(r["row"]["oss_repo"]))
            print(f"  Track {tnum}: REUSED checkpoint ({len(recs)} tasks)", flush=True)
        else:
            existing = cached if args.topup else None
            if tnum == "1":
                recs = mine_track1_rust_native_solvers(pools, used_repos, out_dir=out_dir, existing=existing)
            elif tnum == "2":
                recs = mine_track2_e2e_code_as_reasoning(pools, used_repos, out_dir=out_dir, existing=existing)
            elif tnum == "3":
                recs = mine_track3_futamura_and_pseudo(pools, used_repos, out_dir=out_dir, existing=existing)
            else:
                raise ValueError(f"Unknown track {tnum}")
            _save_track_ckpt(out_dir, tnum, recs)
            print(f"  Track {tnum}: MINED {len(recs)}/{track_totals[tnum]} candidate tasks (RSS={rss_mib():.0f} MiB)", flush=True)
        by_track_recs[tnum] = recs
        gc.collect()

    split_plan: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for tnum in wanted:
        if tnum == "1":
            tr, dv = assign_repo_disjoint_splits(by_track_recs[tnum], dev_target=3, stratify_key="subtrack")
        elif tnum == "2":
            tr, dv = assign_repo_disjoint_splits(by_track_recs[tnum], dev_target=4, stratify_key="language")
        else:
            # Track 3: strictly 6 train / 2 dev for Futamura F2/F3 (3A) + 5 train / 1 dev for FreePseudoSpecEnv (3B)
            recs_3a = [r for r in by_track_recs[tnum] if r["row"]["env_type"] == "NumericalOptLoopEnv"]
            recs_3b = [r for r in by_track_recs[tnum] if r["row"]["env_type"] == "FreePseudoSpecEnv"]
            tr_a, dv_a = assign_repo_disjoint_splits(recs_3a, dev_target=2, stratify_key="language")
            tr_b, dv_b = assign_repo_disjoint_splits(recs_3b, dev_target=1, stratify_key="language")
            tr = tr_a + tr_b
            dv = dv_a + dv_b
        split_plan[tnum] = (tr, dv)

    print(f"[3/6] Live verification via `create_interactive_env(...)` (gold PASS + negative REJECT)...", flush=True)
    verified_train: list[dict[str, Any]] = []
    verified_dev: list[dict[str, Any]] = []
    skipped_errors: list[dict[str, str]] = []
    live_stats: dict[str, dict[str, Any]] = {}
    reward_by_track: dict[str, list[float]] = defaultdict(list)

    for tnum in wanted:
        tr_recs, dv_recs = split_plan[tnum]
        for split_name, recs in (("train", tr_recs), ("dev", dv_recs)):
            for rec in recs:
                row = rec["row"]
                tid = row["id"]
                gp = rec["gold_plan"]
                np_plan = rec["neg_plan"]
                env_type = row["env_type"]
                persist_dir = diag_dir if split_name == "train" else None
                try:
                    gr = run_interactive_live_episode(
                        row, gp, out_dir=out_dir, repo_store=repo_store,
                        expect_pass=True, persist_diag_dir=persist_dir, max_turns=16,
                    )
                    nr = run_interactive_live_episode(
                        row, np_plan, out_dir=out_dir, repo_store=repo_store,
                        expect_pass=False, persist_diag_dir=None, max_turns=12,
                    )
                    if gr["loops"] != 0:
                        raise RuntimeError(f"{tid}: repetition loop detected in gold trajectory")
                    tel = gr["telemetry"]
                    ntel = nr["telemetry"]

                    # Hard quality gates across all 3 tracks
                    assert gr["score"] >= 1.0, f"{tid}: gold score {gr['score']} < 1.0"
                    assert int(row.get("upstream_source_files", 0)) >= 6, f"{tid}: upstream_source_files < 6"
                    if env_type == "NumericalOptLoopEnv":
                        nrew = ntel.get("numeric_reward") or {}
                        assert float(nrew.get("optimization_bonus", 0.0)) == 0.0, f"{tid}: neg got nonzero optimization_bonus"
                    if row["track"] == TRACK1_NAME:
                        assert row["language"] == "rust", f"{tid}: Track 1 must be rust"
                        assert gr["score"] > 1.12, f"{tid}: Track 1 Rust native solver score {gr['score']} <= 1.12"
                        if row.get("subtrack") in ("rust_precond", "rust_ulp"):
                            assert len(tel["diagnostic_images"]) >= 2, f"{tid}: Track 1 expected >= 2 diagnostic PNGs"
                            assert tel["multimodal_image_parts"] >= 2, f"{tid}: Track 1 expected >= 2 multimodal image_path obs"
                    elif row["track"] == TRACK2_NAME:
                        assert len(tel["diagnostic_images"]) >= 2, f"{tid}: Track 2 expected >= 2 diagnostic PNGs (att1 + gold)"
                        assert tel["multimodal_image_parts"] >= 2, f"{tid}: Track 2 expected >= 2 multimodal image_path obs"
                    elif row["track"] == TRACK3_NAME:
                        if env_type == "NumericalOptLoopEnv":
                            assert gr["score"] > 1.12, f"{tid}: Track 3A F2/F3 score {gr['score']} <= 1.12"
                        else:
                            assert tel.get("scratch_pseudo_before_dst") is True, f"{tid}: Track 3B scratch://fix.pseudo not before dst://"
                            assert tel.get("patch_delta_passed") is True, f"{tid}: Track 3B patch_delta_audit failed"

                    if split_name == "train":
                        for dp in tel["diagnostic_images"]:
                            p_chk = Path(dp) if Path(dp).is_absolute() else (REPO_ROOT / dp)
                            assert p_chk.is_file(), f"{tid}: persisted PNG missing: {p_chk}"

                    item = {**rec, "gold_res": gr, "neg_res": nr}
                    if split_name == "train":
                        verified_train.append(item)
                    else:
                        verified_dev.append(item)
                    reward_by_track[row["track"]].append(round(gr["score"], 5))
                    live_stats[tid] = {
                        "split": split_name,
                        "track": row["track"],
                        "subtrack": row.get("subtrack"),
                        "language": row.get("language"),
                        "oss_language": row.get("oss_language"),
                        "env_type": env_type,
                        "gold_passed": True,
                        "gold_score": round(gr["score"], 5),
                        "neg_rejected": True,
                        "neg_score": round(nr["score"], 5),
                        "loops": gr["loops"],
                        "diagnostic_images": len(tel["diagnostic_images"]),
                        "multimodal_image_parts": tel["multimodal_image_parts"],
                        "numeric_metrics": tel.get("numeric_metrics"),
                    }
                    print(
                        f"  [LIVE OK] {split_name:5s} {tid:52s} score={gr['score']:.3f} neg={nr['score']:.3f} "
                        f"imgs={tel['multimodal_image_parts']} RSS={rss_mib():.0f}MiB",
                        flush=True,
                    )
                except Exception as exc:
                    skipped_errors.append({"id": tid, "track": tnum, "split": split_name, "error": str(exc)[:300]})
                    print(f"  [LIVE FAIL] {tid}: {str(exc)[:240]}", flush=True)
                gc.collect()

    print(f"[4/6] Auditing {len(verified_train)} train-only teachers with Inkling-2-Mini TmlV0Renderer (max_ctx={MAX_CTX})...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer_name = model_info.get_recommended_renderer_name(MODEL_NAME)
    renderer = renderers.get_renderer(renderer_name, tokenizer)

    teacher_rows: list[dict[str, Any]] = []
    renderer_bad = 0
    renderer_loops = 0
    hydrated_multimodal_segments = 0
    hydrated_image_chunks = 0
    ctx_lens: list[int] = []
    turn_lens: list[int] = []

    for item in verified_train:
        row = item["row"]
        gr = item["gold_res"]
        segs = gr["segments"]
        for s_idx, seg_msgs in enumerate(segs):
            probe = {"id": f"{row['id']}::seg{s_idx}", "messages": seg_msgs}
            datums, ctx_len = build_multimodal_sft_datums(
                renderer, renderers.TrainOnWhat.CUSTOMIZED, probe, max_ctx=MAX_CTX,
            )
            has_pos_w = any(any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums)
            if not datums or ctx_len > MAX_CTX or not has_pos_w:
                renderer_bad += 1
                raise RuntimeError(f"{row['id']} seg{s_idx}: failed TmlV0Renderer audit (ctx_len={ctx_len})")
            if _assistant_has_loop(seg_msgs):
                renderer_loops += 1
                raise RuntimeError(f"{row['id']} seg{s_idx}: loop detected in teacher segment")
            img_cnt = sum(
                1 for m in seg_msgs if isinstance(m.get("content"), list)
                for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_path"
            )
            if img_cnt > 0:
                hydrated_multimodal_segments += 1
                hydrated_image_chunks += img_cnt
            max_t = max((_assistant_text_len(tokenizer, m) for m in seg_msgs if m.get("role") == "assistant"), default=0)
            ctx_lens.append(int(ctx_len))
            turn_lens.append(int(max_t))
            teacher_rows.append({
                "id": f"{row['id']}/teacher::seg{s_idx}",
                "task_id": row["id"],
                "split": "train",
                "track": row["track"],
                "subtrack": row.get("subtrack"),
                "operator": row["operator"],
                "engine_family": row["engine_family"],
                "env_type": row["env_type"],
                "lineage": row["lineage"],
                "language": row["language"],
                "oss_language": row.get("oss_language"),
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
                "provenance": row["provenance"],
                "handover_segment": s_idx,
                "handover_total_segments": len(segs),
                "passed": True,
                "score": round(gr["score"], 5),
                "loops": 0,
                "context_tokens": int(ctx_len),
                "max_assistant_turn_tokens": int(max_t),
                "multimodal_image_parts": img_cnt,
                "telemetry": gr["telemetry"],
                "messages": seg_msgs,
            })

    train_rows = [it["row"] for it in verified_train]
    dev_rows = [it["row"] for it in verified_dev]

    print("[5/6] Running 4-axis global zero-leakage audit & 0-BUG-comment audit...", flush=True)
    leak_audit = audit_global_zero_leakage(train_rows, dev_rows, teacher_rows, global_index=global_index)
    bug_audit = audit_zero_bug_comments(train_rows, dev_rows, teacher_rows, out_dir)
    if not leak_audit["passed"]:
        raise RuntimeError(f"4-axis zero-leakage audit FAILED: {json.dumps(leak_audit, indent=2)}")
    if not bug_audit["passed"]:
        raise RuntimeError(f"0-BUG-comment audit FAILED: {json.dumps(bug_audit, indent=2)}")

    # Prune unreferenced tarballs & clean _tmp / repo-artifacts
    referenced_tars: set[str] = set()
    for r in [*train_rows, *dev_rows]:
        v = r.get("verifier") or {}
        for tk in ("workspace_tar_gz", "target_starter_tar_gz"):
            if isinstance(v.get(tk), str):
                referenced_tars.add(Path(v[tk]).name)
    store_dir = out_dir / "artifact_store"
    if store_dir.is_dir():
        for p in store_dir.glob("*.tar.gz"):
            if p.name not in referenced_tars:
                p.unlink(missing_ok=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    shutil.rmtree(repo_store, ignore_errors=True)

    print("[6/6] Writing train.jsonl, dev.jsonl, teacher.jsonl, and report.json...", flush=True)
    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    all_rows = [*train_rows, *dev_rows]
    rust_rows = [r for r in all_rows if r.get("language") == "rust" and isinstance(r.get("rust_compile_stats"), dict)]
    rust_compile_times = [
        float(r["rust_compile_stats"].get("driver_compile_s") or r["rust_compile_stats"].get("standalone_compile_s") or 0.0)
        for r in rust_rows
    ]
    rust_elf_bytes = [
        int(r["rust_compile_stats"].get("driver_binary_bytes") or r["rust_compile_stats"].get("standalone_binary_bytes") or 0)
        for r in rust_rows
    ]
    rust_native_summary = {
        "rust_tasks_total": len(rust_rows),
        "compile_s_min": round(min(rust_compile_times), 4) if rust_compile_times else 0.0,
        "compile_s_median": round(statistics.median(rust_compile_times), 4) if rust_compile_times else 0.0,
        "compile_s_max": round(max(rust_compile_times), 4) if rust_compile_times else 0.0,
        "static_elf_kib_min": round(min(rust_elf_bytes) / 1024.0, 1) if rust_elf_bytes else 0.0,
        "static_elf_kib_median": round(statistics.median(rust_elf_bytes) / 1024.0, 1) if rust_elf_bytes else 0.0,
        "static_elf_kib_max": round(max(rust_elf_bytes) / 1024.0, 1) if rust_elf_bytes else 0.0,
    }

    track_summary = {}
    for trk in sorted({r["track"] for r in all_rows}):
        tr_c = sum(1 for r in train_rows if r["track"] == trk)
        dv_c = sum(1 for r in dev_rows if r["track"] == trk)
        sub_c = dict(Counter(r.get("subtrack") for r in all_rows if r["track"] == trk))
        rews = reward_by_track[trk]
        track_summary[trk] = {
            "train": tr_c,
            "dev": dv_c,
            "total": tr_c + dv_c,
            "by_subtrack": sub_c,
            "reward_min": min(rews) if rews else 0.0,
            "reward_median": round(statistics.median(rews), 4) if rews else 0.0,
            "reward_max": max(rews) if rews else 0.0,
        }

    report = {
        "suite": "stage8a-numerical-engine1-w3",
        "lineage": LINEAGE,
        "counts": {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "total_tasks": len(all_rows),
            "teacher_segments": len(teacher_rows),
            "unique_oss_repos": len({normalize_repo_url(r["oss_repo"]) for r in all_rows}),
            "min_upstream_source_files": min((int(r.get("upstream_source_files", 0)) for r in all_rows), default=0),
            "by_track": track_summary,
            "by_env_type": dict(Counter(r["env_type"] for r in all_rows)),
            "by_verifier_kind": dict(Counter((r.get("verifier") or {}).get("kind") for r in all_rows)),
            "by_language": dict(Counter(r["language"] for r in all_rows)),
            "by_oss_language": dict(Counter(r.get("oss_language") or "unknown" for r in all_rows)),
        },
        "rust_native_compile_stats": rust_native_summary,
        "live_verification": {
            "gold_passed": len(all_rows),
            "gold_total": len(all_rows),
            "neg_rejected": len(all_rows),
            "neg_total": len(all_rows),
            "skipped_errors_count": len(skipped_errors),
            "skipped_errors": skipped_errors,
            "per_task": live_stats,
        },
        "renderer_audit": {
            "model": MODEL_NAME,
            "renderer": renderer_name,
            "max_ctx": MAX_CTX,
            "segments_audited": len(teacher_rows),
            "bad": renderer_bad,
            "loops": renderer_loops,
            "hydrated_multimodal_segments": hydrated_multimodal_segments,
            "hydrated_image_chunks": hydrated_image_chunks,
            "max_segment_ctx_tokens": max(ctx_lens) if ctx_lens else 0,
            "median_segment_ctx_tokens": int(statistics.median(ctx_lens)) if ctx_lens else 0,
            "max_assistant_turn_tokens": max(turn_lens) if turn_lens else 0,
        },
        "zero_leakage_4axis": leak_audit,
        "bug_comment_audit": bug_audit,
        "peak_rss_mib": round(rss_mib(), 1),
        "artifacts": {
            "train.jsonl": {"rows": len(train_rows), "bytes": (out_dir / "train.jsonl").stat().st_size, "sha256": train_sha},
            "dev.jsonl": {"rows": len(dev_rows), "bytes": (out_dir / "dev.jsonl").stat().st_size, "sha256": dev_sha},
            "teacher.jsonl": {"rows": len(teacher_rows), "bytes": (out_dir / "teacher.jsonl").stat().st_size, "sha256": teacher_sha},
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== STAGE 8A WAVE 3 NUMERICAL FRONTIER CORPUS COMPLETE ===", flush=True)
    for trk, st in track_summary.items():
        print(
            f"  {trk:40s}: {st['train']:2d} train / {st['dev']:2d} dev | "
            f"reward=[{st['reward_min']:.3f}, {st['reward_max']:.3f}] (med={st['reward_median']:.3f})",
            flush=True,
        )
    print(f"  Target languages : {report['counts']['by_language']}", flush=True)
    print(f"  OSS repo langs   : {report['counts']['by_oss_language']}", flush=True)
    print(f"  Rust static ELF  : {rust_native_summary}", flush=True)
    print(f"  Live verify      : {report['live_verification']['gold_passed']}/{report['live_verification']['gold_total']} gold PASS, {report['live_verification']['neg_rejected']}/{report['live_verification']['neg_total']} neg REJECT, errors={len(skipped_errors)}", flush=True)
    print(f"  TmlV0Renderer    : {len(teacher_rows)} segs, bad={renderer_bad}, loops={renderer_loops}, multimodal={hydrated_multimodal_segments} segs ({hydrated_image_chunks} imgs), max_ctx={report['renderer_audit']['max_segment_ctx_tokens']}", flush=True)
    print(f"  4-axis leakage   : passed={leak_audit['passed']} pools={leak_audit['pools_checked']} global={leak_audit['global_overlaps']} train_dev={leak_audit['train_dev_overlaps']}", flush=True)
    print(f"  BUG-comment audit: passed={bug_audit['passed']} matches={bug_audit['bug_comment_matches']} files={bug_audit['files_checked']}", flush=True)
    print(f"  Peak RSS         : {report['peak_rss_mib']:.1f} MiB", flush=True)
    return 0 if (len(skipped_errors) == 0 and len(all_rows) == sum(track_totals[t] for t in wanted)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
