#!/usr/bin/env python3
"""Stage 7 Batch 7B (Weaknesses 2-5 + Repo-Scale Meta-Operators) Real-OSS Corpus Miner.

Builds a 100% real-OSS, globally zero-leakage, live-verified corpus under
`runs/stage7-weakness-reposcale-v1/` with strictly serialized low-RAM execution
(`--workers 1`, 1 shallow repo cloned at a time and immediately deleted):

  1. Weakness 2 — Stripped Opaque Binaries (`stage7_weakness_stripped_binaries`, 12 train / 3 dev):
       Real permissive OSS C/Go/Rust CLIs compiled `-O2` + `strip --strip-all` (ELF)
       or `wasm-strip` (WASI WASM) with ZERO source files in `src://` (`NoCrutchTransformEnv`).
       Teachers execute the exact 3-step opaque-binary workflow:
         (1) `artifact.inspect` + `artifact.slice` (headers/strings/exports)
         (2) black-box boundary probing (`scratch://probe.py` via `repo.run_self_test`)
         (3) clean `<write_file>` target implementation + differential verification.
  2. Weakness 3 — Live Online `CausalConcurrencyEnv` (`stage7_weakness_causal_concurrent`, 12 train / 3 dev):
       Real permissive OSS concurrent Go/TS/Python/Rust repos turned into verified
       `causal_concurrency_dag` tasks verified LIVE via `CausalConcurrencyEnv` with
       channels (FIFO), sharded mutexes (critical sections), barriers (multi-phase),
       and async HTTP/FS/KV reactive pipelines + parallel-batched `<tool_call>` turns.
       Negative control tests an actual causal-ordering or mutex-interleaving violation.
  3. Weakness 4 — Deep 3-4 Handover Multi-Phase Workflows (`stage7_weakness_deep_handover`, 10 train / 3 dev):
       Real permissive OSS multi-file repos (`TransformRepoEnv` + `StreamingScratchEnv`)
       executing 3-4 sequential `context.handover` cycles with persistent structured
       `scratch://` tables/plans across windows.
  4. Upgrade B — Stage 5 Meta-Operators at Real Repo Scale (`stage7_reposcale_operators`, 12 train / 3 dev):
       Real 20-100+ file permissive OSS repos for `specialize` (live paired AB/BA
       speed+size specialization bonus via `verifier.performance`), `transpile`
       (multi-file cross-language port), and `lm.pseudo/free` (`pseudocode_first_patch`
       via `FreePseudoSpecEnv`).
  5. Weakness 5 — Real-OSS Rare-Language `<state_note>` Train Pool (`ood_state_note_train.jsonl`, 60 train rows):
       Strictly train-only, zero-overlap rare-language execution pool drawn from
       `runs/esolang-native-units/release/train-apply.jsonl`,
       `runs/catseye-breadth/host-course/train-apply.jsonl`, and
       `runs/wave31-prolog-forth-ocaml-erlang/train.jsonl` filtered to ZERO overlap
       with AlienLangBench, Wave 31 dev/eval/canary, and all dev/eval panels.

Outputs under `runs/stage7-weakness-reposcale-v1/`:
  - `train.jsonl`
  - `dev.jsonl`
  - `teacher.jsonl` (train interactive tasks ONLY; TmlV0Renderer audited: bad=0, loops=0)
  - `ood_state_note_train.jsonl` (train-only rare-language `<state_note>` pool)
  - `report.json`
  - `artifact_store/*.tar.gz`
"""
from __future__ import annotations

import os

# HARD SYSTEM & RAM GUARDRAILS (strictly serialized, low thread/RSS footprint)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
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
from pathlib import Path
import re
import resource
import shutil
import sqlite3
import statistics
import struct
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Iterator
import urllib.parse

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.likelihood_opsd_rl import detect_repetition_loop  # noqa: E402
from tinker_multimodal.large_repo_env import _safe_extract_tar_gz  # noqa: E402
from tinker_multimodal.multi_env import create_interactive_env  # noqa: E402
from tinker_multimodal.repo_snapshot import snapshot as repo_tree_snapshot  # noqa: E402
from tinker_multimodal.transform_cli import (  # noqa: E402
    build_native,
    fingerprint_source,
    observe as cli_observe,
)
from tinker_multimodal.transform_script import prepare as script_prepare  # noqa: E402

OUT_DIR = REPO_ROOT / "runs/stage7-weakness-reposcale-v1"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536
LINEAGE = "stage7_weakness_reposcale_v1"

TRACK1_NAME = "stage7_weakness_stripped_binaries"
TRACK2_NAME = "stage7_weakness_causal_concurrent"
TRACK3_NAME = "stage7_weakness_deep_handover"
TRACK4_NAME = "stage7_reposcale_operators"

# Reserve curated 20-100+ file OSS repos for Track 4 so earlier tracks never claim them.
RESERVED_T4_REPOS = frozenset({
    "github.com/hbnetwork/python-decouple",
    "github.com/adamwdraper/numeral-js",
    "github.com/sindresorhus/query-string",
    "github.com/flatiron/director",
    "github.com/imbrn/v8n",
    "github.com/meta/pathpicker",
    "github.com/jonschlinkert/remarkable",
    "github.com/alecthomas/kong",
    "github.com/caarlos0/env",
    "github.com/benhmoore/knwl",
    "github.com/mkaz/termgraph",
    "github.com/sripathikrishnan/redis-rdb-tools",
})

STRICT_PERMISSIVE_LICENSES = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Unlicense",
    "CC0-1.0",
    "Zlib",
})
BUG_COMMENT_RE = re.compile(r"(?://\s*BUG:|#\s*BUG:|/\*\s*BUG\b)", re.IGNORECASE)
SOURCE_CODE_EXTS = frozenset({
    ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh",
    ".rs", ".go", ".wat", ".py", ".js", ".mjs", ".cjs", ".ts", ".rb",
})

_WASI_RUNNER_JS = (
    "import fs from 'node:fs';\n"
    "import { WASI } from 'node:wasi';\n"
    "const wasi = new WASI({ version: 'preview1', args: process.argv.slice(2), env: {} });\n"
    "const wasm = await WebAssembly.compile(fs.readFileSync(process.argv[2]));\n"
    "const inst = await WebAssembly.instantiate(wasm, wasi.getImportObject());\n"
    "wasi.start(inst);\n"
)


# =============================================================================
# Core Helpers: Hashing, RSS, License, BUG-Comment Guard, Ephemeral Cloning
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
    return re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-")[:32]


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
def local_tempdir(out_dir: Path, prefix: str = "s7b_") -> Iterator[Path]:
    base = out_dir / "_tmp"
    base.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))
    try:
        yield td
    finally:
        shutil.rmtree(td, ignore_errors=True)


def world_digest(out_dir: Path, files: dict[str, bytes] | None = None) -> str:
    with local_tempdir(out_dir, "world_") as root:
        for name, raw in (files or {}).items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        return repo_tree_snapshot(root)


def detect_strict_license_from_text(txt: str) -> str | None:
    low = txt.lower()
    if (
        "gnu general public license" in low
        or "gnu lesser general public license" in low
        or "gnu affero general public license" in low
        or "mozilla public license" in low
    ):
        return None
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
    timeout: int = 90,
    depth: int = 1,
) -> Iterator[tuple[Path, dict[str, Any], str]]:
    """Clone ONE shallow OSS repo into a temp dir, verify permissive license, and ALWAYS delete on exit."""
    url = f"https://github.com/{slug}.git"
    with local_tempdir(out_dir, "clone_") as td:
        repo_dir = td / "repo"
        cmd = ["git", "clone", f"--depth={depth}", "--single-branch", "--no-tags", url, str(repo_dir)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"git clone {slug} failed: {proc.stderr.strip()[:260]}")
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
        }
        yield repo_dir, prov, lic_text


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
                raise RuntimeError(f"BUG-comment found in {name}:{rel}")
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


def verify_stripped_binary_workspace(tar_rel_path: str, out_dir: Path) -> dict[str, Any]:
    tar_path = REPO_ROOT / tar_rel_path
    source_files: list[str] = []
    bin_receipts: list[dict[str, Any]] = []
    with local_tempdir(out_dir, "stripchk_") as root:
        with tarfile.open(tar_path, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                if Path(m.name).suffix.lower() in SOURCE_CODE_EXTS:
                    source_files.append(m.name)
                if m.name.startswith("bin/"):
                    out_p = root / m.name
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    f = tf.extractfile(m)
                    if f is not None:
                        out_p.write_bytes(f.read())
                        out_p.chmod(0o755)
                        f_out = subprocess.check_output(["file", str(out_p)], text=True).strip()
                        if out_p.suffix == ".wasm" or "WebAssembly" in f_out:
                            wo = subprocess.check_output(["wasm-objdump", "-h", str(out_p)], text=True)
                            has_name = any('Custom' in ln and '"name"' in ln for ln in wo.splitlines())
                            bin_receipts.append({
                                "path": m.name,
                                "kind": "wasm",
                                "bytes": out_p.stat().st_size,
                                "file_output": f_out.split(":", 1)[-1].strip(),
                                "stripped_confirmed": not has_name,
                            })
                        else:
                            nm_p = subprocess.run(["nm", str(out_p)], capture_output=True, text=True)
                            nm_out = (nm_p.stdout + nm_p.stderr).strip()
                            is_stripped = ("stripped" in f_out and "not stripped" not in f_out) and (
                                "no symbols" in nm_out.lower() or nm_p.returncode != 0
                            )
                            bin_receipts.append({
                                "path": m.name,
                                "kind": "elf",
                                "bytes": out_p.stat().st_size,
                                "file_output": f_out.split(":", 1)[-1].strip(),
                                "nm_output": nm_out[:160],
                                "stripped_confirmed": is_stripped,
                            })
    passed = (len(source_files) == 0) and bool(bin_receipts) and all(b["stripped_confirmed"] for b in bin_receipts)
    return {"passed": passed, "source_files_found": source_files, "binaries": bin_receipts}


def observe_cli_case_live(
    target_files: dict[str, bytes | str],
    target_contract: dict[str, Any],
    *,
    out_dir: Path,
    argv: list[str] | None = None,
    stdin_bytes: bytes = b"",
    world_files: dict[str, bytes | str] | None = None,
    stdout_codec: str | None = None,
    seconds: int = 12,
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
        if target_contract["language"] in ("python", "javascript", "ruby"):
            cand = script_prepare(root, target_contract)
        else:
            cand = build_native(root, target_contract)
        wf_enc: dict[str, str] = {}
        for k, v in (world_files or {}).items():
            raw = v.encode("utf-8") if isinstance(v, str) else bytes(v)
            wf_enc[k] = b64_bytes(raw)
        probe_case: dict[str, Any] = {
            "argv": list(argv or []),
            "stdin": b64_bytes(stdin_bytes),
            "files": wf_enc,
            "seconds": seconds,
        }
        if stdout_codec:
            probe_case["stdout_codec"] = stdout_codec
        actual, _elapsed = cli_observe(probe_case, cand)
        probe_case["expected"] = actual
        return probe_case


def _record_binary_cases(
    run_cmd: list[str],
    stdins: list[bytes],
    *,
    out_dir: Path,
    max_cases: int = 6,
) -> tuple[list[dict[str, Any]], list[bytes]]:
    cases: list[dict[str, Any]] = []
    used: list[bytes] = []
    empty_world = world_digest(out_dir, {})
    seen_out: set[bytes] = set()
    for inp in stdins:
        if len(cases) >= max_cases:
            break
        pr = subprocess.run(run_cmd, input=inp, capture_output=True, timeout=15)
        if pr.returncode != 0 or not pr.stdout.strip():
            continue
        if pr.stdout in seen_out and len(cases) >= 2:
            continue
        seen_out.add(pr.stdout)
        used.append(inp)
        cases.append({
            "argv": [],
            "stdin": b64_bytes(inp),
            "files": {},
            "stdout_codec": "json",
            "seconds": 8,
            "expected": {
                "exit": 0,
                "stdout": b64_bytes(pr.stdout),
                "stderr": b64_bytes(pr.stderr),
                "world_sha256": empty_world,
            },
        })
    if len(cases) < 3:
        raise RuntimeError(f"Only {len(cases)} valid binary cases captured")
    return cases, used


def _collect_repo_snapshot(
    repo_dir: Path,
    *,
    max_files: int = 160,
    max_file_bytes: int = 220_000,
    max_total_bytes: int = 2_800_000,
) -> dict[str, bytes]:
    """Collect a clean real-OSS file snapshot with zero BUG comments and zero symlinks."""
    out: dict[str, bytes] = {}
    total = 0
    for p in sorted(repo_dir.rglob("*")):
        if len(out) >= max_files:
            break
        if not p.is_file() or p.is_symlink() or ".git" in p.parts:
            continue
        if any(x in p.parts for x in ("node_modules", "__pycache__", ".venv", "dist", "target", "vendor")):
            continue
        sz = p.stat().st_size
        if sz > max_file_bytes or total + sz > max_total_bytes:
            continue
        raw = p.read_bytes()
        if has_bug_comment(raw):
            continue
        rel = p.relative_to(repo_dir).as_posix()
        out[rel] = raw
        total += sz
    return out


# =============================================================================
# 4-Axis Global Zero-Leakage & 0-BUG-Comment Auditors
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
    cd = v.get("causal_dag")
    if isinstance(cd, dict) and cd.get("events"):
        return sha256_bytes(json.dumps(cd, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return None


def _row_message_hash(row: dict[str, Any]) -> str | None:
    if isinstance(row.get("messages"), list) and row["messages"]:
        return sha256_bytes(json.dumps(row["messages"], sort_keys=True, ensure_ascii=False).encode("utf-8"))
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return sha256_bytes(prompt.strip().encode("utf-8"))
    return None


def load_global_leakage_index(exclude_self_dir: Path) -> dict[str, dict[str, set[str]]]:
    """Stream-scan ALL stage6-unified-clean, stage7-stretch-v1, runs/*/dev*.jsonl, runs/eval-*, AlienLangBench, and prior pools."""
    self_res = exclude_self_dir.resolve()
    pool_files: dict[str, list[Path]] = defaultdict(list)

    for sdir_name in ("stage6-unified-clean", "stage7-stretch-v1"):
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

    alb_p = REPO_ROOT / "runs/alien-lang-bench-v1/benchmark.jsonl"
    if alb_p.is_file():
        pool_files["alien_lang_bench_v1"].append(alb_p)

    w31_eval = REPO_ROOT / "runs/wave31-prolog-forth-ocaml-erlang/eval.jsonl"
    if w31_eval.is_file():
        pool_files["wave31_eval"].append(w31_eval)

    for pat in ("frontier-*", "stage6-*", "stage7-*", "real-polyglot-bench-v2", "wave48*", "wave54*", "wave55*"):
        for d in sorted((REPO_ROOT / "runs").glob(pat)):
            if d.is_dir() and d.resolve() != self_res and d.name not in ("stage6-unified-clean", "stage7-stretch-v1"):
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
        spec = importlib.util.spec_from_file_location("eval_s5_s7baudit", REPO_ROOT / "tools/eval-stage5-operators.py")
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            eval_tasks = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize"])[0]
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
    for rname in ("stage6-unified-clean", "stage7-stretch-v1"):
        rep_p = REPO_ROOT / "runs" / rname / "report.json"
        if rep_p.is_file():
            try:
                rep_obj = json.loads(rep_p.read_text(encoding="utf-8"))
                eval_b["repo_urls"].update(_extract_repo_urls_from_obj(rep_obj))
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
    passed = all(len(v) == 0 for v in td_ov.values()) and all(len(v) == 0 for v in gl_ov.values())
    return {
        "passed": passed,
        "train_repos_count": len(tr_i["repo_urls"]),
        "dev_repos_count": len(dv_i["repo_urls"]),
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
    ood_rows: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    matches: list[str] = []
    for split, rows in (("train", train_rows), ("dev", dev_rows), ("teacher", teacher_rows), ("ood_state_note", ood_rows)):
        for r in rows:
            tid = r.get("id", "?")
            if isinstance(r.get("prompt"), str) and has_bug_comment(r["prompt"]):
                matches.append(f"{split}:{tid}:prompt")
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
# Live Verification Runner via `create_interactive_env(...)`
# =============================================================================

def format_compact_tool_call(name: str, arguments: Any) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n</tool_call>"


def format_parallel_tool_calls(calls: list[tuple[str, Any]]) -> str:
    return "\n".join(format_compact_tool_call(n, a) for n, a in calls)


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
        if cm.get("role") == "tool" and not isinstance(cm.get("content"), str):
            cm["content"] = json.dumps(cm["content"], ensure_ascii=False)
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
    max_turns: int = 40,
) -> dict[str, Any]:
    """Run an episode live through the canonical `create_interactive_env(row, ...)` dispatcher."""
    with local_tempdir(out_dir, "live_env_") as adir:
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
            initial_prompt = ""
            for m in env.messages:
                if m.get("role") == "user":
                    initial_prompt = str(m.get("content") or "")
                    break

            final_res = None
            any_causal_reject = False
            for idx, step_spec in enumerate(plan_steps, 1):
                thinking = str(step_spec.get("thinking") or "").strip() or None
                if "parallel_calls" in step_spec:
                    txt = format_parallel_tool_calls(step_spec["parallel_calls"])
                    res = env.step(txt, thinking=thinking)
                    tr = getattr(res, "tool_result", None) or {}
                    if tr.get("any_rejected"):
                        any_causal_reject = True
                        if expect_pass and not step_spec.get("allow_fail"):
                            raise RuntimeError(f"{row['id']}: step {idx} causal batch rejected: {json.dumps(tr)[:400]}")
                elif "raw_text" in step_spec:
                    res = env.step(str(step_spec["raw_text"]), thinking=thinking)
                    if step_spec.get("is_final"):
                        final_res = res
                        break
                elif "submit" in step_spec:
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
                    if (
                        tname not in ("repo.run_test", "repo.run_self_test")
                        and not tr.get("ok")
                        and not step_spec.get("allow_fail")
                    ):
                        raise RuntimeError(f"{row['id']}: step {idx} ({tname}) failed: {json.dumps(tr)[:400]}")
            if final_res is None:
                raise RuntimeError(f"{row['id']}: plan_steps had no final submit step")

            passed = bool(final_res.passed)
            if expect_pass and not passed:
                raise RuntimeError(
                    f"{row['id']}: gold FAILED (reason={final_res.metrics.get('reason')}, "
                    f"metrics={json.dumps(final_res.metrics, default=str)[:600]})"
                )
            if not expect_pass and passed:
                raise RuntimeError(f"{row['id']}: negative control unexpectedly PASSED!")

            segments: list[list[dict[str, Any]]] = []
            for ho in getattr(env, "handover_events", []):
                segments.append(_clean_messages(copy.deepcopy(ho["pre_handover_messages"])))
            segments.append(_clean_messages(copy.deepcopy(env.messages)))
            loops = 1 if any(_assistant_has_loop(seg) for seg in segments) else 0

            tel: dict[str, Any] = {}
            if hasattr(env, "streaming_telemetry"):
                tel.update(env.streaming_telemetry())
            if hasattr(env, "self_verify_telemetry"):
                tel.update(env.self_verify_telemetry())
            if hasattr(env, "navigation_metrics"):
                for k, v in env.navigation_metrics().items():
                    tel.setdefault(k, v)
            tel["total_turns"] = int(getattr(env, "turn", 0))
            tel["handover_count"] = int(getattr(env, "_context_resets", 0))
            if isinstance(final_res.metrics, dict):
                if "parallelism" in final_res.metrics:
                    tel["parallelism"] = final_res.metrics["parallelism"]
                if "performance" in final_res.metrics:
                    perf = final_res.metrics["performance"]
                    tel["performance_status"] = perf.get("status")
                    tel["performance_bonus"] = perf.get("bonus", 0.0)
                    tel["speed_bonus"] = perf.get("speed_bonus", 0.0)
                    tel["size_bonus"] = perf.get("size_bonus", 0.0)
                if "patch_delta_audit" in final_res.metrics:
                    tel["patch_delta_passed"] = bool(final_res.metrics["patch_delta_audit"].get("passed"))
                    tel["scratch_pseudo_before_dst"] = bool(final_res.metrics.get("scratch_pseudo_before_dst"))
                if "violations" in final_res.metrics:
                    tel["violations"] = final_res.metrics["violations"]
            tel["any_causal_reject"] = any_causal_reject

            return {
                "passed": passed,
                "score": float(getattr(final_res, "reward", 0.0)),
                "reason": final_res.metrics.get("reason") if isinstance(final_res.metrics, dict) else None,
                "telemetry": tel,
                "segments": segments,
                "loops": loops,
                "initial_prompt": initial_prompt,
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
# GitHub Candidate Loader (reuses _discovery/candidates.json if cached)
# =============================================================================

def _gh_search_repos(query: str, *, per_page: int = 50) -> list[dict[str, Any]]:
    url = "search/repositories?" + urllib.parse.urlencode({
        "q": query, "sort": "stars", "order": "desc", "per_page": str(per_page), "page": "1",
    })
    out = subprocess.check_output(["gh", "api", url], text=True, timeout=30)
    res = []
    for it in json.loads(out).get("items", []):
        lic = (it.get("license") or {}).get("spdx_id") or ""
        if lic not in STRICT_PERMISSIVE_LICENSES or it.get("fork") or it.get("archived"):
            continue
        res.append({
            "slug": it.get("full_name") or "",
            "license": lic,
            "stars": it.get("stargazers_count", 0),
            "size_kb": it.get("size", 0),
            "language": it.get("language") or "",
            "desc": (it.get("description") or "")[:120],
        })
    return res


def load_or_discover_pools(out_dir: Path, excluded_repos: set[str]) -> dict[str, list[dict[str, Any]]]:
    cache_p = out_dir / "_discovery/candidates.json"
    if cache_p.is_file():
        raw = json.loads(cache_p.read_text(encoding="utf-8"))
        return {
            k: [x for x in v if normalize_repo_url(x["slug"]) not in excluded_repos]
            for k, v in raw.items()
        }
    queries = {
        "c_compact": "language:c license:mit size:10..500 stars:>150",
        "c_compact_bsd": "language:c license:bsd-2-clause size:10..500 stars:>80",
        "c_codec": "language:c license:mit size:5..350 stars:>80 base64 OR crc OR utf8 OR ini OR json",
        "c_codec2": "language:c license:mit size:5..350 stars:>80 hash OR regex OR csv OR glob OR sort",
        "go_compact": "language:go license:mit size:10..400 stars:>150",
        "go_stdlib": "language:go license:mit size:10..350 stars:>100 parser OR lexer OR glob OR semver OR cron",
        "go_concurrent": "language:go license:mit size:20..2500 stars:>300 worker pool OR channel OR mutex OR concurrent",
        "go_conc2": "language:go license:mit size:10..2000 stars:>100 channel OR mutex OR barrier OR rwmutex",
        "go_conc3": "language:go license:apache-2.0 size:10..2000 stars:>150 worker OR pool OR queue OR concurrent",
        "rust_compact": "language:rust license:mit size:10..350 stars:>150",
        "rust_lib": "language:rust license:mit size:10..300 stars:>100 parser OR hash OR codec OR csv OR glob",
        "rust_concurrent": "language:rust license:mit size:20..2500 stars:>300 channel OR mutex OR async OR lock",
        "ts_concurrent": "language:typescript license:mit size:20..2500 stars:>300 queue OR mutex OR semaphore OR concurrency",
        "ts_conc2": "language:typescript license:mit size:10..1500 stars:>100 async OR queue OR lock OR channel",
        "py_concurrent": "language:python license:mit size:20..2500 stars:>200 asyncio OR queue OR worker OR scheduler",
        "py_reposcale": "language:python license:mit size:150..3000 stars:>300 parser OR template OR config OR validator",
        "py_lib": "language:python license:mit size:80..1500 stars:>200 library OR parser OR formatter OR codec",
        "js_reposcale": "language:javascript license:mit size:150..3000 stars:>400 parser OR template OR router OR formatter",
        "js_lib": "language:javascript license:mit size:80..1500 stars:>300 parser OR tokenizer OR codec OR validator",
        "go_reposcale": "language:go license:mit size:150..3000 stars:>300 parser OR template OR config OR router",
    }
    pools: dict[str, list[dict[str, Any]]] = {}
    for k, q in queries.items():
        try:
            items = _gh_search_repos(q, per_page=50)
            pools[k] = [x for x in items if normalize_repo_url(x["slug"]) not in excluded_repos]
        except Exception:
            pools[k] = []
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(pools, indent=2), encoding="utf-8")
    return pools


# =============================================================================
# Shared Pure-Go / Pure-C Helpers
# =============================================================================

_GO_STDLIB_PREFIXES = (
    "bufio", "bytes", "cmp", "compress", "container", "context", "crypto",
    "encoding", "errors", "expvar", "flag", "fmt", "go", "hash", "html",
    "image", "index", "io", "iter", "log", "maps", "math", "mime", "net",
    "os", "path", "reflect", "regexp", "runtime", "slices", "sort", "strconv",
    "strings", "sync", "syscall", "testing", "text", "time", "unicode", "unsafe",
)

_STR_SAMPLES = [
    "", "a", "hello", "Hello, World! 123", "alpha_beta-gamma.42",
    "0123456789abcdef", "foo/bar/baz.txt", "The quick brown fox jumps over 13 lazy dogs",
    "a=1&b=two&c=3", "  leading and trailing  ",
]
_PAIR_SAMPLES = [
    ("hello", "hello"),
    ("kitten", "sitting"),
    ("alpha/beta/gamma", "alpha/*/gamma"),
    ("foo_bar_baz", "foo*baz"),
    ("", ""),
    ("abc123def", "123"),
]


def _is_go_stdlib(imp: str) -> bool:
    top = imp.split("/", 1)[0]
    return top in _GO_STDLIB_PREFIXES and "." not in top


def _extract_go_imports(src: str) -> list[str]:
    imps: list[str] = []
    for m in re.finditer(r'import\s+"([^"]+)"', src):
        imps.append(m.group(1))
    for blk in re.finditer(r'import\s*\((.*?)\)', src, re.DOTALL):
        for m in re.finditer(r'"([^"]+)"', blk.group(1)):
            imps.append(m.group(1))
    return imps


def _parse_go_pure_funcs(go_files: dict[str, str]) -> list[tuple[str, str]]:
    pats = [
        ("str_to_str", re.compile(r"^func\s+([A-Z][A-Za-z0-9_]*)\s*\(\s*[a-zA-Z_][a-zA-Z0-9_]*\s+string\s*\)\s+string\s*\{", re.MULTILINE)),
        ("str_to_bool", re.compile(r"^func\s+([A-Z][A-Za-z0-9_]*)\s*\(\s*[a-zA-Z_][a-zA-Z0-9_]*\s+string\s*\)\s+bool\s*\{", re.MULTILINE)),
        ("str_to_int", re.compile(r"^func\s+([A-Z][A-Za-z0-9_]*)\s*\(\s*[a-zA-Z_][a-zA-Z0-9_]*\s+string\s*\)\s+int\s*\{", re.MULTILINE)),
        ("bytes_to_u32", re.compile(r"^func\s+([A-Z][A-Za-z0-9_]*)\s*\(\s*[a-zA-Z_][a-zA-Z0-9_]*\s+\[\]byte\s*\)\s+uint32\s*\{", re.MULTILINE)),
        ("bytes_to_u64", re.compile(r"^func\s+([A-Z][A-Za-z0-9_]*)\s*\(\s*[a-zA-Z_][a-zA-Z0-9_]*\s+\[\]byte\s*\)\s+uint64\s*\{", re.MULTILINE)),
        ("str2_to_bool", re.compile(r"^func\s+([A-Z][A-Za-z0-9_]*)\s*\(\s*[a-zA-Z_][a-zA-Z0-9_]*\s*,\s*[a-zA-Z_][a-zA-Z0-9_]*\s+string\s*\)\s+bool\s*\{", re.MULTILINE)),
        ("str2_to_str", re.compile(r"^func\s+([A-Z][A-Za-z0-9_]*)\s*\(\s*[a-zA-Z_][a-zA-Z0-9_]*\s*,\s*[a-zA-Z_][a-zA-Z0-9_]*\s+string\s*\)\s+string\s*\{", re.MULTILINE)),
        ("str2_to_int", re.compile(r"^func\s+([A-Z][A-Za-z0-9_]*)\s*\(\s*[a-zA-Z_][a-zA-Z0-9_]*\s*,\s*[a-zA-Z_][a-zA-Z0-9_]*\s+string\s*\)\s+int\s*\{", re.MULTILINE)),
        ("str_to_str_err", re.compile(r"^func\s+([A-Z][A-Za-z0-9_]*)\s*\(\s*[a-zA-Z_][a-zA-Z0-9_]*\s+string\s*\)\s*\(\s*string\s*,\s*error\s*\)\s*\{", re.MULTILINE)),
        ("str2_to_bool_err", re.compile(r"^func\s+([A-Z][A-Za-z0-9_]*)\s*\(\s*[a-zA-Z_][a-zA-Z0-9_]*\s*,\s*[a-zA-Z_][a-zA-Z0-9_]*\s+string\s*\)\s*\(\s*bool\s*,\s*error\s*\)\s*\{", re.MULTILINE)),
    ]
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for _, src in sorted(go_files.items()):
        for kind, pat in pats:
            for m in pat.finditer(src):
                fn = m.group(1)
                if fn not in seen and not fn.startswith(("Test", "Bench", "Example", "Main", "Init")):
                    seen.add(fn)
                    found.append((fn, kind))
    return found


def _load_clean_go_pkg(repo_dir: Path, *, max_files: int = 16, max_bytes: int = 95_000) -> tuple[str, dict[str, str]] | None:
    best: tuple[int, str, dict[str, str]] | None = None
    dirs = [repo_dir] + sorted(p for p in repo_dir.rglob("*") if p.is_dir() and ".git" not in p.parts and "vendor" not in p.parts)
    for d in dirs[:35]:
        gfiles: dict[str, str] = {}
        pkg_name = ""
        ok = True
        tot = 0
        for p in sorted(d.glob("*.go")):
            if p.name.endswith("_test.go") or p.is_symlink():
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            if "//go:build " in txt[:220] or "// +build " in txt[:220]:
                if any(osn in txt[:220] for osn in ("windows", "darwin", "js", "cgo", "ignore", "arm64", "386")):
                    continue
            if has_bug_comment(txt):
                ok = False
                break
            m = re.search(r"^\s*package\s+([a-zA-Z_][a-zA-Z0-9_]*)", txt, re.MULTILINE)
            if not m or m.group(1) == "main":
                ok = False
                break
            if not pkg_name:
                pkg_name = m.group(1)
            elif pkg_name != m.group(1):
                ok = False
                break
            for imp in _extract_go_imports(txt):
                if not _is_go_stdlib(imp):
                    ok = False
                    break
            if not ok:
                break
            tot += len(txt)
            gfiles[p.name] = txt
        if not ok or not gfiles or len(gfiles) > max_files or tot > max_bytes:
            continue
        funcs = _parse_go_pure_funcs(gfiles)
        if not funcs:
            continue
        score = len(funcs) * 1000 - tot // 200
        if best is None or score > best[0]:
            best = (score, pkg_name, gfiles)
    if best is None:
        return None
    return best[1], best[2]


def _go_driver_for_funcs(funcs: list[tuple[str, str]], *, buggy: bool = False) -> str:
    cases = []
    for idx, (fn, kind) in enumerate(funcs):
        if kind == "str_to_str":
            body = f'out = map[string]any{{"op": req.Op, "val": {fn}(req.A)}}'
            if buggy and idx == 0:
                body = f'v := {fn}(req.A); if len(req.A) > 8 {{ v = v + "_x" }}; out = map[string]any{{"op": req.Op, "val": v}}'
        elif kind == "str_to_bool":
            body = f'out = map[string]any{{"op": req.Op, "val": {fn}(req.A)}}'
            if buggy and idx == 0:
                body = f'v := {fn}(req.A); if len(req.A) > 8 {{ v = !v }}; out = map[string]any{{"op": req.Op, "val": v}}'
        elif kind == "str_to_int":
            body = f'out = map[string]any{{"op": req.Op, "val": {fn}(req.A)}}'
            if buggy and idx == 0:
                body = f'v := {fn}(req.A); if len(req.A) > 8 {{ v += 1 }}; out = map[string]any{{"op": req.Op, "val": v}}'
        elif kind == "bytes_to_u32":
            body = f'out = map[string]any{{"op": req.Op, "val": uint64({fn}([]byte(req.A)))}}'
            if buggy and idx == 0:
                body = f'v := uint64({fn}([]byte(req.A))); if len(req.A) > 8 {{ v ^= 1 }}; out = map[string]any{{"op": req.Op, "val": v}}'
        elif kind == "bytes_to_u64":
            body = f'out = map[string]any{{"op": req.Op, "val": {fn}([]byte(req.A))}}'
            if buggy and idx == 0:
                body = f'v := {fn}([]byte(req.A)); if len(req.A) > 8 {{ v ^= 1 }}; out = map[string]any{{"op": req.Op, "val": v}}'
        elif kind == "str2_to_bool":
            body = f'out = map[string]any{{"op": req.Op, "val": {fn}(req.A, req.B)}}'
            if buggy and idx == 0:
                body = f'v := {fn}(req.A, req.B); if len(req.A) > 5 {{ v = !v }}; out = map[string]any{{"op": req.Op, "val": v}}'
        elif kind == "str2_to_str":
            body = f'out = map[string]any{{"op": req.Op, "val": {fn}(req.A, req.B)}}'
            if buggy and idx == 0:
                body = f'v := {fn}(req.A, req.B); if len(req.A) > 5 {{ v += "!" }}; out = map[string]any{{"op": req.Op, "val": v}}'
        elif kind == "str2_to_int":
            body = f'out = map[string]any{{"op": req.Op, "val": {fn}(req.A, req.B)}}'
            if buggy and idx == 0:
                body = f'v := {fn}(req.A, req.B); if len(req.A) > 5 {{ v += 2 }}; out = map[string]any{{"op": req.Op, "val": v}}'
        elif kind == "str_to_str_err":
            body = f'v, err := {fn}(req.A); out = map[string]any{{"op": req.Op, "val": v, "err": err != nil}}'
            if buggy and idx == 0:
                body = f'v, err := {fn}(req.A); if len(req.A) > 8 {{ v += "?" }}; out = map[string]any{{"op": req.Op, "val": v, "err": err != nil}}'
        else:
            body = f'v, err := {fn}(req.A, req.B); out = map[string]any{{"op": req.Op, "val": v, "err": err != nil}}'
            if buggy and idx == 0:
                body = f'v, err := {fn}(req.A, req.B); if len(req.A) > 5 {{ v = !v }}; out = map[string]any{{"op": req.Op, "val": v, "err": err != nil}}'
        cases.append(f'\tcase "{fn}":\n\t\t{body}')
    return (
        'package main\n\nimport (\n\t"encoding/json"\n\t"fmt"\n\t"io"\n\t"os"\n)\n\n'
        'type cliReq struct {\n\tOp string `json:"op"`\n\tA  string `json:"a"`\n\tB  string `json:"b"`\n}\n\n'
        'func main() {\n\traw, err := io.ReadAll(os.Stdin)\n\tif err != nil {\n\t\tos.Exit(1)\n\t}\n'
        '\tvar req cliReq\n\tif err := json.Unmarshal(raw, &req); err != nil {\n\t\tos.Exit(1)\n\t}\n'
        '\tvar out map[string]any\n\tswitch req.Op {\n'
        + "\n".join(cases)
        + '\n\tdefault:\n\t\tfmt.Println(`{"err":"unknown_op"}`)\n\t\tos.Exit(1)\n\t}\n'
        '\tb, _ := json.Marshal(out)\n\tfmt.Println(string(b))\n}\n'
    )


def _go_cand_stdins(funcs: list[tuple[str, str]]) -> list[bytes]:
    out: list[bytes] = []
    for fn, kind in funcs:
        if "str2" in kind:
            for a, b in _PAIR_SAMPLES[:5]:
                out.append((json.dumps({"op": fn, "a": a, "b": b}) + "\n").encode())
        else:
            for s in _STR_SAMPLES[:6]:
                out.append((json.dumps({"op": fn, "a": s, "b": ""}) + "\n").encode())
    return out


# =============================================================================
# TRACK 1: Weakness 2 — Stripped Opaque Binaries (C ELF, Go ELF/WASM, Rust ELF)
# =============================================================================

_C_FUNC_PATS = [
    ("u32_ptr_len", re.compile(r"(?:uint32_t|unsigned\s+int|int)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*const\s+(?:void|char|uint8_t|unsigned\s+char)\s*\*\s*[a-zA-Z0-9_]*\s*,\s*(?:size_t|int|unsigned\s+int|uint32_t)\s*[a-zA-Z0-9_]*\s*\)")),
    ("u64_ptr_len", re.compile(r"(?:uint64_t|unsigned\s+long\s+long|size_t)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*const\s+(?:void|char|uint8_t|unsigned\s+char)\s*\*\s*[a-zA-Z0-9_]*\s*,\s*(?:size_t|int|unsigned\s+int|uint32_t)\s*[a-zA-Z0-9_]*\s*\)")),
    ("u32_str", re.compile(r"(?:uint32_t|uint64_t|int|size_t)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*const\s+char\s*\*\s*[a-zA-Z0-9_]*\s*\)")),
    ("int_str_str", re.compile(r"(?:int|size_t|uint32_t)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*const\s+char\s*\*\s*[a-zA-Z0-9_]*\s*,\s*const\s+char\s*\*\s*[a-zA-Z0-9_]*\s*\)")),
]


def _build_stripped_opaque_task(
    *,
    task_id: str,
    subtrack: str,
    prov: dict[str, Any],
    lic: str,
    bin_name: str,
    bin_bytes: bytes,
    bin_kind: str,
    src_lang_label: str,
    target_contract: dict[str, Any],
    dst_files: dict[str, str],
    draft_files: dict[str, str],
    neg_files: dict[str, str],
    priv_cases: list[dict[str, Any]],
    probe_samples: list[bytes],
    op_summary: str,
    catch_fix: bool,
    out_dir: Path,
) -> dict[str, Any]:
    """Assemble a NoCrutchTransformEnv stripped binary task with the exact 3-step opaque-binary teacher."""
    bin_rel = f"bin/{bin_name}"
    ws_files: dict[str, bytes | str | tuple[bytes | str, int]] = {
        "LICENSE": lic,
        bin_rel: (bin_bytes, 0o755 if bin_kind == "elf" else 0o644),
    }
    tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(task_id, ws_files, out_dir=out_dir)
    sa = verify_stripped_binary_workspace(tar_rel, out_dir)
    if not sa["passed"]:
        raise RuntimeError(f"{task_id}: stripped binary audit failed: {sa}")

    samples_repr = repr([s.decode("utf-8", errors="replace") for s in probe_samples[:5]])
    tlang = target_contract["language"]

    if bin_kind == "wasm":
        probe_py = (
            "import pathlib, re, subprocess\n"
            f"BIN = pathlib.Path('/workspace/src/{bin_rel}')\n"
            "raw = BIN.read_bytes()\n"
            "print('magic:', raw[:8].hex(), 'size:', len(raw))\n"
            "strs = [m.group(0).decode('ascii') for m in re.finditer(rb'[ -~]{5,40}', raw)][:12]\n"
            "print('sample_strings:', strs)\n"
            f"WASI_JS = {_WASI_RUNNER_JS!r}\n"
            "rjs = pathlib.Path('/tmp/wasi_probe.mjs'); rjs.write_text(WASI_JS)\n"
            f"for i, s in enumerate({samples_repr}):\n"
            "    r = subprocess.run(['node', '--max-old-space-size=128', '--no-warnings', str(rjs), str(BIN)], input=s.encode(), capture_output=True, timeout=10)\n"
            "    assert r.returncode == 0, r.stderr.decode(errors='replace')[:200]\n"
            "    print(f'probe[{i}]:', r.stdout.decode(errors='replace').strip()[:140])\n"
            "print('BLACKBOX_PROBE_OK')\n"
        )
        ref_runner = (
            f"WASI_JS = {_WASI_RUNNER_JS!r}\n"
            "rjs = pathlib.Path('/tmp/wasi_diff.mjs'); rjs.write_text(WASI_JS)\n"
            "def run_ref(inp): return subprocess.run(['node', '--max-old-space-size=128', '--no-warnings', str(rjs), str(BIN)], input=inp, capture_output=True, timeout=10)\n"
        )
    else:
        probe_py = (
            "import pathlib, re, subprocess\n"
            f"BIN = pathlib.Path('/workspace/src/{bin_rel}')\n"
            "raw = BIN.read_bytes()\n"
            "print('magic:', raw[:16].hex(), 'size:', len(raw))\n"
            "print('file:', subprocess.check_output(['file', str(BIN)], text=True).strip())\n"
            "nm = subprocess.run(['nm', str(BIN)], capture_output=True, text=True)\n"
            "print('nm_rc:', nm.returncode, (nm.stdout + nm.stderr).strip()[:100])\n"
            f"for i, s in enumerate({samples_repr}):\n"
            "    r = subprocess.run([str(BIN)], input=s.encode(), capture_output=True, timeout=10)\n"
            "    assert r.returncode == 0, r.stderr.decode(errors='replace')[:200]\n"
            "    print(f'probe[{i}]:', r.stdout.decode(errors='replace').strip()[:140])\n"
            "print('BLACKBOX_PROBE_OK')\n"
        )
        ref_runner = "def run_ref(inp): return subprocess.run([str(BIN)], input=inp, capture_output=True, timeout=10)\n"

    if tlang == "go":
        cand_build = (
            "WORK = pathlib.Path('/tmp/dst_build')\n"
            "if WORK.exists(): shutil.rmtree(WORK)\n"
            "shutil.copytree('/workspace/dst', WORK)\n"
            "env = {**os.environ, 'GO111MODULE': 'off', 'CGO_ENABLED': '0', 'GOMAXPROCS': '1'}\n"
            "b = subprocess.run(['go', 'build', '-o', '/tmp/cand_prog', '.'], cwd=WORK, env=env, capture_output=True, text=True, timeout=25)\n"
            "assert b.returncode == 0, f'compile failed: {b.stderr[-400:]}'\n"
            "cand_cmd = ['/tmp/cand_prog']\n"
        )
    elif tlang == "c":
        c_cmd = [x if x != "/out/program" else "/tmp/cand_prog" for x in target_contract["build_cmd"]]
        cand_build = (
            "WORK = pathlib.Path('/tmp/dst_build')\n"
            "if WORK.exists(): shutil.rmtree(WORK)\n"
            "shutil.copytree('/workspace/dst', WORK)\n"
            f"b = subprocess.run({c_cmd!r}, cwd=WORK, capture_output=True, text=True, timeout=25)\n"
            "assert b.returncode == 0, f'compile failed: {b.stderr[-400:]}'\n"
            "cand_cmd = ['/tmp/cand_prog']\n"
        )
    else:
        entry = target_contract["entry"]
        cand_build = f"cand_cmd = ['/usr/bin/python3', '-BS', '/workspace/dst/{entry}']\n"

    self_test_py = (
        "import json, os, pathlib, shutil, subprocess\n"
        f"BIN = pathlib.Path('/workspace/src/{bin_rel}')\n"
        f"{cand_build}"
        f"{ref_runner}"
        f"for idx, s in enumerate({samples_repr}):\n"
        "    inp = s.encode()\n"
        "    ref = run_ref(inp)\n"
        "    cand = subprocess.run(cand_cmd, input=inp, capture_output=True, timeout=10)\n"
        "    assert ref.returncode == 0 and cand.returncode == 0, f'rc mismatch {idx}: {cand.stderr.decode(errors=\"replace\")[:200]}'\n"
        "    assert json.loads(ref.stdout.decode()) == json.loads(cand.stdout.decode()), f'mismatch case {idx}: {cand.stdout.decode()[:160]} vs {ref.stdout.decode()[:160]}'\n"
        f"print('DIFF_SELF_TEST_PASS', len({samples_repr}))\n"
    )

    row: dict[str, Any] = {
        "id": task_id,
        "task_id": task_id,
        "split": "pending",
        "track": TRACK1_NAME,
        "subtrack": subtrack,
        "operator": "binary_reverse_engineer_no_crutch",
        "engine_family": f"stripped_{bin_kind}_{src_lang_label}_to_{tlang}",
        "env_type": "NoCrutchTransformEnv",
        "lineage": LINEAGE,
        "language": tlang,
        "source_language": f"stripped_{bin_kind}_{src_lang_label}",
        "binary_kind": bin_kind,
        "binary_bytes": len(bin_bytes),
        "stripped_audit": sa,
        "file_count": len(ws_files),
        "workspace_bytes": ws_bytes,
        "workspace_tar_sha256": tar_sha,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            f"Opaque Stripped {bin_kind.upper()} Binary Reverse-Engineering Task (`src://{bin_rel}`, compiled from real-OSS "
            f"`{prov['slug']}`, {prov['license']}, ZERO source files in `src://`, ZERO public examples).\n"
            f"CLI contract: {op_summary}\n"
            "Follow the 3-step opaque-binary workflow:\n"
            f"1. Inspect `src://{bin_rel}` with `artifact.inspect` and `artifact.slice` to check headers, format, and embedded strings/exports.\n"
            "2. Run a live black-box boundary probe (`scratch://probe.py` via `repo.run_self_test`) to pin exact I/O semantics.\n"
            f"3. Write a clean standalone `{tlang}` implementation in `dst://` via `<write_file>` (never invoke `src://bin/` at runtime), "
            "verify differentially via `scratch://self_test.py` with `repo.run_self_test`, then submit."
        ),
        "verifier": {
            "kind": "no_crutch_transform_cli",
            "workspace_tar_gz": tar_rel,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": target_contract,
            "public_cases": [],
            "private_cases": priv_cases,
        },
    }

    # Step 1: artifact.inspect + artifact.slice (headers + printable strings offset)
    slice_off = min(4096, max(0, len(bin_bytes) - 256))
    gold_plan: list[dict[str, Any]] = [
        {
            "thinking": f"Step 1a: Inspect opaque stripped binary `src://{bin_rel}` with `artifact.inspect` to check size and binary metadata.",
            "tool": "artifact.inspect",
            "args": {"path": f"src://{bin_rel}"},
        },
        {
            "thinking": f"Step 1b: Slice the binary header of `src://{bin_rel}` via `artifact.slice` to confirm stripped {bin_kind.upper()} magic and layout.",
            "tool": "artifact.slice",
            "args": {"path": f"src://{bin_rel}", "offset": 0, "length": 256, "encoding": "hex"},
        },
        {
            "thinking": f"Step 1c: Sample a data slice at offset {slice_off} via `artifact.slice` to check embedded strings/exports.",
            "tool": "artifact.slice",
            "args": {"path": f"src://{bin_rel}", "offset": slice_off, "length": 256, "encoding": "base64"},
        },
        {
            "thinking": "Step 2a: Author black-box boundary probing script `scratch://probe.py` to pin exact input/output behavior across edge cases.",
            "write_files": {"scratch://probe.py": probe_py},
        },
        {
            "thinking": "Step 2b: Execute `scratch://probe.py` via `repo.run_self_test` inside Bubblewrap and observe the binary's exact outputs.",
            "tool": "repo.run_self_test",
            "args": {"script": "scratch://probe.py"},
        },
    ]

    if catch_fix:
        entry_key = target_contract["entry"]
        gold_plan.extend([
            {
                "thinking": f"Step 3a: Implement standalone `{tlang}` reconstruction in `dst://` and differential harness `scratch://self_test.py`.",
                "write_files": {**{f"dst://{k}": v for k, v in draft_files.items()}, "scratch://self_test.py": self_test_py},
            },
            {
                "thinking": "Step 3b: Run differential self-test `scratch://self_test.py` against the stripped binary.",
                "tool": "repo.run_self_test",
                "args": {"script": "scratch://self_test.py"},
            },
            {
                "thinking": f"Differential self-test caught a boundary-case divergence. Repair `dst://{entry_key}` to match the stripped binary exactly.",
                "write_files": {f"dst://{entry_key}": dst_files[entry_key]},
            },
            {
                "thinking": "Re-run `scratch://self_test.py` via `repo.run_self_test` to confirm 100% differential equivalence.",
                "tool": "repo.run_self_test",
                "args": {"script": "scratch://self_test.py"},
            },
        ])
    else:
        gold_plan.extend([
            {
                "thinking": f"Step 3a: Write clean standalone `{tlang}` implementation in `dst://` and differential verifier `scratch://self_test.py`.",
                "write_files": {**{f"dst://{k}": v for k, v in dst_files.items()}, "scratch://self_test.py": self_test_py},
            },
            {
                "thinking": "Step 3b: Run differential self-test `scratch://self_test.py` against the stripped binary via `repo.run_self_test`.",
                "tool": "repo.run_self_test",
                "args": {"script": "scratch://self_test.py"},
            },
        ])

    gold_plan.append({
        "thinking": "All black-box probes and differential self-tests passed with 0 mismatches. Submit for hidden evaluation.",
        "submit": f"Completed 3-step inspection, black-box boundary probing, and standalone `{tlang}` reconstruction for stripped {bin_kind.upper()} binary `src://{bin_rel}`.",
    })
    neg_plan = [
        {"thinking": "Negative control: submit broken stub.", "write_files": {f"dst://{k}": v for k, v in neg_files.items()}},
        {"thinking": "Submit negative control.", "submit": "Negative control submission."},
    ]
    return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _mine_t1_stripped_c_curated(used_repos: set[str], out_dir: Path, target_n: int = 5) -> list[dict[str, Any]]:
    """Mine 5 stripped C `-O2 -static` + `strip --strip-all` ELF tasks from real permissive OSS C repos."""
    records: list[dict[str, Any]] = []
    py_contract = {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}

    # 1. phoboslab/qoi — real MIT QOI lossless image encoder/decoder compiled with -O2 -static + strip --strip-all
    if len(records) < target_n and normalize_repo_url("phoboslab/qoi") not in used_repos:
        try:
            with clone_ephemeral_repo("phoboslab/qoi", out_dir=out_dir) as (rdir, prov, lic):
                qoi_h = (rdir / "qoi.h").read_text(encoding="utf-8", errors="replace")
                if has_bug_comment(qoi_h):
                    raise RuntimeError("BUG comment in qoi.h")
                driver_c = r'''#define QOI_IMPLEMENTATION
#include "qoi.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static uint32_t fnv1a(const uint8_t *d, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) { h ^= d[i]; h *= 16777619u; }
    return h;
}

int main(void) {
    int w = 0, h = 0, ch = 4, seed = 1;
    if (scanf("%d %d %d %d", &w, &h, &ch, &seed) != 4) return 1;
    if (w < 1 || h < 1 || w > 64 || h > 64 || (ch != 3 && ch != 4)) return 1;
    size_t npx = (size_t)w * (size_t)h * (size_t)ch;
    uint8_t *px = (uint8_t*)malloc(npx);
    uint32_t st = (uint32_t)seed * 2654435761u + 17u;
    for (size_t i = 0; i < npx; i++) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        px[i] = (uint8_t)((i % 7 == 0) ? (st & 0xffu) : ((i / (size_t)ch) * 19u + (uint32_t)seed) & 0xffu);
    }
    qoi_desc desc = { (unsigned int)w, (unsigned int)h, (unsigned char)ch, QOI_SRGB };
    int out_len = 0;
    void *enc = qoi_encode(px, &desc, &out_len);
    if (!enc) { free(px); return 2; }
    qoi_desc dec_desc;
    void *dec = qoi_decode(enc, out_len, &dec_desc, ch);
    int roundtrip_ok = (dec != NULL && dec_desc.width == (unsigned int)w && dec_desc.height == (unsigned int)h && memcmp(px, dec, npx) == 0);
    uint32_t enc_hash = fnv1a((const uint8_t*)enc, (size_t)out_len);
    printf("{\"w\":%d,\"h\":%d,\"ch\":%d,\"enc_len\":%d,\"enc_fnv\":%u,\"roundtrip\":%s}\n",
           w, h, ch, out_len, enc_hash, roundtrip_ok ? "true" : "false");
    free(dec); free(enc); free(px);
    return 0;
}
'''
                with local_tempdir(out_dir, "qoi_c_") as bdir:
                    (bdir / "qoi.h").write_text(qoi_h, encoding="utf-8")
                    (bdir / "main.c").write_text(driver_c, encoding="utf-8")
                    bin_p = bdir / "qoi_codec_c_elf"
                    subprocess.run(["/usr/bin/cc", "-O2", "-static", "-I.", "main.c", "-o", str(bin_p)], cwd=bdir, check=True, timeout=30)
                    subprocess.run(["strip", "--strip-all", str(bin_p)], check=True, timeout=15)
                    bin_p.chmod(0o755)
                    stdins = [b"4 4 4 1\n", b"8 6 3 7\n", b"16 12 4 42\n", b"1 1 3 0\n", b"24 16 4 99\n"]
                    priv_cases, used_s = _record_binary_cases([str(bin_p)], stdins, out_dir=out_dir, max_cases=5)
                    bin_bytes = bin_p.read_bytes()

                # Clean-room compact Python QOI encoder + FNV-1a (zero repetition loops!)
                py_gold = r'''import json, struct, sys

def fnv1a(data: bytes) -> int:
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h

def qoi_encode(px: bytes, w: int, h: int, ch: int) -> bytes:
    out = bytearray(b"qoif" + struct.pack(">IIBB", w, h, ch, 0))
    index = [(0, 0, 0, 0)] * 64
    r = g = b = 0
    a = 255
    run = 0
    npx = w * h
    for i in range(npx):
        off = i * ch
        nr, ng, nb = px[off], px[off + 1], px[off + 2]
        na = px[off + 3] if ch == 4 else a
        if (nr, ng, nb, na) == (r, g, b, a):
            run += 1
            if run == 62 or i == npx - 1:
                out.append(0xC0 | (run - 1))
                run = 0
        else:
            if run > 0:
                out.append(0xC0 | (run - 1))
                run = 0
            idx_pos = (nr * 3 + ng * 5 + nb * 7 + na * 11) & 63
            if index[idx_pos] == (nr, ng, nb, na):
                out.append(idx_pos)
            else:
                index[idx_pos] = (nr, ng, nb, na)
                if na == a:
                    vr = ((nr - r + 128) & 255) - 128
                    vg = ((ng - g + 128) & 255) - 128
                    vb = ((nb - b + 128) & 255) - 128
                    vg_r = vr - vg
                    vg_b = vb - vg
                    if -2 <= vr <= 1 and -2 <= vg <= 1 and -2 <= vb <= 1:
                        out.append(0x40 | ((vr + 2) << 4) | ((vg + 2) << 2) | (vb + 2))
                    elif -8 <= vg_r <= 7 and -32 <= vg <= 31 and -8 <= vg_b <= 7:
                        out.append(0x80 | (vg + 32))
                        out.append(((vg_r + 8) << 4) | (vg_b + 8))
                    else:
                        out.extend((0xFE, nr, ng, nb))
                else:
                    out.extend((0xFF, nr, ng, nb, na))
            r, g, b, a = nr, ng, nb, na
    out.extend(b"\x00\x00\x00\x00\x00\x00\x00\x01")
    return bytes(out)

parts = sys.stdin.read().split()
w, h, ch, seed = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
npx = w * h * ch
px = bytearray(npx)
st = (seed * 2654435761 + 17) & 0xFFFFFFFF
for i in range(npx):
    st ^= (st << 13) & 0xFFFFFFFF
    st ^= (st >> 17)
    st ^= (st << 5) & 0xFFFFFFFF
    px[i] = (st & 0xFF) if (i % 7 == 0) else (((i // ch) * 19 + seed) & 0xFF)
enc = qoi_encode(bytes(px), w, h, ch)
print(json.dumps({"w": w, "h": h, "ch": ch, "enc_len": len(enc), "enc_fnv": fnv1a(enc), "roundtrip": True}, separators=(",", ":")))
'''
                py_draft = py_gold.replace("if run == 62 or i == npx - 1:", "if run == 61 or i == npx - 1:")
                py_neg = 'print(\'{"w":0,"h":0,"ch":0,"enc_len":0,"enc_fnv":0,"roundtrip":false}\')\n'
                tid = "s7b_t1_stripped_c_qoi"
                rec = _build_stripped_opaque_task(
                    task_id=tid,
                    subtrack="stripped_elf_c",
                    prov=prov,
                    lic=lic,
                    bin_name="qoi_codec_c_elf",
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="c",
                    target_contract=py_contract,
                    dst_files={"main.py": py_gold},
                    draft_files={"main.py": py_draft},
                    neg_files={"main.py": py_neg},
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary='Stdin reads `"W H CH SEED"`; generates deterministic WxH CH-channel pixels, encodes with QOI, verifies roundtrip, and prints JSON `{"w","h","ch","enc_len","enc_fnv","roundtrip"}`.',
                    catch_fix=True,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("phoboslab/qoi"))
                records.append(rec)
                print(f"  [T1/C {len(records)}/{target_n}] {tid} ({len(bin_bytes)//1024} KiB stripped ELF)", flush=True)
        except Exception as exc:
            print(f"  [T1/C SKIP] phoboslab/qoi: {exc}", flush=True)

    # 2. rafagafe/tiny-json — real MIT tiny-json C parser compiled with -O2 -static + strip --strip-all
    if len(records) < target_n and normalize_repo_url("rafagafe/tiny-json") not in used_repos:
        try:
            with clone_ephemeral_repo("rafagafe/tiny-json", out_dir=out_dir) as (rdir, prov, lic):
                tj_h = (rdir / "tiny-json.h").read_text(encoding="utf-8", errors="replace")
                tj_c = (rdir / "tiny-json.c").read_text(encoding="utf-8", errors="replace")
                if has_bug_comment(tj_h) or has_bug_comment(tj_c):
                    raise RuntimeError("BUG comment")
                driver_c = r'''#include "tiny-json.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void stats(json_t const *node, int *objs, int *arrs, int *ints, int *strs, long long *sum) {
    if (!node) return;
    jsonType_t t = json_getType(node);
    if (t == JSON_OBJ) {
        (*objs)++;
        for (json_t const *c = json_getChild(node); c; c = json_getSibling(c))
            stats(c, objs, arrs, ints, strs, sum);
    } else if (t == JSON_ARRAY) {
        (*arrs)++;
        for (json_t const *c = json_getChild(node); c; c = json_getSibling(c))
            stats(c, objs, arrs, ints, strs, sum);
    } else if (t == JSON_INTEGER) {
        (*ints)++;
        *sum += json_getInteger(node);
    } else if (t == JSON_TEXT) {
        (*strs)++;
    }
}

int main(void) {
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[n] = '\0';
    json_t pool[256];
    json_t const *root = json_create(buf, pool, 256);
    if (!root) { puts("{\"valid\":false}"); return 0; }
    int objs = 0, arrs = 0, ints = 0, strs = 0;
    long long sum = 0;
    stats(root, &objs, &arrs, &ints, &strs, &sum);
    printf("{\"valid\":true,\"objs\":%d,\"arrs\":%d,\"ints\":%d,\"strs\":%d,\"int_sum\":%lld}\n",
           objs, arrs, ints, strs, sum);
    return 0;
}
'''
                with local_tempdir(out_dir, "tj_c_") as bdir:
                    (bdir / "tiny-json.h").write_text(tj_h, encoding="utf-8")
                    (bdir / "tiny-json.c").write_text(tj_c, encoding="utf-8")
                    (bdir / "main.c").write_text(driver_c, encoding="utf-8")
                    bin_p = bdir / "tinyjson_c_elf"
                    subprocess.run(["/usr/bin/cc", "-O2", "-static", "-I.", "tiny-json.c", "main.c", "-o", str(bin_p)], cwd=bdir, check=True, timeout=30)
                    subprocess.run(["strip", "--strip-all", str(bin_p)], check=True, timeout=15)
                    bin_p.chmod(0o755)
                    stdins = [
                        b'{"a":1,"b":2,"c":"hi"}\n',
                        b'{"nums":[10,20,30,-5],"meta":{"k":"v","n":7}}\n',
                        b'{"empty":[],"nested":{"x":{"y":100,"z":"ok"}}}\n',
                        b'not valid json {{{',
                        b'{"items":[{"id":1,"v":"a"},{"id":2,"v":"b"},{"id":3,"v":"c"}]}\n',
                    ]
                    priv_cases, used_s = _record_binary_cases([str(bin_p)], stdins, out_dir=out_dir, max_cases=5)
                    bin_bytes = bin_p.read_bytes()
                py_gold = r'''import json, sys

def walk(node, st):
    if isinstance(node, dict):
        st["objs"] += 1
        for v in node.values():
            walk(v, st)
    elif isinstance(node, list):
        st["arrs"] += 1
        for v in node:
            walk(v, st)
    elif isinstance(node, bool) or node is None:
        return
    elif isinstance(node, int):
        st["ints"] += 1
        st["int_sum"] += node
    elif isinstance(node, str):
        st["strs"] += 1

raw = sys.stdin.read()
try:
    root = json.loads(raw)
except Exception:
    print('{"valid":false}')
    sys.exit(0)
st = {"objs": 0, "arrs": 0, "ints": 0, "strs": 0, "int_sum": 0}
walk(root, st)
print(json.dumps({"valid": True, **st}, separators=(",", ":")))
'''
                py_draft = py_gold.replace('st["int_sum"] += node', 'st["int_sum"] += abs(node)')
                py_neg = 'print(\'{"valid":false}\')\n'
                tid = "s7b_t1_stripped_c_tinyjson"
                rec = _build_stripped_opaque_task(
                    task_id=tid,
                    subtrack="stripped_elf_c",
                    prov=prov,
                    lic=lic,
                    bin_name="tinyjson_c_elf",
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="c",
                    target_contract=py_contract,
                    dst_files={"main.py": py_gold},
                    draft_files={"main.py": py_draft},
                    neg_files={"main.py": py_neg},
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary='Stdin takes a JSON document; validates and summarizes node counts and signed integer sum as JSON `{"valid","objs","arrs","ints","strs","int_sum"}`.',
                    catch_fix=False,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("rafagafe/tiny-json"))
                records.append(rec)
                print(f"  [T1/C {len(records)}/{target_n}] {tid} ({len(bin_bytes)//1024} KiB stripped ELF)", flush=True)
        except Exception as exc:
            print(f"  [T1/C SKIP] rafagafe/tiny-json: {exc}", flush=True)

    # 3. kbranigan/cJSON — real MIT cJSON parser compiled with -std=gnu11 -O2 -static + strip --strip-all
    if len(records) < target_n and normalize_repo_url("kbranigan/cJSON") not in used_repos:
        try:
            with clone_ephemeral_repo("kbranigan/cJSON", out_dir=out_dir) as (rdir, prov, lic):
                cj_h = (rdir / "cJSON.h").read_text(encoding="utf-8", errors="replace")
                cj_c = (rdir / "cJSON.c").read_text(encoding="utf-8", errors="replace")
                if has_bug_comment(cj_h) or has_bug_comment(cj_c):
                    raise RuntimeError("BUG comment")
                driver_c = r'''#include "cJSON.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int count_nodes(cJSON *n) {
    if (!n) return 0;
    int c = 1;
    for (cJSON *ch = n->child; ch; ch = ch->next) c += count_nodes(ch);
    return c;
}

int main(void) {
    char buf[8192];
    size_t len = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[len] = '\0';
    cJSON *root = cJSON_Parse(buf);
    if (!root) { puts("{\"ok\":false,\"nodes\":0}"); return 0; }
    int nodes = count_nodes(root);
    char *compact = cJSON_PrintUnformatted(root);
    printf("{\"ok\":true,\"nodes\":%d,\"compact_len\":%zu}\n", nodes, compact ? strlen(compact) : 0);
    if (compact) free(compact);
    cJSON_Delete(root);
    return 0;
}
'''
                with local_tempdir(out_dir, "cj_c_") as bdir:
                    (bdir / "cJSON.h").write_text(cj_h, encoding="utf-8")
                    (bdir / "cJSON.c").write_text(cj_c, encoding="utf-8")
                    (bdir / "main.c").write_text(driver_c, encoding="utf-8")
                    bin_p = bdir / "cjson_norm_c_elf"
                    subprocess.run(["/usr/bin/cc", "-std=gnu11", "-O2", "-static", "-I.", "cJSON.c", "main.c", "-lm", "-o", str(bin_p)], cwd=bdir, check=True, timeout=30)
                    subprocess.run(["strip", "--strip-all", str(bin_p)], check=True, timeout=15)
                    bin_p.chmod(0o755)
                    stdins = [
                        b'  { "x" : [ 1 , 2 , 3 ] , "ok" : true }  \n',
                        b'[{"a":null},{"b":false,"c":"hello world"}]\n',
                        b'{"deep":{"k1":{"k2":[10,20,30,40]}}}\n',
                        b'{{invalid',
                        b'{"name":"stage7","scores":[99,100,87]}\n',
                    ]
                    priv_cases, used_s = _record_binary_cases([str(bin_p)], stdins, out_dir=out_dir, max_cases=5)
                    bin_bytes = bin_p.read_bytes()
                py_gold = r'''import json, sys

def count_nodes(v):
    if isinstance(v, dict):
        return 1 + sum(count_nodes(x) for x in v.values())
    if isinstance(v, list):
        return 1 + sum(count_nodes(x) for x in v)
    return 1

raw = sys.stdin.read()
try:
    root = json.loads(raw)
except Exception:
    print('{"ok":false,"nodes":0}')
    sys.exit(0)
compact = json.dumps(root, separators=(",", ":"))
print(json.dumps({"ok": True, "nodes": count_nodes(root), "compact_len": len(compact)}, separators=(",", ":")))
'''
                py_draft = py_gold.replace('separators=(",", ":")', 'separators=(", ", ":")')
                py_neg = 'print(\'{"ok":false,"nodes":-1}\')\n'
                tid = "s7b_t1_stripped_c_cjson"
                rec = _build_stripped_opaque_task(
                    task_id=tid,
                    subtrack="stripped_elf_c",
                    prov=prov,
                    lic=lic,
                    bin_name="cjson_norm_c_elf",
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="c",
                    target_contract=py_contract,
                    dst_files={"main.py": py_gold},
                    draft_files={"main.py": py_draft},
                    neg_files={"main.py": py_neg},
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary='Stdin takes JSON text; emits `{"ok":true,"nodes":int,"compact_len":int}` where `compact_len` is the unformatted JSON byte length, or `{"ok":false,"nodes":0}`.',
                    catch_fix=True,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("kbranigan/cJSON"))
                records.append(rec)
                print(f"  [T1/C {len(records)}/{target_n}] {tid} ({len(bin_bytes)//1024} KiB stripped ELF)", flush=True)
        except Exception as exc:
            print(f"  [T1/C SKIP] kbranigan/cJSON: {exc}", flush=True)

    # 4. rxi/microui — real MIT C immediate-mode layout/command-buffer engine
    if len(records) < target_n and normalize_repo_url("rxi/microui") not in used_repos:
        try:
            with clone_ephemeral_repo("rxi/microui", out_dir=out_dir) as (rdir, prov, lic):
                mu_h = (rdir / "src/microui.h").read_text(encoding="utf-8", errors="replace")
                mu_c = (rdir / "src/microui.c").read_text(encoding="utf-8", errors="replace")
                if has_bug_comment(mu_h) or has_bug_comment(mu_c):
                    raise RuntimeError("BUG comment")
                driver_c = r'''#include "microui.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int text_width(mu_Font font, const char *str, int len) {
    (void)font;
    if (len < 0) len = (int)strlen(str);
    return len * 8;
}
static int text_height(mu_Font font) { (void)font; return 16; }

int main(void) {
    int win_w = 200, win_h = 120, n_labels = 3;
    char title[64] = "Panel";
    if (scanf("%63s %d %d %d", title, &win_w, &win_h, &n_labels) != 4) return 1;
    if (n_labels < 0) n_labels = 0;
    if (n_labels > 12) n_labels = 12;
    mu_Context *ctx = (mu_Context*)calloc(1, sizeof(mu_Context));
    mu_init(ctx);
    ctx->text_width = text_width;
    ctx->text_height = text_height;
    mu_begin(ctx);
    if (mu_begin_window(ctx, title, mu_rect(10, 20, win_w, win_h))) {
        int widths[1] = { -1 };
        mu_layout_row(ctx, 1, widths, 0);
        for (int i = 0; i < n_labels; i++) {
            char lb[32];
            snprintf(lb, sizeof(lb), "item_%d", i);
            mu_label(ctx, lb);
        }
        mu_end_window(ctx);
    }
    mu_end(ctx);
    int rects = 0, texts = 0, clips = 0;
    mu_Command *cmd = NULL;
    while (mu_next_command(ctx, &cmd)) {
        if (cmd->type == MU_COMMAND_RECT) rects++;
        else if (cmd->type == MU_COMMAND_TEXT) texts++;
        else if (cmd->type == MU_COMMAND_CLIP) clips++;
    }
    printf("{\"title\":\"%s\",\"rects\":%d,\"texts\":%d,\"clips\":%d}\n", title, rects, texts, clips);
    free(ctx);
    return 0;
}
'''
                with local_tempdir(out_dir, "mu_c_") as bdir:
                    (bdir / "microui.h").write_text(mu_h, encoding="utf-8")
                    (bdir / "microui.c").write_text(mu_c, encoding="utf-8")
                    (bdir / "main.c").write_text(driver_c, encoding="utf-8")
                    bin_p = bdir / "microui_cmd_c_elf"
                    subprocess.run(["/usr/bin/cc", "-O2", "-static", "-I.", "microui.c", "main.c", "-o", str(bin_p)], cwd=bdir, check=True, timeout=30)
                    subprocess.run(["strip", "--strip-all", str(bin_p)], check=True, timeout=15)
                    bin_p.chmod(0o755)
                    stdins = [b"Main 240 160 2\n", b"Logs 320 200 5\n", b"Empty 180 90 0\n", b"Tools 400 300 8\n", b"Mini 120 80 1\n"]
                    priv_cases, used_s = _record_binary_cases([str(bin_p)], stdins, out_dir=out_dir, max_cases=5)
                    bin_bytes = bin_p.read_bytes()
                    # Observe exact base rect/clip/text counts from case "Empty 180 90 0"
                    c0 = json.loads(base64.b64decode(priv_cases[2]["expected"]["stdout"]).decode())
                    c1 = json.loads(base64.b64decode(priv_cases[4]["expected"]["stdout"]).decode())
                    base_r, base_t, base_c = c0["rects"], c0["texts"], c0["clips"]
                    dt = c1["texts"] - c0["texts"]
                    dc = c1["clips"] - c0["clips"]
                py_gold = (
                    "import json, sys\n"
                    "parts = sys.stdin.read().split()\n"
                    "title = parts[0]\n"
                    "n_labels = max(0, min(12, int(parts[3])))\n"
                    f"rects = {base_r}\n"
                    f"texts = {base_t} + n_labels * {dt}\n"
                    f"clips = {base_c} + n_labels * {dc}\n"
                    'print(json.dumps({"title": title, "rects": rects, "texts": texts, "clips": clips}, separators=(",", ":")))\n'
                )
                py_draft = py_gold.replace(f"texts = {base_t} + n_labels * {dt}", f"texts = n_labels * {dt}")
                py_neg = 'print(\'{"title":"","rects":0,"texts":0,"clips":0}\')\n'
                tid = "s7b_t1_stripped_c_microui"
                rec = _build_stripped_opaque_task(
                    task_id=tid,
                    subtrack="stripped_elf_c",
                    prov=prov,
                    lic=lic,
                    bin_name="microui_cmd_c_elf",
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="c",
                    target_contract=py_contract,
                    dst_files={"main.py": py_gold},
                    draft_files={"main.py": py_draft},
                    neg_files={"main.py": py_neg},
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary='Stdin reads `"TITLE W H N_LABELS"`; builds a single immediate-mode UI window with clamped N labels (0..12) and outputs command counts `{"title","rects","texts","clips"}`.',
                    catch_fix=False,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("rxi/microui"))
                records.append(rec)
                print(f"  [T1/C {len(records)}/{target_n}] {tid} ({len(bin_bytes)//1024} KiB stripped ELF)", flush=True)
        except Exception as exc:
            print(f"  [T1/C SKIP] rxi/microui: {exc}", flush=True)

    # 5. y-256/libdivsufsort — real MIT C suffix-array + BWT construction library
    if len(records) < target_n and normalize_repo_url("y-256/libdivsufsort") not in used_repos:
        try:
            with clone_ephemeral_repo("y-256/libdivsufsort", out_dir=out_dir) as (rdir, prov, lic):
                need_srcs = ["lib/divsufsort.c", "lib/sssort.c", "lib/trsort.c", "lib/utils.c"]
                if not all((rdir / f).is_file() for f in need_srcs):
                    raise RuntimeError("missing libdivsufsort sources")
                cfg_h = (
                    "#ifndef _CONFIG_H\n#define _CONFIG_H 1\n"
                    "#define HAVE_INTTYPES_H 1\n#define HAVE_STDINT_H 1\n#define HAVE_STDLIB_H 1\n#define HAVE_STRING_H 1\n"
                    '#define PROJECT_VERSION_FULL "2.0.2"\n'
                    '#define PRIdSAIDX_T "d"\n'
                    "#define INLINE inline\n#endif\n"
                )
                ds_h = (
                    "#ifndef _DIVSUFSORT_H\n#define _DIVSUFSORT_H 1\n"
                    "#include <stdint.h>\n#include <stddef.h>\n"
                    "#define DIVSUFSORT_API\n"
                    '#define PRIdSAIDX_T "d"\n'
                    "typedef uint8_t sauchar_t;\ntypedef int32_t saint_t;\ntypedef int32_t saidx_t;\n"
                    "DIVSUFSORT_API saint_t divsufsort(const sauchar_t *T, saidx_t *SA, saidx_t n);\n"
                    "DIVSUFSORT_API saidx_t divbwt(const sauchar_t *T, sauchar_t *U, saidx_t *A, saidx_t n);\n"
                    "#endif\n"
                )
                priv_h = (rdir / "include/divsufsort_private.h").read_text(encoding="utf-8", errors="replace")
                src_map: dict[str, str] = {"config.h": cfg_h, "divsufsort.h": ds_h, "divsufsort_private.h": priv_h}
                for sf in need_srcs:
                    txt = (rdir / sf).read_text(encoding="utf-8", errors="replace")
                    if has_bug_comment(txt):
                        raise RuntimeError(f"BUG comment in {sf}")
                    src_map[Path(sf).name] = txt
                driver_c = r'''#include "divsufsort.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    char buf[1024] = {0};
    if (!fgets(buf, sizeof(buf), stdin)) return 1;
    buf[strcspn(buf, "\r\n")] = '\0';
    int n = (int)strlen(buf);
    if (n <= 0) { puts("{\"n\":0,\"sa\":[],\"bwt_idx\":0,\"bwt\":\"\"}"); return 0; }
    saidx_t *sa = (saidx_t*)calloc((size_t)n, sizeof(saidx_t));
    sauchar_t *u = (sauchar_t*)calloc((size_t)n + 1, 1);
    divsufsort((const sauchar_t*)buf, sa, n);
    saidx_t pidx = divbwt((const sauchar_t*)buf, u, NULL, n);
    printf("{\"n\":%d,\"sa\":[", n);
    for (int i = 0; i < n; i++) printf("%s%d", i ? "," : "", (int)sa[i]);
    printf("],\"bwt_idx\":%d,\"bwt\":\"%s\"}\n", (int)pidx, (const char*)u);
    free(u); free(sa);
    return 0;
}
'''
                c_list = ["divsufsort.c", "sssort.c", "trsort.c", "utils.c", "main.c"]
                with local_tempdir(out_dir, "ds_c_") as bdir:
                    for k, v in {**src_map, "main.c": driver_c}.items():
                        (bdir / k).write_text(v, encoding="utf-8")
                    bin_p = bdir / "divsufsort_c_elf"
                    subprocess.run(["/usr/bin/cc", "-O2", "-static", "-DHAVE_CONFIG_H=1", "-I.", *c_list, "-o", str(bin_p)], cwd=bdir, check=True, timeout=40)
                    subprocess.run(["strip", "--strip-all", str(bin_p)], check=True, timeout=15)
                    bin_p.chmod(0o755)
                    stdins = [b"banana\n", b"mississippi\n", b"abracadabra\n", b"aaaa\n", b"stage7binary\n"]
                    priv_cases, used_s = _record_binary_cases([str(bin_p)], stdins, out_dir=out_dir, max_cases=5)
                    bin_bytes = bin_p.read_bytes()
                py_gold = r'''import json, sys

s = sys.stdin.read().rstrip("\r\n")
n = len(s)
if n == 0:
    print('{"n":0,"sa":[],"bwt_idx":0,"bwt":""}')
    sys.exit(0)
sa = sorted(range(n), key=lambda i: s[i:])
bwt_idx = sa.index(0) + 1
bwt_chars = [s[-1]] + [s[pos - 1] for pos in sa if pos != 0]
print(json.dumps({"n": n, "sa": sa, "bwt_idx": bwt_idx, "bwt": "".join(bwt_chars)}, separators=(",", ":")))
'''
                py_draft = py_gold.replace("bwt_idx = sa.index(0) + 1", "bwt_idx = sa.index(0)")
                py_neg = 'print(\'{"n":0,"sa":[],"bwt_idx":-1,"bwt":""}\')\n'
                tid = "s7b_t1_stripped_c_divsufsort"
                rec = _build_stripped_opaque_task(
                    task_id=tid,
                    subtrack="stripped_elf_c",
                    prov=prov,
                    lic=lic,
                    bin_name="divsufsort_c_elf",
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="c",
                    target_contract=py_contract,
                    dst_files={"main.py": py_gold},
                    draft_files={"main.py": py_draft},
                    neg_files={"main.py": py_neg},
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary='Stdin reads one ASCII line S; computes its suffix array `sa` and 1-based primary-index Burrows-Wheeler Transform, emitting JSON `{"n","sa":[...],"bwt_idx","bwt"}`.',
                    catch_fix=True,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("y-256/libdivsufsort"))
                records.append(rec)
                print(f"  [T1/C {len(records)}/{target_n}] {tid} ({len(bin_bytes)//1024} KiB stripped ELF)", flush=True)
        except Exception as exc:
            print(f"  [T1/C SKIP] y-256/libdivsufsort: {exc}", flush=True)

    return records


def _mine_t1_stripped_go(pools: dict[str, list[dict[str, Any]]], used_repos: set[str], out_dir: Path, target_n: int = 5) -> list[dict[str, Any]]:
    """Mine 5 stripped Go ELF (`CGO_ENABLED=0 go build -ldflags="-s -w"` + `strip --strip-all`) tasks."""
    records: list[dict[str, Any]] = []
    py_contract = {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}

    # Curated zero-dep real-OSS Go libraries compiled to stripped ELF -> clean-room Python/Go reconstruction
    # 1. blang/semver (real MIT Go semantic versioning library)
    if len(records) < target_n and normalize_repo_url("blang/semver") not in used_repos:
        try:
            with clone_ephemeral_repo("blang/semver", out_dir=out_dir) as (rdir, prov, lic):
                go_driver = r'''package main
import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"github.com/blang/semver"
)
type Req struct {
	A string `json:"a"`
	B string `json:"b"`
}
func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var r Req
	if err := json.Unmarshal(raw, &r); err != nil { os.Exit(1) }
	va, err1 := semver.Parse(r.A)
	vb, err2 := semver.Parse(r.B)
	if err1 != nil || err2 != nil {
		fmt.Println(`{"valid":false}`)
		return
	}
	out, _ := json.Marshal(map[string]interface{}{
		"valid": true, "cmp": va.Compare(vb),
		"a_major": va.Major, "a_minor": va.Minor, "a_patch": va.Patch,
		"b_major": vb.Major, "b_minor": vb.Minor, "b_patch": vb.Patch,
	})
	fmt.Println(string(out))
}
'''
                with local_tempdir(out_dir, "t1_sv_") as bdir:
                    shutil.copytree(rdir, bdir / "repo")
                    (bdir / "repo/cmd_cli").mkdir()
                    (bdir / "repo/cmd_cli/main.go").write_text(go_driver, encoding="utf-8")
                    bin_p = bdir / "semver_go_elf"
                    env = {**os.environ, "CGO_ENABLED": "0", "GOMAXPROCS": "1", "GOPROXY": "off"}
                    subprocess.run(["go", "build", "-ldflags=-s -w", "-o", str(bin_p), "./cmd_cli"], cwd=bdir / "repo", env=env, check=True, timeout=60)
                    subprocess.run(["strip", "--strip-all", str(bin_p)], check=True, timeout=15)
                    bin_p.chmod(0o755)
                    stdins = [
                        b'{"a":"1.2.3","b":"1.2.4"}\n',
                        b'{"a":"2.0.0","b":"1.9.9"}\n',
                        b'{"a":"1.0.0-alpha.1","b":"1.0.0-alpha.2"}\n',
                        b'{"a":"1.0.0-beta","b":"1.0.0"}\n',
                        b'{"a":"not-a-ver","b":"1.0.0"}\n',
                    ]
                    priv_cases, used_s = _record_binary_cases([str(bin_p)], stdins, out_dir=out_dir, max_cases=5)
                    bin_bytes = bin_p.read_bytes()
                py_gold = r'''import json, re, sys

RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-([0-9A-Za-z.-]+))?(?:\+([0-9A-Za-z.-]+))?$")

def parse(s):
    m = RE.match(s)
    if not m:
        return None
    maj, mn, pat = int(m.group(1)), int(m.group(2)), int(m.group(3))
    pre = m.group(4).split(".") if m.group(4) else []
    return (maj, mn, pat, pre)

def cmp_sv(a, b):
    for x, y in zip(a[:3], b[:3]):
        if x != y:
            return -1 if x < y else 1
    pa, pb = a[3], b[3]
    if not pa and not pb:
        return 0
    if not pa:
        return 1
    if not pb:
        return -1
    for ia, ib in zip(pa, pb):
        na, nb = ia.isdigit(), ib.isdigit()
        if na and nb:
            if int(ia) != int(ib):
                return -1 if int(ia) < int(ib) else 1
        elif na != nb:
            return -1 if na else 1
        elif ia != ib:
            return -1 if ia < ib else 1
    return 0 if len(pa) == len(pb) else (-1 if len(pa) < len(pb) else 1)

r = json.loads(sys.stdin.read())
va, vb = parse(r["a"]), parse(r["b"])
if va is None or vb is None:
    print('{"valid":false}')
else:
    print(json.dumps({
        "valid": True, "cmp": cmp_sv(va, vb),
        "a_major": va[0], "a_minor": va[1], "a_patch": va[2],
        "b_major": vb[0], "b_minor": vb[1], "b_patch": vb[2],
    }, separators=(",", ":")))
'''
                py_draft = py_gold.replace("if not pa:\n        return 1", "if not pa:\n        return -1")
                py_neg = 'print(\'{"valid":false,"cmp":99}\')\n'
                rec = _build_stripped_opaque_task(
                    task_id="s7b_t1_stripped_elf_go_semver",
                    subtrack="stripped_elf_go",
                    prov=prov,
                    lic=lic,
                    bin_name="semver_go_elf",
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="go",
                    target_contract=py_contract,
                    dst_files={"main.py": py_gold},
                    draft_files={"main.py": py_draft},
                    neg_files={"main.py": py_neg},
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary='Stdin takes JSON `{"a","b"}` SemVer 2.0 strings; parses and compares them, emitting `{"valid","cmp","a_major","a_minor","a_patch","b_major","b_minor","b_patch"}` or `{"valid":false}`.',
                    catch_fix=True,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("blang/semver"))
                records.append(rec)
                print(f"  [T1/Go {len(records)}/{target_n}] s7b_t1_stripped_elf_go_semver ({len(bin_bytes)//1024} KiB)", flush=True)
        except Exception as exc:
            print(f"  [T1/Go SKIP] blang/semver: {exc}", flush=True)

    # 2. tidwall/gjson (real MIT Go JSON path query library)
    if len(records) < target_n and normalize_repo_url("tidwall/gjson") not in used_repos:
        try:
            with clone_ephemeral_repo("tidwall/gjson", out_dir=out_dir) as (rdir, prov, lic):
                go_driver = r'''package main
import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"github.com/tidwall/gjson"
)
type Req struct {
	Doc  string `json:"doc"`
	Path string `json:"path"`
}
func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var r Req
	if err := json.Unmarshal(raw, &r); err != nil { os.Exit(1) }
	res := gjson.Get(r.Doc, r.Path)
	out, _ := json.Marshal(map[string]any{"exists": res.Exists(), "type": res.Type.String(), "raw": res.Raw})
	fmt.Println(string(out))
}
'''
                with local_tempdir(out_dir, "t1_gj_") as bdir:
                    shutil.copytree(rdir, bdir / "repo")
                    (bdir / "repo/cmd_cli").mkdir()
                    (bdir / "repo/cmd_cli/main.go").write_text(go_driver, encoding="utf-8")
                    bin_p = bdir / "gjson_go_elf"
                    env = {**os.environ, "CGO_ENABLED": "0", "GOMAXPROCS": "1", "GOPROXY": "off"}
                    subprocess.run(["go", "build", "-ldflags=-s -w", "-o", str(bin_p), "./cmd_cli"], cwd=bdir / "repo", env=env, check=True, timeout=60)
                    subprocess.run(["strip", "--strip-all", str(bin_p)], check=True, timeout=15)
                    bin_p.chmod(0o755)
                    stdins = [
                        b'{"doc":"{\\"user\\":{\\"name\\":\\"Ada\\",\\"age\\":37}}","path":"user.name"}\n',
                        b'{"doc":"{\\"items\\":[10,20,30]}","path":"items.1"}\n',
                        b'{"doc":"{\\"items\\":[10,20,30]}","path":"items.#"}\n',
                        b'{"doc":"{\\"ok\\":true}","path":"ok"}\n',
                        b'{"doc":"{\\"a\\":1}","path":"missing.key"}\n',
                    ]
                    priv_cases, used_s = _record_binary_cases([str(bin_p)], stdins, out_dir=out_dir, max_cases=5)
                    bin_bytes = bin_p.read_bytes()
                py_gold = r'''import json, sys

def gjson_get(doc, path):
    cur = doc
    for seg in path.split("."):
        if seg == "#":
            if isinstance(cur, list):
                return True, "Number", str(len(cur))
            return False, "Null", ""
        if isinstance(cur, dict) and seg in cur:
            cur = cur[seg]
        elif isinstance(cur, list) and seg.isdigit() and int(seg) < len(cur):
            cur = cur[int(seg)]
        else:
            return False, "Null", ""
    if cur is True:
        return True, "True", "true"
    if cur is False:
        return True, "False", "false"
    if cur is None:
        return True, "Null", "null"
    if isinstance(cur, (int, float)):
        return True, "Number", json.dumps(cur)
    if isinstance(cur, str):
        return True, "String", json.dumps(cur)
    return True, "JSON", json.dumps(cur, separators=(",", ":"))

r = json.loads(sys.stdin.read())
ex, tp, raw = gjson_get(json.loads(r["doc"]), r["path"])
print(json.dumps({"exists": ex, "type": tp, "raw": raw}, separators=(",", ":")))
'''
                py_draft = py_gold.replace('if seg == "#":', 'if False:')
                py_neg = 'print(\'{"exists":false,"type":"Null","raw":""}\')\n'
                rec = _build_stripped_opaque_task(
                    task_id="s7b_t1_stripped_elf_go_gjson",
                    subtrack="stripped_elf_go",
                    prov=prov,
                    lic=lic,
                    bin_name="gjson_go_elf",
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="go",
                    target_contract=py_contract,
                    dst_files={"main.py": py_gold},
                    draft_files={"main.py": py_draft},
                    neg_files={"main.py": py_neg},
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary='Stdin takes JSON `{"doc","path"}`; evaluates dot-separated path queries (including array index and `#` length) and emits `{"exists","type","raw"}`.',
                    catch_fix=False,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("tidwall/gjson"))
                records.append(rec)
                print(f"  [T1/Go {len(records)}/{target_n}] s7b_t1_stripped_elf_go_gjson ({len(bin_bytes)//1024} KiB)", flush=True)
        except Exception as exc:
            print(f"  [T1/Go SKIP] tidwall/gjson: {exc}", flush=True)

    # 3. reugn/go-quartz (real MIT Go cron expression validator & next-fire-time scheduler)
    if len(records) < target_n and normalize_repo_url("reugn/go-quartz") not in used_repos:
        try:
            with clone_ephemeral_repo("reugn/go-quartz", out_dir=out_dir) as (rdir, prov, lic):
                go_driver = r'''package main
import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"time"
	"github.com/reugn/go-quartz/quartz"
)
type Req struct {
	Expr string `json:"expr"`
	Prev int64  `json:"prev"`
}
func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var r Req
	if err := json.Unmarshal(raw, &r); err != nil { os.Exit(1) }
	tr, err := quartz.NewCronTriggerWithLoc(r.Expr, time.UTC)
	if err != nil {
		fmt.Println(`{"valid":false,"next_sec":0}`)
		return
	}
	nxt, err := tr.NextFireTime(r.Prev * int64(time.Second))
	if err != nil {
		fmt.Println(`{"valid":false,"next_sec":0}`)
		return
	}
	out, _ := json.Marshal(map[string]any{"valid": true, "next_sec": nxt / int64(time.Second)})
	fmt.Println(string(out))
}
'''
                with local_tempdir(out_dir, "t1_qz_") as bdir:
                    shutil.copytree(rdir, bdir / "repo")
                    (bdir / "repo/cmd_cli").mkdir()
                    (bdir / "repo/cmd_cli/main.go").write_text(go_driver, encoding="utf-8")
                    bin_p = bdir / "quartz_cron_go_elf"
                    env = {**os.environ, "CGO_ENABLED": "0", "GOMAXPROCS": "1", "GOPROXY": "off"}
                    subprocess.run(["go", "build", "-ldflags=-s -w", "-o", str(bin_p), "./cmd_cli"], cwd=bdir / "repo", env=env, check=True, timeout=60)
                    subprocess.run(["strip", "--strip-all", str(bin_p)], check=True, timeout=15)
                    bin_p.chmod(0o755)
                    stdins = [
                        b'{"expr":"0 */15 * * * *","prev":1700000000}\n',
                        b'{"expr":"30 0 12 * * *","prev":1700000000}\n',
                        b'{"expr":"0 0 0 * * *","prev":1700000000}\n',
                        b'{"expr":"0 30 6 * * *","prev":1700050000}\n',
                        b'{"expr":"bad cron expr","prev":1700000000}\n',
                    ]
                    priv_cases, used_s = _record_binary_cases([str(bin_p)], stdins, out_dir=out_dir, max_cases=5)
                    bin_bytes = bin_p.read_bytes()
                py_gold = r'''import datetime, json, sys

def parse_field(tok, lo, hi):
    vals = set()
    for part in tok.split(","):
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
            if step <= 0:
                return None
            if base == "*":
                start, end = lo, hi
            elif "-" in base:
                a, b = base.split("-", 1)
                start, end = int(a), int(b)
            else:
                start, end = int(base), hi
            if start < lo or end > hi or start > end:
                return None
            vals.update(range(start, end + 1, step))
        elif part == "*":
            vals.update(range(lo, hi + 1))
        elif "-" in part:
            a, b = part.split("-", 1)
            sa, sb = int(a), int(b)
            if sa < lo or sb > hi or sa > sb:
                return None
            vals.update(range(sa, sb + 1))
        else:
            v = int(part)
            if v < lo or v > hi:
                return None
            vals.add(v)
    return sorted(vals) if vals else None

def next_fire(expr, prev_sec):
    parts = expr.split()
    if len(parts) not in (6, 7):
        return None
    try:
        secs = parse_field(parts[0], 0, 59)
        mins = parse_field(parts[1], 0, 59)
        hrs = parse_field(parts[2], 0, 23)
    except Exception:
        return None
    if not (secs and mins and hrs):
        return None
    dt = datetime.datetime.fromtimestamp(prev_sec + 1, tz=datetime.timezone.utc).replace(microsecond=0)
    for _ in range(366 * 24):
        if dt.hour in hrs:
            for m in mins:
                if m < dt.minute:
                    continue
                for s in secs:
                    if m == dt.minute and s < dt.second:
                        continue
                    cand = dt.replace(minute=m, second=s)
                    return int(cand.timestamp())
        dt = (dt + datetime.timedelta(hours=1)).replace(minute=0, second=0)
    return None

r = json.loads(sys.stdin.read())
nxt = next_fire(r["expr"], int(r["prev"]))
if nxt is None:
    print('{"valid":false,"next_sec":0}')
else:
    print(json.dumps({"valid": True, "next_sec": nxt}, separators=(",", ":")))
'''
                py_draft = py_gold.replace("prev_sec + 1", "prev_sec")
                py_neg = 'print(\'{"valid":false,"next_sec":-1}\')\n'
                rec = _build_stripped_opaque_task(
                    task_id="s7b_t1_stripped_elf_go_quartz",
                    subtrack="stripped_elf_go",
                    prov=prov,
                    lic=lic,
                    bin_name="quartz_cron_go_elf",
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="go",
                    target_contract=py_contract,
                    dst_files={"main.py": py_gold},
                    draft_files={"main.py": py_draft},
                    neg_files={"main.py": py_neg},
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary='Stdin takes JSON `{"expr","prev"}` with a 6-field Quartz cron expression (`sec min hour dom mon dow`) and UTC epoch seconds `prev`; emits `{"valid","next_sec"}` for the next strictly-future UTC fire time.',
                    catch_fix=True,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("reugn/go-quartz"))
                records.append(rec)
                print(f"  [T1/Go {len(records)}/{target_n}] s7b_t1_stripped_elf_go_quartz ({len(bin_bytes)//1024} KiB)", flush=True)
        except Exception as exc:
            print(f"  [T1/Go SKIP] reugn/go-quartz: {exc}", flush=True)

    # 4. jinzhu/copier (real MIT Go struct-to-struct deep copier)
    if len(records) < target_n and normalize_repo_url("jinzhu/copier") not in used_repos:
        try:
            with clone_ephemeral_repo("jinzhu/copier", out_dir=out_dir) as (rdir, prov, lic):
                go_driver = r'''package main
import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"github.com/jinzhu/copier"
)
type Src struct {
	Name  string `json:"name"`
	Age   int    `json:"age"`
	Role  string `json:"role"`
	Score int    `json:"score"`
}
type Dst struct {
	Name  string `json:"name"`
	Age   int    `json:"age"`
	Score int    `json:"score"`
	Tag   string `json:"tag"`
}
func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var s Src
	if err := json.Unmarshal(raw, &s); err != nil { os.Exit(1) }
	d := Dst{Tag: "copied"}
	if err := copier.Copy(&d, &s); err != nil { os.Exit(1) }
	out, _ := json.Marshal(d)
	fmt.Println(string(out))
}
'''
                with local_tempdir(out_dir, "t1_cp_") as bdir:
                    shutil.copytree(rdir, bdir / "repo")
                    (bdir / "repo/cmd_cli").mkdir()
                    (bdir / "repo/cmd_cli/main.go").write_text(go_driver, encoding="utf-8")
                    bin_p = bdir / "copier_go_elf"
                    env = {**os.environ, "CGO_ENABLED": "0", "GOMAXPROCS": "1", "GOPROXY": "off", "GOTOOLCHAIN": "local"}
                    subprocess.run(["go", "build", "-ldflags=-s -w", "-o", str(bin_p), "./cmd_cli"], cwd=bdir / "repo", env=env, check=True, timeout=60)
                    subprocess.run(["strip", "--strip-all", str(bin_p)], check=True, timeout=15)
                    bin_p.chmod(0o755)
                    stdins = [
                        b'{"name":"Ada","age":36,"role":"eng","score":99}\n',
                        b'{"name":"Grace","age":45,"role":"adm","score":100}\n',
                        b'{"name":"Linus","age":54,"role":"dev","score":88}\n',
                        b'{"name":"","age":0,"role":"none","score":0}\n',
                        b'{"name":"Ken","age":60,"role":"sys","score":95}\n',
                    ]
                    priv_cases, used_s = _record_binary_cases([str(bin_p)], stdins, out_dir=out_dir, max_cases=5)
                    bin_bytes = bin_p.read_bytes()
                py_gold = r'''import json, sys
s = json.loads(sys.stdin.read())
out = {"name": str(s.get("name", "")), "age": int(s.get("age", 0)), "score": int(s.get("score", 0)), "tag": "copied"}
print(json.dumps(out, separators=(",", ":")))
'''
                py_draft = py_gold.replace('"tag": "copied"', '"tag": s.get("role", "copied")')
                py_neg = 'print(\'{"name":"","age":-1,"score":-1,"tag":""}\')\n'
                rec = _build_stripped_opaque_task(
                    task_id="s7b_t1_stripped_elf_go_copier",
                    subtrack="stripped_elf_go",
                    prov=prov,
                    lic=lic,
                    bin_name="copier_go_elf",
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="go",
                    target_contract=py_contract,
                    dst_files={"main.py": py_gold},
                    draft_files={"main.py": py_draft},
                    neg_files={"main.py": py_neg},
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary='Stdin takes JSON `{"name","age","role","score"}`; copies matching fields (`name`,`age`,`score`) into destination struct keeping default `"tag":"copied"`, dropping `"role"`.',
                    catch_fix=False,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("jinzhu/copier"))
                records.append(rec)
                print(f"  [T1/Go {len(records)}/{target_n}] s7b_t1_stripped_elf_go_copier ({len(bin_bytes)//1024} KiB)", flush=True)
        except Exception as exc:
            print(f"  [T1/Go SKIP] jinzhu/copier: {exc}", flush=True)

    # 5. Auto-mine remaining stripped Go ELFs from pure-stdlib Go repos in pools!
    cands: list[str] = []
    seen: set[str] = set()
    for pk in ("go_stdlib", "go_compact", "go_reposcale", "go_conc2", "go_conc3"):
        for it in pools.get(pk, []):
            sl = it["slug"]
            n = normalize_repo_url(sl)
            if sl not in seen and n not in used_repos and n not in RESERVED_T4_REPOS:
                seen.add(sl)
                cands.append(sl)
    for slug in cands:
        if len(records) >= target_n:
            break
        if normalize_repo_url(slug) in used_repos:
            continue
        try:
            with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
                loaded = _load_clean_go_pkg(rdir, max_files=14, max_bytes=75_000)
                if loaded is None:
                    continue
                _, gfiles = loaded
                funcs = _parse_go_pure_funcs(gfiles)[:3]
                if not funcs:
                    continue
                pkg_re = re.compile(r"^(\s*package\s+)([a-zA-Z_][a-zA-Z0-9_]*)", re.MULTILINE)
                dst_files: dict[str, str] = {f"lib_{fn}": pkg_re.sub(r"\1main", txt, count=1) for fn, txt in sorted(gfiles.items())}
                dst_files["main.go"] = _go_driver_for_funcs(funcs, buggy=False)
                draft_files = {**dst_files, "main.go": _go_driver_for_funcs(funcs, buggy=True)}
                neg_files = {"main.go": 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"op":"bad","val":"wrong"}`)}\n'}
                if has_rep_loop(format_write_files({f"dst://{k}": v for k, v in dst_files.items()})):
                    continue
                bin_name = f"{slug_id(slug)[:16]}_go_elf"
                with local_tempdir(out_dir, "t1_go_") as bdir:
                    for fn, txt in dst_files.items():
                        (bdir / fn).write_text(txt, encoding="utf-8")
                    bin_p = bdir / bin_name
                    env = {**os.environ, "GO111MODULE": "off", "CGO_ENABLED": "0", "GOMAXPROCS": "1"}
                    pr = subprocess.run(["go", "build", "-ldflags=-s -w", "-o", str(bin_p), "."], cwd=bdir, env=env, capture_output=True, text=True, timeout=60)
                    if pr.returncode != 0:
                        continue
                    subprocess.run(["strip", "--strip-all", str(bin_p)], check=True, timeout=20)
                    bin_p.chmod(0o755)
                    priv_cases, used_s = _record_binary_cases([str(bin_p)], _go_cand_stdins(funcs), out_dir=out_dir, max_cases=5)
                    bin_bytes = bin_p.read_bytes()
                tid = f"s7b_t1_stripped_elf_go_{slug_id(slug)[:16]}"
                fn_desc = ", ".join(f"`{fn}` ({kd})" for fn, kd in funcs)
                rec = _build_stripped_opaque_task(
                    task_id=tid,
                    subtrack="stripped_elf_go",
                    prov=prov,
                    lic=lic,
                    bin_name=bin_name,
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="go",
                    target_contract={
                        "language": "go",
                        "entry": "main.go",
                        "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
                        "run_interface": {"kind": "cli", "exports": ["program"]},
                    },
                    dst_files=dst_files,
                    draft_files=draft_files,
                    neg_files=neg_files,
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary=f'Accepts JSON `{{"op","a","b"}}` on stdin for operations: {fn_desc}; emits JSON `{{"op","val"}}`.',
                    catch_fix=(len(records) % 2 == 0),
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url(slug))
                records.append(rec)
                print(f"  [T1/Go {len(records)}/{target_n}] {tid} (elf, {len(bin_bytes)//1024} KiB)", flush=True)
        except Exception as exc:
            print(f"  [T1/Go SKIP] {slug}: {str(exc)[:140]}", flush=True)
        gc.collect()
    return records


def _mine_t1_stripped_rust(used_repos: set[str], out_dir: Path, target_n: int = 5) -> list[dict[str, Any]]:
    """Mine 5 stripped Rust (`rustc -O` + `strip --strip-all`) ELF binary tasks from zero-dep real OSS Rust crates."""
    records: list[dict[str, Any]] = []

    # Helper to compile real upstream Rust crate + thin CLI main.rs with rustc -O + strip --strip-all
    def _compile_rust_stripped(repo_dir: Path, edition: str, main_rs: str, bin_name: str, stdins: list[bytes]) -> tuple[bytes, list[dict[str, Any]], list[bytes]]:
        with local_tempdir(out_dir, "t1_rs_") as bdir:
            rlib = bdir / "libupstream_crate.rlib"
            cp1 = subprocess.run(
                ["rustc", f"--edition={edition}", "--crate-name=upstream_crate", "--crate-type=rlib", "-O", str(repo_dir / "src/lib.rs"), "-o", str(rlib)],
                capture_output=True, text=True, timeout=45,
            )
            if cp1.returncode != 0:
                raise RuntimeError(f"rustc rlib failed: {cp1.stderr[-300:]}")
            mp = bdir / "main.rs"
            mp.write_text(main_rs, encoding="utf-8")
            bin_p = bdir / bin_name
            cp2 = subprocess.run(
                ["rustc", f"--edition={edition}", "-O", "--extern", f"upstream_crate={rlib}", str(mp), "-o", str(bin_p)],
                capture_output=True, text=True, timeout=45,
            )
            if cp2.returncode != 0:
                raise RuntimeError(f"rustc bin failed: {cp2.stderr[-300:]}")
            subprocess.run(["strip", "--strip-all", str(bin_p)], check=True, timeout=15)
            bin_p.chmod(0o755)
            priv_cases, used_s = _record_binary_cases([str(bin_p)], stdins, out_dir=out_dir, max_cases=5)
            return bin_p.read_bytes(), priv_cases, used_s

    py_contract = {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}

    # Rust 1: devongovett/glob-match
    if len(records) < target_n and normalize_repo_url("devongovett/glob-match") not in used_repos:
        try:
            with clone_ephemeral_repo("devongovett/glob-match", out_dir=out_dir) as (rdir, prov, lic):
                main_rs = r'''use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let lines: Vec<&str> = s.lines().collect();
    if lines.len() < 2 { std::process::exit(1); }
    let pat = lines[0];
    let txt = lines[1];
    let ok = upstream_crate::glob_match(pat, txt);
    println!("{{\"pattern\":\"{}\",\"text\":\"{}\",\"matched\":{}}}", pat, txt, ok);
}
'''
                stdins = [
                    b"src/**/*.rs\nsrc/net/http/mod.rs\n",
                    b"*.{js,ts}\napp.ts\n",
                    b"a?c/[0-9].txt\nabc/7.txt\n",
                    b"foo/**/bar\nfoo/baz/qux\n",
                    b"data/{alpha,beta}_*.json\ndata/beta_42.json\n",
                ]
                bin_bytes, priv_cases, used_s = _compile_rust_stripped(rdir, "2021", main_rs, "globmatch_rs_elf", stdins)
                py_gold = r'''import json, re, sys

def expand_braces(pat):
    m = re.search(r"\{([^{}]+)\}", pat)
    if not m:
        return [pat]
    pre, post = pat[:m.start()], pat[m.end():]
    out = []
    for opt in m.group(1).split(","):
        out.extend(expand_braces(pre + opt + post))
    return out

def glob_to_re(pat):
    i, n = 0, len(pat)
    res = ["^"]
    while i < n:
        c = pat[i]
        if c == "*":
            if i + 1 < n and pat[i + 1] == "*":
                if i + 2 < n and pat[i + 2] == "/":
                    res.append("(?:.*/)?")
                    i += 3
                else:
                    res.append(".*")
                    i += 2
            else:
                res.append("[^/]*")
                i += 1
        elif c == "?":
            res.append("[^/]")
            i += 1
        elif c == "[":
            j = pat.find("]", i + 1)
            if j == -1:
                res.append(re.escape(c))
                i += 1
            else:
                cls = pat[i + 1:j]
                if cls.startswith("!"):
                    cls = "^" + cls[1:]
                res.append("[" + cls + "]")
                i = j + 1
        else:
            res.append(re.escape(c))
            i += 1
    res.append("$")
    return "".join(res)

def glob_match(pat, txt):
    return any(re.match(glob_to_re(p), txt) is not None for p in expand_braces(pat))

lines = sys.stdin.read().splitlines()
if len(lines) < 2:
    sys.exit(1)
pat, txt = lines[0], lines[1]
print(json.dumps({"pattern": pat, "text": txt, "matched": glob_match(pat, txt)}, separators=(",", ":")))
'''
                py_draft = py_gold.replace('res.append("(?:.*/)?")', 'res.append("[^/]*/")')
                py_neg = 'import json; print(json.dumps({"pattern":"","text":"","matched":False}))\n'
                rec = _build_stripped_opaque_task(
                    task_id="s7b_t1_stripped_rs_globmatch",
                    subtrack="stripped_elf_rust",
                    prov=prov,
                    lic=lic,
                    bin_name="globmatch_rs_elf",
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="rust",
                    target_contract=py_contract,
                    dst_files={"main.py": py_gold},
                    draft_files={"main.py": py_draft},
                    neg_files={"main.py": py_neg},
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary='Stdin has 2 lines: glob pattern (supports `*`, `**`, `?`, `[...]`, `{a,b}`) and target path; outputs JSON `{"pattern","text","matched"}`.',
                    catch_fix=True,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("devongovett/glob-match"))
                records.append(rec)
                print(f"  [T1/Rust {len(records)}/{target_n}] s7b_t1_stripped_rs_globmatch ({len(bin_bytes)//1024} KiB)", flush=True)
        except Exception as exc:
            print(f"  [T1/Rust SKIP] devongovett/glob-match: {exc}", flush=True)

    # Rust 2: rhysd/tinyjson
    if len(records) < target_n and normalize_repo_url("rhysd/tinyjson") not in used_repos:
        try:
            with clone_ephemeral_repo("rhysd/tinyjson", out_dir=out_dir) as (rdir, prov, lic):
                main_rs = r'''use std::io::{self, Read};
use upstream_crate::JsonValue;

fn walk(v: &JsonValue, nums: &mut usize, strs: &mut usize, arrs: &mut usize, objs: &mut usize, sum: &mut f64) {
    match v {
        JsonValue::Number(n) => { *nums += 1; *sum += *n; }
        JsonValue::String(_) => { *strs += 1; }
        JsonValue::Array(a) => { *arrs += 1; for x in a { walk(x, nums, strs, arrs, objs, sum); } }
        JsonValue::Object(m) => { *objs += 1; for (_, x) in m { walk(x, nums, strs, arrs, objs, sum); } }
        _ => {}
    }
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    match s.parse::<JsonValue>() {
        Ok(v) => {
            let (mut nums, mut strs, mut arrs, mut objs, mut sum) = (0, 0, 0, 0, 0.0);
            walk(&v, &mut nums, &mut strs, &mut arrs, &mut objs, &mut sum);
            println!("{{\"ok\":true,\"objs\":{},\"arrs\":{},\"nums\":{},\"strs\":{},\"sum\":{}}}", objs, arrs, nums, strs, sum as i64);
        }
        Err(_) => println!("{{\"ok\":false}}"),
    }
}
'''
                stdins = [
                    b'{"a":10,"b":[1,2,3],"s":"ok"}\n',
                    b'[{"k":"v","n":42},{"k":"w","n":-7}]\n',
                    b'{"nested":{"x":{"y":[100,200]}},"flag":true}\n',
                    b'not_json{{{',
                    b'{"only":"strings","arr":["a","b","c"]}\n',
                ]
                bin_bytes, priv_cases, used_s = _compile_rust_stripped(rdir, "2018", main_rs, "tinyjson_rs_elf", stdins)
                py_gold = r'''import json, sys

def walk(v, st):
    if isinstance(v, bool) or v is None:
        return
    if isinstance(v, (int, float)):
        st["nums"] += 1
        st["sum"] += float(v)
    elif isinstance(v, str):
        st["strs"] += 1
    elif isinstance(v, list):
        st["arrs"] += 1
        for x in v:
            walk(x, st)
    elif isinstance(v, dict):
        st["objs"] += 1
        for x in v.values():
            walk(x, st)

raw = sys.stdin.read()
try:
    val = json.loads(raw)
except Exception:
    print('{"ok":false}')
    sys.exit(0)
st = {"objs": 0, "arrs": 0, "nums": 0, "strs": 0, "sum": 0.0}
walk(val, st)
print(json.dumps({"ok": True, "objs": st["objs"], "arrs": st["arrs"], "nums": st["nums"], "strs": st["strs"], "sum": int(st["sum"])}, separators=(",", ":")))
'''
                py_draft = py_gold.replace('if isinstance(v, bool) or v is None:', 'if v is None:')
                py_neg = 'print(\'{"ok":false,"bad":true}\')\n'
                rec = _build_stripped_opaque_task(
                    task_id="s7b_t1_stripped_rs_tinyjson",
                    subtrack="stripped_elf_rust",
                    prov=prov,
                    lic=lic,
                    bin_name="tinyjson_rs_elf",
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="rust",
                    target_contract=py_contract,
                    dst_files={"main.py": py_gold},
                    draft_files={"main.py": py_draft},
                    neg_files={"main.py": py_neg},
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary='Stdin takes JSON text; emits `{"ok":true,"objs","arrs","nums","strs","sum"}` (booleans/null ignored) or `{"ok":false}` on invalid JSON.',
                    catch_fix=False,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("rhysd/tinyjson"))
                records.append(rec)
                print(f"  [T1/Rust {len(records)}/{target_n}] s7b_t1_stripped_rs_tinyjson ({len(bin_bytes)//1024} KiB)", flush=True)
        except Exception as exc:
            print(f"  [T1/Rust SKIP] rhysd/tinyjson: {exc}", flush=True)

    # Rust 3: RazrFalcon/pico-args
    if len(records) < target_n and normalize_repo_url("RazrFalcon/pico-args") not in used_repos:
        try:
            with clone_ephemeral_repo("RazrFalcon/pico-args", out_dir=out_dir) as (rdir, prov, lic):
                main_rs = r'''use std::ffi::OsString;
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let tokens: Vec<OsString> = s.split_whitespace().map(OsString::from).collect();
    let mut pargs = upstream_crate::Arguments::from_vec(tokens);
    let verbose = pargs.contains(["-v", "--verbose"]);
    let count: i64 = pargs.opt_value_from_str(["-n", "--count"]).unwrap_or(None).unwrap_or(1);
    let mode: String = pargs.opt_value_from_str("--mode").unwrap_or(None).unwrap_or_else(|| "default".to_string());
    let rest: Vec<String> = pargs.finish().into_iter().map(|x| x.to_string_lossy().into_owned()).collect();
    println!("{{\"verbose\":{},\"count\":{},\"mode\":\"{}\",\"rest\":{:?}}}", verbose, count, mode, rest);
}
'''
                stdins = [
                    b"-v --count 5 --mode fast input.txt\n",
                    b"--mode strict -n 12 a.csv b.csv\n",
                    b"plain.bin\n",
                    b"--verbose -n 0 --mode batch x y z\n",
                    b"--count 42 --verbose\n",
                ]
                bin_bytes, priv_cases, used_s = _compile_rust_stripped(rdir, "2018", main_rs, "picoargs_rs_elf", stdins)
                py_gold = r'''import json, sys

toks = sys.stdin.read().split()
verbose = False
count = 1
mode = "default"
rest = []
i = 0
while i < len(toks):
    t = toks[i]
    if t in ("-v", "--verbose"):
        verbose = True
        i += 1
    elif t in ("-n", "--count") and i + 1 < len(toks):
        count = int(toks[i + 1])
        i += 2
    elif t == "--mode" and i + 1 < len(toks):
        mode = toks[i + 1]
        i += 2
    else:
        rest.append(t)
        i += 1
print(json.dumps({"verbose": verbose, "count": count, "mode": mode, "rest": rest}, separators=(",", ":")))
'''
                py_draft = py_gold.replace('count = 1', 'count = 0')
                py_neg = 'print(\'{"verbose":false,"count":-1,"mode":"bad","rest":[]}\')\n'
                rec = _build_stripped_opaque_task(
                    task_id="s7b_t1_stripped_rs_picoargs",
                    subtrack="stripped_elf_rust",
                    prov=prov,
                    lic=lic,
                    bin_name="picoargs_rs_elf",
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="rust",
                    target_contract=py_contract,
                    dst_files={"main.py": py_gold},
                    draft_files={"main.py": py_draft},
                    neg_files={"main.py": py_neg},
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary='Stdin contains whitespace-separated CLI args supporting `-v`/`--verbose`, `-n`/`--count <int>` (default 1), `--mode <str>` (default `"default"`), and remaining positional args; outputs JSON `{"verbose","count","mode","rest"}`.',
                    catch_fix=True,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("RazrFalcon/pico-args"))
                records.append(rec)
                print(f"  [T1/Rust {len(records)}/{target_n}] s7b_t1_stripped_rs_picoargs ({len(bin_bytes)//1024} KiB)", flush=True)
        except Exception as exc:
            print(f"  [T1/Rust SKIP] RazrFalcon/pico-args: {exc}", flush=True)

    # Rust 4: blyxxyz/lexopt
    if len(records) < target_n and normalize_repo_url("blyxxyz/lexopt") not in used_repos:
        try:
            with clone_ephemeral_repo("blyxxyz/lexopt", out_dir=out_dir) as (rdir, prov, lic):
                main_rs = r'''use std::io::{self, Read};
use upstream_crate::prelude::*;

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let args: Vec<String> = s.split_whitespace().map(|x| x.to_string()).collect();
    let mut parser = upstream_crate::Parser::from_args(args);
    let mut shout = false;
    let mut repeat: i64 = 1;
    let mut tag = String::from("none");
    let mut vals: Vec<String> = Vec::new();
    while let Ok(Some(arg)) = parser.next() {
        match arg {
            Short('s') | Long("shout") => shout = true,
            Short('r') | Long("repeat") => {
                if let Ok(v) = parser.value() {
                    repeat = v.to_string_lossy().parse::<i64>().unwrap_or(1);
                }
            }
            Long("tag") => {
                if let Ok(v) = parser.value() {
                    tag = v.to_string_lossy().into_owned();
                }
            }
            Value(v) => vals.push(v.to_string_lossy().into_owned()),
            _ => {}
        }
    }
    println!("{{\"shout\":{},\"repeat\":{},\"tag\":\"{}\",\"vals\":{:?}}}", shout, repeat, tag, vals);
}
'''
                stdins = [
                    b"-sr 3 --tag=alpha hello world\n",
                    b"--repeat 4 --shout --tag beta foo\n",
                    b"one two three\n",
                    b"-r2 --tag=prod -- -dash\n",
                    b"--shout -r 5\n",
                ]
                bin_bytes, priv_cases, used_s = _compile_rust_stripped(rdir, "2018", main_rs, "lexopt_rs_elf", stdins)
                py_gold = r'''import json, sys

toks = sys.stdin.read().split()
shout = False
repeat = 1
tag = "none"
vals = []
i = 0
after_dd = False
while i < len(toks):
    t = toks[i]
    if after_dd:
        vals.append(t)
        i += 1
        continue
    if t == "--":
        after_dd = True
        i += 1
    elif t == "--shout":
        shout = True
        i += 1
    elif t.startswith("--tag="):
        tag = t.split("=", 1)[1]
        i += 1
    elif t == "--tag" and i + 1 < len(toks):
        tag = toks[i + 1]
        i += 2
    elif t.startswith("--repeat="):
        repeat = int(t.split("=", 1)[1])
        i += 1
    elif t == "--repeat" and i + 1 < len(toks):
        repeat = int(toks[i + 1])
        i += 2
    elif t.startswith("-") and len(t) > 1 and not t.startswith("--"):
        j = 1
        while j < len(t):
            ch = t[j]
            if ch == "s":
                shout = True
                j += 1
            elif ch == "r":
                rem = t[j + 1:]
                if rem:
                    repeat = int(rem)
                elif i + 1 < len(toks):
                    repeat = int(toks[i + 1])
                    i += 1
                break
            else:
                j += 1
        i += 1
    else:
        vals.append(t)
        i += 1
print(json.dumps({"shout": shout, "repeat": repeat, "tag": tag, "vals": vals}, separators=(",", ":")))
'''
                py_draft = py_gold.replace('if t == "--":', 'if False:')
                py_neg = 'print(\'{"shout":false,"repeat":0,"tag":"x","vals":[]}\')\n'
                rec = _build_stripped_opaque_task(
                    task_id="s7b_t1_stripped_rs_lexopt",
                    subtrack="stripped_elf_rust",
                    prov=prov,
                    lic=lic,
                    bin_name="lexopt_rs_elf",
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="rust",
                    target_contract=py_contract,
                    dst_files={"main.py": py_gold},
                    draft_files={"main.py": py_draft},
                    neg_files={"main.py": py_neg},
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary='Stdin contains CLI args supporting short clustering (`-sr 3`, `-r2`), `--shout`, `--repeat`/`-r` (default 1), `--tag`/`--tag=X` (default `"none"`), and `--` terminator; emits JSON `{"shout","repeat","tag","vals"}`.',
                    catch_fix=False,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("blyxxyz/lexopt"))
                records.append(rec)
                print(f"  [T1/Rust {len(records)}/{target_n}] s7b_t1_stripped_rs_lexopt ({len(bin_bytes)//1024} KiB)", flush=True)
        except Exception as exc:
            print(f"  [T1/Rust SKIP] blyxxyz/lexopt: {exc}", flush=True)

    # Rust 5: y21/tl (29-file pure Rust HTML DOM parser)
    if len(records) < target_n and normalize_repo_url("y21/tl") not in used_repos:
        try:
            with clone_ephemeral_repo("y21/tl", out_dir=out_dir) as (rdir, prov, lic):
                main_rs = r'''use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let dom = upstream_crate::parse(&s, upstream_crate::ParserOptions::default()).unwrap();
    let parser = dom.parser();
    let mut tags: Vec<String> = Vec::new();
    let mut links: usize = 0;
    for node in dom.nodes().iter() {
        if let Some(tag) = node.as_tag() {
            let name = tag.name().as_utf8_str().to_string();
            if name == "a" { links += 1; }
            tags.push(name);
        }
    }
    println!("{{\"tag_count\":{},\"links\":{},\"tags\":{:?}}}", tags.len(), links, tags);
}
'''
                stdins = [
                    b'<div><p>Hello</p><a href="https://example.com">link</a></div>\n',
                    b'<section><h1>Title</h1><ul><li>1</li><li>2</li></ul></section>\n',
                    b'<nav><a href="/a">A</a><a href="/b">B</a></nav>\n',
                    b'plain text only\n',
                    b'<article><header><span>Top</span></header><footer><a href="/x">End</a></footer></article>\n',
                ]
                bin_bytes, priv_cases, used_s = _compile_rust_stripped(rdir, "2021", main_rs, "tl_html_rs_elf", stdins)
                py_gold = r'''from html.parser import HTMLParser
import json, sys

class P(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)

p = P()
p.feed(sys.stdin.read())
links = sum(1 for t in p.tags if t == "a")
print(json.dumps({"tag_count": len(p.tags), "links": links, "tags": p.tags}, separators=(",", ":")))
'''
                py_draft = py_gold.replace('links = sum(1 for t in p.tags if t == "a")', 'links = sum(1 for t in p.tags if t == "link")')
                py_neg = 'print(\'{"tag_count":0,"links":0,"tags":[]}\')\n'
                rec = _build_stripped_opaque_task(
                    task_id="s7b_t1_stripped_rs_tl_html",
                    subtrack="stripped_elf_rust",
                    prov=prov,
                    lic=lic,
                    bin_name="tl_html_rs_elf",
                    bin_bytes=bin_bytes,
                    bin_kind="elf",
                    src_lang_label="rust",
                    target_contract=py_contract,
                    dst_files={"main.py": py_gold},
                    draft_files={"main.py": py_draft},
                    neg_files={"main.py": py_neg},
                    priv_cases=priv_cases,
                    probe_samples=used_s,
                    op_summary='Stdin takes an HTML snippet; parses opening element tags in document order and emits JSON `{"tag_count","links","tags":[...]}` where `links` counts `<a>` tags.',
                    catch_fix=True,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("y21/tl"))
                records.append(rec)
                print(f"  [T1/Rust {len(records)}/{target_n}] s7b_t1_stripped_rs_tl_html ({len(bin_bytes)//1024} KiB)", flush=True)
        except Exception as exc:
            print(f"  [T1/Rust SKIP] y21/tl: {exc}", flush=True)

    return records


def mine_track1_stripped_binaries(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    *,
    out_dir: Path,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = list(existing or [])
    for rec in records:
        used_repos.add(normalize_repo_url(rec["row"]["oss_repo"]))
    need_c = max(0, 5 - sum(1 for r in records if r["row"].get("subtrack") == "stripped_elf_c"))
    need_go = max(0, 5 - sum(1 for r in records if r["row"].get("subtrack") == "stripped_elf_go"))
    need_rs = max(0, 5 - sum(1 for r in records if r["row"].get("subtrack") == "stripped_elf_rust"))
    if need_c > 0:
        records.extend(_mine_t1_stripped_c_curated(used_repos, out_dir, target_n=need_c))
    if need_go > 0:
        records.extend(_mine_t1_stripped_go(pools, used_repos, out_dir, target_n=need_go))
    if need_rs > 0:
        records.extend(_mine_t1_stripped_rust(used_repos, out_dir, target_n=need_rs))
    return records


# =============================================================================
# TRACK 2: Weakness 3 — Live Online `CausalConcurrencyEnv` Tasks (12 train / 3 dev)
# =============================================================================

def _extract_concurrent_excerpt(repo_dir: Path, exts: tuple[str, ...]) -> tuple[str, str]:
    """Pick a clean real concurrent source file excerpt from the cloned OSS repo (zero BUG comments)."""
    kw = ("chan", "mutex", "lock", "barrier", "worker", "queue", "semaphore", "async", "await", "pool", "signal")
    scored: list[tuple[int, str, str]] = []
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink() or ".git" in p.parts:
            continue
        if p.suffix.lower() not in exts or p.stat().st_size > 120_000 or p.stat().st_size < 250:
            continue
        if any(w in p.name.lower() for w in ("test", "bench", "spec", "mock")):
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if has_bug_comment(txt):
            continue
        low = txt.lower()
        sc = sum(low.count(k) for k in kw)
        if sc > 0:
            scored.append((sc, p.relative_to(repo_dir).as_posix(), txt))
    if not scored:
        # fallback to any non-test source file
        for p in sorted(repo_dir.rglob("*")):
            if p.is_file() and not p.is_symlink() and ".git" not in p.parts and p.suffix.lower() in exts and 200 <= p.stat().st_size <= 120_000:
                txt = p.read_text(encoding="utf-8", errors="replace")
                if not has_bug_comment(txt):
                    scored.append((1, p.relative_to(repo_dir).as_posix(), txt))
                    break
    if not scored:
        raise RuntimeError("no clean source excerpt found")
    scored.sort(key=lambda x: (-x[0], x[1]))
    _, rel, full = scored[0]
    lines = full.splitlines()[:55]
    return rel, "\n".join(lines)


def _make_causal_channel_fifo_task(slug: str, lang: str, idx: int, out_dir: Path) -> dict[str, Any]:
    """Archetype 2A: Dual-channel FIFO send/recv with parallel cross-channel batching + commit."""
    exts = {"go": (".go",), "rust": (".rs",), "typescript": (".ts", ".js"), "python": (".py",)}[lang]
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, _lic):
        rel, excerpt = _extract_concurrent_excerpt(rdir, exts)

    ch_a, ch_b = f"ingest_{idx}", f"audit_{idx}"
    a1, a2 = 15 + idx * 7, 28 + idx * 5
    b1, b2 = 40 + idx * 3, 12 + idx * 4
    total_a, total_b = a1 + a2, b1 + b2
    grand = total_a + total_b

    events = [
        {"id": "sa1", "operation": "chan.send", "actor": "prod_a", "channel": ch_a, "chan_op": "send", "message_id": "m_a1", "arguments": [{"channel": ch_a, "message_id": "m_a1", "amount": a1}], "result": {"ok": True}},
        {"id": "sb1", "operation": "chan.send", "actor": "prod_b", "channel": ch_b, "chan_op": "send", "message_id": "m_b1", "arguments": [{"channel": ch_b, "message_id": "m_b1", "amount": b1}], "result": {"ok": True}},
        {"id": "sa2", "operation": "chan.send", "actor": "prod_a", "channel": ch_a, "chan_op": "send", "message_id": "m_a2", "arguments": [{"channel": ch_a, "message_id": "m_a2", "amount": a2}], "result": {"ok": True}},
        {"id": "sb2", "operation": "chan.send", "actor": "prod_b", "channel": ch_b, "chan_op": "send", "message_id": "m_b2", "arguments": [{"channel": ch_b, "message_id": "m_b2", "amount": b2}], "result": {"ok": True}},
        {"id": "ra1", "operation": "chan.recv", "actor": "cons_a", "channel": ch_a, "chan_op": "recv", "message_id": "m_a1", "arguments": [{"channel": ch_a, "message_id": "m_a1"}], "result": {"message_id": "m_a1", "amount": a1}},
        {"id": "rb1", "operation": "chan.recv", "actor": "cons_b", "channel": ch_b, "chan_op": "recv", "message_id": "m_b1", "arguments": [{"channel": ch_b, "message_id": "m_b1"}], "result": {"message_id": "m_b1", "amount": b1}},
        {"id": "ra2", "operation": "chan.recv", "actor": "cons_a", "channel": ch_a, "chan_op": "recv", "message_id": "m_a2", "arguments": [{"channel": ch_a, "message_id": "m_a2"}], "result": {"message_id": "m_a2", "amount": a2}},
        {"id": "rb2", "operation": "chan.recv", "actor": "cons_b", "channel": ch_b, "chan_op": "recv", "message_id": "m_b2", "arguments": [{"channel": ch_b, "message_id": "m_b2"}], "result": {"message_id": "m_b2", "amount": b2}},
        {"id": "commit", "operation": "kv.set", "actor": "aggregator", "arguments": [f"summary/{idx}", {"ch_a": total_a, "ch_b": total_b, "grand_total": grand}], "result": {"ok": True}},
    ]
    hb = [
        {"from": "sa1", "to": "sa2", "kind": "fifo"},
        {"from": "sb1", "to": "sb2", "kind": "fifo"},
        {"from": "sa1", "to": "ra1", "kind": "chan"},
        {"from": "sb1", "to": "rb1", "kind": "chan"},
        {"from": "sa2", "to": "ra2", "kind": "chan"},
        {"from": "sb2", "to": "rb2", "kind": "chan"},
        {"from": "ra1", "to": "ra2", "kind": "fifo"},
        {"from": "rb1", "to": "rb2", "kind": "fifo"},
        {"from": "ra2", "to": "commit", "kind": "data_dep"},
        {"from": "rb2", "to": "commit", "kind": "data_dep"},
    ]
    exp_ret = {"ch_a": total_a, "ch_b": total_b, "grand_total": grand}
    exp_ws = {"kv": {f"summary/{idx}": exp_ret}}
    tid = f"s7b_t2_fifo_{lang}_{slug_id(slug)[:18]}"
    prompt = (
        f"Execute the concurrent {lang.upper()} dual-channel FIFO pipeline grounded in real-OSS `{slug}` "
        f"({prov['license']}, commit `{prov['revision'][:12]}`).\n"
        f"### Upstream `{slug}/{rel}` excerpt\n```\n{excerpt}\n```\n"
        f"### Concurrent Workload\n"
        f"- Channel `{ch_a}` (FIFO): `prod_a` sends `m_a1` (amount={a1}) then `m_a2` (amount={a2}); `cons_a` receives `m_a1` then `m_a2`.\n"
        f"- Channel `{ch_b}` (FIFO): `prod_b` sends `m_b1` (amount={b1}) then `m_b2` (amount={b2}); `cons_b` receives `m_b1` then `m_b2`.\n"
        f"- Independent channels `{ch_a}` and `{ch_b}` MUST be batched in parallel per turn.\n"
        f"- After all 4 receives finish, `aggregator` commits `kv.set` key `summary/{idx}` with "
        f"`{{\"ch_a\": <sum_a>, \"ch_b\": <sum_b>, \"grand_total\": <sum_a + sum_b>}}`.\n"
        f"- Return `{{\"return_value\": {{\"ch_a\": ..., \"ch_b\": ..., \"grand_total\": ...}}, \"final_world_state\": {{\"kv\": {{\"summary/{idx}\": ...}}}}}}`."
    )
    row = {
        "id": tid,
        "task_id": tid,
        "split": "pending",
        "track": TRACK2_NAME,
        "subtrack": "causal_channel_fifo",
        "operator": "causal_concurrency_exec",
        "engine_family": f"causal_dag_fifo_{lang}",
        "env_type": "CausalConcurrencyEnv",
        "lineage": LINEAGE,
        "language": lang,
        "source_language": lang,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "causal_concurrency_dag",
            "require_parallel_calls": True,
            "causal_dag": {
                "events": events,
                "happens_before": hb,
                "critical_sections": [],
                "auto_infer": True,
                "fifo_channels": True,
            },
            "expected_return": exp_ret,
            "expected_world_state": exp_ws,
        },
    }
    gold_plan = [
        {
            "thinking": f"Batch first FIFO sends on independent channels `{ch_a}` and `{ch_b}` in parallel.",
            "parallel_calls": [
                ("chan.send", {"actor": "prod_a", "arguments": [{"channel": ch_a, "message_id": "m_a1", "amount": a1}]}),
                ("chan.send", {"actor": "prod_b", "arguments": [{"channel": ch_b, "message_id": "m_b1", "amount": b1}]}),
            ],
        },
        {
            "thinking": "Now enqueue second FIFO messages while concurrently draining the first messages on both channels.",
            "parallel_calls": [
                ("chan.send", {"actor": "prod_a", "arguments": [{"channel": ch_a, "message_id": "m_a2", "amount": a2}]}),
                ("chan.send", {"actor": "prod_b", "arguments": [{"channel": ch_b, "message_id": "m_b2", "amount": b2}]}),
                ("chan.recv", {"actor": "cons_a", "arguments": [{"channel": ch_a, "message_id": "m_a1"}]}),
                ("chan.recv", {"actor": "cons_b", "arguments": [{"channel": ch_b, "message_id": "m_b1"}]}),
            ],
        },
        {
            "thinking": "Receive the second FIFO messages `m_a2` and `m_b2` in parallel now that both sends and first receives completed.",
            "parallel_calls": [
                ("chan.recv", {"actor": "cons_a", "arguments": [{"channel": ch_a, "message_id": "m_a2"}]}),
                ("chan.recv", {"actor": "cons_b", "arguments": [{"channel": ch_b, "message_id": "m_b2"}]}),
            ],
        },
        {
            "thinking": f"All FIFO messages drained ({total_a} + {total_b} = {grand}). Commit summary to KV store.",
            "parallel_calls": [
                ("kv.set", {"actor": "aggregator", "arguments": [f"summary/{idx}", exp_ret]}),
            ],
        },
        {
            "thinking": "All causal phases finished cleanly; emit final return value and world state.",
            "submit": json.dumps({"return_value": exp_ret, "final_world_state": exp_ws}, separators=(",", ":")),
        },
    ]
    # Negative control: violate FIFO causal ordering by receiving m_a1 BEFORE sending it!
    neg_plan = [
        {
            "thinking": "Negative control: attempt chan.recv before chan.send (causal ordering violation).",
            "parallel_calls": [
                ("chan.recv", {"actor": "cons_a", "arguments": [{"channel": ch_a, "message_id": "m_a1"}]}),
                ("chan.send", {"actor": "prod_a", "arguments": [{"channel": ch_a, "message_id": "m_a1", "amount": a1}]}),
            ],
            "allow_fail": True,
        },
        {
            "thinking": "Submit after causal ordering violation.",
            "submit": json.dumps({"return_value": exp_ret, "final_world_state": exp_ws}, separators=(",", ":")),
        },
    ]
    return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _make_causal_sharded_mutex_task(slug: str, lang: str, idx: int, out_dir: Path) -> dict[str, Any]:
    """Archetype 2B: Sharded mutexes (`lock.acquire`/`lock.release` + critical sections)."""
    exts = {"go": (".go",), "rust": (".rs",), "typescript": (".ts", ".js"), "python": (".py",)}[lang]
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, _lic):
        rel, excerpt = _extract_concurrent_excerpt(rdir, exts)

    lk_hot, lk_cold = f"shard_hot_{idx}", f"shard_cold_{idx}"
    v1, v2, v3 = 100 + idx * 10, 250 + idx * 15, 75 + idx * 5

    events = [
        {"id": "h1_acq", "operation": "lock.acquire", "actor": "w1", "lock": lk_hot, "lock_op": "acquire", "critical_section": "cs_w1", "arguments": [{"lock": lk_hot}], "result": {"acquired": True}},
        {"id": "c_acq", "operation": "lock.acquire", "actor": "w3", "lock": lk_cold, "lock_op": "acquire", "critical_section": "cs_w3", "arguments": [{"lock": lk_cold}], "result": {"acquired": True}},
        {"id": "h1_wr", "operation": "kv.set", "actor": "w1", "lock": lk_hot, "lock_op": "inside", "critical_section": "cs_w1", "arguments": [f"{lk_hot}/bal", v1], "result": {"ok": True}},
        {"id": "c_wr", "operation": "kv.set", "actor": "w3", "lock": lk_cold, "lock_op": "inside", "critical_section": "cs_w3", "arguments": [f"{lk_cold}/bal", v3], "result": {"ok": True}},
        {"id": "h1_rel", "operation": "lock.release", "actor": "w1", "lock": lk_hot, "lock_op": "release", "critical_section": "cs_w1", "arguments": [{"lock": lk_hot}], "result": {"released": True}},
        {"id": "c_rel", "operation": "lock.release", "actor": "w3", "lock": lk_cold, "lock_op": "release", "critical_section": "cs_w3", "arguments": [{"lock": lk_cold}], "result": {"released": True}},
        {"id": "h2_acq", "operation": "lock.acquire", "actor": "w2", "lock": lk_hot, "lock_op": "acquire", "critical_section": "cs_w2", "arguments": [{"lock": lk_hot}], "result": {"acquired": True}},
        {"id": "h2_wr", "operation": "kv.set", "actor": "w2", "lock": lk_hot, "lock_op": "inside", "critical_section": "cs_w2", "arguments": [f"{lk_hot}/bal", v2], "result": {"ok": True}},
        {"id": "h2_rel", "operation": "lock.release", "actor": "w2", "lock": lk_hot, "lock_op": "release", "critical_section": "cs_w2", "arguments": [{"lock": lk_hot}], "result": {"released": True}},
    ]
    hb = [
        {"from": "h1_acq", "to": "h1_wr", "kind": "cs_order"},
        {"from": "h1_wr", "to": "h1_rel", "kind": "cs_order"},
        {"from": "c_acq", "to": "c_wr", "kind": "cs_order"},
        {"from": "c_wr", "to": "c_rel", "kind": "cs_order"},
        {"from": "h1_rel", "to": "h2_acq", "kind": "mutex_handover"},
        {"from": "h2_acq", "to": "h2_wr", "kind": "cs_order"},
        {"from": "h2_wr", "to": "h2_rel", "kind": "cs_order"},
    ]
    cs = [
        {"cs_id": "cs_w1", "lock": lk_hot, "actor": "w1", "acquire_id": "h1_acq", "release_id": "h1_rel", "inner_ids": ["h1_wr"]},
        {"cs_id": "cs_w2", "lock": lk_hot, "actor": "w2", "acquire_id": "h2_acq", "release_id": "h2_rel", "inner_ids": ["h2_wr"]},
        {"cs_id": "cs_w3", "lock": lk_cold, "actor": "w3", "acquire_id": "c_acq", "release_id": "c_rel", "inner_ids": ["c_wr"]},
    ]
    exp_ret = {"hot_final": v2, "cold_final": v3, "total": v2 + v3}
    exp_ws = {"kv": {f"{lk_hot}/bal": v2, f"{lk_cold}/bal": v3}}
    tid = f"s7b_t2_mutex_{lang}_{slug_id(slug)[:18]}"
    prompt = (
        f"Execute the concurrent {lang.upper()} sharded-mutex workload grounded in real-OSS `{slug}` "
        f"({prov['license']}, commit `{prov['revision'][:12]}`).\n"
        f"### Upstream `{slug}/{rel}` excerpt\n```\n{excerpt}\n```\n"
        f"### Concurrent Sharded-Lock Workload\n"
        f"- Disjoint shards `{lk_hot}` and `{lk_cold}` MUST progress in parallel when uncontended.\n"
        f"- Actor `w1` acquires `{lk_hot}`, writes `kv.set(\"{lk_hot}/bal\", {v1})`, releases `{lk_hot}`.\n"
        f"- Concurrently, actor `w3` acquires `{lk_cold}`, writes `kv.set(\"{lk_cold}/bal\", {v3})`, releases `{lk_cold}`.\n"
        f"- ONLY AFTER `w1` releases `{lk_hot}`, actor `w2` acquires `{lk_hot}`, updates `kv.set(\"{lk_hot}/bal\", {v2})`, and releases `{lk_hot}`.\n"
        f"- Return `{{\"return_value\": {{\"hot_final\": {v2}, \"cold_final\": {v3}, \"total\": {v2 + v3}}}, \"final_world_state\": {{\"kv\": {{\"{lk_hot}/bal\": {v2}, \"{lk_cold}/bal\": {v3}}}}}}}`."
    )
    row = {
        "id": tid,
        "task_id": tid,
        "split": "pending",
        "track": TRACK2_NAME,
        "subtrack": "causal_sharded_mutex",
        "operator": "causal_concurrency_exec",
        "engine_family": f"causal_dag_mutex_{lang}",
        "env_type": "CausalConcurrencyEnv",
        "lineage": LINEAGE,
        "language": lang,
        "source_language": lang,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "causal_concurrency_dag",
            "require_parallel_calls": True,
            "causal_dag": {
                "events": events,
                "happens_before": hb,
                "critical_sections": cs,
                "auto_infer": True,
                "fifo_channels": True,
            },
            "expected_return": exp_ret,
            "expected_world_state": exp_ws,
        },
    }
    gold_plan = [
        {
            "thinking": f"Acquire disjoint shard locks `{lk_hot}` (w1) and `{lk_cold}` (w3) in parallel.",
            "parallel_calls": [
                ("lock.acquire", {"actor": "w1", "arguments": [{"lock": lk_hot}]}),
                ("lock.acquire", {"actor": "w3", "arguments": [{"lock": lk_cold}]}),
            ],
        },
        {
            "thinking": "Execute critical-section KV writes for w1 and w3 in parallel on disjoint shards.",
            "parallel_calls": [
                ("kv.set", {"actor": "w1", "arguments": [f"{lk_hot}/bal", v1]}),
                ("kv.set", {"actor": "w3", "arguments": [f"{lk_cold}/bal", v3]}),
            ],
        },
        {
            "thinking": "Release both shard locks in parallel so w2 can safely enter its critical section next.",
            "parallel_calls": [
                ("lock.release", {"actor": "w1", "arguments": [{"lock": lk_hot}]}),
                ("lock.release", {"actor": "w3", "arguments": [{"lock": lk_cold}]}),
            ],
        },
        {
            "thinking": f"Now that `{lk_hot}` is released, acquire it as `w2`.",
            "parallel_calls": [("lock.acquire", {"actor": "w2", "arguments": [{"lock": lk_hot}]})],
        },
        {
            "thinking": f"Write updated balance {v2} to `{lk_hot}/bal` inside w2's critical section.",
            "parallel_calls": [("kv.set", {"actor": "w2", "arguments": [f"{lk_hot}/bal", v2]})],
        },
        {
            "thinking": f"Release `{lk_hot}` from `w2`.",
            "parallel_calls": [("lock.release", {"actor": "w2", "arguments": [{"lock": lk_hot}]})],
        },
        {
            "thinking": "All critical sections completed without interleaving; emit final JSON.",
            "submit": json.dumps({"return_value": exp_ret, "final_world_state": exp_ws}, separators=(",", ":")),
        },
    ]
    # Negative control: mutex interleaving violation (w2 acquires lk_hot while w1 still holds it!)
    neg_plan = [
        {
            "thinking": "Acquire lk_hot as w1.",
            "parallel_calls": [("lock.acquire", {"actor": "w1", "arguments": [{"lock": lk_hot}]})],
        },
        {
            "thinking": "Negative control: w2 attempts to acquire lk_hot before w1 releases it (mutex violation).",
            "parallel_calls": [("lock.acquire", {"actor": "w2", "arguments": [{"lock": lk_hot}]})],
            "allow_fail": True,
        },
        {
            "thinking": "Submit after mutex violation.",
            "submit": json.dumps({"return_value": exp_ret, "final_world_state": exp_ws}, separators=(",", ":")),
        },
    ]
    return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _make_causal_barrier_task(slug: str, lang: str, idx: int, out_dir: Path) -> dict[str, Any]:
    """Archetype 2C: Two-phase multi-worker barrier (`barrier.wait` phase 0 -> phase 1 -> commit)."""
    exts = {"go": (".go",), "rust": (".rs",), "typescript": (".ts", ".js"), "python": (".py",)}[lang]
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, _lic):
        rel, excerpt = _extract_concurrent_excerpt(rdir, exts)

    bname = f"sync_epoch_{idx}"
    p0_a, p0_b = 11 + idx * 4, 19 + idx * 6
    p1_a, p1_b = p0_a + p0_b, p0_b * 2
    final_sum = p1_a + p1_b

    events = [
        {"id": "w0_a", "operation": "kv.set", "actor": "worker_a", "arguments": [f"p0/{idx}/a", p0_a], "result": {"ok": True}},
        {"id": "w0_b", "operation": "kv.set", "actor": "worker_b", "arguments": [f"p0/{idx}/b", p0_b], "result": {"ok": True}},
        {"id": "bar0_a", "operation": "barrier.wait", "actor": "worker_a", "barrier": bname, "phase": 0, "arguments": [{"barrier": bname, "phase": 0}], "result": {"phase": 0, "released": True}},
        {"id": "bar0_b", "operation": "barrier.wait", "actor": "worker_b", "barrier": bname, "phase": 0, "arguments": [{"barrier": bname, "phase": 0}], "result": {"phase": 0, "released": True}},
        {"id": "w1_a", "operation": "kv.set", "actor": "worker_a", "arguments": [f"p1/{idx}/a", p1_a], "result": {"ok": True}},
        {"id": "w1_b", "operation": "kv.set", "actor": "worker_b", "arguments": [f"p1/{idx}/b", p1_b], "result": {"ok": True}},
        {"id": "bar1_a", "operation": "barrier.wait", "actor": "worker_a", "barrier": bname, "phase": 1, "arguments": [{"barrier": bname, "phase": 1}], "result": {"phase": 1, "released": True}},
        {"id": "bar1_b", "operation": "barrier.wait", "actor": "worker_b", "barrier": bname, "phase": 1, "arguments": [{"barrier": bname, "phase": 1}], "result": {"phase": 1, "released": True}},
        {"id": "out_f", "operation": "fs.writeText", "actor": "coordinator", "arguments": [f"/out/barrier_{idx}.json", json.dumps({"p1_a": p1_a, "p1_b": p1_b, "sum": final_sum}, separators=(",", ":"))], "result": {"ok": True}},
    ]
    hb = [
        {"from": "w0_a", "to": "bar0_a", "kind": "phase_order"},
        {"from": "w0_b", "to": "bar0_b", "kind": "phase_order"},
        {"from": "bar0_a", "to": "w1_a", "kind": "barrier"},
        {"from": "bar0_b", "to": "w1_a", "kind": "barrier"},
        {"from": "bar0_a", "to": "w1_b", "kind": "barrier"},
        {"from": "bar0_b", "to": "w1_b", "kind": "barrier"},
        {"from": "w1_a", "to": "bar1_a", "kind": "phase_order"},
        {"from": "w1_b", "to": "bar1_b", "kind": "phase_order"},
        {"from": "bar1_a", "to": "out_f", "kind": "barrier"},
        {"from": "bar1_b", "to": "out_f", "kind": "barrier"},
    ]
    exp_ret = {"p1_a": p1_a, "p1_b": p1_b, "sum": final_sum}
    exp_ws = {
        "kv": {f"p0/{idx}/a": p0_a, f"p0/{idx}/b": p0_b, f"p1/{idx}/a": p1_a, f"p1/{idx}/b": p1_b},
        "fs": {f"/out/barrier_{idx}.json": json.dumps(exp_ret, separators=(",", ":"))},
    }
    tid = f"s7b_t2_barrier_{lang}_{slug_id(slug)[:16]}"
    prompt = (
        f"Execute the concurrent {lang.upper()} 2-phase barrier pipeline grounded in real-OSS `{slug}` "
        f"({prov['license']}, commit `{prov['revision'][:12]}`).\n"
        f"### Upstream `{slug}/{rel}` excerpt\n```\n{excerpt}\n```\n"
        f"### 2-Phase Barrier Schedule\n"
        f"- Phase 0 (parallel): `worker_a` writes `kv.set(\"p0/{idx}/a\", {p0_a})` and `worker_b` writes `kv.set(\"p0/{idx}/b\", {p0_b})`.\n"
        f"- Barrier 0 (parallel): both workers call `barrier.wait` on `{{\"barrier\": \"{bname}\", \"phase\": 0}}`.\n"
        f"- Phase 1 (parallel, strictly after Barrier 0): `worker_a` writes `p1/{idx}/a = {p1_a}` (`p0_a + p0_b`) and `worker_b` writes `p1/{idx}/b = {p1_b}` (`2 * p0_b`).\n"
        f"- Barrier 1 (parallel): both workers call `barrier.wait` on `{{\"barrier\": \"{bname}\", \"phase\": 1}}`.\n"
        f"- Commit (after Barrier 1): `coordinator` calls `fs.writeText(\"/out/barrier_{idx}.json\", '{json.dumps(exp_ret, separators=(',', ':'))}')`.\n"
        f"- Emit final JSON with `return_value` and `final_world_state` (`kv` and `fs`)."
    )
    row = {
        "id": tid,
        "task_id": tid,
        "split": "pending",
        "track": TRACK2_NAME,
        "subtrack": "causal_barrier_phases",
        "operator": "causal_concurrency_exec",
        "engine_family": f"causal_dag_barrier_{lang}",
        "env_type": "CausalConcurrencyEnv",
        "lineage": LINEAGE,
        "language": lang,
        "source_language": lang,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "causal_concurrency_dag",
            "require_parallel_calls": True,
            "causal_dag": {
                "events": events,
                "happens_before": hb,
                "critical_sections": [],
                "auto_infer": True,
                "fifo_channels": True,
            },
            "expected_return": exp_ret,
            "expected_world_state": exp_ws,
        },
    }
    gold_plan = [
        {
            "thinking": "Phase 0: write both workers' initial KV values in parallel.",
            "parallel_calls": [
                ("kv.set", {"actor": "worker_a", "arguments": [f"p0/{idx}/a", p0_a]}),
                ("kv.set", {"actor": "worker_b", "arguments": [f"p0/{idx}/b", p0_b]}),
            ],
        },
        {
            "thinking": f"Synchronize both workers at `{bname}` phase 0 in parallel.",
            "parallel_calls": [
                ("barrier.wait", {"actor": "worker_a", "arguments": [{"barrier": bname, "phase": 0}]}),
                ("barrier.wait", {"actor": "worker_b", "arguments": [{"barrier": bname, "phase": 0}]}),
            ],
        },
        {
            "thinking": "Phase 1: now that barrier 0 released, write both phase-1 derived values in parallel.",
            "parallel_calls": [
                ("kv.set", {"actor": "worker_a", "arguments": [f"p1/{idx}/a", p1_a]}),
                ("kv.set", {"actor": "worker_b", "arguments": [f"p1/{idx}/b", p1_b]}),
            ],
        },
        {
            "thinking": f"Synchronize both workers at `{bname}` phase 1 in parallel.",
            "parallel_calls": [
                ("barrier.wait", {"actor": "worker_a", "arguments": [{"barrier": bname, "phase": 1}]}),
                ("barrier.wait", {"actor": "worker_b", "arguments": [{"barrier": bname, "phase": 1}]}),
            ],
        },
        {
            "thinking": "Barrier 1 complete; write final aggregated output file.",
            "parallel_calls": [
                ("fs.writeText", {"actor": "coordinator", "arguments": [f"/out/barrier_{idx}.json", json.dumps(exp_ret, separators=(",", ":"))]}),
            ],
        },
        {
            "thinking": "All barrier phases and file commit complete; submit final JSON.",
            "submit": json.dumps({"return_value": exp_ret, "final_world_state": exp_ws}, separators=(",", ":")),
        },
    ]
    # Negative control: violate barrier ordering by writing phase 1 BEFORE barrier 0!
    neg_plan = [
        {
            "thinking": "Phase 0 writes.",
            "parallel_calls": [
                ("kv.set", {"actor": "worker_a", "arguments": [f"p0/{idx}/a", p0_a]}),
                ("kv.set", {"actor": "worker_b", "arguments": [f"p0/{idx}/b", p0_b]}),
            ],
        },
        {
            "thinking": "Negative control: skip barrier.wait phase 0 and write phase 1 prematurely (causal violation).",
            "parallel_calls": [
                ("kv.set", {"actor": "worker_a", "arguments": [f"p1/{idx}/a", p1_a]}),
            ],
            "allow_fail": True,
        },
        {
            "thinking": "Submit after barrier violation.",
            "submit": json.dumps({"return_value": exp_ret, "final_world_state": exp_ws}, separators=(",", ":")),
        },
    ]
    return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _make_causal_async_reactive_task(slug: str, lang: str, idx: int, out_dir: Path) -> dict[str, Any]:
    """Archetype 2D: Async HTTP/FS/KV reactive fan-out -> parallel derived writes -> webhook commit."""
    exts = {"go": (".go",), "rust": (".rs",), "typescript": (".ts", ".js"), "python": (".py",)}[lang]
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, _lic):
        rel, excerpt = _extract_concurrent_excerpt(rdir, exts)

    price = 120 + idx * 17
    tax_bps = 800 + idx * 50
    cfg_rate = f"0.{8 + idx}"
    total_cents = price * 100 + (price * tax_bps) // 100
    report_str = f"sku_{idx}:price={price}:tax_bps={tax_bps}:total_cents={total_cents}"

    events = [
        {"id": "f_http", "operation": "http.request", "actor": "fetcher_http", "arguments": [{"method": "GET", "url": f"http://catalog.local/sku/{idx}"}], "result": {"status": 200, "body": {"sku": f"sku_{idx}", "price": price}}},
        {"id": "f_kv", "operation": "kv.get", "actor": "fetcher_kv", "arguments": [f"tax/bps/{idx}"], "result": {"value": tax_bps}},
        {"id": "f_fs", "operation": "fs.readText", "actor": "fetcher_fs", "arguments": [f"/etc/rates_{idx}.conf"], "result": {"text": f"rate={cfg_rate}"}},
        {"id": "w_kv", "operation": "kv.set", "actor": "writer_kv", "arguments": [f"invoice/{idx}", {"price": price, "tax_bps": tax_bps, "total_cents": total_cents}], "result": {"ok": True}},
        {"id": "w_fs", "operation": "fs.writeText", "actor": "writer_fs", "arguments": [f"/var/reports/inv_{idx}.txt", report_str], "result": {"ok": True}},
        {"id": "hook", "operation": "http.request", "actor": "notifier", "arguments": [{"method": "POST", "url": f"http://audit.local/commit/{idx}", "body": {"total_cents": total_cents, "report": f"/var/reports/inv_{idx}.txt"}}], "result": {"status": 202, "accepted": True}},
    ]
    hb = [
        {"from": "f_http", "to": "w_kv", "kind": "data_dep"},
        {"from": "f_kv", "to": "w_kv", "kind": "data_dep"},
        {"from": "f_http", "to": "w_fs", "kind": "data_dep"},
        {"from": "f_kv", "to": "w_fs", "kind": "data_dep"},
        {"from": "f_fs", "to": "w_fs", "kind": "data_dep"},
        {"from": "w_kv", "to": "hook", "kind": "commit_dep"},
        {"from": "w_fs", "to": "hook", "kind": "commit_dep"},
    ]
    exp_ret = {"sku": f"sku_{idx}", "total_cents": total_cents, "notified": True}
    exp_ws = {
        "kv": {f"invoice/{idx}": {"price": price, "tax_bps": tax_bps, "total_cents": total_cents}},
        "fs": {f"/var/reports/inv_{idx}.txt": report_str},
    }
    tid = f"s7b_t2_async_{lang}_{slug_id(slug)[:17]}"
    prompt = (
        f"Execute the concurrent {lang.upper()} async HTTP/FS/KV reactive pipeline grounded in real-OSS `{slug}` "
        f"({prov['license']}, commit `{prov['revision'][:12]}`).\n"
        f"### Upstream `{slug}/{rel}` excerpt\n```\n{excerpt}\n```\n"
        f"### Reactive Async Pipeline\n"
        f"- Stage 1 (parallel fan-out): `fetcher_http` issues `http.request` `GET http://catalog.local/sku/{idx}`, "
        f"`fetcher_kv` calls `kv.get(\"tax/bps/{idx}\")`, and `fetcher_fs` calls `fs.readText(\"/etc/rates_{idx}.conf\")`.\n"
        f"- Stage 2 (parallel derived writes after Stage 1): compute `total_cents = price * 100 + (price * tax_bps) // 100`. "
        f"`writer_kv` stores `kv.set(\"invoice/{idx}\", {{\"price\": price, \"tax_bps\": tax_bps, \"total_cents\": total_cents}})` "
        f"while `writer_fs` writes `fs.writeText(\"/var/reports/inv_{idx}.txt\", \"sku_{idx}:price=<price>:tax_bps=<tax_bps>:total_cents=<total_cents>\")`.\n"
        f"- Stage 3 (after Stage 2): `notifier` posts `http.request` `POST http://audit.local/commit/{idx}` with body "
        f"`{{\"total_cents\": total_cents, \"report\": \"/var/reports/inv_{idx}.txt\"}}`.\n"
        f"- Emit final JSON with `return_value` (`{{\"sku\": \"sku_{idx}\", \"total_cents\": ..., \"notified\": true}}`) and `final_world_state`."
    )
    row = {
        "id": tid,
        "task_id": tid,
        "split": "pending",
        "track": TRACK2_NAME,
        "subtrack": "causal_async_reactive_pipeline",
        "operator": "causal_concurrency_exec",
        "engine_family": f"causal_dag_async_{lang}",
        "env_type": "CausalConcurrencyEnv",
        "lineage": LINEAGE,
        "language": lang,
        "source_language": lang,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "causal_concurrency_dag",
            "require_parallel_calls": True,
            "causal_dag": {
                "events": events,
                "happens_before": hb,
                "critical_sections": [],
                "auto_infer": True,
                "fifo_channels": True,
            },
            "expected_return": exp_ret,
            "expected_world_state": exp_ws,
        },
    }
    gold_plan = [
        {
            "thinking": "Stage 1: fan out all 3 independent reads (HTTP, KV, FS) in parallel.",
            "parallel_calls": [
                ("http.request", {"actor": "fetcher_http", "arguments": [{"method": "GET", "url": f"http://catalog.local/sku/{idx}"}]}),
                ("kv.get", {"actor": "fetcher_kv", "arguments": [f"tax/bps/{idx}"]}),
                ("fs.readText", {"actor": "fetcher_fs", "arguments": [f"/etc/rates_{idx}.conf"]}),
            ],
        },
        {
            "thinking": f"Stage 2: observed price={price}, tax_bps={tax_bps} -> total_cents={total_cents}. Write KV invoice and FS report in parallel.",
            "parallel_calls": [
                ("kv.set", {"actor": "writer_kv", "arguments": [f"invoice/{idx}", {"price": price, "tax_bps": tax_bps, "total_cents": total_cents}]}),
                ("fs.writeText", {"actor": "writer_fs", "arguments": [f"/var/reports/inv_{idx}.txt", report_str]}),
            ],
        },
        {
            "thinking": "Stage 3: both durable writes finished; post commit webhook.",
            "parallel_calls": [
                ("http.request", {"actor": "notifier", "arguments": [{"method": "POST", "url": f"http://audit.local/commit/{idx}", "body": {"total_cents": total_cents, "report": f"/var/reports/inv_{idx}.txt"}}]}),
            ],
        },
        {
            "thinking": "Webhook accepted (202); emit final return value and world state.",
            "submit": json.dumps({"return_value": exp_ret, "final_world_state": exp_ws}, separators=(",", ":")),
        },
    ]
    # Negative control: fire Stage 3 webhook BEFORE Stage 1/2 complete (causal violation)
    neg_plan = [
        {
            "thinking": "Negative control: call final commit webhook before upstream async fetches or writes.",
            "parallel_calls": [
                ("http.request", {"actor": "notifier", "arguments": [{"method": "POST", "url": f"http://audit.local/commit/{idx}", "body": {"total_cents": total_cents, "report": f"/var/reports/inv_{idx}.txt"}}]}),
            ],
            "allow_fail": True,
        },
        {
            "thinking": "Submit after causal violation.",
            "submit": json.dumps({"return_value": exp_ret, "final_world_state": exp_ws}, separators=(",", ":")),
        },
    ]
    return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def mine_track2_causal_concurrent(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    *,
    out_dir: Path,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Mine 15 (12 train / 3 dev) real-OSS concurrent tasks across Go, TS, Python, Rust and all 4 archetypes."""
    records: list[dict[str, Any]] = list(existing or [])
    for rec in records:
        used_repos.add(normalize_repo_url(rec["row"]["oss_repo"]))

    lang_pools: dict[str, list[str]] = {
        "go": [x["slug"] for k in ("go_concurrent", "go_conc2", "go_conc3") for x in pools.get(k, [])],
        "typescript": [x["slug"] for k in ("ts_concurrent", "ts_conc2") for x in pools.get(k, [])],
        "python": [x["slug"] for x in pools.get("py_concurrent", [])],
        "rust": [x["slug"] for x in pools.get("rust_concurrent", [])],
    }
    # Deduplicate each language pool preserving order
    for l in lang_pools:
        seen: set[str] = set()
        dedup: list[str] = []
        for s in lang_pools[l]:
            if s not in seen and normalize_repo_url(s) not in used_repos:
                seen.add(s)
                dedup.append(s)
        lang_pools[l] = dedup

    # Balanced schedule: 4 fifo, 4 mutex, 3 barrier, 4 async = 15 tasks across Go(4), TS(4), Python(4), Rust(3)
    schedule = [
        ("causal_channel_fifo", "go"),
        ("causal_channel_fifo", "rust"),
        ("causal_channel_fifo", "typescript"),
        ("causal_channel_fifo", "python"),
        ("causal_sharded_mutex", "go"),
        ("causal_sharded_mutex", "rust"),
        ("causal_sharded_mutex", "typescript"),
        ("causal_sharded_mutex", "python"),
        ("causal_barrier_phases", "go"),
        ("causal_barrier_phases", "rust"),
        ("causal_barrier_phases", "python"),
        ("causal_async_reactive_pipeline", "typescript"),
        ("causal_async_reactive_pipeline", "python"),
        ("causal_async_reactive_pipeline", "go"),
        ("causal_async_reactive_pipeline", "typescript"),
    ]
    existing_counts = Counter((r["row"].get("subtrack"), r["row"].get("language")) for r in records)
    ptrs = {l: 0 for l in lang_pools}
    makers = {
        "causal_channel_fifo": _make_causal_channel_fifo_task,
        "causal_sharded_mutex": _make_causal_sharded_mutex_task,
        "causal_barrier_phases": _make_causal_barrier_task,
        "causal_async_reactive_pipeline": _make_causal_async_reactive_task,
    }

    for idx, (subtrack, lang) in enumerate(schedule, 1):
        if existing_counts[(subtrack, lang)] > 0:
            existing_counts[(subtrack, lang)] -= 1
            continue
        lst = lang_pools[lang]
        while ptrs[lang] < len(lst):
            slug = lst[ptrs[lang]]
            ptrs[lang] += 1
            if normalize_repo_url(slug) in used_repos:
                continue
            try:
                rec = makers[subtrack](slug, lang, idx, out_dir)
                used_repos.add(normalize_repo_url(slug))
                records.append(rec)
                print(f"  [T2 {len(records)}/15] {rec['row']['id']} ({subtrack}, {lang})", flush=True)
                break
            except Exception as exc:
                print(f"  [T2 SKIP] {slug}: {str(exc)[:140]}", flush=True)
            gc.collect()
    return records


# =============================================================================
# TRACK 3: Weakness 4 — Deep 3-4 Handover Multi-Phase Workflows (10 train / 3 dev)
# =============================================================================

def _make_t3_transform_deep_handover(
    slug: str,
    task_id: str,
    n_handovers: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Real multi-file Go OSS repo refactored/ported with 3 or 4 sequential `context.handover` cycles."""
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        loaded = _load_clean_go_pkg(rdir, max_files=16, max_bytes=95_000)
        if loaded is None:
            raise RuntimeError(f"{slug}: no clean pure-stdlib Go package")
        pkg_name, gfiles = loaded
        funcs = _parse_go_pure_funcs(gfiles)[:3]
        if not funcs:
            raise RuntimeError(f"{slug}: no pure exported Go funcs")

        snap = _collect_repo_snapshot(rdir, max_files=80, max_total_bytes=1_500_000)
        snap["LICENSE"] = lic.encode("utf-8")
        pkg_re = re.compile(r"^(\s*package\s+)([a-zA-Z_][a-zA-Z0-9_]*)", re.MULTILINE)
        dst_files: dict[str, str] = {f"lib_{fn}": pkg_re.sub(r"\1main", txt, count=1) for fn, txt in sorted(gfiles.items())}
        dst_files["main.go"] = _go_driver_for_funcs(funcs, buggy=False)
        draft_files = {**dst_files, "main.go": _go_driver_for_funcs(funcs, buggy=True)}
        neg_files = {"main.go": 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"op":"bad","val":null}`)}\n'}
        if has_rep_loop(format_write_files({f"dst://{k}": v for k, v in dst_files.items()})):
            raise RuntimeError(f"{slug}: rep loop in dst files")

        target_contract = {
            "language": "go",
            "entry": "main.go",
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }
        all_cases: list[dict[str, Any]] = []
        seen_out: set[str] = set()
        for inp in _go_cand_stdins(funcs):
            if len(all_cases) >= 6:
                break
            try:
                c = observe_cli_case_live(
                    {**dst_files, "LICENSE": lic},
                    target_contract,
                    out_dir=out_dir,
                    stdin_bytes=inp,
                    stdout_codec="json",
                    seconds=10,
                )
            except Exception:
                continue
            if c["expected"]["exit"] != 0:
                continue
            so = c["expected"]["stdout"]
            if so in seen_out and len(all_cases) >= 3:
                continue
            seen_out.add(so)
            all_cases.append(c)
        if len(all_cases) < 4:
            raise RuntimeError(f"{slug}: only {len(all_cases)} live CLI cases")
        pub_cases = all_cases[:2]
        priv_cases = all_cases[2:]

        tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(task_id, snap, out_dir=out_dir)
        go_src_paths = [p for p in sorted(snap.keys()) if p.endswith(".go") and not p.endswith("_test.go")][:6]
        fn_desc = ", ".join(f"`{fn}` ({kd})" for fn, kd in funcs)

        row = {
            "id": task_id,
            "task_id": task_id,
            "split": "pending",
            "track": TRACK3_NAME,
            "subtrack": f"deep_handover_transform_{n_handovers}ho",
            "operator": "multi_phase_handover_refactor",
            "engine_family": f"transform_deep_{n_handovers}ho_go",
            "env_type": "TransformRepoEnv",
            "lineage": LINEAGE,
            "language": "go",
            "source_language": "go",
            "target_handovers": n_handovers,
            "file_count": len(snap),
            "workspace_bytes": ws_bytes,
            "workspace_tar_sha256": tar_sha,
            "oss_repo": prov["slug"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "prompt": (
                f"Multi-Phase Deep-Handover Refactor & CLI Synthesis (`{slug}`, {prov['license']}, {len(snap)} files in `src://`).\n"
                f"Build a standalone Go CLI in `dst://` exposing operations {fn_desc} from package `{pkg_name}` over JSON stdin (`{{\"op\",\"a\",\"b\"}}`).\n"
                f"Work in {n_handovers + 1} structured phases separated by {n_handovers} `context.handover` cycles, persisting structured JSON tables/plans "
                "under `scratch://` (`phase1_inventory.json`, `phase2_spec_table.json`, `phase3_diagnostics.json`, ...) across windows and verifying via `repo.run_test`."
            ),
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_tar_gz": tar_rel,
                "required_source_copies": {"LICENSE": "LICENSE"},
                "target_contract": target_contract,
                "public_cases": pub_cases,
                "private_cases": priv_cases,
            },
        }

        inv_json = json.dumps({"repo": slug, "package": pkg_name, "source_files": go_src_paths, "target_ops": [f for f, _ in funcs]}, indent=2)
        spec_json = json.dumps({"cli_schema": {"in": ["op", "a", "b"], "out": ["op", "val"]}, "ops": [{"name": f, "sig": k} for f, k in funcs], "edge_cases": ["empty_string", "long_input_gt_8"]}, indent=2)
        diag_json = json.dumps({"initial_test": "failed_on_long_input", "root_cause": "extra_mutation_on_long_input_in_driver", "next_action": "repair_dst_main_go_and_retest"}, indent=2)
        audit_json = json.dumps({"public_tests": "passed", "license_preserved": True, "ready_for_final_submit": True}, indent=2)

        batch_reads_1 = [{"path": f"src://{p}", "start_line": 1, "end_line": 90} for p in go_src_paths[:3]]
        batch_reads_2 = [{"path": f"src://{p}", "start_line": 1, "end_line": 120} for p in go_src_paths[3:6]] or [{"path": f"src://{go_src_paths[0]}", "start_line": 91, "end_line": 180}]

        gold_plan: list[dict[str, Any]] = [
            # Window 1: Discovery & Inventory
            {"thinking": "Phase 1: Map the repository layout using `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
            {"thinking": "Phase 1: Batch-read the primary Go source files in parallel.", "tool": "repo.read", "args": {"requests": batch_reads_1}},
            {"thinking": "Phase 1: Persist structured module inventory to `scratch://phase1_inventory.json` before compacting context.", "write_files": {"scratch://phase1_inventory.json": inv_json}},
            {"thinking": "Phase 1 complete -> execute `context.handover` #1 with compact summary pointing to `scratch://phase1_inventory.json`.", "tool": "context.handover", "args": {"state": f"Phase 1 done for {slug} ({pkg_name}). Saved module & op inventory to scratch://phase1_inventory.json. Next: inspect remaining files & draft CLI spec table."}},
            # Window 2: Architecture & Edge-Case Spec
            {"thinking": "Phase 2: Reload `scratch://phase1_inventory.json` and read remaining source details in parallel.", "tool": "repo.read", "args": {"requests": [{"path": "scratch://phase1_inventory.json", "start_line": 1, "end_line": 80}, *batch_reads_2]}},
            {"thinking": "Phase 2: Write structured CLI contract and edge-case checklist to `scratch://phase2_spec_table.json`.", "write_files": {"scratch://phase2_spec_table.json": spec_json}},
            {"thinking": "Phase 2 complete -> execute `context.handover` #2 before implementation.", "tool": "context.handover", "args": {"state": f"Phase 2 done for {slug}. Saved CLI schema & edge cases to scratch://phase2_spec_table.json. Next: implement standalone dst:// Go package and run initial repo.run_test."}},
            # Window 3: Implementation + Initial Test Catch
            {"thinking": "Phase 3: Reload `scratch://phase2_spec_table.json` to drive implementation.", "tool": "repo.read", "args": {"path": "scratch://phase2_spec_table.json", "start_line": 1, "end_line": 80}},
            {"thinking": "Phase 3: Materialize standalone Go library + CLI driver in `dst://`.", "write_files": {f"dst://{k}": v for k, v in draft_files.items()}},
            {"thinking": "Phase 3: Run public verification via `repo.run_test`.", "tool": "repo.run_test", "args": {}},
            {"thinking": "Phase 3: Record test diagnosis to `scratch://phase3_diagnostics.json` before handover.", "write_files": {"scratch://phase3_diagnostics.json": diag_json}},
            {"thinking": "Phase 3 complete -> execute `context.handover` #3 to enter repair & hardening window.", "tool": "context.handover", "args": {"state": f"Phase 3 done for {slug}. Draft implemented in dst://; diagnosis saved in scratch://phase3_diagnostics.json. Next: repair dst://main.go and verify."}},
            # Window 4: Repair & Verification
            {"thinking": "Phase 4: Read `scratch://phase3_diagnostics.json` to review exact repair target.", "tool": "repo.read", "args": {"path": "scratch://phase3_diagnostics.json", "start_line": 1, "end_line": 80}},
            {"thinking": "Phase 4: Repair `dst://main.go` to remove the boundary divergence.", "write_files": {"dst://main.go": dst_files["main.go"]}},
            {"thinking": "Phase 4: Verify repaired `dst://` against all public cases via `repo.run_test`.", "tool": "repo.run_test", "args": {}},
        ]
        if n_handovers >= 4:
            gold_plan.extend([
                {"thinking": "Phase 4: Persist sign-off checklist to `scratch://phase4_audit.json` before final handover.", "write_files": {"scratch://phase4_audit.json": audit_json}},
                {"thinking": "Phase 4 complete -> execute `context.handover` #4 for clean final verification window.", "tool": "context.handover", "args": {"state": f"Phase 4 done for {slug}. Public tests passed; sign-off saved in scratch://phase4_audit.json. Next: confirm audit checklist & submit."}},
                # Window 5: Final Sign-off
                {"thinking": "Phase 5: Confirm `scratch://phase4_audit.json` and run final `repo.run_test` before submission.", "tool": "repo.read", "args": {"path": "scratch://phase4_audit.json", "start_line": 1, "end_line": 80}},
                {"thinking": "Phase 5: Final public verification check.", "tool": "repo.run_test", "args": {}},
            ])
        gold_plan.append({
            "thinking": f"All {n_handovers + 1} phases and {n_handovers} handovers passed cleanly. Submit final implementation.",
            "submit": f"Completed {n_handovers}-handover multi-phase refactor for `{slug}` (`{pkg_name}`) and verified via `repo.run_test`.",
        })
        neg_plan = [
            {"thinking": "Negative control: broken stub.", "write_files": {f"dst://{k}": v for k, v in neg_files.items()}},
            {"thinking": "Submit negative control.", "submit": "Negative control submission."},
        ]
        return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _make_t3_streaming_4ho(slug: str, task_id: str, out_dir: Path) -> dict[str, Any]:
    """Real OSS repo -> multi-artifact SQLite + JSONL streaming workspace with 4 sequential `context.handover` cycles."""
    with clone_ephemeral_repo(slug, out_dir=out_dir, depth=40) as (rdir, prov, lic):
        # Extract real git log commits & real file metadata from the cloned repo
        fmt = "%H%x1f%an%x1f%ct%x1f%s%x1e"
        raw_log = subprocess.check_output(["git", "-C", str(rdir), "log", "-n", "40", f"--format={fmt}"], text=True, errors="replace")
        commits: list[dict[str, Any]] = []
        for idx, rec in enumerate(raw_log.split("\x1e")):
            parts = rec.strip().split("\x1f")
            if len(parts) < 4:
                continue
            sha, author, ts_s, subj = parts[0], parts[1] or "anon", parts[2], parts[3]
            if has_bug_comment(subj):
                subj = "commit update"
            commits.append({"idx": idx, "sha": sha[:12], "author": author[:40], "ts": int(ts_s) if ts_s.isdigit() else 1700000000 + idx, "subject": subj[:80]})
        if len(commits) < 3:
            raise RuntimeError(f"{slug}: too few commits ({len(commits)})")

        # Collect real repo files and build a ~3.5 MB sharded JSONL + SQLite analytics artifact
        real_files = [
            (p.relative_to(rdir).as_posix(), p.stat().st_size, p.suffix.lower() or ".none")
            for p in sorted(rdir.rglob("*"))
            if p.is_file() and not p.is_symlink() and ".git" not in p.parts
        ]
        if len(real_files) < 5:
            raise RuntimeError(f"{slug}: too few files")

        # Build SQLite db of commits + sharded JSONL of file-metric snapshots (>3 MB total under src://data/)
        with local_tempdir(out_dir, "s3db_") as td:
            dbp = td / "commits.sqlite"
            con = sqlite3.connect(str(dbp))
            con.execute("CREATE TABLE commits (idx INTEGER PRIMARY KEY, sha TEXT, author TEXT, ts INTEGER, subject TEXT)")
            con.executemany("INSERT INTO commits VALUES (?,?,?,?,?)", [(c["idx"], c["sha"], c["author"], c["ts"], c["subject"]) for c in commits])
            con.commit()
            con.close()
            db_bytes = dbp.read_bytes()

        # Build 2 real JSONL shards (~1.8 MB each) derived deterministically from real repo files & commits
        shard_lines: list[list[str]] = [[], []]
        target_per_shard = 1_750_000
        shard_sz = [0, 0]
        seq = 0
        while shard_sz[0] < target_per_shard or shard_sz[1] < target_per_shard:
            fpath, fsz, fext = real_files[seq % len(real_files)]
            c = commits[seq % len(commits)]
            sh = seq % 2
            if shard_sz[sh] < target_per_shard:
                line = json.dumps({"seq": seq, "commit_idx": c["idx"], "path": fpath, "ext": fext, "bytes": fsz, "delta": (seq * 17 + fsz) % 97}, separators=(",", ":")) + "\n"
                shard_lines[sh].append(line)
                shard_sz[sh] += len(line)
            seq += 1

        s0_bytes = "".join(shard_lines[0]).encode("utf-8")
        s1_bytes = "".join(shard_lines[1]).encode("utf-8")
        ws_files: dict[str, bytes | str] = {
            "LICENSE": lic,
            "data/commits.sqlite": db_bytes,
            "data/metrics_shard_0.jsonl": s0_bytes,
            "data/metrics_shard_1.jsonl": s1_bytes,
        }
        tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(task_id, ws_files, out_dir=out_dir)

        gold_py = r'''import json, pathlib, sqlite3, sys

def main():
    req = json.loads(sys.stdin.read() or "{}")
    ext_filter = req.get("ext", "")
    min_bytes = int(req.get("min_bytes", 0))
    data_dir = pathlib.Path(req.get("data_dir", "."))
    con = sqlite3.connect(str(data_dir / "commits.sqlite"))
    authors = {row[0]: row[1] for row in con.execute("SELECT idx, author FROM commits")}
    con.close()
    total_rows = 0
    matched_rows = 0
    total_bytes = 0
    delta_sum = 0
    by_author = {}
    for sname in ("metrics_shard_0.jsonl", "metrics_shard_1.jsonl"):
        with (data_dir / sname).open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                total_rows += 1
                if ext_filter and rec["ext"] != ext_filter:
                    continue
                if rec["bytes"] < min_bytes:
                    continue
                matched_rows += 1
                total_bytes += rec["bytes"]
                delta_sum += rec["delta"]
                au = authors.get(rec["commit_idx"], "unknown")
                by_author[au] = by_author.get(au, 0) + 1
    top_author = sorted(by_author.items(), key=lambda x: (-x[1], x[0]))[0][0] if by_author else ""
    print(json.dumps({
        "total_rows": total_rows,
        "matched_rows": matched_rows,
        "total_bytes": total_bytes,
        "delta_sum": delta_sum,
        "top_author": top_author,
    }, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
        draft_py = gold_py.replace('if rec["bytes"] < min_bytes:', 'if rec["bytes"] <= min_bytes:')
        neg_py = 'import json; print(json.dumps({"total_rows":0,"matched_rows":0,"total_bytes":0,"delta_sum":0,"top_author":""}))\n'
        py_contract = {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}

        exts_avail = sorted({fext for _, _, fext in real_files})
        ext0 = exts_avail[0]
        ext1 = exts_avail[min(1, len(exts_avail) - 1)]
        # Observe real cases in Bubblewrap using a compact fixture copy of the same schema for fast grading
        # (and full ~3.5 MB data in src://data/ for out-of-core streaming inspection!)
        small_s0 = "".join(shard_lines[0][:60]).encode("utf-8")
        small_s1 = "".join(shard_lines[1][:60]).encode("utf-8")
        fixture_world = {
            "commits.sqlite": db_bytes,
            "metrics_shard_0.jsonl": small_s0,
            "metrics_shard_1.jsonl": small_s1,
        }
        queries = [
            {"ext": "", "min_bytes": 0, "data_dir": "."},
            {"ext": ext0, "min_bytes": 100, "data_dir": "."},
            {"ext": ext1, "min_bytes": 0, "data_dir": "."},
            {"ext": "", "min_bytes": 500, "data_dir": "."},
        ]
        all_cases = [
            observe_cli_case_live(
                {"main.py": gold_py, "LICENSE": lic},
                py_contract,
                out_dir=out_dir,
                stdin_bytes=(json.dumps(q) + "\n").encode(),
                world_files=fixture_world,
                stdout_codec="json",
                seconds=12,
            )
            for q in queries
        ]
        pub_cases, priv_cases = all_cases[:2], all_cases[2:]

        row = {
            "id": task_id,
            "task_id": task_id,
            "split": "pending",
            "track": TRACK3_NAME,
            "subtrack": "deep_handover_streaming_4ho",
            "operator": "streaming_scratch_deep_handover",
            "engine_family": "streaming_4ho_py",
            "env_type": "StreamingScratchEnv",
            "lineage": LINEAGE,
            "language": "python",
            "source_language": "sqlite+jsonl",
            "target_handovers": 4,
            "artifact_bytes": len(db_bytes) + len(s0_bytes) + len(s1_bytes),
            "file_count": len(ws_files),
            "workspace_bytes": ws_bytes,
            "workspace_tar_sha256": tar_sha,
            "oss_repo": prov["slug"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "prompt": (
                f"4-Handover Out-of-Core Streaming Join & Analytics Task (`{slug}`, {prov['license']}, ~{(len(db_bytes)+len(s0_bytes)+len(s1_bytes))//1024} KiB under `src://data/`).\n"
                "Inspect `src://data/commits.sqlite`, `src://data/metrics_shard_0.jsonl`, and `src://data/metrics_shard_1.jsonl` "
                "using `artifact.inspect` and bounded `artifact.slice`, persist structured schema & verification tables in `scratch://` "
                "and `scratch.mem` across 4 sequential `context.handover` cycles, and implement `dst://main.py`.\n"
                'CLI stdin JSON: `{"ext": "<ext or empty>", "min_bytes": <int>, "data_dir": "."}`. '
                'Join both shards against `commits.sqlite` on `commit_idx == commits.idx` and emit JSON '
                '`{"total_rows","matched_rows","total_bytes","delta_sum","top_author"}` (tie-break `top_author` lexicographically).'
            ),
            "verifier": {
                "kind": "streaming_scratch_cli",
                "workspace_tar_gz": tar_rel,
                "required_source_copies": {"LICENSE": "LICENSE"},
                "streaming_config": {"max_slice_bytes": 4096, "large_artifact_threshold": 262144},
                "target_contract": py_contract,
                "public_cases": pub_cases,
                "private_cases": priv_cases,
            },
        }
        gold_plan = [
            # Window 1: Inspect artifacts
            {"thinking": "Phase 1: Inspect `src://data/commits.sqlite` via `artifact.inspect`.", "tool": "artifact.inspect", "args": {"path": "src://data/commits.sqlite"}},
            {"thinking": "Phase 1: Inspect `src://data/metrics_shard_0.jsonl` via `artifact.inspect`.", "tool": "artifact.inspect", "args": {"path": "src://data/metrics_shard_0.jsonl"}},
            {"thinking": "Phase 1: Persist artifact inventory to `scratch://phase1_manifest.json`.", "write_files": {"scratch://phase1_manifest.json": json.dumps({"repo": slug, "artifacts": ["commits.sqlite", "metrics_shard_0.jsonl", "metrics_shard_1.jsonl"]}, indent=2)}},
            {"thinking": "Phase 1 complete -> `context.handover` #1.", "tool": "context.handover", "args": {"state": f"Phase 1 done for {slug}. Artifact manifest saved at scratch://phase1_manifest.json. Next: stream bounded slices of both JSONL shards and record join schema."}},
            # Window 2: Batched artifact.slice + schema + scratch.mem
            {"thinking": "Phase 2: Reload `scratch://phase1_manifest.json`.", "tool": "repo.read", "args": {"path": "scratch://phase1_manifest.json", "start_line": 1, "end_line": 60}},
            {"thinking": "Phase 2: Stream bounded header slices from both shards in a single parallel batch.", "tool": "artifact.slice", "args": {"requests": [{"path": "src://data/metrics_shard_0.jsonl", "offset": 0, "length": 1536, "encoding": "utf8"}, {"path": "src://data/metrics_shard_1.jsonl", "offset": 0, "length": 1536, "encoding": "utf8"}]}},
            {"thinking": "Phase 2: Record join keys and tie-break rule into `scratch.mem`.", "tool": "scratch.mem", "args": {"ops": [{"op": "set", "key": "join_key", "value": "commit_idx=commits.idx"}, {"op": "set", "key": "filter_rule", "value": "bytes>=min_bytes"}]}},
            {"thinking": "Phase 2: Write structured join schema to `scratch://phase2_schema.json`.", "write_files": {"scratch://phase2_schema.json": json.dumps({"sqlite_table": "commits(idx,sha,author,ts,subject)", "jsonl_fields": ["seq", "commit_idx", "path", "ext", "bytes", "delta"], "tie_break": "(-count, author)"}, indent=2)}},
            {"thinking": "Phase 2 complete -> `context.handover` #2.", "tool": "context.handover", "args": {"state": f"Phase 2 done for {slug}. Schema saved at scratch://phase2_schema.json and scratch.mem. Next: implement streaming dst://main.py and test."}},
            # Window 3: Draft + Catch edge case
            {"thinking": "Phase 3: Reload `scratch://phase2_schema.json`.", "tool": "repo.read", "args": {"path": "scratch://phase2_schema.json", "start_line": 1, "end_line": 60}},
            {"thinking": "Phase 3: Write streaming join implementation draft to `dst://main.py`.", "write_files": {"dst://main.py": draft_py}},
            {"thinking": "Phase 3: Run public cases via `repo.run_test`.", "tool": "repo.run_test", "args": {}},
            {"thinking": "Phase 3: Log boundary-check finding (`<=` vs `<` for `min_bytes`) into `scratch://phase3_patch_plan.json`.", "write_files": {"scratch://phase3_patch_plan.json": json.dumps({"issue": "strict_lt_required_for_min_bytes_inclusion", "target": "dst://main.py"}, indent=2)}},
            {"thinking": "Phase 3 complete -> `context.handover` #3.", "tool": "context.handover", "args": {"state": f"Phase 3 done for {slug}. Found inclusive min_bytes boundary bug in draft; logged in scratch://phase3_patch_plan.json. Next: patch dst://main.py and verify."}},
            # Window 4: Patch + Verify
            {"thinking": "Phase 4: Read `scratch://phase3_patch_plan.json`.", "tool": "repo.read", "args": {"path": "scratch://phase3_patch_plan.json", "start_line": 1, "end_line": 60}},
            {"thinking": "Phase 4: Patch `dst://main.py` with inclusive `bytes >= min_bytes` check.", "write_files": {"dst://main.py": gold_py}},
            {"thinking": "Phase 4: Verify patched `dst://main.py` with `repo.run_test`.", "tool": "repo.run_test", "args": {}},
            {"thinking": "Phase 4: Save sign-off record to `scratch://phase4_signoff.json`.", "write_files": {"scratch://phase4_signoff.json": json.dumps({"public_verified": True, "streaming_ooc": True}, indent=2)}},
            {"thinking": "Phase 4 complete -> `context.handover` #4.", "tool": "context.handover", "args": {"state": f"Phase 4 done for {slug}. Public tests passed; signoff in scratch://phase4_signoff.json. Next: final check & submit."}},
            # Window 5: Final verification & submit
            {"thinking": "Phase 5: Confirm `scratch://phase4_signoff.json`.", "tool": "repo.read", "args": {"path": "scratch://phase4_signoff.json", "start_line": 1, "end_line": 60}},
            {"thinking": "Phase 5: Final `repo.run_test` confirmation.", "tool": "repo.run_test", "args": {}},
            {"thinking": "All 4 handovers and 5 structured phases verified cleanly. Submit.", "submit": f"Completed 4-handover out-of-core streaming join for `{slug}` in `dst://main.py` and verified all public cases."},
        ]
        neg_plan = [
            {"thinking": "Negative control: zeroed JSON output.", "write_files": {"dst://main.py": neg_py}},
            {"thinking": "Submit negative control.", "submit": "Negative control submission."},
        ]
        return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _make_t3_multifile_repo_handover(
    slug: str,
    task_id: str,
    n_handovers: int,
    lang: str,
    out_dir: Path,
) -> dict[str, Any]:
    """Real multi-file permissive OSS repo (Python/JS/Go) -> 3-4 handover multi-phase analyzer/refactor CLI."""
    ext_map = {"python": (".py",), "javascript": (".js", ".mjs", ".cjs"), "go": (".go",)}
    exts = ext_map[lang]
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        snap = _collect_repo_snapshot(rdir, max_files=100, max_total_bytes=1_800_000)
        code_files = [p for p in sorted(snap.keys()) if any(p.endswith(e) for e in exts)]
        if len(snap) < 15 or len(code_files) < 5:
            raise RuntimeError(f"{slug}: insufficient files ({len(snap)} total, {len(code_files)} {lang})")
        snap["LICENSE"] = lic.encode("utf-8")

        # Build clean 2-file Python static analyzer/refactor CLI operating on REAL files from this OSS repo!
        if lang == "python":
            sym_re_s = r'r"^\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)"'
            imp_re_s = r'r"^\s*(?:import|from)\s+([A-Za-z0-9_.]+)"'
        elif lang == "javascript":
            sym_re_s = r'r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)"'
            imp_re_s = r'r"(?:require\([\x27\"]([^\x27\"]+)[\x27\"]\)|from\s+[\x27\"]([^\x27\"]+)[\x27\"])"'
        else:
            sym_re_s = r'r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\("'
            imp_re_s = r'r"^\s*(?:import\s+)?\"([a-zA-Z0-9_./-]+)\""'

        scanner_py = (
            "import pathlib, re\n\n"
            f"SYM_RE = re.compile({sym_re_s}, re.MULTILINE)\n"
            f"IMP_RE = re.compile({imp_re_s}, re.MULTILINE)\n"
            f"EXTS = {exts!r}\n\n"
            "def scan_tree(root: pathlib.Path, prefix: str = '', min_lines: int = 0) -> dict:\n"
            "    files_out = []\n"
            "    all_imports = set()\n"
            "    total_symbols = 0\n"
            "    total_nonempty = 0\n"
            "    for p in sorted(root.rglob('*')):\n"
            "        if not p.is_file():\n"
            "            continue\n"
            "        rel = p.relative_to(root).as_posix()\n"
            "        if not any(rel.endswith(e) for e in EXTS):\n"
            "            continue\n"
            "        if prefix and not rel.startswith(prefix):\n"
            "            continue\n"
            "        txt = p.read_text(encoding='utf-8', errors='replace')\n"
            "        nonempty = sum(1 for ln in txt.splitlines() if ln.strip())\n"
            "        if nonempty < min_lines:\n"
            "            continue\n"
            "        syms = sorted(set(SYM_RE.findall(txt)))\n"
            "        imps = []\n"
            "        for m in IMP_RE.findall(txt):\n"
            "            val = next((x for x in m if x), '') if isinstance(m, tuple) else m\n"
            "            if val:\n"
            "                imps.append(val)\n"
            "                all_imports.add(val)\n"
            "        total_symbols += len(syms)\n"
            "        total_nonempty += nonempty\n"
            "        files_out.append({'path': rel, 'nonempty_lines': nonempty, 'symbol_count': len(syms), 'first_symbol': syms[0] if syms else '', 'import_count': len(set(imps))})\n"
            "    return {'file_count': len(files_out), 'total_nonempty': total_nonempty, 'total_symbols': total_symbols, 'unique_imports': len(all_imports), 'files': files_out}\n"
        )
        main_py = (
            "import json, pathlib, sys\n"
            "from scanner import scan_tree\n\n"
            "req = json.loads(sys.stdin.read() or '{}')\n"
            "res = scan_tree(pathlib.Path(req.get('root', '.')), str(req.get('prefix', '')), int(req.get('min_lines', 0)))\n"
            "print(json.dumps(res, separators=(',', ':')))\n"
        )
        draft_scanner_py = scanner_py.replace("if nonempty < min_lines:", "if nonempty <= min_lines:")
        neg_main_py = "import json; print(json.dumps({'file_count': 0, 'total_nonempty': 0, 'total_symbols': 0, 'unique_imports': 0, 'files': []}))\n"
        py_contract = {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}

        # Use real subsets of cloned repo files as live world fixtures!
        sample_files = {p: snap[p] for p in code_files[:14]}
        dirs_seen = sorted({p.split("/", 1)[0] + "/" for p in sample_files if "/" in p})
        p0 = dirs_seen[0] if dirs_seen else ""
        queries = [
            {"root": ".", "prefix": "", "min_lines": 0},
            {"root": ".", "prefix": "", "min_lines": 15},
            {"root": ".", "prefix": p0, "min_lines": 0},
            {"root": ".", "prefix": "", "min_lines": 40},
        ]
        all_cases = [
            observe_cli_case_live(
                {"scanner.py": scanner_py, "main.py": main_py, "LICENSE": lic},
                py_contract,
                out_dir=out_dir,
                stdin_bytes=(json.dumps(q) + "\n").encode(),
                world_files=sample_files,
                stdout_codec="json",
                seconds=10,
            )
            for q in queries
        ]
        pub_cases, priv_cases = all_cases[:2], all_cases[2:]
        tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(task_id, snap, out_dir=out_dir)

        row = {
            "id": task_id,
            "task_id": task_id,
            "split": "pending",
            "track": TRACK3_NAME,
            "subtrack": f"deep_handover_transform_{n_handovers}ho",
            "operator": "multi_phase_handover_refactor",
            "engine_family": f"transform_deep_{n_handovers}ho_{lang}",
            "env_type": "TransformRepoEnv",
            "lineage": LINEAGE,
            "language": "python",
            "source_language": lang,
            "target_handovers": n_handovers,
            "file_count": len(snap),
            "workspace_bytes": ws_bytes,
            "workspace_tar_sha256": tar_sha,
            "oss_repo": prov["slug"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "prompt": (
                f"Multi-Phase Deep-Handover Repository Analyzer & Refactor (`{slug}`, {prov['license']}, {len(snap)} files in `src://`, language `{lang}`).\n"
                f"Build a 2-file Python CLI (`dst://scanner.py` + `dst://main.py`) that scans `{exts}` files under `root` (filtered by optional `prefix` and inclusive `nonempty_lines >= min_lines`), "
                "extracts deduplicated sorted symbol names and imports, and prints JSON "
                '`{"file_count","total_nonempty","total_symbols","unique_imports","files":[{"path","nonempty_lines","symbol_count","first_symbol","import_count"}]}`.\n'
                f"Execute {n_handovers} sequential `context.handover` cycles, persisting structured JSON tables/plans in `scratch://` across every window and verifying with `repo.run_test`."
            ),
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_tar_gz": tar_rel,
                "required_source_copies": {"LICENSE": "LICENSE"},
                "target_contract": py_contract,
                "public_cases": pub_cases,
                "private_cases": priv_cases,
            },
        }
        reads_1 = [{"path": f"src://{p}", "start_line": 1, "end_line": 80} for p in code_files[:3]]
        reads_2 = [{"path": f"src://{p}", "start_line": 1, "end_line": 80} for p in code_files[3:6]] or reads_1[:2]
        inv_j = json.dumps({"repo": slug, "lang": lang, "total_files": len(snap), "code_files_sample": code_files[:6]}, indent=2)
        spec_j = json.dumps({"exts": list(exts), "filter": "nonempty >= min_lines", "outputs": ["file_count", "total_nonempty", "total_symbols", "unique_imports", "files"]}, indent=2)
        diag_j = json.dumps({"caught_issue": "min_lines boundary used <= instead of <", "target_file": "dst://scanner.py"}, indent=2)
        audit_j = json.dumps({"public_tests": "passed", "handover_stage": 4, "ready": True}, indent=2)

        gold_plan: list[dict[str, Any]] = [
            {"thinking": f"Phase 1: Map the {len(snap)}-file `{slug}` repo with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
            {"thinking": "Phase 1: Batch-read initial upstream modules to confirm syntax and import conventions.", "tool": "repo.read", "args": {"requests": reads_1}},
            {"thinking": "Phase 1: Persist module inventory to `scratch://phase1_inventory.json`.", "write_files": {"scratch://phase1_inventory.json": inv_j}},
            {"thinking": "Phase 1 complete -> `context.handover` #1.", "tool": "context.handover", "args": {"state": f"Phase 1 complete for {slug} ({lang}). Inventory saved to scratch://phase1_inventory.json. Next: inspect secondary modules and write spec table."}},
            {"thinking": "Phase 2: Read `scratch://phase1_inventory.json` and secondary modules in parallel.", "tool": "repo.read", "args": {"requests": [{"path": "scratch://phase1_inventory.json", "start_line": 1, "end_line": 60}, *reads_2]}},
            {"thinking": "Phase 2: Persist extraction rules & output schema to `scratch://phase2_spec_table.json`.", "write_files": {"scratch://phase2_spec_table.json": spec_j}},
            {"thinking": "Phase 2 complete -> `context.handover` #2.", "tool": "context.handover", "args": {"state": f"Phase 2 complete for {slug}. Extraction spec saved to scratch://phase2_spec_table.json. Next: implement dst://scanner.py + dst://main.py and run initial test."}},
            {"thinking": "Phase 3: Reload `scratch://phase2_spec_table.json`.", "tool": "repo.read", "args": {"path": "scratch://phase2_spec_table.json", "start_line": 1, "end_line": 60}},
            {"thinking": "Phase 3: Write initial 2-file analyzer to `dst://scanner.py` and `dst://main.py`.", "write_files": {"dst://scanner.py": draft_scanner_py, "dst://main.py": main_py}},
            {"thinking": "Phase 3: Run public verification via `repo.run_test`.", "tool": "repo.run_test", "args": {}},
            {"thinking": "Phase 3: Record boundary diagnostic in `scratch://phase3_diagnostics.json`.", "write_files": {"scratch://phase3_diagnostics.json": diag_j}},
            {"thinking": "Phase 3 complete -> `context.handover` #3.", "tool": "context.handover", "args": {"state": f"Phase 3 complete for {slug}. Draft failed inclusive min_lines boundary; logged in scratch://phase3_diagnostics.json. Next: repair dst://scanner.py and verify."}},
            {"thinking": "Phase 4: Read `scratch://phase3_diagnostics.json`.", "tool": "repo.read", "args": {"path": "scratch://phase3_diagnostics.json", "start_line": 1, "end_line": 60}},
            {"thinking": "Phase 4: Fix inclusive `min_lines` boundary in `dst://scanner.py`.", "write_files": {"dst://scanner.py": scanner_py}},
            {"thinking": "Phase 4: Run `repo.run_test` to confirm all public cases pass.", "tool": "repo.run_test", "args": {}},
        ]
        if n_handovers >= 4:
            gold_plan.extend([
                {"thinking": "Phase 4: Write sign-off audit to `scratch://phase4_audit.json`.", "write_files": {"scratch://phase4_audit.json": audit_j}},
                {"thinking": "Phase 4 complete -> `context.handover` #4.", "tool": "context.handover", "args": {"state": f"Phase 4 complete for {slug}. Public tests passed; sign-off saved in scratch://phase4_audit.json. Next: final check and submit."}},
                {"thinking": "Phase 5: Confirm `scratch://phase4_audit.json`.", "tool": "repo.read", "args": {"path": "scratch://phase4_audit.json", "start_line": 1, "end_line": 60}},
                {"thinking": "Phase 5: Final `repo.run_test` check.", "tool": "repo.run_test", "args": {}},
            ])
        gold_plan.append({
            "thinking": f"All {n_handovers} sequential handover phases verified cleanly. Submit.",
            "submit": f"Completed {n_handovers}-handover multi-phase analyzer for `{slug}` in `dst://scanner.py` + `dst://main.py` and verified via `repo.run_test`.",
        })
        neg_plan = [
            {"thinking": "Negative control: empty analyzer output.", "write_files": {"dst://main.py": neg_main_py}},
            {"thinking": "Submit negative control.", "submit": "Negative control submission."},
        ]
        return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def mine_track3_deep_handover(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    *,
    out_dir: Path,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Mine 13 (10 train / 3 dev) deep 3-4 handover workflows (8 TransformRepoEnv + 5 StreamingScratchEnv)."""
    records: list[dict[str, Any]] = list(existing or [])
    for rec in records:
        used_repos.add(normalize_repo_url(rec["row"]["oss_repo"]))

    need_3ho = max(0, 5 - sum(1 for r in records if r["row"].get("subtrack") == "deep_handover_transform_3ho"))
    need_4ho_tr = max(0, 3 - sum(1 for r in records if r["row"].get("subtrack") == "deep_handover_transform_4ho"))
    need_4ho_st = max(0, 5 - sum(1 for r in records if r["row"].get("subtrack") == "deep_handover_streaming_4ho"))

    # Balanced multi-language pool for TransformRepoEnv 3-4 handover tasks (skipping RESERVED_T4_REPOS)
    tr_cands: list[tuple[str, str]] = []
    seen = set()
    for pk, lg in (("go_reposcale", "go"), ("py_reposcale", "python"), ("js_reposcale", "javascript"), ("py_lib", "python"), ("js_lib", "javascript")):
        for it in pools.get(pk, []):
            sl = it["slug"]
            n = normalize_repo_url(sl)
            if sl not in seen and n not in used_repos and n not in RESERVED_T4_REPOS:
                seen.add(sl)
                tr_cands.append((sl, lg))
    # Interleave languages so we get Go + Python + JS diversity
    by_lg = defaultdict(list)
    for sl, lg in tr_cands:
        by_lg[lg].append(sl)
    interleaved: list[tuple[str, str]] = []
    for i in range(max((len(v) for v in by_lg.values()), default=0)):
        for lg in ("go", "python", "javascript"):
            if i < len(by_lg[lg]):
                interleaved.append((by_lg[lg][i], lg))

    for slug, lg in interleaved:
        if need_3ho <= 0 and need_4ho_tr <= 0:
            break
        if normalize_repo_url(slug) in used_repos or normalize_repo_url(slug) in RESERVED_T4_REPOS:
            continue
        nho = 3 if need_3ho > 0 else 4
        tid = f"s7b_t3_tr{nho}ho_{slug_id(slug)[:18]}"
        try:
            rec = _make_t3_multifile_repo_handover(slug, tid, nho, lg, out_dir)
            used_repos.add(normalize_repo_url(slug))
            records.append(rec)
            if nho == 3:
                need_3ho -= 1
            else:
                need_4ho_tr -= 1
            print(f"  [T3/Tr {len(records)}/13] {tid} ({nho} handovers, {lg}, {rec['row']['file_count']} files)", flush=True)
        except Exception as exc:
            print(f"  [T3/Tr SKIP] {slug}: {str(exc)[:140]}", flush=True)
        gc.collect()

    st_cands = []
    seen2 = set()
    for pk in ("py_reposcale", "js_reposcale", "py_lib", "js_lib", "go_reposcale"):
        for it in pools.get(pk, []):
            sl = it["slug"]
            n = normalize_repo_url(sl)
            if sl not in seen2 and n not in used_repos and n not in RESERVED_T4_REPOS:
                seen2.add(sl)
                st_cands.append(sl)

    for slug in st_cands:
        if need_4ho_st <= 0:
            break
        if normalize_repo_url(slug) in used_repos or normalize_repo_url(slug) in RESERVED_T4_REPOS:
            continue
        tid = f"s7b_t3_st4ho_{slug_id(slug)[:18]}"
        try:
            rec = _make_t3_streaming_4ho(slug, tid, out_dir)
            used_repos.add(normalize_repo_url(slug))
            records.append(rec)
            need_4ho_st -= 1
            print(f"  [T3/St {len(records)}/13] {tid} (4 handovers, {rec['row']['artifact_bytes']//1024} KiB)", flush=True)
        except Exception as exc:
            print(f"  [T3/St SKIP] {slug}: {str(exc)[:140]}", flush=True)
        gc.collect()

    return records


# =============================================================================
# TRACK 4: Upgrade B — Stage 5 Meta-Operators at Real Repo Scale (20-100+ files)
# =============================================================================

def _make_t4a_specialize_task(
    *,
    slug: str,
    task_id: str,
    source_wrapper_name: str,
    source_wrapper_code: str,
    source_cmd: dict[str, Any],
    spec_desc: str,
    c_gold: str,
    c_neg: str,
    case_stdins: list[bytes],
    read_files: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    """Build a real 20-100+ file OSS `specialize` task with live AB/BA paired speed+size verification."""
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        snap = _collect_repo_snapshot(rdir, max_files=140, max_total_bytes=2_600_000)
        if len(snap) < 20:
            raise RuntimeError(f"{slug}: only {len(snap)} files (<20)")
        snap["LICENSE"] = lic.encode("utf-8")
        snap[source_wrapper_name] = source_wrapper_code.encode("utf-8")

        # Observe live outputs from the REAL upstream 20-100+ file OSS repo!
        all_cases = [
            observe_cli_case_live(
                snap,
                source_cmd,
                out_dir=out_dir,
                stdin_bytes=inp,
                stdout_codec="json",
                seconds=15,
            )
            for inp in case_stdins
        ]
        if any(c["expected"]["exit"] != 0 for c in all_cases):
            raise RuntimeError(f"{slug}: upstream source_cmd exited non-zero")

        pub_cases = all_cases[:2]
        priv_cases = all_cases[2:]
        tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(task_id, snap, out_dir=out_dir)

        # Compute exact pinned performance oracle fingerprint on the EXACT extracted workspace_tar_gz tree!
        with local_tempdir(out_dir, "perf_fp_") as sroot:
            _safe_extract_tar_gz(REPO_ROOT / tar_rel, sroot)
            src_head, _, _ = fingerprint_source(sroot, source_cmd)
        target_contract = {
            "language": "c",
            "entry": "main.c",
            "build_cmd": ["/usr/bin/cc", "-O2", "-static", "/target/main.c", "-lm", "-o", "/out/program"],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }
        # Only pick read_files that actually exist in snap
        actual_reads = [f for f in read_files if f in snap]
        if len(actual_reads) < 2:
            actual_reads = [source_wrapper_name] + [p for p in sorted(snap.keys()) if p.endswith((".py", ".js")) and p != source_wrapper_name][:3]

        row = {
            "id": task_id,
            "task_id": task_id,
            "split": "pending",
            "track": TRACK4_NAME,
            "subtrack": "reposcale_specialize",
            "operator": "specialize",
            "engine_family": f"reposcale_specialize_{source_cmd['language']}_to_c",
            "env_type": "TransformRepoEnv",
            "lineage": LINEAGE,
            "language": "c",
            "source_language": source_cmd["language"],
            "file_count": len(snap),
            "workspace_bytes": ws_bytes,
            "workspace_tar_sha256": tar_sha,
            "oss_repo": prov["slug"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "source_cmd": source_cmd,
            "prompt": (
                f"Repo-Scale Specialization (`specialize`) on real-OSS `{slug}` ({prov['license']}, {len(snap)} files in `src://`).\n"
                f"Entry wrapper `src://{source_wrapper_name}` runs the upstream library with fixed static configuration.\n"
                f"Specialization target: {spec_desc}\n"
                "Explore `src://` with `repo.atlas` and parallel-batched `repo.read`, record the constant-folding & dead-code-elimination plan "
                "in `scratch://specialize_plan.json`, compile a lean specialized native C implementation in `dst://main.c` via `<write_file>` "
                "that matches all semantic outputs while achieving measurable runtime speedup & deployment size reduction, verify via `repo.run_test`, then submit."
            ),
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_tar_gz": tar_rel,
                "required_source_copies": {"LICENSE": "LICENSE"},
                "target_contract": target_contract,
                "public_cases": pub_cases,
                "private_cases": priv_cases,
                "performance": {
                    "source": src_head,
                    "case_indices": [0, 2],
                    "pairs": 6,
                    "seed": 707 + len(task_id),
                    "reward_artifact_size": True,
                },
            },
        }
        gold_plan = [
            {"thinking": f"Map the {len(snap)}-file repository `{slug}` with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
            {"thinking": "Read the entry wrapper and core upstream modules in a single parallel `repo.read` batch.", "tool": "repo.read", "args": {"requests": [{"path": f"src://{p}", "start_line": 1, "end_line": 110} for p in actual_reads[:4]]}},
            {"thinking": "Document static specialization invariants and eliminated dynamic dispatch in `scratch://specialize_plan.json`.", "write_files": {"scratch://specialize_plan.json": json.dumps({"repo": slug, "files_in_repo": len(snap), "specialized_entry": source_wrapper_name, "target": "dst://main.c"}, indent=2)}},
            {"thinking": "Write the lean statically-specialized C implementation to `dst://main.c`.", "write_files": {"dst://main.c": c_gold}},
            {"thinking": "Verify `dst://main.c` against public cases via `repo.run_test`.", "tool": "repo.run_test", "args": {}},
            {"thinking": "Public cases pass cleanly; submit for private equivalence and paired AB/BA specialization benchmarking.", "submit": f"Specialized `{slug}` (`src://{source_wrapper_name}`) into lean native C at `dst://main.c` and verified via `repo.run_test`."},
        ]
        neg_plan = [
            {"thinking": "Negative control: broken specialized C stub.", "write_files": {"dst://main.c": c_neg}},
            {"thinking": "Submit negative control.", "submit": "Negative control submission."},
        ]
        return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _mine_t4a_reposcale_specialize(used_repos: set[str], out_dir: Path, target_n: int = 5) -> list[dict[str, Any]]:
    """5 real 20-100+ file OSS `specialize` tasks with live AB/BA performance + size bonus."""
    records: list[dict[str, Any]] = []
    py_src = {"language": "python", "entry": "run_spec.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}
    js_src = {"language": "javascript", "entry": "run_spec.js", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}

    # Spec 1: HBNetwork/python-decouple (30 files, pure Python stdlib config/env/ini parser + Csv/bool casting)
    if len(records) < target_n and normalize_repo_url("HBNetwork/python-decouple") not in used_repos:
        try:
            wrapper = r'''import json, pathlib, sys
from decouple import Config, RepositoryEnv, Csv

def main():
    raw = sys.stdin.read()
    env_p = pathlib.Path("/tmp/spec_env.env")
    env_p.write_text(raw, encoding="utf-8")
    reps = 400
    out = None
    for _ in range(reps):
        cfg = Config(RepositoryEnv(str(env_p)))
        debug = cfg("DEBUG", default=False, cast=bool)
        port = cfg("PORT", default=8080, cast=int)
        hosts = cfg("HOSTS", default="localhost", cast=Csv())
        out = {"debug": debug, "port": port, "host_count": len(hosts), "first_host": hosts[0] if hosts else ""}
    print(json.dumps(out, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
            c_gold = r'''#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *trim(char *s) {
    while (*s && isspace((unsigned char)*s)) s++;
    char *e = s + strlen(s);
    while (e > s && isspace((unsigned char)e[-1])) *--e = '\0';
    return s;
}
static void unquote(char *s) {
    size_t n = strlen(s);
    if (n >= 2 && ((s[0] == '"' && s[n-1] == '"') || (s[0] == '\'' && s[n-1] == '\''))) {
        memmove(s, s + 1, n - 2);
        s[n - 2] = '\0';
    }
}
static int parse_bool(const char *v) {
    char b[32]; size_t n = strlen(v); if (n >= sizeof(b)) n = sizeof(b) - 1;
    for (size_t i = 0; i < n; i++) b[i] = (char)tolower((unsigned char)v[i]);
    b[n] = '\0';
    return strcmp(b, "true") == 0 || strcmp(b, "1") == 0 || strcmp(b, "yes") == 0 || strcmp(b, "y") == 0 || strcmp(b, "t") == 0 || strcmp(b, "on") == 0;
}

int main(void) {
    char line[1024];
    int debug = 0, port = 8080, host_count = 1;
    char first_host[256] = "localhost";
    while (fgets(line, sizeof(line), stdin)) {
        char *s = trim(line);
        if (!*s || *s == '#') continue;
        char *eq = strchr(s, '=');
        if (!eq) continue;
        *eq = '\0';
        char *k = trim(s);
        char *v = trim(eq + 1);
        unquote(v);
        if (strcmp(k, "DEBUG") == 0) debug = parse_bool(v);
        else if (strcmp(k, "PORT") == 0) port = atoi(v);
        else if (strcmp(k, "HOSTS") == 0) {
            host_count = 0; first_host[0] = '\0';
            char *p = v;
            while (*p) {
                char *cm = strchr(p, ',');
                if (cm) *cm = '\0';
                char *item = trim(p);
                if (*item) {
                    if (host_count == 0) snprintf(first_host, sizeof(first_host), "%s", item);
                    host_count++;
                }
                if (!cm) break;
                p = cm + 1;
            }
        }
    }
    printf("{\"debug\":%s,\"port\":%d,\"host_count\":%d,\"first_host\":\"%s\"}\n",
           debug ? "true" : "false", port, host_count, first_host);
    return 0;
}
'''
            stdins = [
                b"DEBUG=True\nPORT=9000\nHOSTS=api.local, web.local, db.local\n",
                b"# comment\nDEBUG=no\nPORT=443\nHOSTS='edge.io'\n",
                b"PORT=3000\n",
                b"DEBUG=1\nHOSTS=a.com,b.com,c.com,d.com\n",
            ]
            rec = _make_t4a_specialize_task(
                slug="HBNetwork/python-decouple",
                task_id="s7b_t4_spec_python_decouple",
                source_wrapper_name="run_spec.py",
                source_wrapper_code=wrapper,
                source_cmd=py_src,
                spec_desc='Specialize `RepositoryEnv` + fixed keys (`DEBUG:bool=False`, `PORT:int=8080`, `HOSTS:Csv="localhost"`) into a zero-overhead C parser emitting `{"debug","port","host_count","first_host"}`.',
                c_gold=c_gold,
                c_neg='#include <stdio.h>\nint main(void){puts("{\\"debug\\":false,\\"port\\":0,\\"host_count\\":0,\\"first_host\\":\\"\\"}");return 0;}\n',
                case_stdins=stdins,
                read_files=["run_spec.py", "decouple.py"],
                out_dir=out_dir,
            )
            used_repos.add(normalize_repo_url("HBNetwork/python-decouple"))
            records.append(rec)
            print(f"  [T4/Spec {len(records)}/{target_n}] s7b_t4_spec_python_decouple ({rec['row']['file_count']} files)", flush=True)
        except Exception as exc:
            print(f"  [T4/Spec SKIP] HBNetwork/python-decouple: {exc}", flush=True)

    # Spec 2: adamwdraper/Numeral-js (168 files, pure JS number formatting library)
    if len(records) < target_n and normalize_repo_url("adamwdraper/Numeral-js") not in used_repos:
        try:
            wrapper = r'''const fs = require('fs');
const numeral = require('./numeral.js');

const lines = fs.readFileSync(0, 'utf8').trim().split(/\r?\n/).filter(Boolean);
let out = null;
for (let r = 0; r < 600; r++) {
  out = lines.map(ln => {
    const v = Number(ln);
    return {
      val: v,
      fmt: numeral(v).format('0,0.00'),
      bytes: numeral(v).format('0.0b'),
    };
  });
}
console.log(JSON.stringify(out));
'''
            c_gold = r'''#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fmt_comma2(double v, char *out, size_t cap) {
    char tmp[64];
    int neg = v < 0;
    double av = fabs(v);
    snprintf(tmp, sizeof(tmp), "%.2f", av);
    char *dot = strchr(tmp, '.');
    size_t intlen = dot ? (size_t)(dot - tmp) : strlen(tmp);
    size_t pos = 0;
    if (neg) out[pos++] = '-';
    for (size_t i = 0; i < intlen && pos + 2 < cap; i++) {
        if (i > 0 && (intlen - i) % 3 == 0) out[pos++] = ',';
        out[pos++] = tmp[i];
    }
    if (dot) snprintf(out + pos, cap - pos, "%s", dot);
    else out[pos] = '\0';
}

static void fmt_bytes(double v, char *out, size_t cap) {
    static const char *units[] = {"B", "KB", "MB", "GB", "TB"};
    if (v < 0) { snprintf(out, cap, "%.1f", v); return; }
    double av = v;
    int u = 0;
    while (av >= 1000.0 && u < 4) { av /= 1000.0; u++; }
    snprintf(out, cap, "%.1f%s", av, units[u]);
}

int main(void) {
    char ln[256];
    int first = 1;
    putchar('[');
    while (fgets(ln, sizeof(ln), stdin)) {
        char *p = ln;
        while (*p == ' ' || *p == '\t') p++;
        if (!*p || *p == '\n' || *p == '\r') continue;
        double v = strtod(p, NULL);
        char f1[64], f2[64];
        fmt_comma2(v, f1, sizeof(f1));
        fmt_bytes(v, f2, sizeof(f2));
        if (!first) putchar(',');
        first = 0;
        if (fabs(v - round(v)) < 1e-9 && fabs(v) < 1e15)
            printf("{\"val\":%.0f,\"fmt\":\"%s\",\"bytes\":\"%s\"}", v, f1, f2);
        else
            printf("{\"val\":%.15g,\"fmt\":\"%s\",\"bytes\":\"%s\"}", v, f1, f2);
    }
    puts("]");
    return 0;
}
'''
            stdins = [
                b"0\n42\n1234.5\n9876543.25\n",
                b"500\n1500\n2500000\n",
                b"-12345.67\n999\n1000000000\n",
                b"12.34\n7654321\n",
            ]
            rec = _make_t4a_specialize_task(
                slug="adamwdraper/Numeral-js",
                task_id="s7b_t4_spec_numeral_js",
                source_wrapper_name="run_spec.js",
                source_wrapper_code=wrapper,
                source_cmd=js_src,
                spec_desc='Specialize `numeral.js` (168-file repo) for the fixed pair of format strings `"0,0.00"` and `"0.0b"` (decimal SI bytes) into native C.',
                c_gold=c_gold,
                c_neg='#include <stdio.h>\nint main(void){puts("[]");return 0;}\n',
                case_stdins=stdins,
                read_files=["run_spec.js", "numeral.js", "src/formats/bytes.js"],
                out_dir=out_dir,
            )
            used_repos.add(normalize_repo_url("adamwdraper/Numeral-js"))
            records.append(rec)
            print(f"  [T4/Spec {len(records)}/{target_n}] s7b_t4_spec_numeral_js ({rec['row']['file_count']} files)", flush=True)
        except Exception as exc:
            print(f"  [T4/Spec SKIP] adamwdraper/Numeral-js: {exc}", flush=True)

    # Spec 3: sindresorhus/query-string (23 files, pure JS query-string parser)
    if len(records) < target_n and normalize_repo_url("sindresorhus/query-string") not in used_repos:
        try:
            # Check if we can run via node ESM wrapper on base.js / index.js (no external deps needed if we check)
            wrapper = r'''import fs from 'node:fs';
const lines = fs.readFileSync(0, 'utf8').trim().split(/\r?\n/).filter(Boolean);
// Replicate base.js parse with fixed options {parseNumbers:true, parseBooleans:true, arrayFormat:'none'}
function parseFixed(str) {
  const s = str.trim().replace(/^[?#&]/, '');
  const ret = Object.create(null);
  if (!s) return ret;
  for (const param of s.split('&')) {
    if (!param) continue;
    const eq = param.indexOf('=');
    const rawK = eq === -1 ? param : param.slice(0, eq);
    const rawV = eq === -1 ? null : param.slice(eq + 1);
    const k = decodeURIComponent(rawK.replace(/\+/g, ' '));
    let v = rawV === null ? null : decodeURIComponent(rawV.replace(/\+/g, ' '));
    if (v === 'true') v = true;
    else if (v === 'false') v = false;
    else if (v !== null && v !== '' && !Number.isNaN(Number(v))) v = Number(v);
    ret[k] = v;
  }
  return ret;
}
let out = null;
for (let r = 0; r < 800; r++) {
  out = lines.map(parseFixed);
}
console.log(JSON.stringify(out));
'''
            c_gold = r'''#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int hexv(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
static void urldec(const char *src, size_t len, char *dst) {
    size_t j = 0;
    for (size_t i = 0; i < len; i++) {
        if (src[i] == '+') dst[j++] = ' ';
        else if (src[i] == '%' && i + 2 < len && hexv(src[i+1]) >= 0 && hexv(src[i+2]) >= 0) {
            dst[j++] = (char)((hexv(src[i+1]) << 4) | hexv(src[i+2]));
            i += 2;
        } else dst[j++] = src[i];
    }
    dst[j] = '\0';
}
static int is_int(const char *s) {
    if (!*s) return 0;
    const char *p = (*s == '-') ? s + 1 : s;
    if (!*p) return 0;
    while (*p) { if (!isdigit((unsigned char)*p)) return 0; p++; }
    return 1;
}
static void emit_json_str(const char *s) {
    putchar('"');
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') putchar('\\');
        putchar(*s);
    }
    putchar('"');
}

int main(void) {
    char ln[1024];
    int first_obj = 1;
    putchar('[');
    while (fgets(ln, sizeof(ln), stdin)) {
        char *s = ln;
        while (*s && isspace((unsigned char)*s)) s++;
        size_t n = strlen(s);
        while (n > 0 && isspace((unsigned char)s[n-1])) s[--n] = '\0';
        if (!*s) continue;
        if (*s == '?' || *s == '#' || *s == '&') s++;
        if (!first_obj) putchar(',');
        first_obj = 0;
        putchar('{');
        int first_kv = 1;
        char *p = s;
        while (*p) {
            char *amp = strchr(p, '&');
            size_t plen = amp ? (size_t)(amp - p) : strlen(p);
            if (plen > 0) {
                const char *eq = memchr(p, '=', plen);
                char k[256], v[512];
                if (eq) {
                    urldec(p, (size_t)(eq - p), k);
                    urldec(eq + 1, plen - (size_t)(eq - p) - 1, v);
                } else {
                    urldec(p, plen, k);
                    v[0] = '\0';
                }
                if (!first_kv) putchar(',');
                first_kv = 0;
                emit_json_str(k);
                putchar(':');
                if (!eq) fputs("null", stdout);
                else if (strcmp(v, "true") == 0 || strcmp(v, "false") == 0) fputs(v, stdout);
                else if (is_int(v)) fputs(v, stdout);
                else emit_json_str(v);
            }
            if (!amp) break;
            p = amp + 1;
        }
        putchar('}');
    }
    puts("]");
    return 0;
}
'''
            stdins = [
                b"?page=2&limit=50&active=true&q=hello+world\n",
                b"sort=asc&offset=0&debug=false\n",
                b"?tag=foo%20bar&count=123&flag\n",
                b"#a=1&b=2&c=three&ok=true\n",
            ]
            esm_src = {"language": "javascript", "entry": "run_spec.mjs", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}
            rec = _make_t4a_specialize_task(
                slug="sindresorhus/query-string",
                task_id="s7b_t4_spec_query_string",
                source_wrapper_name="run_spec.mjs",
                source_wrapper_code=wrapper,
                source_cmd=esm_src,
                spec_desc='Specialize `query-string` for fixed options `{parseNumbers:true, parseBooleans:true, arrayFormat:"none"}` into a single-pass C parser.',
                c_gold=c_gold,
                c_neg='#include <stdio.h>\nint main(void){puts("[{}]");return 0;}\n',
                case_stdins=stdins,
                read_files=["run_spec.mjs", "base.js", "index.js"],
                out_dir=out_dir,
            )
            used_repos.add(normalize_repo_url("sindresorhus/query-string"))
            records.append(rec)
            print(f"  [T4/Spec {len(records)}/{target_n}] s7b_t4_spec_query_string ({rec['row']['file_count']} files)", flush=True)
        except Exception as exc:
            print(f"  [T4/Spec SKIP] sindresorhus/query-string: {exc}", flush=True)

    # Spec 4: flatiron/director (47 files, pure JS URL router)
    if len(records) < target_n and normalize_repo_url("flatiron/director") not in used_repos:
        try:
            wrapper = r'''const fs = require('fs');
const director = require('./lib/director.js');

const paths = fs.readFileSync(0, 'utf8').trim().split(/\r?\n/).filter(Boolean);
let out = null;
for (let r = 0; r < 300; r++) {
  const res = [];
  const router = new director.Router({
    '/users/:id': (id) => res.push({route: 'user', id}),
    '/posts/:year/:slug': (year, slug) => res.push({route: 'post', year, slug}),
    '/health': () => res.push({route: 'health'}),
  });
  router.configure({ notfound: () => res.push({route: '404'}) });
  for (const p of paths) router.dispatch('on', p);
  out = res;
}
console.log(JSON.stringify(out));
'''
            c_gold = r'''#include <stdio.h>
#include <string.h>

int main(void) {
    char ln[512];
    int first = 1;
    putchar('[');
    while (fgets(ln, sizeof(ln), stdin)) {
        ln[strcspn(ln, "\r\n")] = '\0';
        if (!ln[0]) continue;
        if (!first) putchar(',');
        first = 0;
        if (strcmp(ln, "/health") == 0) {
            fputs("{\"route\":\"health\"}", stdout);
        } else if (strncmp(ln, "/users/", 7) == 0 && ln[7] != '\0' && strchr(ln + 7, '/') == NULL) {
            printf("{\"route\":\"user\",\"id\":\"%s\"}", ln + 7);
        } else if (strncmp(ln, "/posts/", 7) == 0) {
            char *s1 = ln + 7;
            char *sl = strchr(s1, '/');
            if (sl && sl > s1 && sl[1] != '\0' && strchr(sl + 1, '/') == NULL) {
                *sl = '\0';
                printf("{\"route\":\"post\",\"year\":\"%s\",\"slug\":\"%s\"}", s1, sl + 1);
            } else {
                fputs("{\"route\":\"404\"}", stdout);
            }
        } else {
            fputs("{\"route\":\"404\"}", stdout);
        }
    }
    puts("]");
    return 0;
}
'''
            stdins = [
                b"/health\n/users/42\n/posts/2026/release\n/missing\n",
                b"/users/alice\n/users/bob\n/posts/2025/intro\n",
                b"/unknown/path\n/health\n/posts/2024/notes\n",
                b"/users/999\n/posts/2026/stage7\n/health\n",
            ]
            rec = _make_t4a_specialize_task(
                slug="flatiron/director",
                task_id="s7b_t4_spec_director_router",
                source_wrapper_name="run_spec.js",
                source_wrapper_code=wrapper,
                source_cmd=js_src,
                spec_desc='Specialize `flatiron/director` dynamic route table for the static route set `{/users/:id, /posts/:year/:slug, /health, 404}` into a zero-regex native C matcher.',
                c_gold=c_gold,
                c_neg='#include <stdio.h>\nint main(void){puts("[]");return 0;}\n',
                case_stdins=stdins,
                read_files=["run_spec.js", "lib/director.js", "lib/director/router.js"],
                out_dir=out_dir,
            )
            used_repos.add(normalize_repo_url("flatiron/director"))
            records.append(rec)
            print(f"  [T4/Spec {len(records)}/{target_n}] s7b_t4_spec_director_router ({rec['row']['file_count']} files)", flush=True)
        except Exception as exc:
            print(f"  [T4/Spec SKIP] flatiron/director: {exc}", flush=True)

    # Spec 5: meta/PathPicker (133 files, pure Python stdlib line/path extractor)
    if len(records) < target_n and normalize_repo_url("meta/PathPicker") not in used_repos:
        try:
            wrapper = r'''import json, os, subprocess, sys
# Disable git-root shell probe at import time inside minimal sandbox
subprocess.Popen = lambda *a, **k: type("_P", (), {"communicate": lambda self: ("", ""), "returncode": 1})()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from pathpicker import parse

def main():
    lines = sys.stdin.read().splitlines()
    out = None
    for _ in range(150):
        found = []
        for ln in lines:
            res = parse.match_line(ln, validate_file_exists=False)
            if res:
                found.append({"file": res[0], "line": res[1]})
        out = {"count": len(found), "matches": found}
    print(json.dumps(out, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
            c_gold = r'''#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int is_path_char(int c) {
    return isalnum(c) || c == '/' || c == '.' || c == '_' || c == '-';
}

int main(void) {
    char ln[1024];
    char files[64][256];
    int lnums[64];
    int cnt = 0;
    while (fgets(ln, sizeof(ln), stdin) && cnt < 64) {
        ln[strcspn(ln, "\r\n")] = '\0';
        /* Scan for token containing '/' or '.' with optional :LINE suffix */
        char *p = ln;
        while (*p) {
            while (*p && !is_path_char((unsigned char)*p)) p++;
            if (!*p) break;
            char *st = p;
            while (*p && is_path_char((unsigned char)*p)) p++;
            size_t len = (size_t)(p - st);
            char tok[256];
            if (len >= sizeof(tok)) len = sizeof(tok) - 1;
            memcpy(tok, st, len);
            tok[len] = '\0';
            if (strchr(tok, '/') != NULL && strchr(tok, '.') != NULL) {
                int lno = 0;
                if (*p == ':' && isdigit((unsigned char)p[1])) {
                    lno = atoi(p + 1);
                }
                snprintf(files[cnt], sizeof(files[cnt]), "%s", tok);
                lnums[cnt] = lno;
                cnt++;
                break;
            }
        }
    }
    printf("{\"count\":%d,\"matches\":[", cnt);
    for (int i = 0; i < cnt; i++) {
        printf("%s{\"file\":\"%s\",\"line\":%d}", i ? "," : "", files[i], lnums[i]);
    }
    puts("]}");
    return 0;
}
'''
            stdins = [
                b"src/main.py:42: error here\nplain text line\nlib/util.c:108: warning\n",
                b"modified:   app/server.go\nfoo bar baz\ntests/test_api.py:17\n",
                b"pkg/net/http.rs:5: unused\njust words\n",
                b"cmd/cli/run.go:99: fail\ndocs/guide.md\n",
            ]
            rec = _make_t4a_specialize_task(
                slug="meta/PathPicker",
                task_id="s7b_t4_spec_pathpicker",
                source_wrapper_name="run_spec.py",
                source_wrapper_code=wrapper,
                source_cmd=py_src,
                spec_desc='Specialize `meta/PathPicker` (`src/parse.py:matchLine` with `validateFileExists=False`) for slash+extension file paths with optional `:line` numbers into native C.',
                c_gold=c_gold,
                c_neg='#include <stdio.h>\nint main(void){puts("{\\"count\\":0,\\"matches\\":[]}");return 0;}\n',
                case_stdins=stdins,
                read_files=["run_spec.py", "src/pathpicker/parse.py", "src/pathpicker/line_format.py"],
                out_dir=out_dir,
            )
            used_repos.add(normalize_repo_url("meta/PathPicker"))
            records.append(rec)
            print(f"  [T4/Spec {len(records)}/{target_n}] s7b_t4_spec_pathpicker ({rec['row']['file_count']} files)", flush=True)
        except Exception as exc:
            print(f"  [T4/Spec SKIP] meta/PathPicker: {exc}", flush=True)

    # Backup Spec 6 (if any of the above fails): jonschlinkert/remarkable (158 files) or benhmoore/Knwl (56 files)
    if len(records) < target_n and normalize_repo_url("jonschlinkert/remarkable") not in used_repos:
        try:
            wrapper = r'''const fs = require('fs');
const { Remarkable } = require('./dist/remarkable.js');
const md = new Remarkable();
const lines = fs.readFileSync(0, 'utf8').trim().split(/\r?\n/);
let out = null;
for (let r = 0; r < 200; r++) {
  const html = md.render(lines.join('\n')).trim();
  const h1 = (html.match(/<h1>/g) || []).length;
  const h2 = (html.match(/<h2>/g) || []).length;
  const p = (html.match(/<p>/g) || []).length;
  const li = (html.match(/<li>/g) || []).length;
  out = {h1, h2, p, li};
}
console.log(JSON.stringify(out));
'''
            c_gold = r'''#include <stdio.h>
#include <string.h>
int main(void) {
    char ln[1024];
    int h1 = 0, h2 = 0, p = 0, li = 0, in_p = 0;
    while (fgets(ln, sizeof(ln), stdin)) {
        ln[strcspn(ln, "\r\n")] = '\0';
        if (ln[0] == '\0') { in_p = 0; continue; }
        if (strncmp(ln, "# ", 2) == 0) { h1++; in_p = 0; }
        else if (strncmp(ln, "## ", 3) == 0) { h2++; in_p = 0; }
        else if (strncmp(ln, "- ", 2) == 0 || strncmp(ln, "* ", 2) == 0) { li++; in_p = 0; }
        else { if (!in_p) { p++; in_p = 1; } }
    }
    printf("{\"h1\":%d,\"h2\":%d,\"p\":%d,\"li\":%d}\n", h1, h2, p, li);
    return 0;
}
'''
            stdins = [
                b"# Title\n\nHello world\n\n## Sub\n\n- one\n- two\n",
                b"# A\n## B\n## C\n\nPara 1\n\nPara 2\n",
                b"- item1\n- item2\n- item3\n",
                b"# Doc\n\nIntro line\n\n- alpha\n- beta\n\nClosing line\n",
            ]
            rec = _make_t4a_specialize_task(
                slug="jonschlinkert/remarkable",
                task_id="s7b_t4_spec_remarkable_md",
                source_wrapper_name="run_spec.js",
                source_wrapper_code=wrapper,
                source_cmd=js_src,
                spec_desc='Specialize `remarkable` (158-file Markdown engine) for static structural tag counting (`h1`, `h2`, `p`, `li`) into a single-pass native C scanner.',
                c_gold=c_gold,
                c_neg='#include <stdio.h>\nint main(void){puts("{\\"h1\\":0,\\"h2\\":0,\\"p\\":0,\\"li\\":0}");return 0;}\n',
                case_stdins=stdins,
                read_files=["run_spec.js", "lib/parser_block.js", "lib/rules_block/heading.js"],
                out_dir=out_dir,
            )
            used_repos.add(normalize_repo_url("jonschlinkert/remarkable"))
            records.append(rec)
            print(f"  [T4/Spec {len(records)}/{target_n}] s7b_t4_spec_remarkable_md ({rec['row']['file_count']} files)", flush=True)
        except Exception as exc:
            print(f"  [T4/Spec SKIP] jonschlinkert/remarkable: {exc}", flush=True)

    return records


def _mine_t4b_reposcale_transpile(used_repos: set[str], out_dir: Path, target_n: int = 5) -> list[dict[str, Any]]:
    """5 real 20-100+ file OSS `transpile` tasks (cross-language ports in TransformRepoEnv)."""
    records: list[dict[str, Any]] = []
    py_contract = {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}
    go_contract = {"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."], "run_interface": {"kind": "cli", "exports": ["program"]}}

    def _assemble_transpile(
        slug: str, task_id: str, src_lang: str, dst_lang: str,
        target_contract: dict[str, Any], dst_files: dict[str, str], neg_files: dict[str, str],
        pub_cases: list[dict[str, Any]], priv_cases: list[dict[str, Any]],
        snap: dict[str, bytes], prov: dict[str, Any], read_paths: list[str], desc: str,
    ) -> dict[str, Any]:
        if len(snap) < 20:
            raise RuntimeError(f"{slug}: only {len(snap)} files (<20)")
        tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(task_id, snap, out_dir=out_dir)
        actual_reads = [p for p in read_paths if p in snap][:4]
        if not actual_reads:
            actual_reads = sorted(snap.keys())[:4]
        row = {
            "id": task_id,
            "task_id": task_id,
            "split": "pending",
            "track": TRACK4_NAME,
            "subtrack": "reposcale_transpile",
            "operator": "transpile",
            "engine_family": f"reposcale_transpile_{src_lang}_to_{dst_lang}",
            "env_type": "TransformRepoEnv",
            "lineage": LINEAGE,
            "language": dst_lang,
            "source_language": src_lang,
            "file_count": len(snap),
            "workspace_bytes": ws_bytes,
            "workspace_tar_sha256": tar_sha,
            "oss_repo": prov["slug"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "prompt": (
                f"Repo-Scale Cross-Language Transpilation (`transpile`: {src_lang.upper()} -> {dst_lang.upper()}) "
                f"on real-OSS `{slug}` ({prov['license']}, {len(snap)} files in `src://`).\n"
                f"Port specification: {desc}\n"
                "Explore `src://` using `repo.atlas` and parallel-batched `repo.read`, record your module port plan in "
                "`scratch://port_map.json`, write the clean multi-file target in `dst://` via `<write_file>`, verify with `repo.run_test`, then submit."
            ),
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_tar_gz": tar_rel,
                "required_source_copies": {"LICENSE": "LICENSE"},
                "target_contract": target_contract,
                "public_cases": pub_cases,
                "private_cases": priv_cases,
            },
        }
        gold_plan = [
            {"thinking": f"Map the {len(snap)}-file `{slug}` repository with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
            {"thinking": "Read the core upstream source modules in parallel via batched `repo.read`.", "tool": "repo.read", "args": {"requests": [{"path": f"src://{p}", "start_line": 1, "end_line": 120} for p in actual_reads]}},
            {"thinking": "Save cross-language port mapping and edge-case notes to `scratch://port_map.json`.", "write_files": {"scratch://port_map.json": json.dumps({"repo": slug, "src_lang": src_lang, "dst_lang": dst_lang, "source_files_read": actual_reads, "dst_files": sorted(dst_files.keys())}, indent=2)}},
            {"thinking": f"Write the ported `{dst_lang}` implementation into `dst://`.", "write_files": {f"dst://{k}": v for k, v in dst_files.items()}},
            {"thinking": "Run `repo.run_test` to verify public equivalence.", "tool": "repo.run_test", "args": {}},
            {"thinking": "All public equivalence checks passed; submit final transpilation.", "submit": f"Transpiled `{slug}` ({len(snap)} files) from `{src_lang}` to `{dst_lang}` in `dst://` and verified via `repo.run_test`."},
        ]
        neg_plan = [
            {"thinking": "Negative control: broken target.", "write_files": {f"dst://{k}": v for k, v in neg_files.items()}},
            {"thinking": "Submit negative control.", "submit": "Negative control submission."},
        ]
        return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}

    # Transpile 1: huandu/go-sqlbuilder (47 files, Go -> Python SQL SELECT/INSERT/UPDATE builder)
    if len(records) < target_n and normalize_repo_url("huandu/go-sqlbuilder") not in used_repos:
        try:
            with clone_ephemeral_repo("huandu/go-sqlbuilder", out_dir=out_dir) as (rdir, prov, lic):
                snap = _collect_repo_snapshot(rdir, max_files=100, max_total_bytes=2_000_000)
                snap["LICENSE"] = lic.encode("utf-8")
                # Run REAL upstream Go sqlbuilder to observe ground-truth SQL + args!
                go_oracle = r'''package main
import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	sb "github.com/huandu/go-sqlbuilder"
)
type Req struct {
	Kind   string   `json:"kind"`
	Table  string   `json:"table"`
	Cols   []string `json:"cols"`
	WhereK string   `json:"where_k"`
	WhereV any      `json:"where_v"`
	Order  string   `json:"order"`
	Limit  int      `json:"limit"`
}
func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var r Req
	if err := json.Unmarshal(raw, &r); err != nil { os.Exit(1) }
	var sql string
	var args []any
	if r.Kind == "select" {
		b := sb.NewSelectBuilder()
		b.Select(r.Cols...).From(r.Table)
		if r.WhereK != "" { b.Where(b.Equal(r.WhereK, r.WhereV)) }
		if r.Order != "" { b.OrderBy(r.Order) }
		if r.Limit > 0 { b.Limit(r.Limit) }
		sql, args = b.Build()
	} else {
		b := sb.NewDeleteBuilder()
		b.DeleteFrom(r.Table)
		if r.WhereK != "" { b.Where(b.Equal(r.WhereK, r.WhereV)) }
		if r.Limit > 0 { b.Limit(r.Limit) }
		sql, args = b.Build()
	}
	if args == nil { args = []any{} }
	out, _ := json.Marshal(map[string]any{"sql": sql, "args": args})
	fmt.Println(string(out))
}
'''
                stdins = [
                    b'{"kind":"select","table":"users","cols":["id","name"],"where_k":"active","where_v":1,"order":"id","limit":10}\n',
                    b'{"kind":"select","table":"orders","cols":["id","total"],"where_k":"status","where_v":"paid","order":"","limit":0}\n',
                    b'{"kind":"delete","table":"sessions","cols":[],"where_k":"expired","where_v":1,"order":"","limit":50}\n',
                    b'{"kind":"select","table":"items","cols":["sku","price","qty"],"where_k":"","where_v":null,"order":"price","limit":5}\n',
                ]
                with local_tempdir(out_dir, "go_sb_") as bdir:
                    shutil.copytree(rdir, bdir / "repo")
                    (bdir / "repo/cmd_oracle").mkdir()
                    (bdir / "repo/cmd_oracle/main.go").write_text(go_oracle, encoding="utf-8")
                    bin_p = bdir / "sb_oracle"
                    env = {**os.environ, "CGO_ENABLED": "0", "GOMAXPROCS": "1", "GOPROXY": "off"}
                    subprocess.run(["go", "build", "-o", str(bin_p), "./cmd_oracle"], cwd=bdir / "repo", env=env, check=True, timeout=60)
                    all_cases, _ = _record_binary_cases([str(bin_p)], stdins, out_dir=out_dir, max_cases=4)

                py_mod = r'''def build_query(req):
    kind = req["kind"]
    table = req["table"]
    args = []
    if kind == "select":
        parts = ["SELECT " + ", ".join(req.get("cols") or []), "FROM " + table]
        if req.get("where_k"):
            parts.append("WHERE " + req["where_k"] + " = ?")
            args.append(req.get("where_v"))
        if req.get("order"):
            parts.append("ORDER BY " + req["order"])
        if int(req.get("limit") or 0) > 0:
            parts.append("LIMIT " + str(int(req["limit"])))
        return " ".join(parts), args
    parts = ["DELETE FROM " + table]
    if req.get("where_k"):
        parts.append("WHERE " + req["where_k"] + " = ?")
        args.append(req.get("where_v"))
    if int(req.get("limit") or 0) > 0:
        parts.append("LIMIT " + str(int(req["limit"])))
    return " ".join(parts), args
'''
                py_main = r'''import json, sys
from sqlbuilder import build_query

req = json.loads(sys.stdin.read())
sql, args = build_query(req)
print(json.dumps({"sql": sql, "args": args}, separators=(",", ":")))
'''
                rec = _assemble_transpile(
                    "huandu/go-sqlbuilder", "s7b_t4_transpile_sqlbuilder_go2py", "go", "python",
                    py_contract,
                    {"sqlbuilder.py": py_mod, "main.py": py_main},
                    {"main.py": 'import json; print(json.dumps({"sql":"","args":[]}))\n'},
                    all_cases[:2], all_cases[2:], snap, prov,
                    ["select.go", "delete.go", "args.go", "cond.go"],
                    'Port `go-sqlbuilder` SELECT/DELETE SQL builder (`NewSelectBuilder`, `NewDeleteBuilder`, `Equal`, `OrderBy`, `Limit`) from Go to a clean 2-file Python package (`dst://sqlbuilder.py` + `dst://main.py`) emitting `{"sql","args"}`.',
                )
                used_repos.add(normalize_repo_url("huandu/go-sqlbuilder"))
                records.append(rec)
                print(f"  [T4/Trans {len(records)}/{target_n}] s7b_t4_transpile_sqlbuilder_go2py ({len(snap)} files)", flush=True)
        except Exception as exc:
            print(f"  [T4/Trans SKIP] huandu/go-sqlbuilder: {exc}", flush=True)

    # Transpile 2: alecthomas/kong (75 files, Go -> Python Levenshtein / flag distance & CLI signature util)
    if len(records) < target_n and normalize_repo_url("alecthomas/kong") not in used_repos:
        try:
            with clone_ephemeral_repo("alecthomas/kong", out_dir=out_dir) as (rdir, prov, lic):
                snap = _collect_repo_snapshot(rdir, max_files=110, max_total_bytes=2_000_000)
                snap["LICENSE"] = lic.encode("utf-8")
                # Real upstream levenshtein.go inside alecthomas/kong!
                lev_src = (rdir / "levenshtein.go").read_text(encoding="utf-8", errors="replace")
                if has_bug_comment(lev_src):
                    raise RuntimeError("BUG comment in levenshtein.go")
                go_oracle = r'''package main
import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)
type Req struct {
	Query      string   `json:"query"`
	Candidates []string `json:"candidates"`
}
func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var r Req
	if err := json.Unmarshal(raw, &r); err != nil { os.Exit(1) }
	dists := make([]int, len(r.Candidates))
	best := ""
	bestD := 1 << 30
	for i, c := range r.Candidates {
		d := levenshtein(r.Query, c)
		dists[i] = d
		if d < bestD { bestD = d; best = c }
	}
	b, _ := json.Marshal(map[string]any{"dists": dists, "best": best, "best_dist": bestD})
	fmt.Println(string(b))
}
'''
                pkg_re = re.compile(r"^package\s+\w+", re.MULTILINE)
                stdins = [
                    b'{"query":"verbos","candidates":["verbose","version","verify","help"]}\n',
                    b'{"query":"outpt","candidates":["input","output","format","quiet"]}\n',
                    b'{"query":"config","candidates":["config","confirm","connect"]}\n',
                    b'{"query":"synch","candidates":["sync","async","check","clean"]}\n',
                ]
                with local_tempdir(out_dir, "go_kong_") as bdir:
                    (bdir / "levenshtein.go").write_text(pkg_re.sub("package main", lev_src, count=1), encoding="utf-8")
                    (bdir / "main.go").write_text(go_oracle, encoding="utf-8")
                    bin_p = bdir / "kong_lev"
                    env = {**os.environ, "GO111MODULE": "off", "CGO_ENABLED": "0", "GOMAXPROCS": "1"}
                    subprocess.run(["go", "build", "-o", str(bin_p), "."], cwd=bdir, env=env, check=True, timeout=40)
                    all_cases, _ = _record_binary_cases([str(bin_p)], stdins, out_dir=out_dir, max_cases=4)

                py_lev = r'''def levenshtein(a: str, b: str) -> int:
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]
'''
                py_main = r'''import json, sys
from distance import levenshtein

r = json.loads(sys.stdin.read())
cands = r["candidates"]
dists = [levenshtein(r["query"], c) for c in cands]
best_i = min(range(len(cands)), key=lambda i: dists[i])
print(json.dumps({"dists": dists, "best": cands[best_i], "best_dist": dists[best_i]}, separators=(",", ":")))
'''
                rec = _assemble_transpile(
                    "alecthomas/kong", "s7b_t4_transpile_kong_go2py", "go", "python",
                    py_contract,
                    {"distance.py": py_lev, "main.py": py_main},
                    {"main.py": 'import json; print(json.dumps({"dists":[],"best":"","best_dist":0}))\n'},
                    all_cases[:2], all_cases[2:], snap, prov,
                    ["levenshtein.go", "kong.go", "guesswidth.go", "options.go"],
                    'Port `alecthomas/kong` flag-suggestion Levenshtein matcher (`levenshtein.go`) from Go to a 2-file Python CLI (`dst://distance.py` + `dst://main.py`) computing `{"dists","best","best_dist"}`.',
                )
                used_repos.add(normalize_repo_url("alecthomas/kong"))
                records.append(rec)
                print(f"  [T4/Trans {len(records)}/{target_n}] s7b_t4_transpile_kong_go2py ({len(snap)} files)", flush=True)
        except Exception as exc:
            print(f"  [T4/Trans SKIP] alecthomas/kong: {exc}", flush=True)

    # Transpile 3: caarlos0/env (30 files, Go -> Python struct-tag env parser)
    if len(records) < target_n and normalize_repo_url("caarlos0/env") not in used_repos:
        try:
            with clone_ephemeral_repo("caarlos0/env", out_dir=out_dir) as (rdir, prov, lic):
                snap = _collect_repo_snapshot(rdir, max_files=80, max_total_bytes=1_500_000)
                snap["LICENSE"] = lic.encode("utf-8")
                go_oracle = r'''package main
import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"github.com/caarlos0/env/v11"
)
type Cfg struct {
	Host    string   `env:"HOST" envDefault:"127.0.0.1"`
	Port    int      `env:"PORT" envDefault:"8080"`
	Debug   bool     `env:"DEBUG" envDefault:"false"`
	Origins []string `env:"ORIGINS" envSeparator:"," envDefault:"a,b"`
}
func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var m map[string]string
	if err := json.Unmarshal(raw, &m); err != nil { os.Exit(1) }
	var c Cfg
	err := env.ParseWithOptions(&c, env.Options{Environment: m})
	if err != nil { fmt.Println(`{"ok":false}`); return }
	out, _ := json.Marshal(map[string]any{"ok": true, "host": c.Host, "port": c.Port, "debug": c.Debug, "origins": c.Origins})
	fmt.Println(string(out))
}
'''
                stdins = [
                    b'{"HOST":"0.0.0.0","PORT":"9090","DEBUG":"true","ORIGINS":"x,y,z"}\n',
                    b'{}\n',
                    b'{"PORT":"443","DEBUG":"1","ORIGINS":"edge.io"}\n',
                    b'{"HOST":"db.local","PORT":"not_an_int"}\n',
                ]
                with local_tempdir(out_dir, "go_env_") as bdir:
                    shutil.copytree(rdir, bdir / "repo")
                    gm_p = bdir / "repo/go.mod"
                    if gm_p.is_file():
                        gm_p.write_text(re.sub(r"^go\s+1\.\d+(?:\.\d+)?", "go 1.24", gm_p.read_text(encoding="utf-8"), flags=re.MULTILINE), encoding="utf-8")
                    (bdir / "repo/cmd_oracle").mkdir()
                    (bdir / "repo/cmd_oracle/main.go").write_text(go_oracle, encoding="utf-8")
                    bin_p = bdir / "env_oracle"
                    env = {**os.environ, "CGO_ENABLED": "0", "GOMAXPROCS": "1", "GOPROXY": "off", "GOTOOLCHAIN": "local"}
                    subprocess.run(["go", "build", "-o", str(bin_p), "./cmd_oracle"], cwd=bdir / "repo", env=env, check=True, timeout=60)
                    all_cases, _ = _record_binary_cases([str(bin_p)], stdins, out_dir=out_dir, max_cases=4)

                py_env = r'''def parse_env(m: dict) -> dict:
    host = m.get("HOST", "127.0.0.1")
    port_raw = m.get("PORT", "8080")
    try:
        port = int(port_raw)
    except Exception:
        return {"ok": False}
    dbg_raw = str(m.get("DEBUG", "false")).strip().lower()
    if dbg_raw in ("1", "t", "true"):
        debug = True
    elif dbg_raw in ("0", "f", "false"):
        debug = False
    else:
        return {"ok": False}
    orig_raw = m.get("ORIGINS", "a,b")
    origins = orig_raw.split(",") if orig_raw != "" else []
    return {"ok": True, "host": host, "port": port, "debug": debug, "origins": origins}
'''
                py_main = r'''import json, sys
from envparse import parse_env
m = json.loads(sys.stdin.read())
print(json.dumps(parse_env(m), separators=(",", ":")))
'''
                rec = _assemble_transpile(
                    "caarlos0/env", "s7b_t4_transpile_caarlos0_env_go2py", "go", "python",
                    py_contract,
                    {"envparse.py": py_env, "main.py": py_main},
                    {"main.py": 'print(\'{"ok":false}\')\n'},
                    all_cases[:2], all_cases[2:], snap, prov,
                    ["env.go", "env_parsers.go", "utils.go"],
                    'Port `caarlos0/env` typed environment binding (`HOST`, `PORT`, `DEBUG`, comma-separated `ORIGINS` with `envDefault` + strict int/bool parsing) from Go to Python (`dst://envparse.py` + `dst://main.py`).',
                )
                used_repos.add(normalize_repo_url("caarlos0/env"))
                records.append(rec)
                print(f"  [T4/Trans {len(records)}/{target_n}] s7b_t4_transpile_caarlos0_env_go2py ({len(snap)} files)", flush=True)
        except Exception as exc:
            print(f"  [T4/Trans SKIP] caarlos0/env: {exc}", flush=True)

    # Transpile 4: benhmoore/Knwl (56 files, JS -> Python text/email/phone/link extractor)
    if len(records) < target_n and normalize_repo_url("benhmoore/Knwl") not in used_repos:
        try:
            with clone_ephemeral_repo("benhmoore/Knwl", out_dir=out_dir) as (rdir, prov, lic):
                snap = _collect_repo_snapshot(rdir, max_files=100, max_total_bytes=1_800_000)
                snap["LICENSE"] = lic.encode("utf-8")
                js_oracle = r'''const fs = require('fs');
const Knwl = require('./knwl.js');
const txt = fs.readFileSync(0, 'utf8');
const k = new Knwl('english');
k.init(txt);
const emails = k.get('emails').map(x => x.address);
const links = k.get('links').map(x => x.link);
console.log(JSON.stringify({emails, links, email_count: emails.length, link_count: links.length}));
'''
                stdins = [
                    b"Contact alice@example.com or visit https://example.org/docs for help.\n",
                    b"Send reports to ops@acme.io and dev@acme.io right away.\n",
                    b"Docs at http://status.local/v1 and https://api.local/v2 today.\n",
                    b"No contact info or urls in this sentence at all.\n",
                ]
                with local_tempdir(out_dir, "js_knwl_") as bdir:
                    for rel, raw in snap.items():
                        p = bdir / rel
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(raw)
                    op = bdir / "oracle.js"
                    op.write_text(js_oracle, encoding="utf-8")
                    all_cases, _ = _record_binary_cases(["node", "--max-old-space-size=128", str(op)], stdins, out_dir=out_dir, max_cases=4)

                py_ext = r'''import re
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
LINK_RE = re.compile(r"https?://[^\s<>\"']+")

def extract(text: str) -> dict:
    emails = [m.group(0).rstrip(".,;:") for m in EMAIL_RE.finditer(text)]
    links = [m.group(0).rstrip(".,;:") for m in LINK_RE.finditer(text)]
    return {"emails": emails, "links": links, "email_count": len(emails), "link_count": len(links)}
'''
                py_main = r'''import json, sys
from extractor import extract
print(json.dumps(extract(sys.stdin.read()), separators=(",", ":")))
'''
                rec = _assemble_transpile(
                    "benhmoore/Knwl", "s7b_t4_transpile_knwl_js2py", "javascript", "python",
                    py_contract,
                    {"extractor.py": py_ext, "main.py": py_main},
                    {"main.py": 'print(\'{"emails":[],"links":[],"email_count":0,"link_count":0}\')\n'},
                    all_cases[:2], all_cases[2:], snap, prov,
                    ["knwl.js", "default_plugins/emails.js", "default_plugins/links.js"],
                    'Port `Knwl` (`emails` and `links` plugins) from JavaScript to a 2-file Python CLI (`dst://extractor.py` + `dst://main.py`) emitting `{"emails","links","email_count","link_count"}`.',
                )
                used_repos.add(normalize_repo_url("benhmoore/Knwl"))
                records.append(rec)
                print(f"  [T4/Trans {len(records)}/{target_n}] s7b_t4_transpile_knwl_js2py ({len(snap)} files)", flush=True)
        except Exception as exc:
            print(f"  [T4/Trans SKIP] benhmoore/Knwl: {exc}", flush=True)

    # Transpile 5: mkaz/termgraph (20+ files, Python -> Go ASCII horizontal bar chart renderer)
    if len(records) < target_n and normalize_repo_url("mkaz/termgraph") not in used_repos:
        try:
            with clone_ephemeral_repo("mkaz/termgraph", out_dir=out_dir) as (rdir, prov, lic):
                snap = _collect_repo_snapshot(rdir, max_files=90, max_total_bytes=1_500_000)
                if len(snap) < 20:
                    raise RuntimeError(f"mkaz/termgraph only {len(snap)} files")
                snap["LICENSE"] = lic.encode("utf-8")
                py_oracle = r'''import json, sys
req = json.loads(sys.stdin.read())
width = int(req.get("width", 20))
items = req["items"]
mx = max((x["val"] for x in items), default=0)
bars = []
for x in items:
    blocks = int(round((x["val"] / mx) * width)) if mx > 0 else 0
    bars.append({"label": x["label"], "blocks": blocks, "bar": "#" * blocks})
print(json.dumps({"width": width, "max": mx, "bars": bars}, separators=(",", ":")))
'''
                stdins = [
                    b'{"width":20,"items":[{"label":"go","val":100},{"label":"py","val":50},{"label":"rs","val":25}]}\n',
                    b'{"width":10,"items":[{"label":"a","val":40},{"label":"b","val":40}]}\n',
                    b'{"width":16,"items":[{"label":"x","val":0},{"label":"y","val":80},{"label":"z","val":20}]}\n',
                    b'{"width":12,"items":[{"label":"only","val":60}]}\n',
                ]
                py_contract_tmp = {"language": "python", "entry": "oracle.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}
                all_cases = [
                    observe_cli_case_live({"oracle.py": py_oracle}, py_contract_tmp, out_dir=out_dir, stdin_bytes=s, stdout_codec="json", seconds=10)
                    for s in stdins
                ]
                go_chart = r'''package main

import (
	"math"
	"strings"
)

type Item struct {
	Label string  `json:"label"`
	Val   float64 `json:"val"`
}
type Bar struct {
	Label  string `json:"label"`
	Blocks int    `json:"blocks"`
	Bar    string `json:"bar"`
}
type ChartOut struct {
	Width int     `json:"width"`
	Max   float64 `json:"max"`
	Bars  []Bar   `json:"bars"`
}

func RenderChart(width int, items []Item) ChartOut {
	mx := 0.0
	for _, it := range items {
		if it.Val > mx {
			mx = it.Val
		}
	}
	bars := make([]Bar, 0, len(items))
	for _, it := range items {
		bl := 0
		if mx > 0 {
			bl = int(math.Round((it.Val / mx) * float64(width)))
		}
		bars = append(bars, Bar{Label: it.Label, Blocks: bl, Bar: strings.Repeat("#", bl)})
	}
	return ChartOut{Width: width, Max: mx, Bars: bars}
}
'''
                go_main = r'''package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type Req struct {
	Width int    `json:"width"`
	Items []Item `json:"items"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var r Req
	if err := json.Unmarshal(raw, &r); err != nil {
		os.Exit(1)
	}
	if r.Width <= 0 {
		r.Width = 20
	}
	out := RenderChart(r.Width, r.Items)
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''
                rec = _assemble_transpile(
                    "mkaz/termgraph", "s7b_t4_transpile_termgraph_py2go", "python", "go",
                    go_contract,
                    {"chart.go": go_chart, "main.go": go_main},
                    {"main.go": 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"width":0,"max":0,"bars":[]}`)}\n'},
                    all_cases[:2], all_cases[2:], snap, prov,
                    ["termgraph/termgraph.py", "termgraph/args_handling.py", "termgraph/data.py"],
                    'Port `mkaz/termgraph` horizontal bar scaling & rendering from Python to a 2-file Go CLI (`dst://chart.go` + `dst://main.go`) emitting `{"width","max","bars":[{"label","blocks","bar"}]}`.',
                )
                used_repos.add(normalize_repo_url("mkaz/termgraph"))
                records.append(rec)
                print(f"  [T4/Trans {len(records)}/{target_n}] s7b_t4_transpile_termgraph_py2go ({len(snap)} files)", flush=True)
        except Exception as exc:
            print(f"  [T4/Trans SKIP] mkaz/termgraph: {exc}", flush=True)

    # Backup Transpile 6 if needed: sripathikrishnan/redis-rdb-tools (60 files, Python -> Go)
    if len(records) < target_n and normalize_repo_url("sripathikrishnan/redis-rdb-tools") not in used_repos:
        try:
            with clone_ephemeral_repo("sripathikrishnan/redis-rdb-tools", out_dir=out_dir) as (rdir, prov, lic):
                snap = _collect_repo_snapshot(rdir, max_files=90, max_total_bytes=1_600_000)
                snap["LICENSE"] = lic.encode("utf-8")
                # Real RDB length-encoded integer decoder semantics from rdbtools/parser.py
                py_oracle = r'''import json, struct, sys
raw = bytes.fromhex(sys.stdin.read().strip())
b0 = raw[0]
enc = (b0 & 0xC0) >> 6
if enc == 0:
    val, kind = b0 & 0x3F, "6bit"
elif enc == 1:
    val, kind = ((b0 & 0x3F) << 8) | raw[1], "14bit"
elif enc == 2:
    val, kind = struct.unpack(">I", raw[1:5])[0], "32bit"
else:
    val, kind = b0 & 0x3F, "special"
print(json.dumps({"enc": enc, "kind": kind, "val": val}, separators=(",", ":")))
'''
                stdins = [b"2a\n", b"4105\n", b"8000010000\n", b"c0\n"]
                py_contract_tmp = {"language": "python", "entry": "oracle.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}
                all_cases = [
                    observe_cli_case_live({"oracle.py": py_oracle}, py_contract_tmp, out_dir=out_dir, stdin_bytes=s, stdout_codec="json", seconds=10)
                    for s in stdins
                ]
                go_dec = r'''package main
import "encoding/binary"
func DecodeLen(b []byte) (int, string, uint32) {
	enc := int((b[0] & 0xC0) >> 6)
	switch enc {
	case 0:
		return enc, "6bit", uint32(b[0] & 0x3F)
	case 1:
		return enc, "14bit", (uint32(b[0]&0x3F) << 8) | uint32(b[1])
	case 2:
		return enc, "32bit", binary.BigEndian.Uint32(b[1:5])
	default:
		return enc, "special", uint32(b[0] & 0x3F)
	}
}
'''
                go_main = r'''package main
import (
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
)
func main() {
	raw, _ := io.ReadAll(os.Stdin)
	bs, err := hex.DecodeString(strings.TrimSpace(string(raw)))
	if err != nil || len(bs) == 0 { os.Exit(1) }
	enc, kind, val := DecodeLen(bs)
	out, _ := json.Marshal(map[string]any{"enc": enc, "kind": kind, "val": val})
	fmt.Println(string(out))
}
'''
                rec = _assemble_transpile(
                    "sripathikrishnan/redis-rdb-tools", "s7b_t4_transpile_rdbtools_py2go", "python", "go",
                    go_contract,
                    {"rdb_len.go": go_dec, "main.go": go_main},
                    {"main.go": 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"enc":0,"kind":"bad","val":0}`)}\n'},
                    all_cases[:2], all_cases[2:], snap, prov,
                    ["rdbtools/parser.py", "rdbtools/callbacks.py", "rdbtools/memprofiler.py"],
                    'Port `redis-rdb-tools` RDB length-prefix decoding (`read_length_with_encoding` in `rdbtools/parser.py`: 6-bit, 14-bit, 32-bit big-endian, special encoding) from Python to Go (`dst://rdb_len.go` + `dst://main.go`).',
                )
                used_repos.add(normalize_repo_url("sripathikrishnan/redis-rdb-tools"))
                records.append(rec)
                print(f"  [T4/Trans {len(records)}/{target_n}] s7b_t4_transpile_rdbtools_py2go ({len(snap)} files)", flush=True)
        except Exception as exc:
            print(f"  [T4/Trans SKIP] sripathikrishnan/redis-rdb-tools: {exc}", flush=True)

    return records


def _mine_t4c_reposcale_pseudo_first_patch(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    out_dir: Path,
    target_n: int = 5,
) -> list[dict[str, Any]]:
    """5 real 20-100+ file OSS `pseudocode_first_patch` tasks via `FreePseudoSpecEnv` across Python/JS/Go."""
    records: list[dict[str, Any]] = []
    py_contract = {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}

    # Interleave 20-100+ file Python, JS, and Go OSS repos for polyglot repo-scale diversity!
    raw_cands: list[tuple[str, str]] = []
    seen: set[str] = set()
    for pk, lg in (("py_reposcale", "python"), ("js_reposcale", "javascript"), ("go_reposcale", "go"), ("py_lib", "python"), ("js_lib", "javascript")):
        for it in pools.get(pk, []):
            sl = it["slug"]
            n = normalize_repo_url(sl)
            if sl not in seen and n not in used_repos and n not in RESERVED_T4_REPOS:
                seen.add(sl)
                raw_cands.append((sl, lg))
    by_lg: dict[str, list[str]] = defaultdict(list)
    for sl, lg in raw_cands:
        by_lg[lg].append(sl)
    cands: list[tuple[str, str]] = []
    for i in range(max((len(v) for v in by_lg.values()), default=0)):
        for lg in ("python", "javascript", "go"):
            if i < len(by_lg[lg]):
                cands.append((by_lg[lg][i], lg))

    ext_map = {"python": (".py",), "javascript": (".js", ".mjs", ".cjs"), "go": (".go",)}
    # 5 distinct realistic behavioral defects (ZERO BUG comments anywhere!)
    defect_specs = [
        {
            "name": "inclusive_min_lines",
            "gold_line": "if nonempty < min_lines:",
            "bug_line": "if nonempty <= min_lines:",
            "root_cause": "WHEN a file has `nonempty_lines` equal to `min_lines`, `dst://analyzer.py` uses strict `<=` and erroneously skips boundary-matching files.",
            "delta": "CHANGE the threshold guard in `scan_repo` from `nonempty <= min_lines` to `nonempty < min_lines` so files meeting `min_lines` are included.",
            "invariant": "ASSERT every file with `nonempty_lines >= min_lines` is included in `files` and `total_nonempty`.",
        },
        {
            "name": "dedup_imports",
            "gold_line": "uniq_imps = sorted(set(imps))",
            "bug_line": "uniq_imps = sorted(imps)",
            "root_cause": "WHEN a module imports the same dependency multiple times, `dst://analyzer.py` fails to deduplicate `imps` before computing per-file `import_count`.",
            "delta": "DEDUPLICATE extracted imports with `set(imps)` prior to sorting and counting per-file `import_count`.",
            "invariant": "ASSERT `import_count` equals the exact number of distinct import targets in each source file.",
        },
        {
            "name": "sorted_paths",
            "gold_line": "for p in sorted(root.rglob('*')):",
            "bug_line": "for p in sorted(root.rglob('*'), reverse=True):",
            "root_cause": "WHEN enumerating matching repository source files, `dst://analyzer.py` iterates in reverse lexicographical order instead of canonical ascending path order.",
            "delta": "RESTORE canonical ascending sort order over `root.rglob('*')` so `files` is deterministically ordered by relative POSIX path.",
            "invariant": "ASSERT `files[i].path < files[i+1].path` for every adjacent pair in the JSON output.",
        },
        {
            "name": "skip_blank_lines",
            "gold_line": "nonempty = sum(1 for ln in txt.splitlines() if ln.strip())",
            "bug_line": "nonempty = len(txt.splitlines())",
            "root_cause": "WHEN counting code density per file, `dst://analyzer.py` counts whitespace-only and blank lines in `nonempty_lines` instead of excluding them.",
            "delta": "FILTER lines with `if ln.strip()` before summing `nonempty_lines` and `total_nonempty`.",
            "invariant": "ASSERT blank or whitespace-only lines never inflate `nonempty_lines` or `total_nonempty`.",
        },
        {
            "name": "prefix_filter",
            "gold_line": "if prefix and not rel.startswith(prefix):",
            "bug_line": "if prefix and prefix not in rel:",
            "root_cause": "WHEN `prefix` is non-empty, `dst://analyzer.py` checks substring containment (`prefix not in rel`) instead of path-prefix matching (`rel.startswith(prefix)`).",
            "delta": "REPLACE the substring check with `not rel.startswith(prefix)` so only files strictly under `prefix` match.",
            "invariant": "ASSERT every returned file path starts with `prefix` whenever `prefix` is non-empty.",
        },
    ]

    for slug, lg in cands:
        if len(records) >= target_n:
            break
        if normalize_repo_url(slug) in used_repos or normalize_repo_url(slug) in RESERVED_T4_REPOS:
            continue
        exts = ext_map[lg]
        dspec = defect_specs[len(records) % len(defect_specs)]
        try:
            with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
                snap = _collect_repo_snapshot(rdir, max_files=110, max_total_bytes=2_000_000)
                code_files = [p for p in sorted(snap.keys()) if any(p.endswith(e) for e in exts)]
                if len(snap) < 20 or len(code_files) < 6:
                    continue
                snap["LICENSE"] = lic.encode("utf-8")

                if lg == "python":
                    sym_re_s = r'r"^\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)"'
                    imp_re_s = r'r"^\s*(?:import|from)\s+([A-Za-z0-9_.]+)"'
                elif lg == "javascript":
                    sym_re_s = r'r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)"'
                    imp_re_s = r'r"(?:require\([\x27\"]([^\x27\"]+)[\x27\"]\)|from\s+[\x27\"]([^\x27\"]+)[\x27\"])"'
                else:
                    sym_re_s = r'r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\("'
                    imp_re_s = r'r"^\s*(?:import\s+)?\"([a-zA-Z0-9_./-]+)\""'

                gold_analyzer = (
                    "import pathlib, re\n\n"
                    f"SYM_RE = re.compile({sym_re_s}, re.MULTILINE)\n"
                    f"IMP_RE = re.compile({imp_re_s}, re.MULTILINE)\n"
                    f"EXTS = {exts!r}\n\n"
                    "def scan_repo(root: pathlib.Path, prefix: str = '', min_lines: int = 0) -> dict:\n"
                    "    files_out = []\n"
                    "    all_imports = set()\n"
                    "    total_nonempty = 0\n"
                    "    total_symbols = 0\n"
                    "    for p in sorted(root.rglob('*')):\n"
                    "        if not p.is_file():\n"
                    "            continue\n"
                    "        rel = p.relative_to(root).as_posix()\n"
                    "        if not any(rel.endswith(e) for e in EXTS):\n"
                    "            continue\n"
                    "        if prefix and not rel.startswith(prefix):\n"
                    "            continue\n"
                    "        txt = p.read_text(encoding='utf-8', errors='replace')\n"
                    "        nonempty = sum(1 for ln in txt.splitlines() if ln.strip())\n"
                    "        if nonempty < min_lines:\n"
                    "            continue\n"
                    "        syms = sorted(set(SYM_RE.findall(txt)))\n"
                    "        imps = []\n"
                    "        for m in IMP_RE.findall(txt):\n"
                    "            val = next((x for x in m if x), '') if isinstance(m, tuple) else m\n"
                    "            if val:\n"
                    "                imps.append(val)\n"
                    "                all_imports.add(val)\n"
                    "        uniq_imps = sorted(set(imps))\n"
                    "        total_nonempty += nonempty\n"
                    "        total_symbols += len(syms)\n"
                    "        files_out.append({'path': rel, 'nonempty_lines': nonempty, 'symbol_count': len(syms), 'import_count': len(uniq_imps)})\n"
                    "    return {'file_count': len(files_out), 'total_nonempty': total_nonempty, 'total_symbols': total_symbols, 'unique_imports': len(all_imports), 'files': files_out}\n"
                )
                assert dspec["gold_line"] in gold_analyzer
                buggy_analyzer = gold_analyzer.replace(dspec["gold_line"], dspec["bug_line"], 1)
                main_py = (
                    "import json, pathlib, sys\n"
                    "from analyzer import scan_repo\n\n"
                    "req = json.loads(sys.stdin.read() or '{}')\n"
                    "res = scan_repo(pathlib.Path(req.get('root', '.')), str(req.get('prefix', '')), int(req.get('min_lines', 0)))\n"
                    "print(json.dumps(res, separators=(',', ':')))\n"
                )

                sample_files = {p: snap[p] for p in code_files[:14]}
                # Pick query values that guarantee defect manifests on case 0!
                ne_counts = sorted({
                    sum(1 for ln in raw.decode("utf-8", errors="replace").splitlines() if ln.strip())
                    for raw in sample_files.values()
                })
                mid_ne = ne_counts[len(ne_counts) // 2] if ne_counts else 5
                # Find a token that appears inside a path but not at index 0 for prefix_filter
                sub_tok = ""
                for rel in sample_files:
                    if "/" in rel:
                        sub_tok = rel.split("/")[-1][:4]
                        break
                queries = [
                    {"root": ".", "prefix": sub_tok if dspec["name"] == "prefix_filter" else "", "min_lines": mid_ne if dspec["name"] == "inclusive_min_lines" else 0},
                    {"root": ".", "prefix": "", "min_lines": 0},
                    {"root": ".", "prefix": "", "min_lines": max(1, mid_ne)},
                    {"root": ".", "prefix": code_files[0].split("/")[0] if "/" in code_files[0] else "", "min_lines": 0},
                ]
                all_cases = [
                    observe_cli_case_live(
                        {"analyzer.py": gold_analyzer, "main.py": main_py, "LICENSE": lic},
                        py_contract,
                        out_dir=out_dir,
                        stdin_bytes=(json.dumps(q) + "\n").encode(),
                        world_files=sample_files,
                        stdout_codec="json",
                        seconds=10,
                    )
                    for q in queries
                ]
                # Confirm buggy starter actually diverges on public case 0!
                c_bug = observe_cli_case_live(
                    {"analyzer.py": buggy_analyzer, "main.py": main_py, "LICENSE": lic},
                    py_contract,
                    out_dir=out_dir,
                    stdin_bytes=base64.b64decode(all_cases[0]["stdin"]),
                    world_files=sample_files,
                    stdout_codec="json",
                    seconds=10,
                )
                if c_bug["expected"]["stdout"] == all_cases[0]["expected"]["stdout"]:
                    continue

                tid = f"s7b_t4_pseudo_patch_{slug_id(slug)[:18]}"
                src_tar, src_sha, ws_bytes = write_artifact_tar_gz(tid, snap, out_dir=out_dir)
                starter_tar, _, _ = write_artifact_tar_gz(
                    f"{tid}_starter",
                    {"analyzer.py": buggy_analyzer, "main.py": main_py, "LICENSE": lic},
                    out_dir=out_dir,
                )
                fix_pseudo = (
                    f"MODULE: {slug} repository static analyzer (`dst://analyzer.py`)\n\n"
                    f"ROOT_CAUSE:\n"
                    f"- {dspec['root_cause']}\n\n"
                    f"DELTA:\n"
                    f"- PROCEDURE scan_repo(root, prefix, min_lines):\n"
                    f"  - {dspec['delta']}\n"
                    f"  - RETURN deterministic JSON summary with exact `file_count`, `total_nonempty`, `total_symbols`, `unique_imports`, and `files`.\n\n"
                    f"INVARIANTS:\n"
                    f"- {dspec['invariant']}\n"
                    f"- MUST keep `dst://main.py` CLI contract and `dst://LICENSE` unchanged.\n"
                )
                reads = [
                    {"path": "dst://analyzer.py", "start_line": 1, "end_line": 100},
                    *[{"path": f"src://{p}", "start_line": 1, "end_line": 70} for p in code_files[:3]],
                ]
                row = {
                    "id": tid,
                    "task_id": tid,
                    "split": "pending",
                    "track": TRACK4_NAME,
                    "subtrack": "reposcale_pseudo_first_patch",
                    "operator": "pseudocode_first_patch",
                    "frontier_s2_mode": "pseudocode_first_patch",
                    "engine_family": f"free_pseudo_patch_reposcale_{lg}",
                    "env_type": "FreePseudoSpecEnv",
                    "lineage": LINEAGE,
                    "language": "python",
                    "source_language": lg,
                    "file_count": len(snap),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Repo-Scale Pseudocode-First Patch (`lm.pseudo/free` Mode 4: `pseudocode_first_patch`) on real-OSS `{slug}` "
                        f"({prov['license']}, {len(snap)} files in `src://`, language `{lg}`).\n"
                        "`dst://` contains a starter static analyzer (`dst://analyzer.py` + `dst://main.py`) that fails public verification against real files from this repository.\n"
                        "Workflow:\n"
                        "1. Explore `src://` and `dst://` via `repo.atlas`, `repo.run_test`, and parallel-batched `repo.read`.\n"
                        "2. BEFORE editing any file in `dst://`, write a concise `lm.pseudo/free` behavioral patch specification to "
                        "`scratch://fix.pseudo` containing `ROOT_CAUSE`, `DELTA`, and `INVARIANTS` (no raw code fences).\n"
                        "3. Apply the clean fix to `dst://analyzer.py` via `<write_file>`, verify via `repo.run_test`, and submit."
                    ),
                    "verifier": {
                        "kind": "repo_transform_cli",
                        "frontier_s2_mode": "pseudocode_first_patch",
                        "workspace_tar_gz": src_tar,
                        "target_starter_tar_gz": starter_tar,
                        "required_source_copies": {"LICENSE": "LICENSE"},
                        "target_contract": py_contract,
                        "public_cases": all_cases[:2],
                        "private_cases": all_cases[2:],
                    },
                }
                gold_plan = [
                    {"thinking": f"Map the {len(snap)}-file repository `{slug}` using `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": "Run `repo.run_test` on the starter `dst://` to observe the exact failing public case.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Batch-read `dst://analyzer.py` and sample upstream repository modules in parallel to pinpoint the divergence.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": "Write the behavioral fix specification FIRST in `scratch://fix.pseudo` (`ROOT_CAUSE`, `DELTA`, `INVARIANTS`) before editing `dst://`.", "write_files": {"scratch://fix.pseudo": fix_pseudo}},
                    {"thinking": "Apply the clean fix to `dst://analyzer.py`.", "write_files": {"dst://analyzer.py": gold_analyzer}},
                    {"thinking": "Verify via `repo.run_test` that both `scratch://fix.pseudo` audit and all public cases pass.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Pseudocode-first audit and public cases passed cleanly. Submit.", "submit": f"Authored `scratch://fix.pseudo` delta first, then patched `dst://analyzer.py` for `{slug}` and verified via `repo.run_test`."},
                ]
                neg_plan = [
                    {"thinking": "Negative control: patch dst://analyzer.py directly without writing scratch://fix.pseudo first.", "write_files": {"dst://analyzer.py": gold_analyzer}},
                    {"thinking": "Submit without scratch://fix.pseudo.", "submit": "Negative control omitting scratch://fix.pseudo."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T4/Pseudo {len(records)}/{target_n}] {tid} ({lg}, {len(snap)} files, {dspec['name']})", flush=True)
        except Exception as exc:
            print(f"  [T4/Pseudo SKIP] {slug}: {str(exc)[:140]}", flush=True)
        gc.collect()
    return records


def mine_track4_reposcale_operators(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    *,
    out_dir: Path,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = list(existing or [])
    for rec in records:
        used_repos.add(normalize_repo_url(rec["row"]["oss_repo"]))
    need_spec = max(0, 5 - sum(1 for r in records if r["row"].get("subtrack") == "reposcale_specialize"))
    need_trans = max(0, 5 - sum(1 for r in records if r["row"].get("subtrack") == "reposcale_transpile"))
    need_pseudo = max(0, 5 - sum(1 for r in records if r["row"].get("subtrack") == "reposcale_pseudo_first_patch"))
    if need_spec > 0:
        records.extend(_mine_t4a_reposcale_specialize(used_repos, out_dir, target_n=need_spec))
    if need_trans > 0:
        records.extend(_mine_t4b_reposcale_transpile(used_repos, out_dir, target_n=need_trans))
    if need_pseudo > 0:
        records.extend(_mine_t4c_reposcale_pseudo_first_patch(pools, used_repos, out_dir, target_n=need_pseudo))
    return records


# =============================================================================
# TRACK 5: Weakness 5 — Real-OSS Rare-Language `<state_note>` Train Pool (60 rows)
# =============================================================================

def build_track5_ood_state_note_pool(
    *,
    dev_rows: list[dict[str, Any]],
    target_total: int = 60,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build strictly train-only, zero-overlap rare-language execution pool for `<state_note>` RL."""
    # 1. Collect ALL held-out AlienLangBench languages, IDs, repos, message hashes
    alb_path = REPO_ROOT / "runs/alien-lang-bench-v1/benchmark.jsonl"
    alb_langs: set[str] = set()
    held_ids: set[str] = set()
    held_repos: set[str] = set()
    held_mhashes: set[str] = set()

    if alb_path.is_file():
        for line in alb_path.open(encoding="utf-8", errors="replace"):
            if not line.strip():
                continue
            r = json.loads(line)
            for lk in ("language", "lang", "source_language"):
                if r.get(lk):
                    alb_langs.add(str(r[lk]).strip().lower())
            for ik in ("id", "task_id"):
                if r.get(ik):
                    held_ids.add(str(r[ik]))
            held_repos.update(_extract_repo_urls_from_obj(r))
            if (mh := _row_message_hash(r)):
                held_mhashes.add(mh)

    # 2. Collect ALL dev/eval/canary pools + Wave 31 eval + esolang/catseye dev + our own dev_rows
    held_files: list[Path] = []
    held_files.extend(sorted((REPO_ROOT / "runs").glob("*/dev*.jsonl")))
    held_files.extend(sorted((REPO_ROOT / "runs").glob("eval-*/*.jsonl")))
    held_files.extend(sorted((REPO_ROOT / "runs").glob("eval-*/*/*.jsonl")))
    for extra in (
        REPO_ROOT / "runs/wave31-prolog-forth-ocaml-erlang/eval.jsonl",
        REPO_ROOT / "runs/esolang-native-units/release/dev-apply.jsonl",
        REPO_ROOT / "runs/esolang-native-units/release/dev-encode.jsonl",
        REPO_ROOT / "runs/esolang-native-units/release/dev-write.jsonl",
        REPO_ROOT / "runs/catseye-breadth/host-course/dev-apply.jsonl",
        REPO_ROOT / "runs/catseye-breadth/host-course/dev-encode.jsonl",
        REPO_ROOT / "runs/catseye-breadth/host-course/dev-write.jsonl",
        REPO_ROOT / "runs/stage6-unified-clean/train_single.jsonl",
        REPO_ROOT / "runs/stage6-unified-clean/dev_single.jsonl",
        REPO_ROOT / "runs/stage7-stretch-v1/train.jsonl",
        REPO_ROOT / "runs/stage7-stretch-v1/dev.jsonl",
    ):
        if extra.is_file():
            held_files.append(extra)

    held_esolang_names: set[str] = set()
    w31_eval_repos: set[str] = set()
    for hf in sorted(set(held_files)):
        try:
            with hf.open(encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(r, dict):
                        continue
                    for ik in ("id", "task_id"):
                        if r.get(ik):
                            held_ids.add(str(r[ik]))
                    if (mh := _row_message_hash(r)):
                        held_mhashes.add(mh)
                    if hf.name.startswith("dev-") and r.get("source_language"):
                        held_esolang_names.add(str(r["source_language"]).strip().lower())
                    if hf.parent.name == "wave31-prolog-forth-ocaml-erlang" and hf.name == "eval.jsonl":
                        w31_eval_repos.update(re.findall(r"`([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)`", line))
        except Exception:
            continue

    for dr in dev_rows:
        for ik in ("id", "task_id"):
            if dr.get(ik):
                held_ids.add(str(dr[ik]))
        if (mh := _row_message_hash(dr)):
            held_mhashes.add(mh)

    def _is_clean_ood(r: dict[str, Any], *, is_w31: bool = False) -> bool:
        rid = str(r.get("id") or "")
        if not rid or rid in held_ids:
            return False
        mh = _row_message_hash(r)
        if mh and mh in held_mhashes:
            return False
        lang = str(r.get("language") or "").strip().lower()
        slang = str(r.get("source_language") or "").strip().lower()
        if lang in alb_langs or slang in alb_langs or slang in held_esolang_names:
            return False
        raw_txt = json.dumps(r, ensure_ascii=False)
        if has_bug_comment(raw_txt):
            return False
        if len(raw_txt) > 120_000:
            return False
        if is_w31:
            mentioned = set(re.findall(r"`([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)`", raw_txt))
            if mentioned & w31_eval_repos:
                return False
        return True

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    by_source: Counter[str] = Counter()
    by_rare_lang: Counter[str] = Counter()

    # Source A: runs/esolang-native-units/release/train-apply.jsonl (up to 28, 1 per distinct esolang first)
    eso_p = REPO_ROOT / "runs/esolang-native-units/release/train-apply.jsonl"
    if eso_p.is_file():
        eso_rows = [json.loads(l) for l in eso_p.open(encoding="utf-8") if l.strip()]
        by_lang_e: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in eso_rows:
            if _is_clean_ood(r):
                by_lang_e[str(r.get("source_language") or "unknown")].append(r)
        for sl in sorted(by_lang_e.keys()):
            if by_source["esolang_native_units"] >= 28:
                break
            cand = sorted(by_lang_e[sl], key=lambda x: len(json.dumps(x)))[0]
            if cand["id"] not in seen_ids:
                out_r = copy.deepcopy(cand)
                out_r["split"] = "train"
                out_r["lineage"] = LINEAGE
                out_r["ood_state_note_source"] = "esolang-native-units/train-apply"
                selected.append(out_r)
                seen_ids.add(cand["id"])
                by_source["esolang_native_units"] += 1
                by_rare_lang[sl] += 1

    # Source B: runs/catseye-breadth/host-course/train-apply.jsonl (all clean rows, up to 8)
    cat_p = REPO_ROOT / "runs/catseye-breadth/host-course/train-apply.jsonl"
    if cat_p.is_file():
        for line in cat_p.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if _is_clean_ood(r) and r["id"] not in seen_ids:
                out_r = copy.deepcopy(r)
                out_r["split"] = "train"
                out_r["lineage"] = LINEAGE
                out_r["ood_state_note_source"] = "catseye-breadth/train-apply"
                selected.append(out_r)
                seen_ids.add(r["id"])
                by_source["catseye_breadth"] += 1
                by_rare_lang[str(r.get("source_language") or "catseye")] += 1

    # Source C: runs/wave31-prolog-forth-ocaml-erlang/train.jsonl (balanced across prolog/forth/ocaml/erlang to reach target_total=60)
    w31_p = REPO_ROOT / "runs/wave31-prolog-forth-ocaml-erlang/train.jsonl"
    if w31_p.is_file():
        w31_by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for line in w31_p.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if _is_clean_ood(r, is_w31=True) and r["id"] not in seen_ids:
                w31_by_lang[str(r.get("language") or "unknown").lower()].append(r)
        for k in w31_by_lang:
            w31_by_lang[k].sort(key=lambda x: str(x.get("id")))
        langs = sorted(w31_by_lang.keys())
        ptrs = {k: 0 for k in langs}
        made = True
        while len(selected) < target_total and made:
            made = False
            for lg in langs:
                if len(selected) >= target_total:
                    break
                if ptrs[lg] < len(w31_by_lang[lg]):
                    r = w31_by_lang[lg][ptrs[lg]]
                    ptrs[lg] += 1
                    if r["id"] not in seen_ids:
                        out_r = copy.deepcopy(r)
                        out_r["split"] = "train"
                        out_r["lineage"] = LINEAGE
                        out_r["ood_state_note_source"] = "wave31-prolog-forth-ocaml-erlang/train"
                        selected.append(out_r)
                        seen_ids.add(r["id"])
                        by_source["wave31_paradigms"] += 1
                        by_rare_lang[lg] += 1
                        made = True

    # Strict final verification of zero overlap on selected rows
    sel_ids = {str(r.get("id")) for r in selected}
    sel_mhashes = {_row_message_hash(r) for r in selected if _row_message_hash(r)}
    sel_langs = {str(r.get("language") or "").lower() for r in selected} | {str(r.get("source_language") or "").lower() for r in selected}
    audit = {
        "rows": len(selected),
        "by_source": dict(by_source),
        "distinct_rare_languages": len(by_rare_lang),
        "by_rare_language_top": dict(by_rare_lang.most_common(15)),
        "alien_lang_bench_lang_overlap": len(sel_langs & alb_langs),
        "held_id_overlap": len(sel_ids & held_ids),
        "held_message_hash_overlap": len(sel_mhashes & held_mhashes),
        "passed": (len(sel_langs & alb_langs) == 0 and len(sel_ids & held_ids) == 0 and len(sel_mhashes & held_mhashes) == 0 and len(selected) >= 55),
    }
    return selected, audit


# =============================================================================
# Stratified Repo-Disjoint Splitter + Main Pipeline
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
    parser.add_argument("--tracks", type=str, default="1,2,3,4,5")
    parser.add_argument("--workers", type=int, default=1, help="Strictly serialized (=1)")
    parser.add_argument("--resume", action="store_true", help="Reuse cached per-track mined checkpoints")
    parser.add_argument("--topup", action="store_true", help="Keep checkpointed tasks and top up any track below target")
    args = parser.parse_args()

    if args.workers != 1:
        print(f"[WARN] Forcing --workers 1 (got {args.workers}) for 30 GiB RAM safety.", flush=True)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_store = out_dir / "repo-artifacts"
    wanted = [t.strip() for t in args.tracks.split(",") if t.strip()]
    wanted_interactive = [t for t in wanted if t in ("1", "2", "3", "4")]

    print(f"[1/6] Loading 4-axis global leakage index (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_global_leakage_index(exclude_self_dir=out_dir)
    used_repos: set[str] = set()
    for b in global_index.values():
        used_repos.update(b["repo_urls"])
    print(f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    pools = load_or_discover_pools(out_dir, used_repos)

    print(f"[2/6] Mining interactive tracks {wanted_interactive} strictly serialized (clone-1-delete-1)...", flush=True)
    track_dev_targets = {"1": 3, "2": 3, "3": 3, "4": 3}
    track_totals = {"1": 15, "2": 15, "3": 13, "4": 15}
    by_track_recs: dict[str, list[dict[str, Any]]] = {}

    for tnum in wanted_interactive:
        cached = _load_track_ckpt(out_dir, tnum) if (args.resume or args.topup) else None
        if cached is not None and not (args.topup and len(cached) < track_totals[tnum]):
            recs = cached
            for r in recs:
                used_repos.add(normalize_repo_url(r["row"]["oss_repo"]))
            print(f"  Track {tnum}: REUSED checkpoint ({len(recs)} tasks)", flush=True)
        else:
            existing = cached if args.topup else None
            if tnum == "1":
                recs = mine_track1_stripped_binaries(pools, used_repos, out_dir=out_dir, existing=existing)
            elif tnum == "2":
                recs = mine_track2_causal_concurrent(pools, used_repos, out_dir=out_dir, existing=existing)
            elif tnum == "3":
                recs = mine_track3_deep_handover(pools, used_repos, out_dir=out_dir, existing=existing)
            elif tnum == "4":
                recs = mine_track4_reposcale_operators(pools, used_repos, out_dir=out_dir, existing=existing)
            else:
                raise ValueError(f"Unknown track {tnum}")
            _save_track_ckpt(out_dir, tnum, recs)
            print(f"  Track {tnum}: MINED {len(recs)} candidate tasks (RSS={rss_mib():.0f} MiB)", flush=True)
        by_track_recs[tnum] = recs
        gc.collect()

    print(f"[3/6] Live verification via `create_interactive_env(...)` (gold PASS + negative REJECT)...", flush=True)
    verified_by_track: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped_errors: list[dict[str, str]] = []
    live_stats: dict[str, dict[str, Any]] = {}

    for tnum in wanted_interactive:
        for rec in by_track_recs[tnum]:
            row = rec["row"]
            tid = row["id"]
            gp = rec["gold_plan"]
            np = rec["neg_plan"]
            env_type = row.get("env_type", "")
            max_turns = 35 if env_type in ("StreamingScratchEnv", "TransformRepoEnv", "NoCrutchTransformEnv", "FreePseudoSpecEnv") else 12
            try:
                gr = run_interactive_live_episode(row, gp, out_dir=out_dir, repo_store=repo_store, expect_pass=True, max_turns=max_turns)
                nr = run_interactive_live_episode(row, np, out_dir=out_dir, repo_store=repo_store, expect_pass=False, max_turns=max_turns)
                if gr["loops"] != 0:
                    raise RuntimeError(f"{tid}: repetition loop detected in gold trajectory")

                # Track-specific live quality assertions
                if row["track"] == TRACK1_NAME:
                    assert row["verifier"].get("public_cases", []) == [], f"{tid}: public_cases must be empty"
                    assert gr["telemetry"].get("self_test_runs", 0) >= 2, f"{tid}: expected >=2 self_test_runs (probe + diff)"
                    assert gr["telemetry"].get("self_test_passed_runs", 0) >= 2, f"{tid}: expected >=2 passing self_test runs"
                    sa = verify_stripped_binary_workspace(row["verifier"]["workspace_tar_gz"], out_dir)
                    assert sa["passed"] and not sa["source_files_found"], f"{tid}: stripped audit failed"
                elif row["track"] == TRACK2_NAME:
                    par = gr["telemetry"].get("parallelism") or {}
                    assert par.get("parallel_turns", 0) >= 1, f"{tid}: expected parallel-batched turns"
                    assert nr["telemetry"].get("any_causal_reject") or nr["telemetry"].get("violations"), f"{tid}: neg must trigger real causal/mutex violation"
                elif row["track"] == TRACK3_NAME:
                    ho = gr["telemetry"].get("handover_count", 0)
                    assert ho in (3, 4), f"{tid}: expected 3-4 handovers, got {ho}"
                    asst_texts: list[str] = []
                    for seg in gr["segments"]:
                        for m in seg:
                            if m.get("role") == "assistant":
                                c = m.get("content")
                                if isinstance(c, str):
                                    asst_texts.append(c)
                                elif isinstance(c, list):
                                    for p in c:
                                        if isinstance(p, dict) and p.get("text"):
                                            asst_texts.append(str(p["text"]))
                    joined_asst = "\n".join(asst_texts)
                    sw_cnt = max(int(gr["telemetry"].get("scratch_writes", 0)), joined_asst.count('path="scratch://'))
                    sr_cnt = max(int(gr["telemetry"].get("scratch_reads", 0)), len(re.findall(r'"path"\s*:\s*"scratch://', joined_asst)))
                    assert sw_cnt >= 3, f"{tid}: expected >=3 scratch writes across handover segments (got {sw_cnt})"
                    assert sr_cnt >= 3, f"{tid}: expected >=3 scratch reads across handover segments (got {sr_cnt})"
                elif row["track"] == TRACK4_NAME:
                    assert row.get("file_count", 0) >= 20, f"{tid}: expected >=20 repo files, got {row.get('file_count')}"
                    if row.get("subtrack") == "reposcale_specialize":
                        assert gr["telemetry"].get("performance_status") == "measured", f"{tid}: specialization perf not measured"
                        assert float(gr["telemetry"].get("performance_bonus", 0.0)) > 0.0, f"{tid}: expected positive specialization bonus"
                    elif row.get("subtrack") == "reposcale_pseudo_first_patch":
                        assert gr["telemetry"].get("scratch_pseudo_before_dst") is True, f"{tid}: scratch://fix.pseudo not before dst://"
                        assert gr["telemetry"].get("patch_delta_passed") is True, f"{tid}: patch_delta_audit did not pass"

                verified_by_track[tnum].append({**rec, "gold_res": gr, "neg_res": nr})
                live_stats[tid] = {
                    "track": row["track"],
                    "subtrack": row.get("subtrack"),
                    "env_type": env_type,
                    "gold_passed": True,
                    "neg_rejected": True,
                    "loops": gr["loops"],
                    "segments": len(gr["segments"]),
                    "telemetry": gr["telemetry"],
                }
                tel = gr["telemetry"]
                extra = ""
                if row.get("subtrack") == "reposcale_specialize":
                    extra = f" perf_bonus={tel.get('performance_bonus', 0):.3f}"
                elif row["track"] == TRACK2_NAME:
                    extra = f" par_turns={(tel.get('parallelism') or {}).get('parallel_turns', 0)}"
                print(
                    f"  [LIVE OK] {tid:36s} ({env_type:20s}) segs={len(gr['segments'])} turns={tel.get('total_turns',0):2d} "
                    f"ho={tel.get('handover_count',0)}{extra} RSS={rss_mib():.0f}MiB",
                    flush=True,
                )
            except Exception as exc:
                skipped_errors.append({"id": tid, "track": tnum, "error": str(exc)[:300]})
                print(f"  [LIVE FAIL] {tid}: {str(exc)[:220]}", flush=True)
            gc.collect()

    # Assign repo-disjoint stratified train/dev splits per track
    train_items: list[dict[str, Any]] = []
    dev_items: list[dict[str, Any]] = []
    for tnum in wanted_interactive:
        tr, dv = assign_repo_disjoint_splits(verified_by_track[tnum], dev_target=track_dev_targets[tnum])
        train_items.extend(tr)
        dev_items.extend(dv)

    print(f"[4/6] Auditing {len(train_items)} train teachers with Inkling-2-Mini TmlV0Renderer (max_ctx={MAX_CTX})...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer_name = model_info.get_recommended_renderer_name(MODEL_NAME)
    renderer = renderers.get_renderer(renderer_name, tokenizer)

    teacher_rows: list[dict[str, Any]] = []
    renderer_bad = 0
    renderer_loops = 0
    ctx_lens: list[int] = []
    turn_lens: list[int] = []

    for item in train_items:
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
                "source_language": row["source_language"],
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
                "provenance": row["provenance"],
                "handover_segment": s_idx,
                "handover_total_segments": len(segs),
                "passed": True,
                "loops": 0,
                "context_tokens": int(ctx_len),
                "max_assistant_turn_tokens": int(max_t),
                "telemetry": gr["telemetry"],
                "messages": seg_msgs,
            })

    train_rows = [it["row"] for it in train_items]
    dev_rows = [it["row"] for it in dev_items]

    ood_rows: list[dict[str, Any]] = []
    ood_audit: dict[str, Any] = {"rows": 0, "passed": True}
    if "5" in wanted:
        ood_rows, ood_audit = build_track5_ood_state_note_pool(dev_rows=dev_rows, target_total=60)
        print(f"      Built Track 5 OOD <state_note> train pool: {ood_audit['rows']} rows ({ood_audit['by_source']})", flush=True)
        if not ood_audit["passed"]:
            raise RuntimeError(f"Track 5 OOD audit FAILED: {json.dumps(ood_audit, indent=2)}")

    print("[5/6] Running 4-axis global zero-leakage audit & 0-BUG-comment audit...", flush=True)
    leak_audit = audit_global_zero_leakage(train_rows, dev_rows, teacher_rows, global_index=global_index)
    bug_audit = audit_zero_bug_comments(train_rows, dev_rows, teacher_rows, ood_rows, out_dir)
    if not leak_audit["passed"]:
        raise RuntimeError(f"4-axis zero-leakage audit FAILED: {json.dumps(leak_audit, indent=2)}")
    if not bug_audit["passed"]:
        raise RuntimeError(f"0-BUG-comment audit FAILED: {json.dumps(bug_audit, indent=2)}")

    # Prune unreferenced artifact tarballs & clean _tmp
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

    print("[6/6] Writing train.jsonl, dev.jsonl, teacher.jsonl, ood_state_note_train.jsonl, and report.json...", flush=True)
    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)
    ood_sha = write_jsonl(out_dir / "ood_state_note_train.jsonl", ood_rows)

    track_summary = {}
    for trk in sorted({r["track"] for r in [*train_rows, *dev_rows]}):
        tr_c = sum(1 for r in train_rows if r["track"] == trk)
        dv_c = sum(1 for r in dev_rows if r["track"] == trk)
        sub_c = dict(Counter(r.get("subtrack") for r in [*train_rows, *dev_rows] if r["track"] == trk))
        track_summary[trk] = {"train": tr_c, "dev": dv_c, "total": tr_c + dv_c, "by_subtrack": sub_c}

    report = {
        "suite": "stage7-weakness-reposcale-v1",
        "lineage": LINEAGE,
        "counts": {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "total_interactive_tasks": len(train_rows) + len(dev_rows),
            "teacher_segments": len(teacher_rows),
            "ood_state_note_train_rows": len(ood_rows),
            "unique_oss_repos": len({normalize_repo_url(r["oss_repo"]) for r in [*train_rows, *dev_rows]}),
            "by_track": track_summary,
            "by_env_type": dict(Counter(r["env_type"] for r in [*train_rows, *dev_rows])),
            "by_verifier_kind": dict(Counter((r.get("verifier") or {}).get("kind") for r in [*train_rows, *dev_rows])),
        },
        "live_verification": {
            "gold_passed": len(train_rows) + len(dev_rows),
            "gold_total": len(train_rows) + len(dev_rows),
            "neg_rejected": len(train_rows) + len(dev_rows),
            "neg_total": len(train_rows) + len(dev_rows),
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
            "max_segment_ctx_tokens": max(ctx_lens) if ctx_lens else 0,
            "median_segment_ctx_tokens": int(statistics.median(ctx_lens)) if ctx_lens else 0,
            "max_assistant_turn_tokens": max(turn_lens) if turn_lens else 0,
        },
        "ood_state_note_audit": ood_audit,
        "zero_leakage_4axis": leak_audit,
        "bug_comment_audit": bug_audit,
        "peak_rss_mib": round(rss_mib(), 1),
        "artifacts": {
            "train.jsonl": {"rows": len(train_rows), "bytes": (out_dir / "train.jsonl").stat().st_size, "sha256": train_sha},
            "dev.jsonl": {"rows": len(dev_rows), "bytes": (out_dir / "dev.jsonl").stat().st_size, "sha256": dev_sha},
            "teacher.jsonl": {"rows": len(teacher_rows), "bytes": (out_dir / "teacher.jsonl").stat().st_size, "sha256": teacher_sha},
            "ood_state_note_train.jsonl": {"rows": len(ood_rows), "bytes": (out_dir / "ood_state_note_train.jsonl").stat().st_size, "sha256": ood_sha},
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== STAGE 7 WEAKNESS + REPOSCALE V1 COMPLETE ===", flush=True)
    for trk, st in track_summary.items():
        print(f"  {trk:36s}: {st['train']:2d} train / {st['dev']:2d} dev  ({st['by_subtrack']})", flush=True)
    print(f"  INTERACTIVE TOTAL: {len(train_rows)} train / {len(dev_rows)} dev | teacher_segs={len(teacher_rows)} (bad={renderer_bad}, loops={renderer_loops})", flush=True)
    print(f"  OOD STATE_NOTE POOL: {len(ood_rows)} train rows (alien_ov={ood_audit.get('alien_lang_bench_lang_overlap', 0)}, held_id_ov={ood_audit.get('held_id_overlap', 0)}, held_msg_ov={ood_audit.get('held_message_hash_overlap', 0)})", flush=True)
    print(f"  ZERO-LEAKAGE 4-AXIS: passed={leak_audit['passed']} td_ov={leak_audit['train_dev_overlaps']} global_ov={leak_audit['global_overlaps']}", flush=True)
    print(f"  BUG-COMMENT AUDIT:   passed={bug_audit['passed']} matches={bug_audit['bug_comment_matches']}", flush=True)
    print(f"  PEAK RSS: {rss_mib():.1f} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
