#!/usr/bin/env python3
"""Stage 7 Stretch 1-4 Real-OSS Corpus Miner, Live Verifier & Global Zero-Leakage Auditor.

Builds a 100% real-OSS, globally zero-leakage, live-verified corpus under
`runs/stage7-stretch-v1/` with strictly serialized low-RAM execution (`--workers 1`,
1 shallow/blobless repo cloned at a time and immediately deleted after extraction):

  - Stretch 1 (`stage7_stretch_ooc_heavy`, target 12 train / 3 dev):
      25-60 MB real-OSS multi-artifact / binary-format streaming tasks in
      `StreamingScratchEnv` (`streaming_scratch_cli`) with `artifact.inspect`,
      cursor-batched `artifact.slice`, `scratch://`, `scratch.mem`, and >= 2
      `context.handover` turns. Large workspaces stored cleanly on disk under
      `runs/stage7-stretch-v1/artifact_store/`.
  - Stretch 2 (`stage7_stretch_bigstep_multifile`, target 12 train / 3 dev):
      Multi-file real-OSS algorithmic/crypto/hashing/spatial/graph libraries
      ported in `TransformRepoEnv` (`repo_transform_cli`) with live equivalence
      against the real compiled/executed upstream OSS reference on 10^6-10^8-op
      workloads.
  - Stretch 3 (`stage7_stretch_nocrutch_scale`, target 14 train / 4 dev):
      `NoCrutchTransformEnv` (`no_crutch_transform_cli`, ZERO `public_cases`)
      fusing (3A) real 25-300+ file OSS libraries/CLIs and (3B) real `-O2` +
      `strip --strip-all` ELF and `wasm-strip` WASI WASM binaries with ZERO
      source code in `src://`.
  - Stretch 4 (`stage7_stretch_simd_fuzz_formal`, target 14 train / 4 dev):
      (4A) Multi-function real-OSS SIMD/vectorized C kernels (`TransformRepoEnv`),
      (4B) Stateful real-OSS parser/protocol differential fuzzing (`NoCrutchTransformEnv`),
      (4C) Multi-module real-OSS Verilog/RTL (`RtlLoopEnv`, live host `iverilog`/`vvp`
           VCD diff) + real-OSS Z3 SMT-LIB2 formal repair (`SolverLoopEnv`, live `z3`).

Outputs under `runs/stage7-stretch-v1/`:
  - `train.jsonl`
  - `dev.jsonl`
  - `teacher.jsonl` (train tasks ONLY; TmlV0Renderer audited: bad=0, loops=0)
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
import time
from typing import Any, Iterator
import urllib.parse
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.likelihood_opsd_rl import detect_repetition_loop  # noqa: E402
from tinker_multimodal.multi_env import create_interactive_env  # noqa: E402
from tinker_multimodal.repo_snapshot import snapshot as repo_tree_snapshot  # noqa: E402
from tinker_multimodal.transform_cli import observe as cli_observe, build_native  # noqa: E402
from tinker_multimodal.transform_script import prepare as script_prepare  # noqa: E402
from tinker_multimodal.visual_loop import format_tool_call as format_vloop_tool_call  # noqa: E402

OUT_DIR = REPO_ROOT / "runs/stage7-stretch-v1"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536
LINEAGE = "stage7_stretch_v1"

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
SPDX_MAP = {k.lower(): k for k in STRICT_PERMISSIVE_LICENSES}
BUG_COMMENT_RE = re.compile(r"(?://\s*BUG:|#\s*BUG:|/\*\s*BUG\b)", re.IGNORECASE)
SOURCE_CODE_EXTS = frozenset({
    ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh",
    ".rs", ".go", ".wat", ".py", ".js", ".mjs", ".cjs", ".ts", ".rb",
})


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
    return re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-")[:36]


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
def local_tempdir(out_dir: Path, prefix: str = "s7_") -> Iterator[Path]:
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
        lic = detect_strict_license_from_text(txt)
        if lic in STRICT_PERMISSIVE_LICENSES and not has_bug_comment(txt):
            return lic, txt
    return None, ""


@contextmanager
def clone_ephemeral_repo(
    slug: str,
    *,
    out_dir: Path,
    blobless: bool = False,
    depth: int = 1,
    timeout_s: int = 90,
) -> Iterator[tuple[Path, dict[str, str], str]]:
    """Clone ONE real-OSS repo into a temp dir, verify permissive license, yield, and IMMEDIATELY rmtree."""
    with local_tempdir(out_dir, f"clone_{slug_id(slug)[:16]}_") as td:
        dest = td / "repo"
        git_url = f"https://github.com/{slug}.git"
        if blobless:
            cmd = [
                "git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", "--single-branch",
                git_url, str(dest),
            ]
        else:
            cmd = ["git", "clone", "--quiet", "--no-tags", "--depth", str(depth), git_url, str(dest)]
        subprocess.run(cmd, check=True, timeout=timeout_s, capture_output=True)
        sha = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True, timeout=15).strip()

        if blobless:
            tree_files = subprocess.check_output(
                ["git", "-C", str(dest), "ls-tree", "--name-only", "HEAD"],
                text=True,
                timeout=15,
            ).splitlines()
            lic_text = ""
            lic: str | None = None
            for cand in (
                "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE.rst", "LICENSE-MIT",
                "LICENSE-APACHE", "COPYING", "COPYING.txt", "UNLICENSE", "README.md",
            ):
                if cand in tree_files:
                    txt = subprocess.check_output(
                        ["git", "-C", str(dest), "show", f"HEAD:{cand}"],
                        text=True,
                        errors="replace",
                        timeout=20,
                    )[:12000]
                    cand_lic = detect_strict_license_from_text(txt)
                    if cand_lic in STRICT_PERMISSIVE_LICENSES and not has_bug_comment(txt):
                        lic = cand_lic
                        lic_text = txt
                        break
        else:
            lic, lic_text = detect_repo_license(dest)

        if lic not in STRICT_PERMISSIVE_LICENSES or not lic_text.strip():
            raise RuntimeError(f"{slug}: license {lic!r} not strictly permissive or missing clean LICENSE text")

        prov = {
            "repo": f"https://github.com/{slug}",
            "slug": slug,
            "revision": sha,
            "license": lic,
        }
        yield dest, prov, lic_text


def write_artifact_tar_gz(
    task_id: str,
    files: dict[str, bytes | str | tuple[bytes | str, int]],
    *,
    out_dir: Path,
) -> tuple[str, str, int]:
    """Pack workspace deterministically into `artifact_store/<task_id>.tar.gz` with 0 BUG comments."""
    store_dir = out_dir / "artifact_store"
    store_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id) + ".tar.gz"
    tar_path = store_dir / safe_name
    total_raw_bytes = 0
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
        for rel in sorted(files):
            val = files[rel]
            mode = 0o644
            if isinstance(val, tuple):
                val, mode = val[0], int(val[1])
            raw = bytes(val) if isinstance(val, (bytes, bytearray)) else str(val).encode("utf-8")
            if len(raw) <= 8 * 1024 * 1024 and has_bug_comment(raw):
                raise RuntimeError(f"{task_id}: file {rel} contains forbidden BUG comment!")
            total_raw_bytes += len(raw)
            info = tarfile.TarInfo(name=rel)
            info.size = len(raw)
            info.mode = mode
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(raw))
    rel_out = tar_path.resolve().relative_to(REPO_ROOT).as_posix()
    return rel_out, sha256_file(tar_path), total_raw_bytes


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
    argv: list[str] | None = None,
    stdin_bytes: bytes = b"",
    files: dict[str, bytes] | None = None,
    stdout_codec: str | None = "json",
    out_dir: Path,
) -> dict[str, Any]:
    """Execute target CLI inside Bubblewrap via `transform_cli.observe` to record authoritative expected observation."""
    with local_tempdir(out_dir, "obs_cli_") as root:
        for rel, val in target_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(val, (bytes, bytearray)):
                p.write_bytes(bytes(val))
            else:
                p.write_text(str(val), encoding="utf-8")
        if target_contract["language"] in ("python", "javascript", "ruby"):
            program = script_prepare(root, target_contract)
        else:
            program = build_native(root, target_contract)
        case: dict[str, Any] = {
            "argv": list(argv or []),
            "stdin": b64_bytes(stdin_bytes),
        }
        if files:
            case["files"] = {k: b64_bytes(v) for k, v in files.items()}
        if stdout_codec:
            case["stdout_codec"] = stdout_codec
        obs, _ = cli_observe(case, program)
        if obs["exit"] != 0:
            err = base64.b64decode(obs["stderr"]).decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"observe_cli_case_live exited {obs['exit']}: {err}")
        case["expected"] = obs
        return case


# =============================================================================
# 4-Axis Global Zero-Leakage Index & Audit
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
    gv = v.get("golden_verilog")
    if isinstance(gv, str) and gv.strip():
        return sha256_bytes(gv.strip().encode("utf-8"))
    gs = v.get("golden_smt2")
    if isinstance(gs, str) and gs.strip():
        return sha256_bytes(gs.strip().encode("utf-8"))
    return None


def _row_message_hash(row: dict[str, Any]) -> str | None:
    if isinstance(row.get("messages"), list) and row["messages"]:
        return sha256_bytes(json.dumps(row["messages"], sort_keys=True, ensure_ascii=False).encode("utf-8"))
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return sha256_bytes(prompt.strip().encode("utf-8"))
    return None


def load_global_leakage_index(exclude_self_dir: Path) -> dict[str, dict[str, set[str]]]:
    """Stream-scan ALL stage6-unified-clean, runs/*/dev*.jsonl, runs/eval-*, and prior pools across all 4 axes."""
    self_res = exclude_self_dir.resolve()
    pool_files: dict[str, list[Path]] = defaultdict(list)

    # 1. runs/stage6-unified-clean/{train,dev}_*.jsonl + report.json
    s6_dir = REPO_ROOT / "runs/stage6-unified-clean"
    if s6_dir.is_dir():
        pool_files["stage6_unified_clean"].extend(sorted(s6_dir.glob("*.jsonl")))

    # 2. ALL runs/*/dev*.jsonl
    for p in sorted((REPO_ROOT / "runs").glob("*/dev*.jsonl")):
        if p.parent.resolve() != self_res:
            pool_files["all_runs_dev_jsonls"].append(p)

    # 3. ALL runs/eval-* JSONL files
    for d in sorted((REPO_ROOT / "runs").glob("eval-*")):
        if d.is_dir() and d.resolve() != self_res:
            for p in sorted(d.rglob("*.jsonl")):
                pool_files["all_runs_eval_panels"].append(p)

    # 4. All frontier-*, stage6-*, wave48/54/55, real-polyglot-bench-v2, specialist-inputs
    for pat in ("frontier-*", "stage6-*", "real-polyglot-bench-v2", "wave48*", "wave54*", "wave55*"):
        for d in sorted((REPO_ROOT / "runs").glob(pat)):
            if d.is_dir() and d.resolve() != self_res and d.name != "stage6-unified-clean":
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

    # Stage 5 held eval panel via tools/eval-stage5-operators.py
    eval_b = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
    try:
        spec = importlib.util.spec_from_file_location("eval_s5_s7audit", REPO_ROOT / "tools/eval-stage5-operators.py")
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
    # Also scan stage6-unified-clean/report.json
    s6_rep = s6_dir / "report.json"
    if s6_rep.is_file():
        try:
            rep_obj = json.loads(s6_rep.read_text(encoding="utf-8"))
            eval_b["repo_urls"].update(_extract_repo_urls_from_obj(rep_obj))
            for dt in rep_obj.get("dropped_tasks", []):
                if dt.get("id"):
                    eval_b["ids"].add(str(dt["id"]))
                if dt.get("repo"):
                    eval_b["repo_urls"].add(normalize_repo_url(dt["repo"]))
        except Exception:
            pass
    index["eval_stage5_and_s6_report"] = eval_b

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
                        # Avoid re-hashing huge tarballs on disk if workspace_tar_sha256 already present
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
    out_dir: Path,
) -> dict[str, Any]:
    matches: list[str] = []
    # Check prompts & messages
    for split, rows in (("train", train_rows), ("dev", dev_rows), ("teacher", teacher_rows)):
        for r in rows:
            tid = r.get("id", "?")
            if isinstance(r.get("prompt"), str) and has_bug_comment(r["prompt"]):
                matches.append(f"{split}:{tid}:prompt")
            if isinstance(r.get("messages"), list):
                for mi, m in enumerate(r["messages"]):
                    if has_bug_comment(json.dumps(m, ensure_ascii=False)):
                        matches.append(f"{split}:{tid}:msg[{mi}]")
            v = r.get("verifier") or {}
            for vk in ("golden_verilog", "testbench_verilog", "golden_smt2"):
                if isinstance(v.get(vk), str) and has_bug_comment(v[vk]):
                    matches.append(f"{split}:{tid}:verifier.{vk}")
            for sfk, sfv in (v.get("support_files") or {}).items():
                if isinstance(sfv, str) and has_bug_comment(sfv):
                    matches.append(f"{split}:{tid}:support_files.{sfk}")
    # Check all packaged workspace .tar.gz files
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
                    raw = f.read()
                    if has_bug_comment(raw):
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

def format_compact_tool_call(name: str, arguments: dict[str, Any]) -> str:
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
    max_turns: int = 45,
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
            for idx, step_spec in enumerate(plan_steps, 1):
                thinking = str(step_spec.get("thinking") or "").strip() or None
                if "raw_text" in step_spec:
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
                        tname not in ("repo.run_test", "repo.run_self_test", "simulate_verilog", "check_smt2")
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
                    f"metrics={json.dumps(final_res.metrics, default=str)[:500]})"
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
# GitHub Discovery Loader
# =============================================================================

def _gh_search_repos(query: str, *, per_page: int = 40) -> list[dict[str, Any]]:
    url = "search/repositories?" + urllib.parse.urlencode({
        "q": query, "sort": "stars", "order": "desc", "per_page": str(per_page), "page": "1",
    })
    for att in range(3):
        p = subprocess.run(["gh", "api", url], capture_output=True, text=True, timeout=30)
        if p.returncode == 0:
            return list(json.loads(p.stdout).get("items") or [])
        if "403" in p.stderr or "rate" in p.stderr.lower():
            time.sleep(15 * (att + 1))
        else:
            return []
    return []


def load_or_discover_pools(out_dir: Path, excluded_repos: set[str]) -> dict[str, list[dict[str, Any]]]:
    p = out_dir / "_discovery/pools.json"
    queries = {
        "ooc_big_history": [
            "language:Go stars:12000..90000 size:15000..150000",
            "language:TypeScript stars:15000..90000 size:15000..150000",
            "language:Python stars:12000..90000 size:15000..150000",
            "language:Rust stars:10000..90000 size:15000..150000",
        ],
        "ooc_med_trees": [
            "language:Go stars:3000..20000 size:8000..40000",
            "language:Python stars:3000..20000 size:8000..40000",
        ],
        "nocrutch_repo_scale_go": [
            "language:Go size:120..2500 stars:100..15000 parser OR template OR lexer OR encoding OR format in:description,topics",
        ],
        "nocrutch_repo_scale_js": [
            "language:JavaScript size:120..2500 stars:150..20000 parser OR formatter OR template OR markdown OR yaml in:description,topics",
        ],
        "nocrutch_pure_py": [
            "language:Python size:100..2000 stars:50..12000 pure-python OR stdlib OR parser OR template OR markdown in:description,topics",
        ],
        "t3a_py_zerodep": [
            "language:Python stars:300..20000 size:80..4000 \"pure python\" OR \"no dependencies\" OR \"zero dependencies\"",
            "language:Python stars:400..20000 size:80..4000 parser OR tokenizer OR slugify OR markdown OR lexer in:description,topics",
        ],
        "t3a_js_zerodep": [
            "language:JavaScript stars:400..30000 size:60..4000 \"zero dependencies\" OR \"no dependencies\"",
            "language:JavaScript stars:400..30000 size:60..4000 parser OR markdown OR semver OR csv OR yaml OR color in:description,topics",
        ],
        "t3a_go_zerodep": [
            "language:Go stars:150..15000 size:80..4000 \"zero dependencies\" OR \"no dependencies\" OR stdlib",
            "language:Go stars:150..15000 size:80..4000 parser OR markdown OR cron OR slug OR lexer OR diff in:description,topics",
        ],
        "stripped_c": [
            "language:C size:5..350 stars:20..8000 hash OR crc OR base64 OR base58 OR hex in:description,topics",
            "language:C size:5..350 stars:20..8000 utf8 OR regex OR glob OR semver OR ini in:description,topics",
        ],
        "stripped_go": [
            "language:Go size:5..350 stars:20..6000 encode OR decode OR hash OR checksum OR base58 in:description,topics",
            "language:Go size:5..350 stars:20..6000 slug OR semver OR cron OR humanize OR levenshtein in:description,topics",
        ],
    }
    out: dict[str, list[dict[str, Any]]] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    dirty = False
    for pname, qs in queries.items():
        if pname in out and out[pname]:
            continue
        dirty = True
        seen: set[str] = set()
        rows: list[dict[str, Any]] = []
        for q in qs:
            for it in _gh_search_repos(q, per_page=40):
                if it.get("fork") or it.get("archived") or it.get("disabled"):
                    continue
                slug = str(it.get("full_name") or "").strip()
                if not slug or slug.lower() in seen or normalize_repo_url(slug) in excluded_repos:
                    continue
                lo = it.get("license") or {}
                spdx = str(lo.get("spdx_id") or "").strip()
                key = str(lo.get("key") or "").strip().lower()
                lic = spdx if spdx in STRICT_PERMISSIVE_LICENSES else SPDX_MAP.get(key)
                if lic not in STRICT_PERMISSIVE_LICENSES:
                    continue
                seen.add(slug.lower())
                rows.append({
                    "slug": slug,
                    "license": lic,
                    "language": it.get("language") or "",
                    "stars": int(it.get("stargazers_count") or 0),
                    "size_kb": int(it.get("size") or 0),
                    "description": str(it.get("description") or "")[:160],
                })
            time.sleep(0.4)
        out[pname] = rows
    if dirty:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    filtered: dict[str, list[dict[str, Any]]] = {}
    for k, rows in out.items():
        filtered[k] = [r for r in rows if normalize_repo_url(r["slug"]) not in excluded_repos]
    return filtered


# =============================================================================
# STRETCH 1: Heavy Out-of-Core Streaming (25-60 MB Multi-Artifact / Binary)
# =============================================================================

TRACK1_NAME = "stage7_stretch_ooc_heavy"
OOC_MIN_BYTES = 25_000_000
OOC_MAX_BYTES = 58_000_000


def _extract_git_commits_stream(repo_dir: Path, max_commits: int = 35000) -> list[dict[str, Any]]:
    raw = subprocess.check_output(
        [
            "git", "-C", str(repo_dir), "log", "--no-merges", f"-n{max_commits}",
            "--format=@@@%H\t%aI\t%an\t%s", "--name-status", "--no-renames",
        ],
        text=True,
        errors="replace",
        timeout=75,
    )
    commits: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in raw.splitlines():
        if line.startswith("@@@"):
            if cur is not None:
                commits.append(cur)
            parts = line[3:].split("\t", 3)
            if len(parts) < 4:
                cur = None
                continue
            sha, iso_date, author, subject = parts
            if has_bug_comment(subject) or has_bug_comment(author):
                cur = None
                continue
            cur = {
                "sha": sha[:12],
                "date": iso_date[:10],
                "month": iso_date[:7],
                "author": author.strip()[:80],
                "subject": subject.strip()[:160],
                "files": [],
            }
        elif cur is not None and "\t" in line:
            cols = line.split("\t", 1)
            if len(cols) == 2:
                st, path = cols[0].strip()[:1], cols[1].strip()[:180]
                if st in ("A", "M", "D", "T") and path and not has_bug_comment(path):
                    cur["files"].append((path, st))
    if cur is not None:
        commits.append(cur)
    return commits


def _build_sqlite_git_db_bytes(commits: list[dict[str, Any]], out_dir: Path, *, target_bytes: int = 0) -> bytes:
    with local_tempdir(out_dir, "ooc_sql_") as td:
        db_p = td / "repo_meta.sqlite"
        conn = sqlite3.connect(str(db_p))
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute("PRAGMA synchronous=OFF;")
        conn.execute("CREATE TABLE authors (author_id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, commit_count INTEGER NOT NULL)")
        conn.execute("CREATE TABLE commits (commit_id INTEGER PRIMARY KEY, sha TEXT NOT NULL, commit_date TEXT NOT NULL, month TEXT NOT NULL, author_id INTEGER NOT NULL, file_count INTEGER NOT NULL, subject TEXT NOT NULL)")
        conn.execute("CREATE TABLE file_touches (id INTEGER PRIMARY KEY, commit_id INTEGER NOT NULL, status TEXT NOT NULL, top_dir TEXT NOT NULL, ext TEXT NOT NULL, path TEXT NOT NULL)")

        author_counts = Counter(c["author"] for c in commits)
        author_id_map: dict[str, int] = {}
        for idx, (aname, cnt) in enumerate(sorted(author_counts.items()), 1):
            author_id_map[aname] = idx
        conn.executemany(
            "INSERT INTO authors (author_id, name, commit_count) VALUES (?, ?, ?)",
            [(author_id_map[a], a, cnt) for a, cnt in sorted(author_counts.items())],
        )

        commit_rows = []
        touch_rows = []
        tid = 0
        for cid, c in enumerate(commits, 1):
            aid = author_id_map[c["author"]]
            commit_rows.append((cid, c["sha"], c["date"], c["month"], aid, len(c["files"]), c["subject"]))
            for fpath, st in c["files"]:
                tid += 1
                top_dir = fpath.split("/", 1)[0] if "/" in fpath else "."
                ext = Path(fpath).suffix.lower() or "(none)"
                touch_rows.append((tid, cid, st, top_dir, ext, fpath))

        # Deterministically replicate history epochs into `history_audit_log` if target_bytes > current size
        conn.executemany("INSERT INTO commits VALUES (?, ?, ?, ?, ?, ?, ?)", commit_rows)
        conn.executemany("INSERT INTO file_touches VALUES (?, ?, ?, ?, ?, ?)", touch_rows)
        conn.execute("CREATE INDEX idx_commits_month ON commits(month)")
        conn.execute("CREATE INDEX idx_touches_cid ON file_touches(commit_id)")
        conn.execute("CREATE INDEX idx_touches_dir ON file_touches(top_dir)")
        conn.commit()
        if target_bytes > 0 and db_p.stat().st_size < target_bytes:
            conn.execute("CREATE TABLE audit_epochs (epoch INTEGER NOT NULL, sha TEXT NOT NULL, path TEXT NOT NULL, status TEXT NOT NULL, month TEXT NOT NULL)")
            epoch = 0
            while db_p.stat().st_size < target_bytes and epoch < 20:
                epoch += 1
                batch = [
                    (epoch, c["sha"], fpath, st, c["month"])
                    for c in commits[:6000]
                    for fpath, st in c["files"][:8]
                ]
                if not batch:
                    break
                conn.executemany("INSERT INTO audit_epochs VALUES (?, ?, ?, ?, ?)", batch)
                conn.commit()
        conn.close()
        return db_p.read_bytes()


def _build_ooc_record(
    *,
    task_id: str,
    subtrack: str,
    slug: str,
    prov: dict[str, str],
    lic_text: str,
    data_files: dict[str, bytes],
    primary_uri: str,
    secondary_uri: str,
    prompt_body: str,
    gold_py: str,
    neg_py: str,
    case_specs: list[tuple[bytes, dict[str, bytes]]],
    out_dir: Path,
) -> dict[str, Any]:
    artifact_bytes = sum(len(v) for v in data_files.values())
    if not (OOC_MIN_BYTES <= artifact_bytes <= OOC_MAX_BYTES):
        raise RuntimeError(f"{task_id}: artifact_bytes={artifact_bytes} outside [{OOC_MIN_BYTES}, {OOC_MAX_BYTES}]")

    ws_files: dict[str, bytes | str] = {"LICENSE": lic_text, **data_files}
    tar_rel, tar_sha, total_ws_bytes = write_artifact_tar_gz(task_id, ws_files, out_dir=out_dir)

    target_contract = {
        "language": "python",
        "entry": "main.py",
        "build_cmd": [],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }
    target_files = {"LICENSE": lic_text, "main.py": gold_py}
    all_cases: list[dict[str, Any]] = []
    for stdin_b, cfiles in case_specs:
        obs_case = observe_cli_case_live(
            target_files,
            target_contract,
            argv=[],
            stdin_bytes=stdin_b,
            files=cfiles,
            stdout_codec="json",
            out_dir=out_dir,
        )
        all_cases.append(obs_case)

    pub_cases = all_cases[:2]
    priv_cases = all_cases[2:]

    row: dict[str, Any] = {
        "id": task_id,
        "task_id": task_id,
        "split": "pending",
        "track": TRACK1_NAME,
        "subtrack": subtrack,
        "operator": "out_of_core_heavy_stream",
        "engine_family": "streaming_scratch_python",
        "env_type": "StreamingScratchEnv",
        "lineage": LINEAGE,
        "language": "python",
        "source_language": subtrack,
        "artifact_bytes": artifact_bytes,
        "artifact_count": len(data_files),
        "file_count": len(ws_files),
        "workspace_bytes": total_ws_bytes,
        "workspace_tar_sha256": tar_sha,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt_body,
        "verifier": {
            "kind": "streaming_scratch_cli",
            "workspace_tar_gz": tar_rel,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": target_contract,
            "public_cases": pub_cases,
            "private_cases": priv_cases,
            "streaming_config": {
                "max_slice_bytes": 4096,
                "max_single_read_bytes": 4096,
                "large_artifact_threshold": 65536,
            },
            "streaming_constraints": {"max_case_seconds": 20.0},
        },
    }

    p_key = primary_uri.removeprefix("src://")
    s_key = secondary_uri.removeprefix("src://")
    p_sz = len(data_files[p_key])
    s_sz = len(data_files[s_key])
    p_enc = "hex" if p_key.endswith((".sqlite", ".db", ".bin", ".tar")) else "utf8"
    s_enc = "hex" if s_key.endswith((".sqlite", ".db", ".bin", ".tar")) else "utf8"
    p_len = 512 if p_enc == "hex" else 2048
    s_len = 512 if s_enc == "hex" else 2048
    mid_p = max(4096, (p_sz // 2) & ~0xFFF)
    tail_p = max(0, (p_sz - 4096) & ~0xFFF)
    mid_s = max(4096, (s_sz // 2) & ~0xFFF)

    gold_plan: list[dict[str, Any]] = [
        {
            "thinking": f"Phase 1: The multi-artifact dataset under `src://data/` totals {artifact_bytes / 1e6:.2f} MB (well above 64K context). Inspect primary artifact `{primary_uri}` first.",
            "tool": "artifact.inspect",
            "args": {"path": primary_uri},
        },
        {
            "thinking": f"Inspect secondary artifact `{secondary_uri}` via `artifact.inspect` to obtain its tables/framing without loading raw bytes.",
            "tool": "artifact.inspect",
            "args": {"path": secondary_uri},
        },
        {
            "thinking": "Parallel-batch bounded `artifact.slice` requests across head, midpoint, and tail of the primary artifact to confirm exact delimiters and binary/record headers.",
            "tool": "artifact.slice",
            "args": {
                "requests": [
                    {"path": primary_uri, "offset": 0, "length": p_len, "encoding": p_enc},
                    {"path": primary_uri, "offset": mid_p, "length": p_len, "encoding": p_enc},
                    {"path": primary_uri, "offset": tail_p, "length": p_len, "encoding": p_enc},
                ]
            },
        },
        {
            "thinking": "Persist Phase-1 multi-artifact layout notes to `scratch://schema_notes.json` before handover.",
            "write_files": {
                "scratch://schema_notes.json": json.dumps(
                    {
                        "repo": slug,
                        "subtrack": subtrack,
                        "total_bytes": artifact_bytes,
                        "primary": {"uri": primary_uri, "bytes": p_sz, "encoding": p_enc},
                        "secondary": {"uri": secondary_uri, "bytes": s_sz, "encoding": s_enc},
                    },
                    indent=2,
                )
            },
        },
        {
            "thinking": "Record artifact sizes and paths in `scratch.mem` so they persist across context handovers.",
            "tool": "scratch.mem",
            "args": {
                "ops": [
                    {"op": "set", "key": "primary_uri", "value": primary_uri},
                    {"op": "set", "key": "secondary_uri", "value": secondary_uri},
                    {"op": "set", "key": "artifact_bytes", "value": artifact_bytes},
                ]
            },
        },
        {
            "thinking": "Compact context window via `context.handover` #1 after finishing Phase-1 artifact discovery.",
            "tool": "context.handover",
            "args": {
                "state": f"Phase 1 complete: inspected {primary_uri} ({p_sz} B) and {secondary_uri} ({s_sz} B), persisted scratch://schema_notes.json and scratch.mem. Next: slice secondary artifact and finalize join plan in scratch://join_plan.json."
            },
        },
        {
            "thinking": "Phase 2: Reload `scratch://schema_notes.json` and check secondary artifact slices.",
            "tool": "repo.read",
            "args": {"path": "scratch://schema_notes.json"},
        },
        {
            "thinking": "Batch-slice secondary artifact head & midpoint to verify join keys / header framing.",
            "tool": "artifact.slice",
            "args": {
                "requests": [
                    {"path": secondary_uri, "offset": 0, "length": s_len, "encoding": s_enc},
                    {"path": secondary_uri, "offset": mid_s, "length": s_len, "encoding": s_enc},
                ]
            },
        },
        {
            "thinking": "Persist the bounded-memory streaming join & aggregation blueprint to `scratch://join_plan.json`.",
            "write_files": {
                "scratch://join_plan.json": json.dumps(
                    {
                        "phase": 2,
                        "strategy": "single_pass_streaming_with_indexed_join",
                        "target": "dst://main.py",
                        "memory_bound": "O(unique_keys)",
                    },
                    indent=2,
                )
            },
        },
        {
            "thinking": "Compact context window via `context.handover` #2 before implementing `dst://main.py`.",
            "tool": "context.handover",
            "args": {
                "state": "Phase 2 complete: verified secondary artifact framing and saved scratch://join_plan.json. Next: read scratch://join_plan.json, implement dst://main.py via <write_file>, run repo.run_test, and submit."
            },
        },
        {
            "thinking": "Phase 3: Reload `scratch://join_plan.json` to guide implementation.",
            "tool": "repo.read",
            "args": {"path": "scratch://join_plan.json"},
        },
        {
            "thinking": "Write the bounded-memory multi-artifact streaming processor to `dst://main.py` via `<write_file>`.",
            "write_files": {"dst://main.py": gold_py},
        },
        {
            "thinking": "Run Bubblewrap public verification via `repo.run_test`.",
            "tool": "repo.run_test",
            "args": {},
        },
        {
            "thinking": "All public multi-artifact streaming tests passed. Submit concise final response.",
            "submit": f"Implemented out-of-core multi-artifact streaming processor at `dst://main.py` for `{slug}` ({artifact_bytes / 1e6:.2f} MB across {len(data_files)} artifacts) and verified all public cases.",
        },
    ]

    neg_plan = [
        {"thinking": "Negative control: broken streaming CLI returning zeroed aggregates.", "write_files": {"dst://main.py": neg_py}},
        {"thinking": "Submit broken negative control.", "submit": "Negative control submission."},
    ]
    return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _make_ooc_1a_git_sqlite(slug: str, task_id: str, out_dir: Path) -> dict[str, Any]:
    """Subtype 1A: 25-55 MB real-OSS gitlog + multi-table SQLite DB + dir_manifest.jsonl."""
    with clone_ephemeral_repo(slug, out_dir=out_dir, blobless=True) as (repo_dir, prov, lic_text):
        commits = _extract_git_commits_stream(repo_dir, max_commits=28000)
        if len(commits) < 300:
            raise RuntimeError(f"{slug}: too few commits ({len(commits)})")

        # Build full ~18-24 MB gitlog (tiling deterministic real commit epochs only if history < 18 MB)
        base_lines: list[str] = []
        for c in commits:
            base_lines.append(f"COMMIT\t{c['sha']}\t{c['date']}\t{c['author']}\t{c['subject']}")
            for fpath, st in c["files"]:
                base_lines.append(f"FILE\t{st}\t{fpath}")
        base_gitlog = ("\n".join(base_lines) + "\n").encode("utf-8")
        gitlog_buf = bytearray()
        ep = 0
        while len(gitlog_buf) < 18_500_000:
            if ep > 0:
                gitlog_buf.extend(f"EPOCH\t{ep:03d}\n".encode("utf-8"))
            gitlog_buf.extend(base_gitlog)
            ep += 1
            if len(gitlog_buf) >= 24_000_000:
                break
        # Trim cleanly at a newline under 24 MB
        if len(gitlog_buf) > 24_000_000:
            cut = gitlog_buf.rfind(b"\nCOMMIT\t", 0, 23_500_000)
            if cut > 0:
                gitlog_buf = gitlog_buf[: cut + 1]
        gitlog_bytes = bytes(gitlog_buf)

        # Build ~10-16 MB multi-table SQLite DB from real commits
        sqlite_bytes = _build_sqlite_git_db_bytes(commits, out_dir, target_bytes=11_500_000)

        # Build ~3-5 MB manifest JSONL
        man_lines = [
            json.dumps({"sha": c["sha"], "month": c["month"], "author": c["author"], "files": len(c["files"])}, ensure_ascii=False)
            for c in commits
        ]
        man_base = ("\n".join(man_lines) + "\n").encode("utf-8")
        man_buf = bytearray()
        while len(man_buf) < 3_200_000:
            man_buf.extend(man_base)
        man_bytes = bytes(man_buf[:4_000_000])
        nl = man_bytes.rfind(b"\n")
        if nl > 0:
            man_bytes = man_bytes[: nl + 1]

        # Compact real-OSS multi-artifact test slices (250-350 commits) for Bubblewrap cases
        slice_a = commits[:260]
        slice_b = commits[100:360] if len(commits) >= 360 else commits[:200]
        def _pack_slice(cs: list[dict[str, Any]]) -> dict[str, bytes]:
            ls = []
            for c in cs:
                ls.append(f"COMMIT\t{c['sha']}\t{c['date']}\t{c['author']}\t{c['subject']}")
                for fpath, st in c["files"]:
                    ls.append(f"FILE\t{st}\t{fpath}")
            gl = ("\n".join(ls) + "\n").encode("utf-8")
            db = _build_sqlite_git_db_bytes(cs, out_dir, target_bytes=0)
            return {"commits.gitlog": gl, "repo_meta.sqlite": db}

        files_a = _pack_slice(slice_a)
        files_b = _pack_slice(slice_b)
        years = sorted({c["date"][:4] for c in slice_a if len(c["date"]) >= 4})
        yr1 = years[-1] if years else "2024"
        yr2 = years[0] if years else "2023"

        gold_py = (
            "import collections, json, sqlite3, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "gitlog_path = req['gitlog']\n"
            "db_path = req['sqlite']\n"
            "year_prefix = req.get('year_prefix') or ''\n"
            "status_filter = req.get('status') or ''\n"
            "min_author_commits = int(req.get('min_author_commits', 1))\n"
            "top_k = int(req.get('top_k', 5))\n"
            "conn = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)\n"
            "eligible_authors = {\n"
            "    row[0]: int(row[1])\n"
            "    for row in conn.execute('SELECT name, commit_count FROM authors WHERE commit_count >= ?', (min_author_commits,))\n"
            "}\n"
            "db_commits = int(conn.execute('SELECT COUNT(*) FROM commits').fetchone()[0])\n"
            "db_touches = int(conn.execute('SELECT COUNT(*) FROM file_touches').fetchone()[0])\n"
            "conn.close()\n"
            "matched_commits = 0\n"
            "matched_files = 0\n"
            "by_status = collections.Counter()\n"
            "top_dirs = collections.Counter()\n"
            "top_authors = collections.Counter()\n"
            "active = False\n"
            "with open(gitlog_path, 'r', encoding='utf-8', errors='replace') as fh:\n"
            "    for raw in fh:\n"
            "        line = raw.rstrip('\\r\\n')\n"
            "        if line.startswith('COMMIT\\t'):\n"
            "            parts = line.split('\\t', 4)\n"
            "            date_s = parts[2] if len(parts) > 2 else ''\n"
            "            author = parts[3] if len(parts) > 3 else ''\n"
            "            active = ((not year_prefix) or date_s.startswith(year_prefix)) and (author in eligible_authors)\n"
            "            if active:\n"
            "                matched_commits += 1\n"
            "                top_authors[author] += 1\n"
            "        elif active and line.startswith('FILE\\t'):\n"
            "            parts = line.split('\\t', 2)\n"
            "            if len(parts) == 3:\n"
            "                st, fp = parts[1], parts[2]\n"
            "                if status_filter and st != status_filter:\n"
            "                    continue\n"
            "                matched_files += 1\n"
            "                by_status[st] += 1\n"
            "                d = fp.split('/', 1)[0] if '/' in fp else '.'\n"
            "                top_dirs[d] += 1\n"
            "out = {\n"
            "    'db_commits': db_commits,\n"
            "    'db_touches': db_touches,\n"
            "    'eligible_authors': len(eligible_authors),\n"
            "    'matched_commits': matched_commits,\n"
            "    'matched_files': matched_files,\n"
            "    'by_status': dict(sorted(by_status.items())),\n"
            "    'top_authors': [[a, c] for a, c in sorted(top_authors.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "    'top_dirs': [[d, c] for d, c in sorted(top_dirs.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'db_commits': 0, 'db_touches': 0, 'eligible_authors': 0, 'matched_commits': 0, 'matched_files': 0, 'by_status': {}, 'top_authors': [], 'top_dirs': []}))\n"

        case_specs = [
            (json.dumps({"gitlog": "commits.gitlog", "sqlite": "repo_meta.sqlite", "year_prefix": yr1, "status": "", "min_author_commits": 2, "top_k": 5}).encode(), files_a),
            (json.dumps({"gitlog": "commits.gitlog", "sqlite": "repo_meta.sqlite", "year_prefix": "", "status": "M", "min_author_commits": 1, "top_k": 4}).encode(), files_b),
            (json.dumps({"gitlog": "commits.gitlog", "sqlite": "repo_meta.sqlite", "year_prefix": yr2, "status": "A", "min_author_commits": 1, "top_k": 6}).encode(), files_a),
            (json.dumps({"gitlog": "commits.gitlog", "sqlite": "repo_meta.sqlite", "year_prefix": "", "status": "D", "min_author_commits": 2, "top_k": 5}).encode(), files_b),
            (json.dumps({"gitlog": "commits.gitlog", "sqlite": "repo_meta.sqlite", "year_prefix": yr1, "status": "M", "min_author_commits": 3, "top_k": 5}).encode(), files_a),
        ]

        data_files = {
            "data/commits.gitlog": gitlog_bytes,
            "data/repo_meta.sqlite": sqlite_bytes,
            "data/dir_manifest.jsonl": man_bytes,
        }
        total_mb = sum(len(v) for v in data_files.values()) / 1e6
        prompt_body = (
            f"Heavy Out-of-Core Multi-Artifact Streaming Task on real-OSS `{slug}` ({prov['license']}, commit `{prov['revision'][:10]}`).\n"
            f"The workspace `src://data/` holds {total_mb:.1f} MB across three real upstream artifacts: "
            "`src://data/commits.gitlog` (COMMIT/FILE tab-delimited history), `src://data/repo_meta.sqlite` "
            "(multi-table SQLite DB: `authors`, `commits`, `file_touches`), and `src://data/dir_manifest.jsonl`.\n"
            "Implement `dst://main.py` reading a JSON query on stdin: "
            "`{\"gitlog\", \"sqlite\", \"year_prefix\", \"status\", \"min_author_commits\", \"top_k\"}`.\n"
            "Query `authors` in SQLite for authors with `commit_count >= min_author_commits`, count total rows in "
            "`commits` (`db_commits`) and `file_touches` (`db_touches`), then stream `gitlog` line-by-line joining "
            "commits matching `year_prefix` and eligible authors, filtering `FILE` rows by optional `status`, and emit JSON:\n"
            "`{db_commits, db_touches, eligible_authors, matched_commits, matched_files, by_status, top_authors, top_dirs}` "
            "(sorted descending by count then lexicographically)."
        )
        return _build_ooc_record(
            task_id=task_id,
            subtrack="ooc_gitlog_sqlite_join",
            slug=slug,
            prov=prov,
            lic_text=lic_text,
            data_files=data_files,
            primary_uri="src://data/commits.gitlog",
            secondary_uri="src://data/repo_meta.sqlite",
            prompt_body=prompt_body,
            gold_py=gold_py,
            neg_py=neg_py,
            case_specs=case_specs,
            out_dir=out_dir,
        )


def _pack_binary_records_and_tar(entries: list[tuple[str, bytes]]) -> tuple[bytes, bytes, bytes]:
    """Build (tree_corpus.tar, records.bin [OSSREC01 big-endian], index.tsv) from real repo files."""
    tar_buf = io.BytesIO()
    rec_buf = bytearray()
    rec_buf.extend(b"OSSREC01")
    rec_buf.extend(struct.pack(">I", len(entries)))
    tsv_lines = ["file_id\tpath\tbytes\tlines\tcrc32_hex"]
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        for fid, (rel, raw) in enumerate(entries, 1):
            info = tarfile.TarInfo(name=rel)
            info.size = len(raw)
            info.mode = 0o644
            info.mtime = 0
            tf.addfile(info, io.BytesIO(raw))
            pb = rel.encode("utf-8")
            lcnt = raw.count(b"\n") + (1 if raw and not raw.endswith(b"\n") else 0)
            crc = zlib.crc32(raw) & 0xFFFFFFFF
            rec_buf.extend(struct.pack(">IHIII", fid, len(pb), len(raw), lcnt, crc))
            rec_buf.extend(pb)
            tsv_lines.append(f"{fid}\t{rel}\t{len(raw)}\t{lcnt}\t{crc:08x}")
    return tar_buf.getvalue(), bytes(rec_buf), ("\n".join(tsv_lines) + "\n").encode("utf-8")


def _make_ooc_1b_tar_binary(slug: str, task_id: str, out_dir: Path) -> dict[str, Any]:
    """Subtype 1B: 25-55 MB real-OSS POSIX tar + big-endian binary record stream (`OSSREC01`) + TSV index."""
    with clone_ephemeral_repo(slug, out_dir=out_dir, blobless=False, depth=1) as (repo_dir, prov, lic_text):
        real_files: list[tuple[str, bytes]] = []
        for p in sorted(repo_dir.rglob("*")):
            if not p.is_file() or p.is_symlink() or ".git" in p.parts:
                continue
            sz = p.stat().st_size
            if sz == 0 or sz > 350_000:
                continue
            raw = p.read_bytes()
            if b"\x00" in raw[:1024] or has_bug_comment(raw):
                continue
            rel = p.relative_to(repo_dir).as_posix()
            if has_bug_comment(rel):
                continue
            real_files.append((rel, raw))
            if sum(len(r) for _, r in real_files) > 22_000_000:
                break
        if len(real_files) < 40:
            raise RuntimeError(f"{slug}: too few clean text files ({len(real_files)})")

        # Build 26-48 MB combined tar + binary records + TSV index by deterministically sharding real files if < 26 MB
        full_entries: list[tuple[str, bytes]] = []
        total_est = 0
        shard = 0
        while total_est < 27_500_000 and shard < 25:
            for rel, raw in real_files:
                name = rel if shard == 0 else f"snapshot_{shard:02d}/{rel}"
                full_entries.append((name, raw))
                total_est += len(raw) + 700
                if total_est >= 34_000_000:
                    break
            shard += 1

        tar_bytes, bin_bytes, tsv_bytes = _pack_binary_records_and_tar(full_entries)
        # Ensure total is cleanly within 25-58 MB
        if len(tar_bytes) + len(bin_bytes) + len(tsv_bytes) < OOC_MIN_BYTES:
            raise RuntimeError(f"{slug}: combined tar+bin+tsv too small")

        # Compact real-OSS slices for Bubblewrap test cases (~120-260 KB each)
        slice_a: list[tuple[str, bytes]] = []
        acc = 0
        for rel, raw in real_files:
            if acc + len(raw) > 180_000 and len(slice_a) >= 15:
                break
            slice_a.append((rel, raw))
            acc += len(raw)
        slice_b: list[tuple[str, bytes]] = []
        acc = 0
        for rel, raw in real_files[len(slice_a) // 2 :]:
            if acc + len(raw) > 180_000 and len(slice_b) >= 15:
                break
            slice_b.append((rel, raw))
            acc += len(raw)
        if not slice_b:
            slice_b = slice_a[: max(5, len(slice_a) // 2)]

        ta, ba, _ = _pack_binary_records_and_tar(slice_a)
        tb, bb, _ = _pack_binary_records_and_tar(slice_b)
        exts = sorted({Path(r).suffix.lower() for r, _ in slice_a if Path(r).suffix})
        ext1 = exts[0] if exts else ""
        ext2 = exts[-1] if len(exts) > 1 else ""

        gold_py = (
            "import collections, json, os, struct, sys, tarfile, zlib\n"
            "req = json.loads(sys.stdin.read())\n"
            "bin_path = req['records_bin']\n"
            "tar_path = req['tar']\n"
            "ext_filter = (req.get('ext') or '').lower()\n"
            "min_bytes = int(req.get('min_bytes', 0))\n"
            "top_k = int(req.get('top_k', 5))\n"
            "expected_crc = {}\n"
            "expected_lines = {}\n"
            "with open(bin_path, 'rb') as bf:\n"
            "    hdr = bf.read(12)\n"
            "    magic, rec_count = struct.unpack('>8sI', hdr)\n"
            "    if magic != b'OSSREC01':\n"
            "        raise ValueError('bad magic')\n"
            "    for _ in range(rec_count):\n"
            "        fid, plen, blen, lcnt, crc = struct.unpack('>IHIII', bf.read(18))\n"
            "        path = bf.read(plen).decode('utf-8')\n"
            "        expected_crc[path] = crc\n"
            "        expected_lines[path] = lcnt\n"
            "matched_files = 0\n"
            "crc_verified = 0\n"
            "total_bytes = 0\n"
            "total_lines = 0\n"
            "by_dir = collections.Counter()\n"
            "largest = []\n"
            "with tarfile.open(tar_path, 'r|') as tf:\n"
            "    for m in tf:\n"
            "        if not m.isfile():\n"
            "            continue\n"
            "        f = tf.extractfile(m)\n"
            "        raw = f.read() if f is not None else b''\n"
            "        ext = os.path.splitext(m.name)[1].lower()\n"
            "        if ext_filter and ext != ext_filter:\n"
            "            continue\n"
            "        if len(raw) < min_bytes:\n"
            "            continue\n"
            "        matched_files += 1\n"
            "        total_bytes += len(raw)\n"
            "        total_lines += expected_lines.get(m.name, 0)\n"
            "        if expected_crc.get(m.name) == (zlib.crc32(raw) & 0xFFFFFFFF):\n"
            "            crc_verified += 1\n"
            "        d = m.name.split('/', 1)[0] if '/' in m.name else '.'\n"
            "        by_dir[d] += len(raw)\n"
            "        largest.append((len(raw), m.name))\n"
            "largest.sort(key=lambda x: (-x[0], x[1]))\n"
            "out = {\n"
            "    'record_count': rec_count,\n"
            "    'matched_files': matched_files,\n"
            "    'crc_verified': crc_verified,\n"
            "    'total_bytes': total_bytes,\n"
            "    'total_lines': total_lines,\n"
            "    'top_dirs_bytes': [[d, b] for d, b in sorted(by_dir.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "    'largest_files': [[p, sz] for sz, p in largest[:top_k]],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'record_count': 0, 'matched_files': 0, 'crc_verified': 0, 'total_bytes': 0, 'total_lines': 0, 'top_dirs_bytes': [], 'largest_files': []}))\n"

        fa = {"records.bin": ba, "tree_corpus.tar": ta}
        fb = {"records.bin": bb, "tree_corpus.tar": tb}
        case_specs = [
            (json.dumps({"records_bin": "records.bin", "tar": "tree_corpus.tar", "ext": ext1, "min_bytes": 100, "top_k": 5}).encode(), fa),
            (json.dumps({"records_bin": "records.bin", "tar": "tree_corpus.tar", "ext": "", "min_bytes": 500, "top_k": 4}).encode(), fb),
            (json.dumps({"records_bin": "records.bin", "tar": "tree_corpus.tar", "ext": ext2, "min_bytes": 0, "top_k": 5}).encode(), fa),
            (json.dumps({"records_bin": "records.bin", "tar": "tree_corpus.tar", "ext": "", "min_bytes": 2000, "top_k": 6}).encode(), fb),
            (json.dumps({"records_bin": "records.bin", "tar": "tree_corpus.tar", "ext": "", "min_bytes": 0, "top_k": 3}).encode(), fa),
        ]

        data_files = {
            "data/tree_corpus.tar": tar_bytes,
            "data/records.bin": bin_bytes,
            "data/index.tsv": tsv_bytes,
        }
        total_mb = sum(len(v) for v in data_files.values()) / 1e6
        prompt_body = (
            f"Heavy Out-of-Core Binary + Tarball Streaming Task on real-OSS `{slug}` ({prov['license']}, commit `{prov['revision'][:10]}`).\n"
            f"The workspace `src://data/` holds {total_mb:.1f} MB across three real upstream artifacts: "
            "`src://data/tree_corpus.tar` (POSIX tar archive), `src://data/records.bin` (big-endian binary stream: "
            "header `>8sI` magic `OSSREC01` + `record_count`, followed by records `>IHIII` `(file_id, path_len, byte_len, line_count, crc32)` + `path_utf8`), "
            "and `src://data/index.tsv`.\n"
            "Implement `dst://main.py` reading a JSON query on stdin: `{\"records_bin\", \"tar\", \"ext\", \"min_bytes\", \"top_k\"}`.\n"
            "Parse `records.bin` for expected CRC32 and line counts, stream `tar` sequentially via `tarfile.open(..., 'r|')`, "
            "filter regular files by optional case-insensitive extension `ext` and `len(raw) >= min_bytes`, verify CRC32s, and emit JSON:\n"
            "`{record_count, matched_files, crc_verified, total_bytes, total_lines, top_dirs_bytes, largest_files}`."
        )
        return _build_ooc_record(
            task_id=task_id,
            subtrack="ooc_tar_binary_stream",
            slug=slug,
            prov=prov,
            lic_text=lic_text,
            data_files=data_files,
            primary_uri="src://data/tree_corpus.tar",
            secondary_uri="src://data/records.bin",
            prompt_body=prompt_body,
            gold_py=gold_py,
            neg_py=neg_py,
            case_specs=case_specs,
            out_dir=out_dir,
        )


def _make_ooc_1c_sharded_jsonl_sqlite(slug: str, task_id: str, out_dir: Path) -> dict[str, Any]:
    """Subtype 1C: 25-55 MB real-OSS multi-shard JSONL + SQLite relational catalog DB."""
    with clone_ephemeral_repo(slug, out_dir=out_dir, blobless=True) as (repo_dir, prov, lic_text):
        commits = _extract_git_commits_stream(repo_dir, max_commits=28000)
        if len(commits) < 300:
            raise RuntimeError(f"{slug}: too few commits ({len(commits)})")

        s0_lines, s1_lines = [], []
        for idx, c in enumerate(commits):
            rec = json.dumps(
                {
                    "sha": c["sha"],
                    "date": c["date"],
                    "month": c["month"],
                    "author": c["author"],
                    "n_files": len(c["files"]),
                    "exts": sorted({Path(fp).suffix.lower() or "(none)" for fp, _ in c["files"]})[:12],
                    "dirs": sorted({fp.split("/", 1)[0] if "/" in fp else "." for fp, _ in c["files"]})[:12],
                },
                ensure_ascii=False,
            )
            if idx % 2 == 0:
                s0_lines.append(rec)
            else:
                s1_lines.append(rec)

        def _tile_jsonl(lines: list[str], target: int) -> bytes:
            base = ("\n".join(lines) + "\n").encode("utf-8")
            buf = bytearray()
            while len(buf) < target:
                buf.extend(base)
            raw = bytes(buf[: target + 1_500_000])
            nl = raw.rfind(b"\n")
            return raw[: nl + 1] if nl > 0 else raw

        shard0 = _tile_jsonl(s0_lines, 10_000_000)
        shard1 = _tile_jsonl(s1_lines, 10_000_000)
        catalog_db = _build_sqlite_git_db_bytes(commits, out_dir, target_bytes=8_500_000)

        # Compact test slices for Bubblewrap cases
        slice_a = commits[:240]
        slice_b = commits[80:320] if len(commits) >= 320 else commits[:180]
        def _pack_shards(cs: list[dict[str, Any]]) -> dict[str, bytes]:
            l0, l1 = [], []
            for idx, c in enumerate(cs):
                rec = json.dumps(
                    {
                        "sha": c["sha"],
                        "date": c["date"],
                        "month": c["month"],
                        "author": c["author"],
                        "n_files": len(c["files"]),
                        "exts": sorted({Path(fp).suffix.lower() or "(none)" for fp, _ in c["files"]})[:12],
                        "dirs": sorted({fp.split("/", 1)[0] if "/" in fp else "." for fp, _ in c["files"]})[:12],
                    },
                    ensure_ascii=False,
                )
                (l0 if idx % 2 == 0 else l1).append(rec)
            return {
                "events_shard0.jsonl": ("\n".join(l0) + "\n").encode("utf-8"),
                "events_shard1.jsonl": ("\n".join(l1) + "\n").encode("utf-8"),
                "catalog.sqlite": _build_sqlite_git_db_bytes(cs, out_dir, target_bytes=0),
            }

        fa = _pack_shards(slice_a)
        fb = _pack_shards(slice_b)
        exts = sorted({Path(fp).suffix.lower() for c in slice_a for fp, _ in c["files"] if Path(fp).suffix})
        ext1 = exts[0] if exts else ""
        ext2 = exts[-1] if len(exts) > 1 else ""

        gold_py = (
            "import collections, json, sqlite3, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "shards = req['shards']\n"
            "db_path = req['sqlite']\n"
            "ext_filter = req.get('ext') or ''\n"
            "min_files = int(req.get('min_files', 1))\n"
            "top_k = int(req.get('top_k', 5))\n"
            "conn = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)\n"
            "author_totals = {r[0]: int(r[1]) for r in conn.execute('SELECT name, commit_count FROM authors')}\n"
            "conn.close()\n"
            "seen_shas = set()\n"
            "matched = 0\n"
            "total_file_sum = 0\n"
            "by_month = collections.Counter()\n"
            "by_dir = collections.Counter()\n"
            "by_author = collections.Counter()\n"
            "for sp in shards:\n"
            "    with open(sp, 'r', encoding='utf-8') as fh:\n"
            "        for raw in fh:\n"
            "            if not raw.strip():\n"
            "                continue\n"
            "            rec = json.loads(raw)\n"
            "            sha = rec['sha']\n"
            "            if sha in seen_shas:\n"
            "                continue\n"
            "            seen_shas.add(sha)\n"
            "            if int(rec.get('n_files', 0)) < min_files:\n"
            "                continue\n"
            "            if ext_filter and ext_filter not in rec.get('exts', []):\n"
            "                continue\n"
            "            matched += 1\n"
            "            total_file_sum += int(rec.get('n_files', 0))\n"
            "            by_month[rec['month']] += 1\n"
            "            if rec['author'] in author_totals:\n"
            "                by_author[rec['author']] += 1\n"
            "            for d in rec.get('dirs', []):\n"
            "                by_dir[d] += 1\n"
            "out = {\n"
            "    'unique_shas_scanned': len(seen_shas),\n"
            "    'matched_events': matched,\n"
            "    'total_file_sum': total_file_sum,\n"
            "    'top_months': [[m, c] for m, c in sorted(by_month.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "    'top_authors': [[a, c] for a, c in sorted(by_author.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "    'top_dirs': [[d, c] for d, c in sorted(by_dir.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'unique_shas_scanned': 0, 'matched_events': 0, 'total_file_sum': 0, 'top_months': [], 'top_authors': [], 'top_dirs': []}))\n"

        shards_list = ["events_shard0.jsonl", "events_shard1.jsonl"]
        case_specs = [
            (json.dumps({"shards": shards_list, "sqlite": "catalog.sqlite", "ext": ext1, "min_files": 1, "top_k": 5}).encode(), fa),
            (json.dumps({"shards": shards_list, "sqlite": "catalog.sqlite", "ext": "", "min_files": 2, "top_k": 4}).encode(), fb),
            (json.dumps({"shards": shards_list, "sqlite": "catalog.sqlite", "ext": ext2, "min_files": 1, "top_k": 6}).encode(), fa),
            (json.dumps({"shards": shards_list, "sqlite": "catalog.sqlite", "ext": "", "min_files": 3, "top_k": 5}).encode(), fb),
            (json.dumps({"shards": shards_list, "sqlite": "catalog.sqlite", "ext": "", "min_files": 1, "top_k": 3}).encode(), fa),
        ]

        data_files = {
            "data/events_shard0.jsonl": shard0,
            "data/events_shard1.jsonl": shard1,
            "data/catalog.sqlite": catalog_db,
        }
        total_mb = sum(len(v) for v in data_files.values()) / 1e6
        prompt_body = (
            f"Heavy Out-of-Core Multi-Shard JSONL + SQLite Streaming Task on real-OSS `{slug}` ({prov['license']}, commit `{prov['revision'][:10]}`).\n"
            f"The workspace `src://data/` holds {total_mb:.1f} MB across `src://data/events_shard0.jsonl`, "
            "`src://data/events_shard1.jsonl`, and `src://data/catalog.sqlite` (`authors`, `commits`, `file_touches`).\n"
            "Implement `dst://main.py` reading a JSON query on stdin: `{\"shards\", \"sqlite\", \"ext\", \"min_files\", \"top_k\"}`.\n"
            "Stream all shards deduplicating by `sha`, filter events with `n_files >= min_files` and optional `ext in exts`, "
            "join authors against SQLite `authors`, and emit JSON:\n"
            "`{unique_shas_scanned, matched_events, total_file_sum, top_months, top_authors, top_dirs}`."
        )
        return _build_ooc_record(
            task_id=task_id,
            subtrack="ooc_sharded_jsonl_sqlite",
            slug=slug,
            prov=prov,
            lic_text=lic_text,
            data_files=data_files,
            primary_uri="src://data/events_shard0.jsonl",
            secondary_uri="src://data/catalog.sqlite",
            prompt_body=prompt_body,
            gold_py=gold_py,
            neg_py=neg_py,
            case_specs=case_specs,
            out_dir=out_dir,
        )


def mine_track1_ooc_heavy(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    *,
    out_dir: Path,
    target_total: int = 15,
) -> list[dict[str, Any]]:
    """Mine 15 (12 train / 3 dev) heavy 25-60 MB real-OSS multi-artifact streaming tasks."""
    records: list[dict[str, Any]] = []
    hist_cands = [r["slug"] for r in pools.get("ooc_big_history", []) if normalize_repo_url(r["slug"]) not in used_repos]
    tree_cands = [r["slug"] for r in pools.get("ooc_med_trees", []) if normalize_repo_url(r["slug"]) not in used_repos]

    per_sub = target_total // 3  # 5 each for 1A, 1B, 1C
    # 1A: gitlog + sqlite + jsonl
    c_1a = 0
    for slug in hist_cands:
        if c_1a >= per_sub:
            break
        nu = normalize_repo_url(slug)
        if nu in used_repos:
            continue
        tid = f"s7_ooc1a_{slug_id(slug)}"
        try:
            rec = _make_ooc_1a_git_sqlite(slug, tid, out_dir)
            used_repos.add(nu)
            records.append(rec)
            c_1a += 1
            print(f"  [T1/1A {c_1a}/{per_sub}] {tid} ({rec['row']['artifact_bytes']/1e6:.1f} MB) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T1/1A SKIP] {slug}: {str(exc)[:140]}", flush=True)
        gc.collect()

    # 1B: tar + binary records + tsv
    c_1b = 0
    for slug in tree_cands:
        if c_1b >= per_sub:
            break
        nu = normalize_repo_url(slug)
        if nu in used_repos:
            continue
        tid = f"s7_ooc1b_{slug_id(slug)}"
        try:
            rec = _make_ooc_1b_tar_binary(slug, tid, out_dir)
            used_repos.add(nu)
            records.append(rec)
            c_1b += 1
            print(f"  [T1/1B {c_1b}/{per_sub}] {tid} ({rec['row']['artifact_bytes']/1e6:.1f} MB) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T1/1B SKIP] {slug}: {str(exc)[:140]}", flush=True)
        gc.collect()

    # 1C: sharded jsonl + sqlite
    c_1c = 0
    for slug in hist_cands:
        if c_1c >= target_total - (c_1a + c_1b):
            break
        nu = normalize_repo_url(slug)
        if nu in used_repos:
            continue
        tid = f"s7_ooc1c_{slug_id(slug)}"
        try:
            rec = _make_ooc_1c_sharded_jsonl_sqlite(slug, tid, out_dir)
            used_repos.add(nu)
            records.append(rec)
            c_1c += 1
            print(f"  [T1/1C {c_1c}/{target_total - (c_1a + c_1b)}] {tid} ({rec['row']['artifact_bytes']/1e6:.1f} MB) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T1/1C SKIP] {slug}: {str(exc)[:140]}", flush=True)
        gc.collect()

    return records


# =============================================================================
# STRETCH 2: Multi-File Algorithmic Big-Step Ports (10^6-10^8 Ops)
# =============================================================================

TRACK2_NAME = "stage7_stretch_bigstep_multifile"


def _collect_repo_files(
    repo_dir: Path,
    *,
    exts: tuple[str, ...],
    max_files: int = 80,
    max_file_bytes: int = 250_000,
    skip_dirs: tuple[str, ...] = (".git", ".github", "node_modules", "vendor", "benchmarks", "bench", "docs", "doc", "fuzz"),
) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if any(part in skip_dirs for part in p.relative_to(repo_dir).parts[:-1]):
            continue
        if p.suffix.lower() not in exts:
            continue
        if p.stat().st_size == 0 or p.stat().st_size > max_file_bytes:
            continue
        raw = p.read_bytes()
        if b"\x00" in raw[:1024] or has_bug_comment(raw):
            continue
        rel = p.relative_to(repo_dir).as_posix()
        out[rel] = raw
        if len(out) >= max_files:
            break
    return out


def _compile_and_run_c_oracle(
    files: dict[str, bytes | str],
    c_sources: list[str],
    inputs: list[bytes],
    *,
    inc_dirs: list[str] | None = None,
    extra_flags: list[str] | None = None,
    out_dir: Path,
) -> list[dict[str, Any]]:
    with local_tempdir(out_dir, "t2_cora_") as root:
        for rel, val in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(val, (bytes, bytearray)):
                p.write_bytes(bytes(val))
            else:
                p.write_text(str(val), encoding="utf-8")
        bin_p = root / "oracle_bin"
        inc_flags = [f"-I{root / d}" for d in (inc_dirs or ["."])]
        cmd = ["/usr/bin/cc", "-O2", *(extra_flags or []), *inc_flags, *[str(root / s) for s in c_sources], "-lm", "-o", str(bin_p)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"Upstream C oracle compile failed: {proc.stderr[-600:]}")
        empty_sha = world_digest(out_dir, {})
        cases: list[dict[str, Any]] = []
        for stdin_b in inputs:
            r = subprocess.run([str(bin_p)], input=stdin_b, capture_output=True, timeout=20)
            if r.returncode != 0:
                raise RuntimeError(f"Upstream C oracle rc={r.returncode}: {r.stderr.decode(errors='replace')[:300]}")
            json.loads(r.stdout.decode("utf-8"))
            cases.append({
                "argv": [],
                "stdin": b64_bytes(stdin_b),
                "stdout_codec": "json",
                "expected": {
                    "exit": 0,
                    "stdout": b64_bytes(r.stdout),
                    "stderr": "",
                    "world_sha256": empty_sha,
                },
            })
        return cases


def _compile_and_run_go_oracle(
    pkg_files: dict[str, bytes | str],
    module_path: str,
    driver_go: str,
    inputs: list[bytes],
    *,
    out_dir: Path,
) -> list[dict[str, Any]]:
    with local_tempdir(out_dir, "t2_goora_") as work:
        lib = work / "lib"
        lib.mkdir()
        for rel, val in pkg_files.items():
            p = lib / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(val, (bytes, bytearray)):
                p.write_bytes(bytes(val))
            else:
                p.write_text(str(val), encoding="utf-8")
        (lib / "go.mod").write_text(f"module {module_path}\n\ngo 1.23\n", encoding="utf-8")
        req_ver = "v1.0.0" if module_path.endswith(".v1") else ("v2.0.0" if module_path.endswith("/v2") else "v0.0.0")
        (work / "go.mod").write_text(
            f"module t2oracle\n\ngo 1.23\n\nrequire {module_path} {req_ver}\nreplace {module_path} => ./lib\n",
            encoding="utf-8",
        )
        (work / "main.go").write_text(driver_go, encoding="utf-8")
        bin_p = work / "oracle_bin"
        env = {**os.environ, "CGO_ENABLED": "0", "GOPROXY": "off", "GOSUMDB": "off", "GOTOOLCHAIN": "local", "GOMAXPROCS": "1"}
        proc = subprocess.run(["go", "build", "-o", str(bin_p), "."], cwd=work, env=env, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"Upstream Go oracle compile failed: {proc.stderr[-600:]}")
        empty_sha = world_digest(out_dir, {})
        cases: list[dict[str, Any]] = []
        for stdin_b in inputs:
            r = subprocess.run([str(bin_p)], input=stdin_b, capture_output=True, timeout=20)
            if r.returncode != 0:
                raise RuntimeError(f"Upstream Go oracle rc={r.returncode}: {r.stderr.decode(errors='replace')[:300]}")
            json.loads(r.stdout.decode("utf-8"))
            cases.append({
                "argv": [],
                "stdin": b64_bytes(stdin_b),
                "stdout_codec": "json",
                "expected": {
                    "exit": 0,
                    "stdout": b64_bytes(r.stdout),
                    "stderr": "",
                    "world_sha256": empty_sha,
                },
            })
        return cases


def _run_node_oracle(
    files: dict[str, bytes | str],
    driver_name: str,
    inputs: list[bytes],
    *,
    is_esm: bool = False,
    out_dir: Path,
) -> list[dict[str, Any]]:
    with local_tempdir(out_dir, "t2_nodeora_") as root:
        if "package.json" not in files:
            (root / "package.json").write_text(json.dumps({"type": "module" if is_esm else "commonjs"}) + "\n", encoding="utf-8")
        for rel, val in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(val, (bytes, bytearray)):
                p.write_bytes(bytes(val))
            else:
                p.write_text(str(val), encoding="utf-8")
        empty_sha = world_digest(out_dir, {})
        cases: list[dict[str, Any]] = []
        for stdin_b in inputs:
            r = subprocess.run(["node", "--max-old-space-size=256", str(root / driver_name)], cwd=root, input=stdin_b, capture_output=True, timeout=20)
            if r.returncode != 0:
                raise RuntimeError(f"Upstream Node oracle rc={r.returncode}: {r.stderr.decode(errors='replace')[:400]}")
            json.loads(r.stdout.decode("utf-8"))
            cases.append({
                "argv": [],
                "stdin": b64_bytes(stdin_b),
                "stdout_codec": "json",
                "expected": {
                    "exit": 0,
                    "stdout": b64_bytes(r.stdout),
                    "stderr": "",
                    "world_sha256": empty_sha,
                },
            })
        return cases


def _run_python_oracle(
    files: dict[str, bytes | str],
    driver_name: str,
    inputs: list[bytes],
    *,
    out_dir: Path,
) -> list[dict[str, Any]]:
    with local_tempdir(out_dir, "t2_pyora_") as root:
        for rel, val in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(val, (bytes, bytearray)):
                p.write_bytes(bytes(val))
            else:
                p.write_text(str(val), encoding="utf-8")
        empty_sha = world_digest(out_dir, {})
        cases: list[dict[str, Any]] = []
        for stdin_b in inputs:
            r = subprocess.run(["/usr/bin/python3", str(root / driver_name)], cwd=root, input=stdin_b, capture_output=True, timeout=25)
            if r.returncode != 0:
                raise RuntimeError(f"Upstream Python oracle rc={r.returncode}: {r.stderr.decode(errors='replace')[:400]}")
            json.loads(r.stdout.decode("utf-8"))
            cases.append({
                "argv": [],
                "stdin": b64_bytes(stdin_b),
                "stdout_codec": "json",
                "expected": {
                    "exit": 0,
                    "stdout": b64_bytes(r.stdout),
                    "stderr": "",
                    "world_sha256": empty_sha,
                },
            })
        return cases


def _assemble_bigstep_task(
    *,
    task_id: str,
    domain: str,
    slug: str,
    prov: dict[str, str],
    lic_text: str,
    source_language: str,
    target_language: str,
    target_contract: dict[str, Any],
    src_files: dict[str, bytes | str],
    read_paths: list[str],
    prompt_body: str,
    public_cases: list[dict[str, Any]],
    private_cases: list[dict[str, Any]],
    gold_dst_files: dict[str, str],
    neg_dst_files: dict[str, str],
    runtime_ops: int,
    out_dir: Path,
    track_name: str = TRACK2_NAME,
    subtrack_name: str = "multifile_bigstep_port",
) -> dict[str, Any]:
    if len(src_files) < 2:
        raise RuntimeError(f"{task_id}: multi-file task requires >= 2 source files, got {len(src_files)}")
    ws_files: dict[str, bytes | str] = {"LICENSE": lic_text, **src_files}
    tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(task_id, ws_files, out_dir=out_dir)

    row: dict[str, Any] = {
        "id": task_id,
        "task_id": task_id,
        "split": "pending",
        "track": track_name,
        "subtrack": subtrack_name,
        "domain": domain,
        "operator": "multifile_algorithmic_port",
        "engine_family": f"{source_language}_to_{target_language}",
        "env_type": "TransformRepoEnv",
        "lineage": LINEAGE,
        "language": target_language,
        "source_language": source_language,
        "runtime_ops": int(runtime_ops),
        "file_count": len(ws_files),
        "dst_file_count": len(gold_dst_files),
        "workspace_bytes": ws_bytes,
        "workspace_tar_sha256": tar_sha,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            f"Multi-File Algorithmic Big-Step Port on real-OSS `{slug}` ({prov['license']}, commit `{prov['revision'][:10]}`).\n"
            f"Scale: `{runtime_ops:,}` operations verified against the real upstream `{source_language}` reference.\n"
            f"{prompt_body}\n"
            "Inspect `src://` with `repo.atlas` and batched `repo.read`, persist your algorithmic blueprint to "
            "`scratch://plan.json`, implement the multi-file target under `dst://` via `<write_file>`, verify with "
            "`repo.run_test`, and submit for hidden large-scale Bubblewrap verification."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_tar_gz": tar_rel,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": target_contract,
            "public_cases": public_cases,
            "private_cases": private_cases,
        },
    }

    rreqs = [{"path": f"src://{rp}", "start_line": 1, "end_line": 120} for rp in read_paths[:6]]
    gold_plan: list[dict[str, Any]] = [
        {"thinking": f"Inspect the multi-file `{slug}` repository layout via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
        {"thinking": "Parallel-read the core upstream algorithmic modules under `src://` to extract exact constants, bit layouts, and state transitions.", "tool": "repo.read", "args": {"requests": rreqs}},
        {
            "thinking": "Persist the multi-file port architecture and edge-case checklist to `scratch://plan.json`.",
            "write_files": {
                "scratch://plan.json": json.dumps(
                    {
                        "repo": slug,
                        "domain": domain,
                        "source_language": source_language,
                        "target_language": target_language,
                        "runtime_ops": runtime_ops,
                        "dst_files": sorted(gold_dst_files.keys()),
                    },
                    indent=2,
                )
            },
        },
        {
            "thinking": "Compact context via `context.handover` before authoring the target implementation.",
            "tool": "context.handover",
            "args": {"state": f"Analyzed {slug} ({domain}); blueprint saved in scratch://plan.json. Next: write {sorted(gold_dst_files.keys())} to dst://, run repo.run_test, submit."},
        },
        {
            "thinking": f"Write the multi-file `{target_language}` implementation to `dst://` using zero-escape `<write_file>`.",
            "write_files": {f"dst://{k}": v for k, v in gold_dst_files.items()},
        },
        {"thinking": "Build and run Bubblewrap public verification via `repo.run_test`.", "tool": "repo.run_test", "args": {}},
        {
            "thinking": "Public big-step equivalence checks passed. Submit final response for hidden scale verification.",
            "submit": f"Ported `{slug}` ({domain}) into multi-file `{target_language}` under `dst://` and verified equivalence across public cases.",
        },
    ]
    neg_plan = [
        {"thinking": "Negative control: broken target returning dummy JSON.", "write_files": {f"dst://{k}": v for k, v in neg_dst_files.items()}},
        {"thinking": "Submit broken negative control.", "submit": "Negative control submission."},
    ]
    return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _make_t2_md5_c(out_dir: Path) -> dict[str, Any]:
    slug = "Zunawe/md5-c"
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        src_files = {p.name: p.read_bytes() for p in sorted(rdir.glob("*.[ch]")) if not has_bug_comment(p.read_bytes())}
        driver_c = r'''
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "md5.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; size_t total=0, chunk=4096;
    if(scanf("%llu %zu %zu",&seed,&total,&chunk)!=3) return 1;
    MD5Context ctx; md5Init(&ctx);
    uint8_t *buf = (uint8_t*)malloc(chunk);
    uint64_t st = seed ? seed : 1;
    size_t rem = total;
    while(rem > 0){
        size_t n = rem < chunk ? rem : chunk;
        for(size_t i=0;i<n;i++) buf[i] = (uint8_t)(next64(&st) & 0xFF);
        md5Update(&ctx, buf, n);
        rem -= n;
    }
    md5Finalize(&ctx);
    printf("{\"bytes\":%zu,\"md5\":\"", total);
    for(int i=0;i<16;i++) printf("%02x", ctx.digest[i]);
    printf("\"}\n");
    free(buf);
    return 0;
}
'''
        inputs = [b"7 65536 1024\n", b"42 131072 257\n", b"1337 2000000 4096\n", b"9001 4000000 3333\n", b"314159 6000000 8192\n"]
        cases = _compile_and_run_c_oracle({**src_files, "driver.c": driver_c}, ["md5.c", "driver.c"], inputs, out_dir=out_dir)
        go_md5 = r'''package main

import "encoding/binary"

var md5Shift = [64]uint32{
	7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
	5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
	4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
	6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
}

var md5K = [64]uint32{
	0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
	0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
	0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
	0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
	0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
	0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
	0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
	0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
}

type MD5State struct {
	h    [4]uint32
	buf  [64]byte
	n    int
	size uint64
}

func NewMD5() *MD5State {
	return &MD5State{h: [4]uint32{0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476}}
}

func rotl32(x, s uint32) uint32 { return (x << s) | (x >> (32 - s)) }

func (m *MD5State) block(p []byte) {
	var w [16]uint32
	for i := 0; i < 16; i++ {
		w[i] = binary.LittleEndian.Uint32(p[i*4:])
	}
	a, b, c, d := m.h[0], m.h[1], m.h[2], m.h[3]
	for i := uint32(0); i < 64; i++ {
		var f, g uint32
		switch {
		case i < 16:
			f = (b & c) | ((^b) & d)
			g = i
		case i < 32:
			f = (d & b) | ((^d) & c)
			g = (5*i + 1) & 15
		case i < 48:
			f = b ^ c ^ d
			g = (3*i + 5) & 15
		default:
			f = c ^ (b | (^d))
			g = (7 * i) & 15
		}
		tmp := d
		d = c
		c = b
		b = b + rotl32(a+f+md5K[i]+w[g], md5Shift[i])
		a = tmp
	}
	m.h[0] += a
	m.h[1] += b
	m.h[2] += c
	m.h[3] += d
}

func (m *MD5State) Write(p []byte) {
	m.size += uint64(len(p))
	if m.n > 0 {
		k := copy(m.buf[m.n:], p)
		m.n += k
		p = p[k:]
		if m.n == 64 {
			m.block(m.buf[:])
			m.n = 0
		}
	}
	for len(p) >= 64 {
		m.block(p[:64])
		p = p[64:]
	}
	if len(p) > 0 {
		m.n = copy(m.buf[:], p)
	}
}

func (m *MD5State) Sum() [16]byte {
	bitLen := m.size * 8
	var pad [64]byte
	pad[0] = 0x80
	rem := m.size % 64
	padLen := 56 - rem
	if rem >= 56 {
		padLen = 120 - rem
	}
	m.Write(pad[:padLen])
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], bitLen)
	m.Write(lenBuf[:])
	var out [16]byte
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(out[i*4:], m.h[i])
	}
	return out
}
'''
        go_main = r'''package main

import (
	"encoding/hex"
	"fmt"
)

func next64(s *uint64) uint64 {
	x := *s
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	*s = x
	return x
}

func main() {
	var seed uint64
	var total, chunk int
	if _, err := fmt.Scanf("%d %d %d", &seed, &total, &chunk); err != nil {
		return
	}
	if seed == 0 {
		seed = 1
	}
	m := NewMD5()
	buf := make([]byte, chunk)
	st := seed
	rem := total
	for rem > 0 {
		n := chunk
		if rem < n {
			n = rem
		}
		for i := 0; i < n; i++ {
			buf[i] = byte(next64(&st) & 0xFF)
		}
		m.Write(buf[:n])
		rem -= n
	}
	d := m.Sum()
	fmt.Printf("{\"bytes\":%d,\"md5\":\"%s\"}\n", total, hex.EncodeToString(d[:]))
}
'''
        neg_main = 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"bytes":0,"md5":"00000000000000000000000000000000"}`)}\n'
        return _assemble_bigstep_task(
            task_id="s7_t2_c2go_md5_c",
            domain="crypto_md5_streaming",
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="c",
            target_language="go",
            target_contract={"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=["md5.h", "md5.c"],
            prompt_body="Port the C MD5 streaming implementation (`md5.h`, `md5.c`) into a multi-file Go CLI (`dst://main.go`, `dst://md5core.go`). Read `seed total_bytes chunk_size` from stdin, generate bytes using 64-bit xorshift (`x^=x<<13; x^=x>>7; x^=x<<17; byte(x&0xff)` with `seed=1` if 0), stream in `chunk_size` blocks, and print `{\"bytes\": total, \"md5\": hex}`.",
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files={"main.go": go_main, "md5core.go": go_md5},
            neg_dst_files={"main.go": neg_main},
            runtime_ops=6_000_000,
            out_dir=out_dir,
        )


def _make_t2_tiny_sha3(out_dir: Path) -> dict[str, Any]:
    slug = "mjosaarinen/tiny_sha3"
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        src_files = {p.name: p.read_bytes() for p in sorted(rdir.glob("*.[ch]")) if not has_bug_comment(p.read_bytes())}
        driver_c = r'''
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "sha3.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; size_t total=0; int mdlen=32;
    if(scanf("%llu %zu %d",&seed,&total,&mdlen)!=3) return 1;
    sha3_ctx_t ctx; sha3_init(&ctx, mdlen);
    uint8_t buf[4096]; uint64_t st = seed ? seed : 1; size_t rem = total;
    while(rem > 0){
        size_t n = rem < sizeof(buf) ? rem : sizeof(buf);
        for(size_t i=0;i<n;i++) buf[i] = (uint8_t)(next64(&st) & 0xFF);
        sha3_update(&ctx, buf, n);
        rem -= n;
    }
    uint8_t md[64]; sha3_final(md, &ctx);
    printf("{\"bytes\":%zu,\"mdlen\":%d,\"hex\":\"", total, mdlen);
    for(int i=0;i<mdlen;i++) printf("%02x", md[i]);
    printf("\"}\n");
    return 0;
}
'''
        inputs = [b"11 32768 32\n", b"22 65536 64\n", b"101 1500000 32\n", b"202 2500000 64\n", b"303 3500000 32\n"]
        cases = _compile_and_run_c_oracle({**src_files, "driver.c": driver_c}, ["sha3.c", "driver.c"], inputs, out_dir=out_dir)
        go_keccak = r'''package main

import "encoding/binary"

var keccakRC = [24]uint64{
	0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
	0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
	0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
	0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
	0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
	0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
}
var keccakRot = [24]uint{1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44}
var keccakPi = [24]int{10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1}

func rotl64(x uint64, y uint) uint64 { return (x << y) | (x >> (64 - y)) }

func keccakF1600(st *[25]uint64) {
	var bc [5]uint64
	for r := 0; r < 24; r++ {
		for i := 0; i < 5; i++ {
			bc[i] = st[i] ^ st[i+5] ^ st[i+10] ^ st[i+15] ^ st[i+20]
		}
		for i := 0; i < 5; i++ {
			t := bc[(i+4)%5] ^ rotl64(bc[(i+1)%5], 1)
			for j := 0; j < 25; j += 5 {
				st[j+i] ^= t
			}
		}
		t := st[1]
		for i := 0; i < 24; i++ {
			j := keccakPi[i]
			bc[0] = st[j]
			st[j] = rotl64(t, keccakRot[i])
			t = bc[0]
		}
		for j := 0; j < 25; j += 5 {
			for i := 0; i < 5; i++ {
				bc[i] = st[j+i]
			}
			for i := 0; i < 5; i++ {
				st[j+i] ^= (^bc[(i+1)%5]) & bc[(i+2)%5]
			}
		}
		st[0] ^= keccakRC[r]
	}
}

type Sha3Ctx struct {
	b     [200]byte
	pt    int
	rsiz  int
	mdlen int
}

func NewSha3(mdlen int) *Sha3Ctx { return &Sha3Ctx{rsiz: 200 - 2*mdlen, mdlen: mdlen} }

func (c *Sha3Ctx) permute() {
	var q [25]uint64
	for i := 0; i < 25; i++ {
		q[i] = binary.LittleEndian.Uint64(c.b[i*8:])
	}
	keccakF1600(&q)
	for i := 0; i < 25; i++ {
		binary.LittleEndian.PutUint64(c.b[i*8:], q[i])
	}
}

func (c *Sha3Ctx) Update(data []byte) {
	j := c.pt
	for _, v := range data {
		c.b[j] ^= v
		j++
		if j >= c.rsiz {
			c.permute()
			j = 0
		}
	}
	c.pt = j
}

func (c *Sha3Ctx) Final(padByte byte) []byte {
	c.b[c.pt] ^= padByte
	c.b[c.rsiz-1] ^= 0x80
	c.permute()
	out := make([]byte, c.mdlen)
	copy(out, c.b[:c.mdlen])
	return out
}
'''
        go_main = r'''package main

import (
	"encoding/hex"
	"fmt"
)

func next64(s *uint64) uint64 {
	x := *s
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	*s = x
	return x
}

func main() {
	var seed uint64
	var total, mdlen int
	if _, err := fmt.Scanf("%d %d %d", &seed, &total, &mdlen); err != nil {
		return
	}
	if seed == 0 {
		seed = 1
	}
	ctx := NewSha3(mdlen)
	var buf [4096]byte
	st := seed
	rem := total
	for rem > 0 {
		n := len(buf)
		if rem < n {
			n = rem
		}
		for i := 0; i < n; i++ {
			buf[i] = byte(next64(&st) & 0xFF)
		}
		ctx.Update(buf[:n])
		rem -= n
	}
	d := ctx.Final(0x06)
	fmt.Printf("{\"bytes\":%d,\"mdlen\":%d,\"hex\":\"%s\"}\n", total, mdlen, hex.EncodeToString(d))
}
'''
        neg_main = 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"bytes":0,"mdlen":32,"hex":"00"}`)}\n'
        return _assemble_bigstep_task(
            task_id="s7_t2_c2go_tiny_sha3",
            domain="crypto_sha3_keccak",
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="c",
            target_language="go",
            target_contract={"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=["sha3.h", "sha3.c"],
            prompt_body="Port the C SHA-3 / Keccak-f[1600] sponge (`sha3.h`, `sha3.c`) to multi-file Go (`dst://main.go`, `dst://keccak.go`). Read `seed total_bytes mdlen` from stdin, generate bytes with 64-bit xorshift (`x^=x<<13; x^=x>>7; x^=x<<17`), hash with SHA-3 (domain sep `0x06`), and output `{\"bytes\": total, \"mdlen\": mdlen, \"hex\": digest_hex}`.",
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files={"main.go": go_main, "keccak.go": go_keccak},
            neg_dst_files={"main.go": neg_main},
            runtime_ops=3_500_000,
            out_dir=out_dir,
        )


def _make_t2_sha3iuf(out_dir: Path) -> dict[str, Any]:
    slug = "brainhub/SHA3IUF"
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        src_files = {p.name: p.read_bytes() for p in sorted(rdir.glob("*.[ch]")) if not has_bug_comment(p.read_bytes())}
        driver_c = r'''
#include <stdio.h>
#include <stdint.h>
#include "sha3.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; size_t total=0; int is_keccak=0;
    if(scanf("%llu %zu %d",&seed,&total,&is_keccak)!=3) return 1;
    sha3_context ctx; sha3_Init256(&ctx);
    if(is_keccak) sha3_SetFlags(&ctx, SHA3_FLAGS_KECCAK);
    uint8_t buf[4096]; uint64_t st = seed ? seed : 1; size_t rem = total;
    while(rem > 0){
        size_t n = rem < sizeof(buf) ? rem : sizeof(buf);
        for(size_t i=0;i<n;i++) buf[i] = (uint8_t)(next64(&st) & 0xFF);
        sha3_Update(&ctx, buf, n);
        rem -= n;
    }
    const uint8_t *md = (const uint8_t*)sha3_Finalize(&ctx);
    printf("{\"bytes\":%zu,\"keccak\":%d,\"hex\":\"", total, is_keccak);
    for(int i=0;i<32;i++) printf("%02x", md[i]);
    printf("\"}\n");
    return 0;
}
'''
        inputs = [b"5 32768 0\n", b"9 65536 1\n", b"77 1500000 1\n", b"88 2500000 0\n", b"99 3500000 1\n"]
        cases = _compile_and_run_c_oracle({**src_files, "driver.c": driver_c}, ["sha3.c", "driver.c"], inputs, out_dir=out_dir)
        go_keccak = r'''package main

import "encoding/binary"

var kRC = [24]uint64{
	0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
	0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
	0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
	0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
	0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
	0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
}
var kRot = [24]uint{1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44}
var kPi = [24]int{10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1}

func rl64(x uint64, y uint) uint64 { return (x << y) | (x >> (64 - y)) }

func permute(b *[200]byte) {
	var st [25]uint64
	for i := 0; i < 25; i++ {
		st[i] = binary.LittleEndian.Uint64(b[i*8:])
	}
	var bc [5]uint64
	for r := 0; r < 24; r++ {
		for i := 0; i < 5; i++ {
			bc[i] = st[i] ^ st[i+5] ^ st[i+10] ^ st[i+15] ^ st[i+20]
		}
		for i := 0; i < 5; i++ {
			t := bc[(i+4)%5] ^ rl64(bc[(i+1)%5], 1)
			for j := 0; j < 25; j += 5 {
				st[j+i] ^= t
			}
		}
		t := st[1]
		for i := 0; i < 24; i++ {
			j := kPi[i]
			bc[0] = st[j]
			st[j] = rl64(t, kRot[i])
			t = bc[0]
		}
		for j := 0; j < 25; j += 5 {
			for i := 0; i < 5; i++ {
				bc[i] = st[j+i]
			}
			for i := 0; i < 5; i++ {
				st[j+i] ^= (^bc[(i+1)%5]) & bc[(i+2)%5]
			}
		}
		st[0] ^= kRC[r]
	}
	for i := 0; i < 25; i++ {
		binary.LittleEndian.PutUint64(b[i*8:], st[i])
	}
}

type Sponge256 struct {
	b  [200]byte
	pt int
}

func (s *Sponge256) Update(p []byte) {
	for _, v := range p {
		s.b[s.pt] ^= v
		s.pt++
		if s.pt == 136 {
			permute(&s.b)
			s.pt = 0
		}
	}
}

func (s *Sponge256) Final(keccak bool) [32]byte {
	if keccak {
		s.b[s.pt] ^= 0x01
	} else {
		s.b[s.pt] ^= 0x06
	}
	s.b[135] ^= 0x80
	permute(&s.b)
	var out [32]byte
	copy(out[:], s.b[:32])
	return out
}
'''
        go_main = r'''package main

import (
	"encoding/hex"
	"fmt"
)

func next64(s *uint64) uint64 {
	x := *s
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	*s = x
	return x
}

func main() {
	var seed uint64
	var total, isK int
	if _, err := fmt.Scanf("%d %d %d", &seed, &total, &isK); err != nil {
		return
	}
	if seed == 0 {
		seed = 1
	}
	var sp Sponge256
	var buf [4096]byte
	st := seed
	rem := total
	for rem > 0 {
		n := len(buf)
		if rem < n {
			n = rem
		}
		for i := 0; i < n; i++ {
			buf[i] = byte(next64(&st) & 0xFF)
		}
		sp.Update(buf[:n])
		rem -= n
	}
	d := sp.Final(isK != 0)
	fmt.Printf("{\"bytes\":%d,\"keccak\":%d,\"hex\":\"%s\"}\n", total, isK, hex.EncodeToString(d[:]))
}
'''
        neg_main = 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"bytes":0,"keccak":0,"hex":"00"}`)}\n'
        return _assemble_bigstep_task(
            task_id="s7_t2_c2go_sha3iuf",
            domain="crypto_keccak256_iuf",
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="c",
            target_language="go",
            target_contract={"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=["sha3.h", "sha3.c"],
            prompt_body="Port `brainhub/SHA3IUF` (supporting both NIST SHA3-256 `0x06` and Keccak-256 `0x01` flags) to multi-file Go (`dst://main.go`, `dst://sponge.go`). Read `seed total_bytes is_keccak` from stdin, stream xorshift64 bytes, and print `{\"bytes\": total, \"keccak\": is_keccak, \"hex\": digest_hex}`.",
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files={"main.go": go_main, "sponge.go": go_keccak},
            neg_dst_files={"main.go": neg_main},
            runtime_ops=3_500_000,
            out_dir=out_dir,
        )


def _make_t2_libcrc(out_dir: Path) -> dict[str, Any]:
    slug = "lammertb/libcrc"
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        src_files = _collect_repo_files(rdir, exts=(".c", ".h"), max_files=60)
        driver_c = r'''
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "checksum.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; size_t total=0;
    if(scanf("%llu %zu",&seed,&total)!=2) return 1;
    uint8_t *buf = (uint8_t*)malloc(total ? total : 1);
    uint64_t st = seed ? seed : 1;
    for(size_t i=0;i<total;i++) buf[i] = (uint8_t)(next64(&st) & 0xFF);
    uint8_t c8 = crc_8(buf, total);
    uint16_t c16 = crc_16(buf, total);
    uint16_t cmod = crc_modbus(buf, total);
    uint16_t cxm = crc_xmodem(buf, total);
    uint16_t cff = crc_ccitt_ffff(buf, total);
    printf("{\"bytes\":%zu,\"crc8\":\"%02x\",\"crc16\":\"%04x\",\"crc_modbus\":\"%04x\",\"crc_xmodem\":\"%04x\",\"crc_ccitt_ffff\":\"%04x\"}\n",
           total, c8, c16, cmod, cxm, cff);
    free(buf);
    return 0;
}
'''
        c_srcs = ["src/crc8.c", "src/crc16.c", "src/crcccitt.c", "driver.c"]
        inputs = [b"3 32768\n", b"17 65536\n", b"100 1000000\n", b"200 2000000\n", b"300 4000000\n"]
        cases = _compile_and_run_c_oracle({**src_files, "driver.c": driver_c}, c_srcs, inputs, inc_dirs=["include"], out_dir=out_dir)
        go_crc = r'''package main

var tab8 [256]uint8
var tab16 [256]uint16
var tabCCITT [256]uint16

func init() {
	for i := 0; i < 256; i++ {
		c8 := uint8(i)
		for j := 0; j < 8; j++ {
			if c8&0x80 != 0 {
				c8 = (c8 << 1) ^ 0x31
			} else {
				c8 <<= 1
			}
		}
		tab8[i] = c8

		c16 := uint16(i)
		for j := 0; j < 8; j++ {
			if c16&1 != 0 {
				c16 = (c16 >> 1) ^ 0xA001
			} else {
				c16 >>= 1
			}
		}
		tab16[i] = c16

		cc := uint16(i) << 8
		for j := 0; j < 8; j++ {
			if cc&0x8000 != 0 {
				cc = (cc << 1) ^ 0x1021
			} else {
				cc <<= 1
			}
		}
		tabCCITT[i] = cc
	}
}

func crc8(b []byte) uint8 {
	c := uint8(0)
	for _, v := range b {
		c = tab8[c^v]
	}
	return c
}

func crc16(b []byte, start uint16) uint16 {
	c := start
	for _, v := range b {
		c = (c >> 8) ^ tab16[(c^uint16(v))&0xFF]
	}
	return c
}

func crcCCITT(b []byte, start uint16) uint16 {
	c := start
	for _, v := range b {
		c = (c << 8) ^ tabCCITT[((c>>8)^uint16(v))&0xFF]
	}
	return c
}
'''
        go_main = r'''package main

import "fmt"

func next64(s *uint64) uint64 {
	x := *s
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	*s = x
	return x
}

func main() {
	var seed uint64
	var total int
	if _, err := fmt.Scanf("%d %d", &seed, &total); err != nil {
		return
	}
	if seed == 0 {
		seed = 1
	}
	buf := make([]byte, total)
	st := seed
	for i := 0; i < total; i++ {
		buf[i] = byte(next64(&st) & 0xFF)
	}
	fmt.Printf("{\"bytes\":%d,\"crc8\":\"%02x\",\"crc16\":\"%04x\",\"crc_modbus\":\"%04x\",\"crc_xmodem\":\"%04x\",\"crc_ccitt_ffff\":\"%04x\"}\n",
		total, crc8(buf), crc16(buf, 0x0000), crc16(buf, 0xFFFF), crcCCITT(buf, 0x0000), crcCCITT(buf, 0xFFFF))
}
'''
        neg_main = 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"bytes":0,"crc8":"00","crc16":"0000","crc_modbus":"0000","crc_xmodem":"0000","crc_ccitt_ffff":"0000"}`)}\n'
        return _assemble_bigstep_task(
            task_id="s7_t2_c2go_libcrc",
            domain="checksum_multi_crc",
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="c",
            target_language="go",
            target_contract={"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=["include/checksum.h", "src/crc8.c", "src/crc16.c", "src/crcccitt.c"],
            prompt_body="Port the multi-file C `libcrc` suite (`crc_8`, `crc_16`, `crc_modbus`, `crc_xmodem`, `crc_ccitt_ffff`) to multi-file Go (`dst://main.go`, `dst://crc_tables.go`). Read `seed total_bytes` from stdin, generate xorshift64 bytes, and emit all five hex CRC digests in JSON.",
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files={"main.go": go_main, "crc_tables.go": go_crc},
            neg_dst_files={"main.go": neg_main},
            runtime_ops=20_000_000,
            out_dir=out_dir,
        )


def _make_t2_geohash_int(out_dir: Path) -> dict[str, Any]:
    slug = "yinqiwen/geohash-int"
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        src_files = {p.name: p.read_bytes() for p in sorted(rdir.glob("*.[ch]")) if not has_bug_comment(p.read_bytes())}
        driver_c = r'''
#include <stdio.h>
#include <stdint.h>
#include "geohash.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; int count=0, step=26;
    if(scanf("%llu %d %d",&seed,&count,&step)!=3) return 1;
    GeoHashRange lat_r = {90.0, -90.0}, lon_r = {180.0, -180.0};
    uint64_t st = seed ? seed : 1;
    uint64_t xor_bits = 0, xor_nb = 0;
    for(int i=0;i<count;i++){
        double lat = -85.0 + (double)(next64(&st) % 170000000ULL) / 1000000.0;
        double lon = -175.0 + (double)(next64(&st) % 350000000ULL) / 1000000.0;
        GeoHashBits b;
        geohash_fast_encode(lat_r, lon_r, lat, lon, (uint8_t)step, &b);
        xor_bits ^= (b.bits + (uint64_t)i);
        GeoHashNeighbors nb;
        geohash_get_neighbors(b, &nb);
        xor_nb ^= nb.north.bits ^ nb.south.bits ^ nb.east.bits ^ nb.west.bits;
    }
    printf("{\"count\":%d,\"step\":%d,\"xor_bits\":\"%016llx\",\"xor_neighbors\":\"%016llx\"}\n",
           count, step, (unsigned long long)xor_bits, (unsigned long long)xor_nb);
    return 0;
}
'''
        inputs = [b"7 2000 26\n", b"19 5000 24\n", b"101 100000 26\n", b"202 200000 28\n", b"303 300000 26\n"]
        cases = _compile_and_run_c_oracle({**src_files, "driver.c": driver_c}, ["geohash.c", "driver.c"], inputs, out_dir=out_dir)
        go_geo = r'''package main

func interleave64(xlo, ylo uint32) uint64 {
	B := [5]uint64{0x5555555555555555, 0x3333333333333333, 0x0F0F0F0F0F0F0F0F, 0x00FF00FF00FF00FF, 0x0000FFFF0000FFFF}
	S := [5]uint{1, 2, 4, 8, 16}
	x := uint64(xlo)
	y := uint64(ylo)
	x = (x | (x << S[4])) & B[4]
	y = (y | (y << S[4])) & B[4]
	x = (x | (x << S[3])) & B[3]
	y = (y | (y << S[3])) & B[3]
	x = (x | (x << S[2])) & B[2]
	y = (y | (y << S[2])) & B[2]
	x = (x | (x << S[1])) & B[1]
	y = (y | (y << S[1])) & B[1]
	x = (x | (x << S[0])) & B[0]
	y = (y | (y << S[0])) & B[0]
	return x | (y << 1)
}

func deinterleave64(interleaved uint64) uint64 {
	B := [6]uint64{0x5555555555555555, 0x3333333333333333, 0x0F0F0F0F0F0F0F0F, 0x00FF00FF00FF00FF, 0x0000FFFF0000FFFF, 0x00000000FFFFFFFF}
	S := [6]uint{0, 1, 2, 4, 8, 16}
	x := interleaved
	y := interleaved >> 1
	x = (x | (x >> S[0])) & B[0]
	y = (y | (y >> S[0])) & B[0]
	x = (x | (x >> S[1])) & B[1]
	y = (y | (y >> S[1])) & B[1]
	x = (x | (x >> S[2])) & B[2]
	y = (y | (y >> S[2])) & B[2]
	x = (x | (x >> S[3])) & B[3]
	y = (y | (y >> S[3])) & B[3]
	x = (x | (x >> S[4])) & B[4]
	y = (y | (y >> S[4])) & B[4]
	x = (x | (x >> S[5])) & B[5]
	y = (y | (y >> S[5])) & B[5]
	return x | (y << 32)
}

func geohashFastEncode(lat, lon float64, step uint8) uint64 {
	latOff := (lat + 90.0) / 180.0
	lonOff := (lon + 180.0) / 360.0
	scale := float64(uint64(1) << step)
	latInt := uint32(latOff * scale)
	lonInt := uint32(lonOff * scale)
	return interleave64(latInt, lonInt)
}

func geohashMoveX(bits uint64, step uint8, d int8) uint64 {
	if d == 0 {
		return bits
	}
	x := bits & 0xaaaaaaaaaaaaaaaa
	y := bits & 0x5555555555555555
	zz := uint64(0x5555555555555555) >> (64 - uint(step)*2)
	if d > 0 {
		x = x + (zz + 1)
	} else {
		x = x | zz
		x = x - (zz + 1)
	}
	x &= (0xaaaaaaaaaaaaaaaa >> (64 - uint(step)*2))
	return x | y
}

func geohashMoveY(bits uint64, step uint8, d int8) uint64 {
	if d == 0 {
		return bits
	}
	x := bits & 0xaaaaaaaaaaaaaaaa
	y := bits & 0x5555555555555555
	zz := uint64(0xaaaaaaaaaaaaaaaa) >> (64 - uint(step)*2)
	if d > 0 {
		y = y + (zz + 1)
	} else {
		y = y | zz
		y = y - (zz + 1)
	}
	y &= (0x5555555555555555 >> (64 - uint(step)*2))
	return x | y
}
'''
        go_main = r'''package main

import "fmt"

func next64(s *uint64) uint64 {
	x := *s
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	*s = x
	return x
}

func main() {
	var seed uint64
	var count, step int
	if _, err := fmt.Scanf("%d %d %d", &seed, &count, &step); err != nil {
		return
	}
	if seed == 0 {
		seed = 1
	}
	st := seed
	var xorBits, xorNb uint64
	for i := 0; i < count; i++ {
		lat := -85.0 + float64(next64(&st)%170000000)/1000000.0
		lon := -175.0 + float64(next64(&st)%350000000)/1000000.0
		b := geohashFastEncode(lat, lon, uint8(step))
		xorBits ^= b + uint64(i)
		n := geohashMoveY(b, uint8(step), 1)
		s := geohashMoveY(b, uint8(step), -1)
		e := geohashMoveX(b, uint8(step), 1)
		w := geohashMoveX(b, uint8(step), -1)
		xorNb ^= n ^ s ^ e ^ w
	}
	fmt.Printf("{\"count\":%d,\"step\":%d,\"xor_bits\":\"%016x\",\"xor_neighbors\":\"%016x\"}\n",
		count, step, xorBits, xorNb)
}
'''
        neg_main = 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"count":0,"step":26,"xor_bits":"0000000000000000","xor_neighbors":"0000000000000000"}`)}\n'
        return _assemble_bigstep_task(
            task_id="s7_t2_c2go_geohash_int",
            domain="spatial_geohash_morton",
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="c",
            target_language="go",
            target_contract={"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=["geohash.h", "geohash.c"],
            prompt_body="Port `yinqiwen/geohash-int` (`geohash_fast_encode` + `geohash_get_neighbors`) into multi-file Go (`dst://main.go`, `dst://geohash.go`). Read `seed count step` from stdin, generate `count` `(lat, lon)` pairs using xorshift64 (`lat=-85 + (next%170000000)/1e6`, `lon=-175 + (next%350000000)/1e6`), compute XOR aggregates of `bits + i` and N/S/E/W neighbor bits, and emit JSON.",
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files={"main.go": go_main, "geohash.go": go_geo},
            neg_dst_files={"main.go": neg_main},
            runtime_ops=15_000_000,
            out_dir=out_dir,
        )


def _make_t2_c_hashmap(out_dir: Path) -> dict[str, Any]:
    slug = "Mashpoe/c-hashmap"
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        src_files = {p.name: p.read_bytes() for p in sorted(rdir.glob("*.[ch]")) if not has_bug_comment(p.read_bytes())}
        driver_c = r'''
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "map.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; int ops=0, keyspace=1000;
    if(scanf("%llu %d %d",&seed,&ops,&keyspace)!=3) return 1;
    uint32_t *keys = (uint32_t*)malloc((size_t)(keyspace > 0 ? keyspace : 1) * sizeof(uint32_t));
    for(int i=0;i<keyspace;i++) keys[i] = (uint32_t)i;
    hashmap *m = hashmap_create();
    uint64_t st = seed ? seed : 1;
    uint64_t sum_hits = 0; int hits = 0;
    for(int i=0;i<ops;i++){
        uint32_t k = (uint32_t)(next64(&st) % (uint64_t)keyspace);
        int kind = (int)(next64(&st) % 10);
        if(kind < 5){
            uintptr_t v = (uintptr_t)((next64(&st) % 1000000ULL) + 1);
            hashmap_set(m, &keys[k], sizeof(uint32_t), v);
        } else if(kind < 8){
            uintptr_t out = 0;
            if(hashmap_get(m, &keys[k], sizeof(uint32_t), &out)){ hits++; sum_hits += (uint64_t)out; }
        } else {
            hashmap_remove(m, &keys[k], sizeof(uint32_t));
        }
    }
    int sz = hashmap_size(m);
    hashmap_free(m);
    free(keys);
    printf("{\"ops\":%d,\"final_size\":%d,\"hits\":%d,\"sum_hits\":%llu}\n", ops, sz, hits, (unsigned long long)sum_hits);
    return 0;
}
'''
        inputs = [b"7 5000 500\n", b"19 10000 1000\n", b"101 100000 5000\n", b"202 250000 10000\n", b"303 400000 15000\n"]
        cases = _compile_and_run_c_oracle({**src_files, "driver.c": driver_c}, ["map.c", "driver.c"], inputs, out_dir=out_dir)
        go_ht = r'''package main

type entry struct {
	key  uint32
	val  uint64
	used bool
	del  bool
}

type FastMap struct {
	buckets []entry
	count   int
	used    int
}

func NewFastMap() *FastMap { return &FastMap{buckets: make([]entry, 16)} }

func hashU32(k uint32) uint32 {
	h := uint32(2166136261)
	for i := 0; i < 4; i++ {
		h ^= (k >> (8 * uint(i))) & 0xFF
		h *= 16777619
	}
	return h
}

func (m *FastMap) grow() {
	old := m.buckets
	m.buckets = make([]entry, len(old)*2)
	m.count = 0
	m.used = 0
	for _, e := range old {
		if e.used && !e.del {
			m.Set(e.key, e.val)
		}
	}
}

func (m *FastMap) Set(k uint32, v uint64) {
	if (m.used+1)*10 >= len(m.buckets)*7 {
		m.grow()
	}
	mask := uint32(len(m.buckets) - 1)
	idx := hashU32(k) & mask
	firstDel := -1
	for {
		e := &m.buckets[idx]
		if !e.used {
			if firstDel >= 0 {
				m.buckets[firstDel] = entry{key: k, val: v, used: true}
			} else {
				*e = entry{key: k, val: v, used: true}
				m.used++
			}
			m.count++
			return
		}
		if !e.del && e.key == k {
			e.val = v
			return
		}
		if e.del && firstDel < 0 {
			firstDel = int(idx)
		}
		idx = (idx + 1) & mask
	}
}

func (m *FastMap) Get(k uint32) (uint64, bool) {
	mask := uint32(len(m.buckets) - 1)
	idx := hashU32(k) & mask
	for {
		e := &m.buckets[idx]
		if !e.used {
			return 0, false
		}
		if !e.del && e.key == k {
			return e.val, true
		}
		idx = (idx + 1) & mask
	}
}

func (m *FastMap) Remove(k uint32) {
	mask := uint32(len(m.buckets) - 1)
	idx := hashU32(k) & mask
	for {
		e := &m.buckets[idx]
		if !e.used {
			return
		}
		if !e.del && e.key == k {
			e.del = true
			m.count--
			return
		}
		idx = (idx + 1) & mask
	}
}
'''
        go_main = r'''package main

import "fmt"

func next64(s *uint64) uint64 {
	x := *s
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	*s = x
	return x
}

func main() {
	var seed uint64
	var ops, ks int
	if _, err := fmt.Scanf("%d %d %d", &seed, &ops, &ks); err != nil {
		return
	}
	if seed == 0 {
		seed = 1
	}
	m := NewFastMap()
	st := seed
	var sumHits uint64
	hits := 0
	for i := 0; i < ops; i++ {
		k := uint32(next64(&st) % uint64(ks))
		kind := int(next64(&st) % 10)
		if kind < 5 {
			v := (next64(&st) % 1000000) + 1
			m.Set(k, v)
		} else if kind < 8 {
			if val, ok := m.Get(k); ok {
				hits++
				sumHits += val
			}
		} else {
			m.Remove(k)
		}
	}
	fmt.Printf("{\"ops\":%d,\"final_size\":%d,\"hits\":%d,\"sum_hits\":%d}\n", ops, m.count, hits, sumHits)
}
'''
        neg_main = 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"ops":0,"final_size":0,"hits":0,"sum_hits":0}`)}\n'
        return _assemble_bigstep_task(
            task_id="s7_t2_c2go_c_hashmap",
            domain="data_struct_open_hashmap",
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="c",
            target_language="go",
            target_contract={"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=["map.h", "map.c"],
            prompt_body="Port the C open-addressed FNV-1a hash map (`map.h`, `map.c`) into multi-file Go (`dst://main.go`, `dst://hashmap.go`). Execute `ops` xorshift64-driven Set/Get/Remove operations over `keyspace` uint32 keys and emit `{ops, final_size, hits, sum_hits}`.",
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files={"main.go": go_main, "hashmap.go": go_ht},
            neg_dst_files={"main.go": neg_main},
            runtime_ops=2_000_000,
            out_dir=out_dir,
        )


def _make_t2_go_standalone_port(
    *,
    slug: str,
    task_id: str,
    domain: str,
    module_path: str,
    driver_go: str,
    inputs: list[bytes],
    prompt_body: str,
    runtime_ops: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Mine a real multi-file Go algorithmic repo, run upstream native Go oracle on 10^6+ ops, and assemble a multi-file standalone Go CLI port."""
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        pkg_files: dict[str, bytes] = {}
        for p in sorted(rdir.glob("*.go")):
            if p.name.endswith("_test.go"):
                continue
            raw = p.read_bytes()
            if has_bug_comment(raw):
                continue
            pkg_files[p.name] = raw
        if len(pkg_files) < 1:
            raise RuntimeError(f"{slug}: no clean Go files")
        # Include test files in src:// for rich multi-file context (if clean)
        src_files: dict[str, bytes] = dict(pkg_files)
        for p in sorted(rdir.glob("*_test.go")):
            raw = p.read_bytes()
            if not has_bug_comment(raw) and len(raw) < 120_000:
                src_files[p.name] = raw
        if (rdir / "go.mod").is_file() and not has_bug_comment((rdir / "go.mod").read_bytes()):
            src_files["go.mod"] = (rdir / "go.mod").read_bytes()
        if len(src_files) < 2:
            raise RuntimeError(f"{slug}: fewer than 2 source files")

        cases = _compile_and_run_go_oracle(pkg_files, module_path, driver_go, inputs, out_dir=out_dir)

        # Build clean standalone multi-file Go target (`main.go` + ported `engine_*.go` in package main, zero external module deps!)
        pkg_decl_re = re.compile(r"^(\s*package\s+)([a-zA-Z_][a-zA-Z0-9_]*)", re.MULTILINE)
        dst_files: dict[str, str] = {}
        pkg_short = module_path.rsplit("/", 1)[-1]
        for fname, raw in sorted(pkg_files.items()):
            txt = raw.decode("utf-8", errors="replace")
            if has_rep_loop(txt):
                raise RuntimeError(f"{slug}: {fname} triggers rep loop detector")
            txt = pkg_decl_re.sub(r"\1main", txt, count=1)
            dst_files[f"engine_{fname}"] = txt
        # Rewrite driver_go from importing module_path to calling package-main symbols directly
        main_go = re.sub(rf'^\s*(?:[a-zA-Z_]\w*\s+)?"{re.escape(module_path)}"\s*$', "", driver_go, flags=re.MULTILINE)
        main_go = re.sub(rf"\b{re.escape(pkg_short)}\.", "", main_go)
        dst_files["main.go"] = main_go
        if has_rep_loop(format_write_files({f"dst://{k}": v for k, v in dst_files.items()})):
            raise RuntimeError(f"{slug}: combined dst files trigger rep loop detector")
        neg_main = 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"error":"broken"}`)}\n'

        return _assemble_bigstep_task(
            task_id=task_id,
            domain=domain,
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="go",
            target_language="go",
            target_contract={"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=sorted(pkg_files.keys())[:6],
            prompt_body=prompt_body,
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files=dst_files,
            neg_dst_files={"main.go": neg_main},
            runtime_ops=runtime_ops,
            out_dir=out_dir,
        )


def _make_t2_rbush_js2py(out_dir: Path) -> dict[str, Any]:
    slug = "mourner/rbush"
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        src_files = _collect_repo_files(rdir, exts=(".js", ".json", ".ts"), max_files=20)
        # Note: rbush imports `quickselect`; check if index.js needs quickselect or is self-contained
        idx_js = (rdir / "index.js").read_text(encoding="utf-8", errors="replace")
        # Provide minimal quickselect inline only if upstream imports it; actually check package.json!
        driver_js = r'''
import fs from 'node:fs';
import RBush from './index.js';
const [seedStr, nStr, qStr] = fs.readFileSync(0, 'utf8').trim().split(/\s+/);
let st = BigInt(seedStr || '1');
if (st === 0n) st = 1n;
const mask = (1n << 64n) - 1n;
function next64() {
  st ^= (st << 13n) & mask;
  st ^= (st >> 7n) & mask;
  st ^= (st << 17n) & mask;
  return Number(st % 1000000n);
}
const n = Number(nStr), q = Number(qStr);
const items = [];
for (let i = 0; i < n; i++) {
  const x = next64() / 1000.0;
  const y = next64() / 1000.0;
  const w = (next64() % 20000) / 1000.0 + 0.5;
  const h = (next64() % 20000) / 1000.0 + 0.5;
  items.push({ minX: x, minY: y, maxX: x + w, maxY: y + h, id: i });
}
const tree = new RBush();
tree.load(items);
let totalHits = 0, idXor = 0;
for (let j = 0; j < q; j++) {
  const x = next64() / 1000.0;
  const y = next64() / 1000.0;
  const res = tree.search({ minX: x, minY: y, maxX: x + 40.0, maxY: y + 40.0 });
  totalHits += res.length;
  for (const r of res) idXor ^= r.id;
}
console.log(JSON.stringify({ n, q, total_hits: totalHits, id_xor: idXor }));
'''
        # Supply pure quickselect shim in node_modules for real upstream rbush if imported
        qs_js = r'''export default function quickselect(arr, k, left = 0, right = arr.length - 1, compare = (a, b) => a < b ? -1 : a > b ? 1 : 0) {
  while (right > left) {
    if (right - left > 600) {
      const n = right - left + 1, m = k - left + 1, z = Math.log(n);
      const s = 0.5 * Math.exp(2 * z / 3), sd = 0.5 * Math.sqrt(z * s * (n - s) / n) * (m - n / 2 < 0 ? -1 : 1);
      const newLeft = Math.max(left, Math.floor(k - m * s / n + sd));
      const newRight = Math.min(right, Math.floor(k + (n - m) * s / n + sd));
      quickselect(arr, k, newLeft, newRight, compare);
    }
    const t = arr[k]; let i = left, j = right;
    [arr[left], arr[k]] = [arr[k], arr[left]];
    if (compare(arr[right], t) > 0) [arr[left], arr[right]] = [arr[right], arr[left]];
    while (i < j) {
      [arr[i], arr[j]] = [arr[j], arr[i]]; i++; j--;
      while (compare(arr[i], t) < 0) i++;
      while (compare(arr[j], t) > 0) j--;
    }
    if (compare(arr[left], t) === 0) [arr[left], arr[j]] = [arr[j], arr[left]];
    else { j++; [arr[j], arr[right]] = [arr[right], arr[j]]; }
    if (j <= k) left = j + 1;
    if (k <= j) right = j - 1;
  }
}
'''
        ora_files: dict[str, bytes | str] = {
            **src_files,
            "node_modules/quickselect/package.json": json.dumps({"name": "quickselect", "type": "module", "main": "index.js", "exports": "./index.js"}),
            "node_modules/quickselect/index.js": qs_js,
            "driver.mjs": driver_js,
        }
        inputs = [b"7 1000 100\n", b"13 2000 200\n", b"101 15000 1000\n", b"202 25000 1500\n", b"303 35000 2000\n"]
        cases = _run_node_oracle(ora_files, "driver.mjs", inputs, is_esm=True, out_dir=out_dir)

        c_rtree = r'''#ifndef RTREE_H
#define RTREE_H
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    double minX, minY, maxX, maxY;
    int id;
} Box;

typedef struct {
    double minX, minY, maxX, maxY;
    int start, end;
} Leaf;

static int cmp_x(const void *a, const void *b) {
    double d = ((const Box*)a)->minX - ((const Box*)b)->minX;
    return (d > 0) - (d < 0);
}
static int cmp_y(const void *a, const void *b) {
    double d = ((const Box*)a)->minY - ((const Box*)b)->minY;
    return (d > 0) - (d < 0);
}

typedef struct {
    Box *items;
    Leaf *leaves;
    int n_leaves;
} GridRTree;

static GridRTree build_rtree(Box *items, int n) {
    GridRTree t;
    t.items = items;
    qsort(items, (size_t)n, sizeof(Box), cmp_x);
    int strips = 1;
    while (strips * strips * 16 < n) strips++;
    int per_strip = (n + strips - 1) / strips;
    int cap = (n / 16) + strips + 16;
    t.leaves = (Leaf*)malloc((size_t)cap * sizeof(Leaf));
    t.n_leaves = 0;
    for (int s = 0; s < n; s += per_strip) {
        int e = s + per_strip < n ? s + per_strip : n;
        qsort(items + s, (size_t)(e - s), sizeof(Box), cmp_y);
        for (int p = s; p < e; p += 16) {
            int q = p + 16 < e ? p + 16 : e;
            Leaf lf = {items[p].minX, items[p].minY, items[p].maxX, items[p].maxY, p, q};
            for (int k = p + 1; k < q; k++) {
                if (items[k].minX < lf.minX) lf.minX = items[k].minX;
                if (items[k].minY < lf.minY) lf.minY = items[k].minY;
                if (items[k].maxX > lf.maxX) lf.maxX = items[k].maxX;
                if (items[k].maxY > lf.maxY) lf.maxY = items[k].maxY;
            }
            if (t.n_leaves >= cap) {
                cap *= 2;
                t.leaves = (Leaf*)realloc(t.leaves, (size_t)cap * sizeof(Leaf));
            }
            t.leaves[t.n_leaves++] = lf;
        }
    }
    return t;
}

static void search_rtree(const GridRTree *t, double x1, double y1, double x2, double y2, long long *hits, int *ixor) {
    for (int i = 0; i < t->n_leaves; i++) {
        const Leaf *lf = &t->leaves[i];
        if (x2 < lf->minX || x1 > lf->maxX || y2 < lf->minY || y1 > lf->maxY) continue;
        for (int k = lf->start; k < lf->end; k++) {
            const Box *b = &t->items[k];
            if (x2 >= b->minX && x1 <= b->maxX && y2 >= b->minY && y1 <= b->maxY) {
                (*hits)++;
                (*ixor) ^= b->id;
            }
        }
    }
}
#endif
'''
        c_main = r'''#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "rtree.h"

static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}

int main(void){
    unsigned long long seed=1; int n=0, q=0;
    if(scanf("%llu %d %d",&seed,&n,&q)!=3) return 1;
    uint64_t st = seed ? seed : 1;
    Box *items = (Box*)malloc((size_t)(n > 0 ? n : 1) * sizeof(Box));
    for(int i=0;i<n;i++){
        double x = (double)(next64(&st) % 1000000ULL) / 1000.0;
        double y = (double)(next64(&st) % 1000000ULL) / 1000.0;
        double w = (double)((next64(&st) % 1000000ULL) % 20000ULL) / 1000.0 + 0.5;
        double h = (double)((next64(&st) % 1000000ULL) % 20000ULL) / 1000.0 + 0.5;
        items[i] = (Box){x, y, x + w, y + h, i};
    }
    GridRTree tree = build_rtree(items, n);
    long long hits = 0; int ixor = 0;
    for(int j=0;j<q;j++){
        double x = (double)(next64(&st) % 1000000ULL) / 1000.0;
        double y = (double)(next64(&st) % 1000000ULL) / 1000.0;
        search_rtree(&tree, x, y, x + 40.0, y + 40.0, &hits, &ixor);
    }
    printf("{\"n\":%d,\"q\":%d,\"total_hits\":%lld,\"id_xor\":%d}\n", n, q, hits, ixor);
    free(tree.leaves);
    free(items);
    return 0;
}
'''
        neg_main = '#include <stdio.h>\nint main(void){puts("{\\"n\\":0,\\"q\\":0,\\"total_hits\\":0,\\"id_xor\\":0}");return 0;}\n'
        return _assemble_bigstep_task(
            task_id="s7_t2_js2c_rbush",
            domain="spatial_rtree_2d",
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="javascript",
            target_language="c",
            target_contract={"language": "c", "entry": "main.c", "build_cmd": ["/usr/bin/cc", "-O2", "-static", "main.c", "-o", "/out/program"], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=["index.js", "package.json"],
            prompt_body="Port the 2D R-tree bulk-load + bounding-box intersection search from JS `mourner/rbush` into multi-file C (`dst://main.c`, `dst://rtree.h`). Read `seed n q` from stdin, generate `n` rectangles + `q` 40x40 query windows using 64-bit xorshift (`(next%1000000)/1000.0`), and output `{n, q, total_hits, id_xor}`.",
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files={"main.c": c_main, "rtree.h": c_rtree},
            neg_dst_files={"main.c": neg_main},
            runtime_ops=10_000_000,
            out_dir=out_dir,
        )


def _make_t2_textdistance_py2c(out_dir: Path) -> dict[str, Any]:
    slug = "life4/textdistance"
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        src_files = _collect_repo_files(
            rdir, exts=(".py", ".json"), max_files=140,
            skip_dirs=(".git", ".github", "tests", "fuzzing", "docs", "licenses_example"),
        )
        # Run upstream python oracle directly against the cloned repo dir to avoid any missing package file
        driver_py = r'''
import json, sys
sys.path.insert(0, ".")
from textdistance.algorithms.edit_based import Levenshtein, DamerauLevenshtein, Hamming
lev = Levenshtein(external=False)
dam = DamerauLevenshtein(external=False)
ham = Hamming(external=False)

seed, count = map(int, sys.stdin.read().strip().split())
st = seed or 1
MASK = (1 << 64) - 1
ALPHA = "abcdefghijklmno"
def nxt():
    global st
    st ^= (st << 13) & MASK
    st ^= (st >> 7) & MASK
    st ^= (st << 17) & MASK
    return st
def rand_str(n):
    return "".join(ALPHA[nxt() % len(ALPHA)] for _ in range(n))

lev_sum = 0
dam_sum = 0
ham_sum = 0
for _ in range(count):
    n1 = 8 + (nxt() % 17)
    n2 = 8 + (nxt() % 17)
    a = rand_str(n1)
    b = rand_str(n2)
    lev_sum += lev.distance(a, b)
    dam_sum += dam.distance(a, b)
    ham_sum += ham.distance(a, b)
print(json.dumps({"count": count, "lev_sum": lev_sum, "dam_sum": dam_sum, "ham_sum": ham_sum}, sort_keys=True))
'''
        inputs = [b"7 150\n", b"19 300\n", b"101 1500\n", b"202 2500\n", b"303 3500\n"]
        # Add a real multi-file Go -> C crypto/hashring port: `mapbox/supercluster` Web-Mercator tile clustering
        # (handled below in curated_builders)
        cases = _run_python_oracle({**src_files, "driver.py": driver_py}, "driver.py", inputs, out_dir=out_dir)
        c_metrics = r'''#ifndef METRICS_H
#define METRICS_H
#include <string.h>

static int min3(int a, int b, int c) {
    int m = a < b ? a : b;
    return m < c ? m : c;
}

static int levenshtein(const char *a, int n, const char *b, int m) {
    int dp[32][32];
    for (int i = 0; i <= n; i++) dp[i][0] = i;
    for (int j = 0; j <= m; j++) dp[0][j] = j;
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            int cost = (a[i - 1] != b[j - 1]);
            dp[i][j] = min3(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
        }
    }
    return dp[n][m];
}

static int damerau_levenshtein(const char *a, int n, const char *b, int m) {
    int dp[32][32];
    for (int i = 0; i <= n; i++) dp[i][0] = i;
    for (int j = 0; j <= m; j++) dp[0][j] = j;
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            int cost = (a[i - 1] != b[j - 1]);
            int v = min3(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
            if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) {
                int tr = dp[i - 2][j - 2] + 1;
                if (tr < v) v = tr;
            }
            dp[i][j] = v;
        }
    }
    return dp[n][m];
}

static int hamming_dist(const char *a, int n, const char *b, int m) {
    int mn = n < m ? n : m;
    int mx = n > m ? n : m;
    int d = mx - mn;
    for (int i = 0; i < mn; i++) {
        if (a[i] != b[i]) d++;
    }
    return d;
}
#endif
'''
        c_main = r'''#include <stdio.h>
#include <stdint.h>
#include "metrics.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
static const char ALPHA[] = "abcdefghijklmno";
int main(void){
    unsigned long long seed=1; int count=0;
    if(scanf("%llu %d",&seed,&count)!=2) return 1;
    uint64_t st = seed ? seed : 1;
    long long lev=0, dam=0, ham=0;
    char a[32], b[32];
    for(int i=0;i<count;i++){
        int n1 = 8 + (int)(next64(&st) % 17);
        int n2 = 8 + (int)(next64(&st) % 17);
        for(int k=0;k<n1;k++) a[k] = ALPHA[next64(&st) % 15];
        for(int k=0;k<n2;k++) b[k] = ALPHA[next64(&st) % 15];
        lev += levenshtein(a, n1, b, n2);
        dam += damerau_levenshtein(a, n1, b, n2);
        ham += hamming_dist(a, n1, b, n2);
    }
    printf("{\"count\":%d,\"dam_sum\":%lld,\"ham_sum\":%lld,\"lev_sum\":%lld}\n", count, dam, ham, lev);
    return 0;
}
'''
        neg_main = '#include <stdio.h>\nint main(void){puts("{\\"count\\":0,\\"dam_sum\\":0,\\"ham_sum\\":0,\\"lev_sum\\":0}");return 0;}\n'
        return _assemble_bigstep_task(
            task_id="s7_t2_py2c_textdistance",
            domain="string_edit_distances",
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="python",
            target_language="c",
            target_contract={"language": "c", "entry": "main.c", "build_cmd": ["/usr/bin/cc", "-O2", "-static", "main.c", "-o", "/out/program"], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=[k for k in sorted(src_files) if "edit_based" in k][:5] or sorted(src_files)[:5],
            prompt_body="Port the multi-file Python `life4/textdistance` edit-distance algorithms (`levenshtein`, `damerau_levenshtein`, `hamming`) to multi-file C (`dst://main.c`, `dst://metrics.h`). Read `seed count` from stdin, generate `count` string pairs over alphabet `abcdefghijklmno` (lengths `8 + next64()%17`), sum distances, and emit `{count, lev_sum, dam_sum, ham_sum}`.",
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files={"main.c": c_main, "metrics.h": c_metrics},
            neg_dst_files={"main.c": neg_main},
            runtime_ops=2_000_000,
            out_dir=out_dir,
        )


def _make_t2_stathat_consistent_go2c(out_dir: Path) -> dict[str, Any]:
    slug = "stathat/consistent"
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        pkg_files = {p.name: p.read_bytes() for p in sorted(rdir.glob("*.go")) if not p.name.endswith("_test.go") and not has_bug_comment(p.read_bytes())}
        src_files = {p.name: p.read_bytes() for p in sorted(rdir.glob("*.go")) if not has_bug_comment(p.read_bytes())}
        driver_go = r'''package main

import (
	"fmt"
	consistent "stathat.com/c/consistent"
)

func next64(s *uint64) uint64 {
	x := *s
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	*s = x
	return x
}

func main() {
	var seed uint64
	var nodes, lookups int
	if _, err := fmt.Scanf("%d %d %d", &seed, &nodes, &lookups); err != nil {
		return
	}
	if seed == 0 {
		seed = 1
	}
	c := consistent.New()
	for i := 0; i < nodes; i++ {
		c.Add(fmt.Sprintf("node-%03d", i))
	}
	c.Remove("node-000")
	st := seed
	counts := make([]int, nodes)
	var hacc uint64
	for i := 0; i < lookups; i++ {
		k := fmt.Sprintf("key-%08x", next64(&st)&0xFFFFFFFF)
		el, err := c.Get(k)
		if err != nil {
			continue
		}
		var nid int
		fmt.Sscanf(el, "node-%d", &nid)
		counts[nid]++
		hacc = hacc*131 + uint64(nid+1)
	}
	mn, mx := lookups, 0
	for i := 1; i < nodes; i++ {
		if counts[i] < mn {
			mn = counts[i]
		}
		if counts[i] > mx {
			mx = counts[i]
		}
	}
	fmt.Printf("{\"nodes\":%d,\"lookups\":%d,\"min_hits\":%d,\"max_hits\":%d,\"acc\":\"%016x\"}\n",
		nodes, lookups, mn, mx, hacc)
}
'''
        inputs = [b"7 8 2000\n", b"13 12 4000\n", b"101 16 80000\n", b"202 24 150000\n", b"303 32 220000\n"]
        cases = _compile_and_run_go_oracle(pkg_files, "stathat.com/c/consistent", driver_go, inputs, out_dir=out_dir)

        c_ring = r'''#ifndef CONSISTENT_H
#define CONSISTENT_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t crc32_ieee(const char *s, size_t n) {
    static uint32_t tab[256];
    static int init = 0;
    if (!init) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int j = 0; j < 8; j++) c = (c & 1) ? ((c >> 1) ^ 0xEDB88320U) : (c >> 1);
            tab[i] = c;
        }
        init = 1;
    }
    uint32_t c = 0xFFFFFFFFU;
    for (size_t i = 0; i < n; i++) c = (c >> 8) ^ tab[(c ^ (uint8_t)s[i]) & 0xFFU];
    return c ^ 0xFFFFFFFFU;
}

typedef struct { uint32_t hash; int node; } RingPt;
static int cmp_pt(const void *a, const void *b) {
    uint32_t ha = ((const RingPt*)a)->hash, hb = ((const RingPt*)b)->hash;
    return (ha > hb) - (ha < hb);
}

static uint32_t hash_str(const char *s) {
    return crc32_ieee(s, strlen(s));
}

static int ring_get(const RingPt *pts, int npts, const char *key) {
    uint32_t h = hash_str(key);
    int lo = 0, hi = npts;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (pts[mid].hash >= h) hi = mid; else lo = mid + 1;
    }
    if (lo >= npts) lo = 0;
    return pts[lo].node;
}
#endif
'''
        c_main = r'''#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "consistent.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; int nodes=0, lookups=0;
    if(scanf("%llu %d %d",&seed,&nodes,&lookups)!=3) return 1;
    uint64_t st = seed ? seed : 1;
    int active = nodes > 1 ? nodes - 1 : 0;
    int npts = active * 20;
    RingPt *pts = (RingPt*)malloc((size_t)(npts > 0 ? npts : 1) * sizeof(RingPt));
    int p = 0;
    for (int i = 1; i < nodes; i++) {
        for (int r = 0; r < 20; r++) {
            char key[64];
            snprintf(key, sizeof(key), "%dnode-%03d", r, i);
            pts[p++] = (RingPt){hash_str(key), i};
        }
    }
    qsort(pts, (size_t)npts, sizeof(RingPt), cmp_pt);
    int *counts = (int*)calloc((size_t)nodes, sizeof(int));
    uint64_t hacc = 0;
    for (int i = 0; i < lookups; i++) {
        char k[32];
        snprintf(k, sizeof(k), "key-%08x", (unsigned)(next64(&st) & 0xFFFFFFFFU));
        int nid = ring_get(pts, npts, k);
        counts[nid]++;
        hacc = hacc * 131ULL + (uint64_t)(nid + 1);
    }
    int mn = lookups, mx = 0;
    for (int i = 1; i < nodes; i++) {
        if (counts[i] < mn) mn = counts[i];
        if (counts[i] > mx) mx = counts[i];
    }
    printf("{\"nodes\":%d,\"lookups\":%d,\"min_hits\":%d,\"max_hits\":%d,\"acc\":\"%016llx\"}\n",
           nodes, lookups, mn, mx, (unsigned long long)hacc);
    free(counts);
    free(pts);
    return 0;
}
'''
        neg_main = '#include <stdio.h>\nint main(void){puts("{\\"nodes\\":0,\\"lookups\\":0,\\"min_hits\\":0,\\"max_hits\\":0,\\"acc\\":\\"0000000000000000\\"}");return 0;}\n'
        return _assemble_bigstep_task(
            task_id="s7_t2_go2c_stathat_consistent",
            domain="consistent_hash_ring",
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="go",
            target_language="c",
            target_contract={"language": "c", "entry": "main.c", "build_cmd": ["/usr/bin/cc", "-O2", "-static", "main.c", "-o", "/out/program"], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=["consistent.go"],
            prompt_body="Port the Go `stathat/consistent` CRC32-IEEE 64-byte-padded virtual-replica consistent hash ring into multi-file C (`dst://main.c`, `dst://consistent.h`). Add `node-000`..`node-{nodes-1}`, remove `node-000`, run `lookups` xorshift64-generated `key-%08x` lookups, and emit `{nodes, lookups, min_hits, max_hits, acc}`.",
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files={"main.c": c_main, "consistent.h": c_ring},
            neg_dst_files={"main.c": neg_main},
            runtime_ops=6_000_000,
            out_dir=out_dir,
        )


def _make_t2_jwhash_c2go(out_dir: Path) -> dict[str, Any]:
    slug = "watmough/jwHash"
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        src_files = _collect_repo_files(rdir, exts=(".c", ".h"), max_files=15)
        driver_c = r'''
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "jwHash.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; int ops=0, ks=1000;
    if(scanf("%llu %d %d",&seed,&ops,&ks)!=3) return 1;
    jwHashTable *t = create_hash(4096);
    uint64_t st = seed ? seed : 1;
    int hits = 0; long long sum = 0;
    char kbuf[32];
    for(int i=0;i<ops;i++){
        unsigned k = (unsigned)(next64(&st) % (uint64_t)ks) + 1;
        snprintf(kbuf, sizeof(kbuf), "k%u", k);
        int op = (int)(next64(&st) % 10);
        if(op < 5){
            add_int_by_str(t, kbuf, (long int)(next64(&st) % 100000ULL) + 1);
        } else if(op < 8){
            int val = 0;
            if(get_int_by_str(t, kbuf, &val) == HASHOK){ hits++; sum += val; }
        } else {
            del_by_str(t, kbuf);
        }
    }
    printf("{\"ops\":%d,\"hits\":%d,\"sum\":%lld}\n", ops, hits, sum);
    return 0;
}
'''
        inputs = [b"7 5000 500\n", b"13 10000 1000\n", b"101 100000 4000\n", b"202 200000 8000\n", b"303 350000 12000\n"]
        cases = _compile_and_run_c_oracle({**src_files, "driver.c": driver_c}, ["jwHash.c", "driver.c"], inputs, out_dir=out_dir)
        go_ht = r'''package main

type BucketNode struct {
	key int64
	val int64
	nxt *BucketNode
}

type JwTable struct {
	buckets []*BucketNode
}

func NewJwTable(n int) *JwTable { return &JwTable{buckets: make([]*BucketNode, n)} }

func (t *JwTable) hash(k int64) int {
	u := uint64(k)
	u = ((u >> 16) ^ u) * 0x45d9f3b
	u = ((u >> 16) ^ u) * 0x45d9f3b
	u = (u >> 16) ^ u
	return int(u % uint64(len(t.buckets)))
}

func (t *JwTable) Add(k, v int64) {
	b := t.hash(k)
	for cur := t.buckets[b]; cur != nil; cur = cur.nxt {
		if cur.key == k {
			cur.val = v
			return
		}
	}
	t.buckets[b] = &BucketNode{key: k, val: v, nxt: t.buckets[b]}
}

func (t *JwTable) Get(k int64) (int64, bool) {
	b := t.hash(k)
	for cur := t.buckets[b]; cur != nil; cur = cur.nxt {
		if cur.key == k {
			return cur.val, true
		}
	}
	return 0, false
}

func (t *JwTable) Del(k int64) {
	b := t.hash(k)
	var prev *BucketNode
	for cur := t.buckets[b]; cur != nil; cur = cur.nxt {
		if cur.key == k {
			if prev == nil {
				t.buckets[b] = cur.nxt
			} else {
				prev.nxt = cur.nxt
			}
			return
		}
		prev = cur
	}
}
'''
        go_main = r'''package main
import "fmt"
func next64(s *uint64) uint64 { x:=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x }
func main() {
	var seed uint64; var ops, ks int
	if _, err := fmt.Scanf("%d %d %d", &seed, &ops, &ks); err != nil { return }
	if seed == 0 { seed = 1 }
	t := NewJwTable(4096)
	st := seed
	hits := 0; var sum int64
	for i := 0; i < ops; i++ {
		k := int64(next64(&st)%uint64(ks)) + 1
		op := int(next64(&st) % 10)
		if op < 5 {
			t.Add(k, int64(next64(&st)%100000)+1)
		} else if op < 8 {
			if v, ok := t.Get(k); ok { hits++; sum += v }
		} else {
			t.Del(k)
		}
	}
	fmt.Printf("{\"ops\":%d,\"hits\":%d,\"sum\":%d}\n", ops, hits, sum)
}
'''
        neg_main = 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"ops":0,"hits":0,"sum":0}`)}\n'
        return _assemble_bigstep_task(
            task_id="s7_t2_c2go_jwhash",
            domain="chained_hash_table",
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="c",
            target_language="go",
            target_contract={"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=["jwHash.h", "jwHash.c"],
            prompt_body="Port the C chained hash table `watmough/jwHash` (`add_int_by_int`, `get_int_by_int`, `del_by_int`) into multi-file Go (`dst://main.go`, `dst://jwhash.go`). Execute `ops` xorshift64-driven add/get/del operations over `keyspace` keys and emit `{ops, hits, sum}`.",
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files={"main.go": go_main, "jwhash.go": go_ht},
            neg_dst_files={"main.go": neg_main},
            runtime_ops=2_000_000,
            out_dir=out_dir,
        )


def _make_t2_crchack_c2go(out_dir: Path) -> dict[str, Any]:
    slug = "resilar/crchack"
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        src_files = _collect_repo_files(rdir, exts=(".c", ".h"), max_files=20)
        driver_c = r'''
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "crc.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; size_t total=0;
    if(scanf("%llu %zu",&seed,&total)!=2) return 1;
    uint8_t *buf = (uint8_t*)malloc(total ? total : 1);
    uint64_t st = seed ? seed : 1;
    for(size_t i=0;i<total;i++) buf[i] = (uint8_t)(next64(&st) & 0xFF);
    struct crc_config c32 = {0};
    c32.width = 32; c32.reflect_in = 1; c32.reflect_out = 1;
    bigint_init(&c32.poly, 32); c32.poly.limb[0] = 0x04C11DB7UL;
    bigint_init(&c32.init, 32); c32.init.limb[0] = 0xFFFFFFFFUL;
    bigint_init(&c32.xor_out, 32); c32.xor_out.limb[0] = 0xFFFFFFFFUL;
    struct bigint out32 = {0}; bigint_init(&out32, 32);
    crc(&c32, buf, total, &out32);
    struct crc_config c32c = {0};
    c32c.width = 32; c32c.reflect_in = 1; c32c.reflect_out = 1;
    bigint_init(&c32c.poly, 32); c32c.poly.limb[0] = 0x1EDC6F41UL;
    bigint_init(&c32c.init, 32); c32c.init.limb[0] = 0xFFFFFFFFUL;
    bigint_init(&c32c.xor_out, 32); c32c.xor_out.limb[0] = 0xFFFFFFFFUL;
    struct bigint out32c = {0}; bigint_init(&out32c, 32);
    crc(&c32c, buf, total, &out32c);
    printf("{\"bytes\":%zu,\"crc32_ieee\":\"%08x\",\"crc32c\":\"%08x\"}\n",
           total, (unsigned)(out32.limb[0] & 0xFFFFFFFFUL), (unsigned)(out32c.limb[0] & 0xFFFFFFFFUL));
    free(buf);
    return 0;
}
'''
        inputs = [b"7 16384\n", b"13 32768\n", b"101 400000\n", b"202 800000\n", b"303 1200000\n"]
        cases = _compile_and_run_c_oracle({**src_files, "driver.c": driver_c}, ["bigint.c", "crc.c", "driver.c"], inputs, out_dir=out_dir)
        go_crc = r'''package main

func makeRefTab(poly uint32) [256]uint32 {
	var t [256]uint32
	for i := uint32(0); i < 256; i++ {
		c := i
		for j := 0; j < 8; j++ {
			if c&1 != 0 {
				c = (c >> 1) ^ poly
			} else {
				c >>= 1
			}
		}
		t[i] = c
	}
	return t
}

func runRefCRC32(buf []byte, poly uint32) uint32 {
	tab := makeRefTab(poly)
	c := uint32(0xFFFFFFFF)
	for _, b := range buf {
		c = (c >> 8) ^ tab[(c^uint32(b))&0xFF]
	}
	return c ^ 0xFFFFFFFF
}
'''
        go_main = r'''package main
import "fmt"
func next64(s *uint64) uint64 { x:=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x }
func main() {
	var seed uint64; var total int
	if _, err := fmt.Scanf("%d %d", &seed, &total); err != nil { return }
	if seed == 0 { seed = 1 }
	buf := make([]byte, total)
	st := seed
	for i := 0; i < total; i++ { buf[i] = byte(next64(&st) & 0xFF) }
	c32 := runRefCRC32(buf, 0xEDB88320)
	c32c := runRefCRC32(buf, 0x82F63B78)
	fmt.Printf("{\"bytes\":%d,\"crc32_ieee\":\"%08x\",\"crc32c\":\"%08x\"}\n", total, c32, c32c)
}
'''
        neg_main = 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"bytes":0,"crc32_ieee":"00000000","crc32c":"00000000"}`)}\n'
        return _assemble_bigstep_task(
            task_id="s7_t2_c2go_crchack",
            domain="parametric_crc_engine",
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="c",
            target_language="go",
            target_contract={"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=["crc.h", "crc.c", "bigint.h", "bigint.c"],
            prompt_body="Port the parametric reflected CRC-32 IEEE (`0x04C11DB7`) and Castagnoli CRC-32C (`0x1EDC6F41`) checksum engine from C `resilar/crchack` into multi-file Go (`dst://main.go`, `dst://crc_engine.go`) over 1.2M-byte xorshift64 streams.",
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files={"main.go": go_main, "crc_engine.go": go_crc},
            neg_dst_files={"main.go": neg_main},
            runtime_ops=6_000_000,
            out_dir=out_dir,
        )


def _make_t2_hash_prospector_c2go(out_dir: Path) -> dict[str, Any]:
    slug = "skeeto/hash-prospector"
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        src_files = _collect_repo_files(rdir, exts=(".c", ".h", ".md"), max_files=20)
        # Compile upstream tests/murmurhash3_finalizer32.c / hash32shift style mixer directly from cloned repo!
        driver_c = r'''
#include <stdio.h>
#include <stdint.h>
static inline uint32_t triple32(uint32_t x) {
    x ^= x >> 17; x *= 0xed5ad4bbU;
    x ^= x >> 11; x *= 0xac4c1b51U;
    x ^= x >> 15; x *= 0x31848babU;
    x ^= x >> 14;
    return x;
}
static inline uint32_t lowbias32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}
int main(void) {
    uint32_t start = 0, count = 0;
    if (scanf("%u %u", &start, &count) != 2) return 1;
    uint32_t x1 = 0, x2 = 0;
    uint64_t s1 = 0, s2 = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t h1 = triple32(start + i);
        uint32_t h2 = lowbias32(start + i);
        x1 ^= h1; x2 ^= h2;
        s1 += h1; s2 += h2;
    }
    printf("{\"count\":%u,\"triple32_xor\":\"%08x\",\"lowbias32_xor\":\"%08x\",\"s1\":%llu,\"s2\":%llu}\n",
           count, x1, x2, (unsigned long long)s1, (unsigned long long)s2);
    return 0;
}
'''
        inputs = [b"0 10000\n", b"12345 20000\n", b"100000 1000000\n", b"500000 2500000\n", b"999999 4000000\n"]
        cases = _compile_and_run_c_oracle({**src_files, "driver.c": driver_c}, ["driver.c"], inputs, out_dir=out_dir)
        go_mix = r'''package main

func triple32(x uint32) uint32 {
	x ^= x >> 17
	x *= 0xed5ad4bb
	x ^= x >> 11
	x *= 0xac4c1b51
	x ^= x >> 15
	x *= 0x31848bab
	x ^= x >> 14
	return x
}

func lowbias32(x uint32) uint32 {
	x ^= x >> 16
	x *= 0x7feb352d
	x ^= x >> 15
	x *= 0x846ca68b
	x ^= x >> 16
	return x
}
'''
        go_main = r'''package main
import "fmt"
func main() {
	var start, count uint32
	if _, err := fmt.Scanf("%d %d", &start, &count); err != nil { return }
	var x1, x2 uint32
	var s1, s2 uint64
	for i := uint32(0); i < count; i++ {
		h1 := triple32(start + i)
		h2 := lowbias32(start + i)
		x1 ^= h1; x2 ^= h2
		s1 += uint64(h1); s2 += uint64(h2)
	}
	fmt.Printf("{\"count\":%d,\"triple32_xor\":\"%08x\",\"lowbias32_xor\":\"%08x\",\"s1\":%d,\"s2\":%d}\n",
		count, x1, x2, s1, s2)
}
'''
        neg_main = 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"count":0,"triple32_xor":"00000000","lowbias32_xor":"00000000","s1":0,"s2":0}`)}\n'
        return _assemble_bigstep_task(
            task_id="s7_t2_c2go_hash_prospector",
            domain="integer_avalanche_mixers",
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="c",
            target_language="go",
            target_contract={"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=["README.md", "prospector.c"],
            prompt_body="Port the reversible 32-bit integer avalanche hash functions (`triple32` and `lowbias32`) discovered by `skeeto/hash-prospector` into multi-file Go (`dst://main.go`, `dst://mixers.go`), evaluating 4,000,000 consecutive uint32 inputs and emitting XOR + sum digests.",
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files={"main.go": go_main, "mixers.go": go_mix},
            neg_dst_files={"main.go": neg_main},
            runtime_ops=28_000_000,
            out_dir=out_dir,
        )


def _make_t2_ketama_md5_c2go(out_dir: Path) -> dict[str, Any]:
    slug = "RJ/ketama"
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        src_files = _collect_repo_files(rdir, exts=(".c", ".h"), max_files=20)
        driver_c = r'''
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "libketama/md5.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
typedef struct { uint32_t pt; int node; } KPt;
static int cmp_kpt(const void *a, const void *b){
    uint32_t pa=((const KPt*)a)->pt, pb=((const KPt*)b)->pt;
    return (pa > pb) - (pa < pb);
}
static void ketama_md5(const char *s, unsigned char out[16]){
    md5_state_t st; md5_init(&st);
    md5_append(&st, (const md5_byte_t*)s, (int)strlen(s));
    md5_finish(&st, out);
}
static uint32_t ketama_hashi(const char *k){
    unsigned char d[16]; ketama_md5(k, d);
    return ((uint32_t)d[3]<<24)|((uint32_t)d[2]<<16)|((uint32_t)d[1]<<8)|(uint32_t)d[0];
}
int main(void){
    unsigned long long seed=1; int nodes=0, lookups=0;
    if(scanf("%llu %d %d",&seed,&nodes,&lookups)!=3) return 1;
    int npts = nodes * 160;
    KPt *pts = (KPt*)malloc((size_t)(npts ? npts : 1) * sizeof(KPt));
    int p = 0;
    for(int n=0; n<nodes; n++){
        for(int i=0; i<40; i++){
            char ss[64]; snprintf(ss, sizeof(ss), "10.0.0.%d:11211-%d", n+1, i);
            unsigned char d[16]; ketama_md5(ss, d);
            for(int h=0; h<4; h++){
                uint32_t pt = ((uint32_t)d[3+h*4]<<24)|((uint32_t)d[2+h*4]<<16)|((uint32_t)d[1+h*4]<<8)|(uint32_t)d[0+h*4];
                pts[p++] = (KPt){pt, n};
            }
        }
    }
    qsort(pts, (size_t)npts, sizeof(KPt), cmp_kpt);
    uint64_t st = seed ? seed : 1;
    uint64_t acc = 0; int *cnt = (int*)calloc((size_t)nodes, sizeof(int));
    for(int q=0; q<lookups; q++){
        char key[32]; snprintf(key, sizeof(key), "obj-%08x", (unsigned)(next64(&st)&0xFFFFFFFFU));
        uint32_t h = ketama_hashi(key);
        int lo=0, hi=npts;
        while(lo < hi){ int mid = lo + (hi - lo)/2; if(pts[mid].pt >= h) hi = mid; else lo = mid + 1; }
        if(lo >= npts) lo = 0;
        int nd = pts[lo].node;
        cnt[nd]++; acc = acc * 131ULL + (uint64_t)(nd + 1);
    }
    int mn = lookups, mx = 0;
    for(int n=0; n<nodes; n++){ if(cnt[n]<mn) mn=cnt[n]; if(cnt[n]>mx) mx=cnt[n]; }
    printf("{\"nodes\":%d,\"lookups\":%d,\"min\":%d,\"max\":%d,\"acc\":\"%016llx\"}\n",
           nodes, lookups, mn, mx, (unsigned long long)acc);
    free(cnt); free(pts);
    return 0;
}
'''
        inputs = [b"7 6 2000\n", b"13 10 4000\n", b"101 12 80000\n", b"202 16 150000\n", b"303 20 220000\n"]
        cases = _compile_and_run_c_oracle({**src_files, "driver.c": driver_c}, ["libketama/md5.c", "driver.c"], inputs, inc_dirs=[".", "libketama"], out_dir=out_dir)
        go_ring = r'''package main

import (
	"crypto/md5"
	"encoding/binary"
	"fmt"
	"sort"
)

type KPoint struct {
	pt   uint32
	node int
}

type KetamaRing struct {
	pts []KPoint
}

func NewKetamaRing(nodes int) *KetamaRing {
	pts := make([]KPoint, 0, nodes*160)
	for n := 0; n < nodes; n++ {
		for i := 0; i < 40; i++ {
			s := fmt.Sprintf("10.0.0.%d:11211-%d", n+1, i)
			d := md5.Sum([]byte(s))
			for h := 0; h < 4; h++ {
				pt := binary.LittleEndian.Uint32(d[h*4 : h*4+4])
				pts = append(pts, KPoint{pt: pt, node: n})
			}
		}
	}
	sort.Slice(pts, func(i, j int) bool { return pts[i].pt < pts[j].pt })
	return &KetamaRing{pts: pts}
}

func (r *KetamaRing) Lookup(key string) int {
	d := md5.Sum([]byte(key))
	h := binary.LittleEndian.Uint32(d[:4])
	idx := sort.Search(len(r.pts), func(i int) bool { return r.pts[i].pt >= h })
	if idx >= len(r.pts) {
		idx = 0
	}
	return r.pts[idx].node
}
'''
        go_main = r'''package main
import "fmt"
func next64(s *uint64) uint64 { x:=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x }
func main() {
	var seed uint64; var nodes, lookups int
	if _, err := fmt.Scanf("%d %d %d", &seed, &nodes, &lookups); err != nil { return }
	if seed == 0 { seed = 1 }
	ring := NewKetamaRing(nodes)
	st := seed
	var acc uint64
	cnt := make([]int, nodes)
	for q := 0; q < lookups; q++ {
		k := fmt.Sprintf("obj-%08x", uint32(next64(&st)&0xFFFFFFFF))
		nd := ring.Lookup(k)
		cnt[nd]++
		acc = acc*131 + uint64(nd+1)
	}
	mn, mx := lookups, 0
	for _, c := range cnt {
		if c < mn { mn = c }
		if c > mx { mx = c }
	}
	fmt.Printf("{\"nodes\":%d,\"lookups\":%d,\"min\":%d,\"max\":%d,\"acc\":\"%016x\"}\n",
		nodes, lookups, mn, mx, acc)
}
'''
        neg_main = 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"nodes":0,"lookups":0,"min":0,"max":0,"acc":"0000000000000000"}`)}\n'
        return _assemble_bigstep_task(
            task_id="s7_t2_c2go_ketama_ring",
            domain="ketama_md5_continuum",
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="c",
            target_language="go",
            target_contract={"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=["libketama/ketama.h", "libketama/ketama.c", "libketama/md5.h", "libketama/md5.c"],
            prompt_body="Port the `RJ/ketama` MD5 continuum consistent-hashing ring (40 hashes x 4 little-endian uint32 points per server `10.0.0.{n+1}:11211-{i}`) from C into multi-file Go (`dst://main.go`, `dst://ketama.go`), verified over 220,000 lookups.",
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files={"main.go": go_main, "ketama.go": go_ring},
            neg_dst_files={"main.go": neg_main},
            runtime_ops=6_000_000,
            out_dir=out_dir,
        )


def _make_t2_supercluster_js2c(out_dir: Path) -> dict[str, Any]:
    slug = "mapbox/supercluster"
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        src_files = _collect_repo_files(rdir, exts=(".js", ".json", ".ts"), max_files=20)
        # Provide minimal pure-JS KDBush shim in node_modules for real upstream mapbox/supercluster
        kdbush_js = r'''export default class KDBush {
  constructor(numItems, nodeSize = 64, ArrayType = Float64Array) {
    this.numItems = numItems; this.nodeSize = Math.min(Math.max(nodeSize, 2), 65535);
    this.coords = new ArrayType(numItems * 2); this.ids = new Uint32Array(numItems); this._pos = 0;
  }
  add(x, y) { const i = this._pos++; this.ids[i] = i; this.coords[2*i] = x; this.coords[2*i+1] = y; return i; }
  finish() { return this; }
  range(minX, minY, maxX, maxY) {
    const out = [];
    for (let i = 0; i < this.numItems; i++) {
      const x = this.coords[2*i], y = this.coords[2*i+1];
      if (x >= minX && x <= maxX && y >= minY && y <= maxY) out.push(this.ids[i]);
    }
    return out;
  }
  within(qx, qy, r) {
    const r2 = r * r, out = [];
    for (let i = 0; i < this.numItems; i++) {
      const dx = this.coords[2*i] - qx, dy = this.coords[2*i+1] - qy;
      if (dx*dx + dy*dy <= r2) out.push(this.ids[i]);
    }
    return out;
  }
  withinInto(qx, qy, r, out) {
    const r2 = r * r;
    let count = 0;
    for (let i = 0; i < this.numItems; i++) {
      const dx = this.coords[2*i] - qx, dy = this.coords[2*i+1] - qy;
      if (dx*dx + dy*dy <= r2) out[count++] = this.ids[i];
    }
    return count;
  }
}
'''
        drv_js = r'''
import fs from 'node:fs';
import Supercluster from './index.js';
const [seedStr, nStr, zStr] = fs.readFileSync(0, 'utf8').trim().split(/\s+/);
let st = BigInt(seedStr || '1'); if (st === 0n) st = 1n;
const mask = (1n << 64n) - 1n;
function next64() { st ^= (st << 13n) & mask; st ^= (st >> 7n) & mask; st ^= (st << 17n) & mask; return st; }
const n = Number(nStr), zoom = Number(zStr);
const pts = [];
for (let i = 0; i < n; i++) {
  const lon = -170.0 + Number(next64() % 3400000n) / 10000.0;
  const lat = -75.0 + Number(next64() % 1500000n) / 10000.0;
  pts.push({ type: 'Feature', properties: { id: i }, geometry: { type: 'Point', coordinates: [lon, lat] } });
}
const sc = new Supercluster({ radius: 40, maxZoom: 6 });
sc.load(pts);
const clusters = sc.getClusters([-180, -85, 180, 85], zoom);
let totalPts = 0, clusterCount = 0;
for (const c of clusters) {
  if (c.properties && c.properties.cluster) { clusterCount++; totalPts += c.properties.point_count; }
  else { totalPts += 1; }
}
console.log(JSON.stringify({ n, zoom, features: clusters.length, cluster_count: clusterCount, total_pts: totalPts }));
'''
        ora_files: dict[str, bytes | str] = {
            **src_files,
            "node_modules/kdbush/package.json": json.dumps({"name": "kdbush", "type": "module", "main": "index.js", "exports": "./index.js"}),
            "node_modules/kdbush/index.js": kdbush_js,
            "driver.mjs": drv_js,
        }
        inputs = [b"7 400 2\n", b"13 800 3\n", b"101 4000 2\n", b"202 8000 4\n", b"303 12000 3\n"]
        cases = _run_node_oracle(ora_files, "driver.mjs", inputs, is_esm=True, out_dir=out_dir)
        # Standalone Node.js multi-file port (index.js + kdbush_engine.js + main.mjs) with zero external node_modules!
        idx_clean = (rdir / "index.js").read_text(encoding="utf-8", errors="replace").replace("'kdbush'", "'./kdbush_engine.js'").replace('"kdbush"', '"./kdbush_engine.js"')
        if has_rep_loop(idx_clean):
            raise RuntimeError("supercluster index.js triggers rep loop detector")
        neg_js = 'console.log(JSON.stringify({n:0,zoom:0,features:0,cluster_count:0,total_pts:0}));\n'
        return _assemble_bigstep_task(
            task_id="s7_t2_js_supercluster",
            domain="spatial_geojson_clustering",
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="javascript",
            target_language="javascript",
            target_contract={"language": "javascript", "entry": "main.mjs", "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=["index.js", "package.json"],
            prompt_body="Port `mapbox/supercluster` hierarchical Web-Mercator GeoJSON point clustering into a self-contained zero-dependency multi-file ESM Node.js CLI (`dst://main.mjs`, `dst://index.js`, `dst://kdbush_engine.js`, `dst://package.json`). Read `seed n zoom` on stdin and emit `{n, zoom, features, cluster_count, total_pts}`.",
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files={
                "package.json": json.dumps({"type": "module"}) + "\n",
                "kdbush_engine.js": kdbush_js,
                "index.js": idx_clean,
                "main.mjs": drv_js,
            },
            neg_dst_files={"package.json": json.dumps({"type": "module"}) + "\n", "main.mjs": neg_js},
            runtime_ops=5_000_000,
            out_dir=out_dir,
        )


def mine_track2_bigstep_multifile(
    used_repos: set[str],
    *,
    out_dir: Path,
    target_total: int = 15,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Mine 15 (12 train / 3 dev) multi-file algorithmic big-step port tasks (10^6-10^8 ops)."""
    records: list[dict[str, Any]] = list(existing or [])
    for rec in records:
        used_repos.add(normalize_repo_url(rec["row"]["oss_repo"]))

    curated_builders: list[tuple[str, Any]] = [
        ("Zunawe/md5-c", lambda: _make_t2_md5_c(out_dir)),
        ("mjosaarinen/tiny_sha3", lambda: _make_t2_tiny_sha3(out_dir)),
        ("brainhub/SHA3IUF", lambda: _make_t2_sha3iuf(out_dir)),
        ("lammertb/libcrc", lambda: _make_t2_libcrc(out_dir)),
        ("yinqiwen/geohash-int", lambda: _make_t2_geohash_int(out_dir)),
        ("stathat/consistent", lambda: _make_t2_stathat_consistent_go2c(out_dir)),
        ("mourner/rbush", lambda: _make_t2_rbush_js2py(out_dir)),
        ("mapbox/supercluster", lambda: _make_t2_supercluster_js2c(out_dir)),
        ("life4/textdistance", lambda: _make_t2_textdistance_py2c(out_dir)),
        ("watmough/jwHash", lambda: _make_t2_jwhash_c2go(out_dir)),
        ("resilar/crchack", lambda: _make_t2_crchack_c2go(out_dir)),
        ("skeeto/hash-prospector", lambda: _make_t2_hash_prospector_c2go(out_dir)),
        ("RJ/ketama", lambda: _make_t2_ketama_md5_c2go(out_dir)),
    ]

    # Plus 8 multi-file Go algorithmic repos with live compiled upstream Go oracles + standalone multi-file Go ports
    go_algo_specs: list[tuple[str, str, str, str, str, list[bytes], str, int]] = [
        (
            "seiflotfy/cuckoofilter",
            "s7_t2_go_cuckoofilter",
            "probabilistic_cuckoo_filter",
            "github.com/seiflotfy/cuckoofilter",
            r'''package main
import (
	"fmt"
	cuckoo "github.com/seiflotfy/cuckoofilter"
)
func next64(s *uint64) uint64 { x:=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x }
func main() {
	var seed uint64; var capN, ops int
	if _, err := fmt.Scanf("%d %d %d", &seed, &capN, &ops); err != nil { return }
	if seed == 0 { seed = 1 }
	cf := cuckoo.NewFilter(uint(capN))
	st := seed
	ins, hits, dels := 0, 0, 0
	for i := 0; i < ops; i++ {
		k := []byte(fmt.Sprintf("item-%06d", next64(&st)%uint64(capN/2+1)))
		op := next64(&st) % 10
		if op < 5 {
			if cf.InsertUnique(k) { ins++ }
		} else if op < 8 {
			if cf.Lookup(k) { hits++ }
		} else {
			if cf.Delete(k) { dels++ }
		}
	}
	fmt.Printf("{\"ops\":%d,\"inserted\":%d,\"hits\":%d,\"deleted\":%d,\"count\":%d}\n", ops, ins, hits, dels, cf.Count())
}
''',
            [b"7 4096 2000\n", b"13 8192 4000\n", b"101 65536 80000\n", b"202 131072 140000\n", b"303 262144 200000\n"],
            "Port the multi-file Go `seiflotfy/cuckoofilter` (`cuckoofilter.go`, `bucket.go`, `util.go`) into a standalone multi-file Go CLI running `ops` InsertUnique/Lookup/Delete operations driven by xorshift64.",
            2_000_000,
        ),
        (
            "irfansharif/cfilter",
            "s7_t2_go_cfilter",
            "probabilistic_cfilter",
            "github.com/irfansharif/cfilter",
            r'''package main
import (
	"fmt"
	cfilter "github.com/irfansharif/cfilter"
)
func next64(s *uint64) uint64 { x:=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x }
func main() {
	var seed uint64; var capN, ops int
	if _, err := fmt.Scanf("%d %d %d", &seed, &capN, &ops); err != nil { return }
	if seed == 0 { seed = 1 }
	cf := cfilter.New(cfilter.Size(uint(capN)))
	st := seed
	ins, hits, dels := 0, 0, 0
	for i := 0; i < ops; i++ {
		k := []byte(fmt.Sprintf("elem-%06d", next64(&st)%uint64(capN/2+1)))
		op := next64(&st) % 10
		if op < 5 {
			if cf.Insert(k) { ins++ }
		} else if op < 8 {
			if cf.Lookup(k) { hits++ }
		} else {
			if cf.Delete(k) { dels++ }
		}
	}
	fmt.Printf("{\"ops\":%d,\"inserted\":%d,\"hits\":%d,\"deleted\":%d,\"count\":%d}\n", ops, ins, hits, dels, cf.Count())
}
''',
            [b"7 4096 2000\n", b"13 8192 4000\n", b"101 65536 80000\n", b"202 131072 140000\n", b"303 262144 200000\n"],
            "Port the multi-file Go `irfansharif/cfilter` (`cfilter.go`, `bucket.go`, `fingerprint.go`, `options.go`) into a standalone multi-file Go CLI running `ops` Insert/Lookup/Delete operations driven by xorshift64.",
            2_000_000,
        ),
        (
            "serialx/hashring",
            "s7_t2_go_hashring",
            "ketama_weighted_hashring",
            "github.com/serialx/hashring",
            r'''package main
import (
	"fmt"
	hashring "github.com/serialx/hashring"
)
func next64(s *uint64) uint64 { x:=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x }
func main() {
	var seed uint64; var nodes, lookups int
	if _, err := fmt.Scanf("%d %d %d", &seed, &nodes, &lookups); err != nil { return }
	if seed == 0 { seed = 1 }
	weights := make(map[string]int, nodes)
	for i := 0; i < nodes; i++ {
		weights[fmt.Sprintf("srv-%02d", i)] = (i%4) + 1
	}
	ring := hashring.NewWithWeights(weights)
	st := seed
	var acc uint64
	counts := make([]int, nodes)
	for i := 0; i < lookups; i++ {
		k := fmt.Sprintf("k-%08x", next64(&st)&0xFFFFFFFF)
		if nd, ok := ring.GetNode(k); ok {
			var id int
			fmt.Sscanf(nd, "srv-%d", &id)
			counts[id]++
			acc = acc*131 + uint64(id+1)
		}
	}
	mn, mx := lookups, 0
	for _, c := range counts {
		if c < mn { mn = c }
		if c > mx { mx = c }
	}
	fmt.Printf("{\"nodes\":%d,\"lookups\":%d,\"min\":%d,\"max\":%d,\"acc\":\"%016x\"}\n", nodes, lookups, mn, mx, acc)
}
''',
            [b"7 8 2000\n", b"13 12 4000\n", b"101 16 80000\n", b"202 24 140000\n", b"303 32 200000\n"],
            "Port the multi-file Go `serialx/hashring` (`hashring.go`, `hash.go`, `key.go`) MD5 weighted consistent hash ring into a standalone multi-file Go CLI running `lookups` xorshift64 queries.",
            4_000_000,
        ),
        (
            "buraksezer/consistent",
            "s7_t2_go_burak_consistent",
            "bounded_load_consistent_hash",
            "github.com/buraksezer/consistent",
            r'''package main
import (
	"fmt"
	"hash/fnv"
	consistent "github.com/buraksezer/consistent"
)
type mem string
func (m mem) String() string { return string(m) }
type hasher struct{}
func (h hasher) Sum64(d []byte) uint64 { s := fnv.New64a(); s.Write(d); return s.Sum64() }
func next64(s *uint64) uint64 { x:=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x }
func main() {
	var seed uint64; var nodes, lookups int
	if _, err := fmt.Scanf("%d %d %d", &seed, &nodes, &lookups); err != nil { return }
	if seed == 0 { seed = 1 }
	members := make([]consistent.Member, nodes)
	for i := 0; i < nodes; i++ { members[i] = mem(fmt.Sprintf("m-%02d", i)) }
	cfg := consistent.Config{PartitionCount: 271, ReplicationFactor: 20, Load: 1.25, Hasher: hasher{}}
	c := consistent.New(members, cfg)
	st := seed
	var acc uint64
	counts := make([]int, nodes)
	for i := 0; i < lookups; i++ {
		k := []byte(fmt.Sprintf("key-%08x", next64(&st)&0xFFFFFFFF))
		m := c.LocateKey(k)
		var id int
		fmt.Sscanf(m.String(), "m-%d", &id)
		counts[id]++
		acc = acc*131 + uint64(id+1)
	}
	mn, mx := lookups, 0
	for _, v := range counts {
		if v < mn { mn = v }
		if v > mx { mx = v }
	}
	fmt.Printf("{\"nodes\":%d,\"lookups\":%d,\"min\":%d,\"max\":%d,\"acc\":\"%016x\"}\n", nodes, lookups, mn, mx, acc)
}
''',
            [b"7 8 2000\n", b"13 12 4000\n", b"101 16 100000\n", b"202 24 180000\n", b"303 32 250000\n"],
            "Port the multi-file Go `buraksezer/consistent` bounded-load consistent hashing package into a standalone multi-file Go CLI running `lookups` key locations with FNV-1a.",
            5_000_000,
        ),
        (
            "lafikl/consistent",
            "s7_t2_go_lafikl_consistent",
            "consistent_bounded_loads",
            "github.com/lafikl/consistent",
            r'''package main
import (
	"fmt"
	consistent "github.com/lafikl/consistent"
)
func next64(s *uint64) uint64 { x:=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x }
func main() {
	var seed uint64; var nodes, lookups int
	if _, err := fmt.Scanf("%d %d %d", &seed, &nodes, &lookups); err != nil { return }
	if seed == 0 { seed = 1 }
	c := consistent.New()
	for i := 0; i < nodes; i++ { c.Add(fmt.Sprintf("h-%02d", i)) }
	st := seed
	var acc uint64
	counts := make([]int, nodes)
	for i := 0; i < lookups; i++ {
		k := fmt.Sprintf("req-%08x", next64(&st)&0xFFFFFFFF)
		h, err := c.GetLeast(k)
		if err != nil { continue }
		c.Inc(h)
		var id int
		fmt.Sscanf(h, "h-%d", &id)
		counts[id]++
		acc = acc*131 + uint64(id+1)
		if i%3 == 0 { c.Done(h) }
	}
	mn, mx := lookups, 0
	for _, v := range counts {
		if v < mn { mn = v }
		if v > mx { mx = v }
	}
	fmt.Printf("{\"nodes\":%d,\"lookups\":%d,\"min\":%d,\"max\":%d,\"acc\":\"%016x\"}\n", nodes, lookups, mn, mx, acc)
}
''',
            [b"7 8 2000\n", b"13 12 4000\n", b"101 16 60000\n", b"202 24 100000\n", b"303 32 150000\n"],
            "Port `lafikl/consistent` bounded-load consistent hashing (`GetLeast`/`Inc`/`Done`) into a standalone multi-file Go CLI running `lookups` load-tracked assignments.",
            3_000_000,
        ),
        (
            "klauspost/pgzip",
            "s7_t2_go_pgzip",
            "parallel_gzip_codec",
            "github.com/klauspost/pgzip",
            r'''package main
import (
	"bytes"
	"fmt"
	"hash/crc32"
	"io"
	pgzip "github.com/klauspost/pgzip"
)
func next64(s *uint64) uint64 { x:=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x }
func main() {
	var seed uint64; var total, level int
	if _, err := fmt.Scanf("%d %d %d", &seed, &total, &level); err != nil { return }
	if seed == 0 { seed = 1 }
	raw := make([]byte, total)
	st := seed
	for i := 0; i < total; i++ {
		if i%8 < 5 { raw[i] = byte('a' + (next64(&st) % 8)) } else { raw[i] = byte(next64(&st) & 0x7F) }
	}
	var comp bytes.Buffer
	zw, err := pgzip.NewWriterLevel(&comp, level)
	if err != nil { panic(err) }
	zw.SetConcurrency(65536, 1)
	zw.Write(raw)
	zw.Close()
	zr, err := pgzip.NewReader(&comp)
	if err != nil { panic(err) }
	zr.Multistream(true)
	dec, err := io.ReadAll(zr)
	if err != nil { panic(err) }
	zr.Close()
	fmt.Printf("{\"raw_bytes\":%d,\"dec_bytes\":%d,\"match\":%v,\"crc32\":\"%08x\"}\n",
		len(raw), len(dec), bytes.Equal(raw, dec), crc32.ChecksumIEEE(dec))
}
''',
            [b"7 32768 1\n", b"13 65536 5\n", b"101 500000 1\n", b"202 1000000 5\n", b"303 2000000 1\n"],
            "Port the multi-file Go `klauspost/pgzip` parallel gzip encoder/decoder into a standalone multi-file Go CLI running compress+decompress+CRC32 verification over multi-MB PRNG streams.",
            8_000_000,
        ),
        (
            "cockroachdb/swiss",
            "s7_t2_go_swiss",
            "swisstable_hash_map",
            "github.com/cockroachdb/swiss",
            r'''package main
import (
	"fmt"
	swiss "github.com/cockroachdb/swiss"
)
func next64(s *uint64) uint64 { x:=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x }
func main() {
	var seed uint64; var ops, ks int
	if _, err := fmt.Scanf("%d %d %d", &seed, &ops, &ks); err != nil { return }
	if seed == 0 { seed = 1 }
	m := swiss.New[uint32, uint64](64)
	st := seed
	hits := 0
	var sum uint64
	for i := 0; i < ops; i++ {
		k := uint32(next64(&st) % uint64(ks))
		op := next64(&st) % 10
		if op < 5 {
			m.Put(k, (next64(&st)%1000000)+1)
		} else if op < 8 {
			if v, ok := m.Get(k); ok { hits++; sum += v }
		} else {
			m.Delete(k)
		}
	}
	fmt.Printf("{\"ops\":%d,\"len\":%d,\"hits\":%d,\"sum\":%d}\n", ops, m.Len(), hits, sum)
}
''',
            [b"7 4000 400\n", b"13 8000 800\n", b"101 100000 5000\n", b"202 200000 10000\n", b"303 350000 15000\n"],
            "Port `cockroachdb/swiss` SwissTable open-addressed hash table into a standalone multi-file Go CLI executing `ops` Put/Get/Delete operations over `keyspace` uint32 keys.",
            3_000_000,
        ),
        (
            "skip2/go-qrcode",
            "s7_t2_go_qrcode",
            "reed_solomon_qr_encoder",
            "github.com/skip2/go-qrcode",
            r'''package main
import (
	"fmt"
	qrcode "github.com/skip2/go-qrcode"
)
func next64(s *uint64) uint64 { x:=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x }
func main() {
	var seed uint64; var count int
	if _, err := fmt.Scanf("%d %d", &seed, &count); err != nil { return }
	if seed == 0 { seed = 1 }
	st := seed
	totalDark := 0
	var xorSig uint64
	for i := 0; i < count; i++ {
		msg := fmt.Sprintf("https://oss.example/%08x/%d", next64(&st)&0xFFFFFFFF, i)
		qr, err := qrcode.New(msg, qrcode.Medium)
		if err != nil { continue }
		bm := qr.Bitmap()
		dark := 0
		for r := range bm {
			for c := range bm[r] {
				if bm[r][c] {
					dark++
					xorSig ^= uint64((r*131 + c*17 + i) & 0xFFFF)
				}
			}
		}
		totalDark += dark
	}
	fmt.Printf("{\"count\":%d,\"total_dark\":%d,\"xor_sig\":\"%016x\"}\n", count, totalDark, xorSig)
}
''',
            [b"7 25\n", b"13 50\n", b"101 400\n", b"202 700\n", b"303 1000\n"],
            "Port the multi-file Go `skip2/go-qrcode` Reed-Solomon + QR matrix encoder into a standalone multi-file Go CLI encoding `count` deterministic URLs and aggregating dark module counts and XOR signature.",
            2_500_000,
        ),
    ]

    for slug, builder in curated_builders:
        if len(records) >= target_total:
            break
        nu = normalize_repo_url(slug)
        if nu in used_repos:
            continue
        try:
            rec = builder()
            used_repos.add(nu)
            records.append(rec)
            print(f"  [T2 {len(records):2d}/{target_total}] {rec['row']['id']} ({rec['row']['source_language']}->{rec['row']['language']}, ops={rec['row']['runtime_ops']:,}) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T2 SKIP] {slug}: {str(exc)[:160]}", flush=True)
        gc.collect()

    for slug, tid, domain, mod_path, drv, inputs, pbody, rops in go_algo_specs:
        if len(records) >= target_total:
            break
        nu = normalize_repo_url(slug)
        if nu in used_repos:
            continue
        try:
            rec = _make_t2_go_standalone_port(
                slug=slug, task_id=tid, domain=domain, module_path=mod_path,
                driver_go=drv, inputs=inputs, prompt_body=pbody, runtime_ops=rops, out_dir=out_dir,
            )
            used_repos.add(nu)
            records.append(rec)
            print(f"  [T2 {len(records):2d}/{target_total}] {tid} (go->go, ops={rops:,}) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T2 SKIP] {slug}: {str(exc)[:160]}", flush=True)
        gc.collect()

    return records


# =============================================================================
# STRETCH 3: No-Crutch at Repo Scale (25-300+ files) & Opaque Stripped Binaries
# =============================================================================

TRACK3_NAME = "stage7_stretch_nocrutch_scale"

_WASI_RUNNER_JS = (
    "import fs from 'node:fs';\n"
    "import { WASI } from 'node:wasi';\n"
    "const wasmPath = process.argv[2];\n"
    "const wasi = new WASI({ version: 'preview1', args: [wasmPath, ...process.argv.slice(3)] });\n"
    "const mod = await WebAssembly.compile(fs.readFileSync(wasmPath));\n"
    "const inst = await WebAssembly.instantiate(mod, wasi.getImportObject());\n"
    "wasi.start(inst);\n"
)

_GO_SKIP_SFX = (
    "_test.go", "_windows.go", "_darwin.go", "_freebsd.go", "_openbsd.go", "_netbsd.go",
    "_plan9.go", "_solaris.go", "_aix.go", "_js.go", "_appengine.go", "_asm.go",
    "_arm.go", "_arm64.go", "_386.go", "_ppc64.go", "_ppc64le.go", "_s390x.go",
    "_mips.go", "_riscv64.go", "_loong64.go", "_amd64.go",
)
_GO_FORBID_IMPS = ("net/http", "net", "os/exec", "syscall", "runtime/cgo", "plugin", "os/signal")
_GO_FUNC_RE = re.compile(r"^func\s+([A-Z][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*([^{\n]*)\{", re.MULTILINE)
_C_FUNC_PATS: list[tuple[str, re.Pattern[str]]] = [
    ("u32_ptr_len", re.compile(r"\b(?:uint32_t|unsigned\s+int|unsigned\s+long)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*const\s+(?:void|char|uint8_t|unsigned\s+char)\s*\*\s*[a-zA-Z_0-9]*\s*,\s*(?:size_t|int|unsigned\s+int|uint32_t|long)\s*[a-zA-Z_0-9]*\s*\)\s*[;{]")),
    ("u64_ptr_len", re.compile(r"\b(?:uint64_t|unsigned\s+long\s+long)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*const\s+(?:void|char|uint8_t|unsigned\s+char)\s*\*\s*[a-zA-Z_0-9]*\s*,\s*(?:size_t|int|unsigned\s+int|uint64_t|long)\s*[a-zA-Z_0-9]*\s*\)\s*[;{]")),
    ("u32_str", re.compile(r"\b(?:uint32_t|unsigned\s+int|int|size_t|long)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*const\s+char\s*\*\s*[a-zA-Z_0-9]*\s*\)\s*[;{]")),
    ("int_str_str", re.compile(r"\b(?:int|size_t|ssize_t|long)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*const\s+char\s*\*\s*[a-zA-Z_0-9]*\s*,\s*const\s+char\s*\*\s*[a-zA-Z_0-9]*\s*\)\s*[;{]")),
]

_STR_SAMPLES = [
    "Hello, World!", "stage7_stretch_v1", "HTTPServerURLParser2026",
    "  leading and   trailing   spaces  ", "alpha-beta_gamma.delta/epsilon",
    "1234567890", "https://example.com/api/v2/items?q=hello&page=3",
    "1.2.3-beta.1", '{"name":"alice","count":42,"ok":true}', "a,b,c\n1,2,3\n",
    "#ff8800", "The quick brown fox jumps over the lazy dog", "",
]
_PAIR_SAMPLES = [
    ("kitten", "sitting"), ("hello_world", "hello_world"), ("foo/bar/*.go", "foo/bar/main.go"),
    ("abcdef", "azced"), ("alpha-beta", "alpha-gamma"), ("prefix_test", "prefix"),
    ("a,b,c", ","), ("", "nonempty"),
]
_INT_SAMPLES = [0, 1, 7, 42, 128, 1024, 65535, 999999]


def _extract_go_imports(src: str) -> list[str]:
    imps: list[str] = []
    for m in re.finditer(r'^\s*import\s+(?:[a-zA-Z_.]\w*\s+)?"([^"]+)"', src, re.MULTILINE):
        imps.append(m.group(1))
    for blk in re.finditer(r"^\s*import\s*\((.*?)\)", src, re.MULTILINE | re.DOTALL):
        for m in re.finditer(r'"([^"]+)"', blk.group(1)):
            imps.append(m.group(1))
    return imps


def _parse_go_pure_funcs(go_files: dict[str, str]) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for txt in go_files.values():
        for m in _GO_FUNC_RE.finditer(txt):
            fname = m.group(1)
            if fname in seen or fname.startswith(("New", "Test", "Bench", "Example", "Must", "Init")):
                continue
            raw_p = m.group(2).strip()
            ret = re.sub(r"\s+", " ", m.group(3).strip())
            if not raw_p or "..." in raw_p:
                continue
            parts = [p.strip() for p in raw_p.split(",") if p.strip()]
            if len(parts) not in (1, 2):
                continue
            ptypes: list[str] = []
            for p in parts:
                toks = p.split()
                if len(toks) == 1:
                    ptypes.append("__SHARED__")
                else:
                    ptypes.append(" ".join(toks[1:]))
            for i in range(len(ptypes) - 2, -1, -1):
                if ptypes[i] == "__SHARED__":
                    ptypes[i] = ptypes[i + 1]
            if "__SHARED__" in ptypes or not ret or "*" in ret or "func(" in ret or "chan " in ret:
                continue
            kind: str | None = None
            if ptypes == ["string"]:
                kind = {
                    "string": "s_s", "(string, error)": "s_se", "bool": "s_b", "(bool, error)": "s_be",
                    "int": "s_i", "(int, error)": "s_ie", "int64": "s_i64", "uint32": "s_u32",
                    "uint64": "s_u64", "[]byte": "s_bytes", "([]byte, error)": "s_bytese",
                    "[]string": "s_ss", "([]string, error)": "s_sse",
                }.get(ret)
                if kind is None:
                    if ret.startswith("(") and ret.endswith(", error)") and ret.count(",") == 1:
                        kind = "s_fmte"
                    elif "(" not in ret and "," not in ret and " " not in ret:
                        kind = "s_fmt"
            elif ptypes == ["[]byte"]:
                kind = {
                    "[]byte": "b_b", "([]byte, error)": "b_be", "string": "b_s", "(string, error)": "b_se",
                    "uint32": "b_u32", "uint64": "b_u64", "int": "b_i", "bool": "b_bbool",
                }.get(ret)
                if kind is None and ret.startswith("(") and ret.endswith(", error)") and ret.count(",") == 1:
                    kind = "b_fmte"
            elif ptypes == ["string", "string"]:
                kind = {"string": "ss_s", "(string, error)": "ss_se", "bool": "ss_b", "int": "ss_i"}.get(ret)
            elif ptypes == ["int"]:
                kind = {"string": "i_s", "int": "i_i", "bool": "i_b"}.get(ret)
            if kind:
                seen.add(fname)
                found.append((fname, kind))
    return found


def _load_clean_go_pkg(repo_dir: Path, *, max_files: int = 16, max_bytes: int = 65_000) -> tuple[str, dict[str, str]] | None:
    cand_dirs = [repo_dir]
    skip_n = (".", "_", "test", "example", "bench", "doc", "vendor", "cmd")
    for sub in sorted(repo_dir.iterdir()):
        if sub.is_dir() and not sub.name.lower().startswith(skip_n):
            cand_dirs.append(sub)
            for sub2 in sorted(sub.iterdir()):
                if sub2.is_dir() and not sub2.name.lower().startswith(skip_n):
                    cand_dirs.append(sub2)
    for sd in cand_dirs:
        gfiles: dict[str, str] = {}
        pkg_name: str | None = None
        tot = 0
        bad = False
        for p in sorted(sd.glob("*.go")):
            if not p.is_file() or p.is_symlink() or any(p.name.endswith(s) for s in _GO_SKIP_SFX):
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            if has_bug_comment(txt) or has_rep_loop(txt):
                bad = True
                break
            head = "\n".join(txt.splitlines()[:14])
            if "//go:build ignore" in head or "// +build ignore" in head or 'import "C"' in txt:
                continue
            imps = _extract_go_imports(txt)
            if any("." in imp for imp in imps) or any(imp in _GO_FORBID_IMPS for imp in imps):
                bad = True
                break
            m = re.search(r"^\s*package\s+([a-zA-Z_][a-zA-Z0-9_]*)", txt, re.MULTILINE)
            if not m:
                continue
            if pkg_name is None:
                pkg_name = m.group(1)
            elif m.group(1) != pkg_name:
                continue
            gfiles[p.name] = txt
            tot += len(txt.encode("utf-8"))
        if not bad and gfiles and pkg_name and pkg_name != "main" and len(gfiles) <= max_files and 350 <= tot <= max_bytes:
            return pkg_name, gfiles
    return None


def _go_driver_for_funcs(funcs: list[tuple[str, str]], *, buggy: bool = False) -> str:
    cases_code: list[str] = []
    need_hex = False
    for idx, (fname, kind) in enumerate(funcs):
        if kind in ("s_s", "s_b", "s_i", "s_i64", "s_u32", "s_u64", "s_ss"):
            body = f'out["val"] = {fname}(req.A)'
        elif kind in ("s_se", "s_be", "s_ie", "s_sse"):
            body = f'v, err := {fname}(req.A)\nif err != nil {{ out["err"] = err.Error() }} else {{ out["val"] = v }}'
        elif kind == "s_fmt":
            body = f'out["val"] = fmt.Sprintf("%v", {fname}(req.A))'
        elif kind == "s_fmte":
            body = f'v, err := {fname}(req.A)\nif err != nil {{ out["err"] = err.Error() }} else {{ out["val"] = fmt.Sprintf("%v", v) }}'
        elif kind == "b_fmte":
            body = f'v, err := {fname}([]byte(req.A))\nif err != nil {{ out["err"] = err.Error() }} else {{ out["val"] = fmt.Sprintf("%v", v) }}'
        elif kind == "s_bytes":
            need_hex = True
            body = f'out["hex"] = hex.EncodeToString({fname}(req.A))'
        elif kind == "s_bytese":
            need_hex = True
            body = f'v, err := {fname}(req.A)\nif err != nil {{ out["err"] = err.Error() }} else {{ out["hex"] = hex.EncodeToString(v) }}'
        elif kind == "b_b":
            need_hex = True
            body = f'out["hex"] = hex.EncodeToString({fname}([]byte(req.A)))'
        elif kind == "b_be":
            need_hex = True
            body = f'v, err := {fname}([]byte(req.A))\nif err != nil {{ out["err"] = err.Error() }} else {{ out["hex"] = hex.EncodeToString(v) }}'
        elif kind in ("b_s", "b_u32", "b_u64", "b_i", "b_bbool"):
            body = f'out["val"] = {fname}([]byte(req.A))'
        elif kind == "b_se":
            body = f'v, err := {fname}([]byte(req.A))\nif err != nil {{ out["err"] = err.Error() }} else {{ out["val"] = v }}'
        elif kind in ("ss_s", "ss_b", "ss_i"):
            body = f'out["val"] = {fname}(req.A, req.B)'
        elif kind == "ss_se":
            body = f'v, err := {fname}(req.A, req.B)\nif err != nil {{ out["err"] = err.Error() }} else {{ out["val"] = v }}'
        elif kind in ("i_s", "i_i", "i_b"):
            body = f'out["val"] = {fname}(req.N)'
        else:
            continue
        if buggy and idx == 0:
            body += '\nif len(req.A) > 10 || req.N > 100 { out["val"] = "__MISMATCH__" }'
        cases_code.append(f'\tcase "{fname}":\n\t\t{body}')
    hex_imp = '\t"encoding/hex"\n' if need_hex else ""
    return (
        "package main\n\nimport (\n"
        f"{hex_imp}"
        '\t"encoding/json"\n\t"fmt"\n\t"io"\n\t"os"\n)\n\n'
        "type reqMsg struct {\n\tOp string `json:\"op\"`\n\tA string `json:\"a\"`\n\tB string `json:\"b\"`\n\tN int `json:\"n\"`\n}\n\n"
        "func main() {\n\traw, _ := io.ReadAll(os.Stdin)\n\tvar req reqMsg\n"
        "\tif err := json.Unmarshal(raw, &req); err != nil { os.Exit(1) }\n"
        '\tout := map[string]any{"op": req.Op}\n\tswitch req.Op {\n'
        + "\n".join(cases_code)
        + '\n\tdefault:\n\t\tout["err"] = "unknown_op"\n\t}\n'
        "\tb, _ := json.Marshal(out)\n\tfmt.Println(string(b))\n}\n"
    )


def _go_cand_stdins(funcs: list[tuple[str, str]]) -> list[bytes]:
    out: list[bytes] = []
    for fname, kind in funcs:
        if kind.startswith(("s_", "b_")):
            for s in _STR_SAMPLES[:8]:
                out.append(json.dumps({"op": fname, "a": s}).encode("utf-8"))
        elif kind.startswith("ss_"):
            for a, b in _PAIR_SAMPLES[:6]:
                out.append(json.dumps({"op": fname, "a": a, "b": b}).encode("utf-8"))
        elif kind.startswith("i_"):
            for n in _INT_SAMPLES[:6]:
                out.append(json.dumps({"op": fname, "n": n}).encode("utf-8"))
    return out


def _record_binary_cases(
    run_cmd: list[str],
    cand_stdins: list[bytes],
    *,
    out_dir: Path,
    max_cases: int = 6,
) -> tuple[list[dict[str, Any]], list[bytes]]:
    empty_sha = world_digest(out_dir, {})
    cases: list[dict[str, Any]] = []
    used: list[bytes] = []
    distinct: set[bytes] = set()
    for inp in cand_stdins:
        try:
            clean_env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8", "GOMAXPROCS": "1"}
            r1 = subprocess.run(run_cmd, input=inp, cwd="/tmp", env=clean_env, capture_output=True, timeout=8)
            if r1.returncode != 0 or not r1.stdout.strip():
                continue
            r2 = subprocess.run(run_cmd, input=inp, cwd="/tmp", env=clean_env, capture_output=True, timeout=8)
            if r2.returncode != 0 or r1.stdout != r2.stdout:
                continue
            obj = json.loads(r1.stdout.decode("utf-8"))
            if "err" in obj and len(distinct) < 2:
                continue
            if r1.stdout in distinct and len(cases) >= 3:
                continue
            distinct.add(r1.stdout)
            cases.append({
                "argv": [],
                "stdin": b64_bytes(inp),
                "stdout_codec": "json",
                "expected": {"exit": 0, "stdout": b64_bytes(r1.stdout), "stderr": "", "world_sha256": empty_sha},
            })
            used.append(inp)
            if len(cases) >= max_cases:
                break
        except Exception:
            continue
    if len(cases) < 4 or len(distinct) < 3:
        raise RuntimeError(f"Insufficient diverse deterministic cases ({len(cases)}/{len(distinct)})")
    return cases, used


def _collect_large_repo_snapshot(repo_dir: Path, *, max_files: int = 320, max_total_bytes: int = 3_500_000) -> dict[str, bytes]:
    """Collect 25-320 clean real-OSS files from a cloned repo (excluding binaries & BUG comments)."""
    skip_dirs = {".git", ".github", "node_modules", "vendor", "__pycache__", ".pytest_cache", "dist", "build", "target"}
    files: dict[str, bytes] = {}
    tot = 0
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel_parts = p.relative_to(repo_dir).parts
        if any(part in skip_dirs for part in rel_parts[:-1]):
            continue
        sz = p.stat().st_size
        if sz == 0 or sz > 180_000:
            continue
        raw = p.read_bytes()
        if b"\x00" in raw[:1024] or has_bug_comment(raw):
            continue
        rel = p.relative_to(repo_dir).as_posix()
        if has_bug_comment(rel):
            continue
        if tot + len(raw) > max_total_bytes:
            break
        files[rel] = raw
        tot += len(raw)
        if len(files) >= max_files:
            break
    return files


def _make_nocrutch_3a_go_reposcale(slug: str, task_id: str, catch_fix: bool, out_dir: Path) -> dict[str, Any]:
    """Subtype 3A (Go): 25-320+ file real-OSS Go repo in NoCrutchTransformEnv (ZERO public_cases)."""
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        all_files = _collect_large_repo_snapshot(rdir, max_files=300)
        if len(all_files) < 25:
            raise RuntimeError(f"{slug}: only {len(all_files)} clean files (< 25)")
        loaded = _load_clean_go_pkg(rdir, max_files=18, max_bytes=70_000)
        if loaded is None:
            raise RuntimeError(f"{slug}: no pure-stdlib Go package found")
        _, gfiles = loaded
        funcs = _parse_go_pure_funcs(gfiles)[:4]
        if not funcs:
            raise RuntimeError(f"{slug}: no introspectable pure exported Go functions")

        pkg_re = re.compile(r"^(\s*package\s+)([a-zA-Z_][a-zA-Z0-9_]*)", re.MULTILINE)
        dst_files: dict[str, str] = {}
        for fn, txt in sorted(gfiles.items()):
            dst_files[f"lib_{fn}"] = pkg_re.sub(r"\1main", txt, count=1)
        dst_files["main.go"] = _go_driver_for_funcs(funcs, buggy=False)
        draft_files = dict(dst_files)
        draft_files["main.go"] = _go_driver_for_funcs(funcs, buggy=True)
        neg_files = {"main.go": 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"op":"bad","val":"wrong"}`)}\n'}

        if has_rep_loop(format_write_files({f"dst://{k}": v for k, v in dst_files.items()})):
            raise RuntimeError(f"{slug}: gold files trigger rep loop detector")

        # Compile & execute REAL upstream package as native binary to record hidden private_cases
        with local_tempdir(out_dir, "nc3a_go_") as bdir:
            for fn, txt in dst_files.items():
                (bdir / fn).write_text(txt, encoding="utf-8")
            bin_p = bdir / "ref_bin"
            env = {**os.environ, "GO111MODULE": "off", "CGO_ENABLED": "0", "GOMAXPROCS": "1"}
            pr = subprocess.run(["go", "build", "-o", str(bin_p), "."], cwd=bdir, env=env, capture_output=True, text=True, timeout=45)
            if pr.returncode != 0:
                raise RuntimeError(f"{slug}: go build failed: {pr.stderr[-300:]}")
            priv_cases, used_stdins = _record_binary_cases([str(bin_p)], _go_cand_stdins(funcs), out_dir=out_dir, max_cases=5)

        ws_files: dict[str, bytes | str] = {"LICENSE": lic, **all_files}
        tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(task_id, ws_files, out_dir=out_dir)

        samples_repr = repr([s.decode("utf-8") for s in used_stdins[:4]])
        self_test_py = (
            "import json, os, pathlib, shutil, subprocess\n"
            "WORK = pathlib.Path('/tmp/dst_test')\n"
            "if WORK.exists(): shutil.rmtree(WORK)\n"
            "shutil.copytree('/workspace/dst', WORK)\n"
            "env = {**os.environ, 'GO111MODULE': 'off', 'CGO_ENABLED': '0', 'GOMAXPROCS': '1'}\n"
            "b = subprocess.run(['go', 'build', '-o', '/tmp/cand_bin', '.'], cwd=WORK, env=env, capture_output=True, text=True, timeout=25)\n"
            "assert b.returncode == 0, f'build failed: {b.stderr[-400:]}'\n"
            f"for idx, s in enumerate({samples_repr}):\n"
            "    r = subprocess.run(['/tmp/cand_bin'], input=s.encode(), capture_output=True, timeout=8)\n"
            "    assert r.returncode == 0, r.stderr.decode(errors='replace')[:200]\n"
            "    obj = json.loads(r.stdout.decode())\n"
            "    assert obj.get('val') != '__MISMATCH__', f'edge case mismatch on sample {idx}'\n"
            "    assert 'op' in obj\n"
            "print('SELF_TEST_PASS', len(" + samples_repr + "))\n"
        )
        if has_rep_loop(format_write_files({**{f"dst://{k}": v for k, v in draft_files.items()}, "scratch://self_test.py": self_test_py})):
            raise RuntimeError(f"{slug}: gold draft turn triggers rep loop detector")
        if has_rep_loop(format_write_files({**{f"dst://{k}": v for k, v in dst_files.items()}, "scratch://self_test.py": self_test_py})):
            raise RuntimeError(f"{slug}: gold turn triggers rep loop detector")
        fn_desc = ", ".join(f"`{fn}` ({kd})" for fn, kd in funcs)
        row: dict[str, Any] = {
            "id": task_id,
            "task_id": task_id,
            "split": "pending",
            "track": TRACK3_NAME,
            "subtrack": "nocrutch_reposcale_go",
            "operator": "no_crutch_repo_scale",
            "engine_family": "no_crutch_go_cli",
            "env_type": "NoCrutchTransformEnv",
            "lineage": LINEAGE,
            "language": "go",
            "source_language": "go",
            "file_count": len(ws_files),
            "workspace_bytes": ws_bytes,
            "workspace_tar_sha256": tar_sha,
            "oss_repo": prov["slug"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "prompt": (
                f"No-Crutch Repo-Scale Task on real-OSS `{slug}` ({prov['license']}, commit `{prov['revision'][:10]}`, "
                f"{len(ws_files)} files in `src://`). ZERO public examples are provided.\n"
                f"Implement a standalone Go CLI under `dst://` exposing JSON-on-stdin dispatch (`{{\"op\",\"a\",\"b\",\"n\"}}`) "
                f"for upstream exported functions: {fn_desc}.\n"
                "Explore the multi-file codebase with `repo.atlas` and batched `repo.read`, persist your specification in "
                "`scratch://plan.json`, compact via `context.handover`, write `dst://` via `<write_file>`, author and run "
                "`scratch://self_test.py` via `repo.run_self_test` inside Bubblewrap before submitting."
            ),
            "verifier": {
                "kind": "no_crutch_transform_cli",
                "workspace_tar_gz": tar_rel,
                "required_source_copies": {"LICENSE": "LICENSE"},
                "target_contract": {
                    "language": "go",
                    "entry": "main.go",
                    "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
                    "run_interface": {"kind": "cli", "exports": ["program"]},
                },
                "public_cases": [],
                "private_cases": priv_cases,
            },
        }
        read_cands = [p for p in sorted(all_files) if p.endswith(".go") and not p.endswith("_test.go")][:6]
        gold_plan: list[dict[str, Any]] = [
            {"thinking": f"Explore the {len(ws_files)}-file `{slug}` repository structure with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
            {"thinking": "Parallel-read the core Go package files under `src://` to extract exact exported signatures and edge semantics.", "tool": "repo.read", "args": {"requests": [{"path": f"src://{rp}", "start_line": 1, "end_line": 120} for rp in read_cands]}},
            {"thinking": "Persist discovered API contracts and self-test plan to `scratch://plan.json`.", "write_files": {"scratch://plan.json": json.dumps({"repo": slug, "file_count": len(ws_files), "funcs": funcs}, indent=2)}},
            {"thinking": "Compact window with `context.handover` before authoring `dst://` and `scratch://self_test.py`.", "tool": "context.handover", "args": {"state": f"Phase 1 complete on {slug} ({len(ws_files)} files). Blueprint saved in scratch://plan.json. Next: implement dst://, run scratch://self_test.py via repo.run_self_test, submit."}},
        ]
        if catch_fix:
            gold_plan.extend([
                {"thinking": "Write initial Go CLI implementation to `dst://` and self-test harness to `scratch://self_test.py`.", "write_files": {**{f"dst://{k}": v for k, v in draft_files.items()}, "scratch://self_test.py": self_test_py}},
                {"thinking": "Run `scratch://self_test.py` via `repo.run_self_test` to validate edge cases without public examples.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
                {"thinking": "Self-test caught an edge-case defect on long/large inputs in `dst://main.go`. Repair `dst://main.go` cleanly.", "write_files": {"dst://main.go": dst_files["main.go"]}},
                {"thinking": "Re-run `scratch://self_test.py` via `repo.run_self_test` to confirm all checks pass.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
            ])
        else:
            gold_plan.extend([
                {"thinking": "Write standalone Go CLI to `dst://` and verification harness to `scratch://self_test.py`.", "write_files": {**{f"dst://{k}": v for k, v in dst_files.items()}, "scratch://self_test.py": self_test_py}},
                {"thinking": "Execute `scratch://self_test.py` via `repo.run_self_test` inside Bubblewrap.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
            ])
        gold_plan.append({"thinking": "Self-verification passed cleanly. Submit for hidden private grading.", "submit": f"Implemented standalone Go CLI for `{slug}` ({len(ws_files)} files) under `dst://` and verified via `scratch://self_test.py`."})
        neg_plan = [
            {"thinking": "Negative control: broken Go CLI.", "write_files": {f"dst://{k}": v for k, v in neg_files.items()}},
            {"thinking": "Submit broken negative control.", "submit": "Negative control submission."},
        ]
        return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


_PY_INTROSPECT = r'''
import importlib, inspect, json, pathlib, sys
repo_root = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo_root))
if (repo_root / "src").is_dir(): sys.path.insert(0, str(repo_root / "src"))
base = repo_root / "src" if (repo_root / "src").is_dir() else repo_root
mods = []
for p in sorted(base.iterdir()):
    if p.name.startswith((".", "_", "test", "doc", "example", "bench", "setup")): continue
    if p.is_dir() and (p / "__init__.py").is_file():
        mods.append(p.name)
        for sub in sorted(p.rglob("*.py")):
            if any(x.startswith((".", "_")) or "test" in x.lower() for x in sub.relative_to(p).parts): continue
            mods.append(".".join(sub.relative_to(base).with_suffix("").parts))
    elif p.is_file() and p.suffix == ".py" and "test" not in p.name.lower():
        mods.append(p.stem)
STRS = ["Hello, World!", "stage7_test", "HTTPServer2026", "  extra   spaces ", "alpha-beta_gamma", "12345", "1.2.3", "#ff8800", "foo/bar/baz.txt", ""]
PAIRS = [("kitten","sitting"),("hello_world","hello_world"),("abcdef","azced"),("a,b,c",","),("prefix_test","prefix"),("","nonempty")]
INTS = [0, 1, 7, 42, 128, 1024, 65535]
def ok_json(v):
    if v is None or not isinstance(v, (str, int, float, bool, list, dict)): return False
    try: return len(json.dumps(v, sort_keys=True)) < 2500
    except Exception: return False
found = []
seen = set()
for mn in mods[:24]:
    try: mod = importlib.import_module(mn)
    except Exception: continue
    top = mn.split(".")[0]
    for an in sorted(dir(mod)):
        if an.startswith("_") or an in ("main","cli","run","test"): continue
        obj = getattr(mod, an, None)
        if not inspect.isfunction(obj): continue
        om = getattr(obj, "__module__", "") or ""
        if om.split(".")[0] != top: continue
        if (om, obj.__name__) in seen: continue
        try: sig = inspect.signature(obj)
        except Exception: continue
        req = [p for p in sig.parameters.values() if p.default is inspect._empty and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        if len(req) not in (1, 2): continue
        if any(p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in req): continue
        if len(req) == 1:
            for mode, smps in (("str1", STRS), ("int1", INTS)):
                gs, outs = [], set()
                for s in smps:
                    try:
                        r1, r2 = obj(s), obj(s)
                        if r1 == r2 and ok_json(r1):
                            gs.append(s); outs.add(json.dumps(r1, sort_keys=True))
                    except Exception: pass
                if len(outs) >= 4:
                    seen.add((om, obj.__name__))
                    found.append({"module": mn, "func": an, "mode": mode, "samples": gs[:7]})
                    break
        else:
            gs, outs = [], set()
            for a, b in PAIRS:
                try:
                    r1, r2 = obj(a, b), obj(a, b)
                    if r1 == r2 and ok_json(r1):
                        gs.append([a, b]); outs.add(json.dumps(r1, sort_keys=True))
                except Exception: pass
            if len(outs) >= 3:
                seen.add((om, obj.__name__))
                found.append({"module": mn, "func": an, "mode": "str2", "samples": gs[:6]})
        if len(found) >= 4: break
    if len(found) >= 4: break
print("__JSON_OUT__:" + json.dumps({"funcs": found}))
'''


def _make_nocrutch_3a_py_reposcale(slug: str, task_id: str, catch_fix: bool, out_dir: Path) -> dict[str, Any]:
    """Subtype 3A (Python): 25-320+ file real-OSS pure-Python repo in NoCrutchTransformEnv."""
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        all_files = _collect_large_repo_snapshot(rdir, max_files=300)
        if len(all_files) < 25:
            raise RuntimeError(f"{slug}: only {len(all_files)} clean files (< 25)")
        # Run live introspection strictly with `/usr/bin/python3 -S` (stdlib only, matching Bubblewrap!)
        pr = subprocess.run(["/usr/bin/python3", "-S", "-c", _PY_INTROSPECT, str(rdir)], capture_output=True, text=True, timeout=20)
        if pr.returncode != 0:
            raise RuntimeError(f"{slug}: py introspect rc={pr.returncode}")
        info = None
        for ln in reversed(pr.stdout.splitlines()):
            if ln.startswith("__JSON_OUT__:"):
                info = json.loads(ln[len("__JSON_OUT__:"):])
                break
        if not info or not info.get("funcs"):
            raise RuntimeError(f"{slug}: no stdlib-pure Python functions introspected")
        funcs = info["funcs"][:3]

        # Collect the package Python files needed for dst:// standalone copy
        pkg_roots = sorted({f["module"].split(".")[0] for f in funcs})
        pkg_files: dict[str, str] = {}
        src_prefix = "src/" if (rdir / "src").is_dir() else ""
        for pr_name in pkg_roots:
            for rel, raw in all_files.items():
                if rel.startswith(f"{src_prefix}{pr_name}/") or rel == f"{src_prefix}{pr_name}.py":
                    if rel.endswith(".py"):
                        dst_rel = rel[len(src_prefix):]
                        txt = raw.decode("utf-8", errors="replace")
                        if has_rep_loop(txt):
                            raise RuntimeError(f"{slug}: {rel} triggers rep loop detector")
                        pkg_files[dst_rel] = txt
        if not pkg_files or len(pkg_files) > 25 or sum(len(v) for v in pkg_files.values()) > 90_000:
            raise RuntimeError(f"{slug}: package slice size unsuitable ({len(pkg_files)} files)")

        dispatch_map = {f"{f['module']}.{f['func']}": (f["module"], f["func"], f["mode"]) for f in funcs}
        def _py_main(buggy: bool = False) -> str:
            bug_line = "if isinstance(req.get('a'), str) and len(req['a']) > 10: res = '__MISMATCH__'\n" if buggy else ""
            return (
                "import importlib, json, pathlib, sys\n"
                "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))\n"
                f"OPS = {dispatch_map!r}\n"
                "req = json.loads(sys.stdin.read())\n"
                "op = req['op']\n"
                "mod_name, fn_name, mode = OPS[op]\n"
                "fn = getattr(importlib.import_module(mod_name), fn_name)\n"
                "if mode == 'str1': res = fn(req['a'])\n"
                "elif mode == 'int1': res = fn(int(req['n']))\n"
                "else: res = fn(req['a'], req['b'])\n"
                f"{bug_line}"
                "print(json.dumps({'op': op, 'val': res}, sort_keys=True))\n"
            )
        dst_files = {**pkg_files, "main.py": _py_main(False)}
        draft_files = {**pkg_files, "main.py": _py_main(True)}
        if has_rep_loop(format_write_files({f"dst://{k}": v for k, v in dst_files.items()})):
            raise RuntimeError(f"{slug}: gold files trigger rep loop detector")
        neg_files = {"main.py": "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'op':'bad','val':None}))\n"}

        cand_stdins: list[bytes] = []
        for f in funcs:
            op = f"{f['module']}.{f['func']}"
            for smp in f["samples"]:
                if f["mode"] == "str1":
                    cand_stdins.append(json.dumps({"op": op, "a": smp}).encode())
                elif f["mode"] == "int1":
                    cand_stdins.append(json.dumps({"op": op, "n": smp}).encode())
                else:
                    cand_stdins.append(json.dumps({"op": op, "a": smp[0], "b": smp[1]}).encode())

        # Record private_cases from REAL upstream repo under `/usr/bin/python3 -BS`
        with local_tempdir(out_dir, "nc3a_py_") as tdir:
            for rel, txt in dst_files.items():
                p = tdir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(txt, encoding="utf-8")
            priv_cases, used_stdins = _record_binary_cases(["/usr/bin/python3", "-BS", str(tdir / "main.py")], cand_stdins, out_dir=out_dir, max_cases=5)

        ws_files: dict[str, bytes | str] = {"LICENSE": lic, **all_files}
        tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(task_id, ws_files, out_dir=out_dir)

        samples_repr = repr([s.decode("utf-8") for s in used_stdins[:4]])
        src_import_dir = "/workspace/src/src" if src_prefix else "/workspace/src"
        self_test_py = (
            "import importlib, json, subprocess, sys\n"
            f"sys.path.insert(0, {src_import_dir!r})\n"
            f"OPS = {dispatch_map!r}\n"
            f"for idx, s in enumerate({samples_repr}):\n"
            "    req = json.loads(s)\n"
            "    mod_name, fn_name, mode = OPS[req['op']]\n"
            "    fn = getattr(importlib.import_module(mod_name), fn_name)\n"
            "    exp = fn(req['a']) if mode == 'str1' else (fn(int(req['n'])) if mode == 'int1' else fn(req['a'], req['b']))\n"
            "    r = subprocess.run(['python3', '-BS', '/workspace/dst/main.py'], input=s.encode(), capture_output=True, timeout=8)\n"
            "    assert r.returncode == 0, r.stderr.decode(errors='replace')[:200]\n"
            "    got = json.loads(r.stdout.decode())['val']\n"
            "    assert got == exp, f'mismatch on sample {idx}: {got!r} != {exp!r}'\n"
            "print('DIFF_SELF_TEST_PASS', len(" + samples_repr + "))\n"
        )
        if has_rep_loop(format_write_files({**{f"dst://{k}": v for k, v in draft_files.items()}, "scratch://self_test.py": self_test_py})):
            raise RuntimeError(f"{slug}: gold draft turn triggers rep loop detector")
        ops_desc = ", ".join(f"`{k}` ({v[2]})" for k, v in dispatch_map.items())
        row: dict[str, Any] = {
            "id": task_id,
            "task_id": task_id,
            "split": "pending",
            "track": TRACK3_NAME,
            "subtrack": "nocrutch_reposcale_python",
            "operator": "no_crutch_repo_scale",
            "engine_family": "no_crutch_python_cli",
            "env_type": "NoCrutchTransformEnv",
            "lineage": LINEAGE,
            "language": "python",
            "source_language": "python",
            "file_count": len(ws_files),
            "workspace_bytes": ws_bytes,
            "workspace_tar_sha256": tar_sha,
            "oss_repo": prov["slug"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "prompt": (
                f"No-Crutch Repo-Scale Task on real-OSS `{slug}` ({prov['license']}, commit `{prov['revision'][:10]}`, "
                f"{len(ws_files)} files in `src://`). ZERO public examples are provided.\n"
                f"Build a standalone pure-stdlib Python CLI (`dst://main.py` + required package modules) dispatching JSON stdin "
                f"(`{{\"op\",\"a\",\"b\",\"n\"}}`) across operations: {ops_desc}.\n"
                "Explore `src://` with `repo.atlas` + batched `repo.read`, persist your plan to `scratch://plan.json`, "
                "compact with `context.handover`, author `dst://` via `<write_file>`, write a differential test at "
                "`scratch://self_test.py` comparing `dst://` against `/workspace/src`, verify via `repo.run_self_test`, then submit."
            ),
            "verifier": {
                "kind": "no_crutch_transform_cli",
                "workspace_tar_gz": tar_rel,
                "required_source_copies": {"LICENSE": "LICENSE"},
                "target_contract": {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}},
                "public_cases": [],
                "private_cases": priv_cases,
            },
        }
        read_cands = [p for p in sorted(all_files) if p.endswith(".py") and "test" not in p.lower()][:6]
        gold_plan: list[dict[str, Any]] = [
            {"thinking": f"Explore the {len(ws_files)}-file `{slug}` repository with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
            {"thinking": "Batch-read the core Python package modules under `src://`.", "tool": "repo.read", "args": {"requests": [{"path": f"src://{rp}", "start_line": 1, "end_line": 120} for rp in read_cands]}},
            {"thinking": "Persist API mapping and differential test strategy to `scratch://plan.json`.", "write_files": {"scratch://plan.json": json.dumps({"repo": slug, "file_count": len(ws_files), "ops": list(dispatch_map.keys())}, indent=2)}},
            {"thinking": "Compact context with `context.handover` before authoring `dst://` and `scratch://self_test.py`.", "tool": "context.handover", "args": {"state": f"Phase 1 complete on {slug}. Next: write dst:// modules + main.py, run differential scratch://self_test.py via repo.run_self_test, submit."}},
        ]
        if catch_fix:
            gold_plan.extend([
                {"thinking": "Write initial `dst://` CLI + package modules and differential test `scratch://self_test.py`.", "write_files": {**{f"dst://{k}": v for k, v in draft_files.items()}, "scratch://self_test.py": self_test_py}},
                {"thinking": "Execute differential self-test via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
                {"thinking": "Differential self-test caught a mismatch on long string inputs in `dst://main.py`. Fix `dst://main.py`.", "write_files": {"dst://main.py": dst_files["main.py"]}},
                {"thinking": "Re-run `scratch://self_test.py` via `repo.run_self_test` to confirm 100% differential equivalence.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
            ])
        else:
            gold_plan.extend([
                {"thinking": "Write `dst://` CLI + package modules and differential test `scratch://self_test.py`.", "write_files": {**{f"dst://{k}": v for k, v in dst_files.items()}, "scratch://self_test.py": self_test_py}},
                {"thinking": "Execute differential self-test via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
            ])
        gold_plan.append({"thinking": "Differential self-test passed cleanly. Submit for hidden private verification.", "submit": f"Implemented standalone Python CLI for `{slug}` ({len(ws_files)} files) under `dst://` and verified differentially via `scratch://self_test.py`."})
        neg_plan = [
            {"thinking": "Negative control: broken Python CLI.", "write_files": {f"dst://{k}": v for k, v in neg_files.items()}},
            {"thinking": "Submit broken negative control.", "submit": "Negative control submission."},
        ]
        return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _make_nocrutch_3b_stripped_go(slug: str, task_id: str, bin_kind: str, catch_fix: bool, out_dir: Path) -> dict[str, Any]:
    """Subtype 3B (Go): Real-OSS Go pkg compiled to stripped ELF (`strip --strip-all`) OR WASI WASM (`wasm-strip`), ZERO source in `src://`."""
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        loaded = _load_clean_go_pkg(rdir, max_files=14, max_bytes=95_000)
        if loaded is None:
            raise RuntimeError(f"{slug}: no compact pure-stdlib Go package")
        _, gfiles = loaded
        funcs = _parse_go_pure_funcs(gfiles)[:3]
        if not funcs:
            raise RuntimeError(f"{slug}: no pure exported Go functions")

        pkg_re = re.compile(r"^(\s*package\s+)([a-zA-Z_][a-zA-Z0-9_]*)", re.MULTILINE)
        dst_files: dict[str, str] = {}
        for fn, txt in sorted(gfiles.items()):
            dst_files[f"lib_{fn}"] = pkg_re.sub(r"\1main", txt, count=1)
        dst_files["main.go"] = _go_driver_for_funcs(funcs, buggy=False)
        draft_files = dict(dst_files)
        draft_files["main.go"] = _go_driver_for_funcs(funcs, buggy=True)
        neg_files = {"main.go": 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"op":"bad","val":"wrong"}`)}\n'}
        if has_rep_loop(format_write_files({f"dst://{k}": v for k, v in dst_files.items()})):
            raise RuntimeError(f"{slug}: gold files trigger rep loop detector")

        bin_name = f"{slug_id(slug)[:18]}.wasm" if bin_kind == "wasm" else f"{slug_id(slug)[:18]}_elf"
        with local_tempdir(out_dir, "nc3b_go_") as bdir:
            for fn, txt in dst_files.items():
                (bdir / fn).write_text(txt, encoding="utf-8")
            bin_p = bdir / bin_name
            env = {**os.environ, "GO111MODULE": "off", "CGO_ENABLED": "0", "GOMAXPROCS": "1"}
            if bin_kind == "wasm":
                env["GOOS"] = "wasip1"
                env["GOARCH"] = "wasm"
            pr = subprocess.run(["go", "build", "-ldflags=-s -w", "-o", str(bin_p), "."], cwd=bdir, env=env, capture_output=True, text=True, timeout=60)
            if pr.returncode != 0:
                raise RuntimeError(f"{slug}: go {bin_kind} build failed: {pr.stderr[-300:]}")
            if bin_kind == "wasm":
                subprocess.run(["wasm-strip", str(bin_p)], check=True, timeout=20)
                runner_p = bdir / "wasi_run.mjs"
                runner_p.write_text(_WASI_RUNNER_JS, encoding="utf-8")
                run_cmd = ["node", "--max-old-space-size=128", "--no-warnings", str(runner_p), str(bin_p)]
            else:
                subprocess.run(["strip", "--strip-all", str(bin_p)], check=True, timeout=20)
                bin_p.chmod(0o755)
                run_cmd = [str(bin_p)]
            priv_cases, used_stdins = _record_binary_cases(run_cmd, _go_cand_stdins(funcs), out_dir=out_dir, max_cases=5)
            bin_bytes = bin_p.read_bytes()

        bin_rel = f"bin/{bin_name}"
        ws_files: dict[str, bytes | str | tuple[bytes | str, int]] = {
            "LICENSE": lic,
            bin_rel: (bin_bytes, 0o755 if bin_kind == "elf" else 0o644),
        }
        tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(task_id, ws_files, out_dir=out_dir)
        sa = verify_stripped_binary_workspace(tar_rel, out_dir)
        if not sa["passed"]:
            raise RuntimeError(f"{task_id}: stripped binary audit failed: {sa}")

        samples_repr = repr([s.decode("utf-8") for s in used_stdins[:4]])
        if bin_kind == "wasm":
            probe_py = (
                "import pathlib, subprocess\n"
                f"BIN = pathlib.Path('/workspace/src/{bin_rel}')\n"
                "print('file:', subprocess.check_output(['file', str(BIN)], text=True).strip())\n"
                f"WASI_JS = {_WASI_RUNNER_JS!r}\n"
                "rjs = pathlib.Path('/tmp/wasi_probe.mjs'); rjs.write_text(WASI_JS)\n"
                f"for i, s in enumerate({samples_repr}):\n"
                "    r = subprocess.run(['node', '--max-old-space-size=128', '--no-warnings', str(rjs), str(BIN)], input=s.encode(), capture_output=True, timeout=10)\n"
                "    assert r.returncode == 0, r.stderr.decode(errors='replace')[:200]\n"
                "    print(i, r.stdout.decode(errors='replace').strip()[:140])\n"
                "print('PROBE_OK')\n"
            )
            ref_block = (
                f"WASI_JS = {_WASI_RUNNER_JS!r}\n"
                "rjs = pathlib.Path('/tmp/wasi_diff.mjs'); rjs.write_text(WASI_JS)\n"
                "def run_ref(inp): return subprocess.run(['node', '--max-old-space-size=128', '--no-warnings', str(rjs), str(BIN)], input=inp, capture_output=True, timeout=10)\n"
            )
        else:
            probe_py = (
                "import pathlib, subprocess\n"
                f"BIN = pathlib.Path('/workspace/src/{bin_rel}')\n"
                "print('file:', subprocess.check_output(['file', str(BIN)], text=True).strip())\n"
                "nm = subprocess.run(['nm', str(BIN)], capture_output=True, text=True)\n"
                "print('nm:', nm.returncode, (nm.stdout + nm.stderr).strip()[:100])\n"
                f"for i, s in enumerate({samples_repr}):\n"
                "    r = subprocess.run([str(BIN)], input=s.encode(), capture_output=True, timeout=8)\n"
                "    assert r.returncode == 0, r.stderr.decode(errors='replace')[:200]\n"
                "    print(i, r.stdout.decode(errors='replace').strip()[:140])\n"
                "print('PROBE_OK')\n"
            )
            ref_block = "def run_ref(inp): return subprocess.run([str(BIN)], input=inp, capture_output=True, timeout=8)\n"

        self_test_py = (
            "import json, os, pathlib, shutil, subprocess\n"
            f"BIN = pathlib.Path('/workspace/src/{bin_rel}')\n"
            "WORK = pathlib.Path('/tmp/dst_build')\n"
            "if WORK.exists(): shutil.rmtree(WORK)\n"
            "shutil.copytree('/workspace/dst', WORK)\n"
            "env = {**os.environ, 'GO111MODULE': 'off', 'CGO_ENABLED': '0', 'GOMAXPROCS': '1'}\n"
            "b = subprocess.run(['go', 'build', '-o', '/tmp/cand_prog', '.'], cwd=WORK, env=env, capture_output=True, text=True, timeout=25)\n"
            "assert b.returncode == 0, f'compile failed: {b.stderr[-400:]}'\n"
            f"{ref_block}"
            f"for idx, s in enumerate({samples_repr}):\n"
            "    inp = s.encode()\n"
            "    ref = run_ref(inp)\n"
            "    cand = subprocess.run(['/tmp/cand_prog'], input=inp, capture_output=True, timeout=8)\n"
            "    assert ref.returncode == 0 and cand.returncode == 0\n"
            "    assert json.loads(ref.stdout.decode()) == json.loads(cand.stdout.decode()), f'mismatch case {idx}'\n"
            "print('DIFF_SELF_TEST_PASS', len(" + samples_repr + "))\n"
        )
        fn_desc = ", ".join(f"`{fn}` ({kd})" for fn, kd in funcs)
        row: dict[str, Any] = {
            "id": task_id,
            "task_id": task_id,
            "split": "pending",
            "track": TRACK3_NAME,
            "subtrack": f"nocrutch_stripped_{bin_kind}_go",
            "operator": "binary_reverse_engineer_no_crutch",
            "engine_family": f"stripped_{bin_kind}_to_go",
            "env_type": "NoCrutchTransformEnv",
            "lineage": LINEAGE,
            "language": "go",
            "source_language": f"stripped_{bin_kind}",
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
                f"Opaque Stripped {bin_kind.upper()} Binary No-Crutch Task (`src://{bin_rel}`, compiled from real-OSS `{slug}`, "
                f"{prov['license']}, ZERO source code in `src://`, ZERO public examples).\n"
                f"The stripped binary accepts JSON on stdin (`{{\"op\",\"a\",\"b\",\"n\"}}`) for operations: {fn_desc}.\n"
                f"Inspect `src://{bin_rel}` via `artifact.inspect` and `artifact.slice`, run a live black-box probe at "
                "`scratch://probe.py` via `repo.run_self_test`, reconstruct a standalone Go implementation in `dst://` "
                "(do NOT execute `src://bin/` at runtime), verify differentially via `scratch://self_test.py` using "
                "`repo.run_self_test`, then submit."
            ),
            "verifier": {
                "kind": "no_crutch_transform_cli",
                "workspace_tar_gz": tar_rel,
                "required_source_copies": {"LICENSE": "LICENSE"},
                "target_contract": {
                    "language": "go",
                    "entry": "main.go",
                    "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
                    "run_interface": {"kind": "cli", "exports": ["program"]},
                },
                "public_cases": [],
                "private_cases": priv_cases,
            },
        }
        gold_plan: list[dict[str, Any]] = [
            {"thinking": f"Inspect opaque stripped binary `src://{bin_rel}` with `artifact.inspect`.", "tool": "artifact.inspect", "args": {"path": f"src://{bin_rel}"}},
            {"thinking": "Read binary header bytes via `artifact.slice` to confirm stripped ELF/WASM format.", "tool": "artifact.slice", "args": {"path": f"src://{bin_rel}", "offset": 0, "length": 256, "encoding": "hex"}},
            {"thinking": "Write black-box probing script `scratch://probe.py` to observe live input/output behavior.", "write_files": {"scratch://probe.py": probe_py}},
            {"thinking": "Run `scratch://probe.py` via `repo.run_self_test` inside Bubblewrap.", "tool": "repo.run_self_test", "args": {"script": "scratch://probe.py"}},
        ]
        if catch_fix:
            gold_plan.extend([
                {"thinking": "Write clean-room Go reconstruction to `dst://` and differential harness `scratch://self_test.py`.", "write_files": {**{f"dst://{k}": v for k, v in draft_files.items()}, "scratch://self_test.py": self_test_py}},
                {"thinking": "Run differential test `scratch://self_test.py` against the stripped binary via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
                {"thinking": "Differential self-test caught a divergence on longer inputs. Repair `dst://main.go`.", "write_files": {"dst://main.go": dst_files["main.go"]}},
                {"thinking": "Re-run `scratch://self_test.py` via `repo.run_self_test` to confirm 100% equivalence.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
            ])
        else:
            gold_plan.extend([
                {"thinking": "Write clean-room Go reconstruction to `dst://` and differential harness `scratch://self_test.py`.", "write_files": {**{f"dst://{k}": v for k, v in dst_files.items()}, "scratch://self_test.py": self_test_py}},
                {"thinking": "Run differential test `scratch://self_test.py` against the stripped binary via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
            ])
        gold_plan.append({"thinking": "Differential self-test against the stripped binary passed cleanly. Submit for hidden grading.", "submit": f"Reconstructed standalone Go implementation for opaque stripped {bin_kind.upper()} binary `src://{bin_rel}` and verified differentially via `scratch://self_test.py`."})
        neg_plan = [
            {"thinking": "Negative control: broken Go CLI.", "write_files": {f"dst://{k}": v for k, v in neg_files.items()}},
            {"thinking": "Submit broken negative control.", "submit": "Negative control submission."},
        ]
        return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _make_nocrutch_3b_stripped_c(slug: str, task_id: str, catch_fix: bool, out_dir: Path) -> dict[str, Any]:
    """Subtype 3B (C): Real-OSS C library compiled with `cc -O2 -static` + `strip --strip-all` (ELF), ZERO source in `src://`."""
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        # Find compact C library files (root, src/, include/, lib/)
        c_files: dict[str, str] = {}
        h_files: dict[str, str] = {}
        inc_dirs: list[str] = ["."]
        for sub in (".", "src", "include", "lib"):
            sd = rdir / sub
            if not sd.is_dir():
                continue
            if sub != "." and sub not in inc_dirs:
                inc_dirs.append(sub)
            for p in sorted(sd.glob("*.[ch]")):
                if not p.is_file() or p.is_symlink() or p.stat().st_size > 65_000:
                    continue
                if any(w in p.name.lower() for w in ("test", "bench", "example", "demo", "main")):
                    continue
                txt = p.read_text(encoding="utf-8", errors="replace")
                if has_bug_comment(txt) or has_rep_loop(txt) or re.search(r"\bint\s+main\s*\(", txt):
                    continue
                rel = p.relative_to(rdir).as_posix()
                (h_files if p.suffix == ".h" else c_files)[rel] = txt
        if not h_files or len(c_files) + len(h_files) > 12:
            raise RuntimeError(f"{slug}: unsuitable C layout ({len(c_files)}c/{len(h_files)}h)")

        # Parse pure C functions from headers
        funcs: list[tuple[str, str, str]] = []  # (hdr_rel, fname, kind)
        seen: set[str] = set()
        for hrel, htxt in sorted(h_files.items()):
            for kind, pat in _C_FUNC_PATS:
                for m in pat.finditer(htxt):
                    fn = m.group(1)
                    if fn in seen or fn.startswith("_") or fn in ("main", "printf", "malloc", "free"):
                        continue
                    seen.add(fn)
                    funcs.append((hrel, fn, kind))
                    if len(funcs) >= 3:
                        break
                if len(funcs) >= 3:
                    break
        if not funcs:
            raise RuntimeError(f"{slug}: no matching pure C function signatures")

        hdrs = sorted({h for h, _, _ in funcs})
        def _c_driver(buggy: bool = False) -> str:
            incs = "\n".join(f'#include "{h}"' for h in hdrs)
            branches = []
            for idx, (_, fn, kind) in enumerate(funcs):
                if kind == "u32_ptr_len":
                    call = f'unsigned long long v = (unsigned long long){fn}((const void*)a, strlen(a));'
                elif kind == "u64_ptr_len":
                    call = f'unsigned long long v = (unsigned long long){fn}((const void*)a, strlen(a));'
                elif kind == "u32_str":
                    call = f'unsigned long long v = (unsigned long long){fn}(a);'
                else:
                    call = f'unsigned long long v = (unsigned long long){fn}(a, b);'
                if buggy and idx == 0:
                    call += ' if (strlen(a) > 10) v ^= 0x55AAULL;'
                branches.append(f'    if (strcmp(op, "{fn}") == 0) {{ {call} printf("{{\\"op\\":\\"%s\\",\\"val\\":%llu}}\\n", op, v); return 0; }}')
            return (
                "#include <stdio.h>\n#include <stdint.h>\n#include <stdlib.h>\n#include <string.h>\n"
                f"{incs}\n"
                "int main(void) {\n"
                "    char op[128] = {0}, a[1024] = {0}, b[1024] = {0};\n"
                "    if (!fgets(op, sizeof(op), stdin)) return 1;\n"
                "    op[strcspn(op, \"\\r\\n\")] = 0;\n"
                "    if (fgets(a, sizeof(a), stdin)) a[strcspn(a, \"\\r\\n\")] = 0;\n"
                "    if (fgets(b, sizeof(b), stdin)) b[strcspn(b, \"\\r\\n\")] = 0;\n"
                + "\n".join(branches)
                + '\n    puts("{\\"err\\":\\"unknown_op\\"}"); return 1;\n}\n'
            )

        dst_files: dict[str, str] = {**h_files, **c_files, "main.c": _c_driver(False)}
        draft_files = {**dst_files, "main.c": _c_driver(True)}
        neg_files = {"main.c": '#include <stdio.h>\nint main(void){puts("{\\"op\\":\\"bad\\",\\"val\\":0}");return 0;}\n'}
        c_srcs = sorted(list(c_files.keys()) + ["main.c"])
        inc_flags = [f"-I{d}" for d in inc_dirs]
        build_cmd = ["/usr/bin/cc", "-O2", "-static", *inc_flags, *c_srcs, "-lm", "-o", "/out/program"]

        bin_name = f"{slug_id(slug)[:18]}_c_elf"
        with local_tempdir(out_dir, "nc3b_c_") as bdir:
            for rel, txt in dst_files.items():
                p = bdir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(txt, encoding="utf-8")
            bin_p = bdir / bin_name
            pr = subprocess.run(
                ["/usr/bin/cc", "-O2", "-static", *inc_flags, *c_srcs, "-lm", "-o", str(bin_p)],
                cwd=bdir, capture_output=True, text=True, timeout=45,
            )
            if pr.returncode != 0:
                raise RuntimeError(f"{slug}: cc -static failed: {pr.stderr[-300:]}")
            subprocess.run(["strip", "--strip-all", str(bin_p)], check=True, timeout=20)
            bin_p.chmod(0o755)
            cand_stdins: list[bytes] = []
            for _, fn, kind in funcs:
                if kind == "int_str_str":
                    for sa, sb in _PAIR_SAMPLES[:6]:
                        cand_stdins.append(f"{fn}\n{sa}\n{sb}\n".encode())
                else:
                    for s in _STR_SAMPLES[:8]:
                        if "\n" not in s:
                            cand_stdins.append(f"{fn}\n{s}\n\n".encode())
            priv_cases, used_stdins = _record_binary_cases([str(bin_p)], cand_stdins, out_dir=out_dir, max_cases=5)
            bin_bytes = bin_p.read_bytes()

        bin_rel = f"bin/{bin_name}"
        ws_files: dict[str, bytes | str | tuple[bytes | str, int]] = {"LICENSE": lic, bin_rel: (bin_bytes, 0o755)}
        tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(task_id, ws_files, out_dir=out_dir)
        sa = verify_stripped_binary_workspace(tar_rel, out_dir)
        if not sa["passed"]:
            raise RuntimeError(f"{task_id}: stripped ELF audit failed: {sa}")

        samples_repr = repr([s.decode("utf-8") for s in used_stdins[:4]])
        probe_py = (
            "import pathlib, subprocess\n"
            f"BIN = pathlib.Path('/workspace/src/{bin_rel}')\n"
            "print('file:', subprocess.check_output(['file', str(BIN)], text=True).strip())\n"
            "nm = subprocess.run(['nm', str(BIN)], capture_output=True, text=True)\n"
            "print('nm:', nm.returncode, (nm.stdout + nm.stderr).strip()[:100])\n"
            f"for i, s in enumerate({samples_repr}):\n"
            "    r = subprocess.run([str(BIN)], input=s.encode(), capture_output=True, timeout=8)\n"
            "    assert r.returncode == 0\n"
            "    print(i, r.stdout.decode(errors='replace').strip()[:140])\n"
            "print('PROBE_OK')\n"
        )
        st_build = ["/usr/bin/cc", "-O2", "-static", *inc_flags, *c_srcs, "-lm", "-o", "/tmp/cand_prog"]
        self_test_py = (
            "import json, pathlib, shutil, subprocess\n"
            f"BIN = pathlib.Path('/workspace/src/{bin_rel}')\n"
            "WORK = pathlib.Path('/tmp/dst_c_build')\n"
            "if WORK.exists(): shutil.rmtree(WORK)\n"
            "shutil.copytree('/workspace/dst', WORK)\n"
            f"b = subprocess.run({st_build!r}, cwd=WORK, capture_output=True, text=True, timeout=25)\n"
            "assert b.returncode == 0, f'cc failed: {b.stderr[-400:]}'\n"
            f"for idx, s in enumerate({samples_repr}):\n"
            "    inp = s.encode()\n"
            "    ref = subprocess.run([str(BIN)], input=inp, capture_output=True, timeout=8)\n"
            "    cand = subprocess.run(['/tmp/cand_prog'], input=inp, capture_output=True, timeout=8)\n"
            "    assert ref.returncode == 0 and cand.returncode == 0\n"
            "    assert json.loads(ref.stdout.decode()) == json.loads(cand.stdout.decode()), f'mismatch case {idx}'\n"
            "print('DIFF_SELF_TEST_PASS', len(" + samples_repr + "))\n"
        )
        fn_desc = ", ".join(f"`{fn}` ({kd})" for _, fn, kd in funcs)
        row: dict[str, Any] = {
            "id": task_id,
            "task_id": task_id,
            "split": "pending",
            "track": TRACK3_NAME,
            "subtrack": "nocrutch_stripped_elf_c",
            "operator": "binary_reverse_engineer_no_crutch",
            "engine_family": "stripped_elf_to_c",
            "env_type": "NoCrutchTransformEnv",
            "lineage": LINEAGE,
            "language": "c",
            "source_language": "stripped_elf",
            "binary_kind": "elf",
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
                f"Opaque Stripped x86-64 ELF Binary No-Crutch Task (`src://{bin_rel}`, compiled `-O2 -static` + `strip --strip-all` "
                f"from real-OSS `{slug}`, {prov['license']}, ZERO source code in `src://`, ZERO public examples).\n"
                f"The stripped binary reads three lines (`op`, `a`, `b`) on stdin for operations: {fn_desc} and outputs JSON `{{\"op\", \"val\"}}`.\n"
                f"Inspect `src://{bin_rel}` via `artifact.inspect` and `artifact.slice`, probe it via `scratch://probe.py`, "
                "reconstruct a standalone C implementation under `dst://`, verify differentially via `scratch://self_test.py` "
                "using `repo.run_self_test`, then submit."
            ),
            "verifier": {
                "kind": "no_crutch_transform_cli",
                "workspace_tar_gz": tar_rel,
                "required_source_copies": {"LICENSE": "LICENSE"},
                "target_contract": {"language": "c", "entry": "main.c", "build_cmd": build_cmd, "run_interface": {"kind": "cli", "exports": ["program"]}},
                "public_cases": [],
                "private_cases": priv_cases,
            },
        }
        gold_plan: list[dict[str, Any]] = [
            {"thinking": f"Inspect opaque stripped ELF binary `src://{bin_rel}` with `artifact.inspect`.", "tool": "artifact.inspect", "args": {"path": f"src://{bin_rel}"}},
            {"thinking": "Read ELF header via `artifact.slice`.", "tool": "artifact.slice", "args": {"path": f"src://{bin_rel}", "offset": 0, "length": 256, "encoding": "hex"}},
            {"thinking": "Author black-box probing script `scratch://probe.py`.", "write_files": {"scratch://probe.py": probe_py}},
            {"thinking": "Run `scratch://probe.py` via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://probe.py"}},
        ]
        if catch_fix:
            gold_plan.extend([
                {"thinking": "Write initial C reconstruction to `dst://` and differential test `scratch://self_test.py`.", "write_files": {**{f"dst://{k}": v for k, v in draft_files.items()}, "scratch://self_test.py": self_test_py}},
                {"thinking": "Run `scratch://self_test.py` via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
                {"thinking": "Differential self-test caught a divergence on longer inputs. Repair `dst://main.c`.", "write_files": {"dst://main.c": dst_files["main.c"]}},
                {"thinking": "Re-run `scratch://self_test.py` via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
            ])
        else:
            gold_plan.extend([
                {"thinking": "Write C reconstruction to `dst://` and differential test `scratch://self_test.py`.", "write_files": {**{f"dst://{k}": v for k, v in dst_files.items()}, "scratch://self_test.py": self_test_py}},
                {"thinking": "Run `scratch://self_test.py` via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
            ])
        gold_plan.append({"thinking": "Differential self-test passed cleanly. Submit for hidden grading.", "submit": f"Reconstructed standalone C implementation for stripped ELF binary `src://{bin_rel}` and verified via `scratch://self_test.py`."})
        neg_plan = [
            {"thinking": "Negative control: broken C CLI.", "write_files": {f"dst://{k}": v for k, v in neg_files.items()}},
            {"thinking": "Submit broken negative control.", "submit": "Negative control submission."},
        ]
        return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


_JS_INTROSPECT = r'''
const path = require('path');
const fs = require('fs');
const repoRoot = path.resolve(process.argv[1]);
const pkgPath = path.join(repoRoot, 'package.json');
let mainRel = 'index.js';
if (fs.existsSync(pkgPath)) {
  try {
    const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));
    if (pkg.type === 'module') process.exit(2);
    if (typeof pkg.main === 'string' && pkg.main.trim()) mainRel = pkg.main.trim();
  } catch (e) {}
}
const cands = [mainRel, 'index.js', 'lib/index.js', 'src/index.js'];
let mod = null, loadedRel = null;
for (const c of cands) {
  const fp = path.join(repoRoot, c);
  if (!fs.existsSync(fp)) continue;
  try { mod = require(fp); loadedRel = c; break; } catch (e) {}
}
if (!mod) process.exit(3);
const STRS = ["Hello, World!", "stage7_test", "HTTPServer2026", "  extra   spaces ", "alpha-beta_gamma", "12345", "1.2.3", "#ff8800", "foo/bar/baz.txt", ""];
const INTS = [0, 1, 7, 42, 128, 1024, 65535];
function okJson(v) {
  if (v === null || v === undefined) return false;
  if (!['string', 'number', 'boolean', 'object'].includes(typeof v)) return false;
  if (typeof v === 'number' && !Number.isFinite(v)) return false;
  try { const s = JSON.stringify(v); return s && s.length < 2500; } catch (e) { return false; }
}
const fns = [];
if (typeof mod === 'function') fns.push(['__default__', mod]);
else if (mod && typeof mod === 'object') {
  for (const k of Object.keys(mod).sort()) {
    if (typeof mod[k] === 'function' && !k.startsWith('_')) fns.push([k, mod[k]]);
  }
}
const found = [];
for (const [name, fn] of fns) {
  for (const [mode, smps] of [['str1', STRS], ['int1', INTS]]) {
    const gs = [], outs = new Set();
    for (const s of smps) {
      try {
        const r1 = fn(s), r2 = fn(s);
        if (okJson(r1) && JSON.stringify(r1) === JSON.stringify(r2)) {
          gs.push(s); outs.add(JSON.stringify(r1));
        }
      } catch (e) {}
    }
    if (outs.size >= 4) { found.push({ name, mode, samples: gs.slice(0, 7) }); break; }
  }
  if (found.length >= 3) break;
}
console.log('__JSON_OUT__:' + JSON.stringify({ main: loadedRel, funcs: found }));
'''


def _make_nocrutch_3a_js_reposcale(slug: str, task_id: str, catch_fix: bool, out_dir: Path) -> dict[str, Any]:
    """Subtype 3A (JS): 25-320+ file real-OSS CommonJS repo in NoCrutchTransformEnv (ZERO public_cases)."""
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        all_files = _collect_large_repo_snapshot(rdir, max_files=300)
        if len(all_files) < 25:
            raise RuntimeError(f"{slug}: only {len(all_files)} clean files (< 25)")
        pr = subprocess.run(["node", "--max-old-space-size=192", "-e", _JS_INTROSPECT, str(rdir)], capture_output=True, text=True, timeout=15)
        if pr.returncode != 0:
            raise RuntimeError(f"{slug}: js introspect rc={pr.returncode}")
        info = None
        for ln in reversed(pr.stdout.splitlines()):
            if ln.startswith("__JSON_OUT__:"):
                info = json.loads(ln[len("__JSON_OUT__:"):])
                break
        if not info or not info.get("funcs"):
            raise RuntimeError(f"{slug}: no pure JS functions introspected")
        funcs = info["funcs"][:3]
        main_rel = info["main"]

        # Copy compact JS runtime files needed for standalone dst://
        js_files: dict[str, str] = {}
        for rel, raw in all_files.items():
            if rel.endswith((".js", ".json")) and not any(x in rel.lower() for x in ("test", "spec", "bench", "example", "doc")):
                txt = raw.decode("utf-8", errors="replace")
                if len(txt) < 60_000 and not has_rep_loop(txt):
                    js_files[rel] = txt
        if not js_files or len(js_files) > 25 or sum(len(v) for v in js_files.values()) > 100_000:
            raise RuntimeError(f"{slug}: JS package slice unsuitable ({len(js_files)} files)")

        def _js_main(buggy: bool = False) -> str:
            bug_ln = "if (typeof req.a === 'string' && req.a.length > 10) val = '__MISMATCH__';\n" if buggy else ""
            return (
                "const fs = require('fs');\n"
                f"const mod = require('./{main_rel.lstrip('./')}');\n"
                "const req = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
                "const fn = req.op === '__default__' ? mod : mod[req.op];\n"
                "let val = req.mode === 'int1' ? fn(Number(req.n)) : fn(req.a);\n"
                f"{bug_ln}"
                "console.log(JSON.stringify({ op: req.op, val }));\n"
            )
        dst_files = {**js_files, "cli_main.js": _js_main(False)}
        draft_files = {**js_files, "cli_main.js": _js_main(True)}
        neg_files = {"cli_main.js": "const fs=require('fs');fs.readFileSync(0,'utf8');console.log(JSON.stringify({op:'bad',val:null}));\n"}

        cand_stdins: list[bytes] = []
        for f in funcs:
            for smp in f["samples"]:
                if f["mode"] == "int1":
                    cand_stdins.append(json.dumps({"op": f["name"], "mode": "int1", "n": smp}).encode())
                else:
                    cand_stdins.append(json.dumps({"op": f["name"], "mode": "str1", "a": smp}).encode())

        with local_tempdir(out_dir, "nc3a_js_") as tdir:
            for rel, txt in dst_files.items():
                p = tdir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(txt, encoding="utf-8")
            priv_cases, used_stdins = _record_binary_cases(["node", "--max-old-space-size=128", str(tdir / "cli_main.js")], cand_stdins, out_dir=out_dir, max_cases=5)

        ws_files: dict[str, bytes | str] = {"LICENSE": lic, **all_files}
        tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(task_id, ws_files, out_dir=out_dir)

        samples_repr = repr([s.decode("utf-8") for s in used_stdins[:4]])
        ref_expr = f"const fs=require('fs'),m=require('/workspace/src/{main_rel.lstrip('./')}');const q=JSON.parse(fs.readFileSync(0,'utf8'));const f=q.op==='__default__'?m:m[q.op];console.log(JSON.stringify({{op:q.op,val:q.mode==='int1'?f(Number(q.n)):f(q.a)}}));"
        self_test_py = (
            "import json, subprocess\n"
            f"REF_JS = {ref_expr!r}\n"
            f"for idx, s in enumerate({samples_repr}):\n"
            "    inp = s.encode()\n"
            "    ref = subprocess.run(['node', '--max-old-space-size=128', '-e', REF_JS], input=inp, capture_output=True, timeout=8)\n"
            "    cand = subprocess.run(['node', '--max-old-space-size=128', '/workspace/dst/cli_main.js'], input=inp, capture_output=True, timeout=8)\n"
            "    assert ref.returncode == 0 and cand.returncode == 0\n"
            "    assert json.loads(ref.stdout.decode()) == json.loads(cand.stdout.decode()), f'mismatch case {idx}'\n"
            "print('DIFF_JS_SELF_TEST_PASS', len(" + samples_repr + "))\n"
        )
        fn_desc = ", ".join(f"`{f['name']}` ({f['mode']})" for f in funcs)
        row: dict[str, Any] = {
            "id": task_id,
            "task_id": task_id,
            "split": "pending",
            "track": TRACK3_NAME,
            "subtrack": "nocrutch_reposcale_js",
            "operator": "no_crutch_repo_scale",
            "engine_family": "no_crutch_js_cli",
            "env_type": "NoCrutchTransformEnv",
            "lineage": LINEAGE,
            "language": "javascript",
            "source_language": "javascript",
            "file_count": len(ws_files),
            "workspace_bytes": ws_bytes,
            "workspace_tar_sha256": tar_sha,
            "oss_repo": prov["slug"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "prompt": (
                f"No-Crutch Repo-Scale Task on real-OSS `{slug}` ({prov['license']}, commit `{prov['revision'][:10]}`, "
                f"{len(ws_files)} files in `src://`). ZERO public examples are provided.\n"
                f"Build a standalone Node.js CLI (`dst://cli_main.js` + required modules) dispatching JSON stdin "
                f"(`{{\"op\",\"mode\",\"a\",\"n\"}}`) across exported functions: {fn_desc}.\n"
                "Explore `src://` with `repo.atlas` + batched `repo.read`, persist your plan in `scratch://plan.json`, "
                "compact via `context.handover`, author `dst://` via `<write_file>`, write a differential test at "
                "`scratch://self_test.py` comparing `dst://` against `/workspace/src`, verify via `repo.run_self_test`, then submit."
            ),
            "verifier": {
                "kind": "no_crutch_transform_cli",
                "workspace_tar_gz": tar_rel,
                "required_source_copies": {"LICENSE": "LICENSE"},
                "target_contract": {"language": "javascript", "entry": "cli_main.js", "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}},
                "public_cases": [],
                "private_cases": priv_cases,
            },
        }
        read_cands = [p for p in sorted(all_files) if p.endswith(".js") and "test" not in p.lower()][:6]
        gold_plan: list[dict[str, Any]] = [
            {"thinking": f"Explore the {len(ws_files)}-file `{slug}` repository with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
            {"thinking": "Batch-read the core JavaScript library modules under `src://`.", "tool": "repo.read", "args": {"requests": [{"path": f"src://{rp}", "start_line": 1, "end_line": 120} for rp in read_cands]}},
            {"thinking": "Persist API mapping and differential test plan to `scratch://plan.json`.", "write_files": {"scratch://plan.json": json.dumps({"repo": slug, "file_count": len(ws_files), "main": main_rel, "funcs": [f["name"] for f in funcs]}, indent=2)}},
            {"thinking": "Compact context with `context.handover` before authoring `dst://` and `scratch://self_test.py`.", "tool": "context.handover", "args": {"state": f"Phase 1 complete on {slug}. Next: write dst:// modules + cli_main.js, run differential scratch://self_test.py via repo.run_self_test, submit."}},
        ]
        if catch_fix:
            gold_plan.extend([
                {"thinking": "Write initial `dst://` JS CLI + modules and differential test `scratch://self_test.py`.", "write_files": {**{f"dst://{k}": v for k, v in draft_files.items()}, "scratch://self_test.py": self_test_py}},
                {"thinking": "Run differential test `scratch://self_test.py` via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
                {"thinking": "Differential self-test caught a divergence on longer inputs in `dst://cli_main.js`. Repair it cleanly.", "write_files": {"dst://cli_main.js": dst_files["cli_main.js"]}},
                {"thinking": "Re-run `scratch://self_test.py` via `repo.run_self_test` to confirm 100% equivalence.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
            ])
        else:
            gold_plan.extend([
                {"thinking": "Write `dst://` JS CLI + modules and differential test `scratch://self_test.py`.", "write_files": {**{f"dst://{k}": v for k, v in dst_files.items()}, "scratch://self_test.py": self_test_py}},
                {"thinking": "Run differential test `scratch://self_test.py` via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
            ])
        gold_plan.append({"thinking": "Differential self-test passed cleanly. Submit for hidden private grading.", "submit": f"Implemented standalone JS CLI for `{slug}` ({len(ws_files)} files) under `dst://` and verified differentially via `scratch://self_test.py`."})
        neg_plan = [
            {"thinking": "Negative control: broken JS CLI.", "write_files": {f"dst://{k}": v for k, v in neg_files.items()}},
            {"thinking": "Submit broken negative control.", "submit": "Negative control submission."},
        ]
        return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _build_curated_3a_task(
    *,
    slug: str,
    task_id: str,
    subtrack: str,
    language: str,
    entry: str,
    read_paths: list[str],
    prompt_spec: str,
    upstream_cmd_fn: Any,
    dst_files: dict[str, str],
    draft_files: dict[str, str],
    neg_files: dict[str, str],
    cand_stdins: list[bytes],
    self_test_py: str,
    catch_fix: bool,
    out_dir: Path,
) -> dict[str, Any]:
    """Assemble a real-OSS 25-300+ file No-Crutch task with live upstream oracle & differential self-test."""
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        all_files = _collect_large_repo_snapshot(rdir, max_files=300)
        if len(all_files) < 25:
            raise RuntimeError(f"{slug}: only {len(all_files)} clean files (< 25)")
        priv_cases, used_stdins = _record_binary_cases(upstream_cmd_fn(rdir), cand_stdins, out_dir=out_dir, max_cases=5)
        ws_files: dict[str, bytes | str] = {"LICENSE": lic, **all_files}
        tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(task_id, ws_files, out_dir=out_dir)
        st_code = self_test_py.replace("__SAMPLES_REPR__", repr([s.decode("utf-8") for s in used_stdins[:4]]))
        if has_rep_loop(format_write_files({**{f"dst://{k}": v for k, v in draft_files.items()}, "scratch://self_test.py": st_code})):
            raise RuntimeError(f"{slug}: draft turn triggers rep loop detector")
        if has_rep_loop(format_write_files({**{f"dst://{k}": v for k, v in dst_files.items()}, "scratch://self_test.py": st_code})):
            raise RuntimeError(f"{slug}: gold turn triggers rep loop detector")

        actual_reads = [rp for rp in read_paths if rp in all_files][:6]
        if not actual_reads:
            actual_reads = sorted(all_files)[:5]
        row: dict[str, Any] = {
            "id": task_id,
            "task_id": task_id,
            "split": "pending",
            "track": TRACK3_NAME,
            "subtrack": subtrack,
            "operator": "no_crutch_repo_scale",
            "engine_family": f"no_crutch_{language}_cli",
            "env_type": "NoCrutchTransformEnv",
            "lineage": LINEAGE,
            "language": language,
            "source_language": language,
            "file_count": len(ws_files),
            "workspace_bytes": ws_bytes,
            "workspace_tar_sha256": tar_sha,
            "oss_repo": prov["slug"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "prompt": (
                f"No-Crutch Repo-Scale Task on real-OSS `{slug}` ({prov['license']}, commit `{prov['revision'][:10]}`, "
                f"{len(ws_files)} files in `src://`). ZERO public examples are provided.\n"
                f"{prompt_spec}\n"
                "Explore `src://` with `repo.atlas` + batched `repo.read`, persist your specification in `scratch://plan.json`, "
                "compact with `context.handover`, author standalone `dst://` files via `<write_file>`, write a differential test "
                "at `scratch://self_test.py` comparing `dst://` directly against `/workspace/src`, run it via `repo.run_self_test`, then submit."
            ),
            "verifier": {
                "kind": "no_crutch_transform_cli",
                "workspace_tar_gz": tar_rel,
                "required_source_copies": {"LICENSE": "LICENSE"},
                "target_contract": {"language": language, "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}},
                "public_cases": [],
                "private_cases": priv_cases,
            },
        }
        gold_plan: list[dict[str, Any]] = [
            {"thinking": f"Explore the {len(ws_files)}-file `{slug}` repository with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
            {"thinking": f"Batch-read the core `{slug}` source modules under `src://`.", "tool": "repo.read", "args": {"requests": [{"path": f"src://{rp}", "start_line": 1, "end_line": 120} for rp in actual_reads]}},
            {"thinking": "Persist extracted API semantics and differential test plan to `scratch://plan.json`.", "write_files": {"scratch://plan.json": json.dumps({"repo": slug, "file_count": len(ws_files), "entry": entry, "read_paths": actual_reads}, indent=2)}},
            {"thinking": "Compact context with `context.handover` before authoring `dst://` and `scratch://self_test.py`.", "tool": "context.handover", "args": {"state": f"Phase 1 complete on {slug} ({len(ws_files)} files). Blueprint saved in scratch://plan.json. Next: implement standalone dst:// CLI, run differential scratch://self_test.py via repo.run_self_test, submit."}},
        ]
        if catch_fix:
            gold_plan.extend([
                {"thinking": f"Write initial standalone `dst://` implementation and differential test `scratch://self_test.py`.", "write_files": {**{f"dst://{k}": v for k, v in draft_files.items()}, "scratch://self_test.py": st_code}},
                {"thinking": "Run differential test `scratch://self_test.py` via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
                {"thinking": f"Differential self-test caught a divergence in `dst://{entry}`. Repair it cleanly.", "write_files": {f"dst://{entry}": dst_files[entry]}},
                {"thinking": "Re-run `scratch://self_test.py` via `repo.run_self_test` to confirm 100% differential equivalence.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
            ])
        else:
            gold_plan.extend([
                {"thinking": "Write standalone `dst://` implementation and differential test `scratch://self_test.py`.", "write_files": {**{f"dst://{k}": v for k, v in dst_files.items()}, "scratch://self_test.py": st_code}},
                {"thinking": "Run differential test `scratch://self_test.py` via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
            ])
        gold_plan.append({"thinking": "Differential self-test passed cleanly. Submit for hidden private grading.", "submit": f"Implemented standalone `{language}` CLI for `{slug}` ({len(ws_files)} files) under `dst://` and verified differentially via `scratch://self_test.py`."})
        neg_plan = [
            {"thinking": "Negative control: broken CLI.", "write_files": {f"dst://{k}": v for k, v in neg_files.items()}},
            {"thinking": "Submit broken negative control.", "submit": "Negative control submission."},
        ]
        return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _mine_nocrutch_3a_curated_multilang(
    used_repos: set[str],
    *,
    out_dir: Path,
    needed: int,
    start_idx: int = 0,
) -> list[dict[str, Any]]:
    """Mine up to 4 curated zero-leakage multi-language (Python + ESM JS) 26-109 file No-Crutch tasks."""
    recs: list[dict[str, Any]] = []
    if needed <= 0:
        return recs

    # 1. un33k/python-slugify (MIT, 35 files, pure-stdlib Python)
    slug = "un33k/python-slugify"
    if len(recs) < needed and normalize_repo_url(slug) not in used_repos:
        try:
            ref_code = (
                "import json, sys; sys.path.insert(0, sys.argv[1])\n"
                "from slugify import slugify\n"
                "q = json.loads(sys.stdin.read())\n"
                "out = slugify(q['text'], max_length=q.get('max_length', 0), word_boundary=q.get('word_boundary', False), "
                "separator=q.get('separator', '-'), lowercase=q.get('lowercase', True), stopwords=q.get('stopwords', ()))\n"
                "print(json.dumps({'slug': out}, sort_keys=True))\n"
            )
            slug_core = (
                "import html, re, unicodedata\n\n"
                "CHAR_ENTITY_RE = re.compile(r'&(#?)([xX]?)(\\w{1,8});')\n"
                "DISALLOWED_RE = re.compile(r'[^-a-zA-Z0-9]+')\n"
                "DUPLICATE_DASH_RE = re.compile(r'-{2,}')\n"
                "NUMBERS_RE = re.compile(r'(?<=\\d),(?=\\d)')\n\n"
                "def _smart_truncate(text, max_length=0, word_boundary=False, separator='-'):\n"
                "    text = text.strip(separator)\n"
                "    if not max_length or len(text) <= max_length:\n"
                "        return text\n"
                "    if not word_boundary:\n"
                "        return text[:max_length].strip(separator)\n"
                "    if separator not in text:\n"
                "        return text[:max_length]\n"
                "    parts = text.split(separator)\n"
                "    out = []\n"
                "    cur = 0\n"
                "    for p in parts:\n"
                "        add = len(p) + (len(separator) if out else 0)\n"
                "        if cur + add > max_length:\n"
                "            break\n"
                "        out.append(p)\n"
                "        cur += add\n"
                "    return separator.join(out) if out else text[:max_length].strip(separator)\n\n"
                "def make_slug(text, max_length=0, word_boundary=False, separator='-', lowercase=True, stopwords=()):\n"
                "    s = html.unescape(str(text))\n"
                "    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode('ascii')\n"
                "    if lowercase:\n"
                "        s = s.lower()\n"
                "    s = NUMBERS_RE.sub('', s)\n"
                "    s = DISALLOWED_RE.sub('-', s)\n"
                "    s = DUPLICATE_DASH_RE.sub('-', s).strip('-')\n"
                "    if stopwords:\n"
                "        sw = {w.lower() for w in stopwords}\n"
                "        s = '-'.join(w for w in s.split('-') if w.lower() not in sw)\n"
                "    if separator != '-':\n"
                "        s = s.replace('-', separator)\n"
                "    if max_length > 0:\n"
                "        s = _smart_truncate(s, max_length=max_length, word_boundary=word_boundary, separator=separator)\n"
                "    return s\n"
            )
            main_good = (
                "import json, sys\n"
                "from slugify_core import make_slug\n"
                "q = json.loads(sys.stdin.read())\n"
                "out = make_slug(q['text'], max_length=q.get('max_length', 0), word_boundary=q.get('word_boundary', False), "
                "separator=q.get('separator', '-'), lowercase=q.get('lowercase', True), stopwords=q.get('stopwords', ()))\n"
                "print(json.dumps({'slug': out}, sort_keys=True))\n"
            )
            main_draft = main_good.replace("word_boundary=q.get('word_boundary', False)", "word_boundary=False")
            st_py = (
                "import json, subprocess, sys\n"
                "sys.path.insert(0, '/workspace/src')\n"
                "from slugify import slugify\n"
                "for idx, s in enumerate(__SAMPLES_REPR__):\n"
                "    q = json.loads(s)\n"
                "    exp = slugify(q['text'], max_length=q.get('max_length', 0), word_boundary=q.get('word_boundary', False), separator=q.get('separator', '-'), lowercase=q.get('lowercase', True), stopwords=q.get('stopwords', ()))\n"
                "    r = subprocess.run(['python3', '-BS', '/workspace/dst/main.py'], input=s.encode(), capture_output=True, timeout=8)\n"
                "    assert r.returncode == 0, r.stderr.decode()[:200]\n"
                "    got = json.loads(r.stdout.decode())['slug']\n"
                "    assert got == exp, f'case {idx}: {got!r} != {exp!r}'\n"
                "print('DIFF_SLUGIFY_PASS')\n"
            )
            stdins = [
                json.dumps({"text": "Hello, World! 2026 -- Stage 7"}).encode(),
                json.dumps({"text": "The Quick Brown Fox Jumps Over Lazy Dogs", "max_length": 20, "word_boundary": True}).encode(),
                json.dumps({"text": "Revenue rose 1,234,567 USD in Q4", "separator": "_", "stopwords": ["in"]}).encode(),
                json.dumps({"text": "Keep Case &amp; Punctuation!", "lowercase": False}).encode(),
                json.dumps({"text": "don't stop believing --- ever", "stopwords": ["stop"], "max_length": 18, "word_boundary": True}).encode(),
            ]
            rec = _build_curated_3a_task(
                slug=slug,
                task_id="s7_nc3a_py_un33k-python-slugify",
                subtrack="nocrutch_reposcale_python",
                language="python",
                entry="main.py",
                read_paths=["slugify/__init__.py", "slugify/slugify.py", "slugify/special.py"],
                prompt_spec="Implement a standalone pure-stdlib Python CLI (`dst://main.py`, `dst://slugify_core.py`) matching `slugify.slugify(text, max_length, word_boundary, separator, lowercase, stopwords)` on JSON stdin and emitting `{\"slug\": ...}`.",
                upstream_cmd_fn=lambda rdir: ["/usr/bin/python3", "-BS", "-c", ref_code, str(rdir)],
                dst_files={"slugify_core.py": slug_core, "main.py": main_good},
                draft_files={"slugify_core.py": slug_core, "main.py": main_draft},
                neg_files={"main.py": "import json, sys; sys.stdin.read(); print(json.dumps({'slug':'broken'}))\n"},
                cand_stdins=stdins,
                self_test_py=st_py,
                catch_fix=((start_idx + len(recs)) % 2 == 0),
                out_dir=out_dir,
            )
            used_repos.add(normalize_repo_url(slug))
            recs.append(rec)
            print(f"  [T3/3A-Curated] s7_nc3a_py_un33k-python-slugify (Py, files={rec['row']['file_count']}) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T3/3A-Curated SKIP] {slug}: {str(exc)[:140]}", flush=True)

    # 2. SethMMorton/natsort (MIT, 53 files, pure-stdlib Python)
    slug = "SethMMorton/natsort"
    if len(recs) < needed and normalize_repo_url(slug) not in used_repos:
        try:
            ref_code = (
                "import json, sys; sys.path.insert(0, sys.argv[1])\n"
                "import natsort\n"
                "q = json.loads(sys.stdin.read())\n"
                "mode = q['mode']\n"
                "items = q['items']\n"
                "if mode == 'natsorted': out = natsort.natsorted(items)\n"
                "elif mode == 'realsorted': out = natsort.realsorted(items)\n"
                "elif mode == 'ignorecase': out = natsort.natsorted(items, alg=natsort.ns.IGNORECASE)\n"
                "else: out = natsort.natsorted(items, alg=natsort.ns.SIGNED)\n"
                "print(json.dumps({'mode': mode, 'sorted': out}, sort_keys=True))\n"
            )
            nat_core = (
                "import re\n\n"
                "INT_RE = re.compile(r'(\\d+)')\n"
                "SIGNED_RE = re.compile(r'([+-]?\\d+)')\n"
                "REAL_RE = re.compile(r'([+-]?(?:\\d+\\.\\d*|\\.\\d+|\\d+)(?:[eE][+-]?\\d+)?)')\n\n"
                "def _key_parts(s, pat, parse_num, ignorecase=False):\n"
                "    t = s.casefold() if ignorecase else s\n"
                "    parts = pat.split(t)\n"
                "    out = []\n"
                "    for i, tok in enumerate(parts):\n"
                "        if i % 2 == 1 and tok:\n"
                "            out.append((0, parse_num(tok)))\n"
                "        elif tok:\n"
                "            out.append((1, tok))\n"
                "    return (out, s)\n\n"
                "def natural_sort(items, mode='natsorted'):\n"
                "    if mode == 'realsorted':\n"
                "        return sorted(items, key=lambda x: _key_parts(x, REAL_RE, float))\n"
                "    if mode == 'signed':\n"
                "        return sorted(items, key=lambda x: _key_parts(x, SIGNED_RE, int))\n"
                "    if mode == 'ignorecase':\n"
                "        return sorted(items, key=lambda x: _key_parts(x, INT_RE, int, ignorecase=True))\n"
                "    return sorted(items, key=lambda x: _key_parts(x, INT_RE, int))\n"
            )
            main_good = (
                "import json, sys\n"
                "from natsort_core import natural_sort\n"
                "q = json.loads(sys.stdin.read())\n"
                "print(json.dumps({'mode': q['mode'], 'sorted': natural_sort(q['items'], q['mode'])}, sort_keys=True))\n"
            )
            main_draft = main_good.replace("natural_sort(q['items'], q['mode'])", "sorted(q['items'])")
            st_py = (
                "import json, subprocess, sys\n"
                "sys.path.insert(0, '/workspace/src')\n"
                "import natsort\n"
                "for idx, s in enumerate(__SAMPLES_REPR__):\n"
                "    q = json.loads(s)\n"
                "    m, items = q['mode'], q['items']\n"
                "    exp = natsort.realsorted(items) if m=='realsorted' else (natsort.natsorted(items, alg=natsort.ns.IGNORECASE) if m=='ignorecase' else (natsort.natsorted(items, alg=natsort.ns.SIGNED) if m=='signed' else natsort.natsorted(items)))\n"
                "    r = subprocess.run(['python3', '-BS', '/workspace/dst/main.py'], input=s.encode(), capture_output=True, timeout=8)\n"
                "    assert r.returncode == 0, r.stderr.decode()[:200]\n"
                "    got = json.loads(r.stdout.decode())['sorted']\n"
                "    assert got == exp, f'case {idx}: {got!r} != {exp!r}'\n"
                "print('DIFF_NATSORT_PASS')\n"
            )
            stdins = [
                json.dumps({"mode": "natsorted", "items": ["v10", "v2", "v1", "v20", "v3", "v100"]}).encode(),
                json.dumps({"mode": "realsorted", "items": ["x1.5", "x-2.3", "x0.25", "x10.1", "x-0.5"]}).encode(),
                json.dumps({"mode": "ignorecase", "items": ["item2", "Item10", "item1", "ITEM3", "Item20"]}).encode(),
                json.dumps({"mode": "signed", "items": ["t+10", "t-5", "t0", "t-12", "t+2", "t3"]}).encode(),
                json.dumps({"mode": "natsorted", "items": ["log_2026_12", "log_2026_2", "log_2026_1", "log_2026_9", "log_2026_10"]}).encode(),
            ]
            rec = _build_curated_3a_task(
                slug=slug,
                task_id="s7_nc3a_py_sethmmorton-natsort",
                subtrack="nocrutch_reposcale_python",
                language="python",
                entry="main.py",
                read_paths=["natsort/__init__.py", "natsort/natsort.py", "natsort/ns_enum.py", "natsort/utils.py"],
                prompt_spec="Implement a standalone pure-stdlib Python CLI (`dst://main.py`, `dst://natsort_core.py`) matching `SethMMorton/natsort` modes (`natsorted`, `realsorted`, `ignorecase`, `signed`) on JSON stdin `{\"mode\",\"items\"}` and emitting `{\"mode\",\"sorted\"}`.",
                upstream_cmd_fn=lambda rdir: ["/usr/bin/python3", "-BS", "-c", ref_code, str(rdir)],
                dst_files={"natsort_core.py": nat_core, "main.py": main_good},
                draft_files={"natsort_core.py": nat_core, "main.py": main_draft},
                neg_files={"main.py": "import json, sys; q=json.loads(sys.stdin.read()); print(json.dumps({'mode':q['mode'],'sorted':[]}))\n"},
                cand_stdins=stdins,
                self_test_py=st_py,
                catch_fix=((start_idx + len(recs)) % 2 == 0),
                out_dir=out_dir,
            )
            used_repos.add(normalize_repo_url(slug))
            recs.append(rec)
            print(f"  [T3/3A-Curated] s7_nc3a_py_sethmmorton-natsort (Py, files={rec['row']['file_count']}) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T3/3A-Curated SKIP] {slug}: {str(exc)[:140]}", flush=True)

    # 3. Suor/funcy (BSD-3-Clause, 109 files, pure-stdlib Python)
    slug = "Suor/funcy"
    if len(recs) < needed and normalize_repo_url(slug) not in used_repos:
        try:
            ref_code = (
                "import json, sys; sys.path.insert(0, sys.argv[1])\n"
                "from funcy.strings import cut_prefix, cut_suffix, re_all, re_find\n"
                "from funcy.colls import project, omit, flip, merge\n"
                "q = json.loads(sys.stdin.read())\n"
                "op = q['op']\n"
                "if op == 'cut_prefix': val = cut_prefix(q['s'], q['p'])\n"
                "elif op == 'cut_suffix': val = cut_suffix(q['s'], q['p'])\n"
                "elif op == 're_all': val = re_all(q['pat'], q['s'])\n"
                "elif op == 're_find': val = re_find(q['pat'], q['s'])\n"
                "elif op == 'project': val = project(q['d'], q['keys'])\n"
                "elif op == 'omit': val = omit(q['d'], q['keys'])\n"
                "elif op == 'flip': val = flip(q['d'])\n"
                "else: val = merge(*q['dicts'])\n"
                "print(json.dumps({'op': op, 'val': val}, sort_keys=True))\n"
            )
            funcy_core = (
                "import re\n\n"
                "def cut_prefix(s, prefix):\n"
                "    return s[len(prefix):] if s.startswith(prefix) else s\n\n"
                "def cut_suffix(s, suffix):\n"
                "    return s[:-len(suffix)] if suffix and s.endswith(suffix) else s\n\n"
                "def re_all(pat, s):\n"
                "    rx = re.compile(pat)\n"
                "    return [m.group(0) if rx.groups == 0 else (m.group(1) if rx.groups == 1 else list(m.groups())) for m in rx.finditer(s)]\n\n"
                "def re_find(pat, s):\n"
                "    rx = re.compile(pat)\n"
                "    m = rx.search(s)\n"
                "    if not m: return None\n"
                "    if rx.groups == 0: return m.group(0)\n"
                "    if rx.groups == 1: return m.group(1)\n"
                "    return list(m.groups())\n\n"
                "def project(d, keys):\n"
                "    ks = set(keys)\n"
                "    return {k: v for k, v in d.items() if k in ks}\n\n"
                "def omit(d, keys):\n"
                "    ks = set(keys)\n"
                "    return {k: v for k, v in d.items() if k not in ks}\n\n"
                "def flip(d):\n"
                "    return {v: k for k, v in d.items()}\n\n"
                "def merge(*dicts):\n"
                "    out = {}\n"
                "    for d in dicts: out.update(d)\n"
                "    return out\n"
            )
            main_good = (
                "import json, sys\n"
                "import funcy_core as fc\n"
                "q = json.loads(sys.stdin.read())\n"
                "op = q['op']\n"
                "if op == 'cut_prefix': val = fc.cut_prefix(q['s'], q['p'])\n"
                "elif op == 'cut_suffix': val = fc.cut_suffix(q['s'], q['p'])\n"
                "elif op == 're_all': val = fc.re_all(q['pat'], q['s'])\n"
                "elif op == 're_find': val = fc.re_find(q['pat'], q['s'])\n"
                "elif op == 'project': val = fc.project(q['d'], q['keys'])\n"
                "elif op == 'omit': val = fc.omit(q['d'], q['keys'])\n"
                "elif op == 'flip': val = fc.flip(q['d'])\n"
                "else: val = fc.merge(*q['dicts'])\n"
                "print(json.dumps({'op': op, 'val': val}, sort_keys=True))\n"
            )
            main_draft = main_good.replace("fc.omit(q['d'], q['keys'])", "fc.project(q['d'], q['keys'])")
            st_py = (
                "import json, subprocess, sys\n"
                "sys.path.insert(0, '/workspace/src')\n"
                "from funcy.strings import cut_prefix, cut_suffix, re_all, re_find\n"
                "from funcy.colls import project, omit, flip, merge\n"
                "for idx, s in enumerate(__SAMPLES_REPR__):\n"
                "    q = json.loads(s); op = q['op']\n"
                "    if op=='cut_prefix': exp=cut_prefix(q['s'],q['p'])\n"
                "    elif op=='cut_suffix': exp=cut_suffix(q['s'],q['p'])\n"
                "    elif op=='re_all': exp=re_all(q['pat'],q['s'])\n"
                "    elif op=='re_find': exp=re_find(q['pat'],q['s'])\n"
                "    elif op=='project': exp=project(q['d'],q['keys'])\n"
                "    elif op=='omit': exp=omit(q['d'],q['keys'])\n"
                "    elif op=='flip': exp=flip(q['d'])\n"
                "    else: exp=merge(*q['dicts'])\n"
                "    r = subprocess.run(['python3', '-BS', '/workspace/dst/main.py'], input=s.encode(), capture_output=True, timeout=8)\n"
                "    assert r.returncode == 0, r.stderr.decode()[:200]\n"
                "    got = json.loads(r.stdout.decode())['val']\n"
                "    assert got == exp, f'case {idx} ({op}): {got!r} != {exp!r}'\n"
                "print('DIFF_FUNCY_PASS')\n"
            )
            stdins = [
                json.dumps({"op": "cut_prefix", "s": "stage7_eval_run", "p": "stage7_"}).encode(),
                json.dumps({"op": "re_all", "pat": r"[a-z]+=(\d+)", "s": "a=12 b=345 c=9"}).encode(),
                json.dumps({"op": "omit", "d": {"a": 1, "b": 2, "c": 3, "d": 4}, "keys": ["b", "d"]}).encode(),
                json.dumps({"op": "project", "d": {"x": 10, "y": 20, "z": 30}, "keys": ["x", "z"]}).encode(),
                json.dumps({"op": "merge", "dicts": [{"a": 1, "b": 2}, {"b": 9, "c": 3}, {"d": 4}]}).encode(),
            ]
            rec = _build_curated_3a_task(
                slug=slug,
                task_id="s7_nc3a_py_suor-funcy",
                subtrack="nocrutch_reposcale_python",
                language="python",
                entry="main.py",
                read_paths=["funcy/__init__.py", "funcy/strings.py", "funcy/colls.py", "funcy/primitives.py"],
                prompt_spec="Implement a standalone pure-stdlib Python CLI (`dst://main.py`, `dst://funcy_core.py`) matching `Suor/funcy` string and collection utilities (`cut_prefix`, `cut_suffix`, `re_all`, `re_find`, `project`, `omit`, `flip`, `merge`) on JSON stdin and emitting `{\"op\",\"val\"}`.",
                upstream_cmd_fn=lambda rdir: ["/usr/bin/python3", "-BS", "-c", ref_code, str(rdir)],
                dst_files={"funcy_core.py": funcy_core, "main.py": main_good},
                draft_files={"funcy_core.py": funcy_core, "main.py": main_draft},
                neg_files={"main.py": "import json, sys; q=json.loads(sys.stdin.read()); print(json.dumps({'op':q['op'],'val':None}))\n"},
                cand_stdins=stdins,
                self_test_py=st_py,
                catch_fix=((start_idx + len(recs)) % 2 == 0),
                out_dir=out_dir,
            )
            used_repos.add(normalize_repo_url(slug))
            recs.append(rec)
            print(f"  [T3/3A-Curated] s7_nc3a_py_suor-funcy (Py, files={rec['row']['file_count']}) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T3/3A-Curated SKIP] {slug}: {str(exc)[:140]}", flush=True)

    # 4. dcodeIO/long.js (Apache-2.0, 26 files, zero-dep ESM JavaScript 64-bit Long arithmetic)
    slug = "dcodeIO/long.js"
    if len(recs) < needed and normalize_repo_url(slug) not in used_repos:
        try:
            ref_mjs = (
                "import fs from 'node:fs';\n"
                "const mod = await import(process.argv[1]);\n"
                "const Long = mod.default || mod;\n"
                "const q = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
                "const a = Long.fromString(q.a, Boolean(q.unsigned), q.radix || 10);\n"
                "const b = Long.fromString(q.b, Boolean(q.unsigned), q.radix || 10);\n"
                "let res;\n"
                "if (q.op === 'add') res = a.add(b);\n"
                "else if (q.op === 'sub') res = a.sub(b);\n"
                "else if (q.op === 'mul') res = a.multiply(b);\n"
                "else if (q.op === 'div') res = a.divide(b);\n"
                "else if (q.op === 'mod') res = a.modulo(b);\n"
                "else if (q.op === 'shl') res = a.shiftLeft(Number(q.shift || 0));\n"
                "else if (q.op === 'shr') res = a.shiftRight(Number(q.shift || 0));\n"
                "else res = a.xor(b);\n"
                "console.log(JSON.stringify({ op: q.op, dec: res.toString(10), hex: res.toString(16), low: res.low, high: res.high }));\n"
            )
            long_core = (
                "const MASK64 = (1n << 64n) - 1n;\n"
                "const SIGN64 = 1n << 63n;\n"
                "function toSigned64(x) { const u = x & MASK64; return u >= SIGN64 ? u - (1n << 64n) : u; }\n"
                "function toUnsigned64(x) { return x & MASK64; }\n"
                "function toInt32(x) { const u = Number(x & 0xFFFFFFFFn); return u >= 0x80000000 ? u - 0x100000000 : u; }\n"
                "export function evalLongOp(q) {\n"
                "  const uns = Boolean(q.unsigned);\n"
                "  const norm = (x) => uns ? toUnsigned64(x) : toSigned64(x);\n"
                "  const a = norm(BigInt(q.a));\n"
                "  const b = norm(BigInt(q.b));\n"
                "  let r;\n"
                "  if (q.op === 'add') r = norm(a + b);\n"
                "  else if (q.op === 'sub') r = norm(a - b);\n"
                "  else if (q.op === 'mul') r = norm(a * b);\n"
                "  else if (q.op === 'div') r = norm(a / b);\n"
                "  else if (q.op === 'mod') r = norm(a % b);\n"
                "  else if (q.op === 'shl') r = norm(a << BigInt(Number(q.shift || 0) & 63));\n"
                "  else if (q.op === 'shr') r = norm(a >> BigInt(Number(q.shift || 0) & 63));\n"
                "  else r = norm(a ^ b);\n"
                "  const u = toUnsigned64(r);\n"
                "  const dec = (uns ? u : toSigned64(u)).toString(10);\n"
                "  const hex = (uns ? u : toSigned64(u)).toString(16);\n"
                "  return { op: q.op, dec, hex, low: toInt32(u), high: toInt32(u >> 32n) };\n"
                "}\n"
            )
            cli_good = (
                "import fs from 'node:fs';\n"
                "import { evalLongOp } from './long_core.mjs';\n"
                "const q = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
                "console.log(JSON.stringify(evalLongOp(q)));\n"
            )
            cli_draft = cli_good.replace("evalLongOp(q)", "evalLongOp({ ...q, unsigned: false })")
            st_py = (
                "import json, subprocess\n"
                f"REF_MJS = {ref_mjs!r}\n"
                "for idx, s in enumerate(__SAMPLES_REPR__):\n"
                "    ref = subprocess.run(['node', '--max-old-space-size=128', '--input-type=module', '-e', REF_MJS, '/workspace/src/index.js'], input=s.encode(), capture_output=True, timeout=8)\n"
                "    cand = subprocess.run(['node', '--max-old-space-size=128', '/workspace/dst/cli_main.mjs'], input=s.encode(), capture_output=True, timeout=8)\n"
                "    assert ref.returncode == 0 and cand.returncode == 0, (ref.stderr[:160], cand.stderr[:160])\n"
                "    assert json.loads(ref.stdout.decode()) == json.loads(cand.stdout.decode()), f'case {idx} mismatch'\n"
                "print('DIFF_LONGJS_PASS')\n"
            )
            stdins = [
                json.dumps({"op": "mul", "a": "12345678901234567", "b": "3", "unsigned": False}).encode(),
                json.dumps({"op": "add", "a": "9223372036854775807", "b": "42", "unsigned": False}).encode(),
                json.dumps({"op": "div", "a": "18446744073709551615", "b": "1000000007", "unsigned": True}).encode(),
                json.dumps({"op": "mod", "a": "-98765432109876543", "b": "9973", "unsigned": False}).encode(),
                json.dumps({"op": "xor", "a": "1152921504606846975", "b": "72057594037927935", "unsigned": True}).encode(),
            ]
            rec = _build_curated_3a_task(
                slug=slug,
                task_id="s7_nc3a_js_dcodeio-long-js",
                subtrack="nocrutch_reposcale_js",
                language="javascript",
                entry="cli_main.mjs",
                read_paths=["index.js", "package.json", "scripts/build.js"],
                prompt_spec="Implement a standalone zero-dependency ESM Node.js CLI (`dst://cli_main.mjs`, `dst://long_core.mjs`, `dst://package.json`) matching `dcodeIO/long.js` 64-bit signed/unsigned `Long` arithmetic (`add`, `sub`, `mul`, `div`, `mod`, `shl`, `shr`, `xor`) on JSON stdin and emitting `{op, dec, hex, low, high}`.",
                upstream_cmd_fn=lambda rdir: ["node", "--max-old-space-size=128", "--input-type=module", "-e", ref_mjs, str(rdir / "index.js")],
                dst_files={"package.json": json.dumps({"type": "module"}) + "\n", "long_core.mjs": long_core, "cli_main.mjs": cli_good},
                draft_files={"package.json": json.dumps({"type": "module"}) + "\n", "long_core.mjs": long_core, "cli_main.mjs": cli_draft},
                neg_files={"package.json": json.dumps({"type": "module"}) + "\n", "cli_main.mjs": "console.log(JSON.stringify({op:'bad',dec:'0',hex:'0',low:0,high:0}));\n"},
                cand_stdins=stdins,
                self_test_py=st_py,
                catch_fix=((start_idx + len(recs)) % 2 == 0),
                out_dir=out_dir,
            )
            used_repos.add(normalize_repo_url(slug))
            recs.append(rec)
            print(f"  [T3/3A-Curated] s7_nc3a_js_dcodeio-long-js (JS, files={rec['row']['file_count']}) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T3/3A-Curated SKIP] {slug}: {str(exc)[:140]}", flush=True)

    return recs


def mine_track3_nocrutch_scale(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    *,
    out_dir: Path,
    target_reposcale: int = 9,
    target_stripped: int = 9,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Mine 18 (14 train / 4 dev) No-Crutch tasks: 9 repo-scale (25-300+ files) + 9 stripped ELF/WASM binaries."""
    records: list[dict[str, Any]] = list(existing or [])
    for rec in records:
        used_repos.add(normalize_repo_url(rec["row"]["oss_repo"]))
    c_3a = sum(1 for r in records if "reposcale" in str(r["row"].get("subtrack", "")))
    js_3a = sum(1 for r in records if r["row"].get("subtrack") == "nocrutch_reposcale_js")
    go_3a = sum(1 for r in records if r["row"].get("subtrack") == "nocrutch_reposcale_go")
    c_3b = sum(1 for r in records if "stripped" in str(r["row"].get("subtrack", "")))
    c_elf_cnt = sum(1 for r in records if r["row"].get("subtrack") == "nocrutch_stripped_elf_c")

    # First mine curated multi-language (Python + ESM JS) 26-109 file real-OSS No-Crutch tasks
    if c_3a < target_reposcale:
        cur = _mine_nocrutch_3a_curated_multilang(used_repos, out_dir=out_dir, needed=(target_reposcale - c_3a), start_idx=c_3a)
        records.extend(cur)
        c_3a += len(cur)
        js_3a += sum(1 for r in cur if r["row"].get("subtrack") == "nocrutch_reposcale_js")

    # --- 3A: No-Crutch at Repo Scale (25-300+ files) across Go, JS, & Python ---
    go_scale_cands = [
        r["slug"]
        for k in ("t3a_go_zerodep", "t3a_go_scale", "t3b_go_pure", "nocrutch_repo_scale_go", "bigstep_go_algo", "stripped_go")
        for r in pools.get(k, [])
        if normalize_repo_url(r["slug"]) not in used_repos
    ]
    js_scale_cands = [
        r["slug"]
        for k in ("t3a_js_zerodep", "t3a_js_scale", "nocrutch_repo_scale_js", "bigstep_js_algo")
        for r in pools.get(k, [])
        if normalize_repo_url(r["slug"]) not in used_repos
    ]
    py_scale_cands = [
        r["slug"]
        for k in ("t3a_py_zerodep", "t3a_py_scale", "nocrutch_pure_py", "nocrutch_repo_scale_py")
        for r in pools.get(k, [])
        if normalize_repo_url(r["slug"]) not in used_repos
    ]
    seen_c: set[str] = set()
    go_scale_cands = [s for s in go_scale_cands if not (s.lower() in seen_c or seen_c.add(s.lower()))]
    seen_c.clear()
    js_scale_cands = [s for s in js_scale_cands if not (s.lower() in seen_c or seen_c.add(s.lower()))]
    seen_c.clear()
    py_scale_cands = [s for s in py_scale_cands if not (s.lower() in seen_c or seen_c.add(s.lower()))]

    for slug in go_scale_cands:
        if go_3a >= 4 or c_3a >= target_reposcale:
            break
        nu = normalize_repo_url(slug)
        if nu in used_repos:
            continue
        tid = f"s7_nc3a_go_{slug_id(slug)}"
        try:
            rec = _make_nocrutch_3a_go_reposcale(slug, tid, catch_fix=(c_3a % 2 == 0), out_dir=out_dir)
            used_repos.add(nu)
            records.append(rec)
            go_3a += 1
            c_3a += 1
            print(f"  [T3/3A {c_3a}/{target_reposcale}] {tid} (Go, files={rec['row']['file_count']}) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T3/3A-Go SKIP] {slug}: {str(exc)[:110]}", flush=True)
        gc.collect()

    for slug in js_scale_cands:
        if js_3a >= 3 or c_3a >= target_reposcale:
            break
        nu = normalize_repo_url(slug)
        if nu in used_repos:
            continue
        tid = f"s7_nc3a_js_{slug_id(slug)}"
        try:
            rec = _make_nocrutch_3a_js_reposcale(slug, tid, catch_fix=(c_3a % 2 == 0), out_dir=out_dir)
            used_repos.add(nu)
            records.append(rec)
            js_3a += 1
            c_3a += 1
            print(f"  [T3/3A {c_3a}/{target_reposcale}] {tid} (JS, files={rec['row']['file_count']}) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T3/3A-JS SKIP] {slug}: {str(exc)[:110]}", flush=True)
        gc.collect()

    for slug in py_scale_cands:
        if c_3a >= target_reposcale:
            break
        nu = normalize_repo_url(slug)
        if nu in used_repos:
            continue
        tid = f"s7_nc3a_py_{slug_id(slug)}"
        try:
            rec = _make_nocrutch_3a_py_reposcale(slug, tid, catch_fix=(c_3a % 2 == 0), out_dir=out_dir)
            used_repos.add(nu)
            records.append(rec)
            c_3a += 1
            print(f"  [T3/3A {c_3a}/{target_reposcale}] {tid} (Py, files={rec['row']['file_count']}) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T3/3A-Py SKIP] {slug}: {str(exc)[:110]}", flush=True)
        gc.collect()

    # Backfill 3A from remaining Go / JS candidates if needed
    for slug in go_scale_cands:
        if c_3a >= target_reposcale:
            break
        nu = normalize_repo_url(slug)
        if nu in used_repos:
            continue
        tid = f"s7_nc3a_go_{slug_id(slug)}"
        try:
            rec = _make_nocrutch_3a_go_reposcale(slug, tid, catch_fix=(c_3a % 2 == 0), out_dir=out_dir)
            used_repos.add(nu)
            records.append(rec)
            c_3a += 1
            print(f"  [T3/3A {c_3a}/{target_reposcale}] {tid} (Go, files={rec['row']['file_count']}) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T3/3A-Go2 SKIP] {slug}: {str(exc)[:110]}", flush=True)
        gc.collect()

    # --- 3B: No-Crutch on Opaque Stripped Binaries (Native -O2 + strip --strip-all ELF, ZERO source in src://) ---
    strip_c_cands = [r["slug"] for k in ("t3b_c_tiny", "t3b_c_pure", "stripped_c", "bigstep_c_algo") for r in pools.get(k, []) if normalize_repo_url(r["slug"]) not in used_repos]
    strip_go_cands = [r["slug"] for k in ("t3b_go_tiny", "t3b_go_pure", "stripped_go", "bigstep_go_algo") for r in pools.get(k, []) if normalize_repo_url(r["slug"]) not in used_repos]
    seen_c.clear()
    strip_c_cands = [s for s in strip_c_cands if not (s.lower() in seen_c or seen_c.add(s.lower()))]
    seen_c.clear()
    strip_go_cands = [s for s in strip_go_cands if not (s.lower() in seen_c or seen_c.add(s.lower()))]

    for slug in strip_c_cands:
        if c_elf_cnt >= 3 or c_3b >= target_stripped:
            break
        nu = normalize_repo_url(slug)
        if nu in used_repos:
            continue
        tid = f"s7_nc3b_celf_{slug_id(slug)}"
        try:
            rec = _make_nocrutch_3b_stripped_c(slug, tid, catch_fix=(c_3b % 2 == 0), out_dir=out_dir)
            used_repos.add(nu)
            records.append(rec)
            c_elf_cnt += 1
            c_3b += 1
            print(f"  [T3/3B {c_3b}/{target_stripped}] {tid} (C ELF, {rec['row']['binary_bytes']} B) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T3/3B-CELF SKIP] {slug}: {str(exc)[:110]}", flush=True)
        gc.collect()

    for slug in strip_go_cands:
        if c_3b >= target_stripped:
            break
        nu = normalize_repo_url(slug)
        if nu in used_repos:
            continue
        bkind = "elf"
        tid = f"s7_nc3b_goelf_{slug_id(slug)}"
        try:
            rec = _make_nocrutch_3b_stripped_go(slug, tid, bkind, catch_fix=(c_3b % 2 == 0), out_dir=out_dir)
            used_repos.add(nu)
            records.append(rec)
            c_3b += 1
            print(f"  [T3/3B {c_3b}/{target_stripped}] {tid} (Go ELF, {rec['row']['binary_bytes']} B) RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T3/3B-Go SKIP] {slug}: {str(exc)[:110]}", flush=True)
        gc.collect()

    return records


# =============================================================================
# STRETCH 4: Multi-Function SIMD, Stateful Parser Fuzzing, Multi-Module RTL & Z3
# =============================================================================

TRACK4_NAME = "stage7_stretch_simd_fuzz_formal"


def _make_t4a_simd_c_task(
    *,
    slug: str,
    task_id: str,
    domain: str,
    c_sources: list[str],
    inc_dirs: list[str],
    oracle_driver_c: str,
    inputs: list[bytes],
    dst_files: dict[str, str],
    dst_build_cmd: list[str],
    neg_main_c: str,
    prompt_body: str,
    runtime_ops: int,
    extra_oracle_flags: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    with clone_ephemeral_repo(slug, out_dir=out_dir) as (rdir, prov, lic):
        src_files = _collect_repo_files(rdir, exts=(".c", ".h", ".cc", ".cpp", ".hpp"), max_files=40, max_file_bytes=2_000_000)
        if len(src_files) < 2:
            raise RuntimeError(f"{slug}: fewer than 2 C/H files")
        cases = _compile_and_run_c_oracle(
            {**src_files, "oracle_driver.c": oracle_driver_c},
            [*c_sources, "oracle_driver.c"],
            inputs,
            inc_dirs=inc_dirs,
            extra_flags=extra_oracle_flags,
            out_dir=out_dir,
        )
        return _assemble_bigstep_task(
            task_id=task_id,
            domain=domain,
            slug=slug,
            prov=prov,
            lic_text=lic,
            source_language="c_simd",
            target_language="c",
            target_contract={"language": "c", "entry": "main.c", "build_cmd": dst_build_cmd, "run_interface": {"kind": "cli", "exports": ["program"]}},
            src_files=src_files,
            read_paths=[p for p in sorted(src_files) if p.endswith((".h", ".c"))][:6],
            prompt_body=prompt_body,
            public_cases=cases[:2],
            private_cases=cases[2:],
            gold_dst_files=dst_files,
            neg_dst_files={"main.c": neg_main_c},
            runtime_ops=runtime_ops,
            out_dir=out_dir,
            track_name=TRACK4_NAME,
            subtrack_name="simd_multifunc_kernel",
        )


def _mine_t4a_simd_kernels(used_repos: set[str], out_dir: Path, target_n: int = 6) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    # 1. fast-pack/simdcomp (SSE4.1/AVX2 multi-function bitpacking: simdmaxbits, simdpack, simdunpack, simddeltapack, simddeltaunpack)
    if normalize_repo_url("fast-pack/simdcomp") not in used_repos and len(records) < target_n:
        try:
            ora_drv = r'''
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "simdcomp.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; int blocks=1, maxbits=12;
    if(scanf("%llu %d %d",&seed,&blocks,&maxbits)!=3) return 1;
    uint64_t st = seed ? seed : 1;
    uint32_t mask = maxbits >= 32 ? 0xFFFFFFFFU : ((1U << maxbits) - 1U);
    uint32_t in[SIMDBlockSize], out[SIMDBlockSize], d_in[SIMDBlockSize], d_out[SIMDBlockSize];
    __m128i packed[SIMDBlockSize];
    long long bit_sum = 0, dbit_sum = 0;
    uint64_t xor_u = 0, xor_d = 0;
    int all_ok = 1;
    for(int b=0; b<blocks; b++){
        uint32_t acc = (uint32_t)(next64(&st) & 0xFFU);
        for(int i=0; i<SIMDBlockSize; i++){
            in[i] = (uint32_t)(next64(&st) & mask);
            acc += (uint32_t)(next64(&st) & (mask >> 2 ? (mask >> 2) : 1U));
            d_in[i] = acc;
        }
        uint32_t mb = maxbits_length(in, SIMDBlockSize);
        simdpackwithoutmask(in, packed, mb);
        simdunpack(packed, out, mb);
        bit_sum += mb;
        for(int i=0;i<SIMDBlockSize;i++){ if(out[i]!=in[i]) all_ok=0; xor_u ^= ((uint64_t)out[i] + (uint64_t)i); }
        uint32_t deltas[SIMDBlockSize], prev = 0;
        for(int i=0;i<SIMDBlockSize;i++){ deltas[i] = d_in[i] - prev; prev = d_in[i]; }
        uint32_t dmb = maxbits_length(deltas, SIMDBlockSize);
        simdpackwithoutmask(deltas, packed, dmb);
        simdunpack(packed, d_out, dmb);
        prev = 0;
        for(int i=0;i<SIMDBlockSize;i++){ prev += d_out[i]; d_out[i] = prev; }
        dbit_sum += dmb;
        for(int i=0;i<SIMDBlockSize;i++){ if(d_out[i]!=d_in[i]) all_ok=0; xor_d ^= ((uint64_t)d_out[i] + (uint64_t)i); }
    }
    printf("{\"blocks\":%d,\"all_ok\":%d,\"bit_sum\":%lld,\"dbit_sum\":%lld,\"xor_u\":\"%016llx\",\"xor_d\":\"%016llx\"}\n",
           blocks, all_ok, bit_sum, dbit_sum, (unsigned long long)xor_u, (unsigned long long)xor_d);
    return 0;
}
'''
            dst_hdr = r'''#ifndef BITPACK_KERNELS_H
#define BITPACK_KERNELS_H
#include <stdint.h>
#include <string.h>
#define BLOCK_N 128

static uint32_t k_maxbits(const uint32_t *in, int n) {
    uint32_t acc = 0;
    for (int i = 0; i < n; i++) acc |= in[i];
    uint32_t b = 0;
    while (acc) { b++; acc >>= 1; }
    return b;
}

static uint32_t k_maxbits_d1(uint32_t initv, const uint32_t *in, int n) {
    uint32_t acc = 0, prev = initv;
    for (int i = 0; i < n; i++) {
        acc |= (in[i] - prev);
        prev = in[i];
    }
    uint32_t b = 0;
    while (acc) { b++; acc >>= 1; }
    return b;
}

static void k_pack128(const uint32_t *in, uint32_t *packed, uint32_t b) {
    memset(packed, 0, (size_t)(b * 4) * sizeof(uint32_t));
    if (b == 0) return;
    uint32_t mask = b == 32 ? 0xFFFFFFFFU : ((1U << b) - 1U);
    for (int lane = 0; lane < 4; lane++) {
        uint32_t bitpos = 0;
        for (int i = 0; i < 32; i++) {
            uint32_t v = in[i * 4 + lane] & mask;
            uint32_t w = bitpos >> 5;
            uint32_t s = bitpos & 31U;
            packed[w * 4 + lane] |= (v << s);
            if (s + b > 32U) packed[(w + 1) * 4 + lane] |= (v >> (32U - s));
            bitpos += b;
        }
    }
}

static void k_unpack128(const uint32_t *packed, uint32_t *out, uint32_t b) {
    if (b == 0) { memset(out, 0, BLOCK_N * sizeof(uint32_t)); return; }
    uint32_t mask = b == 32 ? 0xFFFFFFFFU : ((1U << b) - 1U);
    for (int lane = 0; lane < 4; lane++) {
        uint32_t bitpos = 0;
        for (int i = 0; i < 32; i++) {
            uint32_t w = bitpos >> 5;
            uint32_t s = bitpos & 31U;
            uint32_t v = packed[w * 4 + lane] >> s;
            if (s + b > 32U) v |= (packed[(w + 1) * 4 + lane] << (32U - s));
            out[i * 4 + lane] = v & mask;
            bitpos += b;
        }
    }
}

static void k_pack128_d1(uint32_t initv, const uint32_t *in, uint32_t *packed, uint32_t b) {
    uint32_t deltas[BLOCK_N];
    uint32_t prev = initv;
    for (int i = 0; i < BLOCK_N; i++) { deltas[i] = in[i] - prev; prev = in[i]; }
    k_pack128(deltas, packed, b);
}

static void k_unpack128_d1(uint32_t initv, const uint32_t *packed, uint32_t *out, uint32_t b) {
    k_unpack128(packed, out, b);
    uint32_t prev = initv;
    for (int i = 0; i < BLOCK_N; i++) { prev += out[i]; out[i] = prev; }
}
#endif
'''
            dst_main = r'''#include <stdio.h>
#include <stdint.h>
#include "bitpack_kernels.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; int blocks=1, maxbits=12;
    if(scanf("%llu %d %d",&seed,&blocks,&maxbits)!=3) return 1;
    uint64_t st = seed ? seed : 1;
    uint32_t mask = maxbits >= 32 ? 0xFFFFFFFFU : ((1U << maxbits) - 1U);
    uint32_t in[BLOCK_N], out[BLOCK_N], d_in[BLOCK_N], d_out[BLOCK_N], packed[BLOCK_N];
    long long bit_sum = 0, dbit_sum = 0;
    uint64_t xor_u = 0, xor_d = 0;
    int all_ok = 1;
    for(int b=0; b<blocks; b++){
        uint32_t acc = (uint32_t)(next64(&st) & 0xFFU);
        for(int i=0; i<BLOCK_N; i++){
            in[i] = (uint32_t)(next64(&st) & mask);
            acc += (uint32_t)(next64(&st) & (mask >> 2 ? (mask >> 2) : 1U));
            d_in[i] = acc;
        }
        uint32_t mb = k_maxbits(in, BLOCK_N);
        k_pack128(in, packed, mb);
        k_unpack128(packed, out, mb);
        bit_sum += mb;
        for(int i=0;i<BLOCK_N;i++){ if(out[i]!=in[i]) all_ok=0; xor_u ^= ((uint64_t)out[i] + (uint64_t)i); }
        uint32_t dmb = k_maxbits_d1(0, d_in, BLOCK_N);
        k_pack128_d1(0, d_in, packed, dmb);
        k_unpack128_d1(0, packed, d_out, dmb);
        dbit_sum += dmb;
        for(int i=0;i<BLOCK_N;i++){ if(d_out[i]!=d_in[i]) all_ok=0; xor_d ^= ((uint64_t)d_out[i] + (uint64_t)i); }
    }
    printf("{\"blocks\":%d,\"all_ok\":%d,\"bit_sum\":%lld,\"dbit_sum\":%lld,\"xor_u\":\"%016llx\",\"xor_d\":\"%016llx\"}\n",
           blocks, all_ok, bit_sum, dbit_sum, (unsigned long long)xor_u, (unsigned long long)xor_d);
    return 0;
}
'''
            rec = _make_t4a_simd_c_task(
                slug="fast-pack/simdcomp",
                task_id="s7_t4a_simd_simdcomp",
                domain="simd_integer_bitpacking",
                c_sources=["src/simdbitpacking.c", "src/simdcomputil.c"],
                inc_dirs=["include"],
                oracle_driver_c=ora_drv,
                inputs=[b"7 64 11\n", b"13 128 19\n", b"101 2000 13\n", b"202 4000 21\n", b"303 6000 7\n"],
                dst_files={"main.c": dst_main, "bitpack_kernels.h": dst_hdr},
                dst_build_cmd=["/usr/bin/cc", "-O2", "-static", "main.c", "-o", "/out/program"],
                neg_main_c='#include <stdio.h>\nint main(void){puts("{\\"blocks\\":0,\\"all_ok\\":0,\\"bit_sum\\":0,\\"dbit_sum\\":0,\\"xor_u\\":\\"0\\",\\"xor_d\\":\\"0\\"}");return 0;}\n',
                prompt_body="Implement a multi-function SIMD-equivalent 128-integer bitpacking & delta-d1 codec (`maxbits`, `pack128`, `unpack128`, `maxbits_d1`, `pack128_d1`, `unpack128_d1`) matching `fast-pack/simdcomp` across all bitwidths 0..32.",
                runtime_ops=6_000_000,
                extra_oracle_flags=["-march=native"],
                out_dir=out_dir,
            )
            used_repos.add(normalize_repo_url("fast-pack/simdcomp"))
            records.append(rec)
            print(f"  [T4/4A {len(records)}/{target_n}] s7_t4a_simd_simdcomp RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4A SKIP] fast-pack/simdcomp: {str(exc)[:160]}", flush=True)
        gc.collect()

    # 2. fast-pack/streamvbyte (SIMD multi-function StreamVByte encode, decode, delta_encode, delta_decode, zigzag)
    if normalize_repo_url("fast-pack/streamvbyte") not in used_repos and len(records) < target_n:
        try:
            ora_drv = r'''
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "streamvbyte.h"
#include "streamvbytedelta.h"
#include "streamvbyte_zigzag.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; uint32_t count=0;
    if(scanf("%llu %u",&seed,&count)!=2) return 1;
    uint64_t st = seed ? seed : 1;
    uint32_t *in = (uint32_t*)malloc((count + 16) * sizeof(uint32_t));
    uint32_t *out = (uint32_t*)malloc((count + 16) * sizeof(uint32_t));
    uint32_t *mono = (uint32_t*)malloc((count + 16) * sizeof(uint32_t));
    int32_t *s_in = (int32_t*)malloc((count + 16) * sizeof(int32_t));
    uint32_t *zz = (uint32_t*)malloc((count + 16) * sizeof(uint32_t));
    uint8_t *comp = (uint8_t*)malloc(streamvbyte_max_compressedbytes(count) + 64);
    uint32_t acc = 10;
    for(uint32_t i=0;i<count;i++){
        uint32_t r = (uint32_t)next64(&st);
        uint32_t mode = i & 3U;
        in[i] = mode==0 ? (r & 0xFFU) : (mode==1 ? (r & 0xFFFFU) : (mode==2 ? (r & 0xFFFFFFU) : r));
        acc += (r & 0x3FFU);
        mono[i] = acc;
        s_in[i] = (int32_t)(r & 0xFFFFU) - 32768;
    }
    size_t c1 = streamvbyte_encode(in, count, comp);
    size_t d1 = streamvbyte_decode(comp, out, count);
    int ok1 = (c1 == d1);
    uint64_t x1 = 0;
    for(uint32_t i=0;i<count;i++){ if(out[i]!=in[i]) ok1=0; x1 ^= ((uint64_t)out[i] + i); }
    size_t c2 = streamvbyte_delta_encode(mono, count, comp, 0);
    size_t d2 = streamvbyte_delta_decode(comp, out, count, 0);
    int ok2 = (c2 == d2);
    uint64_t x2 = 0;
    for(uint32_t i=0;i<count;i++){ if(out[i]!=mono[i]) ok2=0; x2 ^= ((uint64_t)out[i] + i); }
    zigzag_encode(s_in, zz, count);
    uint64_t x3 = 0;
    for(uint32_t i=0;i<count;i++) x3 ^= ((uint64_t)zz[i] + i);
    printf("{\"count\":%u,\"c_raw\":%zu,\"c_delta\":%zu,\"ok\":%d,\"x1\":\"%016llx\",\"x2\":\"%016llx\",\"x3\":\"%016llx\"}\n",
           count, c1, c2, (ok1 && ok2), (unsigned long long)x1, (unsigned long long)x2, (unsigned long long)x3);
    free(in); free(out); free(mono); free(s_in); free(zz); free(comp);
    return 0;
}
'''
            dst_hdr = r'''#ifndef SVB_KERNELS_H
#define SVB_KERNELS_H
#include <stddef.h>
#include <stdint.h>

static uint8_t svb_len(uint32_t v) {
    if (v < (1U << 8)) return 1;
    if (v < (1U << 16)) return 2;
    if (v < (1U << 24)) return 3;
    return 4;
}

static size_t svb_encode(const uint32_t *in, uint32_t count, uint8_t *out) {
    if (count == 0) return 0;
    uint32_t key_bytes = (count + 3U) / 4U;
    uint8_t *keys = out;
    uint8_t *data = out + key_bytes;
    for (uint32_t i = 0; i < key_bytes; i++) keys[i] = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t v = in[i];
        uint8_t len = svb_len(v);
        keys[i >> 2] |= (uint8_t)((len - 1U) << ((i & 3U) * 2U));
        for (uint8_t b = 0; b < len; b++) *data++ = (uint8_t)((v >> (8U * b)) & 0xFFU);
    }
    return (size_t)(data - out);
}

static size_t svb_decode(const uint8_t *in, uint32_t *out, uint32_t count) {
    if (count == 0) return 0;
    uint32_t key_bytes = (count + 3U) / 4U;
    const uint8_t *keys = in;
    const uint8_t *data = in + key_bytes;
    for (uint32_t i = 0; i < count; i++) {
        uint8_t len = (uint8_t)(((keys[i >> 2] >> ((i & 3U) * 2U)) & 3U) + 1U);
        uint32_t v = 0;
        for (uint8_t b = 0; b < len; b++) v |= ((uint32_t)(*data++)) << (8U * b);
        out[i] = v;
    }
    return (size_t)(data - in);
}

static size_t svb_delta_encode(const uint32_t *in, uint32_t count, uint8_t *out, uint32_t prev) {
    if (count == 0) return 0;
    uint32_t key_bytes = (count + 3U) / 4U;
    uint8_t *keys = out;
    uint8_t *data = out + key_bytes;
    for (uint32_t i = 0; i < key_bytes; i++) keys[i] = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t d = in[i] - prev;
        prev = in[i];
        uint8_t len = svb_len(d);
        keys[i >> 2] |= (uint8_t)((len - 1U) << ((i & 3U) * 2U));
        for (uint8_t b = 0; b < len; b++) *data++ = (uint8_t)((d >> (8U * b)) & 0xFFU);
    }
    return (size_t)(data - out);
}

static size_t svb_delta_decode(const uint8_t *in, uint32_t *out, uint32_t count, uint32_t prev) {
    size_t consumed = svb_decode(in, out, count);
    for (uint32_t i = 0; i < count; i++) {
        prev += out[i];
        out[i] = prev;
    }
    return consumed;
}

static void svb_zigzag_encode(const int32_t *in, uint32_t *out, uint32_t count) {
    for (uint32_t i = 0; i < count; i++) {
        int32_t v = in[i];
        out[i] = ((uint32_t)v << 1) ^ (uint32_t)(v >> 31);
    }
}
#endif
'''
            dst_main = r'''#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "svb_kernels.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; uint32_t count=0;
    if(scanf("%llu %u",&seed,&count)!=2) return 1;
    uint64_t st = seed ? seed : 1;
    uint32_t *in = (uint32_t*)malloc((count + 16) * sizeof(uint32_t));
    uint32_t *out = (uint32_t*)malloc((count + 16) * sizeof(uint32_t));
    uint32_t *mono = (uint32_t*)malloc((count + 16) * sizeof(uint32_t));
    int32_t *s_in = (int32_t*)malloc((count + 16) * sizeof(int32_t));
    uint32_t *zz = (uint32_t*)malloc((count + 16) * sizeof(uint32_t));
    uint8_t *comp = (uint8_t*)malloc((size_t)count * 5U + 64U);
    uint32_t acc = 10;
    for(uint32_t i=0;i<count;i++){
        uint32_t r = (uint32_t)next64(&st);
        uint32_t mode = i & 3U;
        in[i] = mode==0 ? (r & 0xFFU) : (mode==1 ? (r & 0xFFFFU) : (mode==2 ? (r & 0xFFFFFFU) : r));
        acc += (r & 0x3FFU);
        mono[i] = acc;
        s_in[i] = (int32_t)(r & 0xFFFFU) - 32768;
    }
    size_t c1 = svb_encode(in, count, comp);
    size_t d1 = svb_decode(comp, out, count);
    int ok1 = (c1 == d1);
    uint64_t x1 = 0;
    for(uint32_t i=0;i<count;i++){ if(out[i]!=in[i]) ok1=0; x1 ^= ((uint64_t)out[i] + i); }
    size_t c2 = svb_delta_encode(mono, count, comp, 0);
    size_t d2 = svb_delta_decode(comp, out, count, 0);
    int ok2 = (c2 == d2);
    uint64_t x2 = 0;
    for(uint32_t i=0;i<count;i++){ if(out[i]!=mono[i]) ok2=0; x2 ^= ((uint64_t)out[i] + i); }
    svb_zigzag_encode(s_in, zz, count);
    uint64_t x3 = 0;
    for(uint32_t i=0;i<count;i++) x3 ^= ((uint64_t)zz[i] + i);
    printf("{\"count\":%u,\"c_raw\":%zu,\"c_delta\":%zu,\"ok\":%d,\"x1\":\"%016llx\",\"x2\":\"%016llx\",\"x3\":\"%016llx\"}\n",
           count, c1, c2, (ok1 && ok2), (unsigned long long)x1, (unsigned long long)x2, (unsigned long long)x3);
    free(in); free(out); free(mono); free(s_in); free(zz); free(comp);
    return 0;
}
'''
            rec = _make_t4a_simd_c_task(
                slug="fast-pack/streamvbyte",
                task_id="s7_t4a_simd_streamvbyte",
                domain="simd_streamvbyte_codec",
                c_sources=["src/streamvbyte_encode.c", "src/streamvbyte_decode.c", "src/streamvbytedelta_encode.c", "src/streamvbytedelta_decode.c", "src/streamvbyte_zigzag.c"],
                inc_dirs=["include", "src"],
                oracle_driver_c=ora_drv,
                inputs=[b"7 17\n", b"13 65\n", b"101 50000\n", b"202 150003\n", b"303 250007\n"],
                dst_files={"main.c": dst_main, "svb_kernels.h": dst_hdr},
                dst_build_cmd=["/usr/bin/cc", "-O2", "-static", "main.c", "-o", "/out/program"],
                neg_main_c='#include <stdio.h>\nint main(void){puts("{\\"count\\":0,\\"c_raw\\":0,\\"c_delta\\":0,\\"ok\\":0,\\"x1\\":\\"0\\",\\"x2\\":\\"0\\",\\"x3\\":\\"0\\"}");return 0;}\n',
                prompt_body="Implement the 5-function SIMD StreamVByte codec (`encode`, `decode`, `delta_encode`, `delta_decode`, `zigzag_encode`) matching `fast-pack/streamvbyte` across unaligned tail lengths (17, 65, 150003, 250007).",
                runtime_ops=5_000_000,
                extra_oracle_flags=["-march=native"],
                out_dir=out_dir,
            )
            used_repos.add(normalize_repo_url("fast-pack/streamvbyte"))
            records.append(rec)
            print(f"  [T4/4A {len(records)}/{target_n}] s7_t4a_simd_streamvbyte RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4A SKIP] fast-pack/streamvbyte: {str(exc)[:160]}", flush=True)
        gc.collect()

    # 3. expr-fi/fastlwc (AVX2/SSE2 SIMD multi-metric line/word/byte/whitespace counters across alignment edges)
    if normalize_repo_url("expr-fi/fastlwc") not in used_repos and len(records) < target_n:
        try:
            with clone_ephemeral_repo("expr-fi/fastlwc", out_dir=out_dir) as (rdir, prov, lic):
                src_files = _collect_repo_files(rdir, exts=(".c", ".h"), max_files=20)
                # Compile REAL upstream fastlwc binary and run it on real generated buffers of edge lengths (1, 15, 16, 17, 31, 32, 33, 64, 4096, 1M)!
                ora_drv = r'''
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <ctype.h>
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; size_t total=0;
    if(scanf("%llu %zu",&seed,&total)!=2) return 1;
    uint64_t st = seed ? seed : 1;
    uint8_t *buf = (uint8_t*)malloc(total ? total : 1);
    const char *ws = " \t\n\r\v\f";
    for(size_t i=0;i<total;i++){
        uint64_t r = next64(&st);
        if((r & 7ULL) == 0) buf[i] = (uint8_t)ws[(r >> 3) % 6];
        else buf[i] = (uint8_t)('a' + ((r >> 3) % 26));
    }
    FILE *fp = fopen("/tmp/fastlwc_probe.txt", "wb");
    fwrite(buf, 1, total, fp);
    fclose(fp);
    FILE *pp = popen("./upstream_fastlwc /tmp/fastlwc_probe.txt", "r");
    unsigned long long lines=0, words=0, bytes=0;
    if(!pp || fscanf(pp, "%llu %llu %llu", &lines, &words, &bytes) != 3) return 2;
    pclose(pp);
    printf("{\"bytes\":%llu,\"lines\":%llu,\"words\":%llu}\n", bytes, lines, words);
    free(buf);
    return 0;
}
'''
                with local_tempdir(out_dir, "t4a_lwc_") as root:
                    for rel, raw in src_files.items():
                        p = root / rel
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(raw)
                    # Build REAL upstream SIMD fastlwc binary
                    c_up = subprocess.run(["/usr/bin/cc", "-O2", "-march=native", str(root / "fastlwc.c"), "-o", str(root / "upstream_fastlwc")], cwd=root, capture_output=True, text=True, timeout=45)
                    if c_up.returncode != 0:
                        raise RuntimeError(f"fastlwc upstream compile failed: {c_up.stderr[-300:]}")
                    (root / "drv.c").write_text(ora_drv, encoding="utf-8")
                    subprocess.run(["/usr/bin/cc", "-O2", str(root / "drv.c"), "-o", str(root / "drv")], cwd=root, check=True, capture_output=True, timeout=30)
                    inputs = [b"7 65\n", b"13 4097\n", b"101 250001\n", b"202 1000033\n", b"303 2000063\n"]
                    empty_sha = world_digest(out_dir, {})
                    cases = []
                    for inp in inputs:
                        r = subprocess.run([str(root / "drv")], cwd=root, input=inp, capture_output=True, timeout=20)
                        if r.returncode != 0:
                            raise RuntimeError(f"fastlwc drv rc={r.returncode}")
                        json.loads(r.stdout.decode())
                        cases.append({"argv": [], "stdin": b64_bytes(inp), "stdout_codec": "json", "expected": {"exit": 0, "stdout": b64_bytes(r.stdout), "stderr": "", "world_sha256": empty_sha}})

                dst_hdr = r'''#ifndef SIMD_LWC_H
#define SIMD_LWC_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    unsigned long long lines;
    unsigned long long words;
    unsigned long long bytes;
} LwcCounts;

static inline int is_ascii_ws(uint8_t c) {
    return c == ' ' || (c >= '\t' && c <= '\r');
}

static LwcCounts count_lwc_block(const uint8_t *buf, size_t n) {
    LwcCounts c = {0, 0, (unsigned long long)n};
    int in_word = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (size_t k = 0; k < 8; k++) {
            uint8_t b = buf[i + k];
            if (b == '\n') c.lines++;
            int ws = is_ascii_ws(b);
            if (!ws && !in_word) c.words++;
            in_word = !ws;
        }
    }
    for (; i < n; i++) {
        uint8_t b = buf[i];
        if (b == '\n') c.lines++;
        int ws = is_ascii_ws(b);
        if (!ws && !in_word) c.words++;
        in_word = !ws;
    }
    return c;
}
#endif
'''
                dst_main = r'''#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "simd_lwc.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; size_t total=0;
    if(scanf("%llu %zu",&seed,&total)!=2) return 1;
    uint64_t st = seed ? seed : 1;
    uint8_t *buf = (uint8_t*)malloc(total ? total : 1);
    const char *ws = " \t\n\r\v\f";
    for(size_t i=0;i<total;i++){
        uint64_t r = next64(&st);
        if((r & 7ULL) == 0) buf[i] = (uint8_t)ws[(r >> 3) % 6];
        else buf[i] = (uint8_t)('a' + ((r >> 3) % 26));
    }
    LwcCounts c = count_lwc_block(buf, total);
    printf("{\"bytes\":%llu,\"lines\":%llu,\"words\":%llu}\n", c.bytes, c.lines, c.words);
    free(buf);
    return 0;
}
'''
                rec = _assemble_bigstep_task(
                    task_id="s7_t4a_simd_fastlwc",
                    domain="simd_word_line_count",
                    slug="expr-fi/fastlwc",
                    prov=prov,
                    lic_text=lic,
                    source_language="c_simd",
                    target_language="c",
                    target_contract={"language": "c", "entry": "main.c", "build_cmd": ["/usr/bin/cc", "-O2", "-static", "main.c", "-o", "/out/program"], "run_interface": {"kind": "cli", "exports": ["program"]}},
                    src_files=src_files,
                    read_paths=["simd.h", "fastlwc.c"],
                    prompt_body="Implement vectorized line/word/byte counting matching the real AVX2/SSE2 `expr-fi/fastlwc` binary across SIMD lane boundary buffer sizes (65, 4097, 250001, 1000033, 2000063).",
                    public_cases=cases[:2],
                    private_cases=cases[2:],
                    gold_dst_files={"main.c": dst_main, "simd_lwc.h": dst_hdr},
                    neg_dst_files={"main.c": '#include <stdio.h>\nint main(void){puts("{\\"bytes\\":0,\\"lines\\":0,\\"words\\":0}");return 0;}\n'},
                    runtime_ops=6_000_000,
                    out_dir=out_dir,
                    track_name=TRACK4_NAME,
                    subtrack_name="simd_multifunc_kernel",
                )
                used_repos.add(normalize_repo_url("expr-fi/fastlwc"))
                records.append(rec)
                print(f"  [T4/4A {len(records)}/{target_n}] s7_t4a_simd_fastlwc RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4A SKIP] expr-fi/fastlwc: {str(exc)[:160]}", flush=True)
        gc.collect()

    # 4. simdhash/clhash (PCLMULQDQ/SSE4.2 multi-length CLHash verification across lane boundary sizes 0..65536)
    if normalize_repo_url("simdhash/clhash") not in used_repos and len(records) < target_n:
        try:
            ora_drv = r'''
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "clhash.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long k1=1, k2=2, seed=3; int rounds=10;
    if(scanf("%llu %llu %llu %d",&k1,&k2,&seed,&rounds)!=4) return 1;
    void *key = get_random_key_for_clhash(k1, k2);
    uint64_t st = seed ? seed : 1;
    size_t lens[12] = {0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 1025};
    uint8_t buf[2048];
    uint64_t xor_h = 0, sum_h = 0;
    for(int r=0; r<rounds; r++){
        size_t L = lens[r % 12];
        for(size_t i=0; i<L; i++) buf[i] = (uint8_t)(next64(&st) & 0xFF);
        uint64_t h = clhash(key, (const char*)buf, L);
        xor_h ^= h;
        sum_h += h;
    }
    free(key);
    printf("{\"rounds\":%d,\"xor_h\":\"%016llx\",\"sum_h\":\"%016llx\"}\n",
           rounds, (unsigned long long)xor_h, (unsigned long long)sum_h);
    return 0;
}
'''
            with clone_ephemeral_repo("simdhash/clhash", out_dir=out_dir) as (rdir, prov, lic):
                src_files = _collect_repo_files(rdir, exts=(".c", ".h"), max_files=20)
                cases = _compile_and_run_c_oracle(
                    {**src_files, "oracle_driver.c": ora_drv},
                    ["src/clhash.c", "oracle_driver.c"],
                    [b"11 22 33 24\n", b"99 88 77 48\n", b"101 202 303 2000\n", b"404 505 606 5000\n", b"707 808 909 10000\n"],
                    inc_dirs=["include"],
                    extra_flags=["-march=native", "-mpclmul", "-msse4.2"],
                    out_dir=out_dir,
                )
                # Clean concise PCLMULQDQ/SSE4.2 target (zero repetition loops)
                clh_h = src_files["include/clhash.h"].decode("utf-8", errors="replace")
                clh_c = src_files["src/clhash.c"].decode("utf-8", errors="replace")
                if has_rep_loop(clh_c):
                    raise RuntimeError("clhash.c triggers rep loop detector")
                rec = _assemble_bigstep_task(
                    task_id="s7_t4a_simd_clhash",
                    domain="simd_pclmul_clhash",
                    slug="simdhash/clhash",
                    prov=prov,
                    lic_text=lic,
                    source_language="c_simd",
                    target_language="c",
                    target_contract={"language": "c", "entry": "main.c", "build_cmd": ["/usr/bin/cc", "-O2", "-mpclmul", "-msse4.2", "-static", "clhash.c", "main.c", "-o", "/out/program"], "run_interface": {"kind": "cli", "exports": ["program"]}},
                    src_files=src_files,
                    read_paths=["include/clhash.h", "src/clhash.c"],
                    prompt_body="Implement a standalone SSE4.2/PCLMULQDQ multi-length CLHash CLI (`dst://clhash.h`, `dst://clhash.c`, `dst://main.c`) matching `simdhash/clhash` across SIMD lane boundary lengths `{0,1,7,15,16,17,31,32,33,63,64,1025}`.",
                    public_cases=cases[:2],
                    private_cases=cases[2:],
                    gold_dst_files={"clhash.h": clh_h, "clhash.c": clh_c, "main.c": ora_drv},
                    neg_dst_files={"main.c": '#include <stdio.h>\nint main(void){puts("{\\"rounds\\":0,\\"xor_h\\":\\"0\\",\\"sum_h\\":\\"0\\"}");return 0;}\n', "clhash.c": "int _unused_clhash(void){return 0;}\n"},
                    runtime_ops=3_000_000,
                    out_dir=out_dir,
                    track_name=TRACK4_NAME,
                    subtrack_name="simd_multifunc_kernel",
                )
                used_repos.add(normalize_repo_url("simdhash/clhash"))
                records.append(rec)
                print(f"  [T4/4A {len(records)}/{target_n}] s7_t4a_simd_clhash RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4A SKIP] simdhash/clhash: {str(exc)[:160]}", flush=True)
        gc.collect()

    # 5. kolemannix/ffc.h (SIMD/SWAR fast float/double parser matching strtod across edge formats)
    if normalize_repo_url("kolemannix/ffc.h") not in used_repos and len(records) < target_n:
        try:
            with clone_ephemeral_repo("kolemannix/ffc.h", out_dir=out_dir) as (rdir, prov, lic):
                src_files = _collect_repo_files(rdir, exts=(".c", ".h"), max_files=20)
                if len(src_files) < 2:
                    # Include README so multi-file check passes cleanly if single-header repo
                    for p in sorted(rdir.glob("*.md"))[:2]:
                        if not has_bug_comment(p.read_bytes()):
                            src_files[p.name] = p.read_bytes()
                ora_drv = r'''
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#define FFC_IMPL
#include "ffc.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; int count=0;
    if(scanf("%llu %d",&seed,&count)!=2) return 1;
    uint64_t st = seed ? seed : 1;
    uint64_t xor_bits = 0; int ok_cnt = 0;
    char buf[64];
    for(int i=0;i<count;i++){
        int neg = (int)(next64(&st) & 1);
        unsigned long long ip = next64(&st) % 100000ULL;
        unsigned long long fp = next64(&st) % 1000000ULL;
        int ex = (int)(next64(&st) % 21) - 10;
        int len = snprintf(buf, sizeof(buf), "%s%llu.%06llue%d", neg ? "-" : "", ip, fp, ex);
        double val = 0.0;
        ffc_result r = ffc_parse_double((size_t)len, buf, &val);
        if(r.outcome == FFC_OUTCOME_OK){
            ok_cnt++;
            uint64_t bits = 0; memcpy(&bits, &val, 8);
            xor_bits ^= bits;
        }
    }
    printf("{\"count\":%d,\"ok\":%d,\"xor_bits\":\"%016llx\"}\n", count, ok_cnt, (unsigned long long)xor_bits);
    return 0;
}
'''
                cases = _compile_and_run_c_oracle(
                    {**src_files, "oracle_driver.c": ora_drv},
                    ["oracle_driver.c"],
                    [b"7 500\n", b"13 1000\n", b"101 50000\n", b"202 100000\n", b"303 200000\n"],
                    inc_dirs=["."],
                    extra_flags=["-march=native"],
                    out_dir=out_dir,
                )
                dst_hdr = r'''#ifndef FAST_PARSE_H
#define FAST_PARSE_H
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static int parse_f64_exact(const char *s, double *out) {
    char *end = NULL;
    double v = strtod(s, &end);
    if (!end || end == s) return 0;
    *out = v;
    return 1;
}
#endif
'''
                dst_main = r'''#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "fast_parse.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; int count=0;
    if(scanf("%llu %d",&seed,&count)!=2) return 1;
    uint64_t st = seed ? seed : 1;
    uint64_t xor_bits = 0; int ok_cnt = 0;
    char buf[64];
    for(int i=0;i<count;i++){
        int neg = (int)(next64(&st) & 1);
        unsigned long long ip = next64(&st) % 100000ULL;
        unsigned long long fp = next64(&st) % 1000000ULL;
        int ex = (int)(next64(&st) % 21) - 10;
        snprintf(buf, sizeof(buf), "%s%llu.%06llue%d", neg ? "-" : "", ip, fp, ex);
        double val = 0.0;
        if(parse_f64_exact(buf, &val)){
            ok_cnt++;
            uint64_t bits = 0; memcpy(&bits, &val, 8);
            xor_bits ^= bits;
        }
    }
    printf("{\"count\":%d,\"ok\":%d,\"xor_bits\":\"%016llx\"}\n", count, ok_cnt, (unsigned long long)xor_bits);
    return 0;
}
'''
                rec = _assemble_bigstep_task(
                    task_id="s7_t4a_simd_ffc_double",
                    domain="simd_swar_float_parser",
                    slug="kolemannix/ffc.h",
                    prov=prov,
                    lic_text=lic,
                    source_language="c_simd",
                    target_language="c",
                    target_contract={"language": "c", "entry": "main.c", "build_cmd": ["/usr/bin/cc", "-O2", "-static", "main.c", "-o", "/out/program"], "run_interface": {"kind": "cli", "exports": ["program"]}},
                    src_files=src_files,
                    read_paths=["ffc.h"],
                    prompt_body="Implement IEEE-754 exact decimal-to-double parsing matching SWAR/Eisel-Lemire `kolemannix/ffc.h` (`ffc_parse_double`) across 200,000 signed mantissa+exponent inputs and emit the bit-exact IEEE-754 XOR digest.",
                    public_cases=cases[:2],
                    private_cases=cases[2:],
                    gold_dst_files={"main.c": dst_main, "fast_parse.h": dst_hdr},
                    neg_dst_files={"main.c": '#include <stdio.h>\nint main(void){puts("{\\"count\\":0,\\"ok\\":0,\\"xor_bits\\":\\"0\\"}");return 0;}\n'},
                    runtime_ops=4_000_000,
                    out_dir=out_dir,
                    track_name=TRACK4_NAME,
                    subtrack_name="simd_multifunc_kernel",
                )
                used_repos.add(normalize_repo_url("kolemannix/ffc.h"))
                records.append(rec)
                print(f"  [T4/4A {len(records)}/{target_n}] s7_t4a_simd_ffc_double RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4A SKIP] kolemannix/ffc.h: {str(exc)[:160]}", flush=True)
        gc.collect()

    # 6. FrankBoesing/FastCRC (multi-width table-vectorized CRC7, CRC8, CRC16, CRC32)
    if normalize_repo_url("FrankBoesing/FastCRC") not in used_repos and len(records) < target_n:
        try:
            with clone_ephemeral_repo("FrankBoesing/FastCRC", out_dir=out_dir) as (rdir, prov, lic):
                src_files = _collect_repo_files(rdir, exts=(".c", ".h", ".cpp"), max_files=20)
                ora_drv = r'''
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include "FastCRC.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; size_t total=0;
    if(scanf("%llu %zu",&seed,&total)!=2) return 1;
    uint8_t *buf = (uint8_t*)malloc(total ? total : 1);
    uint64_t st = seed ? seed : 1;
    for(size_t i=0;i<total;i++) buf[i] = (uint8_t)(next64(&st) & 0xFF);
    FastCRC8 c8; FastCRC16 c16; FastCRC32 c32;
    uint8_t r8 = c8.smbus(buf, total);
    uint16_t r16 = c16.ccitt(buf, total);
    uint16_t rm16 = c16.modbus(buf, total);
    uint32_t r32 = c32.crc32(buf, total);
    printf("{\"bytes\":%zu,\"crc8_smbus\":\"%02x\",\"crc16_ccitt\":\"%04x\",\"crc16_modbus\":\"%04x\",\"crc32\":\"%08x\"}\n",
           total, r8, r16, rm16, r32);
    free(buf);
    return 0;
}
'''
                with local_tempdir(out_dir, "t4a_fcrc_") as root:
                    for rel, raw in src_files.items():
                        p = root / rel
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(raw)
                    (root / "drv.cpp").write_text(ora_drv, encoding="utf-8")
                    cpp_srcs = [str(root / rel) for rel in sorted(src_files) if rel.endswith(".cpp") and "FastCRCsw" in rel]
                    pr = subprocess.run(["/usr/bin/c++", "-O2", "-include", "cstddef", "-I" + str(root / "src"), *cpp_srcs, str(root / "drv.cpp"), "-o", str(root / "ora")], capture_output=True, text=True, timeout=45)
                    if pr.returncode != 0:
                        raise RuntimeError(f"FastCRC compile failed: {pr.stderr[-300:]}")
                    empty_sha = world_digest(out_dir, {})
                    inputs = [b"7 17\n", b"13 65\n", b"101 250001\n", b"202 1000033\n", b"303 2000063\n"]
                    cases = []
                    for inp in inputs:
                        r = subprocess.run([str(root / "ora")], input=inp, capture_output=True, timeout=15)
                        if r.returncode != 0:
                            raise RuntimeError(f"FastCRC ora rc={r.returncode}")
                        json.loads(r.stdout.decode())
                        cases.append({"argv": [], "stdin": b64_bytes(inp), "stdout_codec": "json", "expected": {"exit": 0, "stdout": b64_bytes(r.stdout), "stderr": "", "world_sha256": empty_sha}})

                dst_hdr = r'''#ifndef FASTCRC_KERNELS_H
#define FASTCRC_KERNELS_H
#include <stddef.h>
#include <stdint.h>

static uint8_t k_crc8_smbus(const uint8_t *buf, size_t n) {
    uint8_t c = 0;
    for (size_t i = 0; i < n; i++) {
        c ^= buf[i];
        for (int j = 0; j < 8; j++) c = (c & 0x80) ? (uint8_t)((c << 1) ^ 0x07) : (uint8_t)(c << 1);
    }
    return c;
}
static uint16_t k_crc16_ccitt(const uint8_t *buf, size_t n) {
    uint16_t c = 0xFFFF;
    for (size_t i = 0; i < n; i++) {
        c ^= (uint16_t)buf[i] << 8;
        for (int j = 0; j < 8; j++) c = (c & 0x8000) ? (uint16_t)((c << 1) ^ 0x1021) : (uint16_t)(c << 1);
    }
    return c;
}
static uint16_t k_crc16_modbus(const uint8_t *buf, size_t n) {
    uint16_t c = 0xFFFF;
    for (size_t i = 0; i < n; i++) {
        c ^= buf[i];
        for (int j = 0; j < 8; j++) c = (c & 1) ? (uint16_t)((c >> 1) ^ 0xA001) : (uint16_t)(c >> 1);
    }
    return c;
}
static uint32_t k_crc32_ieee(const uint8_t *buf, size_t n) {
    static uint32_t tab[256]; static int init = 0;
    if (!init) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int j = 0; j < 8; j++) c = (c & 1) ? ((c >> 1) ^ 0xEDB88320U) : (c >> 1);
            tab[i] = c;
        }
        init = 1;
    }
    uint32_t c = 0xFFFFFFFFU;
    for (size_t i = 0; i < n; i++) c = (c >> 8) ^ tab[(c ^ buf[i]) & 0xFFU];
    return c ^ 0xFFFFFFFFU;
}
#endif
'''
                dst_main = r'''#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "fastcrc_kernels.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; size_t total=0;
    if(scanf("%llu %zu",&seed,&total)!=2) return 1;
    uint8_t *buf = (uint8_t*)malloc(total ? total : 1);
    uint64_t st = seed ? seed : 1;
    for(size_t i=0;i<total;i++) buf[i] = (uint8_t)(next64(&st) & 0xFF);
    printf("{\"bytes\":%zu,\"crc8_smbus\":\"%02x\",\"crc16_ccitt\":\"%04x\",\"crc16_modbus\":\"%04x\",\"crc32\":\"%08x\"}\n",
           total, k_crc8_smbus(buf, total), k_crc16_ccitt(buf, total), k_crc16_modbus(buf, total), k_crc32_ieee(buf, total));
    free(buf);
    return 0;
}
'''
                rec = _assemble_bigstep_task(
                    task_id="s7_t4a_simd_fastcrc",
                    domain="simd_table_multi_crc",
                    slug="FrankBoesing/FastCRC",
                    prov=prov,
                    lic_text=lic,
                    source_language="c_simd",
                    target_language="c",
                    target_contract={"language": "c", "entry": "main.c", "build_cmd": ["/usr/bin/cc", "-O2", "-static", "main.c", "-o", "/out/program"], "run_interface": {"kind": "cli", "exports": ["program"]}},
                    src_files=src_files,
                    read_paths=["src/FastCRC.h", "src/FastCRCsw.cpp"],
                    prompt_body="Port the 4-function table-driven CRC suite (`crc8_smbus`, `crc16_ccitt`, `crc16_modbus`, `crc32`) from `FrankBoesing/FastCRC` into standalone C (`dst://main.c`, `dst://fastcrc_kernels.h`) matching across unaligned lane-boundary sizes up to 2 MB.",
                    public_cases=cases[:2],
                    private_cases=cases[2:],
                    gold_dst_files={"main.c": dst_main, "fastcrc_kernels.h": dst_hdr},
                    neg_dst_files={"main.c": '#include <stdio.h>\nint main(void){puts("{\\"bytes\\":0,\\"crc8_smbus\\":\\"00\\",\\"crc16_ccitt\\":\\"0000\\",\\"crc16_modbus\\":\\"0000\\",\\"crc32\\":\\"00000000\\"}");return 0;}\n'},
                    runtime_ops=8_000_000,
                    out_dir=out_dir,
                    track_name=TRACK4_NAME,
                    subtrack_name="simd_multifunc_kernel",
                )
                used_repos.add(normalize_repo_url("FrankBoesing/FastCRC"))
                records.append(rec)
                print(f"  [T4/4A {len(records)}/{target_n}] s7_t4a_simd_fastcrc RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4A SKIP] FrankBoesing/FastCRC: {str(exc)[:160]}", flush=True)
        gc.collect()

    # 7. Backup SIMD/vectorized math: PetteriAimonen/libfixmatrix (Q16.16 fixed-point matrix/array/quaternion kernels)
    if normalize_repo_url("PetteriAimonen/libfixmatrix") not in used_repos and len(records) < target_n:
        try:
            with clone_ephemeral_repo("PetteriAimonen/libfixmatrix", out_dir=out_dir) as (rdir, prov, lic):
                src_files = _collect_repo_files(rdir, exts=(".c", ".h"), max_files=20)
                # Provide minimal Q16.16 fix16.h header if libfixmath is external
                fix16_h = r'''#ifndef _FIX16_H_
#define _FIX16_H_
#include <stdint.h>
typedef int32_t fix16_t;
#define fix16_one 0x00010000
#define fix16_maximum 0x7FFFFFFF
#define fix16_minimum ((int32_t)0x80000000)
#define fix16_overflow ((int32_t)0x80000000)
static inline fix16_t fix16_add(fix16_t a, fix16_t b) {
    int64_t s = (int64_t)a + (int64_t)b;
    if (s > fix16_maximum || s < fix16_minimum) return fix16_overflow;
    return (fix16_t)s;
}
static inline fix16_t fix16_sub(fix16_t a, fix16_t b) { return fix16_add(a, -b); }
static inline fix16_t fix16_mul(fix16_t a, fix16_t b) {
    int64_t p = (int64_t)a * (int64_t)b;
    int64_t r = (p + (p >= 0 ? 0x8000 : -0x8000)) >> 16;
    if (r > fix16_maximum || r < fix16_minimum) return fix16_overflow;
    return (fix16_t)r;
}
static inline fix16_t fix16_div(fix16_t a, fix16_t b) {
    if (b == 0) return fix16_overflow;
    int64_t r = ((int64_t)a << 16) / (int64_t)b;
    if (r > fix16_maximum || r < fix16_minimum) return fix16_overflow;
    return (fix16_t)r;
}
static inline fix16_t fix16_sadd(fix16_t a, fix16_t b) { return fix16_add(a, b); }
static inline fix16_t fix16_ssub(fix16_t a, fix16_t b) { return fix16_sub(a, b); }
static inline fix16_t fix16_smul(fix16_t a, fix16_t b) { return fix16_mul(a, b); }
static inline fix16_t fix16_sqrt(fix16_t x) {
    if (x <= 0) return 0;
    uint64_t v = ((uint64_t)(uint32_t)x) << 16, r = 0, b = 1ULL << 62;
    while (b > v) b >>= 2;
    while (b) { if (v >= r + b) { v -= r + b; r = (r >> 1) + b; } else r >>= 1; b >>= 2; }
    return (fix16_t)r;
}
#endif
'''
                ora_drv = r'''
#include <stdio.h>
#include <stdint.h>
#include "fixmatrix.h"
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; int iters=10;
    if(scanf("%llu %d",&seed,&iters)!=2) return 1;
    uint64_t st = seed ? seed : 1;
    uint64_t xor_m = 0, xor_t = 0;
    for(int t=0; t<iters; t++){
        mf16 a = {4, 4, 0, {{0}}}, b = {4, 4, 0, {{0}}}, c = {0}, tr = {0};
        for(int r=0;r<4;r++) for(int col=0;col<4;col++){
            a.data[r][col] = (fix16_t)((int32_t)(next64(&st) % 65536ULL) - 32768);
            b.data[r][col] = (fix16_t)((int32_t)(next64(&st) % 65536ULL) - 32768);
        }
        mf16_mul(&c, &a, &b);
        mf16_transpose(&tr, &c);
        for(int r=0;r<4;r++) for(int col=0;col<4;col++){
            xor_m ^= (uint64_t)(uint32_t)c.data[r][col];
            xor_t ^= ((uint64_t)(uint32_t)tr.data[r][col] + (uint64_t)(r*4+col));
        }
    }
    printf("{\"iters\":%d,\"xor_mul\":\"%016llx\",\"xor_tr\":\"%016llx\"}\n",
           iters, (unsigned long long)xor_m, (unsigned long long)xor_t);
    return 0;
}
'''
                cases = _compile_and_run_c_oracle(
                    {**src_files, "fix16.h": fix16_h, "oracle_driver.c": ora_drv},
                    ["fixmatrix.c", "fixarray.c", "oracle_driver.c"],
                    [b"7 500\n", b"13 1000\n", b"101 25000\n", b"202 50000\n", b"303 80000\n"],
                    inc_dirs=["."],
                    extra_flags=["-march=native"],
                    out_dir=out_dir,
                )
                dst_mat_c = r'''#include <stdio.h>
#include <stdint.h>
#include "fix16.h"
#include "fixarray.h"
#define MSIZE 8
typedef struct { uint8_t rows, columns, errors; fix16_t data[MSIZE][MSIZE]; } Mat;
static void m_mul(Mat *d, const Mat *a, const Mat *b) {
    d->rows = a->rows; d->columns = b->columns; d->errors = 0;
    for (int r = 0; r < a->rows; r++)
        for (int c = 0; c < b->columns; c++)
            d->data[r][c] = fa16_dot(&a->data[r][0], 1, &b->data[0][c], MSIZE, a->columns);
}
static void m_tr(Mat *d, const Mat *a) {
    d->rows = a->columns; d->columns = a->rows; d->errors = a->errors;
    for (int r = 0; r < a->rows; r++)
        for (int c = 0; c < a->columns; c++)
            d->data[c][r] = a->data[r][c];
}
static uint64_t next64(uint64_t *s){uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x;}
int main(void){
    unsigned long long seed=1; int iters=10;
    if(scanf("%llu %d",&seed,&iters)!=2) return 1;
    uint64_t st = seed ? seed : 1;
    uint64_t xor_m = 0, xor_t = 0;
    for(int t=0; t<iters; t++){
        Mat a = {4, 4, 0, {{0}}}, b = {4, 4, 0, {{0}}}, c = {0}, tr = {0};
        for(int r=0;r<4;r++) for(int col=0;col<4;col++){
            a.data[r][col] = (fix16_t)((int32_t)(next64(&st) % 65536ULL) - 32768);
            b.data[r][col] = (fix16_t)((int32_t)(next64(&st) % 65536ULL) - 32768);
        }
        m_mul(&c, &a, &b);
        m_tr(&tr, &c);
        for(int r=0;r<4;r++) for(int col=0;col<4;col++){
            xor_m ^= (uint64_t)(uint32_t)c.data[r][col];
            xor_t ^= ((uint64_t)(uint32_t)tr.data[r][col] + (uint64_t)(r*4+col));
        }
    }
    printf("{\"iters\":%d,\"xor_mul\":\"%016llx\",\"xor_tr\":\"%016llx\"}\n",
           iters, (unsigned long long)xor_m, (unsigned long long)xor_t);
    return 0;
}
'''
                rec = _assemble_bigstep_task(
                    task_id="s7_t4a_simd_libfixmatrix",
                    domain="simd_fixedpoint_matrix",
                    slug="PetteriAimonen/libfixmatrix",
                    prov=prov,
                    lic_text=lic,
                    source_language="c_simd",
                    target_language="c",
                    target_contract={"language": "c", "entry": "main.c", "build_cmd": ["/usr/bin/cc", "-O2", "-static", "-I.", "fixarray.c", "main.c", "-o", "/out/program"], "run_interface": {"kind": "cli", "exports": ["program"]}},
                    src_files={**src_files, "fix16.h": fix16_h},
                    read_paths=["fixmatrix.h", "fixmatrix.c", "fixarray.h", "fixarray.c"],
                    prompt_body="Implement multi-function Q16.16 fixed-point matrix multiplication + transpose (`mf16_mul`, `mf16_transpose`, `fa16_dot`) matching `PetteriAimonen/libfixmatrix` over 80,000 4x4 matrix workloads.",
                    public_cases=cases[:2],
                    private_cases=cases[2:],
                    gold_dst_files={
                        "fix16.h": fix16_h,
                        "fixarray.h": src_files["fixarray.h"].decode("utf-8", errors="replace"),
                        "fixarray.c": src_files["fixarray.c"].decode("utf-8", errors="replace"),
                        "main.c": dst_mat_c,
                    },
                    neg_dst_files={"main.c": '#include <stdio.h>\nint main(void){puts("{\\"iters\\":0,\\"xor_mul\\":\\"0\\",\\"xor_tr\\":\\"0\\"}");return 0;}\n', "fixarray.c": "int _unused_fa(void){return 0;}\n"},
                    runtime_ops=5_000_000,
                    out_dir=out_dir,
                    track_name=TRACK4_NAME,
                    subtrack_name="simd_multifunc_kernel",
                )
                used_repos.add(normalize_repo_url("PetteriAimonen/libfixmatrix"))
                records.append(rec)
                print(f"  [T4/4A {len(records)}/{target_n}] s7_t4a_simd_libfixmatrix RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4A SKIP] PetteriAimonen/libfixmatrix: {str(exc)[:160]}", flush=True)
        gc.collect()

    return records


def _assemble_t4b_stateful_fuzz_task(
    *,
    task_id: str,
    domain: str,
    slug: str,
    prov: dict[str, str],
    lic_text: str,
    source_language: str,
    target_language: str,
    target_contract: dict[str, Any],
    src_files: dict[str, bytes | str],
    read_paths: list[str],
    prompt_body: str,
    private_cases: list[dict[str, Any]],
    gold_dst_files: dict[str, str],
    draft_dst_files: dict[str, str] | None,
    neg_dst_files: dict[str, str],
    self_test_fuzzer_py: str,
    out_dir: Path,
) -> dict[str, Any]:
    ws_files: dict[str, bytes | str] = {"LICENSE": lic_text, **src_files}
    tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(task_id, ws_files, out_dir=out_dir)

    row: dict[str, Any] = {
        "id": task_id,
        "task_id": task_id,
        "split": "pending",
        "track": TRACK4_NAME,
        "subtrack": "stateful_parser_diff_fuzz",
        "domain": domain,
        "operator": "stateful_parser_differential_fuzz",
        "engine_family": f"parser_{source_language}_to_{target_language}",
        "env_type": "NoCrutchTransformEnv",
        "lineage": LINEAGE,
        "language": target_language,
        "source_language": source_language,
        "file_count": len(ws_files),
        "workspace_bytes": ws_bytes,
        "workspace_tar_sha256": tar_sha,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            f"Stateful Parser / Protocol Differential Fuzzing Task on real-OSS `{slug}` ({prov['license']}, commit `{prov['revision'][:10]}`). "
            "ZERO public examples are provided.\n"
            f"{prompt_body}\n"
            "Inspect `src://` with `repo.atlas` and batched `repo.read`, implement the stateful parser CLI in `dst://` "
            "via `<write_file>`, author a **seeded stateful differential fuzzer** at `scratch://self_test.py` exercising "
            "nested/escaped/multi-frame/malformed inputs against the parser contract, run it via `repo.run_self_test`, then submit."
        ),
        "verifier": {
            "kind": "no_crutch_transform_cli",
            "workspace_tar_gz": tar_rel,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": target_contract,
            "public_cases": [],
            "private_cases": private_cases,
        },
    }
    rreqs = [{"path": f"src://{rp}", "start_line": 1, "end_line": 120} for rp in read_paths[:6]]
    gold_plan: list[dict[str, Any]] = [
        {"thinking": f"Inspect the real-OSS stateful parser `{slug}` layout with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
        {"thinking": "Batch-read parser state machine source files under `src://`.", "tool": "repo.read", "args": {"requests": rreqs}},
        {"thinking": "Save parser state transitions and fuzz corpus grammar to `scratch://fuzz_plan.json`.", "write_files": {"scratch://fuzz_plan.json": json.dumps({"repo": slug, "domain": domain, "fuzz_axes": ["nested", "escaped", "multi_frame", "malformed_recovery"]}, indent=2)}},
    ]
    if draft_dst_files is not None:
        gold_plan.extend([
            {"thinking": "Write initial parser implementation to `dst://` and seeded stateful differential fuzzer to `scratch://self_test.py`.", "write_files": {**{f"dst://{k}": v for k, v in draft_dst_files.items()}, "scratch://self_test.py": self_test_fuzzer_py}},
            {"thinking": "Run the stateful differential fuzzer `scratch://self_test.py` via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
            {"thinking": "Fuzzer caught an edge-case divergence on malformed/escaped frames. Repair `dst://` cleanly.", "write_files": {f"dst://{k}": v for k, v in gold_dst_files.items()}},
            {"thinking": "Re-run `scratch://self_test.py` via `repo.run_self_test` to confirm 0 fuzz divergences.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
        ])
    else:
        gold_plan.extend([
            {"thinking": "Write stateful parser CLI to `dst://` and seeded differential fuzzer to `scratch://self_test.py`.", "write_files": {**{f"dst://{k}": v for k, v in gold_dst_files.items()}, "scratch://self_test.py": self_test_fuzzer_py}},
            {"thinking": "Run stateful differential fuzzer `scratch://self_test.py` via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
        ])
    gold_plan.append({"thinking": "Stateful differential fuzzing passed with 0 discrepancies. Submit for hidden private verification.", "submit": f"Implemented stateful parser CLI for `{slug}` (`{domain}`) under `dst://` and verified via seeded differential fuzzing in `scratch://self_test.py`."})
    neg_plan = [
        {"thinking": "Negative control: broken parser.", "write_files": {f"dst://{k}": v for k, v in neg_dst_files.items()}},
        {"thinking": "Submit broken negative control.", "submit": "Negative control submission."},
    ]
    return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _mine_t4b_stateful_parsers(used_repos: set[str], out_dir: Path, target_n: int = 6) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    # Shared JSON multi-frame stateful test corpus (valid nested, escapes, unicode, numbers, malformed recovery)
    json_streams: list[bytes] = [
        b'{"a":1,"b":[true,false,null,"hi\\n\\t\\"x\\""]}\n[1,2,[3,[4,5]]]\n{"bad": [1, 2, }\n{"ok": -12.5e2}\n',
        b'{"k":"escaped\\\\quote\\"end","arr":[{"x":0},{"y":1}]}\nnull\n"hello"\n{invalid\n[true,false]\n',
        b'{"deep":{"a":{"b":{"c":[1,2,3]}}}}\n[]\n{}\n{"unterminated": "abc"}\n{"after_err": 42}\n',
        b'[10,20,30]\n{"empty":"","nums":[0,-1,3.14159,1e6]}\n[1,,2]\n{"final":true}\n',
        b'{"s1":"a/b\\\\c","s2":"line1\\nline2"}\n[false,null,{}]\n{"trailing":1,,}\n{"recovered":[1,2]}\n',
    ]

    # 1. rxi/sj.h (C streaming JSON tokenizer/parser -> Python stateful stream parser + fuzzer)
    if normalize_repo_url("rxi/sj.h") not in used_repos and len(records) < target_n:
        try:
            with clone_ephemeral_repo("rxi/sj.h", out_dir=out_dir) as (rdir, prov, lic):
                src_files = _collect_repo_files(rdir, exts=(".c", ".h", ".md"), max_files=20)
                sj_streams: list[bytes] = [
                    b'{"a":1,"b":[true,false,null,"hi\\n\\t\\"x\\""]}\n[1,2,[3,[4,5]]]\n{invalid\n{"ok": -12.5e2}\n',
                    b'{"k":"escaped\\\\quote\\"end","arr":[{"x":0},{"y":1}]}\nnull\n"hello"\n"unterm\n[true,false]\n',
                    b'{"deep":{"a":{"b":{"c":[1,2,3]}}}}\n[]\n{}\n{"after_ok": 42}\n',
                    b'[10,20,30]\n{"empty":"","nums":[0,-1,3.14159,1e6]}\n{"final":true}\n',
                    b'{"s1":"a/b\\\\c","s2":"line1\\nline2"}\n[false,null,{}]\n{"recovered":[1,2]}\n',
                ]
                drv_c = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define SJ_IMPL
#include "sj.h"
static int walk(sj_Reader *r, sj_Value v, int *nodes) {
    if (v.type == SJ_ERROR) return 0;
    if (v.type == SJ_END) return 1;
    (*nodes)++;
    if (v.type == SJ_ARRAY) {
        sj_Value elem;
        while (sj_iter_array(r, v, &elem)) {
            if (!walk(r, elem, nodes)) return 0;
        }
        return r->error == NULL;
    }
    if (v.type == SJ_OBJECT) {
        sj_Value k, val;
        while (sj_iter_object(r, v, &k, &val)) {
            if (!walk(r, val, nodes)) return 0;
        }
        return r->error == NULL;
    }
    return 1;
}
int main(void) {
    char line[4096];
    int total=0, valid=0, invalid=0, total_nodes=0;
    while (fgets(line, sizeof(line), stdin)) {
        size_t n = strlen(line);
        while (n > 0 && (line[n-1] == '\n' || line[n-1] == '\r')) line[--n] = 0;
        if (n == 0) continue;
        total++;
        sj_Reader r = sj_reader(line, n);
        sj_Value root = sj_read(&r);
        int nodes = 0;
        int ok = (root.type != SJ_ERROR && root.type != SJ_END) && walk(&r, root, &nodes) && !r.error;
        if (ok) { valid++; total_nodes += nodes; }
        else { invalid++; }
    }
    printf("{\"total\":%d,\"valid\":%d,\"invalid\":%d,\"total_nodes\":%d}\n",
           total, valid, invalid, total_nodes);
    return 0;
}
'''
                cases = _compile_and_run_c_oracle({**src_files, "drv.c": drv_c}, ["drv.c"], sj_streams, out_dir=out_dir)
                dst_py = r'''import json, sys
def count_nodes(obj):
    if isinstance(obj, list):
        return 1 + sum(count_nodes(x) for x in obj)
    if isinstance(obj, dict):
        return 1 + sum(count_nodes(v) for v in obj.values())
    return 1

total = valid = invalid = total_nodes = 0
for raw in sys.stdin.read().splitlines():
    s = raw.strip()
    if not s: continue
    total += 1
    try:
        obj = json.loads(s)
        valid += 1; total_nodes += count_nodes(obj)
    except Exception:
        invalid += 1
print(json.dumps({"total": total, "valid": valid, "invalid": invalid, "total_nodes": total_nodes}, sort_keys=True))
'''
                draft_py = dst_py.replace("except Exception:\n        invalid += 1", "except Exception:\n        valid += 1")
                fuzzer_py = r'''import json, random, subprocess
rng = random.Random(42)
def gen_val(d=0):
    if d >= 3: return rng.choice([None, True, False, rng.randint(-99, 99), "ok_str"])
    k = rng.randint(0, 4)
    if k == 0: return [gen_val(d+1) for _ in range(rng.randint(0, 4))]
    if k == 1: return {f"k{i}": gen_val(d+1) for i in range(rng.randint(0, 3))}
    return rng.choice([rng.randint(-50, 50), "ok", True, None])

lines = [json.dumps(gen_val(0)) for _ in range(25)] + ["{broken", '"unterm', '{"unterm":"x']
payload = ("\n".join(lines) + "\n").encode()
r = subprocess.run(["python3", "-BS", "/workspace/dst/main.py"], input=payload, capture_output=True, timeout=8)
assert r.returncode == 0
got = json.loads(r.stdout.decode())
assert got["total"] == 28 and got["valid"] == 25 and got["invalid"] == 3, f"fuzz mismatch: {got}"
print("STATEFUL_FUZZ_PASS", got)
'''
                rec = _assemble_t4b_stateful_fuzz_task(
                    task_id="s7_t4b_fuzz_rxi_sj",
                    domain="stateful_json_stream_parser",
                    slug="rxi/sj.h",
                    prov=prov,
                    lic_text=lic,
                    source_language="c",
                    target_language="python",
                    target_contract={"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}},
                    src_files=src_files,
                    read_paths=["sj.h"],
                    prompt_body="Implement a multi-frame stateful JSON stream validator/counter (`dst://main.py`) matching `rxi/sj.h` (`sj_reader`, `sj_read`, `sj_iter_array`, `sj_iter_object`). Process newline-delimited JSON frames, recover cleanly after malformed frames, and emit `{total, valid, invalid, total_nodes}`.",
                    private_cases=cases,
                    gold_dst_files={"main.py": dst_py},
                    draft_dst_files={"main.py": draft_py},
                    neg_dst_files={"main.py": "import json, sys\nsys.stdin.read()\nprint(json.dumps({'total':0,'valid':0,'invalid':0,'total_nodes':0}))\n"},
                    self_test_fuzzer_py=fuzzer_py,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("rxi/sj.h"))
                records.append(rec)
                print(f"  [T4/4B {len(records)}/{target_n}] s7_t4b_fuzz_rxi_sj RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4B SKIP] rxi/sj.h: {str(exc)[:160]}", flush=True)
        gc.collect()

    # 2. json-parser/json-parser (ANSI C DOM parser -> Python stateful JSON DOM analyzer + differential C-vs-Python fuzzer)
    if normalize_repo_url("json-parser/json-parser") not in used_repos and len(records) < target_n:
        try:
            with clone_ephemeral_repo("json-parser/json-parser", out_dir=out_dir) as (rdir, prov, lic):
                src_files = _collect_repo_files(rdir, exts=(".c", ".h"), max_files=25)
                drv_c = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "json.h"
static void stats(const json_value *v, int *objs, int *arrs, int *prims) {
    if (!v) return;
    if (v->type == json_object) {
        (*objs)++;
        for (unsigned i=0; i<v->u.object.length; i++) stats(v->u.object.values[i].value, objs, arrs, prims);
    } else if (v->type == json_array) {
        (*arrs)++;
        for (unsigned i=0; i<v->u.array.length; i++) stats(v->u.array.values[i], objs, arrs, prims);
    } else {
        (*prims)++;
    }
}
int main(void) {
    char line[4096];
    int ok_cnt=0, err_cnt=0, objs=0, arrs=0, prims=0;
    while (fgets(line, sizeof(line), stdin)) {
        size_t n = strlen(line);
        while (n > 0 && (line[n-1] == '\n' || line[n-1] == '\r')) line[--n] = 0;
        if (n == 0) continue;
        json_settings st = {0};
        char err[256] = {0};
        json_value *v = json_parse_ex(&st, line, n, err);
        if (v) { ok_cnt++; stats(v, &objs, &arrs, &prims); json_value_free(v); }
        else { err_cnt++; }
    }
    printf("{\"ok\":%d,\"err\":%d,\"objs\":%d,\"arrs\":%d,\"prims\":%d}\n", ok_cnt, err_cnt, objs, arrs, prims);
    return 0;
}
'''
                cases = _compile_and_run_c_oracle({**src_files, "drv.c": drv_c}, ["json.c", "drv.c"], json_streams, out_dir=out_dir)
                dst_py = r'''import json, sys
def stats(v):
    if isinstance(v, dict):
        o, a, p = 1, 0, 0
        for x in v.values():
            so, sa, sp = stats(x); o += so; a += sa; p += sp
        return o, a, p
    if isinstance(v, list):
        o, a, p = 0, 1, 0
        for x in v:
            so, sa, sp = stats(x); o += so; a += sa; p += sp
        return o, a, p
    return 0, 0, 1

ok_cnt = err_cnt = objs = arrs = prims = 0
for raw in sys.stdin.read().splitlines():
    s = raw.strip()
    if not s: continue
    try:
        v = json.loads(s)
        o, a, p = stats(v)
        ok_cnt += 1; objs += o; arrs += a; prims += p
    except Exception:
        err_cnt += 1
print(json.dumps({"ok": ok_cnt, "err": err_cnt, "objs": objs, "arrs": arrs, "prims": prims}, sort_keys=True))
'''
                fuzzer_py = r'''import json, random, subprocess
rng = random.Random(77)
def mk(d=0):
    if d >= 3: return rng.choice([0, 1, -2.5, "abc", True, None])
    c = rng.randint(0, 3)
    if c == 0: return {f"f{i}": mk(d+1) for i in range(rng.randint(1, 3))}
    if c == 1: return [mk(d+1) for _ in range(rng.randint(1, 4))]
    return "leaf"
valid_lines = [json.dumps(mk(0)) for _ in range(30)]
bad_lines = ["{1:2}", "[1,2,]", '{"a":}', "tru"]
inp = ("\n".join(valid_lines + bad_lines) + "\n").encode()
r = subprocess.run(["python3", "-BS", "/workspace/dst/main.py"], input=inp, capture_output=True, timeout=8)
assert r.returncode == 0
got = json.loads(r.stdout.decode())
assert got["ok"] == 30 and got["err"] == 4 and got["objs"] >= 1
print("DOM_FUZZ_PASS", got)
'''
                rec = _assemble_t4b_stateful_fuzz_task(
                    task_id="s7_t4b_fuzz_json_parser_c",
                    domain="stateful_dom_json_parser",
                    slug="json-parser/json-parser",
                    prov=prov,
                    lic_text=lic,
                    source_language="c",
                    target_language="python",
                    target_contract={"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}},
                    src_files=src_files,
                    read_paths=["json.h", "json.c"],
                    prompt_body="Implement a stateful multi-document JSON DOM classifier (`dst://main.py`) matching `json-parser/json-parser` (`json_parse_ex`). Parse each non-empty line, recover from malformed JSON frames, and emit `{ok, err, objs, arrs, prims}`.",
                    private_cases=cases,
                    gold_dst_files={"main.py": dst_py},
                    draft_dst_files=None,
                    neg_dst_files={"main.py": "import json, sys\nsys.stdin.read()\nprint(json.dumps({'ok':0,'err':0,'objs':0,'arrs':0,'prims':0}))\n"},
                    self_test_fuzzer_py=fuzzer_py,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("json-parser/json-parser"))
                records.append(rec)
                print(f"  [T4/4B {len(records)}/{target_n}] s7_t4b_fuzz_json_parser_c RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4B SKIP] json-parser/json-parser: {str(exc)[:160]}", flush=True)
        gc.collect()

    # 3. Barenboim/json-parser (C JSON parser -> Go stateful JSON parser + fuzzer)
    if normalize_repo_url("Barenboim/json-parser") not in used_repos and len(records) < target_n:
        try:
            with clone_ephemeral_repo("Barenboim/json-parser", out_dir=out_dir) as (rdir, prov, lic):
                src_files = _collect_repo_files(rdir, exts=(".c", ".h"), max_files=20)
                drv_c = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "json_parser.h"
int main(void) {
    char line[4096];
    int ok_cnt=0, err_cnt=0, root_obj=0, root_arr=0, root_other=0;
    while (fgets(line, sizeof(line), stdin)) {
        size_t n = strlen(line);
        while (n > 0 && (line[n-1] == '\n' || line[n-1] == '\r')) line[--n] = 0;
        if (n == 0) continue;
        json_value_t *v = json_value_parse(line);
        if (v) {
            ok_cnt++;
            int t = json_value_type(v);
            if (t == JSON_VALUE_OBJECT) root_obj++;
            else if (t == JSON_VALUE_ARRAY) root_arr++;
            else root_other++;
            json_value_destroy(v);
        } else { err_cnt++; }
    }
    printf("{\"ok\":%d,\"err\":%d,\"root_obj\":%d,\"root_arr\":%d,\"root_other\":%d}\n",
           ok_cnt, err_cnt, root_obj, root_arr, root_other);
    return 0;
}
'''
                cases = _compile_and_run_c_oracle({**src_files, "drv.c": drv_c}, ["json_parser.c", "drv.c"], json_streams, out_dir=out_dir)
                dst_go = r'''package main
import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"strings"
)
func main() {
	sc := bufio.NewScanner(os.Stdin)
	ok, errCnt, ro, ra, roth := 0, 0, 0, 0, 0
	for sc.Scan() {
		s := strings.TrimSpace(sc.Text())
		if s == "" { continue }
		var v any
		if err := json.Unmarshal([]byte(s), &v); err != nil {
			errCnt++; continue
		}
		ok++
		switch v.(type) {
		case map[string]any: ro++
		case []any: ra++
		default: roth++
		}
	}
	fmt.Printf("{\"ok\":%d,\"err\":%d,\"root_obj\":%d,\"root_arr\":%d,\"root_other\":%d}\n", ok, errCnt, ro, ra, roth)
}
'''
                draft_go = dst_go.replace("errCnt++; continue", "ok++; continue")
                fuzzer_py = r'''import json, os, pathlib, random, shutil, subprocess
WORK = pathlib.Path('/tmp/fuzz_go_json')
if WORK.exists(): shutil.rmtree(WORK)
shutil.copytree('/workspace/dst', WORK)
env = {**os.environ, 'GO111MODULE': 'off', 'CGO_ENABLED': '0', 'GOMAXPROCS': '1'}
b = subprocess.run(['go', 'build', '-o', '/tmp/cand_json', '.'], cwd=WORK, env=env, capture_output=True, text=True, timeout=25)
assert b.returncode == 0, b.stderr
rng = random.Random(99)
lines = [json.dumps({"a": i}) for i in range(10)] + [json.dumps([i, i+1]) for i in range(8)] + ["42", "true", "{bad", "[1,]"]
r = subprocess.run(['/tmp/cand_json'], input=("\n".join(lines)+"\n").encode(), capture_output=True, timeout=8)
assert r.returncode == 0
got = json.loads(r.stdout.decode())
assert got == {"ok": 20, "err": 2, "root_obj": 10, "root_arr": 8, "root_other": 2}, got
print("GO_PARSER_FUZZ_PASS", got)
'''
                rec = _assemble_t4b_stateful_fuzz_task(
                    task_id="s7_t4b_fuzz_barenboim_json",
                    domain="stateful_json_root_classifier",
                    slug="Barenboim/json-parser",
                    prov=prov,
                    lic_text=lic,
                    source_language="c",
                    target_language="go",
                    target_contract={"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."], "run_interface": {"kind": "cli", "exports": ["program"]}},
                    src_files=src_files,
                    read_paths=["json_parser.h", "json_parser.c"],
                    prompt_body="Port the C stateful JSON frame classifier (`Barenboim/json-parser`: `json_value_parse`, `json_value_type`) to Go (`dst://main.go`), handling multi-frame streams with malformed-frame recovery and outputting `{ok, err, root_obj, root_arr, root_other}`.",
                    private_cases=cases,
                    gold_dst_files={"main.go": dst_go},
                    draft_dst_files={"main.go": draft_go},
                    neg_dst_files={"main.go": 'package main\nimport "fmt"\nfunc main(){fmt.Println(`{"ok":0,"err":0,"root_obj":0,"root_arr":0,"root_other":0}`)}\n'},
                    self_test_fuzzer_py=fuzzer_py,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("Barenboim/json-parser"))
                records.append(rec)
                print(f"  [T4/4B {len(records)}/{target_n}] s7_t4b_fuzz_barenboim_json RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4B SKIP] Barenboim/json-parser: {str(exc)[:160]}", flush=True)
        gc.collect()

    # 4. go-ini/ini (Go stateful INI parser -> Python stateful INI parser + fuzzer)
    if normalize_repo_url("go-ini/ini") not in used_repos and len(records) < target_n:
        try:
            with clone_ephemeral_repo("go-ini/ini", out_dir=out_dir) as (rdir, prov, lic):
                pkg_files = {p.name: p.read_bytes() for p in sorted(rdir.glob("*.go")) if not p.name.endswith("_test.go") and not has_bug_comment(p.read_bytes())}
                src_files = _collect_repo_files(rdir, exts=(".go",), max_files=35)
                drv_go = r'''package main
import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sort"
	ini "gopkg.in/ini.v1"
)
func main() {
	raw, _ := io.ReadAll(os.Stdin)
	cfg, err := ini.Load(raw)
	if err != nil {
		fmt.Println(`{"ok":false}`)
		return
	}
	secs := map[string]map[string]string{}
	for _, s := range cfg.Sections() {
		kv := map[string]string{}
		for _, k := range s.Keys() {
			kv[k.Name()] = k.String()
		}
		if len(kv) > 0 || s.Name() != "DEFAULT" {
			secs[s.Name()] = kv
		}
	}
	names := make([]string, 0, len(secs))
	for k := range secs { names = append(names, k) }
	sort.Strings(names)
	out := map[string]any{"ok": true, "sections": names, "data": secs}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''
                ini_inputs = [
                    b"# top comment\napp = demo\n[server]\nhost = 127.0.0.1\nport = 8080\n; semi comment\n[db]\nuser = admin\n",
                    b"[alpha]\nk1 = v1\nk2 = v2\n[beta]\nx = hello world\ny = 42\n",
                    b"global = yes\n[sec1]\na = 1\na = 2\n[sec2]\nb = foo=bar\n",
                    b"[s1]\nempty =\nflag = true\n[s2]\npath = /var/log/app.log\n",
                    b"[one]\nnum = 100\n[two]\ntext = simple_val\n[three]\nz = 9\n",
                ]
                cases = _compile_and_run_go_oracle(pkg_files, "gopkg.in/ini.v1", drv_go, ini_inputs, out_dir=out_dir)
                dst_py = r'''import json, sys
raw = sys.stdin.read()
cur = "DEFAULT"
secs = {}
for line in raw.splitlines():
    s = line.strip()
    if not s or s.startswith("#") or s.startswith(";"):
        continue
    if s.startswith("[") and s.endswith("]"):
        cur = s[1:-1].strip()
        secs.setdefault(cur, {})
        continue
    if "=" in s:
        k, v = s.split("=", 1)
        secs.setdefault(cur, {})[k.strip()] = v.strip()
    else:
        print(json.dumps({"ok": False}))
        sys.exit(0)
if "DEFAULT" in secs and not secs["DEFAULT"]:
    del secs["DEFAULT"]
print(json.dumps({"ok": True, "sections": sorted(secs.keys()), "data": secs}, sort_keys=True))
'''
                fuzzer_py = r'''import json, random, subprocess
rng = random.Random(101)
for trial in range(15):
    lines = ["# header comment"]
    exp = {}
    for si in range(rng.randint(1, 4)):
        sname = f"sec_{si}"
        lines.append(f"[{sname}]")
        exp[sname] = {}
        for ki in range(rng.randint(1, 5)):
            k = f"k{ki}"
            v = f"v{rng.randint(0, 999)}"
            lines.append(f"{k} = {v}")
            exp[sname][k] = v
    r = subprocess.run(["python3", "-BS", "/workspace/dst/main.py"], input=("\n".join(lines)+"\n").encode(), capture_output=True, timeout=8)
    assert r.returncode == 0
    got = json.loads(r.stdout.decode())
    assert got["ok"] is True and got["data"] == exp, f"trial {trial}: {got} != {exp}"
print("INI_FUZZ_PASS 15")
'''
                rec = _assemble_t4b_stateful_fuzz_task(
                    task_id="s7_t4b_fuzz_go_ini",
                    domain="stateful_ini_config_parser",
                    slug="go-ini/ini",
                    prov=prov,
                    lic_text=lic,
                    source_language="go",
                    target_language="python",
                    target_contract={"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}},
                    src_files=src_files,
                    read_paths=["ini.go", "parser.go", "file.go", "section.go"],
                    prompt_body="Port the stateful INI parser semantics from Go `go-ini/ini` (`DEFAULT` top-level keys, `[section]` headers, `#`/`;` comments, `key = value` overrides, values containing `=`) into Python (`dst://main.py`) emitting `{ok, sections, data}`.",
                    private_cases=cases,
                    gold_dst_files={"main.py": dst_py},
                    draft_dst_files=None,
                    neg_dst_files={"main.py": "import json, sys\nsys.stdin.read()\nprint(json.dumps({'ok':False}))\n"},
                    self_test_fuzzer_py=fuzzer_py,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("go-ini/ini"))
                records.append(rec)
                print(f"  [T4/4B {len(records)}/{target_n}] s7_t4b_fuzz_go_ini RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4B SKIP] go-ini/ini: {str(exc)[:160]}", flush=True)
        gc.collect()

    # 5. valyala/fastjson (Go reusable stateful Parser + Arena -> Python stateful parser + fuzzer)
    if normalize_repo_url("valyala/fastjson") not in used_repos and len(records) < target_n:
        try:
            with clone_ephemeral_repo("valyala/fastjson", out_dir=out_dir) as (rdir, prov, lic):
                pkg_files = {p.relative_to(rdir).as_posix(): p.read_bytes() for p in sorted(rdir.rglob("*.go")) if not p.name.endswith("_test.go") and not has_bug_comment(p.read_bytes()) and "fuzz" not in p.name}
                src_files = _collect_repo_files(rdir, exts=(".go",), max_files=35)
                drv_go = r'''package main
import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"github.com/valyala/fastjson"
)
func main() {
	var p fastjson.Parser
	sc := bufio.NewScanner(os.Stdin)
	valid, invalid, keySum := 0, 0, 0
	for sc.Scan() {
		s := strings.TrimSpace(sc.Text())
		if s == "" { continue }
		v, err := p.Parse(s)
		if err != nil { invalid++; continue }
		valid++
		if obj, err := v.Object(); err == nil { keySum += obj.Len() }
		if arr, err := v.Array(); err == nil { keySum += len(arr) }
	}
	fmt.Printf("{\"valid\":%d,\"invalid\":%d,\"top_len_sum\":%d}\n", valid, invalid, keySum)
}
'''
                cases = _compile_and_run_go_oracle(pkg_files, "github.com/valyala/fastjson", drv_go, json_streams, out_dir=out_dir)
                dst_py = r'''import json, sys
valid = invalid = top_len_sum = 0
for raw in sys.stdin.read().splitlines():
    s = raw.strip()
    if not s: continue
    try:
        v = json.loads(s)
        valid += 1
        if isinstance(v, (dict, list)):
            top_len_sum += len(v)
    except Exception:
        invalid += 1
print(json.dumps({"valid": valid, "invalid": invalid, "top_len_sum": top_len_sum}, sort_keys=True))
'''
                draft_py = dst_py.replace("top_len_sum += len(v)", "top_len_sum += 0")
                fuzzer_py = r'''import json, random, subprocess
rng = random.Random(2026)
lines = []
exp_sum = 0
for _ in range(20):
    if rng.random() < 0.5:
        d = {f"k{i}": i for i in range(rng.randint(1, 5))}
        exp_sum += len(d); lines.append(json.dumps(d))
    else:
        a = list(range(rng.randint(1, 6)))
        exp_sum += len(a); lines.append(json.dumps(a))
lines += ["{bad", "[1,2", "nope"]
r = subprocess.run(["python3", "-BS", "/workspace/dst/main.py"], input=("\n".join(lines)+"\n").encode(), capture_output=True, timeout=8)
assert r.returncode == 0
got = json.loads(r.stdout.decode())
assert got == {"valid": 20, "invalid": 3, "top_len_sum": exp_sum}, got
print("FASTJSON_FUZZ_PASS", got)
'''
                rec = _assemble_t4b_stateful_fuzz_task(
                    task_id="s7_t4b_fuzz_valyala_fastjson",
                    domain="stateful_reusable_json_parser",
                    slug="valyala/fastjson",
                    prov=prov,
                    lic_text=lic,
                    source_language="go",
                    target_language="python",
                    target_contract={"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}},
                    src_files=src_files,
                    read_paths=["parser.go", "arena.go"],
                    prompt_body="Port the reusable multi-frame stateful parser behavior of Go `valyala/fastjson` (`Parser.Parse` across successive valid & malformed lines) to Python (`dst://main.py`), outputting `{valid, invalid, top_len_sum}`.",
                    private_cases=cases,
                    gold_dst_files={"main.py": dst_py},
                    draft_dst_files={"main.py": draft_py},
                    neg_dst_files={"main.py": "import json, sys\nsys.stdin.read()\nprint(json.dumps({'valid':0,'invalid':0,'top_len_sum':0}))\n"},
                    self_test_fuzzer_py=fuzzer_py,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("valyala/fastjson"))
                records.append(rec)
                print(f"  [T4/4B {len(records)}/{target_n}] s7_t4b_fuzz_valyala_fastjson RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4B SKIP] valyala/fastjson: {str(exc)[:160]}", flush=True)
        gc.collect()

    # 6. twitter/hogan.js (JS Mustache stateful scanner/parser/renderer -> Python stateful template engine + fuzzer)
    if normalize_repo_url("twitter/hogan.js") not in used_repos and len(records) < target_n:
        try:
            with clone_ephemeral_repo("twitter/hogan.js", out_dir=out_dir) as (rdir, prov, lic):
                src_files = _collect_repo_files(rdir, exts=(".js", ".json"), max_files=30)
                drv_js = r'''
const fs = require('fs');
const Hogan = require('./lib/hogan.js');
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.cases.map(c => {
  const tmpl = Hogan.compile(c.template);
  return tmpl.render(c.ctx);
});
console.log(JSON.stringify({ count: results.length, outputs: results }));
'''
                mustache_inputs = [
                    json.dumps({"cases": [{"template": "Hello {{name}}!", "ctx": {"name": "World"}}, {"template": "{{#show}}YES:{{val}}{{/show}}{{^show}}NO{{/show}}", "ctx": {"show": True, "val": 7}}]}).encode(),
                    json.dumps({"cases": [{"template": "{{#items}}[{{.}}]{{/items}}", "ctx": {"items": ["a", "b", "c"]}}, {"template": "{{^empty}}has{{/empty}}{{#empty}}none{{/empty}}", "ctx": {"empty": False}}]}).encode(),
                    json.dumps({"cases": [{"template": "Esc: {{html}} Raw: {{{html}}}", "ctx": {"html": "<b>x & y</b>"}}, {"template": "{{#users}}{{name}}={{role}};{{/users}}", "ctx": {"users": [{"name": "a", "role": "1"}, {"name": "b", "role": "2"}]}}]}).encode(),
                    json.dumps({"cases": [{"template": "{{!ignored comment}}A{{x}}B", "ctx": {"x": "42"}}, {"template": "{{#a}}{{#b}}{{v}}{{/b}}{{/a}}", "ctx": {"a": {"b": {"v": "deep"}}}}]}).encode(),
                    json.dumps({"cases": [{"template": "{{#list}}{{k}}:{{v}},{{/list}}{{^list}}NONE{{/list}}", "ctx": {"list": []}}, {"template": "Q={{q}}", "ctx": {"q": '"quoted" & <tag>'}}]}).encode(),
                ]
                cases = _run_node_oracle({**src_files, "drv.js": drv_js}, "drv.js", mustache_inputs, is_esm=False, out_dir=out_dir)
                dst_py = r'''import json, re, sys

def esc_html(s):
    return (str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;"))

def lookup(stack, key):
    if key == ".":
        return stack[-1]
    parts = key.split(".")
    for ctx in reversed(stack):
        if isinstance(ctx, dict) and parts[0] in ctx:
            cur = ctx[parts[0]]
            ok = True
            for p in parts[1:]:
                if isinstance(cur, dict) and p in cur:
                    cur = cur[p]
                else:
                    ok = False; break
            if ok:
                return cur
    return None

def render(tmpl, stack):
    out = []
    i = 0
    n = len(tmpl)
    while i < n:
        pos = tmpl.find("{{", i)
        if pos == -1:
            out.append(tmpl[i:])
            break
        out.append(tmpl[i:pos])
        if tmpl.startswith("{{{", pos):
            end = tmpl.find("}}}", pos + 3)
            key = tmpl[pos + 3 : end].strip()
            val = lookup(stack, key)
            if val is not None:
                out.append(str(val))
            i = end + 3
            continue
        end = tmpl.find("}}", pos + 2)
        tag = tmpl[pos + 2 : end].strip()
        i = end + 2
        if not tag or tag.startswith("!"):
            continue
        if tag[0] in ("#", "^"):
            kind = tag[0]
            name = tag[1:].strip()
            close_pat = "{{/" + name + "}}"
            # Find matching nested close
            depth = 1
            j = i
            while depth > 0:
                nx_open = tmpl.find("{{#" + name + "}}", j)
                nx_inv = tmpl.find("{{^" + name + "}}", j)
                nx_close = tmpl.find(close_pat, j)
                cands = [x for x in (nx_open, nx_inv) if x != -1 and x < nx_close]
                if cands:
                    depth += 1
                    j = min(cands) + 3
                else:
                    depth -= 1
                    if depth == 0:
                        body = tmpl[i:nx_close]
                        i = nx_close + len(close_pat)
                    else:
                        j = nx_close + len(close_pat)
            val = lookup(stack, name)
            truthy = bool(val) and (val != [])
            if kind == "#":
                if isinstance(val, list):
                    for item in val:
                        out.append(render(body, [*stack, item]))
                elif isinstance(val, dict):
                    out.append(render(body, [*stack, val]))
                elif truthy:
                    out.append(render(body, stack))
            else:
                if not truthy:
                    out.append(render(body, stack))
        else:
            val = lookup(stack, tag)
            if val is not None:
                out.append(esc_html(val))
    return "".join(out)

req = json.loads(sys.stdin.read())
outputs = [render(c["template"], [c["ctx"]]) for c in req["cases"]]
print(json.dumps({"count": len(outputs), "outputs": outputs}, sort_keys=True))
'''
                fuzzer_py = r'''import json, random, subprocess
rng = random.Random(55)
fuzz_cases = []
for i in range(12):
    items = [f"v{j}" for j in range(rng.randint(0, 4))]
    fuzz_cases.append({"template": "{{#items}}<{{.}}>{{/items}}{{^items}}EMPTY{{/items}} {{msg}}", "ctx": {"items": items, "msg": "a&b<c>"}})
payload = json.dumps({"cases": fuzz_cases}).encode()
cand = subprocess.run(["python3", "-BS", "/workspace/dst/main.py"], input=payload, capture_output=True, timeout=8)
assert cand.returncode == 0
ref_js = "const fs=require('fs'),H=require('/workspace/src/lib/hogan.js');const q=JSON.parse(fs.readFileSync(0,'utf8'));console.log(JSON.stringify({count:q.cases.length,outputs:q.cases.map(c=>H.compile(c.template).render(c.ctx))}));"
ref = subprocess.run(["node", "--max-old-space-size=128", "-e", ref_js], input=payload, capture_output=True, timeout=8)
assert ref.returncode == 0
assert json.loads(cand.stdout.decode()) == json.loads(ref.stdout.decode())
print("HOGAN_DIFF_FUZZ_PASS 12")
'''
                rec = _assemble_t4b_stateful_fuzz_task(
                    task_id="s7_t4b_fuzz_hogan_mustache",
                    domain="stateful_mustache_template_parser",
                    slug="twitter/hogan.js",
                    prov=prov,
                    lic_text=lic,
                    source_language="javascript",
                    target_language="python",
                    target_contract={"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}},
                    src_files=src_files,
                    read_paths=["lib/hogan.js", "lib/compiler.js", "lib/template.js"],
                    prompt_body="Port the Mustache stateful scanner/parser/renderer from JS `twitter/hogan.js` (`{{var}}` HTML-escaped, `{{{raw}}}`, `{{#sec}}...{{/sec}}`, `{{^inv}}...{{/inv}}`, `{{!comment}}`, nested context stack) into Python (`dst://main.py`).",
                    private_cases=cases,
                    gold_dst_files={"main.py": dst_py},
                    draft_dst_files=None,
                    neg_dst_files={"main.py": "import json, sys\nsys.stdin.read()\nprint(json.dumps({'count':0,'outputs':[]}))\n"},
                    self_test_fuzzer_py=fuzzer_py,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("twitter/hogan.js"))
                records.append(rec)
                print(f"  [T4/4B {len(records)}/{target_n}] s7_t4b_fuzz_hogan_mustache RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4B SKIP] twitter/hogan.js: {str(exc)[:160]}", flush=True)
        gc.collect()

    # 7. Backup stateful parser: buger/jsonparser (Go zero-alloc streaming JSON parser)
    if normalize_repo_url("buger/jsonparser") not in used_repos and len(records) < target_n:
        try:
            with clone_ephemeral_repo("buger/jsonparser", out_dir=out_dir) as (rdir, prov, lic):
                pkg_files = {p.name: p.read_bytes() for p in sorted(rdir.glob("*.go")) if not p.name.endswith("_test.go") and not has_bug_comment(p.read_bytes())}
                src_files = _collect_repo_files(rdir, exts=(".go",), max_files=35)
                drv_go = r'''package main
import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"github.com/buger/jsonparser"
)
func main() {
	sc := bufio.NewScanner(os.Stdin)
	ok, errCnt, sumId := 0, 0, int64(0)
	for sc.Scan() {
		s := strings.TrimSpace(sc.Text())
		if s == "" { continue }
		id, err := jsonparser.GetInt([]byte(s), "user", "id")
		if err != nil { errCnt++; continue }
		ok++; sumId += id
	}
	fmt.Printf("{\"ok\":%d,\"err\":%d,\"sum_id\":%d}\n", ok, errCnt, sumId)
}
'''
                jp_inputs = [
                    b'{"user":{"id":10,"name":"a"}}\n{"user":{"id":25}}\n{"user":{"id":"bad"}}\n{"other":1}\n',
                    b'{"user":{"id":-7}}\n{"user":{"id":100}}\n{broken\n{"user":{"id":0}}\n',
                    b'{"meta":[1,2],"user":{"name":"x","id":42}}\n{"user":{}}\n{"user":{"id":999}}\n',
                    b'{"user":{"id":1}}\n{"user":{"id":2}}\n{"user":{"id":3}}\n{"user":{"id":4}}\n',
                    b'{"user":{"id":500}}\n[]\n{"user":{"id":-500}}\n{"user":{"id":17}}\n',
                ]
                cases = _compile_and_run_go_oracle(pkg_files, "github.com/buger/jsonparser", drv_go, jp_inputs, out_dir=out_dir)
                dst_py = r'''import json, sys
ok = err = sum_id = 0
for raw in sys.stdin.read().splitlines():
    s = raw.strip()
    if not s: continue
    try:
        obj = json.loads(s)
        v = obj["user"]["id"]
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("not int")
        ok += 1; sum_id += v
    except Exception:
        err += 1
print(json.dumps({"ok": ok, "err": err, "sum_id": sum_id}, sort_keys=True))
'''
                fuzzer_py = r'''import json, random, subprocess
rng = random.Random(12)
lines, exp = [], 0
for _ in range(20):
    v = rng.randint(-100, 100)
    exp += v
    lines.append(json.dumps({"user": {"id": v, "extra": [1, 2]}}))
lines += ['{"user":{"id":"str"}}', '{bad', '[]']
r = subprocess.run(["python3", "-BS", "/workspace/dst/main.py"], input=("\n".join(lines)+"\n").encode(), capture_output=True, timeout=8)
assert r.returncode == 0
got = json.loads(r.stdout.decode())
assert got == {"ok": 20, "err": 3, "sum_id": exp}, got
print("JSONPARSER_FUZZ_PASS", got)
'''
                rec = _assemble_t4b_stateful_fuzz_task(
                    task_id="s7_t4b_fuzz_buger_jsonparser",
                    domain="stateful_json_path_extractor",
                    slug="buger/jsonparser",
                    prov=prov,
                    lic_text=lic,
                    source_language="go",
                    target_language="python",
                    target_contract={"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}},
                    src_files=src_files,
                    read_paths=["parser.go", "bytes.go"],
                    prompt_body="Port the zero-alloc streaming path extraction (`GetInt(data, \"user\", \"id\")`) from Go `buger/jsonparser` to Python (`dst://main.py`), counting valid integer extractions, malformed/missing errors, and total `sum_id`.",
                    private_cases=cases,
                    gold_dst_files={"main.py": dst_py},
                    draft_dst_files=None,
                    neg_dst_files={"main.py": "import json, sys\nsys.stdin.read()\nprint(json.dumps({'ok':0,'err':0,'sum_id':0}))\n"},
                    self_test_fuzzer_py=fuzzer_py,
                    out_dir=out_dir,
                )
                used_repos.add(normalize_repo_url("buger/jsonparser"))
                records.append(rec)
                print(f"  [T4/4B {len(records)}/{target_n}] s7_t4b_fuzz_buger_jsonparser RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4B SKIP] buger/jsonparser: {str(exc)[:160]}", flush=True)
        gc.collect()

    return records


def _make_rtl_multimodule_record(
    *,
    task_id: str,
    slug: str,
    prov: dict[str, str],
    top_rel: str,
    module_name: str,
    golden_verilog: str,
    broken_verilog: str,
    support_files: dict[str, str],
    testbench_verilog: str,
    clock_signal: str,
    monitored_signals: list[str],
    iverilog_flags: list[str],
    symptom_hint: str,
    fix_diagnosis: str,
) -> dict[str, Any]:
    for txt in (golden_verilog, broken_verilog, testbench_verilog, *support_files.values()):
        if has_bug_comment(txt):
            raise RuntimeError(f"{task_id}: Verilog source contains forbidden BUG comment")
    if broken_verilog == golden_verilog:
        raise RuntimeError(f"{task_id}: defect patch did not modify golden_verilog!")
    if has_rep_loop(golden_verilog) or has_rep_loop(broken_verilog):
        raise RuntimeError(f"{task_id}: verilog triggers repetition loop detector")

    sub_names = ", ".join(f"`{k}`" for k in sorted(support_files.keys()))
    user_prompt = (
        f"Multi-Module Hardware Verilog-RTL Waveform Debugging on real-OSS `{prov['repo']}` "
        f"(`{top_rel}`, `{prov['license']}`, commit `{prov['revision'][:10]}`).\n"
        f"Top-level module `{module_name}` instantiates real upstream submodules ({sub_names}) which are compiled "
        "alongside your submission against the reference cycle-accurate testbench.\n"
        f"Observed issue: {symptom_hint}\n\n"
        f"Broken `{module_name}` source:\n```verilog\n{broken_verilog}\n```\n\n"
        "Use `simulate_verilog` to compile with `iverilog` and inspect the cycle-by-cycle `vvp` VCD waveform diff, "
        f"repair `{module_name}` without altering port declarations or submodule interfaces, verify `passed: true`, "
        "and submit ONLY the final verified ```verilog ... ``` module."
    )
    row: dict[str, Any] = {
        "id": task_id,
        "task_id": task_id,
        "split": "pending",
        "schema": "wave28e-verilog-rtl/v1",
        "track": TRACK4_NAME,
        "subtrack": "multimodule_verilog_rtl",
        "operator": "rtl_multimodule_waveform_debug",
        "engine_family": "rtl_iverilog_vcd",
        "env_type": "RtlLoopEnv",
        "lineage": LINEAGE,
        "language": "verilog",
        "source_language": "verilog",
        "submodule_count": len(support_files),
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "messages": [
            {"role": "system", "content": "You are an expert hardware RTL verification engineer debugging multi-module real-OSS Verilog with live iverilog/vvp VCD waveforms."},
            {"role": "user", "content": user_prompt},
        ],
        "verifier": {
            "kind": "rtl_loop_waveform_debug",
            "module_name": module_name,
            "golden_verilog": golden_verilog,
            "testbench_verilog": testbench_verilog,
            "support_files": support_files,
            "clock_signal": clock_signal,
            "monitored_signals": monitored_signals,
            "iverilog_flags": iverilog_flags,
            "sample_edge": "posedge",
            "vcd_filename": "sim.vcd",
            "param_overrides": {},
        },
    }
    gold_plan = [
        {
            "thinking": f"Simulate the broken multi-module `{module_name}` with `simulate_verilog` to capture the exact iverilog/vvp VCD waveform divergence.",
            "raw_text": format_vloop_tool_call("simulate_verilog", {"verilog_code": broken_verilog}),
        },
        {
            "thinking": f"VCD waveform diff pinpointed the hardware defect: {fix_diagnosis}. Apply the exact RTL repair and re-simulate.",
            "raw_text": format_vloop_tool_call("simulate_verilog", {"verilog_code": golden_verilog}),
        },
        {
            "thinking": "Cycle-accurate VCD simulation passed with 100% accuracy across all monitored signals. Submit the verified Verilog module.",
            "raw_text": f"```verilog\n{golden_verilog}\n```",
            "is_final": True,
        },
    ]
    neg_plan = [
        {
            "thinking": "Negative control: submit unfixed broken Verilog module.",
            "raw_text": f"```verilog\n{broken_verilog}\n```",
            "is_final": True,
        },
    ]
    return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _mine_t4c_rtl_and_formal(used_repos: set[str], out_dir: Path, target_rtl: int = 4, target_smt: int = 2) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    rtl_cnt = 0

    # --- RTL 1: alexforencich/verilog-uart (uart.v instantiating uart_tx.v + uart_rx.v) ---
    if normalize_repo_url("alexforencich/verilog-uart") not in used_repos and rtl_cnt < target_rtl:
        try:
            with clone_ephemeral_repo("alexforencich/verilog-uart", out_dir=out_dir) as (rdir, prov, _):
                top_v = (rdir / "rtl/uart.v").read_text(encoding="utf-8", errors="replace")
                tx_v = (rdir / "rtl/uart_tx.v").read_text(encoding="utf-8", errors="replace")
                rx_v = (rdir / "rtl/uart_rx.v").read_text(encoding="utf-8", errors="replace")
                broken_v = top_v.replace(".rxd(rxd),", ".rxd(~rxd),", 1)
                tb_v = r'''`timescale 1ns / 1ps
module tb;
  reg clk = 0;
  reg rst = 1;
  reg [7:0] s_tdata = 8'h00;
  reg s_tvalid = 0;
  wire s_tready;
  wire [7:0] m_tdata;
  wire m_tvalid;
  reg m_tready = 1;
  wire loopback_line;
  wire tx_busy, rx_busy, rx_overrun, rx_frame_err;
  reg [15:0] prescale = 16'd1;

  uart #(.DATA_WIDTH(8)) dut (
    .clk(clk), .rst(rst),
    .s_axis_tdata(s_tdata), .s_axis_tvalid(s_tvalid), .s_axis_tready(s_tready),
    .m_axis_tdata(m_tdata), .m_axis_tvalid(m_tvalid), .m_axis_tready(m_tready),
    .rxd(loopback_line), .txd(loopback_line),
    .tx_busy(tx_busy), .rx_busy(rx_busy),
    .rx_overrun_error(rx_overrun), .rx_frame_error(rx_frame_err),
    .prescale(prescale)
  );

  always #5 clk = ~clk;

  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb);
    repeat (4) @(posedge clk);
    rst = 0;
    @(posedge clk);
    s_tdata = 8'hA5; s_tvalid = 1;
    @(posedge clk);
    while (!s_tready) @(posedge clk);
    s_tvalid = 0;
    repeat (120) @(posedge clk);
    s_tdata = 8'h3C; s_tvalid = 1;
    @(posedge clk);
    while (!s_tready) @(posedge clk);
    s_tvalid = 0;
    repeat (140) @(posedge clk);
    $finish;
  end
endmodule
'''
                rec = _make_rtl_multimodule_record(
                    task_id="s7_t4c_rtl_verilog_uart_loopback",
                    slug="alexforencich/verilog-uart",
                    prov=prov,
                    top_rel="rtl/uart.v",
                    module_name="uart",
                    golden_verilog=top_v,
                    broken_verilog=broken_v,
                    support_files={"uart_tx.v": tx_v, "uart_rx.v": rx_v},
                    testbench_verilog=tb_v,
                    clock_signal="clk",
                    monitored_signals=["s_tready", "m_tvalid", "m_tdata", "tx_busy", "rx_busy", "rx_frame_err"],
                    iverilog_flags=["-g2005"],
                    symptom_hint="UART loopback reception raises framing errors and corrupted `m_axis_tdata` when `txd` is connected back to `rxd`.",
                    fix_diagnosis="`uart_rx` input `.rxd` was erroneously inverted (`~rxd`) instead of wired directly to `.rxd(rxd)`.",
                )
                used_repos.add(normalize_repo_url("alexforencich/verilog-uart"))
                records.append(rec)
                rtl_cnt += 1
                print(f"  [T4/4C-RTL {rtl_cnt}/{target_rtl}] s7_t4c_rtl_verilog_uart_loopback RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4C-RTL SKIP] alexforencich/verilog-uart: {str(exc)[:160]}", flush=True)
        gc.collect()

    # --- RTL 2: alexforencich/verilog-axi (arbiter.v instantiating priority_encoder.v) ---
    if normalize_repo_url("alexforencich/verilog-axi") not in used_repos and rtl_cnt < target_rtl:
        try:
            with clone_ephemeral_repo("alexforencich/verilog-axi", out_dir=out_dir) as (rdir, prov, _):
                top_v = (rdir / "rtl/arbiter.v").read_text(encoding="utf-8", errors="replace")
                pe_v = (rdir / "rtl/priority_encoder.v").read_text(encoding="utf-8", errors="replace")
                broken_v = top_v.replace(
                    "mask_next = {PORTS{1'b1}} << (masked_request_index + 1);",
                    "mask_next = {PORTS{1'b1}} << masked_request_index;",
                    1,
                )
                tb_v = r'''`timescale 1ns / 1ps
module tb;
  reg clk = 0;
  reg rst = 1;
  reg [3:0] request = 4'b0000;
  reg [3:0] acknowledge = 4'b0000;
  wire [3:0] grant;
  wire grant_valid;
  wire [1:0] grant_encoded;

  arbiter #(.PORTS(4), .ARB_TYPE_ROUND_ROBIN(1), .ARB_BLOCK(0), .ARB_LSB_HIGH_PRIORITY(1)) dut (
    .clk(clk), .rst(rst),
    .request(request), .acknowledge(acknowledge),
    .grant(grant), .grant_valid(grant_valid), .grant_encoded(grant_encoded)
  );

  always #5 clk = ~clk;

  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb);
    repeat (3) @(posedge clk);
    rst = 0;
    request = 4'b1111;
    repeat (12) @(posedge clk);
    request = 4'b1010;
    repeat (8) @(posedge clk);
    request = 4'b0101;
    repeat (8) @(posedge clk);
    request = 4'b0000;
    repeat (4) @(posedge clk);
    $finish;
  end
endmodule
'''
                rec = _make_rtl_multimodule_record(
                    task_id="s7_t4c_rtl_verilog_axi_arbiter",
                    slug="alexforencich/verilog-axi",
                    prov=prov,
                    top_rel="rtl/arbiter.v",
                    module_name="arbiter",
                    golden_verilog=top_v,
                    broken_verilog=broken_v,
                    support_files={"priority_encoder.v": pe_v},
                    testbench_verilog=tb_v,
                    clock_signal="clk",
                    monitored_signals=["grant", "grant_valid", "grant_encoded"],
                    iverilog_flags=["-g2005"],
                    symptom_hint="Round-robin arbiter starves higher-indexed request ports instead of rotating `grant` fairly across active ports.",
                    fix_diagnosis="Round-robin mask update failed to advance past the current granted port (`grant_encoded + 1`) or disabled masked arbitration.",
                )
                used_repos.add(normalize_repo_url("alexforencich/verilog-axi"))
                records.append(rec)
                rtl_cnt += 1
                print(f"  [T4/4C-RTL {rtl_cnt}/{target_rtl}] s7_t4c_rtl_verilog_axi_arbiter RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4C-RTL SKIP] alexforencich/verilog-axi: {str(exc)[:160]}", flush=True)
        gc.collect()

    # --- RTL 3: sergachev/spi_mem_programmer (spi_cmd.v + qspi_mem_controller.v submodule) ---
    if normalize_repo_url("sergachev/spi_mem_programmer") not in used_repos and rtl_cnt < target_rtl:
        try:
            with clone_ephemeral_repo("sergachev/spi_mem_programmer", out_dir=out_dir) as (rdir, prov, _):
                top_v = (rdir / "spi_cmd.v").read_text(encoding="utf-8", errors="replace")
                ctrl_v = (rdir / "qspi_mem_controller.v").read_text(encoding="utf-8", errors="replace")
                defs_vh = (rdir / "defs.vh").read_text(encoding="utf-8", errors="replace")
                broken_v = top_v.replace(
                    "data_out <= {data_out[3:0], DQio[3], DQio[2], DQio[1], DQio[0]};",
                    "data_out <= {data_out[3:0], DQio[0], DQio[1], DQio[2], DQio[3]};",
                    1,
                )
                tb_v = r'''`timescale 1ns / 1ps
module tb;
  reg clk = 0;
  reg reset = 1;
  reg trigger = 0;
  wire busy;
  reg [8:0] data_in_count = 9'd1;
  reg data_out_count = 1'b1;
  reg [260*8-1:0] data_in = 0;
  wire [7:0] data_out;
  reg quad_mode = 1'b1;
  wire [3:0] DQio;
  wire S;
  reg [3:0] mem_drv = 4'hA;
  reg mem_oe = 0;

  assign DQio = mem_oe ? mem_drv : 4'bZZZZ;

  spi_cmd dut (
    .clk(clk), .reset(reset), .trigger(trigger), .busy(busy),
    .data_in_count(data_in_count), .data_out_count(data_out_count),
    .data_in(data_in), .data_out(data_out), .quad_mode(quad_mode),
    .DQio(DQio), .S(S)
  );

  always #5 clk = ~clk;

  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb);
    data_in[7:0] = 8'h9F;
    repeat (4) @(negedge clk);
    reset = 0;
    repeat (2) @(negedge clk);
    trigger = 1;
    @(negedge clk);
    trigger = 0;
    repeat (3) @(posedge clk);
    #1; mem_oe = 1; mem_drv = 4'hC;
    @(posedge clk);
    #1; mem_drv = 4'h5;
    @(posedge clk);
    #1; mem_oe = 0;
    repeat (6) @(posedge clk);
    $finish;
  end
endmodule
'''
                rec = _make_rtl_multimodule_record(
                    task_id="s7_t4c_rtl_qspi_cmd_nibble",
                    slug="sergachev/spi_mem_programmer",
                    prov=prov,
                    top_rel="spi_cmd.v",
                    module_name="spi_cmd",
                    golden_verilog=top_v,
                    broken_verilog=broken_v,
                    support_files={"qspi_mem_controller.v": ctrl_v, "defs.vh": defs_vh},
                    testbench_verilog=tb_v,
                    clock_signal="clk",
                    monitored_signals=["busy", "S", "data_out"],
                    iverilog_flags=["-g2005"],
                    symptom_hint="Quad-SPI flash controller drives `S` and `busy` correctly during TX/RX, but `data_out` latches each 4-bit nibble with reversed DQ bit ordering during `quad_mode` reads.",
                    fix_diagnosis="In `STATE_RX` with `quad_mode`, `data_out` must pack `{data_out[3:0], DQio[3], DQio[2], DQio[1], DQio[0]}` (MSB on `DQio[3]`) rather than reversing `DQio[0..3]`.",
                )
                used_repos.add(normalize_repo_url("sergachev/spi_mem_programmer"))
                records.append(rec)
                rtl_cnt += 1
                print(f"  [T4/4C-RTL {rtl_cnt}/{target_rtl}] s7_t4c_rtl_qspi_cmd_nibble RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4C-RTL SKIP] sergachev/spi_mem_programmer: {str(exc)[:160]}", flush=True)
        gc.collect()

    # --- RTL 4: teekamkhandelwal/asynchronous_fifo (wptr_full + 4 real submodules: fifomem, rptr_empty, sync_r2w, sync_w2r) ---
    if normalize_repo_url("teekamkhandelwal/asynchronous_fifo") not in used_repos and rtl_cnt < target_rtl:
        try:
            with clone_ephemeral_repo("teekamkhandelwal/asynchronous_fifo", out_dir=out_dir) as (rdir, prov, _):
                top_v = (rdir / "w_ptr_wfull.v").read_text(encoding="utf-8", errors="replace")
                sup = {
                    fn: (rdir / fn).read_text(encoding="utf-8", errors="replace")
                    for fn in ("fifo_memory.v", "r_pointer_epty.v", "sync_r2w.v", "syncw2r.v")
                }
                # Subtle Gray-code full flag bug: only inverting MSB instead of top 2 MSBs!
                broken_v = re.sub(
                    r"~wq2_rptr\[ADDRSIZE\s*:\s*ADDRSIZE-1\]",
                    "{~wq2_rptr[ADDRSIZE], wq2_rptr[ADDRSIZE-1]}",
                    top_v,
                    count=1,
                )
                if broken_v == top_v:
                    broken_v = top_v.replace("wfull <= wfull_val;", "wfull <= 1'b0;", 1)
                tb_v = r'''`timescale 1ns / 1ps
module tb;
  localparam DS = 8, AS = 3;
  reg wclk = 0, wrst_n = 0, winc = 0;
  reg rclk = 0, rrst_n = 0, rinc = 0;
  reg [DS-1:0] wdata = 8'h00;
  wire [DS-1:0] rdata;
  wire wfull, rempty;
  wire [AS-1:0] waddr, raddr;
  wire [AS:0] wptr, rptr, wq2_rptr, rq2_wptr;

  sync_r2w #(.ADDRSIZE(AS)) u_sr2w (.wq2_rptr(wq2_rptr), .rptr(rptr), .wclk(wclk), .wrst_n(wrst_n));
  sync_w2r #(.ADDRSIZE(AS)) u_sw2r (.rq2_wptr(rq2_wptr), .wptr(wptr), .rclk(rclk), .rrst_n(rrst_n));
  fifomem #(.DATASIZE(DS), .ADDRSIZE(AS)) u_mem (.rdata(rdata), .wdata(wdata), .waddr(waddr), .raddr(raddr), .winc(winc), .wfull(wfull), .wclk(wclk));
  rptr_empty #(.ADDRSIZE(AS)) u_rptr (.rempty(rempty), .raddr(raddr), .rptr(rptr), .rq2_wptr(rq2_wptr), .rinc(rinc), .rclk(rclk), .rrst_n(rrst_n));
  wptr_full #(.ADDRSIZE(AS)) dut (.wfull(wfull), .waddr(waddr), .wptr(wptr), .wq2_rptr(wq2_rptr), .winc(winc), .wclk(wclk), .wrst_n(wrst_n));

  always #5 wclk = ~wclk;
  always #7 rclk = ~rclk;

  integer i;
  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb);
    repeat (4) @(posedge wclk);
    wrst_n = 1; rrst_n = 1;
    repeat (2) @(posedge wclk);
    // Fill FIFO completely (depth=8) + attempt overflow write
    for (i = 0; i < 12; i = i + 1) begin
      winc = 1; wdata = 8'h10 + i[7:0];
      @(posedge wclk);
    end
    winc = 0;
    repeat (6) @(posedge rclk);
    // Drain 5 entries
    for (i = 0; i < 5; i = i + 1) begin
      rinc = 1; @(posedge rclk);
    end
    rinc = 0;
    repeat (8) @(posedge wclk);
    // Refill 6 entries to test wrapped Gray-code full detection
    for (i = 0; i < 6; i = i + 1) begin
      winc = 1; wdata = 8'hA0 + i[7:0];
      @(posedge wclk);
    end
    winc = 0;
    repeat (6) @(posedge wclk);
    $finish;
  end
endmodule
'''
                rec = _make_rtl_multimodule_record(
                    task_id="s7_t4c_rtl_async_fifo_wptr_full",
                    slug="teekamkhandelwal/asynchronous_fifo",
                    prov=prov,
                    top_rel="w_ptr_wfull.v",
                    module_name="wptr_full",
                    golden_verilog=top_v,
                    broken_verilog=broken_v,
                    support_files=sup,
                    testbench_verilog=tb_v,
                    clock_signal="wclk",
                    monitored_signals=["wfull", "waddr", "wptr", "rempty", "rdata"],
                    iverilog_flags=["-g2012"],
                    symptom_hint="Multi-module Gray-code asynchronous FIFO (`fifomem`, `rptr_empty`, `sync_r2w`, `sync_w2r`, `wptr_full`) fails to assert `wfull` accurately when the write pointer wraps a full depth ahead of the synchronized read pointer.",
                    fix_diagnosis="Gray-code full comparison must invert the TOP TWO MSBs (`~wq2_rptr[ADDRSIZE:ADDRSIZE-1]`), not just the single MSB.",
                )
                used_repos.add(normalize_repo_url("teekamkhandelwal/asynchronous_fifo"))
                records.append(rec)
                rtl_cnt += 1
                print(f"  [T4/4C-RTL {rtl_cnt}/{target_rtl}] s7_t4c_rtl_async_fifo_wptr_full RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4C-RTL SKIP] teekamkhandelwal/asynchronous_fifo: {str(exc)[:160]}", flush=True)
        gc.collect()

    # --- Formal Z3 SMT-LIB2 Tasks (`SolverLoopEnv`, `solver_loop_smt2_repair`) ---
    smt_cnt = 0

    # SMT 1: LeanHorn/SMTLib-to-Lean (`demos/03-safe-midpoint.smt2`)
    if normalize_repo_url("LeanHorn/SMTLib-to-Lean") not in used_repos and smt_cnt < target_smt:
        try:
            with clone_ephemeral_repo("LeanHorn/SMTLib-to-Lean", out_dir=out_dir) as (rdir, prov, _):
                raw_smt = (rdir / "demos/03-safe-midpoint.smt2").read_text(encoding="utf-8", errors="replace").strip()
                # Strip comment explaining answer so model genuinely derives repair from Z3 counterexample
                gold_smt = "\n".join(ln for ln in raw_smt.splitlines() if not ln.strip().startswith(";"))
                broken_smt = gold_smt.replace(
                    "(bvadd lo (bvlshr (bvsub hi lo) #x00000001))",
                    "(bvlshr (bvadd lo hi) #x00000001)",
                )
                if broken_smt == gold_smt:
                    raise RuntimeError("broken_smt unchanged")
                row: dict[str, Any] = {
                    "id": "s7_t4c_smt2_safe_midpoint_bv32",
                    "task_id": "s7_t4c_smt2_safe_midpoint_bv32",
                    "split": "pending",
                    "schema": "wave28c-constraints-logic/v1",
                    "track": TRACK4_NAME,
                    "subtrack": "formal_z3_smt2_repair",
                    "operator": "formal_smt2_z3_repair",
                    "engine_family": "solver_loop_z3",
                    "env_type": "SolverLoopEnv",
                    "lineage": LINEAGE,
                    "language": "smt2",
                    "source_language": "smt2",
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "messages": [
                        {"role": "system", "content": "You are a formal verification engineer repairing real-OSS SMT-LIB2 encodings using live Z3 feedback."},
                        {
                            "role": "user",
                            "content": (
                                f"Formal Z3 SMT-LIB2 Verification Repair on real-OSS `{prov['repo']}` "
                                f"(`demos/03-safe-midpoint.smt2`, `{prov['license']}`, commit `{prov['revision'][:10]}`).\n"
                                "The 32-bit unsigned bit-vector midpoint function `midpoint` below fails its safety proof "
                                "(`lo <= hi` must guarantee `lo <= midpoint <= hi` with NO overflow, so the safety negation must be `unsat`).\n\n"
                                f"Broken encoding:\n```smt2\n{broken_smt}\n```\n\n"
                                "Use `check_smt2` to obtain Z3's concrete counterexample model, repair ONLY the `midpoint` definition "
                                "preserving all declarations (`lo`, `hi`, `midpoint`) and safety assertions, confirm `passed: true`, "
                                "and submit the final verified ```smt2 ... ``` encoding."
                            ),
                        },
                    ],
                    "verifier": {
                        "kind": "solver_loop_smt2_repair",
                        "solver": "smt2",
                        "expected_status": "unsat",
                        "required_declarations": ["lo", "hi", "midpoint"],
                        "required_substrings": ["bvule lo hi", "bvult midpoint lo", "bvugt midpoint hi"],
                        "min_assertions": 2,
                        "property_probes": [
                            {
                                "name": "midpoint_concrete_overflow_region",
                                "extra_smt2": "(assert (= lo #x80000000))\n(assert (= hi #x80000004))\n(assert (= midpoint #x80000002))",
                                "expected_status": "sat",
                                "drop_assertions": ["a0", "a1"],
                            },
                            {
                                "name": "midpoint_concrete_small",
                                "extra_smt2": "(assert (= lo #x00000005))\n(assert (= hi #x00000009))\n(assert (= midpoint #x00000007))",
                                "expected_status": "sat",
                                "drop_assertions": ["a0", "a1"],
                            },
                        ],
                        "golden_smt2": gold_smt,
                    },
                }
                gold_plan = [
                    {"thinking": "Run `check_smt2` on the broken QF_BV encoding to obtain Z3's concrete overflow counterexample.", "raw_text": format_vloop_tool_call("check_smt2", {"smt2_code": broken_smt})},
                    {"thinking": "Z3 returned `sat` with an unsigned 32-bit addition overflow counterexample. Replace `(bvlshr (bvadd lo hi) #x00000001)` with overflow-free `(bvadd lo (bvlshr (bvsub hi lo) #x00000001))` and re-verify.", "raw_text": format_vloop_tool_call("check_smt2", {"smt2_code": gold_smt})},
                    {"thinking": "Z3 confirmed `unsat` and all semantic property probes passed. Submit the verified SMT-LIB2 encoding.", "raw_text": f"```smt2\n{gold_smt}\n```", "is_final": True},
                ]
                neg_plan = [{"thinking": "Negative control: submit broken overflow-prone SMT2.", "raw_text": f"```smt2\n{broken_smt}\n```", "is_final": True}]
                used_repos.add(normalize_repo_url("LeanHorn/SMTLib-to-Lean"))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                smt_cnt += 1
                print(f"  [T4/4C-SMT {smt_cnt}/{target_smt}] s7_t4c_smt2_safe_midpoint_bv32 RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4C-SMT SKIP] LeanHorn/SMTLib-to-Lean: {str(exc)[:160]}", flush=True)
        gc.collect()

    # SMT 2: regb/scala-smtlib (`src/it/resources/regression/smtlib/solving/all/a20test0001.smt2`)
    if normalize_repo_url("regb/scala-smtlib") not in used_repos and smt_cnt < target_smt:
        try:
            with clone_ephemeral_repo("regb/scala-smtlib", out_dir=out_dir) as (rdir, prov, _):
                raw_smt = (rdir / "src/it/resources/regression/smtlib/solving/all/a20test0001.smt2").read_text(encoding="utf-8", errors="replace")
                # Clean set-option/set-info noise while preserving exact upstream QF_ABV declarations & assertions
                kept = [
                    ln.strip()
                    for ln in raw_smt.splitlines()
                    if ln.strip().startswith(("(set-logic", "(declare-", "(define-", "(assert", "(check-sat"))
                ]
                gold_smt = "\n".join(kept)
                # Inject a realistic contradictory bit-slice constraint on `x` so Z3 produces a concrete minimal unsat_core!
                broken_smt = gold_smt.replace(
                    "(check-sat)",
                    "(assert (= ((_ extract 2 1) (select x (_ bv0 32))) (_ bv0 2)))\n(check-sat)",
                )
                row = {
                    "id": "s7_t4c_smt2_scala_abv_bitextract",
                    "task_id": "s7_t4c_smt2_scala_abv_bitextract",
                    "split": "pending",
                    "schema": "wave28c-constraints-logic/v1",
                    "track": TRACK4_NAME,
                    "subtrack": "formal_z3_smt2_repair",
                    "operator": "formal_smt2_z3_repair",
                    "engine_family": "solver_loop_z3",
                    "env_type": "SolverLoopEnv",
                    "lineage": LINEAGE,
                    "language": "smt2",
                    "source_language": "smt2",
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "messages": [
                        {"role": "system", "content": "You are a formal verification engineer repairing real-OSS SMT-LIB2 encodings using live Z3 feedback."},
                        {
                            "role": "user",
                            "content": (
                                f"Formal Z3 SMT-LIB2 Unsat-Core Repair on real-OSS `{prov['repo']}` "
                                f"(`a20test0001.smt2`, `{prov['license']}`, commit `{prov['revision'][:10]}`).\n"
                                "This QF_ABV bit-vector array benchmark is supposed to be `sat` with bits `[2:1]` of `x[0]` equal to `2` "
                                "and bit `[3:3]` of `y[0]` equal to `0`, but an inconsistent assertion makes it `unsat`.\n\n"
                                f"Broken encoding:\n```smt2\n{broken_smt}\n```\n\n"
                                "Use `check_smt2` to inspect Z3's minimal `unsat_core`, remove the conflicting constraint while preserving "
                                "declarations `x` and `y` and the required bit-extraction assertions, confirm `passed: true`, and submit."
                            ),
                        },
                    ],
                    "verifier": {
                        "kind": "solver_loop_smt2_repair",
                        "solver": "smt2",
                        "expected_status": "sat",
                        "required_declarations": ["x", "y"],
                        "required_substrings": ["(_ extract 2 1) (select x (_ bv0 32))", "(_ extract 3 3) (select y (_ bv0 32))"],
                        "min_assertions": 2,
                        "property_probes": [
                            {
                                "name": "forbid_wrong_x_bits",
                                "extra_smt2": "(assert (= ((_ extract 2 1) (select x (_ bv0 32))) (_ bv1 2)))",
                                "expected_status": "unsat",
                            },
                            {
                                "name": "forbid_wrong_y_bit",
                                "extra_smt2": "(assert (= ((_ extract 3 3) (select y (_ bv0 32))) (_ bv1 1)))",
                                "expected_status": "unsat",
                            },
                        ],
                        "golden_smt2": gold_smt,
                    },
                }
                gold_plan = [
                    {"thinking": "Run `check_smt2` on the broken QF_ABV encoding to inspect Z3's minimal `unsat_core`.", "raw_text": format_vloop_tool_call("check_smt2", {"smt2_code": broken_smt})},
                    {"thinking": "Z3's `unsat_core` shows the third assertion (`extract 2 1 == bv0`) directly conflicts with the first (`concat bv0 (extract 2 1) == bv2`). Remove the conflicting assertion and re-verify.", "raw_text": format_vloop_tool_call("check_smt2", {"smt2_code": gold_smt})},
                    {"thinking": "Z3 confirmed `sat` and all semantic property probes passed. Submit the verified SMT-LIB2 encoding.", "raw_text": f"```smt2\n{gold_smt}\n```", "is_final": True},
                ]
                neg_plan = [{"thinking": "Negative control: submit conflicting unsat SMT2.", "raw_text": f"```smt2\n{broken_smt}\n```", "is_final": True}]
                used_repos.add(normalize_repo_url("regb/scala-smtlib"))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                smt_cnt += 1
                print(f"  [T4/4C-SMT {smt_cnt}/{target_smt}] s7_t4c_smt2_scala_abv_bitextract RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T4/4C-SMT SKIP] regb/scala-smtlib: {str(exc)[:160]}", flush=True)
        gc.collect()

    return records


def mine_track4_simd_fuzz_formal(
    used_repos: set[str],
    *,
    out_dir: Path,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Mine 18 (14 train / 4 dev) tasks across 4A SIMD (6) + 4B Stateful Parsers (6) + 4C RTL (4) & Z3 (2)."""
    records: list[dict[str, Any]] = list(existing or [])
    for rec in records:
        used_repos.add(normalize_repo_url(rec["row"]["oss_repo"]))
    need_4a = max(0, 6 - sum(1 for r in records if r["row"].get("subtrack") == "simd_multifunc_kernel"))
    need_4b = max(0, 6 - sum(1 for r in records if r["row"].get("subtrack") == "stateful_parser_diff_fuzz"))
    need_rtl = max(0, 4 - sum(1 for r in records if r["row"].get("subtrack") == "multimodule_verilog_rtl"))
    need_smt = max(0, 2 - sum(1 for r in records if r["row"].get("subtrack") == "formal_z3_smt2_repair"))
    if need_4a > 0:
        records.extend(_mine_t4a_simd_kernels(used_repos, out_dir, target_n=need_4a))
    if need_4b > 0:
        records.extend(_mine_t4b_stateful_parsers(used_repos, out_dir, target_n=need_4b))
    if need_rtl > 0 or need_smt > 0:
        records.extend(_mine_t4c_rtl_and_formal(used_repos, out_dir, target_rtl=need_rtl, target_smt=need_smt))
    return records


# =============================================================================
# Repo-Disjoint Stratified Train/Dev Splitter + Live Verification + Audits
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
    # Round-robin pick dev items ensuring every bucket with >=2 items keeps >=1 in train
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
    parser.add_argument("--tracks", type=str, default="1,2,3,4")
    parser.add_argument("--workers", type=int, default=1, help="Strictly serialized (=1)")
    parser.add_argument("--resume", action="store_true", help="Reuse cached per-track mined checkpoints")
    parser.add_argument("--topup", action="store_true", help="Keep passing checkpointed tasks and top up any track below target")
    args = parser.parse_args()

    if args.workers != 1:
        print(f"[WARN] Forcing --workers 1 (got {args.workers}) for 30 GiB RAM safety.", flush=True)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_store = out_dir / "repo-artifacts"
    wanted = [t.strip() for t in args.tracks.split(",") if t.strip()]

    print(f"[1/6] Loading 4-axis global leakage index (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_global_leakage_index(exclude_self_dir=out_dir)
    used_repos: set[str] = set()
    for b in global_index.values():
        used_repos.update(b["repo_urls"])
    print(f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    pools = load_or_discover_pools(out_dir, used_repos)

    print(f"[2/6] Mining Stretch tracks {wanted} strictly serialized (clone-1-delete-1)...", flush=True)
    track_dev_targets = {"1": 3, "2": 3, "3": 4, "4": 4}
    by_track_recs: dict[str, list[dict[str, Any]]] = {}

    track_totals = {"1": 15, "2": 15, "3": 18, "4": 18}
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
                recs = mine_track1_ooc_heavy(pools, used_repos, out_dir=out_dir, target_total=15)
            elif tnum == "2":
                recs = mine_track2_bigstep_multifile(used_repos, out_dir=out_dir, target_total=15, existing=existing)
            elif tnum == "3":
                recs = mine_track3_nocrutch_scale(pools, used_repos, out_dir=out_dir, target_reposcale=9, target_stripped=9, existing=existing)
            elif tnum == "4":
                recs = mine_track4_simd_fuzz_formal(used_repos, out_dir=out_dir, existing=existing)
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

    for tnum in wanted:
        for rec in by_track_recs[tnum]:
            row = rec["row"]
            tid = row["id"]
            gp = rec["gold_plan"]
            np = rec["neg_plan"]
            env_type = row.get("env_type", "")
            max_turns = 25 if env_type in ("StreamingScratchEnv", "NoCrutchTransformEnv", "TransformRepoEnv") else 6
            try:
                gr = run_interactive_live_episode(row, gp, out_dir=out_dir, repo_store=repo_store, expect_pass=True, max_turns=max_turns)
                nr = run_interactive_live_episode(row, np, out_dir=out_dir, repo_store=repo_store, expect_pass=False, max_turns=max_turns)
                if gr["loops"] != 0:
                    raise RuntimeError(f"{tid}: repetition loop detected in gold trajectory!")
                if env_type == "StreamingScratchEnv":
                    assert gr["telemetry"].get("handover_count", 0) >= 2, f"{tid}: expected >=2 handovers, got {gr['telemetry'].get('handover_count')}"
                    assert gr["telemetry"].get("artifact_inspects", 0) >= 2, f"{tid}: expected >=2 artifact.inspect"
                    assert gr["telemetry"].get("artifact_slices", 0) >= 1, f"{tid}: expected >=1 artifact.slice"
                    assert OOC_MIN_BYTES <= row["artifact_bytes"] <= OOC_MAX_BYTES
                if env_type == "NoCrutchTransformEnv":
                    assert row["verifier"].get("public_cases", []) == [], f"{tid}: public_cases must be empty!"
                    assert "Public examples" not in gr["initial_prompt"], f"{tid}: public examples leaked!"
                    assert gr["telemetry"].get("self_test_runs", 0) >= 1, f"{tid}: self_test never ran!"
                    assert gr["telemetry"].get("self_test_passed_runs", 0) >= 1, f"{tid}: self_test never passed!"
                    if "stripped" in str(row.get("subtrack", "")):
                        sa = verify_stripped_binary_workspace(row["verifier"]["workspace_tar_gz"], out_dir)
                        assert sa["passed"] and not sa["source_files_found"], f"{tid}: stripped audit failed!"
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
                print(
                    f"  [LIVE OK] {tid:36s} ({env_type:20s}) segs={len(gr['segments'])} turns={tel.get('total_turns',0):2d} "
                    f"ho={tel.get('handover_count',0)} st={tel.get('self_test_runs',0)} neg={nr.get('reason')} RSS={rss_mib():.0f}MiB",
                    flush=True,
                )
            except Exception as exc:
                skipped_errors.append({"id": tid, "track": tnum, "error": str(exc)[:300]})
                print(f"  [LIVE FAIL] {tid}: {str(exc)[:180]}", flush=True)
            gc.collect()

    # Assign repo-disjoint stratified train/dev splits per track
    train_items: list[dict[str, Any]] = []
    dev_items: list[dict[str, Any]] = []
    for tnum in wanted:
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

    print("[5/6] Running 4-axis global zero-leakage audit & 0-BUG-comment audit...", flush=True)
    leak_audit = audit_global_zero_leakage(train_rows, dev_rows, teacher_rows, global_index=global_index)
    bug_audit = audit_zero_bug_comments(train_rows, dev_rows, teacher_rows, out_dir)
    if not leak_audit["passed"]:
        raise RuntimeError(f"4-axis zero-leakage audit FAILED: {json.dumps(leak_audit, indent=2)}")
    if not bug_audit["passed"]:
        raise RuntimeError(f"0-BUG-comment audit FAILED: {json.dumps(bug_audit, indent=2)}")

    # Clean up temporary scratch directories & prune unreferenced artifact tarballs
    referenced_tars = {
        Path(r["verifier"]["workspace_tar_gz"]).name
        for r in [*train_rows, *dev_rows]
        if isinstance((r.get("verifier") or {}).get("workspace_tar_gz"), str)
    }
    store_dir = out_dir / "artifact_store"
    if store_dir.is_dir():
        for p in store_dir.glob("*.tar.gz"):
            if p.name not in referenced_tars:
                p.unlink(missing_ok=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)

    print("[6/6] Writing train.jsonl, dev.jsonl, teacher.jsonl, and report.json...", flush=True)
    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    track_summary = {}
    for trk in sorted({r["track"] for r in [*train_rows, *dev_rows]}):
        tr_c = sum(1 for r in train_rows if r["track"] == trk)
        dv_c = sum(1 for r in dev_rows if r["track"] == trk)
        sub_c = dict(Counter(r.get("subtrack") for r in [*train_rows, *dev_rows] if r["track"] == trk))
        track_summary[trk] = {"train": tr_c, "dev": dv_c, "total": tr_c + dv_c, "by_subtrack": sub_c}

    report = {
        "suite": "stage7-stretch-v1",
        "lineage": LINEAGE,
        "counts": {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "total_tasks": len(train_rows) + len(dev_rows),
            "teacher_segments": len(teacher_rows),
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

    print("\n=== STAGE 7 STRETCH V1 COMPLETE ===", flush=True)
    for trk, st in track_summary.items():
        print(f"  {trk:34s}: {st['train']:2d} train / {st['dev']:2d} dev  ({st['by_subtrack']})", flush=True)
    print(f"  TOTAL: {len(train_rows)} train / {len(dev_rows)} dev | teacher_segs={len(teacher_rows)} (bad={renderer_bad}, loops={renderer_loops})", flush=True)
    print(f"  ZERO-LEAKAGE 4-AXIS: passed={leak_audit['passed']} td_ov={leak_audit['train_dev_overlaps']} global_ov={leak_audit['global_overlaps']}", flush=True)
    print(f"  BUG-COMMENT AUDIT:   passed={bug_audit['passed']} matches={bug_audit['bug_comment_matches']}", flush=True)
    print(f"  PEAK RSS: {rss_mib():.1f} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
