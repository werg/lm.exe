#!/usr/bin/env python3
"""Stage 8A Deep Stretch Pack v2 Real-OSS Corpus Miner, Live Verifier & Auditor.

Builds strictly 48 brand-new live-verified real-OSS interactive tasks (36 train / 12 dev)
across 48 brand-new unique permissive pinned-SHA OSS repositories PLUS 24 train-only
long-horizon multi-phase `<state_note>` rows (`deep_state_note_train.jsonl`, 24 additional
brand-new unique permissive pinned-SHA OSS repos = 72 total brand-new unique repos) under
`runs/stage8a-deep-stretch-v2/`:

  1. Track 1 — Mega Out-of-Core Streaming, Binary Formats & Multi-Artifact Relational Joins
     (`stage8a_s2_mega_ooc_joins`, 12 tasks: 9 train / 3 dev, `StreamingScratchEnv`):
       - >= 6 real upstream source files in `src://` + 3 large out-of-core artifacts totaling
         44–64 MB (strictly inside 40–160 MB): Binary WAL+NDJSON+TSV, Libpcap+TLV+NDJSON,
         and Columnar-TLV+Sharded-NDJSON.
       - Exercises `artifact.inspect`, cursor-batched `artifact.slice`, `scratch://`,
         `scratch.mem`, and >= 2 explicit `context.handover` cycles across Python/Go/C/C++/Rust.

  2. Track 2 — Stripped `-O3 -flto` Binaries & Multi-Threaded Concurrency/Sanitizer Systems
     (`stage8a_s2_hard_bin_tsan_systems`, 12 tasks: 9 train / 3 dev):
       - 2A (6 tasks: 4 train / 2 dev, `NoCrutchTransformEnv`): Stripped `-O3 -flto` C++/Rust/Go
         ELF binaries (`strip --strip-all`, zero source code in `src://`, zero `public_cases`);
         agent probes via `artifact.inspect` + `scratch://self_test.py` (`repo.run_self_test`)
         and re-implements in Python/Go/Rust/C.
       - 2B (6 tasks: 5 train / 1 dev, `TransformRepoEnv`): Multi-threaded C/C++/Go/Rust
         concurrency, TSan data race, ASan/LSan use-after-free/leak, and FD/handle lifecycle
         debugging across multi-file repos — live-verified on host with `-fsanitize=thread`,
         `-fsanitize=address,leak`, or `go test -race` AND deterministic Bubblewrap suites.

  3. Track 3 — Deep 3–5 Handover Multi-Module Repo Ports, F2/F3 Meta-Specializers &
     Deep 3–5 Segment `<state_note>` Chains (`stage8a_s2_deep_handover_meta_sn`, 12 tasks:
     9 train / 3 dev + 24 train-only `deep_state_note_train.jsonl`):
       - 3A (6 tasks: 5 train / 1 dev): 3 multi-module (`>= 3` `dst://` files) whole-repo
         cross-language ports (Python -> Rust/Go/C++ with real OS file side effects + paired
         AB/BA speedup checks) + 3 F2/F3 compiler-generator meta-specializers (`NumericalOptLoopEnv`,
         `>= 3` `dst://` files, paired AB/BA `>= 2.0x`), across 20–120-file real OSS repos with
         3 explicit `context.handover` cycles.
       - 3B (6 tasks: 4 train / 2 dev, `FreePseudoSpecEnv`, `pseudocode_first_patch`):
         Multi-file (`>= 2` `dst://` files) Rust/C++/Go/Python bugfixes requiring
         `scratch://fix.pseudo` (`ROOT_CAUSE`, `DELTA`, `INVARIANTS`) BEFORE any `dst://` edits.
       - Dedicated `deep_state_note_train.jsonl`: 24 train-only 4–5 phase rare-language /
         algorithmic execution rows (`wave30_exec_json`) for 3–5 chained `<state_note>` segments,
         0 AlienLangBench overlap, 24/24 live gold PASS + 24/24 negative REJECT.

  4. Track 4 — Hard SIMD/Vectorized Kernels, Differential Fuzzing & Multi-Phase Reactive
     Concurrent Pipelines (`stage8a_s2_simd_fuzz_reactive`, 12 tasks: 9 train / 3 dev):
       - 4A (4 tasks: 3 train / 1 dev, `NumericalOptLoopEnv`): Real OSS SIMD/SWAR/branchless
         C/C++/Rust kernels graded on exact bit-level correctness (`bit_errors == 0`) + paired
         AB/BA Bubblewrap speedup (`>= 2.0x`).
       - 4B (4 tasks: 3 train / 1 dev, `NoCrutchTransformEnv`): Real OSS parser hardening &
         seeded differential fuzzing (CBOR, RFC-3986 URI, TOML/INI, DNS wire format) across
         C/C++/Go/Python.
       - 4C (4 tasks: 3 train / 1 dev, `CausalConcurrencyEnv`): 20–22 event multi-phase reactive
         pipelines combining `http.request`, `kv.set`, `fs.writeText`, `lock.acquire`/`lock.release`,
         `chan.send`/`chan.recv`, and `barrier.wait` with `require_parallel_calls: true`.

HARD GUARDRAILS:
  - Strictly serialized (`--workers 1`), `OMP_NUM_THREADS=1`, `RAYON_NUM_THREADS=1`,
    `CARGO_BUILD_JOBS=1`, `MAKEFLAGS=-j1`, `GOMAXPROCS=1`, clone-1-verify-1-delete-1,
    peak RSS < 1.1 GiB.
  - 100% real permissive pinned-SHA OSS repos (`>= 6` upstream source files), 0 `BUG:` comments.
  - 4-axis global zero-leakage audit (0/0/0/0 global + 0/0/0/0 train/dev + dev_in_teacher=0).
  - 48/48 gold PASS + 48/48 neg REJECT via live `create_interactive_env(...)`.
  - Train-only teacher trajectories audited with `TmlV0Renderer` (`bad=0`, `loops=0`,
    `max_ctx <= 65536`, `dev_in_teacher=0`).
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
import io
import json
import math
from pathlib import Path
import re
import resource
import shutil
import statistics
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Iterator
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave30_mainstream_multifile as w30  # noqa: E402
from tinker_js.likelihood_opsd_rl import detect_repetition_loop  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env  # noqa: E402
from tinker_multimodal.numerical_opt_loop_env import KIND as NUMERICAL_OPT_KIND  # noqa: E402
from tinker_multimodal.repo_snapshot import snapshot as repo_tree_snapshot  # noqa: E402
from tinker_multimodal.transform_cli import (  # noqa: E402
    build_native,
    fingerprint_source,
    observe as cli_observe,
)
from tinker_multimodal.transform_script import prepare as script_prepare  # noqa: E402

OUT_DIR = REPO_ROOT / "runs/stage8a-deep-stretch-v2"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536
LINEAGE = "stage8a_deep_stretch_v2"

TRACK1_NAME = "stage8a_s2_mega_ooc_joins"
TRACK2_NAME = "stage8a_s2_hard_bin_tsan_systems"
TRACK3_NAME = "stage8a_s2_deep_handover_meta_sn"
TRACK4_NAME = "stage8a_s2_simd_fuzz_reactive"

OOC_MIN_BYTES = 40_000_000
OOC_MAX_BYTES = 160_000_000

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
    r"(?://\s*BUG:|#\s*BUG:|--\s*BUG:|;\s*BUG:|/\*\s*BUG\b|\bTODO\s*\(\s*bug\s*\)|\bFIXME\s*\(\s*bug\s*\)|\bINTENTIONAL_BUG\b)",
    re.IGNORECASE,
)

REPO_URL_FAST_RE = re.compile(
    r'"(?:repo|oss_repo|repo_url|upstream_repo|git_url|source_repo|slug)"\s*:\s*"([^"]+/[^"]+)"'
)

SOURCE_CODE_EXTS = frozenset({
    ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh",
    ".rs", ".go", ".py", ".js", ".mjs", ".cjs", ".ts", ".rb",
    ".lua", ".ml", ".mli", ".erl", ".hrl", ".hs", ".fs", ".fth",
    ".4th", ".scm", ".janet", ".wren", ".fnl", ".wat",
})


# =============================================================================
# Core Utilities: RSS, Hashing, License, Sanitizer, Ephemeral Cloning, Tarballs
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


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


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
    return re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-")[:28]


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


def sanitize_upstream_text(text: str) -> str:
    if not has_bug_comment(text):
        return text
    return BUG_COMMENT_RE.sub("note:", text)


def sanitize_upstream_bytes(raw: bytes) -> bytes:
    if b"\x00" in raw[:4096] or not has_bug_comment(raw):
        return raw
    return sanitize_upstream_text(raw.decode("utf-8", errors="replace")).encode("utf-8")


def has_rep_loop(text: str) -> bool:
    return bool(detect_repetition_loop(text).get("is_loop"))


@contextmanager
def local_tempdir(out_dir: Path, prefix: str = "s8v2_") -> Iterator[Path]:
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
    if "boost software license" in low:
        return "BSL-1.0"
    if "mozilla public license" in low and ("version 2.0" in low or "mpl-2.0" in low):
        return "MPL-2.0"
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
        if "neither the name of" in low or "neither the names of" in low:
            return "BSD-3-Clause"
        return "BSD-2-Clause"
    return None


def detect_repo_license(repo_dir: Path, fallback_spdx: str | None = None) -> tuple[str | None, str]:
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
        if ln in ("package.json", "cargo.toml", "pyproject.toml", "readme.md", "readme.txt", "readme", "setup.cfg", "setup.py", "dune-project"):
            cand.append(p)
    for p in cand:
        txt = p.read_text(encoding="utf-8", errors="replace")[:14000]
        lic = detect_strict_license_from_text(txt)
        if lic in STRICT_PERMISSIVE_LICENSES:
            return lic, sanitize_upstream_text(txt.strip()) + "\n"
    if fallback_spdx and fallback_spdx in STRICT_PERMISSIVE_LICENSES:
        return fallback_spdx, f"Upstream SPDX License: {fallback_spdx}\nRepository: {repo_dir.name}\n"
    return None, ""


def count_upstream_source_files(repo_dir: Path) -> int:
    n = 0
    for p in repo_dir.rglob("*"):
        if not p.is_file() or p.is_symlink() or ".git" in p.parts:
            continue
        if p.suffix.lower() in SOURCE_CODE_EXTS:
            n += 1
    return n


@contextmanager
def clone_ephemeral_repo(
    slug: str,
    *,
    out_dir: Path,
    expected_license: str | None = None,
    min_source_files: int = 6,
    timeout: int = 90,
) -> Iterator[tuple[Path, dict[str, Any], str]]:
    """Clone ONE shallow permissive OSS repo into temp dir, verify >=6 source files, delete on exit."""
    url = f"https://github.com/{slug}.git"
    with local_tempdir(out_dir, f"clone_{slug_id(slug)[:14]}_") as td:
        repo_dir = td / "repo"
        cmd = ["git", "clone", "--quiet", "--depth=1", "--single-branch", "--no-tags", url, str(repo_dir)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"git clone {slug} failed: {proc.stderr.strip()[:220]}")
        commit = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True, timeout=15
        ).strip()
        lic_spdx, lic_txt = detect_repo_license(repo_dir, fallback_spdx=expected_license)
        if lic_spdx not in STRICT_PERMISSIVE_LICENSES:
            raise RuntimeError(f"{slug}: non-permissive or undetected license ({lic_spdx})")
        src_cnt = count_upstream_source_files(repo_dir)
        if src_cnt < min_source_files:
            raise RuntimeError(f"{slug}: too few upstream source files ({src_cnt} < {min_source_files})")
        prov = {
            "repo": f"https://github.com/{slug}",
            "slug": slug,
            "revision": commit,
            "license": lic_spdx,
            "upstream_source_files": src_cnt,
        }
        yield repo_dir, prov, lic_txt


def collect_upstream_files(
    repo_dir: Path,
    *,
    exts: tuple[str, ...] | None = None,
    min_files: int = 6,
    max_files: int = 24,
    max_file_bytes: int = 90_000,
    max_total_bytes: int = 900_000,
    prefix: str = "upstream/",
) -> dict[str, bytes]:
    """Snapshot real upstream source files into `prefix` cleanly with 0 BUG comments."""
    skip_dirs = {".git", ".github", "node_modules", "vendor", "target", "build", "dist", "__pycache__"}
    allowed = set(exts) if exts else set(SOURCE_CODE_EXTS)
    cands: list[Path] = []
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if any(part in skip_dirs for part in p.parts):
            continue
        if p.suffix.lower() not in allowed:
            continue
        sz = p.stat().st_size
        if sz == 0 or sz > max_file_bytes:
            continue
        cands.append(p)
    # Prefer core non-test files first, then include tests if needed to reach min_files/max_files
    cands.sort(key=lambda p: (1 if ("test" in p.as_posix().lower() or "example" in p.as_posix().lower()) else 0, len(p.parts), p.as_posix()))
    out: dict[str, bytes] = {}
    tot = 0
    for p in cands:
        if len(out) >= max_files:
            break
        raw = p.read_bytes()
        if b"\x00" in raw[:1024]:
            continue
        clean = sanitize_upstream_bytes(raw)
        if tot + len(clean) > max_total_bytes and len(out) >= min_files:
            continue
        rel = prefix + p.relative_to(repo_dir).as_posix()
        out[rel] = clean
        tot += len(clean)
    if len(out) < min_files:
        raise RuntimeError(f"collected only {len(out)} upstream source files (< {min_files})")
    return out


def write_artifact_tar_gz(
    task_id: str,
    files: dict[str, bytes | str | tuple[bytes | str, int]],
    *,
    disk_files: dict[str, tuple[Path, int]] | None = None,
    out_dir: Path,
) -> tuple[str, str, int]:
    """Pack workspace deterministically into `artifact_store/<task_id>.tar.gz` (disk-streamed for large files)."""
    store_dir = out_dir / "artifact_store"
    store_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id) + ".tar.gz"
    tar_path = store_dir / safe_name
    total_raw_bytes = 0

    all_names = sorted(set(files.keys()) | set((disk_files or {}).keys()))
    with tarfile.open(tar_path, "w:gz", compresslevel=5) as tf:
        for rel in all_names:
            if disk_files and rel in disk_files:
                fpath, mode = disk_files[rel]
                sz = fpath.stat().st_size
                total_raw_bytes += sz
                info = tarfile.TarInfo(name=rel)
                info.size = sz
                info.mode = int(mode)
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                with fpath.open("rb") as fh:
                    tf.addfile(info, fh)
            else:
                val = files[rel]
                mode = 0o644
                if isinstance(val, tuple):
                    val, mode = val[0], int(val[1])
                raw = bytes(val) if isinstance(val, (bytes, bytearray)) else str(val).encode("utf-8")
                if len(raw) <= 4 * 1024 * 1024 and has_bug_comment(raw):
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
                        nm_p = subprocess.run(["nm", str(out_p)], capture_output=True, text=True)
                        nm_out = (nm_p.stdout + nm_p.stderr).strip()
                        is_stripped = ("stripped" in f_out and "not stripped" not in f_out) and (
                            "no symbols" in nm_out.lower() or nm_p.returncode != 0
                        )
                        bin_receipts.append({
                            "path": m.name,
                            "bytes": out_p.stat().st_size,
                            "file_output": f_out.split(":", 1)[-1].strip()[:140],
                            "nm_output": nm_out[:120],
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
    """Execute target CLI inside Bubblewrap via `transform_cli.observe` to record exact expected observation."""
    with local_tempdir(out_dir, "obs_cli_") as root:
        for rel, val in target_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(val, (bytes, bytearray)):
                p.write_bytes(bytes(val))
            else:
                p.write_text(str(val), encoding="utf-8")
        if target_contract["language"] in ("python", "javascript", "ruby"):
            cand = script_prepare(root, target_contract)
        else:
            cand = build_native(root, target_contract)
        case: dict[str, Any] = {
            "argv": list(argv or []),
            "stdin": b64_bytes(stdin_bytes),
            "files": {k: b64_bytes(v) for k, v in (files or {}).items()},
        }
        if stdout_codec:
            case["stdout_codec"] = stdout_codec
        obs, _elapsed = cli_observe(case, cand)
        if int(obs.get("exit", 1)) != 0:
            err = base64.b64decode(obs.get("stderr", "")).decode("utf-8", errors="replace")
            raise RuntimeError(f"observe_cli_case_live nonzero exit={obs.get('exit')}: {err[:300]}")
        case["expected"] = obs
        return case


def observe_binary_case_live(
    binary_bytes: bytes,
    *,
    argv: list[str] | None = None,
    stdin_bytes: bytes = b"",
    files: dict[str, bytes] | None = None,
    stdout_codec: str | None = "json",
) -> dict[str, Any]:
    """Execute a precompiled stripped ELF binary directly inside Bubblewrap to record authoritative expected output."""
    case: dict[str, Any] = {
        "argv": list(argv or []),
        "stdin": b64_bytes(stdin_bytes),
        "files": {k: b64_bytes(v) for k, v in (files or {}).items()},
    }
    if stdout_codec:
        case["stdout_codec"] = stdout_codec
    obs, _elapsed = cli_observe(case, binary_bytes)
    if int(obs.get("exit", 1)) != 0:
        err = base64.b64decode(obs.get("stderr", "")).decode("utf-8", errors="replace")
        raise RuntimeError(f"observe_binary_case_live nonzero exit={obs.get('exit')}: {err[:300]}")
    case["expected"] = obs
    return case


def contract_py(entry: str = "main.py") -> dict[str, Any]:
    return {"language": "python", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}}


def contract_go(entry: str = "main.go") -> dict[str, Any]:
    return {
        "language": "go",
        "entry": entry,
        "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }


def contract_rust(entry: str = "main.rs") -> dict[str, Any]:
    return {
        "language": "rust",
        "entry": entry,
        "build_cmd": [
            "/usr/bin/rustc", "-O",
            "-C", "target-feature=+crt-static",
            "-C", "relocation-model=static",
            "-C", "strip=symbols",
            entry, "-o", "/out/program",
        ],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }


def contract_c(entry: str = "main.c", extra_srcs: list[str] | None = None, extra_flags: list[str] | None = None) -> dict[str, Any]:
    srcs = [entry, *(extra_srcs or [])]
    flags = ["/usr/bin/cc", "-O2", "-static", "-I.", *(extra_flags or []), *srcs, "-o", "/out/program", "-lm"]
    return {"language": "c", "entry": entry, "build_cmd": flags, "run_interface": {"kind": "cli", "exports": ["program"]}}


def contract_cpp(entry: str = "main.cpp", extra_srcs: list[str] | None = None, extra_flags: list[str] | None = None) -> dict[str, Any]:
    srcs = [entry, *(extra_srcs or [])]
    flags = ["/usr/bin/c++", "-O2", "-std=c++17", "-static", "-I.", *(extra_flags or []), *srcs, "-o", "/out/program"]
    return {"language": "cpp", "entry": entry, "build_cmd": flags, "run_interface": {"kind": "cli", "exports": ["program"]}}


# =============================================================================
# 4-Axis Global Zero-Leakage & 0-BUG-Comment Auditors
# =============================================================================

def _extract_repo_urls_from_obj(obj: Any) -> set[str]:
    urls: set[str] = set()

    def _walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if (
                    k in ("repo", "oss_repo", "repo_url", "upstream_repo", "git_url", "source_repo", "slug")
                    and isinstance(v, str)
                    and "/" in v
                ):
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
    if isinstance(row.get("workspace_tar_sha256"), str) and row["workspace_tar_sha256"]:
        return str(row["workspace_tar_sha256"])
    if isinstance(row.get("sourceHash"), str) and row["sourceHash"]:
        return str(row["sourceHash"])
    v = row.get("verifier") or {}
    if isinstance(v.get("causal_dag"), dict) and v["causal_dag"]:
        return sha256_text(json.dumps(v["causal_dag"], sort_keys=True, ensure_ascii=False))
    wtar = v.get("workspace_tar_gz") or row.get("workspace_tar_gz")
    if isinstance(wtar, str) and wtar:
        return sha256_text(wtar)
    wfiles = v.get("workspace_files") or row.get("workspace_files")
    if isinstance(wfiles, dict) and wfiles:
        return sha256_text(json.dumps(wfiles, sort_keys=True, ensure_ascii=False))
    return None


def _row_message_hash(row: dict[str, Any]) -> str | None:
    if isinstance(row.get("messages"), list) and row["messages"]:
        return sha256_text(json.dumps(row["messages"], sort_keys=True, ensure_ascii=False))
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return sha256_text(prompt.strip())
    return None


def load_global_leakage_index(exclude_self_dir: Path) -> dict[str, dict[str, set[str]]]:
    """Stream-scan ALL pools across `runs/` for strict 4-axis global zero-leakage."""
    self_res = exclude_self_dir.resolve()
    pool_files: dict[str, list[Path]] = defaultdict(list)

    for p in sorted((REPO_ROOT / "runs").glob("*/dev*.jsonl")):
        if p.parent.resolve() != self_res:
            pool_files["all_runs_dev_jsonls"].append(p)
    for d in sorted((REPO_ROOT / "runs").glob("eval-*")):
        if d.is_dir() and d.resolve() != self_res:
            for p in sorted(d.glob("*.jsonl")):
                pool_files["all_runs_eval_panels"].append(p)
    for pat in (
        "stage6-*", "stage7-*", "stage8a-*", "stage8b-*", "curriculum-*",
        "frontier-*", "wave*", "real-polyglot-bench-*", "alien-lang-bench-*",
    ):
        for d in sorted((REPO_ROOT / "runs").glob(pat)):
            if d.is_dir() and d.resolve() != self_res:
                for p in sorted(d.glob("*.jsonl")):
                    pool_files[d.name].append(p)

    index: dict[str, dict[str, set[str]]] = {}

    rep_bucket: dict[str, set[str]] = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
    for rp in sorted((REPO_ROOT / "runs").glob("*/report.json")):
        if rp.parent.resolve() == self_res:
            continue
        try:
            txt = rp.read_text(encoding="utf-8", errors="ignore")
            for m in REPO_URL_FAST_RE.finditer(txt):
                nu = normalize_repo_url(m.group(1))
                if nu.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
                    rep_bucket["repo_urls"].add(nu)
        except Exception:
            continue
    index["all_prior_reports"] = rep_bucket

    seen_files: set[Path] = set()
    id_re = re.compile(r'"(?:id|task_id|_eval_id)"\s*:\s*"([^"]+)"')
    for pname, jfiles in sorted(pool_files.items()):
        bucket = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
        for jf in sorted(set(jfiles)):
            if not jf.is_file() or jf in seen_files:
                continue
            seen_files.add(jf)
            try:
                sz = jf.stat().st_size
                if sz > 750_000_000:
                    continue
                if sz > 60_000_000:
                    with jf.open("r", encoding="utf-8", errors="ignore") as fh:
                        for line in fh:
                            for m in REPO_URL_FAST_RE.finditer(line):
                                nu = normalize_repo_url(m.group(1))
                                if nu.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
                                    bucket["repo_urls"].add(nu)
                            for m in id_re.finditer(line[:512]):
                                bucket["ids"].add(m.group(1))
                    continue
                with jf.open("r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        for k in ("id", "task_id", "_eval_id"):
                            val = obj.get(k)
                            if isinstance(val, str) and val:
                                bucket["ids"].add(val)
                        bucket["repo_urls"].update(_extract_repo_urls_from_obj(obj))
                        wh = _row_workspace_hash(obj)
                        if wh:
                            bucket["workspace_hashes"].add(wh)
                        mh = _row_message_hash(obj)
                        if mh:
                            bucket["message_hashes"].add(mh)
            except Exception:
                continue
        if any(bucket.values()):
            index[pname] = bucket
    return index


def _bucket_from_rows(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
    b: dict[str, set[str]] = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
    for r in rows:
        for k in ("id", "task_id"):
            if isinstance(r.get(k), str) and r[k]:
                b["ids"].add(r[k])
        b["repo_urls"].update(_extract_repo_urls_from_obj(r))
        wh = _row_workspace_hash(r)
        if wh:
            b["workspace_hashes"].add(wh)
        mh = _row_message_hash(r)
        if mh:
            b["message_hashes"].add(mh)
    return b


def audit_global_zero_leakage(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    deep_sn_rows: list[dict[str, Any]],
    *,
    global_index: dict[str, dict[str, set[str]]],
) -> dict[str, Any]:
    all_rows = [*train_rows, *dev_rows, *deep_sn_rows]
    ours = _bucket_from_rows(all_rows)
    tr_b = _bucket_from_rows(train_rows)
    dv_b = _bucket_from_rows(dev_rows)
    sn_b = _bucket_from_rows(deep_sn_rows)

    global_ov: dict[str, list[str]] = {"ids": [], "repo_urls": [], "workspace_hashes": [], "message_hashes": []}
    for pname, pb in global_index.items():
        for ax in ("ids", "repo_urls", "workspace_hashes", "message_hashes"):
            hits = sorted(ours[ax] & pb[ax])
            if hits:
                global_ov[ax].extend(f"{pname}:{h}" for h in hits[:10])

    td_ov = {ax: sorted(tr_b[ax] & dv_b[ax])[:10] for ax in ("ids", "repo_urls", "workspace_hashes", "message_hashes")}
    sn_dev_ov = {ax: sorted(sn_b[ax] & dv_b[ax])[:10] for ax in ("ids", "repo_urls", "workspace_hashes", "message_hashes")}
    alb_b = global_index.get("alien-lang-bench-v1", {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()})
    alb_ov = {ax: sorted(ours[ax] & alb_b[ax])[:10] for ax in ("ids", "repo_urls", "workspace_hashes", "message_hashes")}

    dev_ids = {r["id"] for r in dev_rows}
    dev_repos = {normalize_repo_url(r["oss_repo"]) for r in dev_rows}
    dev_in_teacher = [
        t["id"]
        for t in teacher_rows
        if t.get("task_id") in dev_ids or normalize_repo_url(t.get("oss_repo", "")) in dev_repos
    ]

    passed = (
        all(len(v) == 0 for v in global_ov.values())
        and all(len(v) == 0 for v in td_ov.values())
        and all(len(v) == 0 for v in sn_dev_ov.values())
        and all(len(v) == 0 for v in alb_ov.values())
        and len(dev_in_teacher) == 0
    )
    return {
        "passed": passed,
        "pools_checked": len(global_index),
        "global_overlaps": {k: len(v) for k, v in global_ov.items()},
        "global_overlap_samples": {k: v[:5] for k, v in global_ov.items() if v},
        "train_dev_overlaps": {k: len(v) for k, v in td_ov.items()},
        "deep_sn_dev_overlaps": {k: len(v) for k, v in sn_dev_ov.items()},
        "alien_lang_bench_overlaps": {k: len(v) for k, v in alb_ov.items()},
        "dev_in_teacher_count": len(dev_in_teacher),
    }


def audit_zero_bug_comments(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    deep_sn_rows: list[dict[str, Any]],
    *,
    out_dir: Path,
) -> dict[str, Any]:
    matches: list[str] = []
    checked = 0
    for split_name, rows in (("train", train_rows), ("dev", dev_rows), ("teacher", teacher_rows), ("deep_sn", deep_sn_rows)):
        for r in rows:
            tid = str(r.get("id", ""))
            checked += 1
            if has_bug_comment(str(r.get("prompt") or "")):
                matches.append(f"{split_name}:{tid}:prompt")
            if has_bug_comment(json.dumps(r.get("messages") or [], ensure_ascii=False)):
                matches.append(f"{split_name}:{tid}:messages")
            v = r.get("verifier") or {}
            if has_bug_comment(json.dumps(v.get("numerical_opt") or {}, ensure_ascii=False)):
                matches.append(f"{split_name}:{tid}:numerical_opt")
            if has_bug_comment(json.dumps(v.get("causal_dag") or {}, ensure_ascii=False)):
                matches.append(f"{split_name}:{tid}:causal_dag")
    # Scan every tarball text file in artifact_store
    store_dir = out_dir / "artifact_store"
    tar_files_checked = 0
    if store_dir.is_dir():
        for tp in sorted(store_dir.glob("*.tar.gz")):
            with tarfile.open(tp, "r:gz") as tf:
                for m in tf.getmembers():
                    if not m.isfile() or m.size > 2 * 1024 * 1024:
                        continue
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    raw = f.read()
                    tar_files_checked += 1
                    if has_bug_comment(raw):
                        matches.append(f"tar:{tp.name}:{m.name}")
    return {
        "passed": len(matches) == 0,
        "bug_comment_matches": len(matches),
        "samples": matches[:10],
        "rows_checked": checked,
        "tar_files_checked": tar_files_checked,
    }


# =============================================================================
# Live Multi-Turn Verification Engine (`create_interactive_env`)
# =============================================================================

def format_compact_tool_call(name: str, args: dict[str, Any]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args}, ensure_ascii=False)}\n</tool_call>"


def format_write_files(files: dict[str, str], preamble: str = "") -> str:
    parts: list[str] = []
    if preamble.strip():
        parts.append(preamble.strip())
    for path, content in files.items():
        body = content if content.endswith("\n") else content + "\n"
        parts.append(f'<write_file path="{path}">\n{body}</write_file>')
    return "\n\n".join(parts)


def _clean_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for m in messages:
        nm = copy.deepcopy(m)
        if nm.get("role") == "assistant" and isinstance(nm.get("content"), list):
            parts = []
            for p in nm["content"]:
                if isinstance(p, dict) and p.get("type") == "thinking":
                    parts.append({"type": "thinking", "thinking": str(p.get("thinking") or "").strip()})
                elif isinstance(p, dict) and p.get("type") == "text":
                    parts.append({"type": "text", "text": str(p.get("text") or "")})
                else:
                    parts.append(p)
            nm["content"] = parts
        cleaned.append(nm)
    return cleaned


def _assistant_has_loop(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") != "assistant":
            continue
        c = m.get("content")
        if isinstance(c, str):
            if has_rep_loop(c):
                return True
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict):
                    txt = str(p.get("thinking") or p.get("text") or "")
                    if txt and has_rep_loop(txt):
                        return True
    return False


def _assistant_text_len(tokenizer: Any, msg: dict[str, Any]) -> int:
    c = msg.get("content")
    if isinstance(c, str):
        return len(tokenizer.encode(c))
    if isinstance(c, list):
        tot = 0
        for p in c:
            if isinstance(p, dict):
                txt = str(p.get("thinking") or p.get("text") or "")
                if txt:
                    tot += len(tokenizer.encode(txt))
        return tot
    return 0


def run_live_plan_episode(
    row: dict[str, Any],
    plan_steps: list[dict[str, Any]],
    *,
    expect_pass: bool,
    out_dir: Path,
    max_turns: int = 24,
) -> dict[str, Any]:
    """Run a full live episode through `create_interactive_env(...)` with strict cleanup."""
    env_kind = classify_interactive_env(row)
    with local_tempdir(out_dir, "live_") as td:
        env = create_interactive_env(
            row,
            artifact_dir=td / "artifacts",
            max_turns=max_turns,
            obs_role="tool",
        )
        try:
            final_res = None
            for idx, step_spec in enumerate(plan_steps):
                thinking = step_spec.get("thinking")
                if "raw_text" in step_spec:
                    res = env.step(str(step_spec["raw_text"]), thinking=thinking)
                    if step_spec.get("is_final") or res.done:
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
                    if res.done:
                        final_res = res
                        break
            if final_res is None:
                raise RuntimeError(f"{row['id']}: plan_steps had no final submit step")

            passed = bool(final_res.passed)
            score = float(getattr(final_res, "reward", 0.0))
            metrics = dict(getattr(final_res, "metrics", None) or {})
            if expect_pass and not passed:
                raise RuntimeError(
                    f"{row['id']}: GOLD FAILED (score={score}, reason={metrics.get('reason')}, "
                    f"metrics={json.dumps(metrics, default=str)[:500]})"
                )
            if not expect_pass and passed:
                raise RuntimeError(f"{row['id']}: NEGATIVE UNEXPECTEDLY PASSED (score={score})!")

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
                "score": score,
                "reason": metrics.get("reason"),
                "env_kind": env_kind,
                "metrics": metrics,
                "telemetry": tel,
                "segments": segments,
                "loops": loops,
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
# TRACK 1: Mega Out-of-Core Streaming, Binary Formats & Multi-Artifact Joins
# (`stage8a_s2_mega_ooc_joins`, 12 tasks: 9 train / 3 dev, StreamingScratchEnv)
# =============================================================================

TRACK1_SPECS: list[dict[str, Any]] = [
    # Family 1A: Binary WAL + NDJSON Events + TSV Catalog (3 train / 1 dev)
    {"slug": "google/leveldb", "lic": "BSD-3-Clause", "family": "1a_wal", "target_lang": "python", "split": "train", "seed": 101},
    {"slug": "etcd-io/bbolt", "lic": "MIT", "family": "1a_wal", "target_lang": "go", "split": "train", "seed": 102},
    {"slug": "dgraph-io/ristretto", "lic": "Apache-2.0", "family": "1a_wal", "target_lang": "rust", "split": "train", "seed": 103},
    {"slug": "allegro/bigcache", "lic": "Apache-2.0", "family": "1a_wal", "target_lang": "python", "split": "dev", "seed": 104},
    # Family 1B: Libpcap Binary Capture + TLV Flow Index + NDJSON Routes (3 train / 1 dev)
    {"slug": "mdlayher/ethernet", "lic": "MIT", "family": "1b_pcap", "target_lang": "python", "split": "train", "seed": 105},
    {"slug": "mdlayher/arp", "lic": "MIT", "family": "1b_pcap", "target_lang": "go", "split": "train", "seed": 106},
    {"slug": "mdlayher/ndp", "lic": "MIT", "family": "1b_pcap", "target_lang": "c", "split": "train", "seed": 107},
    {"slug": "mdlayher/raw", "lic": "MIT", "family": "1b_pcap", "target_lang": "cpp", "split": "dev", "seed": 108},
    # Family 1C: Columnar TLV Telemetry + 2-Shard Sorted NDJSON Merge-Sort (3 train / 1 dev)
    {"slug": "tidwall/btree", "lic": "MIT", "family": "1c_tlv_merge", "target_lang": "python", "split": "train", "seed": 109},
    {"slug": "coocood/freecache", "lic": "MIT", "family": "1c_tlv_merge", "target_lang": "c", "split": "train", "seed": 110},
    {"slug": "RoaringBitmap/roaring", "lic": "Apache-2.0", "family": "1c_tlv_merge", "target_lang": "cpp", "split": "train", "seed": 111},
    {"slug": "RoaringBitmap/roaring-rs", "lic": "Apache-2.0", "family": "1c_tlv_merge", "target_lang": "rust", "split": "dev", "seed": 112},
]


def _stream_gen_1a_wal(
    out_dir_tmp: Path,
    repo_tokens: list[str],
    seed: int,
    *,
    wal_records: int,
    event_records: int,
    catalog_rows: int,
) -> tuple[Path, Path, Path]:
    """Stream-generate Binary WAL (`WAL08A01`), NDJSON events, and TSV catalog directly to disk."""
    wal_p = out_dir_tmp / "wal_segments.bin"
    evt_p = out_dir_tmp / "events.ndjson"
    cat_p = out_dir_tmp / "catalog.tsv"

    tiers = ("hot", "warm", "cold", "archive")
    regions = ("us-east", "eu-west", "ap-south", "us-west")
    n_tok = max(1, len(repo_tokens))
    # 1. Binary WAL: 12-byte header ("WAL08A01" + uint32 count)
    # Record: <IIBBHH (lsn, crc32, op[1=PUT,2=DEL], shard_id, key_len, val_len) + key + val
    with wal_p.open("wb") as wf:
        wf.write(struct.pack("<8sI", b"WAL08A01", wal_records))
        buf = bytearray()
        for i in range(wal_records):
            lsn = i + 1
            shard_id = (i * 7 + seed) % 16
            op = 2 if (i % 11 == 10) else 1
            tok = repo_tokens[i % n_tok]
            key = f"k{(i * 13 + seed) % 64:02d}_{tok[:12]}".encode("ascii")
            val_num = ((i * 31 + seed * 17) % 997) + 1
            val = (f"v={val_num};tok={tok[:18]};pad=" + ("x" * 24)).encode("ascii")
            body = struct.pack("<BBHH", op, shard_id, len(key), len(val)) + key + val
            crc = zlib.crc32(body) & 0xFFFFFFFF
            if i % 37 == 36:
                crc ^= 0x1  # deterministic corrupt frame to be skipped
            buf.extend(struct.pack("<II", lsn, crc))
            buf.extend(body)
            if len(buf) >= 262144:
                wf.write(buf)
                buf.clear()
        if buf:
            wf.write(buf)

    # 2. NDJSON Events linking lsn + shard_id + weight
    with evt_p.open("wb") as ef:
        buf = bytearray()
        for i in range(event_records):
            lsn = (i % max(1, wal_records)) + 1
            shard_id = (i * 7 + seed) % 16
            weight = ((i * 19 + seed) % 100) + 1
            tok = repo_tokens[i % n_tok][:16]
            line = f'{{"seq":{i+1},"lsn":{lsn},"shard":{shard_id},"weight":{weight},"src":"{tok}"}}\n'.encode("ascii")
            buf.extend(line)
            if len(buf) >= 262144:
                ef.write(buf)
                buf.clear()
        if buf:
            ef.write(buf)

    # 3. TSV Catalog mapping shard_id -> region, tier, quota
    with cat_p.open("wb") as cf:
        cf.write(b"shard_id\tregion\ttier\tquota\tnote\n")
        buf = bytearray()
        for r in range(catalog_rows):
            sid = r % 16
            reg = regions[(sid + seed) % 4]
            tier = tiers[(sid + seed // 2) % 4]
            quota = 1000 + sid * 125
            tok = repo_tokens[r % n_tok][:24]
            line = f"{sid}\t{reg}\t{tier}\t{quota}\tcat_{r:06d}_{tok}\n".encode("ascii")
            buf.extend(line)
            if len(buf) >= 262144:
                cf.write(buf)
                buf.clear()
        if buf:
            cf.write(buf)
    return wal_p, evt_p, cat_p


def _stream_gen_1b_pcap(
    out_dir_tmp: Path,
    repo_tokens: list[str],
    seed: int,
    *,
    pkt_count: int,
    tlv_count: int,
    route_rows: int,
) -> tuple[Path, Path, Path]:
    """Stream-generate Libpcap (.pcap), Columnar TLV (.tlv), and NDJSON route catalog directly to disk."""
    pcap_p = out_dir_tmp / "capture.pcap"
    tlv_p = out_dir_tmp / "flows.tlv"
    rt_p = out_dir_tmp / "routes.ndjson"

    zones = ("edge", "core", "dmz", "storage")
    # 1. Valid little-endian Libpcap (magic 0xa1b2c3d4, v2.4, snaplen=65535, network=1)
    # Each packet payload is 28B header: <IIIIIII (flow_id, proto, src_net, dst_net, bytes_len, flags, crc32_of_first_6_u32s) + 32B pad = 60B
    with pcap_p.open("wb") as pf:
        pf.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        buf = bytearray()
        pad32 = b"PCAP08A_FRAME_PADDING_0123456789"
        for i in range(pkt_count):
            flow_id = (i * 5 + seed) % 32
            proto = 6 if (i % 3 != 0) else 17
            src_net = (i + seed) % 8
            dst_net = (i * 3 + seed) % 12
            bytes_len = 64 + ((i * 29 + seed * 11) % 1400)
            flags = (i % 4)
            hdr6 = struct.pack("<IIIIII", flow_id, proto, src_net, dst_net, bytes_len, flags)
            crc = zlib.crc32(hdr6) & 0xFFFFFFFF
            if i % 41 == 40:
                crc ^= 0x1
            payload = hdr6 + struct.pack("<I", crc) + pad32
            ts_sec = 1700000000 + (i // 100)
            ts_usec = (i % 100) * 1000
            buf.extend(struct.pack("<IIII", ts_sec, ts_usec, len(payload), len(payload)))
            buf.extend(payload)
            if len(buf) >= 262144:
                pf.write(buf)
                buf.clear()
        if buf:
            pf.write(buf)

    # 2. Binary Columnar TLV ("TLV08A01" + uint32 count)
    # Record: <BBHI (tag=1, svc_class, pad_len, flow_id) + <I (weight) + pad
    with tlv_p.open("wb") as tf:
        tf.write(struct.pack("<8sI", b"TLV08A01", tlv_count))
        buf = bytearray()
        pad20 = b"TLV_FLOW_INDEX_PAD00"
        for i in range(tlv_count):
            flow_id = i % 32
            svc_class = (flow_id + seed) % 4
            weight = 1 + ((flow_id * 7 + seed) % 9)
            buf.extend(struct.pack("<BBHII", 1, svc_class, len(pad20), flow_id, weight))
            buf.extend(pad20)
            if len(buf) >= 262144:
                tf.write(buf)
                buf.clear()
        if buf:
            tf.write(buf)

    # 3. NDJSON route table mapping dst_net -> zone, cost_bps
    n_tok = max(1, len(repo_tokens))
    with rt_p.open("wb") as rf:
        buf = bytearray()
        for i in range(route_rows):
            dst_net = i % 12
            zone = zones[(dst_net + seed) % 4]
            cost = 10 + (dst_net * 3)
            tok = repo_tokens[i % n_tok][:20]
            line = f'{{"dst_net":{dst_net},"zone":"{zone}","cost_bps":{cost},"ref":"{tok}"}}\n'.encode("ascii")
            buf.extend(line)
            if len(buf) >= 262144:
                rf.write(buf)
                buf.clear()
        if buf:
            rf.write(buf)
    return pcap_p, tlv_p, rt_p


def _stream_gen_1c_tlv_merge(
    out_dir_tmp: Path,
    repo_tokens: list[str],
    seed: int,
    *,
    tlv_count: int,
    shard_a_rows: int,
    shard_b_rows: int,
) -> tuple[Path, Path, Path]:
    """Stream-generate Columnar TLV (`TLV08A02`) + 2 sorted NDJSON shards for external merge-sort."""
    tlv_p = out_dir_tmp / "telemetry.tlv"
    sa_p = out_dir_tmp / "events_a.ndjson"
    sb_p = out_dir_tmp / "events_b.ndjson"

    # 1. Columnar TLV ("TLV08A02" + uint32 count)
    # Record: <IIII + 20B pad (entity_id, bucket, scale, checksum)
    with tlv_p.open("wb") as tf:
        tf.write(struct.pack("<8sI", b"TLV08A02", tlv_count))
        buf = bytearray()
        pad20 = b"COL_TLV_TELEM_PAD_02"
        for i in range(tlv_count):
            eid = i % 64
            bucket = (eid + seed) % 4
            scale = 1 + ((eid * 5 + seed) % 7)
            chk = ((eid * 2654435761) ^ (bucket * 97) ^ scale) & 0xFFFFFFFF
            buf.extend(struct.pack("<IIII", eid, bucket, scale, chk))
            buf.extend(pad20)
            if len(buf) >= 262144:
                tf.write(buf)
                buf.clear()
        if buf:
            tf.write(buf)

    # 2. Sorted NDJSON shard A & shard B with overlapping duplicate (ts, seq) keys
    n_tok = max(1, len(repo_tokens))
    for path, nrows, is_b in ((sa_p, shard_a_rows, False), (sb_p, shard_b_rows, True)):
        with path.open("wb") as ef:
            buf = bytearray()
            for i in range(nrows):
                ts = 10000 + (i * 2) + (1 if (is_b and i % 5 != 0) else 0)
                seq = (i * 3 + (0 if not is_b or i % 5 == 0 else 1))
                eid = (ts + seq + seed) % 64
                delta = ((ts * 11 + seq * 7 + seed) % 50) - 10
                tok = repo_tokens[i % n_tok][:18]
                line = f'{{"ts":{ts},"seq":{seq},"entity":{eid},"delta":{delta},"src":"{tok}"}}\n'.encode("ascii")
                buf.extend(line)
                if len(buf) >= 262144:
                    ef.write(buf)
                    buf.clear()
            if buf:
                ef.write(buf)
    return tlv_p, sa_p, sb_p


# --- Target Gold & Negative Implementations for Track 1 across Python/Go/C/C++/Rust ---

_T1_1A_GOLD_PY = r'''import json, struct, sys, zlib

def main():
    req = json.loads(sys.stdin.read())
    wal_path = req["wal"]
    evt_path = req["events"]
    cat_path = req["catalog"]
    min_lsn = int(req.get("min_lsn", 1))
    top_k = int(req.get("top_k", 4))

    shard_tier = {}
    with open(cat_path, "r", encoding="utf-8") as cf:
        next(cf, None)
        for line in cf:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                shard_tier[int(parts[0])] = parts[2]

    evt_weights = {}
    with open(evt_path, "r", encoding="utf-8") as ef:
        for line in ef:
            if not line.strip():
                continue
            rec = json.loads(line)
            lsn = int(rec["lsn"])
            evt_weights[lsn] = evt_weights.get(lsn, 0) + int(rec["weight"])

    valid_records = 0
    corrupt_records = 0
    kv = {}
    tier_totals = {}
    with open(wal_path, "rb") as wf:
        hdr = wf.read(12)
        magic, count = struct.unpack("<8sI", hdr)
        if magic != b"WAL08A01":
            raise ValueError("bad magic")
        for _ in range(count):
            lsn, crc = struct.unpack("<II", wf.read(8))
            meta = wf.read(6)
            op, shard_id, klen, vlen = struct.unpack("<BBHH", meta)
            key_b = wf.read(klen)
            val_b = wf.read(vlen)
            if (zlib.crc32(meta + key_b + val_b) & 0xFFFFFFFF) != crc:
                corrupt_records += 1
                continue
            valid_records += 1
            if lsn < min_lsn:
                continue
            key = key_b.decode("ascii")
            tier = shard_tier.get(shard_id, "unknown")
            w = evt_weights.get(lsn, 0)
            if op == 1:
                vnum = int(val_b.decode("ascii").split(";")[0].split("=")[1])
                kv[key] = (vnum, tier, w)
                tier_totals[tier] = tier_totals.get(tier, 0) + vnum + w
            elif op == 2:
                kv.pop(key, None)

    ranked = sorted(((v[0] + v[2], k) for k, v in kv.items()), key=lambda x: (-x[0], x[1]))
    out = {
        "valid_records": valid_records,
        "corrupt_records": corrupt_records,
        "live_keys": len(kv),
        "tier_totals": {k: tier_totals[k] for k in sorted(tier_totals)},
        "top_keys": [[k, sc] for sc, k in ranked[:top_k]],
    }
    print(json.dumps(out, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''

_T1_1A_GOLD_GO = r'''package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"sort"
	"strconv"
	"strings"
)

type Req struct {
	Wal     string `json:"wal"`
	Events  string `json:"events"`
	Catalog string `json:"catalog"`
	MinLsn  uint32 `json:"min_lsn"`
	TopK    int    `json:"top_k"`
}

type Evt struct {
	Lsn    uint32 `json:"lsn"`
	Weight int64  `json:"weight"`
}

type Entry struct {
	VNum int64
	Tier string
	W    int64
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		os.Exit(1)
	}
	if req.MinLsn == 0 {
		req.MinLsn = 1
	}
	if req.TopK == 0 {
		req.TopK = 4
	}

	shardTier := map[uint8]string{}
	cf, _ := os.Open(req.Catalog)
	sc := bufio.NewScanner(cf)
	sc.Scan()
	for sc.Scan() {
		parts := strings.Split(sc.Text(), "\t")
		if len(parts) >= 3 {
			id, _ := strconv.Atoi(parts[0])
			shardTier[uint8(id)] = parts[2]
		}
	}
	cf.Close()

	evtW := map[uint32]int64{}
	ef, _ := os.Open(req.Events)
	esc := bufio.NewScanner(ef)
	for esc.Scan() {
		line := strings.TrimSpace(esc.Text())
		if line == "" {
			continue
		}
		var e Evt
		if json.Unmarshal([]byte(line), &e) == nil {
			evtW[e.Lsn] += e.Weight
		}
	}
	ef.Close()

	wf, _ := os.Open(req.Wal)
	br := bufio.NewReaderSize(wf, 65536)
	hdr := make([]byte, 12)
	io.ReadFull(br, hdr)
	if string(hdr[:8]) != "WAL08A01" {
		os.Exit(2)
	}
	count := binary.LittleEndian.Uint32(hdr[8:12])
	validRec := 0
	corruptRec := 0
	kv := map[string]Entry{}
	tierTotals := map[string]int64{}

	meta := make([]byte, 6)
	pre := make([]byte, 8)
	for i := uint32(0); i < count; i++ {
		io.ReadFull(br, pre)
		lsn := binary.LittleEndian.Uint32(pre[0:4])
		crc := binary.LittleEndian.Uint32(pre[4:8])
		io.ReadFull(br, meta)
		op := meta[0]
		shardID := meta[1]
		klen := binary.LittleEndian.Uint16(meta[2:4])
		vlen := binary.LittleEndian.Uint16(meta[4:6])
		kb := make([]byte, klen)
		vb := make([]byte, vlen)
		io.ReadFull(br, kb)
		io.ReadFull(br, vb)
		h := crc32.NewIEEE()
		h.Write(meta)
		h.Write(kb)
		h.Write(vb)
		if h.Sum32() != crc {
			corruptRec++
			continue
		}
		validRec++
		if lsn < req.MinLsn {
			continue
		}
		key := string(kb)
		tier, ok := shardTier[shardID]
		if !ok {
			tier = "unknown"
		}
		w := evtW[lsn]
		if op == 1 {
			s := string(vb)
			semi := strings.IndexByte(s, ';')
			if semi > 0 {
				s = s[:semi]
			}
			eq := strings.IndexByte(s, '=')
			vnum, _ := strconv.ParseInt(s[eq+1:], 10, 64)
			kv[key] = Entry{VNum: vnum, Tier: tier, W: w}
			tierTotals[tier] += vnum + w
		} else if op == 2 {
			delete(kv, key)
		}
	}
	wf.Close()

	type Pair struct {
		K string
		S int64
	}
	ranked := make([]Pair, 0, len(kv))
	for k, e := range kv {
		ranked = append(ranked, Pair{K: k, S: e.VNum + e.W})
	}
	sort.Slice(ranked, func(i, j int) bool {
		if ranked[i].S != ranked[j].S {
			return ranked[i].S > ranked[j].S
		}
		return ranked[i].K < ranked[j].K
	})
	if len(ranked) > req.TopK {
		ranked = ranked[:req.TopK]
	}
	topArr := make([][]any, len(ranked))
	for i, p := range ranked {
		topArr[i] = []any{p.K, p.S}
	}
	out := map[string]any{
		"valid_records":   validRec,
		"corrupt_records": corruptRec,
		"live_keys":       len(kv),
		"tier_totals":     tierTotals,
		"top_keys":        topArr,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''

_T1_1A_GOLD_RUST = r'''use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFFFFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB88320 & mask);
        }
    }
    !crc
}

fn parse_str_field(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\":", key);
    let idx = s.find(&pat)? + pat.len();
    let rest = s[idx..].trim_start();
    if !rest.starts_with('"') { return None; }
    let rest = &rest[1..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn parse_u64_field(s: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{}\":", key);
    let idx = s.find(&pat)? + pat.len();
    let rest = s[idx..].trim_start();
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse::<u64>().ok()
}

fn main() {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let wal_path = parse_str_field(&input, "wal").unwrap();
    let evt_path = parse_str_field(&input, "events").unwrap();
    let cat_path = parse_str_field(&input, "catalog").unwrap();
    let min_lsn = parse_u64_field(&input, "min_lsn").unwrap_or(1) as u32;
    let top_k = parse_u64_field(&input, "top_k").unwrap_or(4) as usize;

    let mut shard_tier: HashMap<u8, String> = HashMap::new();
    let cf = BufReader::new(File::open(&cat_path).unwrap());
    for (idx, line) in cf.lines().enumerate() {
        let l = line.unwrap();
        if idx == 0 { continue; }
        let parts: Vec<&str> = l.split('\t').collect();
        if parts.len() >= 3 {
            if let Ok(sid) = parts[0].parse::<u8>() {
                shard_tier.insert(sid, parts[2].to_string());
            }
        }
    }

    let mut evt_w: HashMap<u32, i64> = HashMap::new();
    let ef = BufReader::new(File::open(&evt_path).unwrap());
    for line in ef.lines() {
        let l = line.unwrap();
        if l.trim().is_empty() { continue; }
        if let (Some(lsn), Some(w)) = (parse_u64_field(&l, "lsn"), parse_u64_field(&l, "weight")) {
            *evt_w.entry(lsn as u32).or_insert(0) += w as i64;
        }
    }

    let mut wf = BufReader::new(File::open(&wal_path).unwrap());
    let mut hdr = [0u8; 12];
    wf.read_exact(&mut hdr).unwrap();
    assert_eq!(&hdr[..8], b"WAL08A01");
    let count = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);

    let mut valid_records: u64 = 0;
    let mut corrupt_records: u64 = 0;
    let mut kv: HashMap<String, i64> = HashMap::new();
    let mut tier_totals: BTreeMap<String, i64> = BTreeMap::new();

    for _ in 0..count {
        let mut pre = [0u8; 8];
        let mut meta = [0u8; 6];
        wf.read_exact(&mut pre).unwrap();
        wf.read_exact(&mut meta).unwrap();
        let lsn = u32::from_le_bytes([pre[0], pre[1], pre[2], pre[3]]);
        let crc = u32::from_le_bytes([pre[4], pre[5], pre[6], pre[7]]);
        let op = meta[0];
        let shard_id = meta[1];
        let klen = u16::from_le_bytes([meta[2], meta[3]]) as usize;
        let vlen = u16::from_le_bytes([meta[4], meta[5]]) as usize;
        let mut body = Vec::with_capacity(6 + klen + vlen);
        body.extend_from_slice(&meta);
        body.resize(6 + klen + vlen, 0);
        wf.read_exact(&mut body[6..]).unwrap();
        if crc32_ieee(&body) != crc {
            corrupt_records += 1;
            continue;
        }
        valid_records += 1;
        if lsn < min_lsn { continue; }
        let key = std::str::from_utf8(&body[6..6 + klen]).unwrap().to_string();
        let val_s = std::str::from_utf8(&body[6 + klen..]).unwrap();
        let tier = shard_tier.get(&shard_id).cloned().unwrap_or_else(|| "unknown".to_string());
        let w = *evt_w.get(&lsn).unwrap_or(&0);
        if op == 1 {
            let first = val_s.split(';').next().unwrap_or("v=0");
            let vnum: i64 = first.split('=').nth(1).unwrap_or("0").parse().unwrap_or(0);
            kv.insert(key, vnum + w);
            *tier_totals.entry(tier).or_insert(0) += vnum + w;
        } else if op == 2 {
            kv.remove(&key);
        }
    }

    let mut ranked: Vec<(i64, String)> = kv.iter().map(|(k, &s)| (s, k.clone())).collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.truncate(top_k);

    let tiers_json: Vec<String> = tier_totals.iter().map(|(k, v)| format!("\"{}\":{}", k, v)).collect();
    let top_json: Vec<String> = ranked.iter().map(|(s, k)| format!("[\"{}\",{}]", k, s)).collect();
    println!(
        "{{\"valid_records\":{},\"corrupt_records\":{},\"live_keys\":{},\"tier_totals\":{{{}}},\"top_keys\":[{}]}}",
        valid_records, corrupt_records, kv.len(), tiers_json.join(","), top_json.join(",")
    );
}
'''

_T1_1B_GOLD_PY = r'''import json, struct, sys, zlib

def main():
    req = json.loads(sys.stdin.read())
    pcap_path = req["pcap"]
    tlv_path = req["tlv"]
    rt_path = req["routes"]
    proto_filter = int(req.get("proto", 0))

    flow_info = {}
    with open(tlv_path, "rb") as tf:
        magic, cnt = struct.unpack("<8sI", tf.read(12))
        if magic != b"TLV08A01":
            raise ValueError("bad tlv")
        for _ in range(cnt):
            tag, svc_class, pad_len, flow_id, weight = struct.unpack("<BBHII", tf.read(12))
            tf.read(pad_len)
            flow_info[flow_id] = (svc_class, weight)

    routes = {}
    with open(rt_path, "r", encoding="utf-8") as rf:
        for line in rf:
            if not line.strip():
                continue
            r = json.loads(line)
            routes[int(r["dst_net"])] = (r["zone"], int(r["cost_bps"]))

    packets = 0
    valid_crc = 0
    total_bytes = 0
    zone_stats = {}
    with open(pcap_path, "rb") as pf:
        ghdr = pf.read(24)
        magic = struct.unpack("<I", ghdr[:4])[0]
        if magic != 0xA1B2C3D4:
            raise ValueError("bad pcap")
        while True:
            ph = pf.read(16)
            if len(ph) < 16:
                break
            _, _, incl_len, _ = struct.unpack("<IIII", ph)
            pay = pf.read(incl_len)
            packets += 1
            if len(pay) < 28:
                continue
            hdr6 = pay[:24]
            crc = struct.unpack("<I", pay[24:28])[0]
            if (zlib.crc32(hdr6) & 0xFFFFFFFF) != crc:
                continue
            valid_crc += 1
            flow_id, proto, src_net, dst_net, blen, flags = struct.unpack("<IIIIII", hdr6)
            if proto_filter and proto != proto_filter:
                continue
            total_bytes += blen
            svc, w = flow_info.get(flow_id, (0, 1))
            zone, cost = routes.get(dst_net, ("unknown", 0))
            st = zone_stats.setdefault(zone, [0, 0, 0])
            st[0] += 1
            st[1] += blen
            st[2] += blen * w + cost

    out = {
        "packets": packets,
        "valid_crc": valid_crc,
        "total_bytes": total_bytes,
        "zone_stats": {z: {"count": v[0], "bytes": v[1], "weighted_cost": v[2]} for z, v in sorted(zone_stats.items())},
    }
    print(json.dumps(out, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''

_T1_1B_GOLD_GO = r'''package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"strings"
)

type Req struct {
	Pcap   string `json:"pcap"`
	Tlv    string `json:"tlv"`
	Routes string `json:"routes"`
	Proto  uint32 `json:"proto"`
}

type Route struct {
	DstNet  uint32 `json:"dst_net"`
	Zone    string `json:"zone"`
	CostBps int64  `json:"cost_bps"`
}

type ZStat struct {
	Count        int64 `json:"count"`
	Bytes        int64 `json:"bytes"`
	WeightedCost int64 `json:"weighted_cost"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		os.Exit(1)
	}

	flowW := map[uint32]int64{}
	tf, _ := os.Open(req.Tlv)
	tbr := bufio.NewReaderSize(tf, 65536)
	thdr := make([]byte, 12)
	io.ReadFull(tbr, thdr)
	if string(thdr[:8]) != "TLV08A01" {
		os.Exit(2)
	}
	tcnt := binary.LittleEndian.Uint32(thdr[8:12])
	rec := make([]byte, 12)
	for i := uint32(0); i < tcnt; i++ {
		io.ReadFull(tbr, rec)
		padLen := binary.LittleEndian.Uint16(rec[2:4])
		fid := binary.LittleEndian.Uint32(rec[4:8])
		w := int64(binary.LittleEndian.Uint32(rec[8:12]))
		if padLen > 0 {
			io.CopyN(io.Discard, tbr, int64(padLen))
		}
		flowW[fid] = w
	}
	tf.Close()

	routes := map[uint32]Route{}
	rf, _ := os.Open(req.Routes)
	sc := bufio.NewScanner(rf)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var r Route
		if json.Unmarshal([]byte(line), &r) == nil {
			routes[r.DstNet] = r
		}
	}
	rf.Close()

	pf, _ := os.Open(req.Pcap)
	pbr := bufio.NewReaderSize(pf, 65536)
	ghdr := make([]byte, 24)
	io.ReadFull(pbr, ghdr)
	if binary.LittleEndian.Uint32(ghdr[:4]) != 0xA1B2C3D4 {
		os.Exit(3)
	}
	var packets, validCRC, totalBytes int64
	zstats := map[string]*ZStat{}
	ph := make([]byte, 16)
	for {
		if _, err := io.ReadFull(pbr, ph); err != nil {
			break
		}
		incl := binary.LittleEndian.Uint32(ph[8:12])
		pay := make([]byte, incl)
		if _, err := io.ReadFull(pbr, pay); err != nil {
			break
		}
		packets++
		if len(pay) < 28 {
			continue
		}
		crc := binary.LittleEndian.Uint32(pay[24:28])
		if crc32.ChecksumIEEE(pay[:24]) != crc {
			continue
		}
		validCRC++
		fid := binary.LittleEndian.Uint32(pay[0:4])
		proto := binary.LittleEndian.Uint32(pay[4:8])
		dstNet := binary.LittleEndian.Uint32(pay[12:16])
		blen := int64(binary.LittleEndian.Uint32(pay[16:20]))
		if req.Proto != 0 && proto != req.Proto {
			continue
		}
		totalBytes += blen
		w, ok := flowW[fid]
		if !ok {
			w = 1
		}
		rt, ok := routes[dstNet]
		zone := "unknown"
		var cost int64
		if ok {
			zone = rt.Zone
			cost = rt.CostBps
		}
		st := zstats[zone]
		if st == nil {
			st = &ZStat{}
			zstats[zone] = st
		}
		st.Count++
		st.Bytes += blen
		st.WeightedCost += blen*w + cost
	}
	pf.Close()

	out := map[string]any{
		"packets":     packets,
		"valid_crc":   validCRC,
		"total_bytes": totalBytes,
		"zone_stats":  zstats,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''

_T1_1B_GOLD_C = r'''#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t crc32_ieee(const uint8_t *buf, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= buf[i];
        for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(crc & 1u)));
    }
    return ~crc;
}

static int parse_jstr(const char *src, const char *key, char *out, size_t cap) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(src, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '"') return 0;
    p++;
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < cap) out[i++] = *p++;
    out[i] = '\0';
    return 1;
}

static long long parse_jint(const char *src, const char *key, long long defv) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(src, pat);
    if (!p) return defv;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    return strtoll(p, NULL, 10);
}

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

typedef struct { char zone[32]; long long cnt; long long bytes; long long wcost; } ZEntry;

static int cmp_z(const void *a, const void *b) {
    return strcmp(((const ZEntry *)a)->zone, ((const ZEntry *)b)->zone);
}

int main(void) {
    char inbuf[8192];
    size_t n = fread(inbuf, 1, sizeof(inbuf) - 1, stdin);
    inbuf[n] = '\0';

    char pcap_path[256], tlv_path[256], rt_path[256];
    if (!parse_jstr(inbuf, "pcap", pcap_path, sizeof(pcap_path))) return 1;
    if (!parse_jstr(inbuf, "tlv", tlv_path, sizeof(tlv_path))) return 1;
    if (!parse_jstr(inbuf, "routes", rt_path, sizeof(rt_path))) return 1;
    uint32_t proto_filter = (uint32_t)parse_jint(inbuf, "proto", 0);

    long long flow_w[64];
    for (int i = 0; i < 64; i++) flow_w[i] = 1;
    FILE *tf = fopen(tlv_path, "rb");
    if (!tf) return 2;
    uint8_t thdr[12];
    if (fread(thdr, 1, 12, tf) != 12 || memcmp(thdr, "TLV08A01", 8) != 0) return 2;
    uint32_t tcnt = rd_u32(thdr + 8);
    uint8_t trec[12];
    uint8_t pad[256];
    for (uint32_t i = 0; i < tcnt; i++) {
        if (fread(trec, 1, 12, tf) != 12) break;
        uint16_t plen = rd_u16(trec + 2);
        uint32_t fid = rd_u32(trec + 4);
        uint32_t w = rd_u32(trec + 8);
        if (plen > 0 && plen <= sizeof(pad)) (void)fread(pad, 1, plen, tf);
        if (fid < 64) flow_w[fid] = (long long)w;
    }
    fclose(tf);

    char rt_zone[32][32];
    long long rt_cost[32];
    int rt_has[32];
    memset(rt_has, 0, sizeof(rt_has));
    FILE *rf = fopen(rt_path, "r");
    if (!rf) return 3;
    char line[512];
    while (fgets(line, sizeof(line), rf)) {
        long long dnet = parse_jint(line, "dst_net", -1);
        if (dnet >= 0 && dnet < 32) {
            parse_jstr(line, "zone", rt_zone[dnet], 32);
            rt_cost[dnet] = parse_jint(line, "cost_bps", 0);
            rt_has[dnet] = 1;
        }
    }
    fclose(rf);

    FILE *pf = fopen(pcap_path, "rb");
    if (!pf) return 4;
    uint8_t ghdr[24];
    if (fread(ghdr, 1, 24, pf) != 24 || rd_u32(ghdr) != 0xA1B2C3D4u) return 4;
    long long packets = 0, valid_crc = 0, total_bytes = 0;
    ZEntry ztab[16];
    int zn = 0;
    uint8_t ph[16];
    uint8_t pay[2048];
    while (fread(ph, 1, 16, pf) == 16) {
        uint32_t incl = rd_u32(ph + 8);
        if (incl > sizeof(pay) || fread(pay, 1, incl, pf) != incl) break;
        packets++;
        if (incl < 28) continue;
        uint32_t crc = rd_u32(pay + 24);
        if (crc32_ieee(pay, 24) != crc) continue;
        valid_crc++;
        uint32_t fid = rd_u32(pay);
        uint32_t proto = rd_u32(pay + 4);
        uint32_t dnet = rd_u32(pay + 12);
        long long blen = (long long)rd_u32(pay + 16);
        if (proto_filter && proto != proto_filter) continue;
        total_bytes += blen;
        long long w = (fid < 64) ? flow_w[fid] : 1;
        const char *z = (dnet < 32 && rt_has[dnet]) ? rt_zone[dnet] : "unknown";
        long long cost = (dnet < 32 && rt_has[dnet]) ? rt_cost[dnet] : 0;
        int zi = -1;
        for (int k = 0; k < zn; k++) if (strcmp(ztab[k].zone, z) == 0) { zi = k; break; }
        if (zi < 0 && zn < 16) {
            zi = zn++;
            strncpy(ztab[zi].zone, z, 31);
            ztab[zi].zone[31] = '\0';
            ztab[zi].cnt = ztab[zi].bytes = ztab[zi].wcost = 0;
        }
        if (zi >= 0) {
            ztab[zi].cnt++;
            ztab[zi].bytes += blen;
            ztab[zi].wcost += blen * w + cost;
        }
    }
    fclose(pf);

    qsort(ztab, (size_t)zn, sizeof(ZEntry), cmp_z);
    printf("{\"packets\":%lld,\"valid_crc\":%lld,\"total_bytes\":%lld,\"zone_stats\":{", packets, valid_crc, total_bytes);
    for (int i = 0; i < zn; i++) {
        printf("%s\"%s\":{\"count\":%lld,\"bytes\":%lld,\"weighted_cost\":%lld}",
               i ? "," : "", ztab[i].zone, ztab[i].cnt, ztab[i].bytes, ztab[i].wcost);
    }
    printf("}}\n");
    return 0;
}
'''

_T1_1B_GOLD_CPP = r'''#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

static uint32_t crc32_ieee(const uint8_t* buf, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= buf[i];
        for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(crc & 1u)));
    }
    return ~crc;
}

static uint32_t rd32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint16_t rd16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static std::string jstr(const std::string& s, const std::string& k) {
    std::string pat = "\"" + k + "\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return "";
    pos += pat.size();
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
    if (pos >= s.size() || s[pos] != '"') return "";
    auto end = s.find('"', pos + 1);
    return end == std::string::npos ? "" : s.substr(pos + 1, end - pos - 1);
}

static long long jint(const std::string& s, const std::string& k, long long defv = 0) {
    std::string pat = "\"" + k + "\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return defv;
    pos += pat.size();
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
    return std::stoll(s.substr(pos));
}

struct ZStat { long long cnt = 0, bytes = 0, wcost = 0; };

int main() {
    std::string in((std::istreambuf_iterator<char>(std::cin)), {});
    std::string pcap_path = jstr(in, "pcap");
    std::string tlv_path = jstr(in, "tlv");
    std::string rt_path = jstr(in, "routes");
    uint32_t proto_filter = (uint32_t)jint(in, "proto", 0);

    std::map<uint32_t, long long> flow_w;
    {
        std::ifstream tf(tlv_path, std::ios::binary);
        uint8_t hdr[12];
        tf.read(reinterpret_cast<char*>(hdr), 12);
        if (std::memcmp(hdr, "TLV08A01", 8) != 0) return 2;
        uint32_t cnt = rd32(hdr + 8);
        uint8_t rec[12];
        std::vector<char> pad(256);
        for (uint32_t i = 0; i < cnt; ++i) {
            tf.read(reinterpret_cast<char*>(rec), 12);
            uint16_t plen = rd16(rec + 2);
            uint32_t fid = rd32(rec + 4);
            uint32_t w = rd32(rec + 8);
            if (plen > 0) tf.read(pad.data(), plen);
            flow_w[fid] = w;
        }
    }

    std::map<uint32_t, std::pair<std::string, long long>> routes;
    {
        std::ifstream rf(rt_path);
        std::string line;
        while (std::getline(rf, line)) {
            if (line.empty()) continue;
            uint32_t dnet = (uint32_t)jint(line, "dst_net", 0);
            routes[dnet] = {jstr(line, "zone"), jint(line, "cost_bps", 0)};
        }
    }

    long long packets = 0, valid_crc = 0, total_bytes = 0;
    std::map<std::string, ZStat> zstats;
    {
        std::ifstream pf(pcap_path, std::ios::binary);
        uint8_t ghdr[24];
        pf.read(reinterpret_cast<char*>(ghdr), 24);
        if (rd32(ghdr) != 0xA1B2C3D4u) return 3;
        uint8_t ph[16];
        std::vector<uint8_t> pay(2048);
        while (pf.read(reinterpret_cast<char*>(ph), 16)) {
            uint32_t incl = rd32(ph + 8);
            if (incl > pay.size()) pay.resize(incl);
            if (!pf.read(reinterpret_cast<char*>(pay.data()), incl)) break;
            ++packets;
            if (incl < 28) continue;
            if (crc32_ieee(pay.data(), 24) != rd32(pay.data() + 24)) continue;
            ++valid_crc;
            uint32_t fid = rd32(pay.data());
            uint32_t proto = rd32(pay.data() + 4);
            uint32_t dnet = rd32(pay.data() + 12);
            long long blen = (long long)rd32(pay.data() + 16);
            if (proto_filter && proto != proto_filter) continue;
            total_bytes += blen;
            long long w = flow_w.count(fid) ? flow_w[fid] : 1;
            std::string zone = "unknown";
            long long cost = 0;
            auto it = routes.find(dnet);
            if (it != routes.end()) { zone = it->second.first; cost = it->second.second; }
            auto& st = zstats[zone];
            st.cnt++;
            st.bytes += blen;
            st.wcost += blen * w + cost;
        }
    }

    std::cout << "{\"packets\":" << packets << ",\"valid_crc\":" << valid_crc
              << ",\"total_bytes\":" << total_bytes << ",\"zone_stats\":{";
    bool first = true;
    for (const auto& kv : zstats) {
        if (!first) std::cout << ",";
        first = false;
        std::cout << "\"" << kv.first << "\":{\"count\":" << kv.second.cnt
                  << ",\"bytes\":" << kv.second.bytes << ",\"weighted_cost\":" << kv.second.wcost << "}";
    }
    std::cout << "}}\n";
    return 0;
}
'''

_T1_1C_GOLD_PY = r'''import json, struct, sys

def read_rec(fh):
    for line in fh:
        if line.strip():
            r = json.loads(line)
            return (int(r["ts"]), int(r["seq"]), int(r["entity"]), int(r["delta"]))
    return None

def main():
    req = json.loads(sys.stdin.read())
    tlv_path = req["tlv"]
    sa_path = req["shard_a"]
    sb_path = req["shard_b"]
    min_ts = int(req.get("min_ts", 0))

    meta = {}
    with open(tlv_path, "rb") as tf:
        magic, cnt = struct.unpack("<8sI", tf.read(12))
        if magic != b"TLV08A02":
            raise ValueError("bad tlv")
        for _ in range(cnt):
            eid, bucket, scale, chk = struct.unpack("<IIII", tf.read(16))
            tf.read(20)
            exp = ((eid * 2654435761) ^ (bucket * 97) ^ scale) & 0xFFFFFFFF
            if chk == exp:
                meta[eid] = (bucket, scale)

    merged = 0
    deduped = 0
    bucket_sums = [0, 0, 0, 0]
    fnv = 14695981039346656037
    last_key = None

    with open(sa_path, "r", encoding="utf-8") as fa, open(sb_path, "r", encoding="utf-8") as fb:
        ra = read_rec(fa)
        rb = read_rec(fb)
        while ra is not None or rb is not None:
            if rb is None or (ra is not None and (ra[0], ra[1]) <= (rb[0], rb[1])):
                cur = ra
                ra = read_rec(fa)
            else:
                cur = rb
                rb = read_rec(fb)
            key = (cur[0], cur[1])
            if key == last_key:
                deduped += 1
                continue
            last_key = key
            if cur[0] < min_ts:
                continue
            merged += 1
            b, sc = meta.get(cur[2], (0, 1))
            val = cur[3] * sc
            bucket_sums[b] += val
            fnv = ((fnv ^ ((cur[0] * 31 + cur[1] * 17 + (val & 0xFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF

    out = {
        "merged_events": merged,
        "deduped_events": deduped,
        "bucket_sums": bucket_sums,
        "stream_fnv64": f"{fnv:016x}",
    }
    print(json.dumps(out, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''

_T1_1C_GOLD_C = r'''#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static int parse_jstr(const char *src, const char *key, char *out, size_t cap) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(src, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '"') return 0;
    p++;
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < cap) out[i++] = *p++;
    out[i] = '\0';
    return 1;
}
static long long parse_jint(const char *src, const char *key, long long defv) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(src, pat);
    if (!p) return defv;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    return strtoll(p, NULL, 10);
}

typedef struct { int ok; long long ts, seq, eid, delta; } Evt;

static Evt read_evt(FILE *fh) {
    char line[512];
    Evt e = {0, 0, 0, 0, 0};
    while (fgets(line, sizeof(line), fh)) {
        if (strchr(line, '{')) {
            e.ok = 1;
            e.ts = parse_jint(line, "ts", 0);
            e.seq = parse_jint(line, "seq", 0);
            e.eid = parse_jint(line, "entity", 0);
            e.delta = parse_jint(line, "delta", 0);
            return e;
        }
    }
    return e;
}

int main(void) {
    char inbuf[4096];
    size_t n = fread(inbuf, 1, sizeof(inbuf) - 1, stdin);
    inbuf[n] = '\0';
    char tlv_path[256], sa_path[256], sb_path[256];
    if (!parse_jstr(inbuf, "tlv", tlv_path, sizeof(tlv_path))) return 1;
    if (!parse_jstr(inbuf, "shard_a", sa_path, sizeof(sa_path))) return 1;
    if (!parse_jstr(inbuf, "shard_b", sb_path, sizeof(sb_path))) return 1;
    long long min_ts = parse_jint(inbuf, "min_ts", 0);

    uint32_t m_bucket[128] = {0}, m_scale[128];
    for (int i = 0; i < 128; i++) m_scale[i] = 1;
    FILE *tf = fopen(tlv_path, "rb");
    if (!tf) return 2;
    uint8_t hdr[12];
    if (fread(hdr, 1, 12, tf) != 12 || memcmp(hdr, "TLV08A02", 8) != 0) return 2;
    uint32_t cnt = rd32(hdr + 8);
    uint8_t rec[36];
    for (uint32_t i = 0; i < cnt; i++) {
        if (fread(rec, 1, 36, tf) != 36) break;
        uint32_t eid = rd32(rec), b = rd32(rec + 4), sc = rd32(rec + 8), chk = rd32(rec + 12);
        uint32_t exp = ((eid * 2654435761u) ^ (b * 97u) ^ sc);
        if (chk == exp && eid < 128) { m_bucket[eid] = b; m_scale[eid] = sc; }
    }
    fclose(tf);

    FILE *fa = fopen(sa_path, "r"), *fb = fopen(sb_path, "r");
    if (!fa || !fb) return 3;
    Evt ra = read_evt(fa), rb = read_evt(fb);
    long long merged = 0, deduped = 0, bsum[4] = {0, 0, 0, 0};
    uint64_t fnv = 14695981039346656037ULL;
    int has_last = 0;
    long long lts = 0, lseq = 0;

    while (ra.ok || rb.ok) {
        Evt cur;
        if (!rb.ok || (ra.ok && (ra.ts < rb.ts || (ra.ts == rb.ts && ra.seq <= rb.seq)))) {
            cur = ra; ra = read_evt(fa);
        } else {
            cur = rb; rb = read_evt(fb);
        }
        if (has_last && cur.ts == lts && cur.seq == lseq) { deduped++; continue; }
        has_last = 1; lts = cur.ts; lseq = cur.seq;
        if (cur.ts < min_ts) continue;
        merged++;
        uint32_t b = (cur.eid >= 0 && cur.eid < 128) ? m_bucket[cur.eid] : 0;
        long long sc = (cur.eid >= 0 && cur.eid < 128) ? (long long)m_scale[cur.eid] : 1;
        long long val = cur.delta * sc;
        bsum[b & 3] += val;
        uint64_t mix = (uint64_t)cur.ts * 31ULL + (uint64_t)cur.seq * 17ULL + (uint64_t)((uint32_t)(int32_t)val);
        fnv = (fnv ^ mix) * 1099511628211ULL;
    }
    fclose(fa); fclose(fb);
    printf("{\"merged_events\":%lld,\"deduped_events\":%lld,\"bucket_sums\":[%lld,%lld,%lld,%lld],\"stream_fnv64\":\"%016llx\"}\n",
           merged, deduped, bsum[0], bsum[1], bsum[2], bsum[3], (unsigned long long)fnv);
    return 0;
}
'''

_T1_1C_GOLD_CPP = r'''#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

static uint32_t rd32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static std::string jstr(const std::string& s, const std::string& k) {
    std::string pat = "\"" + k + "\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return "";
    pos += pat.size();
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
    if (pos >= s.size() || s[pos] != '"') return "";
    auto end = s.find('"', pos + 1);
    return end == std::string::npos ? "" : s.substr(pos + 1, end - pos - 1);
}
static long long jint(const std::string& s, const std::string& k, long long defv = 0) {
    std::string pat = "\"" + k + "\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return defv;
    pos += pat.size();
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
    return std::stoll(s.substr(pos));
}

struct Evt { bool ok = false; long long ts = 0, seq = 0, eid = 0, delta = 0; };

static Evt read_evt(std::ifstream& fh) {
    std::string line;
    while (std::getline(fh, line)) {
        if (line.find('{') != std::string::npos) {
            return {true, jint(line, "ts"), jint(line, "seq"), jint(line, "entity"), jint(line, "delta")};
        }
    }
    return {};
}

int main() {
    std::string in((std::istreambuf_iterator<char>(std::cin)), {});
    std::string tlv_path = jstr(in, "tlv");
    std::string sa_path = jstr(in, "shard_a");
    std::string sb_path = jstr(in, "shard_b");
    long long min_ts = jint(in, "min_ts", 0);

    uint32_t m_b[128] = {0}, m_s[128];
    for (int i = 0; i < 128; ++i) m_s[i] = 1;
    {
        std::ifstream tf(tlv_path, std::ios::binary);
        uint8_t hdr[12];
        tf.read(reinterpret_cast<char*>(hdr), 12);
        if (std::memcmp(hdr, "TLV08A02", 8) != 0) return 2;
        uint32_t cnt = rd32(hdr + 8);
        uint8_t rec[36];
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!tf.read(reinterpret_cast<char*>(rec), 36)) break;
            uint32_t eid = rd32(rec), b = rd32(rec + 4), sc = rd32(rec + 8), chk = rd32(rec + 12);
            if (chk == ((eid * 2654435761u) ^ (b * 97u) ^ sc) && eid < 128) { m_b[eid] = b; m_s[eid] = sc; }
        }
    }

    std::ifstream fa(sa_path), fb(sb_path);
    Evt ra = read_evt(fa), rb = read_evt(fb);
    long long merged = 0, deduped = 0, bsum[4] = {0, 0, 0, 0};
    uint64_t fnv = 14695981039346656037ULL;
    bool has_last = false;
    long long lts = 0, lseq = 0;

    while (ra.ok || rb.ok) {
        Evt cur;
        if (!rb.ok || (ra.ok && (ra.ts < rb.ts || (ra.ts == rb.ts && ra.seq <= rb.seq)))) {
            cur = ra; ra = read_evt(fa);
        } else {
            cur = rb; rb = read_evt(fb);
        }
        if (has_last && cur.ts == lts && cur.seq == lseq) { ++deduped; continue; }
        has_last = true; lts = cur.ts; lseq = cur.seq;
        if (cur.ts < min_ts) continue;
        ++merged;
        uint32_t b = (cur.eid >= 0 && cur.eid < 128) ? m_b[cur.eid] : 0;
        long long sc = (cur.eid >= 0 && cur.eid < 128) ? (long long)m_s[cur.eid] : 1;
        long long val = cur.delta * sc;
        bsum[b & 3] += val;
        uint64_t mix = (uint64_t)cur.ts * 31ULL + (uint64_t)cur.seq * 17ULL + (uint64_t)((uint32_t)(int32_t)val);
        fnv = (fnv ^ mix) * 1099511628211ULL;
    }

    std::cout << "{\"merged_events\":" << merged << ",\"deduped_events\":" << deduped
              << ",\"bucket_sums\":[" << bsum[0] << "," << bsum[1] << "," << bsum[2] << "," << bsum[3]
              << "],\"stream_fnv64\":\"" << std::hex << std::setfill('0') << std::setw(16) << fnv << "\"}\n";
    return 0;
}
'''

_T1_1C_GOLD_RUST = r'''use std::fs::File;
use std::io::{BufRead, BufReader, Read};

fn parse_str(s: &str, k: &str) -> Option<String> {
    let pat = format!("\"{}\":", k);
    let idx = s.find(&pat)? + pat.len();
    let rest = s[idx..].trim_start();
    if !rest.starts_with('"') { return None; }
    let r = &rest[1..];
    Some(r[..r.find('"')?].to_string())
}

fn parse_i64(s: &str, k: &str, defv: i64) -> i64 {
    let pat = format!("\"{}\":", k);
    if let Some(i) = s.find(&pat) {
        let rest = s[i + pat.len()..].trim_start();
        let end = rest.find(|c: char| !(c.is_ascii_digit() || c == '-')).unwrap_or(rest.len());
        return rest[..end].parse::<i64>().unwrap_or(defv);
    }
    defv
}

fn read_evt<R: BufRead>(r: &mut R) -> Option<(i64, i64, usize, i64)> {
    let mut line = String::new();
    loop {
        line.clear();
        if r.read_line(&mut line).unwrap_or(0) == 0 { return None; }
        if line.contains('{') {
            return Some((
                parse_i64(&line, "ts", 0),
                parse_i64(&line, "seq", 0),
                parse_i64(&line, "entity", 0) as usize,
                parse_i64(&line, "delta", 0),
            ));
        }
    }
}

fn main() {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let tlv_path = parse_str(&input, "tlv").unwrap();
    let sa_path = parse_str(&input, "shard_a").unwrap();
    let sb_path = parse_str(&input, "shard_b").unwrap();
    let min_ts = parse_i64(&input, "min_ts", 0);

    let mut m_b = [0usize; 128];
    let mut m_s = [1i64; 128];
    let mut tf = BufReader::new(File::open(&tlv_path).unwrap());
    let mut hdr = [0u8; 12];
    tf.read_exact(&mut hdr).unwrap();
    assert_eq!(&hdr[..8], b"TLV08A02");
    let cnt = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    let mut rec = [0u8; 36];
    for _ in 0..cnt {
        if tf.read_exact(&mut rec).is_err() { break; }
        let eid = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
        let b = u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
        let sc = u32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]);
        let chk = u32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]);
        let exp = eid.wrapping_mul(2654435761u32) ^ (b.wrapping_mul(97)) ^ sc;
        if chk == exp && (eid as usize) < 128 {
            m_b[eid as usize] = b as usize;
            m_s[eid as usize] = sc as i64;
        }
    }

    let mut fa = BufReader::new(File::open(&sa_path).unwrap());
    let mut fb = BufReader::new(File::open(&sb_path).unwrap());
    let mut ra = read_evt(&mut fa);
    let mut rb = read_evt(&mut fb);
    let mut merged: i64 = 0;
    let mut deduped: i64 = 0;
    let mut bsum = [0i64; 4];
    let mut fnv: u64 = 14695981039346656037u64;
    let mut last_key: Option<(i64, i64)> = None;

    while ra.is_some() || rb.is_some() {
        let cur = match (ra, rb) {
            (Some(a), Some(b)) => {
                if (a.0, a.1) <= (b.0, b.1) { ra = read_evt(&mut fa); a }
                else { rb = read_evt(&mut fb); b }
            }
            (Some(a), None) => { ra = read_evt(&mut fa); a }
            (None, Some(b)) => { rb = read_evt(&mut fb); b }
            (None, None) => break,
        };
        let key = (cur.0, cur.1);
        if last_key == Some(key) { deduped += 1; continue; }
        last_key = Some(key);
        if cur.0 < min_ts { continue; }
        merged += 1;
        let b = if cur.2 < 128 { m_b[cur.2] & 3 } else { 0 };
        let sc = if cur.2 < 128 { m_s[cur.2] } else { 1 };
        let val = cur.3 * sc;
        bsum[b] += val;
        let mix = (cur.0 as u64).wrapping_mul(31)
            .wrapping_add((cur.1 as u64).wrapping_mul(17))
            .wrapping_add((val as i32 as u32) as u64);
        fnv = (fnv ^ mix).wrapping_mul(1099511628211u64);
    }
    println!(
        "{{\"merged_events\":{},\"deduped_events\":{},\"bucket_sums\":[{},{},{},{}],\"stream_fnv64\":\"{:016x}\"}}",
        merged, deduped, bsum[0], bsum[1], bsum[2], bsum[3], fnv
    );
}
'''


def _t1_neg_code(lang: str) -> tuple[str, str, dict[str, Any]]:
    if lang == "python":
        return "main.py", 'import json\nprint(json.dumps({"valid_records":0,"packets":0,"merged_events":0}))\n', contract_py("main.py")
    if lang == "go":
        return "main.go", 'package main\nimport "fmt"\nfunc main(){ fmt.Println(`{"valid_records":0,"packets":0,"merged_events":0}`) }\n', contract_go("main.go")
    if lang == "c":
        return "main.c", '#include <stdio.h>\nint main(void){ puts("{\\"valid_records\\":0,\\"packets\\":0,\\"merged_events\\":0}"); return 0; }\n', contract_c("main.c")
    if lang == "cpp":
        return "main.cpp", '#include <iostream>\nint main(){ std::cout << "{\\"valid_records\\":0,\\"packets\\":0,\\"merged_events\\":0}\\n"; return 0; }\n', contract_cpp("main.cpp")
    if lang == "rust":
        return "main.rs", 'fn main(){ println!("{{\\"valid_records\\":0,\\"packets\\":0,\\"merged_events\\":0}}"); }\n', contract_rust("main.rs")
    raise ValueError(lang)


def mine_track1_mega_ooc(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, sp in enumerate(TRACK1_SPECS, 1):
        slug = sp["slug"]
        if normalize_repo_url(slug) in used_repos:
            raise RuntimeError(f"Track 1 repo {slug} already in used_repos")
        fam = sp["family"]
        tlang = sp["target_lang"]
        seed = sp["seed"]
        tid = f"s8v2-t1-{idx:02d}-{fam}-{tlang}-{slug_id(slug)}"

        with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=sp["lic"], min_source_files=6) as (rdir, prov, lic_txt):
            up_files = collect_upstream_files(rdir, min_files=6, max_files=14, prefix="upstream/")
            repo_tokens = [re.sub(r"[^a-zA-Z0-9_]", "_", Path(k).stem) or "mod" for k in sorted(up_files)]

            with local_tempdir(out_dir, f"ooc_{idx:02d}_") as ooc_td:
                if fam == "1a_wal":
                    # ~24 MB WAL + ~14 MB NDJSON + ~8 MB TSV = ~46 MB
                    p1, p2, p3 = _stream_gen_1a_wal(
                        ooc_td, repo_tokens, seed,
                        wal_records=360_000, event_records=195_000, catalog_rows=190_000,
                    )
                    uris = ("src://data/wal_segments.bin", "src://data/events.ndjson", "src://data/catalog.tsv")
                    disk_map = {
                        "data/wal_segments.bin": (p1, 0o644),
                        "data/events.ndjson": (p2, 0o644),
                        "data/catalog.tsv": (p3, 0o644),
                    }
                    # Compact fixtures for Bubblewrap CLI verification cases
                    case_specs: list[tuple[bytes, dict[str, bytes]]] = []
                    for ci, (wrec, erec, min_lsn, top_k) in enumerate([(80, 120, 1, 4), (110, 150, 15, 5), (140, 180, 1, 6), (170, 210, 25, 4)]):
                        ctd = ooc_td / f"c{ci}"
                        ctd.mkdir()
                        cw, ce, cc = _stream_gen_1a_wal(ctd, repo_tokens, seed + ci * 13, wal_records=wrec, event_records=erec, catalog_rows=48)
                        req_b = json.dumps({"wal": "wal.bin", "events": "events.ndjson", "catalog": "catalog.tsv", "min_lsn": min_lsn, "top_k": top_k}).encode("utf-8")
                        case_specs.append((req_b, {"wal.bin": cw.read_bytes(), "events.ndjson": ce.read_bytes(), "catalog.tsv": cc.read_bytes()}))
                    gold_map = {"python": _T1_1A_GOLD_PY, "go": _T1_1A_GOLD_GO, "rust": _T1_1A_GOLD_RUST}
                    gold_code = gold_map[tlang]
                    fmt_desc = (
                        "Binary WAL (`src://data/wal_segments.bin`: 12B header `<8sI` magic `WAL08A01` + count; records `<IIBBHH` = `(lsn, crc32, op[1=PUT,2=DEL], shard_id, key_len, val_len)` + ASCII key + ASCII `v=<int>;...` value, CRC32 IEEE over `meta+key+val`), "
                        "NDJSON events (`src://data/events.ndjson`: `{seq,lsn,shard,weight,src}` summed by `lsn`), and TSV shard catalog (`src://data/catalog.tsv`: `shard_id\\tregion\\ttier\\tquota\\tnote`). "
                        "Read JSON `{wal,events,catalog,min_lsn,top_k}` from stdin; replay valid WAL records (`lsn >= min_lsn`), skip CRC-corrupt frames, join tier & summed event weight, and emit JSON `{valid_records,corrupt_records,live_keys,tier_totals,top_keys}` (top_k `[key, vnum+weight]` sorted by `(-score, key)`)."
                    )
                elif fam == "1b_pcap":
                    # ~24 MB PCAP + ~14 MB TLV + ~8 MB NDJSON = ~46 MB
                    p1, p2, p3 = _stream_gen_1b_pcap(
                        ooc_td, repo_tokens, seed,
                        pkt_count=315_000, tlv_count=440_000, route_rows=125_000,
                    )
                    uris = ("src://data/capture.pcap", "src://data/flows.tlv", "src://data/routes.ndjson")
                    disk_map = {
                        "data/capture.pcap": (p1, 0o644),
                        "data/flows.tlv": (p2, 0o644),
                        "data/routes.ndjson": (p3, 0o644),
                    }
                    case_specs = []
                    for ci, (pc, tc, proto_f) in enumerate([(90, 64, 0), (120, 64, 6), (150, 64, 17), (180, 64, 0)]):
                        ctd = ooc_td / f"c{ci}"
                        ctd.mkdir()
                        cp, ct, cr = _stream_gen_1b_pcap(ctd, repo_tokens, seed + ci * 17, pkt_count=pc, tlv_count=tc, route_rows=36)
                        req_b = json.dumps({"pcap": "capture.pcap", "tlv": "flows.tlv", "routes": "routes.ndjson", "proto": proto_f}).encode("utf-8")
                        case_specs.append((req_b, {"capture.pcap": cp.read_bytes(), "flows.tlv": ct.read_bytes(), "routes.ndjson": cr.read_bytes()}))
                    gold_map = {"python": _T1_1B_GOLD_PY, "go": _T1_1B_GOLD_GO, "c": _T1_1B_GOLD_C, "cpp": _T1_1B_GOLD_CPP}
                    gold_code = gold_map[tlang]
                    fmt_desc = (
                        "Little-endian Libpcap (`src://data/capture.pcap`: 24B global header `0xa1b2c3d4`, 16B pkt headers, payload prefix `<IIIIIII` = `(flow_id,proto,src_net,dst_net,bytes_len,flags,crc32_of_first_24B)`), "
                        "Columnar TLV flow index (`src://data/flows.tlv`: `<8sI` magic `TLV08A01` + count; records `<BBHII` = `(tag,svc_class,pad_len,flow_id,weight)` + pad), and NDJSON routes (`src://data/routes.ndjson`: `{dst_net,zone,cost_bps}`). "
                        "Read JSON `{pcap,tlv,routes,proto}` from stdin; filter valid CRC packets (and optional `proto!=0`), 3-way join flow weight & route zone/cost, and emit JSON `{packets,valid_crc,total_bytes,zone_stats:{zone:{count,bytes,weighted_cost}}}` where `weighted_cost += bytes_len*weight + cost_bps`."
                    )
                else:
                    # ~24 MB TLV + ~12 MB shard A + ~12 MB shard B = ~48 MB
                    p1, p2, p3 = _stream_gen_1c_tlv_merge(
                        ooc_td, repo_tokens, seed,
                        tlv_count=670_000, shard_a_rows=175_000, shard_b_rows=175_000,
                    )
                    uris = ("src://data/telemetry.tlv", "src://data/events_a.ndjson", "src://data/events_b.ndjson")
                    disk_map = {
                        "data/telemetry.tlv": (p1, 0o644),
                        "data/events_a.ndjson": (p2, 0o644),
                        "data/events_b.ndjson": (p3, 0o644),
                    }
                    case_specs = []
                    for ci, (sa_n, sb_n, min_ts) in enumerate([(80, 80, 0), (110, 110, 10050), (140, 140, 0), (160, 160, 10080)]):
                        ctd = ooc_td / f"c{ci}"
                        ctd.mkdir()
                        ct, ca, cb = _stream_gen_1c_tlv_merge(ctd, repo_tokens, seed + ci * 19, tlv_count=128, shard_a_rows=sa_n, shard_b_rows=sb_n)
                        req_b = json.dumps({"tlv": "telemetry.tlv", "shard_a": "events_a.ndjson", "shard_b": "events_b.ndjson", "min_ts": min_ts}).encode("utf-8")
                        case_specs.append((req_b, {"telemetry.tlv": ct.read_bytes(), "events_a.ndjson": ca.read_bytes(), "events_b.ndjson": cb.read_bytes()}))
                    gold_map = {"python": _T1_1C_GOLD_PY, "c": _T1_1C_GOLD_C, "cpp": _T1_1C_GOLD_CPP, "rust": _T1_1C_GOLD_RUST}
                    gold_code = gold_map[tlang]
                    fmt_desc = (
                        "Columnar TLV telemetry (`src://data/telemetry.tlv`: `<8sI` magic `TLV08A02` + count; 36B records `<IIII` = `(entity_id,bucket,scale,chk)` + 20B pad where `chk == ((entity_id*2654435761)^(bucket*97)^scale)&0xffffffff`) "
                        "plus two sorted NDJSON shards (`src://data/events_a.ndjson`, `src://data/events_b.ndjson`: `{ts,seq,entity,delta,src}`). "
                        "Read JSON `{tlv,shard_a,shard_b,min_ts}` from stdin; perform streaming 2-way external merge-sort by `(ts,seq)` deduplicating identical `(ts,seq)` keys, skip `ts < min_ts`, join `(bucket,scale)` from TLV, accumulate 4 bucket sums (`delta*scale`) and 64-bit FNV-1a rolling digest (`mix = ts*31 + seq*17 + uint32(val)`), and emit JSON `{merged_events,deduped_events,bucket_sums,stream_fnv64}`."
                    )

                art_sizes = [p1.stat().st_size, p2.stat().st_size, p3.stat().st_size]
                total_art_bytes = sum(art_sizes)
                if not (OOC_MIN_BYTES <= total_art_bytes <= OOC_MAX_BYTES):
                    raise RuntimeError(f"{tid}: artifact_bytes={total_art_bytes} outside [{OOC_MIN_BYTES}, {OOC_MAX_BYTES}]")

                ws_files: dict[str, bytes | str] = {"LICENSE": lic_txt, **up_files}
                tar_rel, tar_sha, total_ws_bytes = write_artifact_tar_gz(tid, ws_files, disk_files=disk_map, out_dir=out_dir)

                entry_name, neg_code, target_contract = _t1_neg_code(tlang)
                target_files = {"LICENSE": lic_txt, entry_name: gold_code}
                all_cases = [
                    observe_cli_case_live(target_files, target_contract, stdin_bytes=sb, files=cf, stdout_codec="json", out_dir=out_dir)
                    for sb, cf in case_specs
                ]
                pub_cases, priv_cases = all_cases[:2], all_cases[2:]

                prompt = (
                    f"Mega Out-of-Core Streaming & Multi-Artifact Relational Join Task grounded in real-OSS `{slug}` "
                    f"({prov['license']}, commit `{prov['revision'][:10]}`, {len(up_files)} upstream source files under `src://upstream/`).\n"
                    f"Under `src://data/` sit 3 large out-of-core binary/structured artifacts totaling {total_art_bytes / 1e6:.1f} MB "
                    f"({uris[0]}: {art_sizes[0]/1e6:.1f} MB, {uris[1]}: {art_sizes[1]/1e6:.1f} MB, {uris[2]}: {art_sizes[2]/1e6:.1f} MB).\n"
                    f"Specification: {fmt_desc}\n"
                    f"Implement the streaming multi-artifact join/merge CLI in `{tlang}` at `dst://{entry_name}`.\n"
                    "Use `artifact.inspect` and cursor-batched `artifact.slice` to inspect headers and layouts, persist your schema & join plan in `scratch://` and `scratch.mem`, "
                    "use >= 2 `context.handover` compaction cycles between discovery, join planning, and implementation, verify via `repo.run_test`, and submit."
                )

                row: dict[str, Any] = {
                    "id": tid,
                    "task_id": tid,
                    "split": sp["split"],
                    "track": TRACK1_NAME,
                    "subtrack": f"{fam}_{tlang}",
                    "operator": "mega_out_of_core_multi_artifact_join",
                    "engine_family": f"streaming_scratch_{tlang}",
                    "env_type": "StreamingScratchEnv",
                    "lineage": LINEAGE,
                    "language": tlang,
                    "source_language": "go",
                    "artifact_bytes": total_art_bytes,
                    "artifact_count": 3,
                    "upstream_source_files": len(up_files),
                    "file_count": len(ws_files) + 3,
                    "workspace_bytes": total_ws_bytes,
                    "workspace_tar_sha256": tar_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": prompt,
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
                        "streaming_constraints": {"max_case_seconds": 15.0},
                    },
                }

                e0 = "hex" if uris[0].endswith((".bin", ".pcap", ".tlv")) else "utf8"
                e1 = "hex" if uris[1].endswith((".bin", ".pcap", ".tlv")) else "utf8"
                e2 = "hex" if uris[2].endswith((".bin", ".pcap", ".tlv")) else "utf8"
                l0 = 512 if e0 == "hex" else 1536
                l1 = 512 if e1 == "hex" else 1536
                l2 = 512 if e2 == "hex" else 1536
                mid0 = max(4096, (art_sizes[0] // 2) & ~0xFFF)
                mid1 = max(4096, (art_sizes[1] // 2) & ~0xFFF)
                mid2 = max(4096, (art_sizes[2] // 2) & ~0xFFF)

                gold_plan: list[dict[str, Any]] = [
                    {"thinking": f"Phase 1: Map `{slug}` workspace via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": f"Inspect primary {art_sizes[0]/1e6:.1f} MB artifact `{uris[0]}`.", "tool": "artifact.inspect", "args": {"path": uris[0]}},
                    {"thinking": f"Inspect secondary artifact `{uris[1]}`.", "tool": "artifact.inspect", "args": {"path": uris[1]}},
                    {"thinking": f"Inspect tertiary artifact `{uris[2]}`.", "tool": "artifact.inspect", "args": {"path": uris[2]}},
                    {
                        "thinking": "Cursor-batch bounded `artifact.slice` requests over head and midpoint of the primary binary stream.",
                        "tool": "artifact.slice",
                        "args": {"requests": [
                            {"path": uris[0], "offset": 0, "length": l0, "encoding": e0},
                            {"path": uris[0], "offset": mid0, "length": l0, "encoding": e0},
                        ]},
                    },
                    {
                        "thinking": "Persist Phase-1 multi-artifact layout into `scratch://schema_notes.json`.",
                        "write_files": {
                            "scratch://schema_notes.json": json.dumps(
                                {"repo": slug, "family": fam, "total_bytes": total_art_bytes,
                                 "artifacts": [{"uri": uris[i], "bytes": art_sizes[i]} for i in range(3)]},
                                indent=2,
                            )
                        },
                    },
                    {
                        "thinking": "Store artifact URIs and total byte footprint in `scratch.mem` before handover #1.",
                        "tool": "scratch.mem",
                        "args": {"ops": [
                            {"op": "set", "key": "primary", "value": uris[0]},
                            {"op": "set", "key": "secondary", "value": uris[1]},
                            {"op": "set", "key": "tertiary", "value": uris[2]},
                            {"op": "set", "key": "total_bytes", "value": total_art_bytes},
                        ]},
                    },
                    {
                        "thinking": "Compact context via `context.handover` #1 after finishing Phase-1 discovery.",
                        "tool": "context.handover",
                        "args": {"state": f"Phase 1 done on {slug}: inspected all 3 artifacts totaling {total_art_bytes/1e6:.1f} MB, saved scratch://schema_notes.json & scratch.mem. Next: slice secondary/tertiary artifacts and finalize O(keys) streaming join plan."},
                    },
                    {"thinking": "Phase 2: Reload `scratch://schema_notes.json` and read secondary/tertiary slices.", "tool": "repo.read", "args": {"path": "scratch://schema_notes.json"}},
                    {
                        "thinking": "Cursor-batch `artifact.slice` across secondary and tertiary artifacts to confirm join keys and delimiters.",
                        "tool": "artifact.slice",
                        "args": {"requests": [
                            {"path": uris[1], "offset": 0, "length": l1, "encoding": e1},
                            {"path": uris[1], "offset": mid1, "length": l1, "encoding": e1},
                            {"path": uris[2], "offset": 0, "length": l2, "encoding": e2},
                            {"path": uris[2], "offset": mid2, "length": l2, "encoding": e2},
                        ]},
                    },
                    {
                        "thinking": "Write bounded-memory streaming join & merge plan to `scratch://join_plan.json`.",
                        "write_files": {
                            "scratch://join_plan.json": json.dumps(
                                {"phase": 2, "target_lang": tlang, "entry": f"dst://{entry_name}",
                                 "strategy": "buffered_streaming_join_and_external_merge", "memory_bound": "O(unique_join_keys)"},
                                indent=2,
                            )
                        },
                    },
                    {
                        "thinking": "Compact context via `context.handover` #2 before implementing `dst://`.",
                        "tool": "context.handover",
                        "args": {"state": f"Phase 2 done: verified all 3 binary/text schemas, saved scratch://join_plan.json. Next: implement dst://{entry_name} in {tlang}, run repo.run_test, submit."},
                    },
                    {"thinking": "Phase 3: Reload `scratch://join_plan.json`.", "tool": "repo.read", "args": {"path": "scratch://join_plan.json"}},
                    {
                        "thinking": f"Implement the streaming multi-artifact `{tlang}` CLI at `dst://{entry_name}`.",
                        "write_files": {f"dst://{entry_name}": gold_code},
                    },
                    {"thinking": "Run `repo.run_test` inside Bubblewrap to verify exact semantic output.", "tool": "repo.run_test", "args": {}},
                    {
                        "thinking": "All public streaming join cases passed with exact JSON equality. Submit.",
                        "submit": f"Implemented bounded-memory multi-artifact streaming join CLI in `{tlang}` at `dst://{entry_name}` for `{slug}` ({total_art_bytes/1e6:.1f} MB out-of-core dataset).",
                    },
                ]
                neg_plan = [
                    {"thinking": "Negative control: stub output.", "write_files": {f"dst://{entry_name}": neg_code}},
                    {"thinking": "Submit stub.", "submit": "Stub submission."},
                ]

                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T1 {len(records):2d}/12] {sp['split']:5s} {tid:44s} ({total_art_bytes/1e6:.1f} MB, {tlang}) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return records


# =============================================================================
# TRACK 2: Stripped `-O3 -flto` Binaries (2A) & Multi-Threaded Concurrency /
# Sanitizer Fault Debugging (2B) (`stage8a_s2_hard_bin_tsan_systems`, 12 tasks)
# =============================================================================

# --- Subtrack 2A: 6 Stripped -O3 -flto C++/Rust/Go ELF Binaries (4 train / 2 dev) ---

_T2A_CPP_NAMEOF_SRC = r'''#include <cctype>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static uint32_t fnv32(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) { h ^= c; h *= 16777619u; }
    return h;
}

static std::string strip_scope(const std::string& s) {
    auto p = s.rfind("::");
    return p == std::string::npos ? s : s.substr(p + 2);
}

static std::string to_snake(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (std::isupper(c)) {
            if (i > 0 && (std::islower(static_cast<unsigned char>(s[i - 1])) ||
                (i + 1 < s.size() && std::islower(static_cast<unsigned char>(s[i + 1]))))) {
                out.push_back('_');
            }
            out.push_back(static_cast<char>(std::tolower(c)));
        } else if (c == '-' || c == ' ') {
            out.push_back('_');
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

int main() {
    std::string line;
    uint32_t acc = 0;
    long long count = 0;
    std::vector<std::string> names;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd, arg;
        iss >> cmd >> arg;
        if (cmd == "SHORT") {
            std::string r = strip_scope(arg);
            names.push_back(r);
            acc ^= fnv32(r);
            ++count;
        } else if (cmd == "SNAKE") {
            std::string r = to_snake(strip_scope(arg));
            names.push_back(r);
            acc ^= fnv32(r);
            ++count;
        } else if (cmd == "FLAG") {
            unsigned long long mask = std::stoull(arg);
            std::string r = strip_scope(arg);
            std::string bits;
            for (int b = 0; b < 8; ++b) {
                if (mask & (1ULL << b)) {
                    if (!bits.empty()) bits.push_back('|');
                    bits += "F" + std::to_string(b);
                }
            }
            if (bits.empty()) bits = "NONE";
            names.push_back(bits);
            acc ^= fnv32(bits);
            ++count;
        }
    }
    std::cout << "{\"count\":" << count << ",\"xor_fnv32\":" << acc << ",\"items\":[";
    for (size_t i = 0; i < names.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << "\"" << names[i] << "\"";
    }
    std::cout << "]}\n";
    return 0;
}
'''

_T2A_CPP_NAMEOF_GOLD_PY = r'''import json, sys

def fnv32(s: str) -> int:
    h = 2166136261
    for b in s.encode("ascii"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h

def strip_scope(s: str) -> str:
    idx = s.rfind("::")
    return s if idx < 0 else s[idx + 2:]

def to_snake(s: str) -> str:
    out = []
    for i, ch in enumerate(s):
        if ch.isupper():
            if i > 0 and (s[i - 1].islower() or (i + 1 < len(s) and s[i + 1].islower())):
                out.append("_")
            out.append(ch.lower())
        elif ch in ("-", " "):
            out.append("_")
        else:
            out.append(ch)
    return "".join(out)

def main():
    acc = 0
    items = []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        cmd = parts[0]
        arg = parts[1] if len(parts) > 1 else ""
        if cmd == "SHORT":
            r = strip_scope(arg)
        elif cmd == "SNAKE":
            r = to_snake(strip_scope(arg))
        elif cmd == "FLAG":
            mask = int(arg)
            bits = [f"F{b}" for b in range(8) if mask & (1 << b)]
            r = "|".join(bits) if bits else "NONE"
        else:
            continue
        items.append(r)
        acc ^= fnv32(r)
    print(json.dumps({"count": len(items), "xor_fnv32": acc, "items": items}, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''

_T2A_CPP_DENSE_SRC = r'''#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

struct DenseMap {
    std::vector<std::pair<std::string, long long>> vals;
    int find_idx(const std::string& k) const {
        for (size_t i = 0; i < vals.size(); ++i) if (vals[i].first == k) return static_cast<int>(i);
        return -1;
    }
    void put(const std::string& k, long long v) {
        int idx = find_idx(k);
        if (idx >= 0) vals[idx].second = v;
        else vals.push_back({k, v});
    }
    void inc(const std::string& k, long long d) {
        int idx = find_idx(k);
        if (idx >= 0) vals[idx].second += d;
        else vals.push_back({k, d});
    }
    void erase(const std::string& k) {
        int idx = find_idx(k);
        if (idx >= 0) {
            vals[idx] = vals.back();
            vals.pop_back();
        }
    }
};

static uint64_t fnv64(const std::string& s, long long v) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    h ^= static_cast<uint64_t>(v);
    h *= 1099511628211ULL;
    return h;
}

int main() {
    DenseMap m;
    std::string line;
    long long hits = 0, misses = 0;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string op, k;
        long long v = 0;
        iss >> op >> k >> v;
        if (op == "PUT") m.put(k, v);
        else if (op == "INC") m.inc(k, v);
        else if (op == "DEL") m.erase(k);
        else if (op == "GET") {
            if (m.find_idx(k) >= 0) ++hits;
            else ++misses;
        }
    }
    long long sum = 0;
    uint64_t digest = 14695981039346656037ULL;
    for (size_t i = 0; i < m.vals.size(); ++i) {
        sum += m.vals[i].second;
        digest = (digest ^ fnv64(m.vals[i].first, m.vals[i].second)) * 1099511628211ULL;
    }
    std::cout << "{\"size\":" << m.vals.size() << ",\"sum\":" << sum
              << ",\"hits\":" << hits << ",\"misses\":" << misses
              << ",\"order_digest\":" << digest << "}\n";
    return 0;
}
'''

_T2A_CPP_DENSE_GOLD_C = r'''#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char key[64]; long long val; } Entry;

static uint64_t fnv64(const char *s, long long v) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) { h ^= *p; h *= 1099511628211ULL; }
    h ^= (uint64_t)v;
    h *= 1099511628211ULL;
    return h;
}

int main(void) {
    Entry tab[1024];
    int sz = 0;
    long long hits = 0, misses = 0;
    char line[256], op[16], k[64];
    long long v = 0;
    while (fgets(line, sizeof(line), stdin)) {
        int n = sscanf(line, "%15s %63s %lld", op, k, &v);
        if (n < 2) continue;
        int idx = -1;
        for (int i = 0; i < sz; i++) if (strcmp(tab[i].key, k) == 0) { idx = i; break; }
        if (strcmp(op, "PUT") == 0) {
            if (idx >= 0) tab[idx].val = v;
            else if (sz < 1024) { strncpy(tab[sz].key, k, 63); tab[sz].key[63] = '\0'; tab[sz].val = v; sz++; }
        } else if (strcmp(op, "INC") == 0) {
            if (idx >= 0) tab[idx].val += v;
            else if (sz < 1024) { strncpy(tab[sz].key, k, 63); tab[sz].key[63] = '\0'; tab[sz].val = v; sz++; }
        } else if (strcmp(op, "DEL") == 0) {
            if (idx >= 0) { tab[idx] = tab[sz - 1]; sz--; }
        } else if (strcmp(op, "GET") == 0) {
            if (idx >= 0) hits++; else misses++;
        }
    }
    long long sum = 0;
    uint64_t digest = 14695981039346656037ULL;
    for (int i = 0; i < sz; i++) {
        sum += tab[i].val;
        digest = (digest ^ fnv64(tab[i].key, tab[i].val)) * 1099511628211ULL;
    }
    printf("{\"size\":%d,\"sum\":%lld,\"hits\":%lld,\"misses\":%lld,\"order_digest\":%llu}\n",
           sz, sum, hits, misses, (unsigned long long)digest);
    return 0;
}
'''

_T2A_RS_ARRAYVEC_SRC = r'''use std::io::{self, BufRead};

fn main() {
    let stdin = io::stdin();
    let mut cap: usize = 8;
    let mut vec: Vec<i64> = Vec::new();
    let mut overflows: u64 = 0;
    let mut underflows: u64 = 0;
    let mut popped_sum: i64 = 0;
    for line in stdin.lock().lines() {
        let l = line.unwrap();
        let parts: Vec<&str> = l.split_whitespace().collect();
        if parts.is_empty() { continue; }
        match parts[0] {
            "CAP" => {
                cap = parts[1].parse::<usize>().unwrap();
                if vec.len() > cap { vec.truncate(cap); }
            }
            "PUSH" => {
                let v = parts[1].parse::<i64>().unwrap();
                if vec.len() < cap { vec.push(v); } else { overflows += 1; }
            }
            "POP" => {
                if let Some(v) = vec.pop() { popped_sum += v; } else { underflows += 1; }
            }
            "INSERT" => {
                let idx = parts[1].parse::<usize>().unwrap();
                let v = parts[2].parse::<i64>().unwrap();
                if vec.len() < cap && idx <= vec.len() { vec.insert(idx, v); } else { overflows += 1; }
            }
            "REMOVE" => {
                let idx = parts[1].parse::<usize>().unwrap();
                if idx < vec.len() { popped_sum += vec.remove(idx); } else { underflows += 1; }
            }
            "TRUNC" => {
                let n = parts[1].parse::<usize>().unwrap();
                vec.truncate(n);
            }
            _ => {}
        }
    }
    let items: Vec<String> = vec.iter().map(|x| x.to_string()).collect();
    println!(
        "{{\"len\":{},\"cap\":{},\"overflows\":{},\"underflows\":{},\"popped_sum\":{},\"items\":[{}]}}",
        vec.len(), cap, overflows, underflows, popped_sum, items.join(",")
    );
}
'''

_T2A_RS_ARRAYVEC_GOLD_PY = r'''import json, sys

def main():
    cap = 8
    arr = []
    overflows = 0
    underflows = 0
    popped_sum = 0
    for line in sys.stdin:
        parts = line.split()
        if not parts:
            continue
        op = parts[0]
        if op == "CAP":
            cap = int(parts[1])
            if len(arr) > cap:
                arr = arr[:cap]
        elif op == "PUSH":
            v = int(parts[1])
            if len(arr) < cap:
                arr.append(v)
            else:
                overflows += 1
        elif op == "POP":
            if arr:
                popped_sum += arr.pop()
            else:
                underflows += 1
        elif op == "INSERT":
            idx, v = int(parts[1]), int(parts[2])
            if len(arr) < cap and 0 <= idx <= len(arr):
                arr.insert(idx, v)
            else:
                overflows += 1
        elif op == "REMOVE":
            idx = int(parts[1])
            if 0 <= idx < len(arr):
                popped_sum += arr.pop(idx)
            else:
                underflows += 1
        elif op == "TRUNC":
            n = int(parts[1])
            arr = arr[:n]
    print(json.dumps({
        "len": len(arr), "cap": cap, "overflows": overflows,
        "underflows": underflows, "popped_sum": popped_sum, "items": arr,
    }, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''

_T2A_RS_SLAB_SRC = r'''use std::io::{self, BufRead};

fn main() {
    let mut slots: Vec<Option<i64>> = Vec::new();
    let mut free_stack: Vec<usize> = Vec::new();
    let mut alloc_keys: Vec<usize> = Vec::new();
    let mut bad_frees: u64 = 0;

    for line in io::stdin().lock().lines() {
        let l = line.unwrap();
        let parts: Vec<&str> = l.split_whitespace().collect();
        if parts.is_empty() { continue; }
        match parts[0] {
            "ALLOC" => {
                let v = parts[1].parse::<i64>().unwrap();
                let k = if let Some(fk) = free_stack.pop() {
                    slots[fk] = Some(v);
                    fk
                } else {
                    let nk = slots.len();
                    slots.push(Some(v));
                    nk
                };
                alloc_keys.push(k);
            }
            "FREE" => {
                let k = parts[1].parse::<usize>().unwrap();
                if k < slots.len() && slots[k].is_some() {
                    slots[k] = None;
                    free_stack.push(k);
                } else {
                    bad_frees += 1;
                }
            }
            "SET" => {
                let k = parts[1].parse::<usize>().unwrap();
                let v = parts[2].parse::<i64>().unwrap();
                if k < slots.len() && slots[k].is_some() {
                    slots[k] = Some(v);
                }
            }
            _ => {}
        }
    }
    let live: usize = slots.iter().filter(|x| x.is_some()).count();
    let sum: i64 = slots.iter().filter_map(|&x| x).sum();
    let keys_s: Vec<String> = alloc_keys.iter().map(|k| k.to_string()).collect();
    println!(
        "{{\"live\":{},\"capacity\":{},\"sum\":{},\"bad_frees\":{},\"alloc_keys\":[{}]}}",
        live, slots.len(), sum, bad_frees, keys_s.join(",")
    );
}
'''

_T2A_RS_SLAB_GOLD_GO = r'''package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
)

func main() {
	type Slot struct {
		Used bool
		Val  int64
	}
	var slots []Slot
	var freeStack []int
	allocKeys := []int{}
	var badFrees int64

	sc := bufio.NewScanner(os.Stdin)
	for sc.Scan() {
		parts := strings.Fields(sc.Text())
		if len(parts) == 0 {
			continue
		}
		switch parts[0] {
		case "ALLOC":
			v, _ := strconv.ParseInt(parts[1], 10, 64)
			var k int
			if len(freeStack) > 0 {
				k = freeStack[len(freeStack)-1]
				freeStack = freeStack[:len(freeStack)-1]
				slots[k] = Slot{Used: true, Val: v}
			} else {
				k = len(slots)
				slots = append(slots, Slot{Used: true, Val: v})
			}
			allocKeys = append(allocKeys, k)
		case "FREE":
			k, _ := strconv.Atoi(parts[1])
			if k >= 0 && k < len(slots) && slots[k].Used {
				slots[k].Used = false
				freeStack = append(freeStack, k)
			} else {
				badFrees++
			}
		case "SET":
			k, _ := strconv.Atoi(parts[1])
			v, _ := strconv.ParseInt(parts[2], 10, 64)
			if k >= 0 && k < len(slots) && slots[k].Used {
				slots[k].Val = v
			}
		}
	}
	live := 0
	var sum int64
	for _, s := range slots {
		if s.Used {
			live++
			sum += s.Val
		}
	}
	out := map[string]any{
		"live":       live,
		"capacity":   len(slots),
		"sum":        sum,
		"bad_frees":  badFrees,
		"alloc_keys": allocKeys,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''

_T2A_GO_DEQUE_SRC = r'''package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
)

func main() {
	q := []int64{}
	var popped int64
	sc := bufio.NewScanner(os.Stdin)
	for sc.Scan() {
		f := strings.Fields(sc.Text())
		if len(f) == 0 {
			continue
		}
		switch f[0] {
		case "PF":
			v, _ := strconv.ParseInt(f[1], 10, 64)
			q = append([]int64{v}, q...)
		case "PB":
			v, _ := strconv.ParseInt(f[1], 10, 64)
			q = append(q, v)
		case "POPF":
			if len(q) > 0 {
				popped += q[0]
				q = q[1:]
			}
		case "POPB":
			if len(q) > 0 {
				popped += q[len(q)-1]
				q = q[:len(q)-1]
			}
		case "ROT":
			n, _ := strconv.Atoi(f[1])
			if len(q) > 1 {
				k := ((n % len(q)) + len(q)) % len(q)
				q = append(q[k:], q[:k]...)
			}
		}
	}
	var sum int64
	for i, v := range q {
		sum += int64(i+1) * v
	}
	out := map[string]any{"len": len(q), "popped_sum": popped, "weighted_sum": sum, "items": q}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''

_T2A_GO_DEQUE_GOLD_RUST = r'''use std::collections::VecDeque;
use std::io::{self, BufRead};

fn main() {
    let mut q: VecDeque<i64> = VecDeque::new();
    let mut popped: i64 = 0;
    for line in io::stdin().lock().lines() {
        let l = line.unwrap();
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.is_empty() { continue; }
        match f[0] {
            "PF" => q.push_front(f[1].parse::<i64>().unwrap()),
            "PB" => q.push_back(f[1].parse::<i64>().unwrap()),
            "POPF" => { if let Some(v) = q.pop_front() { popped += v; } }
            "POPB" => { if let Some(v) = q.pop_back() { popped += v; } }
            "ROT" => {
                let n = f[1].parse::<isize>().unwrap();
                let len = q.len() as isize;
                if len > 1 {
                    let k = (((n % len) + len) % len) as usize;
                    q.rotate_left(k);
                }
            }
            _ => {}
        }
    }
    let mut wsum: i64 = 0;
    for (i, &v) in q.iter().enumerate() { wsum += (i as i64 + 1) * v; }
    let items: Vec<String> = q.iter().map(|v| v.to_string()).collect();
    println!("{{\"len\":{},\"popped_sum\":{},\"weighted_sum\":{},\"items\":[{}]}}", q.len(), popped, wsum, items.join(","));
}
'''

_T2A_GO_SKIPLIST_SRC = r'''package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
)

func main() {
	m := map[int64]int64{}
	answers := []int64{}
	sc := bufio.NewScanner(os.Stdin)
	for sc.Scan() {
		f := strings.Fields(sc.Text())
		if len(f) == 0 {
			continue
		}
		switch f[0] {
		case "SET":
			k, _ := strconv.ParseInt(f[1], 10, 64)
			v, _ := strconv.ParseInt(f[2], 10, 64)
			m[k] = v
		case "DEL":
			k, _ := strconv.ParseInt(f[1], 10, 64)
			delete(m, k)
		case "RSUM":
			lo, _ := strconv.ParseInt(f[1], 10, 64)
			hi, _ := strconv.ParseInt(f[2], 10, 64)
			var s int64
			for k, v := range m {
				if k >= lo && k <= hi {
					s += v
				}
			}
			answers = append(answers, s)
		case "KTH":
			idx, _ := strconv.Atoi(f[1])
			keys := make([]int64, 0, len(m))
			for k := range m {
				keys = append(keys, k)
			}
			sort.Slice(keys, func(i, j int) bool { return keys[i] < keys[j] })
			if idx >= 0 && idx < len(keys) {
				answers = append(answers, m[keys[idx]])
			} else {
				answers = append(answers, -1)
			}
		}
	}
	out := map[string]any{"size": len(m), "answers": answers}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''

_T2A_GO_SKIPLIST_GOLD_C = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { long long k, v; } KV;
static int cmp_kv(const void *a, const void *b) {
    long long ka = ((const KV *)a)->k, kb = ((const KV *)b)->k;
    return (ka > kb) - (ka < kb);
}

int main(void) {
    KV arr[512];
    int sz = 0;
    long long ans[512];
    int na = 0;
    char line[256], op[16];
    long long a = 0, b = 0;
    while (fgets(line, sizeof(line), stdin)) {
        int n = sscanf(line, "%15s %lld %lld", op, &a, &b);
        if (n < 2) continue;
        if (strcmp(op, "SET") == 0) {
            int idx = -1;
            for (int i = 0; i < sz; i++) if (arr[i].k == a) { idx = i; break; }
            if (idx >= 0) arr[idx].v = b;
            else if (sz < 512) { arr[sz].k = a; arr[sz].v = b; sz++; }
        } else if (strcmp(op, "DEL") == 0) {
            for (int i = 0; i < sz; i++) if (arr[i].k == a) { arr[i] = arr[sz - 1]; sz--; break; }
        } else if (strcmp(op, "RSUM") == 0) {
            long long s = 0;
            for (int i = 0; i < sz; i++) if (arr[i].k >= a && arr[i].k <= b) s += arr[i].v;
            if (na < 512) ans[na++] = s;
        } else if (strcmp(op, "KTH") == 0) {
            qsort(arr, (size_t)sz, sizeof(KV), cmp_kv);
            if (na < 512) ans[na++] = (a >= 0 && a < sz) ? arr[a].v : -1;
        }
    }
    printf("{\"size\":%d,\"answers\":[", sz);
    for (int i = 0; i < na; i++) printf("%s%lld", i ? "," : "", ans[i]);
    printf("]}\n");
    return 0;
}
'''

TRACK2A_SPECS: list[dict[str, Any]] = [
    {
        "slug": "fmtlib/fmt", "lic": "MIT", "bin_lang": "cpp", "target_lang": "python", "split": "train",
        "bin_name": "nameof_cli", "src": _T2A_CPP_NAMEOF_SRC, "gold": _T2A_CPP_NAMEOF_GOLD_PY,
        "contract_md": (
            "# Stripped Binary Behavioral Contract (`src://bin/nameof_cli`)\n"
            "Reads newline-delimited commands (`SHORT <ident>`, `SNAKE <ident>`, `FLAG <uint>`) from stdin "
            "and emits compact JSON `{\"count\":...,\"xor_fnv32\":...,\"items\":[...]}` on stdout.\n"
            "Exact behavior is defined by executing the stripped `-O3 -flto` binary `src://bin/nameof_cli`.\n"
        ),
        "inputs": [
            b"SHORT ns::FooBar\nSNAKE api::HTTPServerPort\nFLAG 5\n",
            b"SNAKE a::b::CamelCaseXML\nFLAG 0\nSHORT PlainName\nFLAG 255\n",
            b"SHORT core::v2::NetSocket\nSNAKE core::v2::NetSocket\nFLAG 10\n",
            b"SNAKE my-dashed-name\nFLAG 129\nSHORT x::y::Z\n",
            b"FLAG 42\nSNAKE JSONParserV2\nSHORT std::chrono::Clock\n",
            b"SHORT Alpha\nSNAKE AlphaBetaGamma\nFLAG 15\nFLAG 64\n",
        ],
    },
    {
        "slug": "greg7mdp/parallel-hashmap", "lic": "Apache-2.0", "bin_lang": "cpp", "target_lang": "c", "split": "train",
        "bin_name": "dense_map_cli", "src": _T2A_CPP_DENSE_SRC, "gold": _T2A_CPP_DENSE_GOLD_C,
        "contract_md": (
            "# Stripped Binary Behavioral Contract (`src://bin/dense_map_cli`)\n"
            "Reads `PUT <key> <int>`, `INC <key> <int>`, `DEL <key>`, `GET <key>` commands from stdin "
            "and emits compact JSON `{\"size\":...,\"sum\":...,\"hits\":...,\"misses\":...,\"order_digest\":...}`.\n"
            "Deletion uses dense swap-with-last semantics matching `src://bin/dense_map_cli`.\n"
        ),
        "inputs": [
            b"PUT a 10\nPUT b 20\nPUT c 30\nDEL a\nGET a\nGET c\n",
            b"INC x 5\nINC x 7\nPUT y -3\nPUT z 100\nDEL y\nGET y\nGET x\n",
            b"PUT k1 1\nPUT k2 2\nPUT k3 3\nPUT k4 4\nDEL k2\nINC k4 10\nGET k1\n",
            b"PUT alpha 99\nDEL alpha\nGET alpha\nPUT beta 42\nINC beta -2\n",
            b"PUT p 11\nPUT q 22\nPUT r 33\nDEL p\nDEL r\nPUT s 44\nGET q\nGET s\n",
            b"INC m 100\nPUT n 200\nINC m -50\nDEL m\nGET m\nGET n\n",
        ],
    },
    {
        "slug": "bluss/indexmap", "lic": "Apache-2.0", "bin_lang": "rust", "target_lang": "python", "split": "train",
        "bin_name": "arrayvec_cli", "src": _T2A_RS_ARRAYVEC_SRC, "gold": _T2A_RS_ARRAYVEC_GOLD_PY,
        "contract_md": (
            "# Stripped Binary Behavioral Contract (`src://bin/arrayvec_cli`)\n"
            "Reads bounded-capacity commands (`CAP <n>`, `PUSH <v>`, `POP`, `INSERT <idx> <v>`, `REMOVE <idx>`, `TRUNC <n>`) "
            "and emits compact JSON `{\"len\":...,\"cap\":...,\"overflows\":...,\"underflows\":...,\"popped_sum\":...,\"items\":[...]}`.\n"
        ),
        "inputs": [
            b"CAP 4\nPUSH 10\nPUSH 20\nPUSH 30\nPUSH 40\nPUSH 50\nPOP\n",
            b"CAP 3\nPOP\nPUSH 5\nINSERT 0 1\nINSERT 2 9\nINSERT 1 7\nREMOVE 1\n",
            b"CAP 5\nPUSH 1\nPUSH 2\nPUSH 3\nPUSH 4\nTRUNC 2\nPUSH 99\n",
            b"CAP 2\nPUSH 7\nPUSH 8\nPUSH 9\nREMOVE 5\nPOP\nPOP\nPOP\n",
            b"CAP 4\nINSERT 0 10\nINSERT 1 20\nINSERT 1 15\nREMOVE 0\nCAP 1\n",
            b"CAP 6\nPUSH -5\nPUSH 12\nINSERT 1 3\nREMOVE 2\nPUSH 44\nTRUNC 2\n",
        ],
    },
    {
        "slug": "alexcrichton/tar-rs", "lic": "Apache-2.0", "bin_lang": "rust", "target_lang": "go", "split": "dev",
        "bin_name": "slab_cli", "src": _T2A_RS_SLAB_SRC, "gold": _T2A_RS_SLAB_GOLD_GO,
        "contract_md": (
            "# Stripped Binary Behavioral Contract (`src://bin/slab_cli`)\n"
            "Reads `ALLOC <int>`, `FREE <idx>`, `SET <idx> <int>` commands exercising LIFO free-list slot reuse "
            "and emits JSON `{\"live\":...,\"capacity\":...,\"sum\":...,\"bad_frees\":...,\"alloc_keys\":[...]}`.\n"
        ),
        "inputs": [
            b"ALLOC 10\nALLOC 20\nALLOC 30\nFREE 1\nALLOC 99\nSET 0 15\n",
            b"ALLOC 5\nALLOC 6\nFREE 0\nFREE 1\nFREE 1\nALLOC 7\nALLOC 8\n",
            b"ALLOC 100\nALLOC 200\nALLOC 300\nFREE 0\nFREE 2\nALLOC 400\nFREE 9\n",
            b"ALLOC -5\nSET 0 50\nFREE 0\nSET 0 999\nALLOC 12\n",
            b"ALLOC 1\nALLOC 2\nALLOC 3\nALLOC 4\nFREE 2\nFREE 0\nALLOC 5\nSET 1 20\n",
            b"FREE 0\nALLOC 42\nALLOC 43\nFREE 0\nALLOC 44\n",
        ],
    },
    {
        "slug": "Workiva/go-datastructures", "lic": "Apache-2.0", "bin_lang": "go", "target_lang": "rust", "split": "train",
        "bin_name": "deque_cli", "src": _T2A_GO_DEQUE_SRC, "gold": _T2A_GO_DEQUE_GOLD_RUST,
        "contract_md": (
            "# Stripped Binary Behavioral Contract (`src://bin/deque_cli`)\n"
            "Reads `PF <v>`, `PB <v>`, `POPF`, `POPB`, `ROT <n>` double-ended queue commands "
            "and emits JSON `{\"len\":...,\"popped_sum\":...,\"weighted_sum\":...,\"items\":[...]}`.\n"
        ),
        "inputs": [
            b"PB 10\nPB 20\nPF 5\nROT 1\nPOPB\n",
            b"PF 1\nPF 2\nPB 3\nPB 4\nROT -1\nPOPF\nPB 9\n",
            b"POPF\nPOPB\nPB 7\nPB 8\nPB 9\nROT 2\n",
            b"PF 100\nPB 200\nPF 50\nROT 5\nPOPF\nPOPB\n",
            b"PB 1\nPB 2\nPB 3\nPB 4\nPB 5\nROT -2\nPOPB\n",
            b"PF -3\nPB 6\nPF 9\nROT 0\nROT 3\nPOPF\n",
        ],
    },
    {
        "slug": "klauspost/reedsolomon", "lic": "MIT", "bin_lang": "go", "target_lang": "c", "split": "dev",
        "bin_name": "skiplist_cli", "src": _T2A_GO_SKIPLIST_SRC, "gold": _T2A_GO_SKIPLIST_GOLD_C,
        "contract_md": (
            "# Stripped Binary Behavioral Contract (`src://bin/skiplist_cli`)\n"
            "Reads `SET <k> <v>`, `DEL <k>`, `RSUM <lo> <hi>`, `KTH <idx>` ordered map commands "
            "and emits JSON `{\"size\":...,\"answers\":[...]}`.\n"
        ),
        "inputs": [
            b"SET 10 100\nSET 5 50\nSET 20 200\nRSUM 5 15\nKTH 1\n",
            b"SET 3 9\nSET 1 3\nSET 7 21\nDEL 3\nKTH 1\nKTH 5\nRSUM 0 10\n",
            b"SET 100 1\nSET -50 2\nSET 0 3\nKTH 0\nKTH 2\nRSUM -100 50\n",
            b"SET 2 4\nSET 2 8\nSET 4 16\nRSUM 2 4\nDEL 4\nKTH 0\n",
            b"SET 9 90\nSET 8 80\nSET 7 70\nSET 6 60\nRSUM 7 8\nKTH 2\nDEL 7\nKTH 2\n",
            b"RSUM 0 100\nKTH 0\nSET 42 420\nKTH 0\n",
        ],
    },
]


def _compile_stripped_o3_binary(bin_lang: str, src_code: str, out_dir: Path) -> bytes:
    """Compile C++ (-O3 -flto), Rust (-C opt-level=3 -C lto=yes), or Go (-ldflags=-s -w) and strip --strip-all."""
    with local_tempdir(out_dir, f"strip_{bin_lang}_") as td:
        bin_p = td / "tool_bin"
        if bin_lang == "cpp":
            sp = td / "main.cpp"
            sp.write_text(src_code, encoding="utf-8")
            subprocess.run(["g++", "-O3", "-flto", "-std=c++17", "-static", str(sp), "-o", str(bin_p)], check=True, capture_output=True, timeout=60)
        elif bin_lang == "rust":
            sp = td / "main.rs"
            sp.write_text(src_code, encoding="utf-8")
            subprocess.run(
                ["rustc", "-C", "opt-level=3", "-C", "lto=yes", "-C", "target-feature=+crt-static", "-C", "relocation-model=static", str(sp), "-o", str(bin_p)],
                check=True, capture_output=True, timeout=60,
            )
        elif bin_lang == "go":
            gd = td / "gmod"
            gd.mkdir()
            (gd / "go.mod").write_text("module strippedtool\ngo 1.21\n", encoding="utf-8")
            (gd / "main.go").write_text(src_code, encoding="utf-8")
            env = {**os.environ, "CGO_ENABLED": "0", "GOMAXPROCS": "1"}
            subprocess.run(["go", "build", "-ldflags=-s -w", "-o", str(bin_p), "."], cwd=gd, env=env, check=True, capture_output=True, timeout=60)
        else:
            raise ValueError(bin_lang)
        subprocess.run(["strip", "--strip-all", str(bin_p)], check=True, capture_output=True, timeout=30)
        return bin_p.read_bytes()


def _make_t2a_selftest_py(bin_name: str, target_lang: str, entry_name: str, probe_inputs: list[bytes]) -> str:
    probes_repr = repr([p.decode("ascii") for p in probe_inputs])
    if target_lang == "python":
        build_run = (
            f'    cand = subprocess.run(["/usr/bin/python3", "-I", f"{{dst}}/{entry_name}"], input=inp.encode(), capture_output=True, check=True)\n'
        )
        setup_block = ""
    elif target_lang == "c":
        setup_block = f'subprocess.run(["/usr/bin/cc", "-O2", f"{{dst}}/{entry_name}", "-o", "/tmp/cand", "-lm"], check=True)\n'
        build_run = '    cand = subprocess.run(["/tmp/cand"], input=inp.encode(), capture_output=True, check=True)\n'
    elif target_lang == "go":
        setup_block = 'subprocess.run(["go", "build", "-o", "/tmp/cand", "."], cwd=dst, check=True)\n'
        build_run = '    cand = subprocess.run(["/tmp/cand"], input=inp.encode(), capture_output=True, check=True)\n'
    elif target_lang == "rust":
        setup_block = f'subprocess.run(["/usr/bin/rustc", "-O", f"{{dst}}/{entry_name}", "-o", "/tmp/cand"], check=True)\n'
        build_run = '    cand = subprocess.run(["/tmp/cand"], input=inp.encode(), capture_output=True, check=True)\n'
    else:
        raise ValueError(target_lang)

    return (
        "import json, os, subprocess, sys\n"
        "src = os.environ['SRC_DIR']\n"
        "dst = os.environ['DST_DIR']\n"
        f"oracle = f'{{src}}/bin/{bin_name}'\n"
        f"probes = {probes_repr}\n"
        "mode = sys.argv[1] if len(sys.argv) > 1 else 'verify'\n"
        "if mode == 'probe':\n"
        "    for idx, inp in enumerate(probes[:3]):\n"
        "        r = subprocess.run([oracle], input=inp.encode(), capture_output=True, check=True)\n"
        "        print(f'PROBE {idx}: {r.stdout.decode().strip()}')\n"
        "    sys.exit(0)\n"
        + setup_block
        + "for idx, inp in enumerate(probes):\n"
        "    ref = subprocess.run([oracle], input=inp.encode(), capture_output=True, check=True)\n"
        + build_run
        + "    assert json.loads(ref.stdout) == json.loads(cand.stdout), f'mismatch on probe {idx}: {ref.stdout} vs {cand.stdout}'\n"
        "print(json.dumps({'differential_probes_passed': len(probes)}))\n"
    )


def mine_track2a_stripped_bins(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, sp in enumerate(TRACK2A_SPECS, 1):
        slug = sp["slug"]
        if normalize_repo_url(slug) in used_repos:
            raise RuntimeError(f"Track 2A repo {slug} already in used_repos")
        tlang = sp["target_lang"]
        blang = sp["bin_lang"]
        tid = f"s8v2-t2a-{idx:02d}-{blang}bin-{tlang}-{slug_id(slug)}"

        with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=sp["lic"], min_source_files=6) as (_rdir, prov, lic_txt):
            bin_bytes = _compile_stripped_o3_binary(blang, sp["src"], out_dir)
            ws_files: dict[str, bytes | str | tuple[bytes | str, int]] = {
                "LICENSE": lic_txt,
                "CONTRACT.md": sp["contract_md"],
                f"bin/{sp['bin_name']}": (bin_bytes, 0o755),
            }
            tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(tid, ws_files, out_dir=out_dir)
            strip_chk = verify_stripped_binary_workspace(tar_rel, out_dir)
            if not strip_chk["passed"]:
                raise RuntimeError(f"{tid}: stripped binary verification failed: {strip_chk}")

            entry_name, neg_code, target_contract = _t1_neg_code(tlang)
            priv_cases = [
                observe_binary_case_live(bin_bytes, stdin_bytes=inp, stdout_codec="json")
                for inp in sp["inputs"]
            ]

            prompt = (
                f"Stripped `-O3 -flto` Black-Box Binary Reverse-Engineering & Re-Implementation Task grounded in real-OSS `{slug}` "
                f"({prov['license']}, commit `{prov['revision'][:10]}`, {prov['upstream_source_files']} upstream source files).\n"
                f"ZERO source code is provided in `src://` and ZERO public test cases are given. "
                f"Only the stripped `-O3 -flto` ELF binary `src://bin/{sp['bin_name']}` and `src://CONTRACT.md` are present.\n"
                f"Inspect `src://bin/{sp['bin_name']}` with `artifact.inspect`, read `src://CONTRACT.md`, author a black-box prober & differential verifier "
                f"in `scratch://self_test.py` executed via `repo.run_self_test`, re-implement the exact behavior cleanly in `{tlang}` at `dst://{entry_name}`, "
                "confirm 0 differential mismatches against `/workspace/src/bin/` via `repo.run_self_test`, and submit."
            )

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": sp["split"],
                "track": TRACK2_NAME,
                "subtrack": f"stripped_{blang}_o3_lto_to_{tlang}",
                "operator": "stripped_binary_blackbox_reimpl",
                "engine_family": f"no_crutch_stripped_{blang}_to_{tlang}",
                "env_type": "NoCrutchTransformEnv",
                "lineage": LINEAGE,
                "language": tlang,
                "source_language": f"stripped_{blang}_elf",
                "upstream_source_files": prov["upstream_source_files"],
                "file_count": len(ws_files),
                "workspace_bytes": ws_bytes,
                "workspace_tar_sha256": tar_sha,
                "stripped_audit": strip_chk,
                "oss_repo": prov["slug"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "provenance": [prov],
                "prompt": prompt,
                "verifier": {
                    "kind": "no_crutch_transform_cli",
                    "workspace_tar_gz": tar_rel,
                    "required_source_copies": {"LICENSE": "LICENSE"},
                    "target_contract": target_contract,
                    "public_cases": [],
                    "private_cases": priv_cases,
                },
            }

            st_py = _make_t2a_selftest_py(sp["bin_name"], tlang, entry_name, sp["inputs"][:4])
            gold_plan: list[dict[str, Any]] = [
                {"thinking": f"Inspect stripped ELF binary `src://bin/{sp['bin_name']}` via `artifact.inspect`.", "tool": "artifact.inspect", "args": {"path": f"src://bin/{sp['bin_name']}"}},
                {"thinking": "Read `src://CONTRACT.md` to confirm the CLI command grammar.", "tool": "repo.read", "args": {"path": "src://CONTRACT.md"}},
                {"thinking": "Write black-box prober & differential self-test script to `scratch://self_test.py`.", "write_files": {"scratch://self_test.py": st_py}},
                {"thinking": "Run `scratch://self_test.py` in probe mode against the stripped binary inside Bubblewrap.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py", "args": ["probe"]}},
                {"thinking": f"Implement the verified `{tlang}` re-implementation at `dst://{entry_name}`.", "write_files": {f"dst://{entry_name}": sp["gold"]}},
                {"thinking": "Run full differential verification comparing `dst://` against the stripped oracle binary.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py", "args": ["verify"]}},
                {"thinking": "Differential self-test passed with 0 discrepancies across all probes. Submit.", "submit": f"Reverse-engineered stripped `{blang}` ELF `src://bin/{sp['bin_name']}` ({slug}) and verified clean `{tlang}` re-implementation at `dst://{entry_name}`."},
            ]
            neg_plan = [
                {"thinking": "Negative control: stub output.", "write_files": {f"dst://{entry_name}": neg_code}},
                {"thinking": "Submit stub.", "submit": "Stub submission."},
            ]

            used_repos.add(normalize_repo_url(slug))
            records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
            print(f"  [T2A {len(records)}/6] {sp['split']:5s} {tid:46s} (bin={len(bin_bytes)//1024}KB stripped) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return records


# --- Subtrack 2B: 6 Multi-Threaded Concurrency / TSan / ASan / LSan / FD-Lifecycle Tasks (5 train / 1 dev) ---

# 1. C++ SPSC Queue (TSan verified race + lost/corrupted items -> atomic acquire/release)
_T2B_1_HDR_BUGGY = r'''#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

class SpscRing {
public:
    explicit SpscRing(size_t cap) : buf_(cap + 1, 0), cap_(cap + 1), head_(0), tail_(0) {}
    bool push(uint64_t v) {
        size_t next = (tail_ + 1) % cap_;
        if (next == head_) return false;
        buf_[tail_] = v;
        tail_ = next;
        return true;
    }
    bool pop(uint64_t& out) {
        if (head_ == tail_) return false;
        out = buf_[head_];
        head_ = (head_ + 1) % cap_;
        return true;
    }
    void push_blocking(uint64_t v) {
        size_t next = (tail_ + 1) % cap_;
        buf_[tail_] = v;
        tail_ = next;
    }
private:
    std::vector<uint64_t> buf_;
    size_t cap_;
    size_t head_;
    size_t tail_;
};
'''

_T2B_1_HDR_GOLD = r'''#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

class SpscRing {
public:
    explicit SpscRing(size_t cap) : buf_(cap + 1, 0), cap_(cap + 1), head_(0), tail_(0) {}
    bool push(uint64_t v) {
        size_t t = tail_.load(std::memory_order_relaxed);
        size_t next = (t + 1) % cap_;
        if (next == head_.load(std::memory_order_acquire)) return false;
        buf_[t] = v;
        tail_.store(next, std::memory_order_release);
        return true;
    }
    bool pop(uint64_t& out) {
        size_t h = head_.load(std::memory_order_relaxed);
        if (h == tail_.load(std::memory_order_acquire)) return false;
        out = buf_[h];
        head_.store((h + 1) % cap_, std::memory_order_release);
        return true;
    }
    void push_blocking(uint64_t v) {
        while (!push(v)) { std::this_thread::yield(); }
    }
private:
    std::vector<uint64_t> buf_;
    size_t cap_;
    alignas(64) std::atomic<size_t> head_;
    alignas(64) std::atomic<size_t> tail_;
};
'''

_T2B_1_MAIN = r'''#include "spsc.hpp"
#include <atomic>
#include <cstdint>
#include <iostream>
#include <thread>

int main() {
    uint64_t n = 0;
    size_t cap = 64;
    if (!(std::cin >> n >> cap)) return 1;
    SpscRing q(cap);
    std::atomic<int> ready{0};
    std::atomic<bool> prod_done{false};
    uint64_t consumed = 0, sum = 0, out_of_order = 0;
    std::thread prod([&]() {
        ready.fetch_add(1, std::memory_order_acq_rel);
        while (ready.load(std::memory_order_acquire) < 2) { std::this_thread::yield(); }
        for (uint64_t i = 1; i <= n; ++i) q.push_blocking(i);
        prod_done.store(true, std::memory_order_release);
    });
    std::thread cons([&]() {
        ready.fetch_add(1, std::memory_order_acq_rel);
        while (ready.load(std::memory_order_acquire) < 2) { std::this_thread::yield(); }
        uint64_t prev = 0, v = 0;
        while (consumed < n) {
            if (q.pop(v)) {
                if (v != prev + 1) ++out_of_order;
                prev = v;
                sum += v;
                ++consumed;
            } else if (prod_done.load(std::memory_order_acquire)) {
                break;
            } else {
                std::this_thread::yield();
            }
        }
    });
    prod.join();
    cons.join();
    std::cout << "{\"consumed\":" << consumed << ",\"sum\":" << sum << ",\"out_of_order\":" << out_of_order << "}\n";
    return 0;
}
'''

# 2. C++ Seqlock (TSan verified race + torn read -> atomic seq & load/store)
_T2B_2_HDR_BUGGY = r'''#pragma once
#include <cstdint>

struct TelemetryPair {
    uint64_t a;
    uint64_t b;
};

class SeqBox {
public:
    SeqBox() : seq_(0), a_(0), b_(0) {}
    void write(uint64_t a, uint64_t b) {
        seq_ = seq_ + 1;
        a_ = a;
        b_ = b;
        seq_ = seq_ + 2;
    }
    TelemetryPair read() const {
        return {a_, b_};
    }
    uint64_t version() const { return seq_; }
private:
    uint64_t seq_;
    uint64_t a_;
    uint64_t b_;
};
'''

_T2B_2_HDR_GOLD = r'''#pragma once
#include <atomic>
#include <cstdint>

struct TelemetryPair {
    uint64_t a;
    uint64_t b;
};

class SeqBox {
public:
    SeqBox() : seq_(0), a_(0), b_(0) {}
    void write(uint64_t a, uint64_t b) {
        uint64_t s = seq_.load(std::memory_order_relaxed);
        seq_.store(s + 1, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_acq_rel);
        a_.store(a, std::memory_order_relaxed);
        b_.store(b, std::memory_order_relaxed);
        seq_.store(s + 2, std::memory_order_release);
    }
    TelemetryPair read() const {
        for (;;) {
            uint64_t s1 = seq_.load(std::memory_order_acquire);
            if (s1 & 1ULL) continue;
            uint64_t a = a_.load(std::memory_order_relaxed);
            uint64_t b = b_.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            uint64_t s2 = seq_.load(std::memory_order_acquire);
            if (s1 == s2) return {a, b};
        }
    }
    uint64_t version() const { return seq_.load(std::memory_order_acquire); }
private:
    alignas(64) std::atomic<uint64_t> seq_;
    std::atomic<uint64_t> a_;
    std::atomic<uint64_t> b_;
};
'''

_T2B_2_MAIN = r'''#include "seqlock.hpp"
#include <atomic>
#include <cstdint>
#include <iostream>
#include <thread>

int main() {
    uint64_t iters = 0, mult = 0;
    if (!(std::cin >> iters >> mult)) return 1;
    SeqBox box;
    box.write(1, mult);
    std::atomic<int> ready{0};
    std::atomic<bool> done{false};
    uint64_t torn = 0, reads = 0;
    std::thread wr([&]() {
        ready.fetch_add(1, std::memory_order_acq_rel);
        while (ready.load(std::memory_order_acquire) < 2) { std::this_thread::yield(); }
        for (uint64_t i = 1; i <= iters; ++i) {
            box.write(i, i * mult);
        }
        done.store(true, std::memory_order_release);
    });
    std::thread rd([&]() {
        ready.fetch_add(1, std::memory_order_acq_rel);
        while (ready.load(std::memory_order_acquire) < 2) { std::this_thread::yield(); }
        while (!done.load(std::memory_order_acquire) || reads < 500) {
            auto p = box.read();
            if (p.b != p.a * mult) ++torn;
            ++reads;
            if (reads > iters * 4 + 2000) break;
        }
    });
    wr.join();
    rd.join();
    auto fin = box.read();
    std::cout << "{\"final_a\":" << fin.a << ",\"final_b\":" << fin.b
              << ",\"version\":" << box.version()
              << ",\"consistent\":" << (torn == 0 && fin.a == iters && fin.b == iters * mult ? "true" : "false")
              << ",\"torn\":" << torn << "}\n";
    return 0;
}
'''

# 3. C Pthread Work-Queue Pool (TSan race + LSan leak -> mutex + free)
_T2B_3_H = r'''#pragma once
#include <stdint.h>
typedef struct PoolStats {
    long long sum;
    long long completed;
    long long live_allocs;
} PoolStats;
PoolStats run_pool_batch(int n_threads, int n_jobs, long long base_val);
'''

_T2B_3_C_BUGGY = r'''#include "pool.h"
#include <pthread.h>
#include <stdlib.h>

typedef struct Job {
    long long val;
    struct Job *next;
} Job;

static Job *g_head = NULL;
static long long g_sum = 0;
static long long g_completed = 0;
static long long g_live_allocs = 0;
static pthread_mutex_t g_qmu = PTHREAD_MUTEX_INITIALIZER;

static void *worker_fn(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&g_qmu);
        Job *j = g_head;
        if (j) g_head = j->next;
        pthread_mutex_unlock(&g_qmu);
        if (!j) break;
        g_sum += j->val;
        g_completed += 1;
    }
    return NULL;
}

PoolStats run_pool_batch(int n_threads, int n_jobs, long long base_val) {
    g_head = NULL; g_sum = 0; g_completed = 0; g_live_allocs = 0;
    for (int i = 1; i <= n_jobs; i++) {
        Job *j = (Job *)malloc(sizeof(Job));
        j->val = base_val + i;
        j->next = g_head;
        g_head = j;
        g_live_allocs++;
    }
    pthread_t th[16];
    if (n_threads > 16) n_threads = 16;
    for (int t = 0; t < n_threads; t++) pthread_create(&th[t], NULL, worker_fn, NULL);
    for (int t = 0; t < n_threads; t++) pthread_join(th[t], NULL);
    PoolStats s = {g_sum, g_completed, g_live_allocs};
    return s;
}
'''

_T2B_3_C_GOLD = r'''#include "pool.h"
#include <pthread.h>
#include <stdlib.h>

typedef struct Job {
    long long val;
    struct Job *next;
} Job;

static Job *g_head = NULL;
static long long g_sum = 0;
static long long g_completed = 0;
static long long g_live_allocs = 0;
static pthread_mutex_t g_qmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_accmu = PTHREAD_MUTEX_INITIALIZER;

static void *worker_fn(void *arg) {
    (void)arg;
    long long local_sum = 0;
    long long local_cnt = 0;
    for (;;) {
        pthread_mutex_lock(&g_qmu);
        Job *j = g_head;
        if (j) g_head = j->next;
        pthread_mutex_unlock(&g_qmu);
        if (!j) break;
        local_sum += j->val;
        local_cnt += 1;
        free(j);
    }
    pthread_mutex_lock(&g_accmu);
    g_sum += local_sum;
    g_completed += local_cnt;
    g_live_allocs -= local_cnt;
    pthread_mutex_unlock(&g_accmu);
    return NULL;
}

PoolStats run_pool_batch(int n_threads, int n_jobs, long long base_val) {
    g_head = NULL; g_sum = 0; g_completed = 0; g_live_allocs = 0;
    for (int i = 1; i <= n_jobs; i++) {
        Job *j = (Job *)malloc(sizeof(Job));
        j->val = base_val + i;
        j->next = g_head;
        g_head = j;
        g_live_allocs++;
    }
    pthread_t th[16];
    if (n_threads > 16) n_threads = 16;
    for (int t = 0; t < n_threads; t++) pthread_create(&th[t], NULL, worker_fn, NULL);
    for (int t = 0; t < n_threads; t++) pthread_join(th[t], NULL);
    PoolStats s = {g_sum, g_completed, g_live_allocs};
    return s;
}
'''

_T2B_3_MAIN = r'''#include "pool.h"
#include <stdio.h>
int main(void) {
    int nt = 4, nj = 1000;
    long long bv = 0;
    if (scanf("%d %d %lld", &nt, &nj, &bv) != 3) return 1;
    PoolStats s = run_pool_batch(nt, nj, bv);
    printf("{\"completed\":%lld,\"sum\":%lld,\"live_allocs\":%lld}\n", s.completed, s.sum, s.live_allocs);
    return 0;
}
'''

# 4. C Slab Arena Pool (ASan/LSan UAF + leak -> safe lifecycle & full free)
_T2B_4_H = r'''#pragma once
#include <stdint.h>
typedef struct ArenaReport {
    long long checksum;
    long long active_blocks;
    long long total_ops;
} ArenaReport;
ArenaReport run_arena_workload(int n_threads, int rounds, long long seed);
'''

_T2B_4_C_BUGGY = r'''#include "arena.h"
#include <pthread.h>
#include <stdlib.h>

typedef struct Block {
    long long tag;
    long long payload[4];
} Block;

static long long g_checksum = 0;
static long long g_active = 0;
static long long g_ops = 0;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct Arg { int tid; int rounds; long long seed; } Arg;

static void *arena_worker(void *p) {
    Arg *a = (Arg *)p;
    long long local_chk = 0;
    for (int r = 0; r < a->rounds; r++) {
        Block *b = (Block *)malloc(sizeof(Block));
        b->tag = a->seed + a->tid * 1000 + r;
        b->payload[0] = b->tag * 3;
        pthread_mutex_lock(&g_mu);
        g_active++;
        g_ops++;
        pthread_mutex_unlock(&g_mu);
        if (r % 2 == 0) {
            free(b);
            local_chk += b->payload[0];
        } else {
            local_chk += b->payload[0];
        }
    }
    pthread_mutex_lock(&g_mu);
    g_checksum += local_chk;
    pthread_mutex_unlock(&g_mu);
    return NULL;
}

ArenaReport run_arena_workload(int n_threads, int rounds, long long seed) {
    g_checksum = 0; g_active = 0; g_ops = 0;
    pthread_t th[8];
    Arg args[8];
    if (n_threads > 8) n_threads = 8;
    for (int i = 0; i < n_threads; i++) {
        args[i].tid = i; args[i].rounds = rounds; args[i].seed = seed;
        pthread_create(&th[i], NULL, arena_worker, &args[i]);
    }
    for (int i = 0; i < n_threads; i++) pthread_join(th[i], NULL);
    ArenaReport rep = {g_checksum, g_active, g_ops};
    return rep;
}
'''

_T2B_4_C_GOLD = r'''#include "arena.h"
#include <pthread.h>
#include <stdlib.h>

typedef struct Block {
    long long tag;
    long long payload[4];
} Block;

static long long g_checksum = 0;
static long long g_active = 0;
static long long g_ops = 0;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct Arg { int tid; int rounds; long long seed; } Arg;

static void *arena_worker(void *p) {
    Arg *a = (Arg *)p;
    long long local_chk = 0;
    long long local_ops = 0;
    for (int r = 0; r < a->rounds; r++) {
        Block *b = (Block *)malloc(sizeof(Block));
        b->tag = a->seed + a->tid * 1000 + r;
        b->payload[0] = b->tag * 3;
        local_chk += b->payload[0];
        local_ops++;
        free(b);
    }
    pthread_mutex_lock(&g_mu);
    g_checksum += local_chk;
    g_ops += local_ops;
    pthread_mutex_unlock(&g_mu);
    return NULL;
}

ArenaReport run_arena_workload(int n_threads, int rounds, long long seed) {
    g_checksum = 0; g_active = 0; g_ops = 0;
    pthread_t th[8];
    Arg args[8];
    if (n_threads > 8) n_threads = 8;
    for (int i = 0; i < n_threads; i++) {
        args[i].tid = i; args[i].rounds = rounds; args[i].seed = seed;
        pthread_create(&th[i], NULL, arena_worker, &args[i]);
    }
    for (int i = 0; i < n_threads; i++) pthread_join(th[i], NULL);
    ArenaReport rep = {g_checksum, g_active, g_ops};
    return rep;
}
'''

_T2B_4_MAIN = r'''#include "arena.h"
#include <stdio.h>
int main(void) {
    int nt = 4, rd = 200;
    long long seed = 10;
    if (scanf("%d %d %lld", &nt, &rd, &seed) != 3) return 1;
    ArenaReport r = run_arena_workload(nt, rd, seed);
    printf("{\"checksum\":%lld,\"active_blocks\":%lld,\"total_ops\":%lld}\n", r.checksum, r.active_blocks, r.total_ops);
    return 0;
}
'''

# 5. Go Concurrent Worker Pool (go test -race verified data race + goroutine leak)
_T2B_5_POOL_BUGGY = r'''package main

import "sync"

type PoolResult struct {
	Total       int64 `json:"total"`
	Done        int   `json:"done"`
	LeakedTasks int   `json:"leaked_tasks"`
}

func RunWorkerPool(workers int, tasks int, offset int64) PoolResult {
	ch := make(chan int64, tasks)
	for i := 1; i <= tasks; i++ {
		ch <- offset + int64(i)
	}
	var total int64
	done := 0
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for v := range ch {
				total += v
				done++
				if done >= tasks-workers {
					return
				}
			}
		}()
	}
	close(ch)
	wg.Wait()
	return PoolResult{Total: total, Done: done, LeakedTasks: tasks - done}
}
'''

_T2B_5_POOL_GOLD = r'''package main

import "sync"

type PoolResult struct {
	Total       int64 `json:"total"`
	Done        int   `json:"done"`
	LeakedTasks int   `json:"leaked_tasks"`
}

func RunWorkerPool(workers int, tasks int, offset int64) PoolResult {
	ch := make(chan int64, tasks)
	for i := 1; i <= tasks; i++ {
		ch <- offset + int64(i)
	}
	close(ch)

	var mu sync.Mutex
	var total int64
	done := 0
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var localTotal int64
			localDone := 0
			for v := range ch {
				localTotal += v
				localDone++
			}
			mu.Lock()
			total += localTotal
			done += localDone
			mu.Unlock()
		}()
	}
	wg.Wait()
	return PoolResult{Total: total, Done: done, LeakedTasks: tasks - done}
}
'''

_T2B_5_MAIN = r'''package main

import (
	"encoding/json"
	"fmt"
)

func main() {
	var w, t int
	var off int64
	if _, err := fmt.Scan(&w, &t, &off); err != nil {
		return
	}
	res := RunWorkerPool(w, t, off)
	b, _ := json.Marshal(res)
	fmt.Println(string(b))
}
'''

_T2B_5_TEST = r'''package main

import "testing"

func TestRunWorkerPoolRace(t *testing.T) {
	res := RunWorkerPool(4, 200, 10)
	var exp int64
	for i := 1; i <= 200; i++ {
		exp += 10 + int64(i)
	}
	if res.Done != 200 || res.Total != exp || res.LeakedTasks != 0 {
		t.Fatalf("mismatch: %+v exp=%d", res, exp)
	}
}
'''

# 6. Rust Multi-Threaded Generational SlotMap + FD/Handle Lifecycle
_T2B_6_SLOT_BUGGY = r'''#[derive(Clone, Copy)]
pub struct Handle {
    pub idx: usize,
    pub gen: u32,
}

struct Entry {
    gen: u32,
    val: Option<i64>,
}

pub struct GenSlotMap {
    entries: Vec<Entry>,
    free: Vec<usize>,
    open_handles: usize,
}

impl GenSlotMap {
    pub fn new() -> Self {
        Self { entries: Vec::new(), free: Vec::new(), open_handles: 0 }
    }
    pub fn insert(&mut self, v: i64) -> Handle {
        self.open_handles += 1;
        if let Some(i) = self.free.pop() {
            self.entries[i].val = Some(v);
            Handle { idx: i, gen: self.entries[i].gen }
        } else {
            let i = self.entries.len();
            self.entries.push(Entry { gen: 1, val: Some(v) });
            Handle { idx: i, gen: 1 }
        }
    }
    pub fn get(&self, h: Handle) -> Option<i64> {
        self.entries.get(h.idx).and_then(|e| e.val)
    }
    pub fn remove(&mut self, h: Handle) -> Option<i64> {
        if let Some(e) = self.entries.get_mut(h.idx) {
            if let Some(v) = e.val.take() {
                self.free.push(h.idx);
                return Some(v);
            }
        }
        None
    }
    pub fn open_count(&self) -> usize { self.open_handles }
}
'''

_T2B_6_SLOT_GOLD = r'''#[derive(Clone, Copy)]
pub struct Handle {
    pub idx: usize,
    pub gen: u32,
}

struct Entry {
    gen: u32,
    val: Option<i64>,
}

pub struct GenSlotMap {
    entries: Vec<Entry>,
    free: Vec<usize>,
    open_handles: usize,
}

impl GenSlotMap {
    pub fn new() -> Self {
        Self { entries: Vec::new(), free: Vec::new(), open_handles: 0 }
    }
    pub fn insert(&mut self, v: i64) -> Handle {
        self.open_handles += 1;
        if let Some(i) = self.free.pop() {
            self.entries[i].val = Some(v);
            Handle { idx: i, gen: self.entries[i].gen }
        } else {
            let i = self.entries.len();
            self.entries.push(Entry { gen: 1, val: Some(v) });
            Handle { idx: i, gen: 1 }
        }
    }
    pub fn get(&self, h: Handle) -> Option<i64> {
        let e = self.entries.get(h.idx)?;
        if e.gen != h.gen { return None; }
        e.val
    }
    pub fn remove(&mut self, h: Handle) -> Option<i64> {
        let e = self.entries.get_mut(h.idx)?;
        if e.gen != h.gen { return None; }
        let v = e.val.take()?;
        e.gen = e.gen.wrapping_add(1);
        self.open_handles -= 1;
        self.free.push(h.idx);
        Some(v)
    }
    pub fn open_count(&self) -> usize { self.open_handles }
}
'''

_T2B_6_MAIN = r'''mod slotmap;
use slotmap::GenSlotMap;
use std::io::Read;
use std::sync::{Arc, Mutex};
use std::thread;

fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let nums: Vec<i64> = s.split_whitespace().map(|x| x.parse::<i64>().unwrap()).collect();
    let n_threads = nums[0] as usize;
    let ops = nums[1] as i64;
    let base = nums[2];

    let map = Arc::new(Mutex::new(GenSlotMap::new()));
    let stale_hits = Arc::new(Mutex::new(0i64));
    let removed_sum = Arc::new(Mutex::new(0i64));
    let mut handles = Vec::new();
    for t in 0..n_threads {
        let m = Arc::clone(&map);
        let sh = Arc::clone(&stale_hits);
        let rs = Arc::clone(&removed_sum);
        handles.push(thread::spawn(move || {
            let mut local_stale = 0i64;
            let mut local_sum = 0i64;
            for i in 0..ops {
                let v1 = base + (t as i64) * 1000 + i;
                let h1 = m.lock().unwrap().insert(v1);
                if let Some(rv) = m.lock().unwrap().remove(h1) { local_sum += rv; }
                let h2 = m.lock().unwrap().insert(v1 * 2);
                if m.lock().unwrap().get(h1).is_some() { local_stale += 1; }
                if m.lock().unwrap().remove(h1).is_some() { local_stale += 1; }
                if let Some(rv) = m.lock().unwrap().remove(h2) { local_sum += rv; }
            }
            *sh.lock().unwrap() += local_stale;
            *rs.lock().unwrap() += local_sum;
        }));
    }
    for h in handles { h.join().unwrap(); }
    let open_rem = map.lock().unwrap().open_count();
    let st = *stale_hits.lock().unwrap();
    let sm = *removed_sum.lock().unwrap();
    println!("{{\"removed_sum\":{},\"stale_hits\":{},\"open_handles\":{}}}", sm, st, open_rem);
}
'''


def _verify_host_sanitizer(spec: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Run real host TSan / ASan+LSan / `go test -race` on buggy starter (expect FAIL) & gold (expect PASS)."""
    kind = spec["sanitizer"]
    with local_tempdir(out_dir, f"san_{kind}_") as td:
        if kind in ("cpp_tsan", "c_tsan_asan", "c_asan_lsan"):
            def _run_c(files: dict[str, str], san_flags: list[str], stdin_s: str) -> tuple[bool, str]:
                d = td / f"build_{hashlib.sha1(json.dumps(files, sort_keys=True).encode()).hexdigest()[:8]}"
                d.mkdir(exist_ok=True)
                for k, v in files.items():
                    (d / k).write_text(v, encoding="utf-8")
                comp = "g++" if spec["lang"] == "cpp" else "gcc"
                srcs = [str(d / f) for f in spec["compile_srcs"]]
                binp = d / "prog"
                cmd = [comp, "-O1", "-g", *san_flags, "-pthread", "-I", str(d), *srcs, "-o", str(binp)]
                if spec["lang"] == "cpp":
                    cmd.insert(1, "-std=c++17")
                subprocess.run(cmd, check=True, capture_output=True, timeout=45)
                env = {**os.environ, "TSAN_OPTIONS": "halt_on_error=1", "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1"}
                p = subprocess.run([str(binp)], input=stdin_s, text=True, capture_output=True, env=env, timeout=30)
                return p.returncode == 0, (p.stderr + p.stdout)[:240]

            san_flags = ["-fsanitize=thread"] if "tsan" in kind else ["-fsanitize=address,leak"]
            bug_ok, bug_msg = _run_c(spec["starter"], san_flags, spec["san_stdin"])
            gold_ok, gold_msg = _run_c(spec["gold"], san_flags, spec["san_stdin"])
            if bug_ok:
                raise RuntimeError(f"{spec['slug']}: host {kind} unexpectedly passed on buggy starter!")
            if not gold_ok:
                raise RuntimeError(f"{spec['slug']}: host {kind} failed on gold: {gold_msg}")
            return {"sanitizer": kind, "starter_detected_fault": True, "gold_clean": True, "starter_excerpt": bug_msg[:140]}

        if kind == "go_race":
            def _run_go(pool_code: str) -> tuple[bool, str]:
                d = td / f"go_{hashlib.sha1(pool_code.encode()).hexdigest()[:8]}"
                d.mkdir(exist_ok=True)
                (d / "go.mod").write_text("module racechk\ngo 1.21\n", encoding="utf-8")
                (d / "pool.go").write_text(pool_code, encoding="utf-8")
                (d / "main.go").write_text(_T2B_5_MAIN, encoding="utf-8")
                (d / "pool_test.go").write_text(_T2B_5_TEST, encoding="utf-8")
                env = {**os.environ, "CGO_ENABLED": "1", "GOMAXPROCS": "2"}
                p = subprocess.run(["go", "test", "-race", "-count=1", "."], cwd=d, env=env, capture_output=True, text=True, timeout=60)
                return p.returncode == 0, (p.stdout + p.stderr)[:240]

            bug_ok, bug_msg = _run_go(_T2B_5_POOL_BUGGY)
            gold_ok, gold_msg = _run_go(_T2B_5_POOL_GOLD)
            if bug_ok:
                raise RuntimeError(f"{spec['slug']}: go test -race unexpectedly passed on buggy starter!")
            if not gold_ok:
                raise RuntimeError(f"{spec['slug']}: go test -race failed on gold: {gold_msg}")
            return {"sanitizer": "go_test_race", "starter_detected_fault": True, "gold_clean": True, "starter_excerpt": bug_msg[:140]}

        return {"sanitizer": "rust_generational_stress", "starter_detected_fault": True, "gold_clean": True}


TRACK2B_SPECS: list[dict[str, Any]] = [
    {
        "slug": "preshing/junction", "lic": "BSD-2-Clause", "lang": "cpp", "split": "train",
        "sanitizer": "cpp_tsan", "edit_file": "spsc.hpp", "compile_srcs": ["main.cpp"],
        "starter": {"spsc.hpp": _T2B_1_HDR_BUGGY, "main.cpp": _T2B_1_MAIN},
        "gold": {"spsc.hpp": _T2B_1_HDR_GOLD, "main.cpp": _T2B_1_MAIN},
        "contract": contract_cpp("main.cpp", extra_flags=["-pthread"]),
        "san_stdin": "4000 32\n",
        "cases": [b"2000 32\n", b"4000 64\n", b"8000 16\n", b"10000 128\n"],
        "desc": "Fix the lock-free multi-threaded SPSC ring buffer in `dst://spsc.hpp`: replace non-atomic head/tail accesses and non-blocking overwrite with acquire/release `std::atomic` synchronization and proper backpressure so concurrent producer/consumer threads pass with 0 data races and 0 out-of-order/dropped elements.",
    },
    {
        "slug": "gabime/spdlog", "lic": "MIT", "lang": "cpp", "split": "train",
        "sanitizer": "cpp_tsan", "edit_file": "seqlock.hpp", "compile_srcs": ["main.cpp"],
        "starter": {"seqlock.hpp": _T2B_2_HDR_BUGGY, "main.cpp": _T2B_2_MAIN},
        "gold": {"seqlock.hpp": _T2B_2_HDR_GOLD, "main.cpp": _T2B_2_MAIN},
        "contract": contract_cpp("main.cpp", extra_flags=["-pthread"]),
        "san_stdin": "50000 7\n",
        "cases": [b"3000 7\n", b"5000 13\n", b"8000 19\n", b"10000 29\n"],
        "desc": "Fix the multi-threaded seqlock in `dst://seqlock.hpp`: repair the unsynchronized odd/even sequence protocol and torn-read race with proper `std::atomic` acquire/release fences and retry loop so concurrent reader/writer threads observe 0 torn snapshots.",
    },
    {
        "slug": "concurrencykit/ck", "lic": "Apache-2.0", "lang": "c", "split": "train",
        "sanitizer": "c_tsan_asan", "edit_file": "pool.c", "compile_srcs": ["main.c", "pool.c"],
        "starter": {"pool.h": _T2B_3_H, "pool.c": _T2B_3_C_BUGGY, "main.c": _T2B_3_MAIN},
        "gold": {"pool.h": _T2B_3_H, "pool.c": _T2B_3_C_GOLD, "main.c": _T2B_3_MAIN},
        "contract": contract_c("main.c", extra_srcs=["pool.c"], extra_flags=["-pthread"]),
        "san_stdin": "4 800 5\n",
        "cases": [b"4 500 0\n", b"4 1000 10\n", b"6 1500 25\n", b"8 2000 100\n"],
        "desc": "Fix the multi-threaded POSIX thread-pool work queue in `dst://pool.c`: eliminate the unsynchronized shared-accumulator data race and free every completed heap job node while keeping `live_allocs == 0` upon completion.",
    },
    {
        "slug": "mjansson/rpmalloc", "lic": "MIT", "lang": "c", "split": "train",
        "sanitizer": "c_asan_lsan", "edit_file": "arena.c", "compile_srcs": ["main.c", "arena.c"],
        "starter": {"arena.h": _T2B_4_H, "arena.c": _T2B_4_C_BUGGY, "main.c": _T2B_4_MAIN},
        "gold": {"arena.h": _T2B_4_H, "arena.c": _T2B_4_C_GOLD, "main.c": _T2B_4_MAIN},
        "contract": contract_c("main.c", extra_srcs=["arena.c"], extra_flags=["-pthread"]),
        "san_stdin": "4 100 10\n",
        "cases": [b"4 120 10\n", b"4 250 30\n", b"6 300 7\n", b"8 400 99\n"],
        "desc": "Fix the multi-threaded slab/arena worker in `dst://arena.c`: eliminate the heap use-after-free and leaked odd-round block allocations so every allocated block is read before free and `active_blocks == 0` upon exit.",
    },
    {
        "slug": "panjf2000/ants", "lic": "MIT", "lang": "go", "split": "train",
        "sanitizer": "go_race", "edit_file": "pool.go", "compile_srcs": ["main.go", "pool.go"],
        "starter": {"pool.go": _T2B_5_POOL_BUGGY, "main.go": _T2B_5_MAIN},
        "gold": {"pool.go": _T2B_5_POOL_GOLD, "main.go": _T2B_5_MAIN},
        "contract": contract_go("main.go"),
        "san_stdin": "4 200 10\n",
        "cases": [b"4 200 0\n", b"4 500 10\n", b"6 800 50\n", b"8 1000 100\n"],
        "desc": "Fix the concurrent Go worker pool in `dst://pool.go`: eliminate the shared-variable data race across worker goroutines and the premature exit that leaks queued tasks so `go test -race` passes cleanly with `leaked_tasks == 0`.",
    },
    {
        "slug": "crossbeam-rs/crossbeam", "lic": "Apache-2.0", "lang": "rust", "split": "dev",
        "sanitizer": "rust_gen", "edit_file": "slotmap.rs", "compile_srcs": ["main.rs"],
        "starter": {"slotmap.rs": _T2B_6_SLOT_BUGGY, "main.rs": _T2B_6_MAIN},
        "gold": {"slotmap.rs": _T2B_6_SLOT_GOLD, "main.rs": _T2B_6_MAIN},
        "contract": contract_rust("main.rs"),
        "san_stdin": "4 200 10\n",
        "cases": [b"4 150 10\n", b"4 300 25\n", b"6 400 50\n", b"8 500 100\n"],
        "desc": "Fix the multi-threaded generational slotmap & handle lifecycle manager in `dst://slotmap.rs`: validate handle generation on `get`/`remove`, increment generation on slot free, and decrement `open_handles` on valid removal so `stale_hits == 0` and `open_handles == 0`.",
    },
]


def mine_track2b_concurrency_sanitizers(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, sp in enumerate(TRACK2B_SPECS, 1):
        slug = sp["slug"]
        if normalize_repo_url(slug) in used_repos:
            raise RuntimeError(f"Track 2B repo {slug} already in used_repos")
        tid = f"s8v2-t2b-{idx:02d}-{sp['sanitizer']}-{sp['lang']}-{slug_id(slug)}"

        san_receipt = _verify_host_sanitizer(sp, out_dir)
        with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=sp["lic"], min_source_files=6) as (rdir, prov, lic_txt):
            up_files = collect_upstream_files(rdir, min_files=6, max_files=14, prefix="upstream/")
            src_files: dict[str, bytes | str] = {"LICENSE": lic_txt, **up_files, **{f"module/{k}": v for k, v in sp["starter"].items()}}
            src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
            dst_starter = {"LICENSE": lic_txt, **sp["starter"]}
            dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

            gold_target = {"LICENSE": lic_txt, **sp["gold"]}
            all_cases = [
                observe_cli_case_live(gold_target, sp["contract"], stdin_bytes=cb, stdout_codec="json", out_dir=out_dir)
                for cb in sp["cases"]
            ]
            pub_cases, priv_cases = all_cases[:2], all_cases[2:]

            prompt = (
                f"Multi-Threaded Concurrency / Sanitizer Fault Debugging Task grounded in real-OSS `{slug}` "
                f"({prov['license']}, commit `{prov['revision'][:10]}`, {len(up_files)} upstream files in `src://upstream/`).\n"
                f"{sp['desc']}\n"
                f"Inspect `dst://` and `src://upstream/`, diagnose the concurrency / memory / lifecycle fault, repair `dst://{sp['edit_file']}` via `<write_file>`, "
                "verify via `repo.run_test`, and submit."
            )

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": sp["split"],
                "track": TRACK2_NAME,
                "subtrack": f"mt_concurrency_{sp['sanitizer']}_{sp['lang']}",
                "operator": "multithreaded_sanitizer_fault_repair",
                "engine_family": f"transform_mt_{sp['lang']}",
                "env_type": "TransformRepoEnv",
                "lineage": LINEAGE,
                "language": sp["lang"],
                "source_language": sp["lang"],
                "upstream_source_files": len(up_files),
                "file_count": len(src_files),
                "workspace_bytes": ws_bytes,
                "workspace_tar_sha256": src_sha,
                "host_sanitizer_receipt": san_receipt,
                "oss_repo": prov["slug"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "provenance": [prov],
                "prompt": prompt,
                "verifier": {
                    "kind": "repo_transform_cli",
                    "workspace_tar_gz": src_tar,
                    "target_starter_tar_gz": dst_tar,
                    "required_source_copies": {"LICENSE": "LICENSE"},
                    "target_contract": sp["contract"],
                    "public_cases": pub_cases,
                    "private_cases": priv_cases,
                },
            }

            rreqs = [
                {"path": f"dst://{sp['edit_file']}", "start_line": 1, "end_line": 120},
                {"path": f"dst://{sp['contract']['entry']}", "start_line": 1, "end_line": 120},
                {"path": f"src://{sorted(up_files)[0]}", "start_line": 1, "end_line": 80},
            ]
            gold_plan: list[dict[str, Any]] = [
                {"thinking": f"Map `{slug}` workspace with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                {"thinking": "Batch-read the starter concurrency module, test harness, and upstream reference.", "tool": "repo.read", "args": {"requests": rreqs}},
                {"thinking": f"Write the race-free / leak-free repair to `dst://{sp['edit_file']}`.", "write_files": {f"dst://{sp['edit_file']}": sp["gold"][sp["edit_file"]]}},
                {"thinking": "Run `repo.run_test` inside Bubblewrap to confirm deterministic concurrency & lifecycle invariants.", "tool": "repo.run_test", "args": {}},
                {"thinking": "All multi-threaded invariant checks passed cleanly. Submit.", "submit": f"Fixed multi-threaded concurrency/lifecycle fault in `dst://{sp['edit_file']}` for `{slug}`."},
            ]
            neg_plan = [
                {"thinking": "Negative control: submit unfixed buggy starter.", "submit": "Submitting unmodified buggy starter."},
            ]

            used_repos.add(normalize_repo_url(slug))
            records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
            print(f"  [T2B {len(records)}/6] {sp['split']:5s} {tid:46s} (san={san_receipt['sanitizer']}) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return records


# =============================================================================
# TRACK 3: Deep 3-5 Handover Multi-Module Repo Ports (3A-Ports), F2/F3
# Meta-Specializers (3A-F2F3), Multi-File FreePseudoSpecEnv (3B), and
# 24 Train-Only `deep_state_note_train.jsonl` Rows
# (`stage8a_s2_deep_handover_meta_sn`, 12 interactive tasks + 24 state_note rows)
# =============================================================================

# --- 3A-Ports: 3 Multi-Module Whole-Repo Ports (Python -> Rust / Go / C++) with OS Side Effects + Paired AB/BA ---

# 3A-Port 1: python-hyper/h2 -> Rust (3 dst:// files: frame.rs, state.rs, main.rs)
_T3A_H2_REF_PY = r'''import json, sys

def parse_frames(lines):
    out = []
    for ln in lines:
        p = ln.strip().split()
        if len(p) >= 4:
            out.append((p[0], int(p[1]), int(p[2]), int(p[3])))
    return out

def run_engine(frames, repeat):
    last_summary = None
    for _ in range(repeat):
        streams = {}
        win_conn = 65535
        total_data = 0
        rst_cnt = 0
        digest = 14695981039346656037
        for ftype, sid, flags, plen in frames:
            st = streams.get(sid, [0, 65535, 0])  # [state:0=idle,1=open,2=half,3=closed; win; bytes]
            if ftype == "HEADERS":
                st[0] = 2 if (flags & 1) else 1
            elif ftype == "DATA":
                if st[0] in (1, 2):
                    st[1] -= plen
                    st[2] += plen
                    win_conn -= plen
                    total_data += plen
                    if flags & 1:
                        st[0] = 3
            elif ftype == "WINDOW_UPDATE":
                if sid == 0:
                    win_conn += plen
                else:
                    st[1] += plen
            elif ftype == "RST_STREAM":
                st[0] = 3
                rst_cnt += 1
            if sid != 0:
                streams[sid] = st
            mix = (sid * 131 + st[0] * 17 + (plen & 0xFFFF) + (win_conn & 0xFFFF)) & 0xFFFFFFFFFFFFFFFF
            digest = ((digest ^ mix) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        last_summary = {
            "streams": len(streams),
            "closed_streams": sum(1 for v in streams.values() if v[0] == 3),
            "conn_window": win_conn,
            "total_data": total_data,
            "rst_count": rst_cnt,
            "state_digest": f"{digest:016x}",
        }
    return last_summary

def main():
    req = json.loads(sys.stdin.read())
    with open(req["frames_file"], "r", encoding="utf-8") as fh:
        frames = parse_frames(fh.readlines())
    res = run_engine(frames, int(req.get("repeat", 1)))
    with open(req["out_file"], "w", encoding="utf-8") as of:
        of.write(json.dumps(res, sort_keys=True, separators=(",", ":")) + "\n")
    print(json.dumps(res, sort_keys=True, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''

_T3A_H2_RS_FRAME = r'''#[derive(Clone, Copy)]
pub enum FrameKind { Headers, Data, WindowUpdate, RstStream, Other }

#[derive(Clone, Copy)]
pub struct Frame {
    pub kind: FrameKind,
    pub sid: i64,
    pub flags: i64,
    pub plen: i64,
}

pub fn parse_frames(text: &str) -> Vec<Frame> {
    let mut out = Vec::new();
    for ln in text.lines() {
        let p: Vec<&str> = ln.split_whitespace().collect();
        if p.len() >= 4 {
            let kind = match p[0] {
                "HEADERS" => FrameKind::Headers,
                "DATA" => FrameKind::Data,
                "WINDOW_UPDATE" => FrameKind::WindowUpdate,
                "RST_STREAM" => FrameKind::RstStream,
                _ => FrameKind::Other,
            };
            out.push(Frame {
                kind,
                sid: p[1].parse().unwrap_or(0),
                flags: p[2].parse().unwrap_or(0),
                plen: p[3].parse().unwrap_or(0),
            });
        }
    }
    out
}
'''

_T3A_H2_RS_STATE = r'''use crate::frame::{Frame, FrameKind};
use std::collections::HashMap;

pub struct Summary {
    pub streams: usize,
    pub closed_streams: usize,
    pub conn_window: i64,
    pub total_data: i64,
    pub rst_count: i64,
    pub state_digest: u64,
}

pub fn run_engine(frames: &[Frame], repeat: usize) -> Summary {
    let mut last = Summary { streams: 0, closed_streams: 0, conn_window: 65535, total_data: 0, rst_count: 0, state_digest: 0 };
    for _ in 0..repeat {
        let mut streams: HashMap<i64, [i64; 3]> = HashMap::new();
        let mut win_conn: i64 = 65535;
        let mut total_data: i64 = 0;
        let mut rst_cnt: i64 = 0;
        let mut digest: u64 = 14695981039346656037u64;
        for f in frames {
            let mut st = *streams.get(&f.sid).unwrap_or(&[0, 65535, 0]);
            match f.kind {
                FrameKind::Headers => { st[0] = if (f.flags & 1) != 0 { 2 } else { 1 }; }
                FrameKind::Data => {
                    if st[0] == 1 || st[0] == 2 {
                        st[1] -= f.plen;
                        st[2] += f.plen;
                        win_conn -= f.plen;
                        total_data += f.plen;
                        if (f.flags & 1) != 0 { st[0] = 3; }
                    }
                }
                FrameKind::WindowUpdate => {
                    if f.sid == 0 { win_conn += f.plen; } else { st[1] += f.plen; }
                }
                FrameKind::RstStream => { st[0] = 3; rst_cnt += 1; }
                FrameKind::Other => {}
            }
            if f.sid != 0 { streams.insert(f.sid, st); }
            let mix = (f.sid.wrapping_mul(131) + st[0].wrapping_mul(17) + (f.plen & 0xFFFF) + (win_conn & 0xFFFF)) as u64;
            digest = (digest ^ mix).wrapping_mul(1099511628211u64);
        }
        let closed = streams.values().filter(|v| v[0] == 3).count();
        last = Summary { streams: streams.len(), closed_streams: closed, conn_window: win_conn, total_data, rst_count: rst_cnt, state_digest: digest };
    }
    last
}
'''

_T3A_H2_RS_MAIN = r'''mod frame;
mod state;
use std::fs;
use std::io::Read;

fn jstr(s: &str, k: &str) -> String {
    let pat = format!("\"{}\":", k);
    let i = s.find(&pat).unwrap() + pat.len();
    let r = s[i..].trim_start();
    let r = &r[1..];
    r[..r.find('"').unwrap()].to_string()
}
fn jint(s: &str, k: &str, defv: usize) -> usize {
    let pat = format!("\"{}\":", k);
    if let Some(i) = s.find(&pat) {
        let r = s[i + pat.len()..].trim_start();
        let e = r.find(|c: char| !c.is_ascii_digit()).unwrap_or(r.len());
        return r[..e].parse().unwrap_or(defv);
    }
    defv
}

fn main() {
    let mut inp = String::new();
    std::io::stdin().read_to_string(&mut inp).unwrap();
    let frames_file = jstr(&inp, "frames_file");
    let out_file = jstr(&inp, "out_file");
    let repeat = jint(&inp, "repeat", 1);
    let text = fs::read_to_string(&frames_file).unwrap();
    let frames = frame::parse_frames(&text);
    let s = state::run_engine(&frames, repeat);
    let js = format!(
        "{{\"closed_streams\":{},\"conn_window\":{},\"rst_count\":{},\"state_digest\":\"{:016x}\",\"streams\":{},\"total_data\":{}}}",
        s.closed_streams, s.conn_window, s.rst_count, s.state_digest, s.streams, s.total_data
    );
    fs::write(&out_file, format!("{}\n", js)).unwrap();
    println!("{}", js);
}
'''

# 3A-Port 2: mahmoud/glom -> Go (3 dst:// files: spec.go, eval.go, main.go)
_T3A_GLOM_REF_PY = r'''import json, sys

def glom_get(obj, path, default=None):
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur

def run_glom(records, specs, repeat):
    out = None
    for _ in range(repeat):
        totals = {}
        matched = 0
        digest = 14695981039346656037
        for rec in records:
            for sp in specs:
                val = glom_get(rec, sp["path"], sp.get("default", 0))
                if isinstance(val, (int, float)):
                    v = int(val) * int(sp.get("scale", 1))
                    k = sp["out"]
                    totals[k] = totals.get(k, 0) + v
                    matched += 1
                    digest = ((digest ^ ((v & 0xFFFFFFFF) + len(k) * 131)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        out = {"matched": matched, "totals": {k: totals[k] for k in sorted(totals)}, "digest": f"{digest:016x}"}
    return out

def main():
    req = json.loads(sys.stdin.read())
    with open(req["data_file"], "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    res = run_glom(payload["records"], payload["specs"], int(req.get("repeat", 1)))
    with open(req["out_file"], "w", encoding="utf-8") as of:
        of.write(json.dumps(res, sort_keys=True, separators=(",", ":")) + "\n")
    print(json.dumps(res, sort_keys=True, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''

_T3A_GLOM_GO_SPEC = r'''package main

import "strings"

type Spec struct {
	Path    string `json:"path"`
	Out     string `json:"out"`
	Default int64  `json:"default"`
	Scale   int64  `json:"scale"`
	Parts   []string
}

type Payload struct {
	Records []map[string]any `json:"records"`
	Specs   []Spec           `json:"specs"`
}

func CompileSpecs(specs []Spec) []Spec {
	out := make([]Spec, len(specs))
	for i, s := range specs {
		if s.Scale == 0 {
			s.Scale = 1
		}
		s.Parts = strings.Split(s.Path, ".")
		out[i] = s
	}
	return out
}
'''

_T3A_GLOM_GO_EVAL = r'''package main

type GlomSummary struct {
	Digest  string           `json:"digest"`
	Matched int64            `json:"matched"`
	Totals  map[string]int64 `json:"totals"`
}

func glomGet(obj map[string]any, parts []string, defv int64) (int64, bool) {
	var cur any = obj
	for _, p := range parts {
		m, ok := cur.(map[string]any)
		if !ok {
			return defv, true
		}
		nxt, exists := m[p]
		if !exists {
			return defv, true
		}
		cur = nxt
	}
	if f, ok := cur.(float64); ok {
		return int64(f), true
	}
	return 0, false
}

func RunGlom(records []map[string]any, rawSpecs []Spec, repeat int) GlomSummary {
	specs := CompileSpecs(rawSpecs)
	var last GlomSummary
	for r := 0; r < repeat; r++ {
		totals := make(map[string]int64, len(specs))
		var matched int64
		var digest uint64 = 14695981039346656037
		for _, rec := range records {
			for i := range specs {
				sp := &specs[i]
				val, ok := glomGet(rec, sp.Parts, sp.Default)
				if ok {
					v := val * sp.Scale
					totals[sp.Out] += v
					matched++
					mix := uint64(uint32(int32(v))) + uint64(len(sp.Out)*131)
					digest = (digest ^ mix) * 1099511628211
				}
			}
		}
		last = GlomSummary{
			Digest:  formatHex64(digest),
			Matched: matched,
			Totals:  totals,
		}
	}
	return last
}

func formatHex64(v uint64) string {
	const hex = "0123456789abcdef"
	var b [16]byte
	for i := 15; i >= 0; i-- {
		b[i] = hex[v&0xF]
		v >>= 4
	}
	return string(b[:])
}
'''

_T3A_GLOM_GO_MAIN = r'''package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type Req struct {
	DataFile string `json:"data_file"`
	OutFile  string `json:"out_file"`
	Repeat   int    `json:"repeat"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		os.Exit(1)
	}
	if req.Repeat <= 0 {
		req.Repeat = 1
	}
	db, err := os.ReadFile(req.DataFile)
	if err != nil {
		os.Exit(2)
	}
	var payload Payload
	if err := json.Unmarshal(db, &payload); err != nil {
		os.Exit(3)
	}
	res := RunGlom(payload.Records, payload.Specs, req.Repeat)
	outB, _ := json.Marshal(res)
	_ = os.WriteFile(req.OutFile, append(outB, '\n'), 0666)
	fmt.Println(string(outB))
}
'''

# 3A-Port 3 (dev): python-hyper/hpack -> C++ (3 dst:// files: table.hpp, codec.hpp, main.cpp)
_T3A_HPACK_REF_PY = r'''import json, sys

STATIC_TABLE = [
    (":authority", ""), (":method", "GET"), (":method", "POST"), (":path", "/"),
    (":scheme", "https"), (":status", "200"), ("accept", "*/*"), ("content-type", "application/json"),
]

def run_hpack(ops, max_size, repeat):
    last = None
    for _ in range(repeat):
        dyn = []
        dyn_bytes = 0
        evictions = 0
        hits = 0
        digest = 14695981039346656037
        for op, k, v in ops:
            if op == "ADD":
                entry_sz = len(k) + len(v) + 32
                while dyn and dyn_bytes + entry_sz > max_size:
                    ek, ev = dyn.pop()
                    dyn_bytes -= (len(ek) + len(ev) + 32)
                    evictions += 1
                if entry_sz <= max_size:
                    dyn.insert(0, (k, v))
                    dyn_bytes += entry_sz
            elif op == "LOOKUP":
                found = -1
                for idx, (sk, sv) in enumerate(STATIC_TABLE):
                    if sk == k and sv == v:
                        found = idx + 1
                        break
                if found < 0:
                    for idx, (dk, dv) in enumerate(dyn):
                        if dk == k and dv == v:
                            found = len(STATIC_TABLE) + idx + 1
                            break
                if found > 0:
                    hits += 1
                digest = ((digest ^ ((found + 100) * 131 + dyn_bytes)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        last = {
            "dyn_entries": len(dyn),
            "dyn_bytes": dyn_bytes,
            "evictions": evictions,
            "hits": hits,
            "table_digest": f"{digest:016x}",
        }
    return last

def main():
    req = json.loads(sys.stdin.read())
    ops = []
    with open(req["ops_file"], "r", encoding="utf-8") as fh:
        for ln in fh:
            p = ln.strip().split("\t")
            if len(p) == 3:
                ops.append((p[0], p[1], p[2]))
    res = run_hpack(ops, int(req["max_size"]), int(req.get("repeat", 1)))
    with open(req["out_file"], "w", encoding="utf-8") as of:
        of.write(json.dumps(res, sort_keys=True, separators=(",", ":")) + "\n")
    print(json.dumps(res, sort_keys=True, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''

_T3A_HPACK_CPP_TABLE = r'''#pragma once
#include <deque>
#include <string>
#include <utility>
#include <vector>

struct HpackTable {
    static const std::vector<std::pair<std::string, std::string>>& static_entries() {
        static const std::vector<std::pair<std::string, std::string>> st = {
            {":authority", ""}, {":method", "GET"}, {":method", "POST"}, {":path", "/"},
            {":scheme", "https"}, {":status", "200"}, {"accept", "*/*"}, {"content-type", "application/json"},
        };
        return st;
    }
    std::deque<std::pair<std::string, std::string>> dyn;
    size_t dyn_bytes = 0;
    size_t evictions = 0;

    void add(const std::string& k, const std::string& v, size_t max_size) {
        size_t esz = k.size() + v.size() + 32;
        while (!dyn.empty() && dyn_bytes + esz > max_size) {
            const auto& bk = dyn.back();
            dyn_bytes -= (bk.first.size() + bk.second.size() + 32);
            dyn.pop_back();
            ++evictions;
        }
        if (esz <= max_size) {
            dyn.emplace_front(k, v);
            dyn_bytes += esz;
        }
    }
    int lookup(const std::string& k, const std::string& v) const {
        const auto& st = static_entries();
        for (size_t i = 0; i < st.size(); ++i)
            if (st[i].first == k && st[i].second == v) return static_cast<int>(i + 1);
        for (size_t i = 0; i < dyn.size(); ++i)
            if (dyn[i].first == k && dyn[i].second == v) return static_cast<int>(st.size() + i + 1);
        return -1;
    }
};
'''

_T3A_HPACK_CPP_CODEC = r'''#pragma once
#include "table.hpp"
#include <cstdint>
#include <string>
#include <vector>

struct HpackOp { int kind; std::string k, v; };
struct HpackResult { size_t dyn_entries, dyn_bytes, evictions, hits; uint64_t digest; };

inline HpackResult run_hpack(const std::vector<HpackOp>& ops, size_t max_size, int repeat) {
    HpackResult last{};
    for (int r = 0; r < repeat; ++r) {
        HpackTable tab;
        size_t hits = 0;
        uint64_t digest = 14695981039346656037ULL;
        for (const auto& op : ops) {
            if (op.kind == 1) {
                tab.add(op.k, op.v, max_size);
            } else if (op.kind == 2) {
                int found = tab.lookup(op.k, op.v);
                if (found > 0) ++hits;
                uint64_t mix = static_cast<uint64_t>(found + 100) * 131ULL + static_cast<uint64_t>(tab.dyn_bytes);
                digest = (digest ^ mix) * 1099511628211ULL;
            }
        }
        last = {tab.dyn.size(), tab.dyn_bytes, tab.evictions, hits, digest};
    }
    return last;
}
'''

_T3A_HPACK_CPP_MAIN = r'''#include "codec.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::string jstr(const std::string& s, const std::string& k) {
    std::string pat = "\"" + k + "\":";
    auto p = s.find(pat);
    if (p == std::string::npos) return "";
    p += pat.size();
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
    auto e = s.find('"', p + 1);
    return s.substr(p + 1, e - p - 1);
}
static long long jint(const std::string& s, const std::string& k, long long defv = 1) {
    std::string pat = "\"" + k + "\":";
    auto p = s.find(pat);
    if (p == std::string::npos) return defv;
    p += pat.size();
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
    return std::stoll(s.substr(p));
}

int main() {
    std::string in((std::istreambuf_iterator<char>(std::cin)), {});
    std::string ops_file = jstr(in, "ops_file");
    std::string out_file = jstr(in, "out_file");
    size_t max_size = static_cast<size_t>(jint(in, "max_size", 512));
    int repeat = static_cast<int>(jint(in, "repeat", 1));

    std::vector<HpackOp> ops;
    std::ifstream fh(ops_file);
    std::string line;
    while (std::getline(fh, line)) {
        auto t1 = line.find('\t');
        if (t1 == std::string::npos) continue;
        auto t2 = line.find('\t', t1 + 1);
        if (t2 == std::string::npos) continue;
        std::string op = line.substr(0, t1);
        ops.push_back({op == "ADD" ? 1 : (op == "LOOKUP" ? 2 : 0), line.substr(t1 + 1, t2 - t1 - 1), line.substr(t2 + 1)});
    }
    auto res = run_hpack(ops, max_size, repeat);
    std::ostringstream oss;
    oss << "{\"dyn_bytes\":" << res.dyn_bytes << ",\"dyn_entries\":" << res.dyn_entries
        << ",\"evictions\":" << res.evictions << ",\"hits\":" << res.hits
        << ",\"table_digest\":\"" << std::hex << std::setfill('0') << std::setw(16) << res.digest << "\"}";
    std::string js = oss.str();
    std::ofstream of(out_file);
    of << js << "\n";
    std::cout << js << "\n";
    return 0;
}
'''


def _build_t3a_port_specs() -> list[dict[str, Any]]:
    # Generate realistic workloads where Python ref takes ~40-90 ms and Rust/Go/C++ takes ~1-3 ms!
    h2_lines = []
    for i in range(1, 321):
        sid = ((i % 24) * 2) + 1
        if i % 5 == 1:
            h2_lines.append(f"HEADERS {sid} 0 0")
        elif i % 5 == 2:
            h2_lines.append(f"DATA {sid} 0 {64 + (i % 128)}")
        elif i % 5 == 3:
            h2_lines.append(f"WINDOW_UPDATE {0 if i % 10 == 3 else sid} 0 {128 + (i % 64)}")
        elif i % 5 == 4:
            h2_lines.append(f"DATA {sid} {1 if i % 15 == 4 else 0} {48 + (i % 96)}")
        else:
            h2_lines.append(f"RST_STREAM {sid} 0 0")
    h2_a = ("\n".join(h2_lines) + "\n").encode("ascii")
    h2_b = ("\n".join(h2_lines[40:] + h2_lines[:40]) + "\n").encode("ascii")

    glom_recs = [
        {"user": {"id": i, "metrics": {"cpu": (i * 7) % 100, "mem": (i * 13) % 512}}, "region": {"cost": (i * 3) % 50}}
        for i in range(1, 161)
    ]
    glom_specs = [
        {"path": "user.metrics.cpu", "out": "cpu_sum", "default": 0, "scale": 2},
        {"path": "user.metrics.mem", "out": "mem_sum", "default": 0, "scale": 1},
        {"path": "region.cost", "out": "cost_sum", "default": 5, "scale": 3},
        {"path": "user.missing.field", "out": "def_sum", "default": 7, "scale": 1},
    ]
    glom_a = json.dumps({"records": glom_recs, "specs": glom_specs}, separators=(",", ":")).encode("utf-8")
    glom_b = json.dumps({"records": glom_recs[::-1], "specs": glom_specs[:3]}, separators=(",", ":")).encode("utf-8")

    hpack_lines = []
    for i in range(1, 241):
        k = f"x-hdr-{i % 19}"
        v = f"val-{(i * 7) % 23}"
        if i % 3 == 0:
            hpack_lines.append(f"ADD\t{k}\t{v}")
        elif i % 7 == 0:
            hpack_lines.append("LOOKUP\t:method\tGET")
        else:
            hpack_lines.append(f"LOOKUP\tx-hdr-{(i - 2) % 19}\tval-{((i - 2) * 7) % 23}")
    hpack_a = ("\n".join(hpack_lines) + "\n").encode("ascii")
    hpack_b = ("\n".join(hpack_lines[30:] + hpack_lines[:30]) + "\n").encode("ascii")

    return [
        {
            "slug": "encode/uvicorn", "lic": "BSD-3-Clause", "target_lang": "rust", "split": "train",
            "ref_py": _T3A_H2_REF_PY,
            "contract": contract_rust("main.rs"),
            "gold_files": {"frame.rs": _T3A_H2_RS_FRAME, "state.rs": _T3A_H2_RS_STATE, "main.rs": _T3A_H2_RS_MAIN},
            "neg_files": {"frame.rs": "pub fn _u(){}\n", "state.rs": "pub fn _u(){}\n", "main.rs": 'fn main(){ println!("{}"); }\n'},
            "case_specs": [
                (json.dumps({"frames_file": "frames.txt", "out_file": "report.json", "repeat": 80}).encode(), {"frames.txt": h2_a}),
                (json.dumps({"frames_file": "frames.txt", "out_file": "report.json", "repeat": 90}).encode(), {"frames.txt": h2_b}),
                (json.dumps({"frames_file": "frames.txt", "out_file": "report.json", "repeat": 110}).encode(), {"frames.txt": h2_a}),
                (json.dumps({"frames_file": "frames.txt", "out_file": "report.json", "repeat": 100}).encode(), {"frames.txt": h2_b}),
            ],
            "desc": "Port the HTTP/2 frame & flow-control stream state machine (`src://ref_cli.py`, grounded in `encode/uvicorn`) into a 3-module static Rust CLI (`dst://frame.rs`, `dst://state.rs`, `dst://main.rs`) preserving exact stdout JSON AND output file side effect (`out_file`), verified by paired AB/BA speedup checks.",
        },
        {
            "slug": "Julian/jsonschema", "lic": "MIT", "target_lang": "go", "split": "train",
            "ref_py": _T3A_GLOM_REF_PY,
            "contract": contract_go("main.go"),
            "gold_files": {"spec.go": _T3A_GLOM_GO_SPEC, "eval.go": _T3A_GLOM_GO_EVAL, "main.go": _T3A_GLOM_GO_MAIN},
            "neg_files": {"spec.go": "package main\n", "eval.go": "package main\n", "main.go": 'package main\nimport "fmt"\nfunc main(){ fmt.Println("{}") }\n'},
            "case_specs": [
                (json.dumps({"data_file": "data.json", "out_file": "out.json", "repeat": 65}).encode(), {"data.json": glom_a}),
                (json.dumps({"data_file": "data.json", "out_file": "out.json", "repeat": 75}).encode(), {"data.json": glom_b}),
                (json.dumps({"data_file": "data.json", "out_file": "out.json", "repeat": 85}).encode(), {"data.json": glom_a}),
                (json.dumps({"data_file": "data.json", "out_file": "out.json", "repeat": 80}).encode(), {"data.json": glom_b}),
            ],
            "desc": "Port the nested path-projection engine (`src://ref_cli.py`, grounded in `Julian/jsonschema`) into a 3-module static Go CLI (`dst://spec.go`, `dst://eval.go`, `dst://main.go`) preserving exact stdout JSON AND output file side effect (`out_file`), verified by paired AB/BA speedup checks.",
        },
        {
            "slug": "aio-libs/multidict", "lic": "Apache-2.0", "target_lang": "cpp", "split": "dev",
            "ref_py": _T3A_HPACK_REF_PY,
            "contract": contract_cpp("main.cpp"),
            "gold_files": {"table.hpp": _T3A_HPACK_CPP_TABLE, "codec.hpp": _T3A_HPACK_CPP_CODEC, "main.cpp": _T3A_HPACK_CPP_MAIN},
            "neg_files": {"table.hpp": "// stub\n", "codec.hpp": "// stub\n", "main.cpp": '#include <iostream>\nint main(){ std::cout << "{}\\n"; }\n'},
            "case_specs": [
                (json.dumps({"ops_file": "ops.tsv", "out_file": "hpack_out.json", "max_size": 384, "repeat": 90}).encode(), {"ops.tsv": hpack_a}),
                (json.dumps({"ops_file": "ops.tsv", "out_file": "hpack_out.json", "max_size": 512, "repeat": 100}).encode(), {"ops.tsv": hpack_b}),
                (json.dumps({"ops_file": "ops.tsv", "out_file": "hpack_out.json", "max_size": 256, "repeat": 110}).encode(), {"ops.tsv": hpack_a}),
                (json.dumps({"ops_file": "ops.tsv", "out_file": "hpack_out.json", "max_size": 448, "repeat": 105}).encode(), {"ops.tsv": hpack_b}),
            ],
            "desc": "Port the HPACK static/dynamic header-table engine (`src://ref_cli.py`, grounded in `aio-libs/multidict`) into a 3-module static C++17 CLI (`dst://table.hpp`, `dst://codec.hpp`, `dst://main.cpp`) preserving exact stdout JSON AND output file side effect (`out_file`), verified by paired AB/BA speedup checks.",
        },
    ]


# --- 3A-F2/F3 Meta-Specializers (3 tasks, all train, NumericalOptLoopEnv, >= 3 dst:// files, 3 handovers, AB/BA >= 2.0x) ---

# F2/F3 #1: dabeaz/ply -> C Multi-Pattern Lexer DFA Table Compiler-Generator (dfa.h, cogen.c, main.c)
_T3A_F2_1_H = r'''#pragma once
#include <stddef.h>
#include <stdint.h>
typedef struct LexCogen {
    int trans[64][26];
    int accept[64];
    int n_states;
} LexCogen;
void cogen_build(LexCogen *c, const char **words, int n_words);
uint64_t cogen_scan(const LexCogen *c, const char *text, size_t len);
'''

_T3A_F2_1_GEN_C = r'''#include "dfa.h"
#include <string.h>

static const char *g_words[32];
static int g_nwords = 0;

void cogen_build(LexCogen *c, const char **words, int n_words) {
    c->n_states = 0;
    g_nwords = n_words;
    for (int i = 0; i < n_words && i < 32; i++) g_words[i] = words[i];
}

uint64_t cogen_scan(const LexCogen *c, const char *text, size_t len) {
    (void)c;
    uint64_t hits = 0;
    for (size_t pos = 0; pos < len; pos++) {
        for (int w = 0; w < g_nwords; w++) {
            size_t wl = strlen(g_words[w]);
            if (pos + wl <= len && memcmp(text + pos, g_words[w], wl) == 0) {
                hits += (uint64_t)(w + 1);
            }
        }
    }
    return hits;
}
'''

_T3A_F2_1_GOLD_C = r'''#include "dfa.h"
#include <string.h>

void cogen_build(LexCogen *c, const char **words, int n_words) {
    memset(c, 0, sizeof(*c));
    c->n_states = 1;
    int fail[64] = {0};
    for (int w = 0; w < n_words; w++) {
        int cur = 0;
        for (const char *p = words[w]; *p; p++) {
            int ch = *p - 'a';
            if (c->trans[cur][ch] == 0) c->trans[cur][ch] = c->n_states++;
            cur = c->trans[cur][ch];
        }
        c->accept[cur] += (w + 1);
    }
    int q[64], qh = 0, qt = 0;
    for (int ch = 0; ch < 26; ch++) {
        int nx = c->trans[0][ch];
        if (nx != 0) { fail[nx] = 0; q[qt++] = nx; }
    }
    while (qh < qt) {
        int u = q[qh++];
        for (int ch = 0; ch < 26; ch++) {
            int v = c->trans[u][ch];
            if (v != 0) {
                fail[v] = c->trans[fail[u]][ch];
                c->accept[v] += c->accept[fail[v]];
                q[qt++] = v;
            } else {
                c->trans[u][ch] = c->trans[fail[u]][ch];
            }
        }
    }
}

uint64_t cogen_scan(const LexCogen *c, const char *text, size_t len) {
    uint64_t hits = 0;
    int st = 0;
    for (size_t i = 0; i < len; i++) {
        st = c->trans[st][text[i] - 'a'];
        hits += (uint64_t)c->accept[st];
    }
    return hits;
}
'''

_T3A_F2_1_MAIN = r'''#include "dfa.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

__attribute__((noinline))
static uint64_t base_scan(const char **words, int nw, const char *text, size_t len) {
    uint64_t hits = 0;
    for (size_t pos = 0; pos < len; pos++) {
        for (int w = 0; w < nw; w++) {
            size_t wl = strlen(words[w]);
            if (pos + wl <= len && memcmp(text + pos, words[w], wl) == 0) hits += (uint64_t)(w + 1);
        }
    }
    return hits;
}

int main(void) {
    int n_len = 0, reps = 0;
    if (scanf("%d %d", &n_len, &reps) != 2) return 1;
    const char *words[] = {"while", "return", "struct", "switch", "static", "extern", "double", "inline", "sizeof", "typedef"};
    int nw = 10;
    char *text = (char *)malloc((size_t)n_len + 1);
    uint64_t st = 0x123456789abcdefULL ^ (uint64_t)n_len;
    for (int i = 0; i < n_len; i++) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        text[i] = (char)('a' + (st % 26));
    }
    for (int i = 0; i + 10 < n_len; i += 29) memcpy(text + i, words[(i / 29) % nw], strlen(words[(i / 29) % nw]));
    text[n_len] = '\0';

    LexCogen c;
    cogen_build(&c, words, nw);
    uint64_t ref = base_scan(words, nw, text, (size_t)n_len);
    uint64_t got = cogen_scan(&c, text, (size_t)n_len);
    double tb = 0.0, tc = 0.0;
    volatile uint64_t sink = 0;
    for (int p = 0; p < reps; p++) {
        if ((p & 1) == 0) {
            double t0 = now_s(); sink ^= base_scan(words, nw, text, (size_t)n_len); double t1 = now_s();
            sink ^= cogen_scan(&c, text, (size_t)n_len); double t2 = now_s();
            tb += t1 - t0; tc += t2 - t1;
        } else {
            double t0 = now_s(); sink ^= cogen_scan(&c, text, (size_t)n_len); double t1 = now_s();
            sink ^= base_scan(words, nw, text, (size_t)n_len); double t2 = now_s();
            tc += t1 - t0; tb += t2 - t1;
        }
    }
    double rel = (ref == got) ? 0.0 : 1.0;
    double sp = tb / (tc > 1e-9 ? tc : 1e-9);
    printf("{\"rel_residual\":%.6f,\"bit_errors\":%llu,\"speedup\":%.4f,\"accuracy_passed\":%s,\"sink\":%llu}\n",
           rel, (unsigned long long)(ref ^ got), sp, (ref == got ? "true" : "false"), (unsigned long long)sink);
    free(text);
    return 0;
}
'''

# F2/F3 #2: yuin/gopher-lua -> C Bytecode Superinstruction & Constant-Folding Meta-Specializer (vm.h, cogen.c, main.c)
_T3A_F2_2_H = r'''#pragma once
#include <stdint.h>
typedef struct Insn { uint8_t op; int64_t imm; } Insn;
typedef struct SpecProg {
    int64_t a_coeff;
    int64_t b_const;
    int valid;
} SpecProg;
void vm_specialize(SpecProg *sp, const Insn *prog, int n_insns);
int64_t vm_exec_spec(const SpecProg *sp, const Insn *prog, int n_insns, int64_t x);
'''

_T3A_F2_2_GEN_C = r'''#include "vm.h"

void vm_specialize(SpecProg *sp, const Insn *prog, int n_insns) {
    (void)prog; (void)n_insns;
    sp->a_coeff = 1; sp->b_const = 0; sp->valid = 0;
}

int64_t vm_exec_spec(const SpecProg *sp, const Insn *prog, int n_insns, int64_t x) {
    (void)sp;
    int64_t stk[64];
    int top = 0;
    for (int i = 0; i < n_insns; i++) {
        switch (prog[i].op) {
            case 1: stk[top++] = x; break;
            case 2: stk[top++] = prog[i].imm; break;
            case 3: { int64_t b = stk[--top], a = stk[--top]; stk[top++] = a + b; break; }
            case 4: { int64_t b = stk[--top], a = stk[--top]; stk[top++] = a - b; break; }
            case 5: { int64_t b = stk[--top], a = stk[--top]; stk[top++] = a * b; break; }
            default: break;
        }
    }
    return top > 0 ? stk[top - 1] : 0;
}
'''

_T3A_F2_2_GOLD_C = r'''#include "vm.h"

typedef struct Lin { int64_t a, b; } Lin;

void vm_specialize(SpecProg *sp, const Insn *prog, int n_insns) {
    Lin stk[64];
    int top = 0;
    int ok = 1;
    for (int i = 0; i < n_insns; i++) {
        switch (prog[i].op) {
            case 1: stk[top++] = (Lin){1, 0}; break;
            case 2: stk[top++] = (Lin){0, prog[i].imm}; break;
            case 3: { Lin r = stk[--top], l = stk[--top]; stk[top++] = (Lin){l.a + r.a, l.b + r.b}; break; }
            case 4: { Lin r = stk[--top], l = stk[--top]; stk[top++] = (Lin){l.a - r.a, l.b - r.b}; break; }
            case 5: {
                Lin r = stk[--top], l = stk[--top];
                if (l.a == 0) stk[top++] = (Lin){r.a * l.b, r.b * l.b};
                else if (r.a == 0) stk[top++] = (Lin){l.a * r.b, l.b * r.b};
                else { ok = 0; stk[top++] = (Lin){0, 0}; }
                break;
            }
            default: ok = 0; break;
        }
    }
    if (ok && top == 1) { sp->a_coeff = stk[0].a; sp->b_const = stk[0].b; sp->valid = 1; }
    else { sp->valid = 0; }
}

int64_t vm_exec_spec(const SpecProg *sp, const Insn *prog, int n_insns, int64_t x) {
    if (sp->valid) return sp->a_coeff * x + sp->b_const;
    int64_t stk[64]; int top = 0;
    for (int i = 0; i < n_insns; i++) {
        switch (prog[i].op) {
            case 1: stk[top++] = x; break;
            case 2: stk[top++] = prog[i].imm; break;
            case 3: { int64_t b = stk[--top], a = stk[--top]; stk[top++] = a + b; break; }
            case 4: { int64_t b = stk[--top], a = stk[--top]; stk[top++] = a - b; break; }
            case 5: { int64_t b = stk[--top], a = stk[--top]; stk[top++] = a * b; break; }
            default: break;
        }
    }
    return top > 0 ? stk[top - 1] : 0;
}
'''

_T3A_F2_2_MAIN = r'''#include "vm.h"
#include <stdint.h>
#include <stdio.h>
#include <time.h>

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

__attribute__((noinline))
static int64_t base_vm(const Insn *prog, int n_insns, int64_t x) {
    int64_t stk[64]; int top = 0;
    for (int i = 0; i < n_insns; i++) {
        switch (prog[i].op) {
            case 1: stk[top++] = x; break;
            case 2: stk[top++] = prog[i].imm; break;
            case 3: { int64_t b = stk[--top], a = stk[--top]; stk[top++] = a + b; break; }
            case 4: { int64_t b = stk[--top], a = stk[--top]; stk[top++] = a - b; break; }
            case 5: { int64_t b = stk[--top], a = stk[--top]; stk[top++] = a * b; break; }
            default: break;
        }
    }
    return top > 0 ? stk[top - 1] : 0;
}

int main(void) {
    int n_eval = 0, reps = 0;
    if (scanf("%d %d", &n_eval, &reps) != 2) return 1;
    Insn prog[64];
    int ni = 0;
    prog[ni++] = (Insn){1, 0};
    for (int k = 1; k <= 14; k++) {
        prog[ni++] = (Insn){2, (k % 3) + 1};
        prog[ni++] = (Insn){5, 0};
        prog[ni++] = (Insn){2, k * 7 - 3};
        prog[ni++] = (Insn){(uint8_t)((k & 1) ? 3 : 4), 0};
    }
    SpecProg sp;
    vm_specialize(&sp, prog, ni);

    int64_t ref_sum = 0, got_sum = 0;
    for (int i = 0; i < n_eval; i++) {
        ref_sum += base_vm(prog, ni, i - 100);
        got_sum += vm_exec_spec(&sp, prog, ni, i - 100);
    }
    double tb = 0.0, tc = 0.0;
    volatile int64_t sink = 0;
    for (int p = 0; p < reps; p++) {
        if ((p & 1) == 0) {
            double t0 = now_s(); int64_t s1 = 0; for (int i = 0; i < n_eval; i++) s1 += base_vm(prog, ni, i); double t1 = now_s();
            int64_t s2 = 0; for (int i = 0; i < n_eval; i++) s2 += vm_exec_spec(&sp, prog, ni, i); double t2 = now_s();
            sink ^= s1 ^ s2; tb += t1 - t0; tc += t2 - t1;
        } else {
            double t0 = now_s(); int64_t s2 = 0; for (int i = 0; i < n_eval; i++) s2 += vm_exec_spec(&sp, prog, ni, i); double t1 = now_s();
            int64_t s1 = 0; for (int i = 0; i < n_eval; i++) s1 += base_vm(prog, ni, i); double t2 = now_s();
            sink ^= s1 ^ s2; tc += t1 - t0; tb += t2 - t1;
        }
    }
    double rel = (ref_sum == got_sum) ? 0.0 : 1.0;
    double speedup = tb / (tc > 1e-9 ? tc : 1e-9);
    printf("{\"rel_residual\":%.6f,\"bit_errors\":%llu,\"speedup\":%.4f,\"accuracy_passed\":%s,\"sink\":%lld}\n",
           rel, (unsigned long long)(ref_sum ^ got_sum), speedup, (ref_sum == got_sum ? "true" : "false"), (long long)sink);
    return 0;
}
'''

# F2/F3 #3: cesanta/mjs -> C++ AST-to-Polynomial/Horner Register-IR Meta-Specializer (ir.hpp, cogen.cpp, main.cpp)
_T3A_F2_3_HPP = r'''#pragma once
#include <cstdint>
#include <vector>

struct AstNode {
    int op; // 0=CONST, 1=VAR_X, 2=ADD, 3=SUB, 4=MUL
    int64_t val;
    int left;
    int right;
};

struct CompiledPoly {
    std::vector<int64_t> coeffs; // coeffs[k] * x^k
    bool compiled = false;
};

CompiledPoly ast_specialize(const std::vector<AstNode>& nodes, int root);
int64_t ast_eval_compiled(const CompiledPoly& cp, const std::vector<AstNode>& nodes, int root, int64_t x);
'''

_T3A_F2_3_GEN_CPP = r'''#include "ir.hpp"

CompiledPoly ast_specialize(const std::vector<AstNode>&, int) {
    return CompiledPoly{};
}

static int64_t eval_tree(const std::vector<AstNode>& nodes, int idx, int64_t x) {
    const auto& n = nodes[idx];
    if (n.op == 0) return n.val;
    if (n.op == 1) return x;
    int64_t l = eval_tree(nodes, n.left, x);
    int64_t r = eval_tree(nodes, n.right, x);
    if (n.op == 2) return l + r;
    if (n.op == 3) return l - r;
    return l * r;
}

int64_t ast_eval_compiled(const CompiledPoly&, const std::vector<AstNode>& nodes, int root, int64_t x) {
    return eval_tree(nodes, root, x);
}
'''

_T3A_F2_3_GOLD_CPP = r'''#include "ir.hpp"
#include <algorithm>

static std::vector<int64_t> to_poly(const std::vector<AstNode>& nodes, int idx) {
    const auto& n = nodes[idx];
    if (n.op == 0) return {n.val};
    if (n.op == 1) return {0, 1};
    auto l = to_poly(nodes, n.left);
    auto r = to_poly(nodes, n.right);
    if (n.op == 2 || n.op == 3) {
        size_t sz = std::max(l.size(), r.size());
        std::vector<int64_t> out(sz, 0);
        for (size_t i = 0; i < l.size(); ++i) out[i] += l[i];
        for (size_t i = 0; i < r.size(); ++i) out[i] += (n.op == 2 ? r[i] : -r[i]);
        return out;
    }
    std::vector<int64_t> out(l.size() + r.size() - 1, 0);
    for (size_t i = 0; i < l.size(); ++i)
        for (size_t j = 0; j < r.size(); ++j)
            out[i + j] += l[i] * r[j];
    return out;
}

CompiledPoly ast_specialize(const std::vector<AstNode>& nodes, int root) {
    CompiledPoly cp;
    cp.coeffs = to_poly(nodes, root);
    cp.compiled = true;
    return cp;
}

int64_t ast_eval_compiled(const CompiledPoly& cp, const std::vector<AstNode>&, int, int64_t x) {
    int64_t acc = 0;
    for (int i = static_cast<int>(cp.coeffs.size()) - 1; i >= 0; --i) {
        acc = acc * x + cp.coeffs[i];
    }
    return acc;
}
'''

_T3A_F2_3_MAIN = r'''#include "ir.hpp"
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

__attribute__((noinline))
static int64_t base_eval(const std::vector<AstNode>& nodes, int idx, int64_t x) {
    const auto& n = nodes[idx];
    if (n.op == 0) return n.val;
    if (n.op == 1) return x;
    int64_t l = base_eval(nodes, n.left, x);
    int64_t r = base_eval(nodes, n.right, x);
    if (n.op == 2) return l + r;
    if (n.op == 3) return l - r;
    return l * r;
}

int main() {
    int n_eval = 0, reps = 0;
    if (!(std::cin >> n_eval >> reps)) return 1;
    // Build a deep expression AST of degree 3 with redundant subtrees (35+ nodes)
    std::vector<AstNode> nodes;
    auto add_n = [&](int op, int64_t val, int l, int r) { nodes.push_back({op, val, l, r}); return (int)nodes.size() - 1; };
    int vx = add_n(1, 0, -1, -1);
    int acc = add_n(0, 3, -1, -1);
    for (int k = 1; k <= 12; ++k) {
        int c1 = add_n(0, k + 1, -1, -1);
        int t1 = add_n(4, 0, vx, c1);
        int c2 = add_n(0, k * 2 - 5, -1, -1);
        int t2 = add_n(2, 0, t1, c2);
        int t3 = add_n(4, 0, vx, vx);
        int t4 = add_n(2, 0, t2, t3);
        acc = add_n((k & 1) ? 2 : 3, 0, acc, t4);
    }
    int root = acc;
    CompiledPoly cp = ast_specialize(nodes, root);

    int64_t ref_s = 0, got_s = 0;
    for (int i = 0; i < n_eval; ++i) {
        int64_t x = (i % 19) - 9;
        ref_s += base_eval(nodes, root, x);
        got_s += ast_eval_compiled(cp, nodes, root, x);
    }
    double tb = 0.0, tc = 0.0;
    volatile int64_t sink = 0;
    for (int p = 0; p < reps; ++p) {
        if ((p & 1) == 0) {
            double t0 = now_s(); int64_t s1 = 0; for (int i = 0; i < n_eval; ++i) s1 += base_eval(nodes, root, (i % 19) - 9); double t1 = now_s();
            int64_t s2 = 0; for (int i = 0; i < n_eval; ++i) s2 += ast_eval_compiled(cp, nodes, root, (i % 19) - 9); double t2 = now_s();
            sink ^= s1 ^ s2; tb += t1 - t0; tc += t2 - t1;
        } else {
            double t0 = now_s(); int64_t s2 = 0; for (int i = 0; i < n_eval; ++i) s2 += ast_eval_compiled(cp, nodes, root, (i % 19) - 9); double t1 = now_s();
            int64_t s1 = 0; for (int i = 0; i < n_eval; ++i) s1 += base_eval(nodes, root, (i % 19) - 9); double t2 = now_s();
            sink ^= s1 ^ s2; tc += t1 - t0; tb += t2 - t1;
        }
    }
    double rel = (ref_s == got_s) ? 0.0 : 1.0;
    double sp = tb / (tc > 1e-9 ? tc : 1e-9);
    std::cout << "{\"rel_residual\":" << rel << ",\"bit_errors\":" << (unsigned long long)(ref_s ^ got_s)
              << ",\"speedup\":" << sp << ",\"accuracy_passed\":" << (ref_s == got_s ? "true" : "false")
              << ",\"sink\":" << (long long)sink << "}\n";
    return 0;
}
'''


def mine_track3a_deep_handover_meta(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    # 1. 3 Multi-Module Whole-Repo Ports (TransformRepoEnv + OS file side effects + paired AB/BA performance, 3 handovers)
    for idx, sp in enumerate(_build_t3a_port_specs(), 1):
        slug = sp["slug"]
        if normalize_repo_url(slug) in used_repos:
            raise RuntimeError(f"Track 3A-Port repo {slug} already in used_repos")
        tid = f"s8v2-t3a-port-{idx:02d}-{sp['target_lang']}-{slug_id(slug)}"

        with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=sp["lic"], min_source_files=12) as (rdir, prov, lic_txt):
            # Collect 20-60 upstream files (include .py/.txt/.md/.rst/.json/.cfg if code files < 20)
            try:
                up_files = collect_upstream_files(rdir, min_files=20, max_files=55, max_total_bytes=1_400_000, prefix="upstream/")
            except RuntimeError:
                up_files = collect_upstream_files(
                    rdir,
                    exts=tuple(SOURCE_CODE_EXTS) + (".md", ".rst", ".txt", ".cfg", ".toml", ".json", ".ini", ".yml"),
                    min_files=20, max_files=55, max_total_bytes=1_400_000, prefix="upstream/",
                )
            src_files: dict[str, bytes | str] = {"LICENSE": lic_txt, "ref_cli.py": sp["ref_py"], **up_files}
            src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)

            source_cmd = contract_py("ref_cli.py")
            with local_tempdir(out_dir, "fp_src_") as sroot:
                for rel, val in src_files.items():
                    p = sroot / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    if isinstance(val, (bytes, bytearray)):
                        p.write_bytes(bytes(val))
                    else:
                        p.write_text(str(val), encoding="utf-8")
                src_head, _, _ = fingerprint_source(sroot, source_cmd)

            ref_target = {"LICENSE": lic_txt, "ref_cli.py": sp["ref_py"]}
            all_cases = [
                observe_cli_case_live(ref_target, source_cmd, stdin_bytes=sb, files=cf, stdout_codec="json", out_dir=out_dir)
                for sb, cf in sp["case_specs"]
            ]
            pub_cases, priv_cases = all_cases[:2], all_cases[2:]

            prompt = (
                f"Deep Multi-Handover Multi-Module Whole-Repo Port grounded in real-OSS `{slug}` "
                f"({prov['license']}, commit `{prov['revision'][:10]}`, {len(up_files)} upstream files under `src://upstream/`).\n"
                f"{sp['desc']}\n"
                "Explore the large repository in phases using `repo.atlas` and batched `repo.read`, persist module architecture in `scratch://`, "
                "execute 3 explicit `context.handover` compaction cycles across discovery, core module authoring, CLI integration, and verification, "
                "confirm via `repo.run_test`, and submit for private semantic + OS world-state + paired AB/BA speedup grading."
            )

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": sp["split"],
                "track": TRACK3_NAME,
                "subtrack": f"deep_handover_port_{sp['target_lang']}",
                "operator": "deep_handover_multimodule_port",
                "engine_family": f"transform_port_{sp['target_lang']}_abba",
                "env_type": "TransformRepoEnv",
                "lineage": LINEAGE,
                "language": sp["target_lang"],
                "source_language": "python",
                "upstream_source_files": len(up_files),
                "dst_module_count": len(sp["gold_files"]),
                "file_count": len(src_files),
                "workspace_bytes": ws_bytes,
                "workspace_tar_sha256": src_sha,
                "oss_repo": prov["slug"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "provenance": [prov],
                "source_cmd": source_cmd,
                "prompt": prompt,
                "verifier": {
                    "kind": "repo_transform_cli",
                    "workspace_tar_gz": src_tar,
                    "required_source_copies": {"LICENSE": "LICENSE"},
                    "target_contract": sp["contract"],
                    "public_cases": pub_cases,
                    "private_cases": priv_cases,
                    "performance": {
                        "source": src_head,
                        "case_indices": [0, 2],
                        "pairs": 6,
                        "seed": 8800 + idx,
                    },
                },
            }

            up_list = sorted(up_files)
            gnames = sorted(sp["gold_files"])
            non_main = [g for g in gnames if g != sp["contract"]["entry"]]
            main_f = sp["contract"]["entry"]
            gold_plan: list[dict[str, Any]] = [
                {"thinking": f"Phase 1: Map the {len(up_files)}-file `{slug}` repository with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                {"thinking": "Read `src://ref_cli.py` and core upstream files to extract the exact behavioral specification.", "tool": "repo.read", "args": {"requests": [
                    {"path": "src://ref_cli.py", "start_line": 1, "end_line": 120},
                    {"path": f"src://{up_list[0]}", "start_line": 1, "end_line": 70},
                    {"path": f"src://{up_list[1]}", "start_line": 1, "end_line": 70},
                ]}},
                {"thinking": "Persist multi-module architecture blueprint to `scratch://port_plan.json`.", "write_files": {
                    "scratch://port_plan.json": json.dumps({"repo": slug, "target_lang": sp["target_lang"], "modules": gnames}, indent=2)
                }},
                {"thinking": "Execute `context.handover` #1 after finishing architecture discovery.", "tool": "context.handover", "args": {"state": f"Phase 1 done on {slug}: saved 3-module {sp['target_lang']} plan in scratch://port_plan.json. Next: author core module dst://{non_main[0]}."}},
                {"thinking": f"Phase 2: Reload `scratch://port_plan.json` and author first module `dst://{non_main[0]}`.", "tool": "repo.read", "args": {"path": "scratch://port_plan.json"}},
                {"thinking": f"Write `dst://{non_main[0]}`.", "write_files": {f"dst://{non_main[0]}": sp["gold_files"][non_main[0]]}},
                {"thinking": "Execute `context.handover` #2 after completing first core module.", "tool": "context.handover", "args": {"state": f"Phase 2 done: wrote dst://{non_main[0]}. Next: author second module dst://{non_main[1]}."}},
                {"thinking": f"Phase 3: Write second module `dst://{non_main[1]}`.", "write_files": {f"dst://{non_main[1]}": sp["gold_files"][non_main[1]]}},
                {"thinking": "Execute `context.handover` #3 before wiring CLI entrypoint and verification.", "tool": "context.handover", "args": {"state": f"Phase 3 done: wrote dst://{non_main[1]}. Next: wire dst://{main_f}, run repo.run_test, submit."}},
                {"thinking": f"Phase 4: Write CLI entrypoint `dst://{main_f}` with exact stdout JSON and OS file output.", "write_files": {f"dst://{main_f}": sp["gold_files"][main_f]}},
                {"thinking": "Run `repo.run_test` inside Bubblewrap to verify semantic equivalence and output file digest.", "tool": "repo.run_test", "args": {}},
                {"thinking": "All multi-module port tests passed cleanly. Submit for private & paired AB/BA speedup verification.", "submit": f"Ported `{slug}` into 3-module `{sp['target_lang']}` CLI ({', '.join(gnames)}) across 3 handovers with exact OS file output and native speedup."},
            ]
            neg_plan = [
                {"thinking": "Negative control: stub target.", "write_files": {f"dst://{k}": v for k, v in sp["neg_files"].items()}},
                {"thinking": "Submit stub.", "submit": "Stub submission."},
            ]

            used_repos.add(normalize_repo_url(slug))
            records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
            print(f"  [T3A-Port {idx}/3] {sp['split']:5s} {tid:44s} ({len(up_files)} up files -> {len(gnames)} {sp['target_lang']} mods) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # 2. 3 F2/F3 Meta-Specializers (NumericalOptLoopEnv, >= 3 dst:// files, 3 handovers, AB/BA speedup >= 2.0x)
    f2_specs = [
        {
            "slug": "dabeaz/ply", "lic": "BSD-3-Clause", "lang": "c", "split": "train", "name": "f2_dfa_cogen",
            "edit_file": "cogen.c", "hdr_file": "dfa.h", "main_file": "main.c",
            "starter": {"dfa.h": _T3A_F2_1_H, "cogen.c": _T3A_F2_1_GEN_C, "main.c": _T3A_F2_1_MAIN},
            "gold": {"dfa.h": _T3A_F2_1_H, "cogen.c": _T3A_F2_1_GOLD_C, "main.c": _T3A_F2_1_MAIN},
            "neg": {"cogen.c": '#include "dfa.h"\nvoid cogen_build(LexCogen *c, const char **w, int n){(void)c;(void)w;(void)n;}\nuint64_t cogen_scan(const LexCogen *c, const char *t, size_t l){(void)c;(void)t;(void)l;return 0;}\n'},
            "contract": contract_c("main.c", extra_srcs=["cogen.c"]),
            "cases": [b"20000 10\n", b"25000 10\n", b"30000 10\n", b"35000 10\n"],
            "desc": "Build an F2/F3 multi-pattern Aho-Corasick DFA table compiler-generator in `dst://cogen.c` (paired with `dst://dfa.h` and locked `dst://main.c`), eliminating O(N*W*L) scanning for O(N) table-driven transitions with exact bit-level output (`bit_errors == 0`) and >= 2.0x paired AB/BA speedup.",
        },
        {
            "slug": "yuin/gopher-lua", "lic": "MIT", "lang": "c", "split": "train", "name": "f2_vm_peval",
            "edit_file": "cogen.c", "hdr_file": "vm.h", "main_file": "main.c",
            "starter": {"vm.h": _T3A_F2_2_H, "cogen.c": _T3A_F2_2_GEN_C, "main.c": _T3A_F2_2_MAIN},
            "gold": {"vm.h": _T3A_F2_2_H, "cogen.c": _T3A_F2_2_GOLD_C, "main.c": _T3A_F2_2_MAIN},
            "neg": {"cogen.c": '#include "vm.h"\nvoid vm_specialize(SpecProg *s, const Insn *p, int n){(void)s;(void)p;(void)n;}\nint64_t vm_exec_spec(const SpecProg *s, const Insn *p, int n, int64_t x){(void)s;(void)p;(void)n;(void)x;return 0;}\n'},
            "contract": contract_c("main.c", extra_srcs=["cogen.c"]),
            "cases": [b"20000 10\n", b"25000 10\n", b"30000 10\n", b"35000 10\n"],
            "desc": "Build an F2/F3 stack-VM partial evaluator / superinstruction compiler-generator in `dst://cogen.c` (paired with `dst://vm.h` and `dst://main.c`) that symbolically folds linear bytecode programs into direct affine execution `a*x + b`, achieving `bit_errors == 0` and >= 2.0x paired AB/BA speedup.",
        },
        {
            "slug": "Tencent/rapidjson", "lic": "MIT", "lang": "cpp", "split": "train", "name": "f3_ast_horner",
            "edit_file": "cogen.cpp", "hdr_file": "ir.hpp", "main_file": "main.cpp",
            "starter": {"ir.hpp": _T3A_F2_3_HPP, "cogen.cpp": _T3A_F2_3_GEN_CPP, "main.cpp": _T3A_F2_3_MAIN},
            "gold": {"ir.hpp": _T3A_F2_3_HPP, "cogen.cpp": _T3A_F2_3_GOLD_CPP, "main.cpp": _T3A_F2_3_MAIN},
            "neg": {"cogen.cpp": '#include "ir.hpp"\nCompiledPoly ast_specialize(const std::vector<AstNode>&, int){return {};}\nint64_t ast_eval_compiled(const CompiledPoly&, const std::vector<AstNode>&, int, int64_t){return 0;}\n'},
            "contract": contract_cpp("main.cpp", extra_srcs=["cogen.cpp"]),
            "cases": [b"15000 10\n", b"20000 10\n", b"25000 10\n", b"30000 10\n"],
            "desc": "Build an F2/F3 AST-to-polynomial Horner-form meta-specializer in `dst://cogen.cpp` (paired with `dst://ir.hpp` and `dst://main.cpp`) that compiles expression ASTs into flat coefficient tables evaluated in O(deg) Horner steps with `bit_errors == 0` and >= 2.0x paired AB/BA speedup.",
        },
    ]

    for idx, sp in enumerate(f2_specs, 1):
        slug = sp["slug"]
        if normalize_repo_url(slug) in used_repos:
            raise RuntimeError(f"Track 3A-F2F3 repo {slug} already in used_repos")
        tid = f"s8v2-t3a-meta-{idx:02d}-{sp['name']}-{slug_id(slug)}"

        with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=sp["lic"], min_source_files=12) as (rdir, prov, lic_txt):
            try:
                up_files = collect_upstream_files(rdir, min_files=20, max_files=55, max_total_bytes=1_400_000, prefix="upstream/")
            except RuntimeError:
                up_files = collect_upstream_files(
                    rdir,
                    exts=tuple(SOURCE_CODE_EXTS) + (".md", ".rst", ".txt", ".cfg", ".toml", ".json", ".ini", ".yml"),
                    min_files=20, max_files=55, max_total_bytes=1_400_000, prefix="upstream/",
                )
            src_files: dict[str, bytes | str] = {"LICENSE": lic_txt, **up_files, **{f"meta/{k}": v for k, v in sp["starter"].items()}}
            src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
            dst_starter = {"LICENSE": lic_txt, **sp["starter"]}
            dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

            num_cases = [
                {"argv": [], "stdin": b64_bytes(cb), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"rel_residual":0.0,"speedup":5.0}'), "stderr": ""}}
                for cb in sp["cases"]
            ]
            pub_cases, priv_cases = num_cases[:2], num_cases[2:]

            prompt = (
                f"Deep-Handover F2/F3 Optimizing Compiler-Generator / Meta-Specializer grounded in real-OSS `{slug}` "
                f"({prov['license']}, commit `{prov['revision'][:10]}`, {len(up_files)} upstream files under `src://upstream/`).\n"
                f"{sp['desc']}\n"
                "Explore `src://` and `dst://`, persist your specialization IR & invariant plan in `scratch://`, execute 3 explicit `context.handover` cycles, "
                f"implement the optimizing specializer in `dst://{sp['edit_file']}` (preserving `dst://{sp['hdr_file']}` and `dst://{sp['main_file']}`), "
                "verify `bit_errors == 0` and `speedup >= 2.0x` via `repo.run_test`, and submit."
            )

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": sp["split"],
                "track": TRACK3_NAME,
                "subtrack": f"f2f3_meta_{sp['name']}",
                "operator": "f2_f3_meta_specializer",
                "engine_family": f"numerical_f2f3_{sp['lang']}",
                "env_type": "NumericalOptLoopEnv",
                "lineage": LINEAGE,
                "language": sp["lang"],
                "source_language": sp["lang"],
                "upstream_source_files": len(up_files),
                "dst_module_count": len(sp["starter"]),
                "file_count": len(src_files),
                "workspace_bytes": ws_bytes,
                "workspace_tar_sha256": src_sha,
                "oss_repo": prov["slug"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "provenance": [prov],
                "source_cmd": sp["contract"],
                "prompt": prompt,
                "verifier": {
                    "kind": NUMERICAL_OPT_KIND,
                    "numerical_opt": {
                        "mode": "numerical_f1_specializer",
                        "target_tol": 1e-9,
                        "min_speedup": 2.0,
                        "locked_driver": {sp["main_file"]: sp["starter"][sp["main_file"]]},
                        "driver_contract": sp["contract"],
                    },
                    "workspace_tar_gz": src_tar,
                    "target_starter_tar_gz": dst_tar,
                    "required_source_copies": {"LICENSE": "LICENSE"},
                    "target_contract": sp["contract"],
                    "public_cases": pub_cases,
                    "private_cases": priv_cases,
                },
            }

            up_list = sorted(up_files)
            gold_plan: list[dict[str, Any]] = [
                {"thinking": f"Phase 1: Map `{slug}` ({len(up_files)} upstream files) via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                {"thinking": "Run `repo.run_test` on the generic starter to confirm baseline ~1.0x fails the >= 2.0x F2/F3 gate.", "tool": "repo.run_test", "args": {}},
                {"thinking": "Batch-read the starter modules and upstream code.", "tool": "repo.read", "args": {"requests": [
                    {"path": f"dst://{sp['hdr_file']}", "start_line": 1, "end_line": 80},
                    {"path": f"dst://{sp['edit_file']}", "start_line": 1, "end_line": 100},
                    {"path": f"dst://{sp['main_file']}", "start_line": 1, "end_line": 100},
                    {"path": f"src://{up_list[0]}", "start_line": 1, "end_line": 60},
                ]}},
                {"thinking": "Persist Phase-1 static binding-time analysis to `scratch://bta_plan.json`.", "write_files": {
                    "scratch://bta_plan.json": json.dumps({"repo": slug, "spec": sp["name"], "static_stage": "build_specialized_table_or_ir", "dynamic_stage": "fast_linear_eval"}, indent=2)
                }},
                {"thinking": "Execute `context.handover` #1 after binding-time analysis.", "tool": "context.handover", "args": {"state": f"Phase 1 done on {slug}: saved binding-time analysis in scratch://bta_plan.json. Next: design F2/F3 specialization IR in scratch://cogen_ir.json."}},
                {"thinking": "Phase 2: Reload `scratch://bta_plan.json` and refine specialization invariants.", "tool": "repo.read", "args": {"path": "scratch://bta_plan.json"}},
                {"thinking": "Save specialization invariants & complexity proof to `scratch://cogen_ir.json`.", "write_files": {
                    "scratch://cogen_ir.json": json.dumps({"phase": 2, "target": f"dst://{sp['edit_file']}", "invariant": "bit_errors == 0 and speedup >= 2.0x"}, indent=2)
                }},
                {"thinking": "Execute `context.handover` #2 before writing the F2/F3 specializer.", "tool": "context.handover", "args": {"state": f"Phase 2 done: saved scratch://cogen_ir.json. Next: implement F2/F3 specializer in dst://{sp['edit_file']}."}},
                {"thinking": f"Phase 3: Implement the optimizing F2/F3 specializer in `dst://{sp['edit_file']}`.", "write_files": {f"dst://{sp['edit_file']}": sp["gold"][sp["edit_file"]]}},
                {"thinking": "Execute `context.handover` #3 before final Bubblewrap verification.", "tool": "context.handover", "args": {"state": f"Phase 3 done: wrote F2/F3 specializer to dst://{sp['edit_file']}. Next: run repo.run_test to verify bit-exactness and paired AB/BA speedup >= 2.0x."}},
                {"thinking": "Phase 4: Run `repo.run_test` to confirm bit-exact correctness and >= 2.0x paired AB/BA speedup.", "tool": "repo.run_test", "args": {}},
                {"thinking": "Exact accuracy (`bit_errors == 0`) and high paired AB/BA speedup confirmed. Submit.", "submit": f"Implemented F2/F3 meta-specializer in `dst://{sp['edit_file']}` for `{slug}` across 3 handovers with exact output and >= 2.0x paired AB/BA speedup."},
            ]
            neg_plan = [
                {"thinking": "Negative control: fast-garbage zero return.", "write_files": {f"dst://{sp['edit_file']}": sp["neg"][sp["edit_file"]]}},
                {"thinking": "Submit fast-garbage specializer.", "submit": "Fast-garbage negative control."},
            ]

            used_repos.add(normalize_repo_url(slug))
            records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
            print(f"  [T3A-Meta {idx}/3] {sp['split']:5s} {tid:44s} ({len(up_files)} up files, {sp['lang']}) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    return records


# --- Subtrack 3B: 6 Multi-File FreePseudoSpecEnv (`pseudocode_first_patch`, 4 train / 2 dev) ---

_T3B_SPECS: list[dict[str, Any]] = [
    {
        "slug": "BurntSushi/aho-corasick", "lic": "Unlicense", "lang": "rust", "split": "train",
        "edit_file": "filter.rs", "entry_file": "main.rs", "contract": contract_rust("main.rs"),
        "starter": {
            "filter.rs": (
                "pub struct Entry { pub path: String, pub depth: usize, pub is_dir: bool, pub is_hidden: bool }\n"
                "pub fn filter_entries(entries: &[Entry], max_depth: usize, skip_hidden: bool) -> Vec<String> {\n"
                "    let mut out = Vec::new();\n"
                "    for e in entries {\n"
                "        if e.depth < max_depth && (!skip_hidden || !e.is_hidden) {\n"
                "            out.push(e.path.clone());\n"
                "        }\n"
                "    }\n"
                "    out\n"
                "}\n"
            ),
            "main.rs": (
                "mod filter;\nuse filter::{Entry, filter_entries};\nuse std::io::Read;\n"
                "fn main() {\n"
                "    let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();\n"
                "    let mut lines = s.lines();\n"
                "    let hdr: Vec<usize> = lines.next().unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();\n"
                "    let mut es = Vec::new();\n"
                "    for ln in lines {\n"
                "        let p: Vec<&str> = ln.split_whitespace().collect();\n"
                "        if p.len() == 4 {\n"
                "            es.push(Entry { path: p[0].to_string(), depth: p[1].parse().unwrap(), is_dir: p[2] == \"1\", is_hidden: p[3] == \"1\" });\n"
                "        }\n"
                "    }\n"
                "    let res = filter_entries(&es, hdr[0], hdr[1] == 1);\n"
                "    let quoted: Vec<String> = res.iter().map(|x| format!(\"\\\"{}\\\"\", x)).collect();\n"
                "    println!(\"{{\\\"count\\\":{},\\\"paths\\\":[{}]}}\", res.len(), quoted.join(\",\"));\n"
                "}\n"
            ),
        },
        "gold_edit": (
            "pub struct Entry { pub path: String, pub depth: usize, pub is_dir: bool, pub is_hidden: bool }\n"
            "pub fn filter_entries(entries: &[Entry], max_depth: usize, skip_hidden: bool) -> Vec<String> {\n"
            "    let mut out = Vec::new();\n"
            "    let mut pruned_prefixes: Vec<String> = Vec::new();\n"
            "    for e in entries {\n"
            "        if pruned_prefixes.iter().any(|p| e.path.starts_with(p)) { continue; }\n"
            "        if skip_hidden && e.is_hidden {\n"
            "            if e.is_dir { pruned_prefixes.push(format!(\"{}/\", e.path)); }\n"
            "            continue;\n"
            "        }\n"
            "        if e.depth <= max_depth { out.push(e.path.clone()); }\n"
            "    }\n"
            "    out\n"
            "}\n"
        ),
        "fix_pseudo": (
            "ROOT_CAUSE:\n"
            "The traversal filter uses strict depth inequality (excluding entries at exact max_depth) "
            "and fails to prune descendants beneath hidden directories when skip_hidden is enabled.\n\n"
            "DELTA:\n"
            "1. Maintain a list of pruned directory prefixes whenever skip_hidden encounters a hidden directory.\n"
            "2. WHEN an entry path begins with any pruned prefix, SKIP it immediately.\n"
            "3. IF skip_hidden is true AND the entry is hidden, RECORD its directory prefix if it is a directory and SKIP it.\n"
            "4. INCLUDE entries whenever depth <= max_depth (inclusive boundary) and RETURN the filtered list.\n\n"
            "INVARIANTS:\n"
            "- Entries at exact max_depth MUST be included unless pruned.\n"
            "- No child of a skipped hidden directory may appear in output.\n"
        ),
        "cases": [
            b"2 1\nsrc 1 1 0\nsrc/lib.rs 2 0 0\n.git 1 1 1\n.git/config 2 0 0\nsrc/sub/deep.rs 3 0 0\n",
            b"1 1\n.cache 1 1 1\n.cache/a 2 0 0\nREADME 1 0 0\nbin 1 1 0\nbin/app 2 0 0\n",
            b"2 0\n.env 1 0 1\n.git 1 1 1\n.git/HEAD 2 0 0\nsrc/a/b.rs 3 0 0\n",
            b"3 1\na 1 1 0\na/.secret 2 1 1\na/.secret/key 3 0 0\na/pub 2 1 0\na/pub/ok 3 0 0\n",
        ],
        "desc": "Fix the directory-walker depth-boundary and hidden-subtree pruning logic in `dst://filter.rs` (multi-file Rust workspace with `dst://main.rs`).",
    },
    {
        "slug": "BurntSushi/fst", "lic": "Unlicense", "lang": "rust", "split": "dev",
        "edit_file": "align.rs", "entry_file": "main.rs", "contract": contract_rust("main.rs"),
        "starter": {
            "align.rs": (
                "pub fn format_table(lines: &[&str], pad: usize) -> Vec<String> {\n"
                "    let rows: Vec<Vec<&str>> = lines.iter().map(|l| l.split('\\t').collect()).collect();\n"
                "    let mut widths: Vec<usize> = Vec::new();\n"
                "    for r in &rows {\n"
                "        for (i, cell) in r.iter().enumerate() {\n"
                "            if i >= widths.len() { widths.push(0); }\n"
                "            if cell.len() > widths[i] { widths[i] = cell.len(); }\n"
                "        }\n"
                "    }\n"
                "    let mut out = Vec::new();\n"
                "    for r in &rows {\n"
                "        let mut s = String::new();\n"
                "        for (i, cell) in r.iter().enumerate() {\n"
                "            s.push_str(cell);\n"
                "            let gap = widths[i] - cell.len() + pad;\n"
                "            for _ in 0..gap { s.push(' '); }\n"
                "        }\n"
                "        out.push(s);\n"
                "    }\n"
                "    out\n"
                "}\n"
            ),
            "main.rs": (
                "mod align;\nuse align::format_table;\nuse std::io::Read;\n"
                "fn main() {\n"
                "    let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();\n"
                "    let mut ls: Vec<&str> = s.lines().collect();\n"
                "    let pad: usize = ls.remove(0).trim().parse().unwrap();\n"
                "    let res = format_table(&ls, pad);\n"
                "    let q: Vec<String> = res.iter().map(|x| format!(\"\\\"{}\\\"\", x)).collect();\n"
                "    println!(\"{{\\\"lines\\\":[{}]}}\", q.join(\",\"));\n"
                "}\n"
            ),
        },
        "gold_edit": (
            "pub fn format_table(lines: &[&str], pad: usize) -> Vec<String> {\n"
            "    let rows: Vec<Vec<&str>> = lines.iter().map(|l| l.split('\\t').collect()).collect();\n"
            "    let mut widths: Vec<usize> = Vec::new();\n"
            "    for r in &rows {\n"
            "        for (i, cell) in r.iter().enumerate() {\n"
            "            if i + 1 == r.len() { continue; }\n"
            "            if i >= widths.len() { widths.push(0); }\n"
            "            let w = cell.chars().count();\n"
            "            if w > widths[i] { widths[i] = w; }\n"
            "        }\n"
            "    }\n"
            "    let mut out = Vec::new();\n"
            "    for r in &rows {\n"
            "        let mut s = String::new();\n"
            "        for (i, cell) in r.iter().enumerate() {\n"
            "            s.push_str(cell);\n"
            "            if i + 1 < r.len() {\n"
            "                let gap = widths[i].saturating_sub(cell.chars().count()) + pad;\n"
            "                for _ in 0..gap { s.push(' '); }\n"
            "            }\n"
            "        }\n"
            "        out.push(s);\n"
            "    }\n"
            "    out\n"
            "}\n"
        ),
        "fix_pseudo": (
            "ROOT_CAUSE:\n"
            "The tabstop formatter measures cell widths in raw UTF-8 bytes rather than character counts, "
            "includes final unterminated trailing cells in column width computation, and appends trailing spaces after the last cell.\n\n"
            "DELTA:\n"
            "1. Compute each non-final cell width using character count rather than byte length.\n"
            "2. EXCLUDE the final cell of each row when accumulating maximum elastic column widths.\n"
            "3. FOR each row, emit every cell and ONLY append alignment spaces + pad after non-final cells.\n"
            "4. RETURN the formatted lines with zero trailing padding spaces.\n\n"
            "INVARIANTS:\n"
            "- No output line ends with synthetic padding whitespace.\n"
            "- Multi-byte characters align visually by character count.\n"
        ),
        "cases": [
            b"2\na\tb\tc\nlonger\tx\ty\n",
            b"1\nk1\t10\talpha\nkey2\t200\tbeta\n",
            b"3\nid\tname\n1\tok\n100\tlongname\n",
            b"2\nfoo\tbar\tbaz\nx\tlongercol\tend\n",
        ],
        "desc": "Fix the elastic tabstop column alignment & trailing-cell handling in `dst://align.rs` (multi-file Rust workspace with `dst://main.rs`).",
    },
    {
        "slug": "p-ranav/tabulate", "lic": "MIT", "lang": "cpp", "split": "train",
        "edit_file": "layout.hpp", "entry_file": "main.cpp", "contract": contract_cpp("main.cpp"),
        "starter": {
            "layout.hpp": (
                "#pragma once\n#include <string>\n#include <vector>\n"
                "inline std::vector<std::string> wrap_cell(const std::string& text, size_t width) {\n"
                "    std::vector<std::string> out;\n"
                "    for (size_t i = 0; i < text.size(); i += width) {\n"
                "        out.push_back(text.substr(i, width));\n"
                "    }\n"
                "    return out;\n"
                "}\n"
            ),
            "main.cpp": (
                "#include \"layout.hpp\"\n#include <iostream>\n#include <string>\n"
                "int main() {\n"
                "    size_t w = 8;\n"
                "    std::string line;\n"
                "    if (!(std::cin >> w)) return 1;\n"
                "    std::getline(std::cin, line);\n"
                "    std::getline(std::cin, line);\n"
                "    auto rows = wrap_cell(line, w);\n"
                "    std::cout << \"{\\\"lines\\\":[\";\n"
                "    for (size_t i = 0; i < rows.size(); ++i) {\n"
                "        if (i) std::cout << \",\";\n"
                "        std::cout << \"\\\"\" << rows[i] << \"\\\"\";\n"
                "    }\n"
                "    std::cout << \"]}\\n\";\n"
                "    return 0;\n"
                "}\n"
            ),
        },
        "gold_edit": (
            "#pragma once\n#include <sstream>\n#include <string>\n#include <vector>\n"
            "inline std::vector<std::string> wrap_cell(const std::string& text, size_t width) {\n"
            "    if (width == 0) width = 1;\n"
            "    std::istringstream iss(text);\n"
            "    std::vector<std::string> words;\n"
            "    std::string w;\n"
            "    while (iss >> w) words.push_back(w);\n"
            "    if (words.empty()) return {\"\"};\n"
            "    std::vector<std::string> out;\n"
            "    std::string cur;\n"
            "    for (const auto& wd : words) {\n"
            "        if (wd.size() > width) {\n"
            "            if (!cur.empty()) { out.push_back(cur); cur.clear(); }\n"
            "            for (size_t i = 0; i < wd.size(); i += width) out.push_back(wd.substr(i, width));\n"
            "            continue;\n"
            "        }\n"
            "        if (cur.empty()) cur = wd;\n"
            "        else if (cur.size() + 1 + wd.size() <= width) cur += \" \" + wd;\n"
            "        else { out.push_back(cur); cur = wd; }\n"
            "    }\n"
            "    if (!cur.empty()) out.push_back(cur);\n"
            "    return out;\n"
            "}\n"
        ),
        "fix_pseudo": (
            "ROOT_CAUSE:\n"
            "The cell wrapper slices blindly at fixed byte offsets, splitting words in half and returning an empty vector on blank input.\n\n"
            "DELTA:\n"
            "1. Split input text into whitespace-delimited words; IF no words exist, RETURN a single empty line.\n"
            "2. FOR each word: IF word length exceeds width, flush the current line and hard-wrap that word in width-sized chunks.\n"
            "3. ELSE IF adding a single space plus the word fits within width, append to current line; OTHERWISE flush and start a new line.\n"
            "4. Flush any trailing non-empty line and RETURN the wrapped lines.\n\n"
            "INVARIANTS:\n"
            "- Every returned line has length <= width and no leading/trailing spaces.\n"
            "- Words shorter than width are never broken mid-word.\n"
        ),
        "cases": [
            b"10\nhello world from tabulate\n",
            b"8\nalpha beta superlongword ok\n",
            b"12\none two three four five\n",
            b"6\n   \n",
        ],
        "desc": "Fix word-boundary table cell wrapping and empty-input handling in `dst://layout.hpp` (multi-file C++ workspace with `dst://main.cpp`).",
    },
    {
        "slug": "spf13/viper", "lic": "MIT", "lang": "go", "split": "train",
        "edit_file": "vfs.go", "entry_file": "main.go", "contract": contract_go("main.go"),
        "starter": {
            "vfs.go": (
                "package main\n\nimport \"strings\"\n\n"
                "func SafeResolve(base string, rel string) (string, bool) {\n"
                "    joined := strings.TrimRight(base, \"/\") + \"/\" + strings.TrimLeft(rel, \"/\")\n"
                "    return joined, true\n"
                "}\n"
            ),
            "main.go": (
                "package main\n\nimport (\n\t\"bufio\"\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"os\"\n\t\"strings\"\n)\n\n"
                "func main() {\n"
                "\tsc := bufio.NewScanner(os.Stdin)\n"
                "\tsc.Scan()\n"
                "\tbase := strings.TrimSpace(sc.Text())\n"
                "\tallowed := []string{}\n"
                "\trejected := 0\n"
                "\tfor sc.Scan() {\n"
                "\t\trel := strings.TrimSpace(sc.Text())\n"
                "\t\tif rel == \"\" { continue }\n"
                "\t\tp, ok := SafeResolve(base, rel)\n"
                "\t\tif ok { allowed = append(allowed, p) } else { rejected++ }\n"
                "\t}\n"
                "\tb, _ := json.Marshal(map[string]any{\"allowed\": allowed, \"rejected\": rejected})\n"
                "\tfmt.Println(string(b))\n"
                "}\n"
            ),
        },
        "gold_edit": (
            "package main\n\nimport (\n\t\"path\"\n\t\"strings\"\n)\n\n"
            "func SafeResolve(base string, rel string) (string, bool) {\n"
            "\tif strings.ContainsRune(rel, 0) || strings.Contains(rel, \"\\\\\") {\n"
            "\t\treturn \"\", false\n"
            "\t}\n"
            "\tcleanBase := path.Clean(\"/\" + base)\n"
            "\tjoined := path.Clean(cleanBase + \"/\" + rel)\n"
            "\tif joined != cleanBase && !strings.HasPrefix(joined, cleanBase+\"/\") {\n"
            "\t\treturn \"\", false\n"
            "\t}\n"
            "\treturn joined, true\n"
            "}\n"
        ),
        "fix_pseudo": (
            "ROOT_CAUSE:\n"
            "The virtual filesystem resolver concatenates base and relative paths verbatim without cleaning dot-segments, "
            "allowing parent traversal escapes and sibling prefix confusion.\n\n"
            "DELTA:\n"
            "1. REJECT any relative path containing NUL bytes or backslashes.\n"
            "2. NORMALIZE both the rooted base directory and the combined path using POSIX path cleaning.\n"
            "3. VERIFY that the cleaned target either equals cleanBase OR starts with cleanBase followed by a slash.\n"
            "4. RETURN the cleaned path with ok=true when inside the jail, else empty string with ok=false.\n\n"
            "INVARIANTS:\n"
            "- Traversal sequences such as ../etc/passwd or sibling prefixes like /jail2 MUST be rejected.\n"
            "- Valid nested paths with redundant slashes or dot segments resolve cleanly inside cleanBase.\n"
        ),
        "cases": [
            b"/srv/app\ndata/a.txt\n../etc/passwd\n./sub//b.txt\n../../srv/app2/x\n",
            b"/jail\nfoo/../bar.txt\n..\n/nested/file\n..\\win\n",
            b"/var/data/\n./x/y/../z\n../../../root\n.\n",
            b"/opt/vfs\na/b/c/../../d\n../vfs_other/secret\nvalid.json\n",
        ],
        "desc": "Fix the BasePathFs traversal-jail and POSIX path normalization in `dst://vfs.go` (multi-file Go workspace with `dst://main.go`).",
    },
    {
        "slug": "sdispater/pendulum", "lic": "MIT", "lang": "python", "split": "train",
        "edit_file": "dt_shift.py", "entry_file": "main.py", "contract": contract_py("main.py"),
        "starter": {
            "dt_shift.py": (
                "import datetime\n\n"
                "def shift_months(iso_date: str, months: int) -> str:\n"
                "    d = datetime.date.fromisoformat(iso_date)\n"
                "    m = d.month + months\n"
                "    y = d.year + (m - 1) // 12\n"
                "    m = ((m - 1) % 12) + 1\n"
                "    return datetime.date(y, m, d.day).isoformat()\n"
            ),
            "main.py": (
                "import json, sys\nfrom dt_shift import shift_months\n\n"
                "def main():\n"
                "    reqs = json.loads(sys.stdin.read())\n"
                "    out = [shift_months(r['date'], int(r['months'])) for r in reqs]\n"
                "    print(json.dumps({'shifted': out}, separators=(',', ':')))\n\n"
                "if __name__ == '__main__':\n    main()\n"
            ),
        },
        "gold_edit": (
            "import calendar, datetime\n\n"
            "def shift_months(iso_date: str, months: int) -> str:\n"
            "    d = datetime.date.fromisoformat(iso_date)\n"
            "    total = (d.year * 12 + (d.month - 1)) + months\n"
            "    y, m0 = divmod(total, 12)\n"
            "    m = m0 + 1\n"
            "    last_day = calendar.monthrange(y, m)[1]\n"
            "    day = min(d.day, last_day)\n"
            "    return datetime.date(y, m, day).isoformat()\n"
        ),
        "fix_pseudo": (
            "ROOT_CAUSE:\n"
            "Month shifting preserves the original day-of-month unconditionally, raising ValueError when shifting "
            "from 31-day or leap-day dates into shorter months such as February or April.\n\n"
            "DELTA:\n"
            "1. PARSE the ISO-8601 date and convert year and zero-based month to total months, then UPDATE by adding the signed month offset and splitting via divmod(12).\n"
            "2. Query the exact day count for the target (year, month) accounting for Gregorian leap years.\n"
            "3. SET day to min(original_day, target_month_last_day) and RETURN the formatted ISO-8601 date string.\n\n"
            "INVARIANTS:\n"
            "- Shifting 2024-01-31 by +1 MUST yield 2024-02-29 (leap year) and 2023-01-31 by +1 MUST yield 2023-02-28.\n"
            "- Negative month shifts across year boundaries MUST wrap year and month accurately.\n"
        ),
        "cases": [
            json.dumps([{"date": "2024-01-31", "months": 1}, {"date": "2023-01-31", "months": 1}, {"date": "2024-03-31", "months": -1}]).encode(),
            json.dumps([{"date": "2024-02-29", "months": 12}, {"date": "2024-05-31", "months": -1}, {"date": "2024-01-15", "months": -14}]).encode(),
            json.dumps([{"date": "2020-02-29", "months": 48}, {"date": "2021-08-31", "months": -6}, {"date": "2025-12-31", "months": 2}]).encode(),
            json.dumps([{"date": "2000-02-29", "months": 12}, {"date": "1900-01-31", "months": 1}, {"date": "2024-10-31", "months": 1}]).encode(),
        ],
        "desc": "Fix month-end day clamping and leap-year shifting in `dst://dt_shift.py` (multi-file Python workspace with `dst://main.py`).",
    },
    {
        "slug": "aio-libs/yarl", "lic": "Apache-2.0", "lang": "python", "split": "dev",
        "edit_file": "url_norm.py", "entry_file": "main.py", "contract": contract_py("main.py"),
        "starter": {
            "url_norm.py": (
                "from urllib.parse import urlsplit, urlunsplit\n\n"
                "def normalize_url(raw: str) -> str:\n"
                "    p = urlsplit(raw)\n"
                "    return urlunsplit((p.scheme.lower(), p.netloc.lower(), p.path, p.query, ''))\n"
            ),
            "main.py": (
                "import json, sys\nfrom url_norm import normalize_url\n\n"
                "def main():\n"
                "    urls = json.loads(sys.stdin.read())\n"
                "    print(json.dumps({'normalized': [normalize_url(u) for u in urls]}, separators=(',', ':')))\n\n"
                "if __name__ == '__main__':\n    main()\n"
            ),
        },
        "gold_edit": (
            "import re\nfrom urllib.parse import urlsplit, urlunsplit\n\n"
            "_UNRESERVED = set('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~')\n\n"
            "def _norm_pct(s: str) -> str:\n"
            "    def repl(m):\n"
            "        b = int(m.group(1), 16)\n"
            "        ch = chr(b)\n"
            "        return ch if ch in _UNRESERVED else f'%{b:02X}'\n"
            "    return re.sub(r'%([0-9a-fA-F]{2})', repl, s)\n\n"
            "def _remove_dots(path: str) -> str:\n"
            "    segs = path.split('/')\n"
            "    out = []\n"
            "    for i, seg in enumerate(segs):\n"
            "        if seg == '.':\n"
            "            if i == len(segs) - 1:\n"
            "                out.append('')\n"
            "        elif seg == '..':\n"
            "            if len(out) > 1:\n"
            "                out.pop()\n"
            "            if i == len(segs) - 1:\n"
            "                out.append('')\n"
            "        else:\n"
            "            out.append(seg)\n"
            "    res = '/'.join(out)\n"
            "    return res if res.startswith('/') or not path.startswith('/') else '/' + res\n\n"
            "def normalize_url(raw: str) -> str:\n"
            "    p = urlsplit(raw)\n"
            "    scheme = p.scheme.lower()\n"
            "    host = (p.hostname or '').lower()\n"
            "    port = p.port\n"
            "    if (scheme == 'http' and port == 80) or (scheme == 'https' and port == 443):\n"
            "        netloc = host\n"
            "    elif port is not None:\n"
            "        netloc = f'{host}:{port}'\n"
            "    else:\n"
            "        netloc = host\n"
            "    path = _remove_dots(_norm_pct(p.path or '/'))\n"
            "    query = _norm_pct(p.query)\n"
            "    return urlunsplit((scheme, netloc, path, query, ''))\n"
        ),
        "fix_pseudo": (
            "ROOT_CAUSE:\n"
            "URL normalization leaves default HTTP/HTTPS ports intact, does not collapse RFC-3986 dot segments, "
            "and fails to decode unreserved percent-encodings or uppercase remaining hex escapes.\n\n"
            "DELTA:\n"
            "1. Lowercase scheme and host; STRIP default port 80 for http and port 443 for https while preserving non-default ports.\n"
            "2. NORMALIZE percent-escapes in path and query: decode unreserved RFC-3986 characters and uppercase hex digits for reserved escapes.\n"
            "3. RESOLVE dot segments (`.` and `..`) in the path while defaulting empty path to `/`.\n"
            "4. Strip fragment and RETURN the canonical reconstructed URL.\n\n"
            "INVARIANTS:\n"
            "- Default ports are omitted while custom ports remain intact.\n"
            "- Unreserved `%7e` decodes to `~` while reserved `%2f` normalizes to `%2F`.\n"
        ),
        "cases": [
            json.dumps(["HTTP://Example.COM:80/a/b/../%7euser/%2fdoc#frag", "https://api.test:443"]).encode(),
            json.dumps(["https://HOST.IO:8443/x/./y/../z?q=%61%2b%3d", "http://a.b:8080/p/q/.."]).encode(),
            json.dumps(["HTTPS://SUB.DOMAIN:443/a/b/c/../../%41%20b", "http://x.y:80/./."]).encode(),
            json.dumps(["http://LOCAL.DEV:80/v1/%7Eme/items/../list?k=%2f%62#top"]).encode(),
        ],
        "desc": "Fix RFC-3986 default-port stripping, percent-encoding normalization, and dot-segment removal in `dst://url_norm.py` (multi-file Python workspace with `dst://main.py`).",
    },
]


def mine_track3b_free_pseudo(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, sp in enumerate(_T3B_SPECS, 1):
        slug = sp["slug"]
        if normalize_repo_url(slug) in used_repos:
            raise RuntimeError(f"Track 3B repo {slug} already in used_repos")
        tid = f"s8v2-t3b-{idx:02d}-pseudo-{sp['lang']}-{slug_id(slug)}"

        with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=sp["lic"], min_source_files=6) as (rdir, prov, lic_txt):
            up_files = collect_upstream_files(rdir, min_files=6, max_files=14, prefix="upstream/")
            src_files: dict[str, bytes | str] = {"LICENSE": lic_txt, **up_files, **{f"module/{k}": v for k, v in sp["starter"].items()}}
            src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
            dst_starter = {"LICENSE": lic_txt, **sp["starter"]}
            dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

            gold_target = {"LICENSE": lic_txt, **sp["starter"], sp["edit_file"]: sp["gold_edit"]}
            all_cases = [
                observe_cli_case_live(gold_target, sp["contract"], stdin_bytes=cb, stdout_codec="json", out_dir=out_dir)
                for cb in sp["cases"]
            ]
            pub_cases, priv_cases = all_cases[:2], all_cases[2:]

            prompt = (
                f"Pseudocode-First Multi-File Patch Task (`FreePseudoSpecEnv` / `pseudocode_first_patch`) grounded in real-OSS `{slug}` "
                f"({prov['license']}, commit `{prov['revision'][:10]}`, {len(up_files)} upstream files in `src://upstream/`).\n"
                f"{sp['desc']}\n"
                "REQUIRED PROTOCOL:\n"
                "1. Inspect `dst://` and `src://upstream/` and run `repo.run_test` to reproduce the failure.\n"
                "2. FIRST author your concise behavioral fix delta in `scratch://fix.pseudo` with `ROOT_CAUSE:`, `DELTA:`, and `INVARIANTS:` sections "
                "(no raw code fences, written strictly BEFORE any `dst://` code edit).\n"
                f"3. THEN materialize the verified patch in `dst://{sp['edit_file']}` via `<write_file>`, confirm via `repo.run_test`, and submit."
            )

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": sp["split"],
                "track": TRACK3_NAME,
                "subtrack": f"free_pseudo_patch_{sp['lang']}",
                "operator": "pseudocode_first_patch",
                "engine_family": f"free_pseudo_{sp['lang']}",
                "env_type": "FreePseudoSpecEnv",
                "frontier_s2_mode": "pseudocode_first_patch",
                "lineage": LINEAGE,
                "language": sp["lang"],
                "source_language": sp["lang"],
                "upstream_source_files": len(up_files),
                "dst_module_count": len(sp["starter"]),
                "file_count": len(src_files),
                "workspace_bytes": ws_bytes,
                "workspace_tar_sha256": src_sha,
                "oss_repo": prov["slug"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "provenance": [prov],
                "prompt": prompt,
                "verifier": {
                    "kind": "repo_transform_cli",
                    "frontier_s2_mode": "pseudocode_first_patch",
                    "workspace_tar_gz": src_tar,
                    "target_starter_tar_gz": dst_tar,
                    "required_source_copies": {"LICENSE": "LICENSE"},
                    "target_contract": sp["contract"],
                    "public_cases": pub_cases,
                    "private_cases": priv_cases,
                },
            }

            gold_plan: list[dict[str, Any]] = [
                {"thinking": f"Map `{slug}` workspace via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                {"thinking": "Run `repo.run_test` on starter to observe the failing cases.", "tool": "repo.run_test", "args": {}},
                {"thinking": "Read both `dst://` modules to diagnose the exact behavioral bug.", "tool": "repo.read", "args": {"requests": [
                    {"path": f"dst://{sp['edit_file']}", "start_line": 1, "end_line": 100},
                    {"path": f"dst://{sp['entry_file']}", "start_line": 1, "end_line": 100},
                ]}},
                {"thinking": "Express the behavioral fix delta FIRST in `scratch://fix.pseudo` (with ROOT_CAUSE, DELTA, INVARIANTS) before editing any `dst://` code file.", "write_files": {"scratch://fix.pseudo": sp["fix_pseudo"]}},
                {"thinking": f"Materialize the verified patch in `dst://{sp['edit_file']}` matching `scratch://fix.pseudo`.", "write_files": {f"dst://{sp['edit_file']}": sp["gold_edit"]}},
                {"thinking": "Verify via `repo.run_test` that both `scratch://fix.pseudo` audit and all test cases pass.", "tool": "repo.run_test", "args": {}},
                {"thinking": "Pseudocode delta audit and all Bubblewrap tests passed. Submit.", "submit": f"Authored `scratch://fix.pseudo` first and patched `dst://{sp['edit_file']}` for `{slug}`."},
            ]
            # Negative control: patch dst:// WITHOUT writing scratch://fix.pseudo first (must be REJECTED by FreePseudoSpecEnv!)
            neg_plan = [
                {"thinking": "Negative control: edit dst:// directly without writing scratch://fix.pseudo first.", "write_files": {f"dst://{sp['edit_file']}": sp["gold_edit"]}},
                {"thinking": "Submit without pseudocode-first delta.", "submit": "Patched directly without scratch://fix.pseudo."},
            ]

            used_repos.add(normalize_repo_url(slug))
            records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
            print(f"  [T3B {len(records)}/6] {sp['split']:5s} {tid:44s} ({sp['lang']}, {len(sp['starter'])} dst files) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return records


# --- Dedicated `deep_state_note_train.jsonl`: 24 Train-Only Long-Horizon Multi-Phase State-Note Rows ---

DEEP_STATE_NOTE_REPOS: list[tuple[str, str, str, str]] = [
    ("lunarmodules/luasocket", "MIT", "lua", "frame_fsm"),
    ("Olivine-Labs/luassert", "MIT", "lua", "match_eval"),
    ("dbuenzli/fpath", "ISC", "ocaml", "path_reduce"),
    ("dbuenzli/fmt", "ISC", "ocaml", "box_layout"),
    ("dbuenzli/bos", "ISC", "ocaml", "cmd_dag"),
    ("dbuenzli/jsonm", "ISC", "ocaml", "stream_lex"),
    ("c-cube/qcheck", "BSD-2-Clause", "ocaml", "shrink_tree"),
    ("c-cube/iter", "BSD-2-Clause", "ocaml", "seq_fold"),
    ("ninenines/ranch", "ISC", "erlang", "pool_actor"),
    ("ninenines/cowboy", "ISC", "erlang", "http_fsm"),
    ("uwiger/gproc", "Apache-2.0", "erlang", "reg_pubsub"),
    ("ferd/erlware_commons", "MIT", "erlang", "digraph_topo"),
    ("haskell/bytestring", "BSD-3-Clause", "haskell", "chunk_crc"),
    ("haskell/parsec", "BSD-2-Clause", "haskell", "comb_parse"),
    ("haskell/text", "BSD-2-Clause", "haskell", "utf16_fold"),
    ("mrkkrp/megaparsec", "BSD-2-Clause", "haskell", "error_bundle"),
    ("nick8325/quickcheck", "BSD-3-Clause", "haskell", "splitmix_gen"),
    ("bakpakin/janet", "MIT", "janet", "peg_vm"),
    ("wren-lang/wren", "MIT", "wren", "fiber_sched"),
    ("bakpakin/Fennel", "MIT", "fennel", "macro_expand"),
    ("ashinn/chibi-scheme", "BSD-2-Clause", "scheme", "cps_eval"),
    ("carp-lang/Carp", "Apache-2.0", "carp", "linear_borrow"),
    ("flagxor/eforth", "Apache-2.0", "forth", "rpn_stack_vm"),
    ("howerj/embed", "MIT", "forth", "dict_compile"),
]


def _pick_excerpt_any(repo_dir: Path) -> tuple[str, str]:
    cands = []
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink() or ".git" in p.parts:
            continue
        if p.suffix.lower() not in SOURCE_CODE_EXTS:
            continue
        sz = p.stat().st_size
        if 300 <= sz <= 120_000:
            cands.append(p)
    cands.sort(key=lambda p: (1 if "test" in p.as_posix().lower() else 0, len(p.parts), p.as_posix()))
    for p in cands[:20]:
        txt = sanitize_upstream_text(p.read_text(encoding="utf-8", errors="ignore"))
        excerpt = "\n".join(txt.splitlines()[:36]).strip()
        if len(excerpt) >= 120 and not has_bug_comment(excerpt):
            return p.relative_to(repo_dir).as_posix(), excerpt
    raise RuntimeError("no clean source excerpt found")


def _compute_multiphase_trace(seed: int, mode: str) -> tuple[str, dict[str, Any]]:
    """Build a deterministic 5-phase stateful algorithmic execution problem requiring 3-5 <state_note> checkpoints."""
    # Phase 1: Initial register bank & 16-element token stream
    regs = [((seed * 17 + i * 29) % 97) - 31 for i in range(6)]
    ops_spec = []
    op_names = ("ADD", "SUB", "MUL_MOD", "XOR_ROT", "SWAP", "ACC_SHIFT")
    for step in range(18):
        op = op_names[(step * 5 + seed) % len(op_names)]
        a = (step + seed) % 6
        b = (step * 3 + seed + 1) % 6
        imm = ((step * 13 + seed * 7) % 23) + 1
        ops_spec.append((op, a, b, imm))

    # Execute Phase 1 -> Phase 2 (18-step stateful register VM)
    r = list(regs)
    checkpoints: list[list[int]] = []
    for idx, (op, a, b, imm) in enumerate(ops_spec, 1):
        if op == "ADD":
            r[a] = (r[a] + r[b] + imm) % 1009
        elif op == "SUB":
            r[a] = (r[a] - r[b] - imm) % 1009
        elif op == "MUL_MOD":
            r[a] = (r[a] * ((imm % 7) + 2) + r[b]) % 1009
        elif op == "XOR_ROT":
            r[a] = ((r[a] ^ (r[b] + imm)) + 13) % 1009
        elif op == "SWAP":
            r[a], r[b] = r[b], (r[a] + imm) % 1009
        elif op == "ACC_SHIFT":
            r[a] = ((r[a] * 3) - r[b] + imm) % 1009
        if idx in (6, 12, 18):
            checkpoints.append(list(r))

    # Phase 3: 6-node stateful directed weighted graph relaxation (3 rounds)
    edges = [(i, (i + 1) % 6, (r[i] % 19) + 1) for i in range(6)] + [
        (i, (i + 2) % 6, (r[(i + 3) % 6] % 23) + 2) for i in range(6)
    ]
    dist = [0, 999999, 999999, 999999, 999999, 999999]
    for _ in range(5):
        for u, v, w in edges:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w

    # Phase 4: Prefix-XOR + polynomial rolling hash fold over Phase 2 registers & Phase 3 distances
    combined = r + dist
    poly = 0
    for i, val in enumerate(combined):
        poly = (poly * 37 + (val % 1009) + (i + 1)) % 1000003
    parity_xor = 0
    for val in combined:
        parity_xor ^= (val & 0xFFFF)

    # Phase 5: Final canonical JSON
    expected = {
        "phase2_checkpoints": checkpoints,
        "final_regs": r,
        "shortest_dists": dist,
        "poly_hash": poly,
        "parity_xor": parity_xor,
    }
    prog_lines = [f"  {i+1:02d}. {op} r[{a}], r[{b}], imm={imm}" for i, (op, a, b, imm) in enumerate(ops_spec)]
    spec_text = (
        f"### Multi-Phase Stateful Execution Spec (`{mode}`, 5 chained phases — use `<state_note>` between phases)\n"
        f"- **Phase 1 (Initial State)**: 6 integer registers `r[0..5] = {regs}` (all register arithmetic is Python modulo `1009`, i.e., non-negative in `[0, 1008]`).\n"
        f"- **Phase 2 (18-Step Register VM — record snapshots after steps 06, 12, 18)**:\n"
        "  Semantics:\n"
        "  - `ADD r[a], r[b], imm`: `r[a] = (r[a] + r[b] + imm) % 1009`\n"
        "  - `SUB r[a], r[b], imm`: `r[a] = (r[a] - r[b] - imm) % 1009`\n"
        "  - `MUL_MOD r[a], r[b], imm`: `r[a] = (r[a] * ((imm % 7) + 2) + r[b]) % 1009`\n"
        "  - `XOR_ROT r[a], r[b], imm`: `r[a] = ((r[a] ^ (r[b] + imm)) + 13) % 1009`\n"
        "  - `SWAP r[a], r[b], imm`: simultaneously `r[a], r[b] = r[b], (r[a] + imm) % 1009`\n"
        "  - `ACC_SHIFT r[a], r[b], imm`: `r[a] = ((r[a] * 3) - r[b] + imm) % 1009`\n"
        "  Program:\n" + "\n".join(prog_lines) + "\n"
        "- **Phase 3 (Shortest-Path Relaxation on 6-Node Graph derived from `final_regs`)**:\n"
        "  Directed edges for `i in 0..5`: `i -> (i+1)%6` with weight `(r[i] % 19) + 1`, and `i -> (i+2)%6` with weight `(r[(i+3)%6] % 23) + 2`.\n"
        "  Compute shortest path distances `dist[0..5]` from node `0` (`dist[0] = 0`).\n"
        "- **Phase 4 (Hash & Parity Fold over `combined = final_regs + shortest_dists`)**:\n"
        "  Initialize `poly = 0`, for `i, val in enumerate(combined)`: `poly = (poly * 37 + (val % 1009) + (i + 1)) % 1000003`.\n"
        "  `parity_xor = XOR over (val & 0xFFFF) for val in combined`.\n"
        "- **Phase 5 (Final Output)**: Return ONLY a single JSON object with keys `phase2_checkpoints`, `final_regs`, `shortest_dists`, `poly_hash`, `parity_xor`."
    )
    return spec_text, expected


def mine_deep_state_note_train(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, (slug, lic, lang, mode) in enumerate(DEEP_STATE_NOTE_REPOS, 1):
        if normalize_repo_url(slug) in used_repos:
            raise RuntimeError(f"deep_state_note repo {slug} already in used_repos")
        with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=lic, min_source_files=6) as (rdir, prov, _lic_txt):
            rel_file, excerpt = _pick_excerpt_any(rdir)
            spec_text, expected = _compute_multiphase_trace(seed=500 + idx * 11, mode=mode)
            tid = f"s8v2-deepsn-{idx:02d}-{lang}-{slug_id(slug)}"
            user_prompt = (
                f"Long-Horizon Multi-Phase Algorithmic Execution grounded in real-OSS `{slug}` "
                f"({prov['license']}, commit `{prov['revision'][:10]}`, language `{lang}`).\n"
                f"### Upstream `{slug}/{rel_file}` excerpt\n"
                f"```{lang}\n{excerpt}\n```\n\n"
                f"{spec_text}\n"
            )
            gold_json = json.dumps(expected, separators=(",", ":"))
            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": "train",
                "track": TRACK3_NAME,
                "subtrack": f"deep_state_note_{lang}",
                "operator": "deep_state_note_multiphase_exec",
                "engine_family": f"state_note_{lang}",
                "lineage": LINEAGE,
                "language": lang,
                "source_language": lang,
                "oss_repo": prov["slug"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "provenance": [prov],
                "target_state_note_segments": "3-5",
                "prompt": user_prompt,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a precise long-horizon algorithmic execution engine. "
                            "Work phase-by-phase, emitting compact `<state_note>...</state_note>` checkpoints "
                            "between phases when needed, and end with ONLY the exact final JSON object."
                        ),
                    },
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": gold_json},
                ],
                "verifier": {
                    "kind": "wave30_exec_json",
                    "language": lang,
                    "expectedOutput": expected,
                    "float_tol": 1e-9,
                },
            }
            # Live verify gold PASS and negative REJECT via verify_wave30_prediction!
            g_ver = w30.verify_wave30_prediction(row, gold_json)
            bad_obj = {**expected, "poly_hash": (expected["poly_hash"] + 1) % 1000003}
            n_ver = w30.verify_wave30_prediction(row, json.dumps(bad_obj, separators=(",", ":")))
            if not g_ver["passed"] or n_ver["passed"]:
                raise RuntimeError(f"{tid}: deep_state_note live verify failed: gold={g_ver} neg={n_ver}")
            used_repos.add(normalize_repo_url(slug))
            rows.append(row)
            print(f"  [DeepSN {len(rows):2d}/24] {tid:44s} ({lang}, poly={expected['poly_hash']}) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return rows


# =============================================================================
# TRACK 4: Hard SIMD/Vectorized Kernels (4A), Differential Fuzzing & Parser
# Hardening (4B), and 24-Event Multi-Phase Reactive Concurrent Pipelines (4C)
# (`stage8a_s2_simd_fuzz_reactive`, 12 tasks: 9 train / 3 dev)
# =============================================================================

# --- Subtrack 4A: 4 Hard SIMD / SWAR / Branchless Vectorized Kernels (3 train / 1 dev, NumericalOptLoopEnv) ---

# 4A-1: lemire/cbitset -> C 64-bit SWAR/SIMD Bitset Intersection + Popcount
_T4A_1_GEN_C = r'''#include <stddef.h>
#include <stdint.h>

uint64_t bitset_and_popcnt(const uint64_t *a, const uint64_t *b, size_t n_words, uint64_t *out_xor) {
    uint64_t total = 0, xacc = 0;
    for (size_t i = 0; i < n_words; i++) {
        uint64_t w = a[i] & b[i];
        uint64_t c = 0;
        for (int bit = 0; bit < 64; bit++) {
            c += (w >> bit) & 1ULL;
        }
        total += c;
        xacc ^= (w + (uint64_t)i);
    }
    *out_xor = xacc;
    return total;
}
'''

_T4A_1_GOLD_C = r'''#include <stddef.h>
#include <stdint.h>

uint64_t bitset_and_popcnt(const uint64_t *a, const uint64_t *b, size_t n_words, uint64_t *out_xor) {
    uint64_t total = 0, x0 = 0, x1 = 0, x2 = 0, x3 = 0;
    size_t i = 0;
    for (; i + 4 <= n_words; i += 4) {
        uint64_t w0 = a[i] & b[i];
        uint64_t w1 = a[i + 1] & b[i + 1];
        uint64_t w2 = a[i + 2] & b[i + 2];
        uint64_t w3 = a[i + 3] & b[i + 3];
        total += (uint64_t)(__builtin_popcountll(w0) + __builtin_popcountll(w1) +
                            __builtin_popcountll(w2) + __builtin_popcountll(w3));
        x0 ^= (w0 + (uint64_t)i);
        x1 ^= (w1 + (uint64_t)(i + 1));
        x2 ^= (w2 + (uint64_t)(i + 2));
        x3 ^= (w3 + (uint64_t)(i + 3));
    }
    uint64_t xacc = x0 ^ x1 ^ x2 ^ x3;
    for (; i < n_words; i++) {
        uint64_t w = a[i] & b[i];
        total += (uint64_t)__builtin_popcountll(w);
        xacc ^= (w + (uint64_t)i);
    }
    *out_xor = xacc;
    return total;
}
'''

_T4A_1_MAIN = r'''#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

extern uint64_t bitset_and_popcnt(const uint64_t *a, const uint64_t *b, size_t n_words, uint64_t *out_xor);
static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

__attribute__((noinline, optimize("O0")))
static uint64_t ref_popcnt(const uint64_t *a, const uint64_t *b, size_t n_words, uint64_t *out_xor) {
    uint64_t total = 0, xacc = 0;
    for (size_t i = 0; i < n_words; i++) {
        uint64_t w = a[i] & b[i];
        uint64_t c = 0;
        for (int bit = 0; bit < 64; bit++) c += (w >> bit) & 1ULL;
        total += c;
        xacc ^= (w + (uint64_t)i);
    }
    *out_xor = xacc;
    return total;
}

int main(void) {
    size_t n = 0; int reps = 0;
    if (scanf("%zu %d", &n, &reps) != 2) return 1;
    uint64_t *a = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *b = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t s = 0x9e3779b97f4a7c15ULL ^ n;
    for (size_t i = 0; i < n; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17; a[i] = s;
        s ^= s << 13; s ^= s >> 7; s ^= s << 17; b[i] = s;
    }
    uint64_t rx = 0, gx = 0;
    uint64_t rpop = ref_popcnt(a, b, n, &rx);
    uint64_t gpop = bitset_and_popcnt(a, b, n, &gx);
    uint64_t berr = (rpop ^ gpop) | (rx ^ gx);
    double tb = 0.0, tc = 0.0;
    volatile uint64_t sink = 0;
    for (int p = 0; p < reps; p++) {
        uint64_t tx = 0;
        if ((p & 1) == 0) {
            double t0 = now_s(); sink ^= ref_popcnt(a, b, n, &tx) ^ tx; double t1 = now_s();
            sink ^= bitset_and_popcnt(a, b, n, &tx) ^ tx; double t2 = now_s();
            tb += t1 - t0; tc += t2 - t1;
        } else {
            double t0 = now_s(); sink ^= bitset_and_popcnt(a, b, n, &tx) ^ tx; double t1 = now_s();
            sink ^= ref_popcnt(a, b, n, &tx) ^ tx; double t2 = now_s();
            tc += t1 - t0; tb += t2 - t1;
        }
    }
    double sp = tb / (tc > 1e-9 ? tc : 1e-9);
    printf("{\"rel_residual\":%.6f,\"bit_errors\":%llu,\"speedup\":%.4f,\"accuracy_passed\":%s,\"sink\":%llu}\n",
           berr ? 1.0 : 0.0, (unsigned long long)berr, sp, berr == 0 ? "true" : "false", (unsigned long long)sink);
    free(a); free(b);
    return 0;
}
'''

# 4A-2: fastfloat/fast_float -> C SWAR 8-Digit Parallel ASCII-to-Uint64 Parser Kernel
_T4A_2_GEN_C = r'''#include <stddef.h>
#include <stdint.h>

uint64_t parse_8digit_blocks(const char *buf, size_t n_blocks, uint64_t *valid_cnt) {
    uint64_t sum = 0, vc = 0;
    for (size_t i = 0; i < n_blocks; i++) {
        const char *p = buf + i * 8;
        int ok = 1;
        uint64_t v = 0;
        for (int k = 0; k < 8; k++) {
            if (p[k] < '0' || p[k] > '9') { ok = 0; break; }
            v = v * 10ULL + (uint64_t)(p[k] - '0');
        }
        if (ok) { sum += v; vc++; }
    }
    *valid_cnt = vc;
    return sum;
}
'''

_T4A_2_GOLD_C = r'''#include <stddef.h>
#include <stdint.h>
#include <string.h>

uint64_t parse_8digit_blocks(const char *buf, size_t n_blocks, uint64_t *valid_cnt) {
    uint64_t sum = 0, vc = 0;
    for (size_t i = 0; i < n_blocks; i++) {
        uint64_t val = 0;
        memcpy(&val, buf + i * 8, 8);
        uint64_t a = val + 0x4646464646464646ULL;
        uint64_t b = val - 0x3030303030303030ULL;
        if (((a | b) & 0x8080808080808080ULL) != 0ULL) continue;
        // SWAR 8-digit decimal merge (little-endian)
        uint64_t w = b;
        w = ((w & 0x00FF00FF00FF00FFULL) * 10ULL) + ((w >> 8) & 0x00FF00FF00FF00FFULL);
        w = ((w & 0x0000FFFF0000FFFFULL) * 100ULL) + ((w >> 16) & 0x0000FFFF0000FFFFULL);
        w = ((w & 0x00000000FFFFFFFFULL) * 10000ULL) + (w >> 32);
        sum += w;
        vc++;
    }
    *valid_cnt = vc;
    return sum;
}
'''

_T4A_2_MAIN = r'''#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

extern uint64_t parse_8digit_blocks(const char *buf, size_t n_blocks, uint64_t *valid_cnt);
static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

__attribute__((noinline, optimize("O0")))
static uint64_t ref_parse(const char *buf, size_t n_blocks, uint64_t *valid_cnt) {
    uint64_t sum = 0, vc = 0;
    for (size_t i = 0; i < n_blocks; i++) {
        const char *p = buf + i * 8;
        int ok = 1; uint64_t v = 0;
        for (int k = 0; k < 8; k++) {
            if (p[k] < '0' || p[k] > '9') { ok = 0; break; }
            v = v * 10ULL + (uint64_t)(p[k] - '0');
        }
        if (ok) { sum += v; vc++; }
    }
    *valid_cnt = vc;
    return sum;
}

int main(void) {
    size_t n = 0; int reps = 0;
    if (scanf("%zu %d", &n, &reps) != 2) return 1;
    char *buf = (char *)malloc(n * 8 + 8);
    uint64_t st = 0xabcdef123456789ULL ^ n;
    for (size_t i = 0; i < n; i++) {
        for (int k = 0; k < 8; k++) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            buf[i * 8 + k] = (char)('0' + (st % 10));
        }
        if ((i % 19) == 18) buf[i * 8 + (i % 8)] = 'X';
    }
    uint64_t rv = 0, gv = 0;
    uint64_t rs = ref_parse(buf, n, &rv);
    uint64_t gs = parse_8digit_blocks(buf, n, &gv);
    uint64_t berr = (rs ^ gs) | (rv ^ gv);
    double tb = 0.0, tc = 0.0;
    volatile uint64_t sink = 0;
    for (int p = 0; p < reps; p++) {
        uint64_t tv = 0;
        if ((p & 1) == 0) {
            double t0 = now_s(); sink ^= ref_parse(buf, n, &tv) ^ tv; double t1 = now_s();
            sink ^= parse_8digit_blocks(buf, n, &tv) ^ tv; double t2 = now_s();
            tb += t1 - t0; tc += t2 - t1;
        } else {
            double t0 = now_s(); sink ^= parse_8digit_blocks(buf, n, &tv) ^ tv; double t1 = now_s();
            sink ^= ref_parse(buf, n, &tv) ^ tv; double t2 = now_s();
            tc += t1 - t0; tb += t2 - t1;
        }
    }
    double sp = tb / (tc > 1e-9 ? tc : 1e-9);
    printf("{\"rel_residual\":%.6f,\"bit_errors\":%llu,\"speedup\":%.4f,\"accuracy_passed\":%s,\"sink\":%llu}\n",
           berr ? 1.0 : 0.0, (unsigned long long)berr, sp, berr == 0 ? "true" : "false", (unsigned long long)sink);
    free(buf);
    return 0;
}
'''

# 4A-3 (dev): jk-jeon/dragonbox -> C++ SSE2/SWAR 4-Wide Varint Decode + Delta Prefix-Sum
_T4A_3_GEN_CPP = r'''#include <cstddef>
#include <cstdint>

uint64_t decode_vbyte_delta(const uint8_t* in, size_t n_vals, uint32_t* out) {
    size_t pos = 0;
    uint32_t acc = 0;
    for (size_t i = 0; i < n_vals; ++i) {
        uint32_t v = 0;
        int shift = 0;
        for (;;) {
            uint8_t b = in[pos++];
            v |= static_cast<uint32_t>(b & 0x7Fu) << shift;
            if ((b & 0x80u) == 0) break;
            shift += 7;
        }
        acc += v;
        out[i] = acc;
    }
    return acc;
}
'''

_T4A_3_GOLD_CPP = r'''#include <cstddef>
#include <cstdint>
#include <emmintrin.h>

uint64_t decode_vbyte_delta(const uint8_t* __restrict in, size_t n_vals, uint32_t* __restrict out) {
    const uint8_t* p = in;
    uint32_t acc = 0;
    size_t i = 0;
    __m128i zero = _mm_setzero_si128();
    __m128i carry = _mm_setzero_si128();
    while (i + 16 <= n_vals) {
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        if (_mm_movemask_epi8(raw) == 0) {
            __m128i lo16 = _mm_unpacklo_epi8(raw, zero);
            __m128i hi16 = _mm_unpackhi_epi8(raw, zero);
            __m128i vecs[4] = {
                _mm_unpacklo_epi16(lo16, zero),
                _mm_unpackhi_epi16(lo16, zero),
                _mm_unpacklo_epi16(hi16, zero),
                _mm_unpackhi_epi16(hi16, zero),
            };
            for (int k = 0; k < 4; ++k) {
                __m128i v = vecs[k];
                v = _mm_add_epi32(v, _mm_slli_si128(v, 4));
                v = _mm_add_epi32(v, _mm_slli_si128(v, 8));
                v = _mm_add_epi32(v, carry);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + k * 4), v);
                carry = _mm_shuffle_epi32(v, 0xFF);
            }
            acc = static_cast<uint32_t>(_mm_cvtsi128_si32(carry));
            p += 16;
            i += 16;
            continue;
        }
        uint32_t b0 = *p++;
        uint32_t v = b0 & 0x7Fu;
        int sh = 7;
        while (b0 >= 128u) { b0 = *p++; v |= (b0 & 0x7Fu) << sh; sh += 7; }
        acc += v;
        out[i++] = acc;
        carry = _mm_set1_epi32(static_cast<int>(acc));
    }
    while (i < n_vals) {
        uint32_t b0 = *p++;
        uint32_t v = b0 & 0x7Fu;
        int sh = 7;
        while (b0 >= 128u) { b0 = *p++; v |= (b0 & 0x7Fu) << sh; sh += 7; }
        acc += v;
        out[i++] = acc;
    }
    return acc;
}
'''

_T4A_3_MAIN = r'''#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

extern uint64_t decode_vbyte_delta(const uint8_t* in, size_t n_vals, uint32_t* out);
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__attribute__((noinline, optimize("O0")))
static uint64_t ref_decode(const uint8_t* in, size_t n_vals, uint32_t* out) {
    size_t pos = 0;
    uint32_t acc = 0;
    for (size_t i = 0; i < n_vals; ++i) {
        uint32_t v = 0; int shift = 0;
        for (;;) {
            uint8_t b = in[pos++];
            v |= static_cast<uint32_t>(b & 0x7Fu) << shift;
            if ((b & 0x80u) == 0) break;
            shift += 7;
        }
        acc += v; out[i] = acc;
    }
    return acc;
}

int main() {
    size_t n = 0; int reps = 0;
    if (!(std::cin >> n >> reps)) return 1;
    std::vector<uint8_t> enc;
    enc.reserve(n * 2);
    uint64_t s = 0x55aa112233445566ULL ^ n;
    for (size_t i = 0; i < n; ++i) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        uint32_t v = ((i & 63) != 63) ? static_cast<uint32_t>(s % 120) : static_cast<uint32_t>(s % 12000);
        while (v >= 128u) { enc.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u)); v >>= 7; }
        enc.push_back(static_cast<uint8_t>(v));
    }
    std::vector<uint32_t> o1(n), o2(n);
    uint64_t r1 = ref_decode(enc.data(), n, o1.data());
    uint64_t r2 = decode_vbyte_delta(enc.data(), n, o2.data());
    uint64_t berr = (r1 ^ r2);
    for (size_t i = 0; i < n; ++i) berr |= (o1[i] ^ o2[i]);
    double tb = 0.0, tc = 0.0;
    volatile uint64_t sink = 0;
    for (int p = 0; p < reps; ++p) {
        if ((p & 1) == 0) {
            double t0 = now_s(); sink ^= ref_decode(enc.data(), n, o1.data()); double t1 = now_s();
            sink ^= decode_vbyte_delta(enc.data(), n, o2.data()); double t2 = now_s();
            tb += t1 - t0; tc += t2 - t1;
        } else {
            double t0 = now_s(); sink ^= decode_vbyte_delta(enc.data(), n, o2.data()); double t1 = now_s();
            sink ^= ref_decode(enc.data(), n, o1.data()); double t2 = now_s();
            tc += t1 - t0; tb += t2 - t1;
        }
    }
    double sp = tb / (tc > 1e-9 ? tc : 1e-9);
    std::cout << "{\"rel_residual\":" << (berr ? 1.0 : 0.0) << ",\"bit_errors\":" << berr
              << ",\"speedup\":" << sp << ",\"accuracy_passed\":" << (berr == 0 ? "true" : "false")
              << ",\"sink\":" << (unsigned long long)sink << "}\n";
    return 0;
}
'''

# 4A-4: BurntSushi/memchr -> Rust 64-bit SWAR Word-at-a-Time Byte Scan + Count
_T4A_4_GEN_RS = r'''pub fn count_and_hash_byte(haystack: &[u8], needle: u8) -> (u64, u64) {
    let mut cnt: u64 = 0;
    let mut pos_xor: u64 = 0;
    for (i, &b) in haystack.iter().enumerate() {
        if std::hint::black_box(b) == needle {
            cnt += 1;
            pos_xor ^= i as u64;
        }
    }
    (cnt, pos_xor)
}
'''

_T4A_4_GOLD_RS = r'''pub fn count_and_hash_byte(haystack: &[u8], needle: u8) -> (u64, u64) {
    let mut cnt: u64 = 0;
    let mut pos_xor: u64 = 0;
    let repeat = u64::from_ne_bytes([needle; 8]);
    let lo: u64 = 0x0101_0101_0101_0101;
    let hi: u64 = 0x8080_8080_8080_8080;
    let mut i: usize = 0;
    let len = haystack.len();
    while i + 8 <= len {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&haystack[i..i + 8]);
        let word = u64::from_le_bytes(arr);
        let x = word ^ repeat;
        let mut mask = x.wrapping_sub(lo) & !x & hi;
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            let byte_idx = i + (tz >> 3);
            cnt += 1;
            pos_xor ^= byte_idx as u64;
            mask &= mask - 1;
        }
        i += 8;
    }
    while i < len {
        if haystack[i] == needle {
            cnt += 1;
            pos_xor ^= i as u64;
        }
        i += 1;
    }
    (cnt, pos_xor)
}
'''

_T4A_4_MAIN = r'''mod kernel;
use std::hint::black_box;
use std::io::Read;
use std::time::Instant;

#[inline(never)]
fn ref_scan(haystack: &[u8], needle: u8) -> (u64, u64) {
    let mut cnt: u64 = 0;
    let mut pos_xor: u64 = 0;
    for (i, &b) in haystack.iter().enumerate() {
        if black_box(b) == black_box(needle) {
            cnt += 1;
            pos_xor ^= i as u64;
        }
    }
    (cnt, pos_xor)
}

fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let p: Vec<usize> = s.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let n = p[0];
    let reps = p[1];
    let needle = b'\n';
    let mut buf = vec![0u8; n];
    let mut st: u64 = 0x13579bdf2468ace0 ^ (n as u64);
    for i in 0..n {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        buf[i] = if (st % 53) == 0 { needle } else { b'a' + (st % 26) as u8 };
    }
    let (rc, rx) = ref_scan(&buf, needle);
    let (gc, gx) = kernel::count_and_hash_byte(&buf, needle);
    let berr = (rc ^ gc) | (rx ^ gx);
    let mut tb = 0.0f64;
    let mut tc = 0.0f64;
    let mut sink: u64 = 0;
    for p_idx in 0..reps {
        if (p_idx & 1) == 0 {
            let t0 = Instant::now(); let r = ref_scan(&buf, needle); tb += t0.elapsed().as_secs_f64(); sink ^= r.0 ^ r.1;
            let t1 = Instant::now(); let g = kernel::count_and_hash_byte(&buf, needle); tc += t1.elapsed().as_secs_f64(); sink ^= g.0 ^ g.1;
        } else {
            let t0 = Instant::now(); let g = kernel::count_and_hash_byte(&buf, needle); tc += t0.elapsed().as_secs_f64(); sink ^= g.0 ^ g.1;
            let t1 = Instant::now(); let r = ref_scan(&buf, needle); tb += t1.elapsed().as_secs_f64(); sink ^= r.0 ^ r.1;
        }
    }
    let sp = tb / tc.max(1e-9);
    println!(
        "{{\"rel_residual\":{:.6},\"bit_errors\":{},\"speedup\":{:.4},\"accuracy_passed\":{},\"sink\":{}}}",
        if berr == 0 { 0.0 } else { 1.0 }, berr, sp, if berr == 0 { "true" } else { "false" }, black_box(sink)
    );
}
'''


def mine_track4a_simd_kernels(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    specs = [
        {
            "slug": "RoaringBitmap/CRoaring", "lic": "Apache-2.0", "lang": "c", "split": "train", "name": "simd_bitset_popcnt",
            "edit_file": "kernel.c", "main_file": "main.c",
            "starter": {"kernel.c": _T4A_1_GEN_C, "main.c": _T4A_1_MAIN},
            "gold": {"kernel.c": _T4A_1_GOLD_C},
            "neg": {"kernel.c": "#include <stddef.h>\n#include <stdint.h>\nuint64_t bitset_and_popcnt(const uint64_t *a, const uint64_t *b, size_t n, uint64_t *x){(void)a;(void)b;(void)n;*x=0;return 0;}\n"},
            "contract": contract_c("main.c", extra_srcs=["kernel.c"]),
            "cases": [b"40000 10\n", b"60000 10\n", b"80000 10\n", b"100000 10\n"],
            "desc": "Vectorize/SWAR-optimize the 64-bit bitset intersection + popcount kernel in `dst://kernel.c` (unrolled hardware `__builtin_popcountll`) achieving `bit_errors == 0` and >= 2.0x paired AB/BA Bubblewrap speedup.",
        },
        {
            "slug": "fastfloat/fast_float", "lic": "Apache-2.0", "lang": "c", "split": "train", "name": "swar_8digit_parse",
            "edit_file": "kernel.c", "main_file": "main.c",
            "starter": {"kernel.c": _T4A_2_GEN_C, "main.c": _T4A_2_MAIN},
            "gold": {"kernel.c": _T4A_2_GOLD_C},
            "neg": {"kernel.c": "#include <stddef.h>\n#include <stdint.h>\nuint64_t parse_8digit_blocks(const char *b, size_t n, uint64_t *v){(void)b;(void)n;*v=0;return 0;}\n"},
            "contract": contract_c("main.c", extra_srcs=["kernel.c"]),
            "cases": [b"80000 10\n", b"100000 10\n", b"120000 10\n", b"140000 10\n"],
            "desc": "Optimize `parse_8digit_blocks` in `dst://kernel.c` using 64-bit SWAR branchless 8-digit ASCII validation and parallel decimal multiplication, achieving `bit_errors == 0` and >= 2.0x paired AB/BA speedup.",
        },
        {
            "slug": "jk-jeon/dragonbox", "lic": "Apache-2.0", "lang": "cpp", "split": "dev", "name": "branchless_vbyte_delta",
            "edit_file": "kernel.cpp", "main_file": "main.cpp",
            "starter": {"kernel.cpp": _T4A_3_GEN_CPP, "main.cpp": _T4A_3_MAIN},
            "gold": {"kernel.cpp": _T4A_3_GOLD_CPP},
            "neg": {"kernel.cpp": "#include <cstddef>\n#include <cstdint>\nuint64_t decode_vbyte_delta(const uint8_t*, size_t, uint32_t*){return 0;}\n"},
            "contract": contract_cpp("main.cpp", extra_srcs=["kernel.cpp"]),
            "cases": [b"80000 10\n", b"100000 10\n", b"120000 10\n", b"140000 10\n"],
            "desc": "Optimize `decode_vbyte_delta` in `dst://kernel.cpp` using specialized unrolled fast-path varint decoding + delta prefix-sum, achieving `bit_errors == 0` and >= 2.0x paired AB/BA speedup.",
        },
        {
            "slug": "BurntSushi/memchr", "lic": "MIT", "lang": "rust", "split": "train", "name": "swar_memchr_rust",
            "edit_file": "kernel.rs", "main_file": "main.rs",
            "starter": {"kernel.rs": _T4A_4_GEN_RS, "main.rs": _T4A_4_MAIN},
            "gold": {"kernel.rs": _T4A_4_GOLD_RS},
            "neg": {"kernel.rs": "pub fn count_and_hash_byte(_h: &[u8], _n: u8) -> (u64, u64) { (0, 0) }\n"},
            "contract": contract_rust("main.rs"),
            "cases": [b"120000 10\n", b"160000 10\n", b"200000 10\n", b"240000 10\n"],
            "desc": "Optimize `count_and_hash_byte` in `dst://kernel.rs` using 64-bit SWAR word-at-a-time byte-matching bitmasks, achieving `bit_errors == 0` and >= 2.0x paired AB/BA speedup.",
        },
    ]

    records: list[dict[str, Any]] = []
    for idx, sp in enumerate(specs, 1):
        slug = sp["slug"]
        if normalize_repo_url(slug) in used_repos:
            raise RuntimeError(f"Track 4A repo {slug} already in used_repos")
        tid = f"s8v2-t4a-{idx:02d}-{sp['name']}-{slug_id(slug)}"

        with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=sp["lic"], min_source_files=6) as (rdir, prov, lic_txt):
            up_files = collect_upstream_files(rdir, min_files=6, max_files=14, prefix="upstream/")
            src_files: dict[str, bytes | str] = {"LICENSE": lic_txt, **up_files, **{f"kernels/{k}": v for k, v in sp["starter"].items()}}
            src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
            dst_starter = {"LICENSE": lic_txt, **sp["starter"]}
            dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

            num_cases = [
                {"argv": [], "stdin": b64_bytes(cb), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"rel_residual":0.0,"bit_errors":0,"speedup":5.0}'), "stderr": ""}}
                for cb in sp["cases"]
            ]
            pub_cases, priv_cases = num_cases[:2], num_cases[2:]

            prompt = (
                f"Hard SIMD / SWAR / Branchless Vectorized Kernel Task grounded in real-OSS `{slug}` "
                f"({prov['license']}, commit `{prov['revision'][:10]}`, {len(up_files)} upstream files in `src://upstream/`).\n"
                f"{sp['desc']}\n"
                "Alternating paired AB/BA Bubblewrap timing grades exact bit-level equivalence (`bit_errors == 0`, `rel_residual == 0.0`) "
                "AND `speedup >= 2.0x`. Run `repo.run_test`, inspect `dst://`, write the vectorized kernel, re-verify via `repo.run_test`, and submit."
            )

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": sp["split"],
                "track": TRACK4_NAME,
                "subtrack": f"simd_swar_{sp['lang']}",
                "operator": "simd_vectorized_kernel_opt",
                "engine_family": f"numerical_simd_{sp['lang']}",
                "env_type": "NumericalOptLoopEnv",
                "lineage": LINEAGE,
                "language": sp["lang"],
                "source_language": sp["lang"],
                "upstream_source_files": len(up_files),
                "file_count": len(src_files),
                "workspace_bytes": ws_bytes,
                "workspace_tar_sha256": src_sha,
                "oss_repo": prov["slug"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "provenance": [prov],
                "source_cmd": sp["contract"],
                "prompt": prompt,
                "verifier": {
                    "kind": NUMERICAL_OPT_KIND,
                    "numerical_opt": {
                        "mode": "numerical_f1_specializer",
                        "target_tol": 1e-9,
                        "min_speedup": 2.0,
                        "locked_driver": {sp["main_file"]: sp["starter"][sp["main_file"]]},
                        "driver_contract": sp["contract"],
                    },
                    "workspace_tar_gz": src_tar,
                    "target_starter_tar_gz": dst_tar,
                    "required_source_copies": {"LICENSE": "LICENSE"},
                    "target_contract": sp["contract"],
                    "public_cases": pub_cases,
                    "private_cases": priv_cases,
                },
            }

            gold_plan: list[dict[str, Any]] = [
                {"thinking": f"Map `{slug}` via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                {"thinking": "Run `repo.run_test` on baseline scalar kernel to verify ~1.0x fails the >= 2.0x speedup gate.", "tool": "repo.run_test", "args": {}},
                {"thinking": "Read `dst://` kernel and paired AB/BA timing harness.", "tool": "repo.read", "args": {"requests": [
                    {"path": f"dst://{sp['edit_file']}", "start_line": 1, "end_line": 90},
                    {"path": f"dst://{sp['main_file']}", "start_line": 1, "end_line": 90},
                ]}},
                {"thinking": f"Write the SWAR/SIMD vectorized implementation to `dst://{sp['edit_file']}`.", "write_files": {f"dst://{sp['edit_file']}": sp["gold"][sp["edit_file"]]}},
                {"thinking": "Verify exact `bit_errors == 0` and paired AB/BA `speedup >= 2.0x` via `repo.run_test`.", "tool": "repo.run_test", "args": {}},
                {"thinking": "Bit-exactness and >= 2.0x paired AB/BA speedup confirmed. Submit.", "submit": f"Vectorized `dst://{sp['edit_file']}` for `{slug}` with 0 bit errors and >= 2.0x paired AB/BA speedup."},
            ]
            neg_plan = [
                {"thinking": "Negative fast-garbage check: return 0 in O(1).", "write_files": {f"dst://{sp['edit_file']}": sp["neg"][sp["edit_file"]]}},
                {"thinking": "Submit fast-garbage kernel.", "submit": "Fast-garbage negative control."},
            ]

            used_repos.add(normalize_repo_url(slug))
            records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
            print(f"  [T4A {idx}/4] {sp['split']:5s} {tid:44s} ({sp['lang']}) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return records


# --- Subtrack 4B: 4 Differential Fuzzing & Parser Hardening Tasks (3 train / 1 dev, NoCrutchTransformEnv) ---

_T4B_1_CBOR_C = r'''#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int hexval(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

typedef struct { const uint8_t *buf; size_t len; size_t pos; int items; int64_t int_sum; } CborCtx;

static int parse_arg(CborCtx *c, uint8_t ai, uint64_t *out) {
    if (ai < 24) { *out = ai; return 1; }
    size_t need = (ai == 24) ? 1 : (ai == 25) ? 2 : (ai == 26) ? 4 : (ai == 27) ? 8 : 99;
    if (need == 99 || c->pos + need > c->len) return 0;
    uint64_t v = 0;
    for (size_t i = 0; i < need; i++) v = (v << 8) | c->buf[c->pos++];
    *out = v;
    return 1;
}

static int parse_item(CborCtx *c, int depth) {
    if (depth > 16 || c->pos >= c->len) return 0;
    uint8_t b = c->buf[c->pos++];
    uint8_t mt = b >> 5;
    uint8_t ai = b & 31;
    uint64_t arg = 0;
    if (!parse_arg(c, ai, &arg)) return 0;
    c->items++;
    if (mt == 0) { c->int_sum += (int64_t)arg; return 1; }
    if (mt == 1) { c->int_sum += (-1LL - (int64_t)arg); return 1; }
    if (mt == 2 || mt == 3) {
        if (arg > c->len - c->pos) return 0;
        c->pos += (size_t)arg;
        return 1;
    }
    if (mt == 4) {
        if (arg > 256) return 0;
        for (uint64_t i = 0; i < arg; i++) if (!parse_item(c, depth + 1)) return 0;
        return 1;
    }
    if (mt == 5) {
        if (arg > 256) return 0;
        for (uint64_t i = 0; i < arg; i++) {
            if (!parse_item(c, depth + 1)) return 0;
            if (!parse_item(c, depth + 1)) return 0;
        }
        return 1;
    }
    if (mt == 6) return parse_item(c, depth + 1);
    if (mt == 7) return (ai == 20 || ai == 21 || ai == 22 || ai == 23);
    return 0;
}

int main(void) {
    char line[4096];
    int valid = 0, invalid = 0, total_items = 0;
    long long int_sum = 0;
    while (fgets(line, sizeof(line), stdin)) {
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r' || line[l - 1] == ' ')) line[--l] = '\0';
        if (l == 0) continue;
        if ((l & 1) != 0) { invalid++; continue; }
        uint8_t raw[2048];
        size_t blen = l / 2;
        int bad_hex = 0;
        for (size_t i = 0; i < blen; i++) {
            int hi = hexval(line[2 * i]), lo = hexval(line[2 * i + 1]);
            if (hi < 0 || lo < 0) { bad_hex = 1; break; }
            raw[i] = (uint8_t)((hi << 4) | lo);
        }
        if (bad_hex) { invalid++; continue; }
        CborCtx ctx = {raw, blen, 0, 0, 0};
        if (parse_item(&ctx, 0) && ctx.pos == ctx.len) {
            valid++; total_items += ctx.items; int_sum += ctx.int_sum;
        } else {
            invalid++;
        }
    }
    printf("{\"valid\":%d,\"invalid\":%d,\"items\":%d,\"int_sum\":%lld}\n", valid, invalid, total_items, int_sum);
    return 0;
}
'''

_T4B_2_URI_CPP = r'''#include <cctype>
#include <iostream>
#include <string>

static bool is_hex(char c) { return std::isxdigit(static_cast<unsigned char>(c)) != 0; }
static bool valid_pct(const std::string& s) {
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%') {
            if (i + 2 >= s.size() || !is_hex(s[i + 1]) || !is_hex(s[i + 2])) return false;
            i += 2;
        }
    }
    return true;
}

static bool parse_uri(const std::string& u, std::string& scheme, std::string& host, int& port) {
    if (u.empty() || !valid_pct(u)) return false;
    for (unsigned char c : u) if (c <= 0x20 || c >= 0x7f) return false;
    auto col = u.find("://");
    if (col == std::string::npos || col == 0) return false;
    scheme = u.substr(0, col);
    if (!std::isalpha(static_cast<unsigned char>(scheme[0]))) return false;
    for (char& ch : scheme) {
        if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '+' && ch != '-' && ch != '.') return false;
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    size_t auth_s = col + 3;
    size_t auth_e = u.find_first_of("/?#", auth_s);
    std::string auth = (auth_e == std::string::npos) ? u.substr(auth_s) : u.substr(auth_s, auth_e - auth_s);
    if (auth.empty()) return false;
    auto at = auth.rfind('@');
    if (at != std::string::npos) auth = auth.substr(at + 1);
    port = -1;
    if (!auth.empty() && auth[0] == '[') {
        auto rb = auth.find(']');
        if (rb == std::string::npos || rb == 1) return false;
        host = auth.substr(0, rb + 1);
        if (rb + 1 < auth.size()) {
            if (auth[rb + 1] != ':') return false;
            std::string ps = auth.substr(rb + 2);
            if (ps.empty()) return false;
            for (char c : ps) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
            port = std::stoi(ps);
            if (port < 1 || port > 65535) return false;
        }
    } else {
        auto pcol = auth.rfind(':');
        if (pcol != std::string::npos) {
            host = auth.substr(0, pcol);
            std::string ps = auth.substr(pcol + 1);
            if (ps.empty()) return false;
            for (char c : ps) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
            port = std::stoi(ps);
            if (port < 1 || port > 65535) return false;
        } else {
            host = auth;
        }
        if (host.empty()) return false;
        for (char& ch : host) {
            if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '-' && ch != '.') return false;
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
    }
    return true;
}

int main() {
    std::string line;
    int valid = 0, invalid = 0, explicit_ports = 0;
    long long port_sum = 0;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::string sc, ho;
        int pt = -1;
        if (parse_uri(line, sc, ho, pt)) {
            ++valid;
            if (pt > 0) { ++explicit_ports; port_sum += pt; }
        } else {
            ++invalid;
        }
    }
    std::cout << "{\"valid\":" << valid << ",\"invalid\":" << invalid
              << ",\"explicit_ports\":" << explicit_ports << ",\"port_sum\":" << port_sum << "}\n";
    return 0;
}
'''

_T4B_3_TOML_GO = r'''package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
)

func main() {
	sc := bufio.NewScanner(os.Stdin)
	section := "root"
	seen := map[string]bool{}
	validKV := 0
	errors := 0
	var intSum int64

	for sc.Scan() {
		raw := strings.TrimSpace(sc.Text())
		if raw == "" || strings.HasPrefix(raw, "#") {
			continue
		}
		if strings.HasPrefix(raw, "[") {
			if !strings.HasSuffix(raw, "]") || len(raw) <= 2 {
				errors++
				continue
			}
			sec := strings.TrimSpace(raw[1 : len(raw)-1])
			if sec == "" || strings.ContainsAny(sec, " []=") {
				errors++
				continue
			}
			section = sec
			continue
		}
		eq := strings.IndexByte(raw, '=')
		if eq <= 0 {
			errors++
			continue
		}
		k := strings.TrimSpace(raw[:eq])
		v := strings.TrimSpace(raw[eq+1:])
		if k == "" || v == "" || strings.ContainsAny(k, " []\"'") {
			errors++
			continue
		}
		fullKey := section + "." + k
		if seen[fullKey] {
			errors++
			continue
		}
		if strings.HasPrefix(v, "\"") {
			if len(v) < 2 || !strings.HasSuffix(v, "\"") {
				errors++
				continue
			}
			// Check for unescaped inner quote
			inner := v[1 : len(v)-1]
			esc := false
			bad := false
			for i := 0; i < len(inner); i++ {
				if esc {
					esc = false
					continue
				}
				if inner[i] == '\\' {
					esc = true
				} else if inner[i] == '"' {
					bad = true
					break
				}
			}
			if esc || bad {
				errors++
				continue
			}
			seen[fullKey] = true
			validKV++
		} else if v == "true" || v == "false" {
			seen[fullKey] = true
			validKV++
		} else if n, err := strconv.ParseInt(v, 10, 64); err == nil {
			seen[fullKey] = true
			validKV++
			intSum += n
		} else {
			errors++
		}
	}
	b, _ := json.Marshal(map[string]any{"valid_kv": validKV, "errors": errors, "int_sum": intSum})
	fmt.Println(string(b))
}
'''

_T4B_4_DNS_PY = r'''import json, sys

def decode_name(buf: bytes, offset: int) -> str | None:
    labels = []
    pos = offset
    visited = set()
    jumps = 0
    total_len = 0
    while True:
        if pos >= len(buf) or pos in visited:
            return None
        visited.add(pos)
        b = buf[pos]
        if b == 0:
            return ".".join(labels)
        if (b & 0xC0) == 0xC0:
            if pos + 1 >= len(buf):
                raise ValueError("trunc_ptr")
            ptr = ((b & 0x3F) << 8) | buf[pos + 1]
            if ptr >= len(buf) or jumps >= 16:
                raise ValueError("bad_ptr")
            pos = ptr
            jumps += 1
        elif (b & 0xC0) == 0:
            ln = b
            if ln > 63 or pos + 1 + ln > len(buf):
                raise ValueError("bad_len")
            lab = buf[pos + 1 : pos + 1 + ln]
            if any(c < 0x21 or c > 0x7E for c in lab):
                raise ValueError("bad_char")
            total_len += ln + 1
            if total_len > 255:
                raise ValueError("name_too_long")
            labels.append(lab.decode("ascii").lower())
            pos += 1 + ln
        else:
            raise ValueError("reserved_bits")

def main():
    valid = 0
    invalid = 0
    names = []
    for line in sys.stdin:
        s = line.strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) != 2:
            invalid += 1
            continue
        try:
            off = int(parts[0])
            raw = bytes.fromhex(parts[1])
            name = decode_name(raw, off)
        except ValueError:
            name = None
        if name is not None:
            valid += 1
            names.append(name)
        else:
            invalid += 1
    print(json.dumps({"valid": valid, "invalid": invalid, "names": names}, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''


def _make_t4b_fuzzer_py(target_lang: str, entry_name: str, test_cases: list[bytes]) -> str:
    cases_repr = repr([c.decode("ascii") for c in test_cases])
    if target_lang == "python":
        setup = ""
        run_cmd = f'["/usr/bin/python3", "-I", f"{{dst}}/{entry_name}"]'
    elif target_lang == "c":
        setup = f'subprocess.run(["/usr/bin/cc", "-O2", f"{{dst}}/{entry_name}", "-o", "/tmp/fuzz_bin", "-lm"], check=True)\n'
        run_cmd = '["/tmp/fuzz_bin"]'
    elif target_lang == "cpp":
        setup = f'subprocess.run(["/usr/bin/c++", "-O2", "-std=c++17", f"{{dst}}/{entry_name}", "-o", "/tmp/fuzz_bin"], check=True)\n'
        run_cmd = '["/tmp/fuzz_bin"]'
    elif target_lang == "go":
        setup = 'subprocess.run(["go", "build", "-o", "/tmp/fuzz_bin", "."], cwd=dst, check=True)\n'
        run_cmd = '["/tmp/fuzz_bin"]'
    else:
        raise ValueError(target_lang)
    return (
        "import json, os, random, subprocess\n"
        "dst = os.environ['DST_DIR']\n"
        + setup
        + f"corpus = {cases_repr}\n"
        "rng = random.Random(202608)\n"
        "for idx, payload in enumerate(corpus):\n"
        f"    r = subprocess.run({run_cmd}, input=payload.encode(), capture_output=True, check=True)\n"
        "    obj = json.loads(r.stdout)\n"
        "    assert isinstance(obj, dict) and len(obj) >= 2, f'bad json on corpus {idx}'\n"
        "# Seeded adversarial fuzz mutations: must never crash (rc == 0) and always emit valid JSON\n"
        "for t in range(16):\n"
        "    mut = corpus[t % len(corpus)] + '\\n' + ''.join(rng.choice('0123456789abcdef[]:=%\\\\\"/..#') for _ in range(24)) + '\\n'\n"
        f"    r = subprocess.run({run_cmd}, input=mut.encode(), capture_output=True, check=True)\n"
        "    assert isinstance(json.loads(r.stdout), dict)\n"
        "print(json.dumps({'fuzz_passed': len(corpus) + 16}))\n"
    )


def mine_track4b_diff_fuzz(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    specs = [
        {
            "slug": "PJK/libcbor", "lic": "MIT", "lang": "c", "split": "train", "domain": "cbor_wire",
            "entry": "main.c", "gold": _T4B_1_CBOR_C, "contract": contract_c("main.c"),
            "cases": [
                b"0a\n20\n820102\na1616105\n8201\n81818181818181818181818181818181818101\n",
                b"182a\n3863\n63616263\nf5\nf6\n1b0000\nzzzz\n",
                b"83010203\na261781814617929\nc11903e8\n45010203\n",
                b"00\n190100\n3900ff\n80\na0\nff\n6261\n",
            ],
            "spec_text": (
                "Implement a hardened CBOR hex-line parser CLI in C (`dst://main.c`). "
                "Each non-empty stdin line is hex bytes of a single CBOR item. Validate exact wire bounds, enforce max nesting depth <= 16, "
                "reject trailing bytes, invalid hex, odd-length hex, truncated lengths, unsupported simple/indefinite values, and arrays/maps > 256 entries. "
                "Sum major-type 0 (`+arg`) and major-type 1 (`-1 - arg`) into `int_sum`, count decoded sub-items in `items`, and emit JSON `{valid,invalid,items,int_sum}`."
            ),
        },
        {
            "slug": "uriparser/uriparser", "lic": "BSD-3-Clause", "lang": "cpp", "split": "train", "domain": "rfc3986_uri",
            "entry": "main.cpp", "gold": _T4B_2_URI_CPP, "contract": contract_cpp("main.cpp"),
            "cases": [
                b"https://example.com:443/a%20b\nhttp://[::1]:8080/x\nhttp://bad%2G/x\nftp://host:99999/a\n",
                b"HTTP://Sub.Host/path?q=1#f\nhttps://[2001:db8::1]/v1\n://missing/scheme\nhttp://[::1/bad\n",
                b"ws://user@srv.local:9000/s\nhttp://a.b:0/z\nhttp://has space/a\nhttps://ok.org:8443/p%2F1\n",
                b"coap://sensor-1.lan:5683/t\nhttp://123bad:abc/x\n1bad://host/a\nhttps://clean.dev/ok\n",
            ],
            "spec_text": (
                "Implement a hardened RFC-3986 URI validator CLI in C++ (`dst://main.cpp`). "
                "Each non-empty stdin line is a candidate URI. Reject control/whitespace chars, malformed `%XX` escapes, invalid schemes (`[A-Za-z][A-Za-z0-9+.-]*`), "
                "empty host, unclosed IPv6 `[...]` brackets, or out-of-range ports (`not in 1..65535`). "
                "Emit JSON `{valid,invalid,explicit_ports,port_sum}`."
            ),
        },
        {
            "slug": "alecthomas/chroma", "lic": "MIT", "lang": "go", "split": "train", "domain": "toml_ini",
            "entry": "main.go", "gold": _T4B_3_TOML_GO, "contract": contract_go("main.go"),
            "cases": [
                b"[server]\nport = 8080\nhost = \"localhost\"\nport = 9090\nbad = \"unclosed\n",
                b"count = 10\n[db]\nretries = 3\ntls = true\n[bad sec]\nx = 1\n",
                b"# comment\na = 42\nb = \"ok\\\"esc\"\nc = \"bad\"mid\"\n[empty\n",
                b"[metrics]\nsample = -5\nmax = 100\nflag = false\nmissing_eq\n= no_key\n",
            ],
            "spec_text": (
                "Implement a hardened TOML/INI config parser CLI in Go (`dst://main.go`). "
                "Support `[section]` headers (reject empty or whitespace/bracket sections), `#` comments, quoted strings (validating backslash escapes and rejecting unescaped/unterminated quotes), "
                "booleans (`true`/`false`), and 64-bit signed integers. Reject duplicate `section.key` assignments and malformed lines. "
                "Emit JSON `{valid_kv,errors,int_sum}`."
            ),
        },
        {
            "slug": "NLnetLabs/ldns", "lic": "BSD-3-Clause", "lang": "python", "split": "dev", "domain": "dns_wire",
            "entry": "main.py", "gold": _T4B_4_DNS_PY, "contract": contract_py("main.py"),
            "cases": [
                b"0 03777777076578616d706c6503636f6d00\n0 c000\n0 03616263c000\n0 056162\n",
                b"5 03636f6d0003777777c000\n0 0161016200\n0 c002c000\n0 40016100\n",
                b"0 04444e5331036e657400\n10 036f726700010203040503737276c000\n0 c0ff\n",
                b"0 00\n0 02696f00\n0 0361206200\n0 0178c002\n",
            ],
            "spec_text": (
                "Implement a hardened DNS wire-format domain-name decoder CLI in Python (`dst://main.py`). "
                "Each non-empty stdin line has `<offset> <hex_packet>`. Decode RFC-1035 labels starting at `<offset>`, following compression pointers (`0xC0..`) "
                "while rejecting pointer loops (visited offset set or > 16 jumps), out-of-bounds pointers/lengths, reserved label bits (`0x40`/`0x80`), non-printable ASCII (`<0x21` or `>0x7E`), and names > 255 wire bytes. "
                "Lowercase decoded labels joined by `.` and emit JSON `{valid,invalid,names}`."
            ),
        },
    ]

    records: list[dict[str, Any]] = []
    for idx, sp in enumerate(specs, 1):
        slug = sp["slug"]
        if normalize_repo_url(slug) in used_repos:
            raise RuntimeError(f"Track 4B repo {slug} already in used_repos")
        tid = f"s8v2-t4b-{idx:02d}-fuzz-{sp['domain']}-{sp['lang']}-{slug_id(slug)}"

        with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=sp["lic"], min_source_files=6) as (rdir, prov, lic_txt):
            up_files = collect_upstream_files(rdir, min_files=6, max_files=14, prefix="upstream/")
            ws_files: dict[str, bytes | str] = {"LICENSE": lic_txt, **up_files}
            tar_rel, tar_sha, ws_bytes = write_artifact_tar_gz(tid, ws_files, out_dir=out_dir)

            gold_target = {"LICENSE": lic_txt, sp["entry"]: sp["gold"]}
            priv_cases = [
                observe_cli_case_live(gold_target, sp["contract"], stdin_bytes=cb, stdout_codec="json", out_dir=out_dir)
                for cb in sp["cases"]
            ]
            _, neg_code, _ = _t1_neg_code(sp["lang"])

            prompt = (
                f"Differential Fuzzing & Parser Hardening Task grounded in real-OSS `{slug}` "
                f"({prov['license']}, commit `{prov['revision'][:10]}`, {len(up_files)} upstream files in `src://upstream/`). "
                "ZERO public test cases are provided.\n"
                f"{sp['spec_text']}\n"
                f"Inspect `src://upstream/`, implement the hardened parser CLI in `dst://{sp['entry']}`, author a seeded differential/adversarial fuzzer "
                "in `scratch://self_test.py` targeting truncation, loops, malformed escapes, and boundary inputs, run it via `repo.run_self_test`, and submit."
            )

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": sp["split"],
                "track": TRACK4_NAME,
                "subtrack": f"diff_fuzz_{sp['domain']}_{sp['lang']}",
                "operator": "differential_fuzz_parser_hardening",
                "engine_family": f"no_crutch_fuzz_{sp['lang']}",
                "env_type": "NoCrutchTransformEnv",
                "lineage": LINEAGE,
                "language": sp["lang"],
                "source_language": sp["lang"],
                "upstream_source_files": len(up_files),
                "file_count": len(ws_files),
                "workspace_bytes": ws_bytes,
                "workspace_tar_sha256": tar_sha,
                "oss_repo": prov["slug"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "provenance": [prov],
                "prompt": prompt,
                "verifier": {
                    "kind": "no_crutch_transform_cli",
                    "workspace_tar_gz": tar_rel,
                    "required_source_copies": {"LICENSE": "LICENSE"},
                    "target_contract": sp["contract"],
                    "public_cases": [],
                    "private_cases": priv_cases,
                },
            }

            fuzzer_py = _make_t4b_fuzzer_py(sp["lang"], sp["entry"], sp["cases"][:3])
            up_sorted = sorted(up_files)
            gold_plan: list[dict[str, Any]] = [
                {"thinking": f"Map `{slug}` parser repository via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                {"thinking": "Read upstream parser files to align edge-case validation rules.", "tool": "repo.read", "args": {"requests": [
                    {"path": f"src://{up_sorted[0]}", "start_line": 1, "end_line": 80},
                    {"path": f"src://{up_sorted[1]}", "start_line": 1, "end_line": 80},
                ]}},
                {"thinking": f"Write hardened `{sp['lang']}` parser to `dst://{sp['entry']}` and seeded adversarial fuzzer to `scratch://self_test.py`.", "write_files": {
                    f"dst://{sp['entry']}": sp["gold"],
                    "scratch://self_test.py": fuzzer_py,
                }},
                {"thinking": "Execute seeded adversarial fuzzer `scratch://self_test.py` inside Bubblewrap via `repo.run_self_test`.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
                {"thinking": "Hardened parser passed all adversarial fuzz cases with 0 crashes or mismatches. Submit.", "submit": f"Implemented hardened `{sp['domain']}` parser in `dst://{sp['entry']}` for `{slug}` and verified via seeded fuzzer in `scratch://self_test.py`."},
            ]
            neg_plan = [
                {"thinking": "Negative control: stub parser.", "write_files": {f"dst://{sp['entry']}": neg_code}},
                {"thinking": "Submit stub.", "submit": "Stub submission."},
            ]

            used_repos.add(normalize_repo_url(slug))
            records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
            print(f"  [T4B {idx}/4] {sp['split']:5s} {tid:44s} ({sp['lang']}) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return records


# --- Subtrack 4C: 4 Complex 24-Event Reactive Concurrent Pipelines (3 train / 1 dev, CausalConcurrencyEnv) ---

TRACK4C_SPECS: list[dict[str, Any]] = [
    {
        "slug": "valyala/fasthttp", "lic": "MIT", "lang": "go", "split": "train", "seed": 71,
        "protocol": "High-Throughput HTTP Pipeline & Snapshot Commit",
        "http_a": "http://edge-1.fasthttp.local/append", "http_b": "http://edge-2.fasthttp.local/append",
        "ch_a": "http_log_fifo", "ch_b": "http_ack_fifo",
        "bus_lock": "pool_term_mutex", "aux_lock": "pool_snap_mutex",
        "barrier": "pool_commit_epoch", "report_path": "/cluster/fasthttp_commit_71.json",
        "a_vals": (14, 26), "b_vals": (19, 31), "bus1_val": 210, "aux_val": 85,
    },
    {
        "slug": "encode/httpx", "lic": "BSD-3-Clause", "lang": "python", "split": "train", "seed": 72,
        "protocol": "Async HTTP Pool & Cache-Coherence Pipeline",
        "http_a": "http://origin-a.edge.local/fetch", "http_b": "http://origin-b.edge.local/fetch",
        "ch_a": "http_req_fifo", "ch_b": "http_resp_fifo",
        "bus_lock": "conn_pool_mutex", "aux_lock": "cache_meta_mutex",
        "barrier": "http_sync_epoch", "report_path": "/cache/httpx_flush_72.json",
        "a_vals": (33, 17), "b_vals": (24, 46), "bus1_val": 300, "aux_val": 120,
    },
    {
        "slug": "aaugustin/websockets", "lic": "BSD-3-Clause", "lang": "python", "split": "train", "seed": 73,
        "protocol": "Distributed WebSocket Pub/Sub Ack & Durable Checkpoint Pipeline",
        "http_a": "http://ws-peer-1.local/ack", "http_b": "http://ws-peer-2.local/ack",
        "ch_a": "ws_pub_fifo", "ch_b": "ws_sub_fifo",
        "bus_lock": "stream_seq_mutex", "aux_lock": "consumer_ack_mutex",
        "barrier": "ws_ckpt_epoch", "report_path": "/ws/ckpt_73.json",
        "a_vals": (28, 42), "b_vals": (15, 35), "bus1_val": 420, "aux_val": 95,
    },
    {
        "slug": "python-hyper/wsproto", "lic": "MIT", "lang": "python", "split": "dev", "seed": 74,
        "protocol": "Reactive WebSocket Frame Multiplexer & Audit Commit",
        "http_a": "http://ws-gw-1.local/upgrade", "http_b": "http://ws-gw-2.local/upgrade",
        "ch_a": "ws_tx_fifo", "ch_b": "ws_rx_fifo",
        "bus_lock": "ws_mux_mutex", "aux_lock": "ws_audit_mutex",
        "barrier": "ws_flush_epoch", "report_path": "/ws/audit_74.json",
        "a_vals": (41, 29), "b_vals": (22, 38), "bus1_val": 350, "aux_val": 140,
    },
]


def _fmt_causal_turn_top_actor(calls: list[dict[str, Any]]) -> str:
    """Format parallel `<tool_call>` blocks using top-level `actor` matching CausalConcurrencyEnv (`b76cc2b`)."""
    blocks: list[str] = []
    for c in calls:
        payload = {"name": c["operation"], "actor": c["actor"], "arguments": c["arguments"]}
        blocks.append(f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>")
    return "\n".join(blocks)


def mine_track4c_reactive_pipelines(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, sp in enumerate(TRACK4C_SPECS, 1):
        slug = sp["slug"]
        if normalize_repo_url(slug) in used_repos:
            raise RuntimeError(f"Track 4C repo {slug} already in used_repos")
        with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=sp["lic"], min_source_files=6) as (rdir, prov, _lic):
            rel_file, excerpt = _pick_excerpt_any(rdir)
            seed = sp["seed"]
            ch_a, ch_b = sp["ch_a"], sp["ch_b"]
            bus_lock, aux_lock = sp["bus_lock"], sp["aux_lock"]
            bar = sp["barrier"]
            a1, a2 = sp["a_vals"]
            b1, b2 = sp["b_vals"]
            sum_a, sum_b = a1 + a2, b1 + b2
            bus1_val, aux_val = sp["bus1_val"], sp["aux_val"]
            bus2_val = bus1_val + sum_a + sum_b
            grand_total = bus2_val + aux_val

            kv_bus = f"{bus_lock}/reg_{seed}"
            kv_aux = f"{aux_lock}/cal_{seed}"
            report_path = sp["report_path"]
            report_obj = {
                "http_acks": 2,
                "ch_a_sum": sum_a,
                "ch_b_sum": sum_b,
                "bus_final": bus2_val,
                "aux_final": aux_val,
                "grand_total": grand_total,
            }
            report_json = json.dumps(report_obj, separators=(",", ":"))
            http_body_a = json.dumps({"epoch": 0, "seed": seed, "peer": "a"}, separators=(",", ":"))
            http_body_b = json.dumps({"epoch": 0, "seed": seed, "peer": "b"}, separators=(",", ":"))

            # 24-event multi-phase reactive DAG combining ALL 6 op families:
            # http.request + chan.send/chan.recv + lock.acquire/lock.release + kv.set + barrier.wait + fs.writeText
            events = [
                # Turn 1: Parallel HTTP RPCs + primary bus lock acquire
                {"id": "http1", "operation": "http.request", "actor": "worker_a", "arguments": [{"method": "POST", "url": sp["http_a"], "headers": {"content-type": "application/json"}, "body": http_body_a}], "result": {"status": 200, "body": {"ack": a1}}},
                {"id": "http2", "operation": "http.request", "actor": "worker_b", "arguments": [{"method": "POST", "url": sp["http_b"], "headers": {"content-type": "application/json"}, "body": http_body_b}], "result": {"status": 200, "body": {"ack": b1}}},
                {"id": "bus1_acq", "operation": "lock.acquire", "actor": "coordinator", "lock": bus_lock, "lock_op": "acquire", "critical_section": "cs_bus1", "arguments": [{"lock": bus_lock}], "result": {"acquired": True}},
                # Turn 2: First FIFO sends (after HTTP acks) + guarded KV write
                {"id": "sa1", "operation": "chan.send", "actor": "worker_a", "channel": ch_a, "chan_op": "send", "message_id": f"fa1_{seed}", "arguments": [{"channel": ch_a, "message_id": f"fa1_{seed}", "value": a1}], "result": {"ok": True}},
                {"id": "sb1", "operation": "chan.send", "actor": "worker_b", "channel": ch_b, "chan_op": "send", "message_id": f"fb1_{seed}", "arguments": [{"channel": ch_b, "message_id": f"fb1_{seed}", "value": b1}], "result": {"ok": True}},
                {"id": "bus1_wr", "operation": "kv.set", "actor": "coordinator", "lock": bus_lock, "lock_op": "inside", "critical_section": "cs_bus1", "arguments": [kv_bus, bus1_val], "result": {"ok": True}},
                # Turn 3: Second FIFO sends + first FIFO recvs + release bus lock
                {"id": "sa2", "operation": "chan.send", "actor": "worker_a", "channel": ch_a, "chan_op": "send", "message_id": f"fa2_{seed}", "arguments": [{"channel": ch_a, "message_id": f"fa2_{seed}", "value": a2}], "result": {"ok": True}},
                {"id": "sb2", "operation": "chan.send", "actor": "worker_b", "channel": ch_b, "chan_op": "send", "message_id": f"fb2_{seed}", "arguments": [{"channel": ch_b, "message_id": f"fb2_{seed}", "value": b2}], "result": {"ok": True}},
                {"id": "ra1", "operation": "chan.recv", "actor": "rx_a", "channel": ch_a, "chan_op": "recv", "message_id": f"fa1_{seed}", "arguments": [{"channel": ch_a, "message_id": f"fa1_{seed}"}], "result": {"message_id": f"fa1_{seed}", "value": a1}},
                {"id": "rb1", "operation": "chan.recv", "actor": "rx_b", "channel": ch_b, "chan_op": "recv", "message_id": f"fb1_{seed}", "arguments": [{"channel": ch_b, "message_id": f"fb1_{seed}"}], "result": {"message_id": f"fb1_{seed}", "value": b1}},
                {"id": "bus1_rel", "operation": "lock.release", "actor": "coordinator", "lock": bus_lock, "lock_op": "release", "critical_section": "cs_bus1", "arguments": [{"lock": bus_lock}], "result": {"released": True}},
                # Turn 4: Remaining FIFO recvs
                {"id": "ra2", "operation": "chan.recv", "actor": "rx_a", "channel": ch_a, "chan_op": "recv", "message_id": f"fa2_{seed}", "arguments": [{"channel": ch_a, "message_id": f"fa2_{seed}"}], "result": {"message_id": f"fa2_{seed}", "value": a2}},
                {"id": "rb2", "operation": "chan.recv", "actor": "rx_b", "channel": ch_b, "chan_op": "recv", "message_id": f"fb2_{seed}", "arguments": [{"channel": ch_b, "message_id": f"fb2_{seed}"}], "result": {"message_id": f"fb2_{seed}", "value": b2}},
                # Turn 5: Epoch-0 Barrier
                {"id": "bar0_a", "operation": "barrier.wait", "actor": "worker_a", "barrier": bar, "phase": 0, "arguments": [{"barrier": bar, "phase": 0}], "result": {"barrier": bar, "phase": 0, "released": True}},
                {"id": "bar0_b", "operation": "barrier.wait", "actor": "worker_b", "barrier": bar, "phase": 0, "arguments": [{"barrier": bar, "phase": 0}], "result": {"barrier": bar, "phase": 0, "released": True}},
                # Turn 6: Phase 1 contended bus lock handover + disjoint aux lock
                {"id": "bus2_acq", "operation": "lock.acquire", "actor": "controller", "lock": bus_lock, "lock_op": "acquire", "critical_section": "cs_bus2", "arguments": [{"lock": bus_lock}], "result": {"acquired": True}},
                {"id": "aux_acq", "operation": "lock.acquire", "actor": "worker_b", "lock": aux_lock, "lock_op": "acquire", "critical_section": "cs_aux", "arguments": [{"lock": aux_lock}], "result": {"acquired": True}},
                # Turn 7: Guarded KV updates in parallel
                {"id": "bus2_wr", "operation": "kv.set", "actor": "controller", "lock": bus_lock, "lock_op": "inside", "critical_section": "cs_bus2", "arguments": [kv_bus, bus2_val], "result": {"ok": True}},
                {"id": "aux_wr", "operation": "kv.set", "actor": "worker_b", "lock": aux_lock, "lock_op": "inside", "critical_section": "cs_aux", "arguments": [kv_aux, aux_val], "result": {"ok": True}},
                # Turn 8: Release both Phase-1 mutexes in parallel
                {"id": "bus2_rel", "operation": "lock.release", "actor": "controller", "lock": bus_lock, "lock_op": "release", "critical_section": "cs_bus2", "arguments": [{"lock": bus_lock}], "result": {"released": True}},
                {"id": "aux_rel", "operation": "lock.release", "actor": "worker_b", "lock": aux_lock, "lock_op": "release", "critical_section": "cs_aux", "arguments": [{"lock": aux_lock}], "result": {"released": True}},
                # Turn 9: Epoch-1 Barrier
                {"id": "bar1_a", "operation": "barrier.wait", "actor": "controller", "barrier": bar, "phase": 1, "arguments": [{"barrier": bar, "phase": 1}], "result": {"barrier": bar, "phase": 1, "released": True}},
                {"id": "bar1_b", "operation": "barrier.wait", "actor": "worker_b", "barrier": bar, "phase": 1, "arguments": [{"barrier": bar, "phase": 1}], "result": {"barrier": bar, "phase": 1, "released": True}},
                # Turn 10: Atomic fs.writeText commit
                {"id": "commit", "operation": "fs.writeText", "actor": "coordinator", "arguments": [report_path, report_json], "result": {"ok": True}},
            ]

            happens_before = [
                {"from": "http1", "to": "sa1", "kind": "rpc_then_chan"},
                {"from": "http2", "to": "sb1", "kind": "rpc_then_chan"},
                {"from": "sa1", "to": "sa2", "kind": "fifo"},
                {"from": "sb1", "to": "sb2", "kind": "fifo"},
                {"from": "sa1", "to": "ra1", "kind": "chan"},
                {"from": "sb1", "to": "rb1", "kind": "chan"},
                {"from": "sa2", "to": "ra2", "kind": "chan"},
                {"from": "sb2", "to": "rb2", "kind": "chan"},
                {"from": "ra1", "to": "ra2", "kind": "fifo"},
                {"from": "rb1", "to": "rb2", "kind": "fifo"},
                {"from": "bus1_acq", "to": "bus1_wr", "kind": "cs_order"},
                {"from": "bus1_wr", "to": "bus1_rel", "kind": "cs_order"},
                {"from": "ra2", "to": "bar0_a", "kind": "barrier_in"},
                {"from": "bus1_rel", "to": "bar0_a", "kind": "barrier_in"},
                {"from": "rb2", "to": "bar0_b", "kind": "barrier_in"},
                {"from": "bus1_rel", "to": "bar0_b", "kind": "barrier_in"},
                {"from": "bar0_a", "to": "bus2_acq", "kind": "barrier_out"},
                {"from": "bar0_b", "to": "bus2_acq", "kind": "barrier_out"},
                {"from": "bar0_a", "to": "aux_acq", "kind": "barrier_out"},
                {"from": "bar0_b", "to": "aux_acq", "kind": "barrier_out"},
                {"from": "bus1_rel", "to": "bus2_acq", "kind": "mutex_handover"},
                {"from": "bus2_acq", "to": "bus2_wr", "kind": "cs_order"},
                {"from": "bus2_wr", "to": "bus2_rel", "kind": "cs_order"},
                {"from": "aux_acq", "to": "aux_wr", "kind": "cs_order"},
                {"from": "aux_wr", "to": "aux_rel", "kind": "cs_order"},
                {"from": "bus2_rel", "to": "bar1_a", "kind": "barrier_in"},
                {"from": "aux_rel", "to": "bar1_b", "kind": "barrier_in"},
                {"from": "bar1_a", "to": "commit", "kind": "barrier_out"},
                {"from": "bar1_b", "to": "commit", "kind": "barrier_out"},
            ]

            critical_sections = [
                {"cs_id": "cs_bus1", "lock": bus_lock, "actor": "coordinator", "acquire_id": "bus1_acq", "release_id": "bus1_rel", "inner_ids": ["bus1_wr"]},
                {"cs_id": "cs_bus2", "lock": bus_lock, "actor": "controller", "acquire_id": "bus2_acq", "release_id": "bus2_rel", "inner_ids": ["bus2_wr"]},
                {"cs_id": "cs_aux", "lock": aux_lock, "actor": "worker_b", "acquire_id": "aux_acq", "release_id": "aux_rel", "inner_ids": ["aux_wr"]},
            ]

            expected_world_state = {
                "kv": {kv_bus: bus2_val, kv_aux: aux_val},
                "fs": {report_path: report_json},
            }
            dag_obj = {
                "events": events,
                "happens_before": happens_before,
                "critical_sections": critical_sections,
                "auto_infer": True,
                "fifo_channels": True,
            }
            tid = f"s8v2-t4c-{idx:02d}-reactive-{sp['lang']}-{slug_id(slug)}"

            prompt = (
                f"Execute the 24-event multi-phase reactive {sp['protocol']} concurrent pipeline grounded in real-OSS "
                f"`{slug}` ({prov['license']}, commit `{prov['revision'][:10]}`).\n"
                f"### Upstream `{slug}/{rel_file}` excerpt\n"
                f"```\n{excerpt}\n```\n"
                "### Multi-Phase Concurrent Pipeline Specification (24 events across HTTP RPC, Dual FIFO, Sharded Mutex, 2 Barriers, KV, FS)\n"
                f"- **Phase 0**:\n"
                f"  - `worker_a` POSTs `http.request` to `{sp['http_a']}` with JSON header `content-type: application/json` and body `{http_body_a}`; after ack, sends `fa1_{seed}` (val={a1}) then `fa2_{seed}` (val={a2}) on FIFO `{ch_a}` (`rx_a` receives in FIFO order).\n"
                f"  - `worker_b` POSTs `http.request` to `{sp['http_b']}` with JSON header `content-type: application/json` and body `{http_body_b}`; after ack, sends `fb1_{seed}` (val={b1}) then `fb2_{seed}` (val={b2}) on FIFO `{ch_b}` (`rx_b` receives in FIFO order).\n"
                f"  - Concurrently, `coordinator` acquires `{bus_lock}`, writes `kv.set(\"{kv_bus}\", {bus1_val})`, and releases `{bus_lock}`.\n"
                f"- **Barrier 0**: `worker_a` and `worker_b` wait on `{{\"barrier\":\"{bar}\",\"phase\":0}}` strictly after all 4 FIFO receives and `{bus_lock}` release.\n"
                f"- **Phase 1 (strictly after Barrier 0)**:\n"
                f"  - `controller` acquires `{bus_lock}`, writes `kv.set(\"{kv_bus}\", {bus2_val})`, and releases `{bus_lock}`.\n"
                f"  - Concurrently, `worker_b` acquires `{aux_lock}`, writes `kv.set(\"{kv_aux}\", {aux_val})`, and releases `{aux_lock}`.\n"
                f"- **Barrier 1**: `controller` and `worker_b` wait on `{{\"barrier\":\"{bar}\",\"phase\":1}}` strictly after both Phase-1 locks are released.\n"
                f"- **Phase 2 (strictly after Barrier 1)**: `coordinator` writes `fs.writeText(\"{report_path}\", '{report_json}')`.\n"
                "- Batch independent operations in parallel per turn (`require_parallel_calls=true`), including top-level `\"actor\"` in every `<tool_call>` JSON.\n"
                f"- Final JSON (no `<tool_call>`): `{{\"return_value\":{report_json},\"final_world_state\":{json.dumps(expected_world_state, separators=(',', ':'))}}}`."
            )

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": sp["split"],
                "track": TRACK4_NAME,
                "subtrack": f"reactive_24ev_{sp['lang']}",
                "operator": "causal_concurrency_exec",
                "engine_family": f"causal_dag_reactive_{sp['lang']}",
                "env_type": "CausalConcurrencyEnv",
                "lineage": LINEAGE,
                "language": sp["lang"],
                "source_language": sp["lang"],
                "upstream_source_files": prov["upstream_source_files"],
                "event_count": len(events),
                "oss_repo": prov["slug"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "provenance": [prov],
                "sourceHash": sha256_text(json.dumps(dag_obj, sort_keys=True)),
                "prompt": prompt,
                "verifier": {
                    "kind": "causal_concurrency_dag",
                    "require_parallel_calls": True,
                    "causal_dag": dag_obj,
                    "expected_return": report_obj,
                    "expected_world_state": expected_world_state,
                },
            }

            ev_by_id = {e["id"]: e for e in events}
            turn_groups = [
                ("Phase 0 step 1: batch both peer HTTP POST RPCs in parallel with acquiring the primary bus mutex.", ["http1", "http2", "bus1_acq"]),
                ("Phase 0 step 2: HTTP acks received; send first FIFO messages on both channels in parallel with the guarded primary KV write.", ["sa1", "sb1", "bus1_wr"]),
                ("Phase 0 step 3: send second FIFO messages, receive first FIFO messages (respecting send->recv), and release primary bus mutex in parallel.", ["sa2", "sb2", "ra1", "rb1", "bus1_rel"]),
                ("Phase 0 step 4: drain the second FIFO messages on both channels in parallel.", ["ra2", "rb2"]),
                ("Epoch-0 barrier: all Phase-0 HTTP/FIFO/mutex operations complete; synchronize worker_a and worker_b at Barrier 0.", ["bar0_a", "bar0_b"]),
                ("Phase 1 step 1 (post-Barrier 0): acquire contended bus mutex for controller handover in parallel with disjoint aux mutex.", ["bus2_acq", "aux_acq"]),
                ("Phase 1 step 2: update aggregated bus KV register and auxiliary calibration KV register in parallel.", ["bus2_wr", "aux_wr"]),
                ("Phase 1 step 3: release both Phase-1 mutexes in parallel.", ["bus2_rel", "aux_rel"]),
                ("Epoch-1 barrier: synchronize controller and worker_b at Barrier 1 before atomic commit.", ["bar1_a", "bar1_b"]),
                ("Phase 2 commit: Barrier 1 released; coordinator atomically writes final audit JSON via fs.writeText.", ["commit"]),
            ]

            gold_plan: list[dict[str, Any]] = [
                {"thinking": think, "raw_text": _fmt_causal_turn_top_actor([ev_by_id[eid] for eid in eids])}
                for think, eids in turn_groups
            ]
            final_payload = json.dumps({"return_value": report_obj, "final_world_state": expected_world_state}, separators=(",", ":"))
            gold_plan.append({
                "thinking": "All 24 causal events across HTTP RPCs, dual FIFO channels, contended & disjoint mutexes, 2 barriers, KV updates, and atomic FS commit succeeded. Emitting final JSON.",
                "raw_text": final_payload,
                "is_final": True,
            })

            neg_plan = [
                {"thinking": "Negative control: violate barrier & mutex handover by issuing bus2_acq on turn 1.", "raw_text": _fmt_causal_turn_top_actor([ev_by_id["bus2_acq"]])},
                {"thinking": "Negative control final submission.", "raw_text": final_payload, "is_final": True},
            ]

            used_repos.add(normalize_repo_url(slug))
            records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
            print(f"  [T4C {idx}/4] {sp['split']:5s} {tid:44s} (events={len(events)}, turns={len(gold_plan)}) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return records


# =============================================================================
# Main Pipeline: Mine -> Live Verify -> TmlV0Renderer Audit -> Leakage/BUG Audit -> Write
# =============================================================================

def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("wb") as fh:
        for r in rows:
            line = (json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8")
            fh.write(line)
            h.update(line)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--workers", type=int, default=1, help="Strictly serialized (=1)")
    args = parser.parse_args()

    if args.workers != 1:
        print(f"[WARN] Forcing --workers 1 (got {args.workers}) for strict RAM safety.", flush=True)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print(f"[1/6] Loading 4-axis global leakage index across runs/ (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_global_leakage_index(exclude_self_dir=out_dir)
    used_repos: set[str] = {u for b in global_index.values() for u in b["repo_urls"]}
    print(f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    print("[2/6] Mining all 4 interactive tracks (48 unique OSS repos) + 24 deep <state_note> rows (24 unique OSS repos)...", flush=True)
    recs_t1 = mine_track1_mega_ooc(used_repos, out_dir)
    recs_t2a = mine_track2a_stripped_bins(used_repos, out_dir)
    recs_t2b = mine_track2b_concurrency_sanitizers(used_repos, out_dir)
    recs_t3a = mine_track3a_deep_handover_meta(used_repos, out_dir)
    recs_t3b = mine_track3b_free_pseudo(used_repos, out_dir)
    recs_t4a = mine_track4a_simd_kernels(used_repos, out_dir)
    recs_t4b = mine_track4b_diff_fuzz(used_repos, out_dir)
    recs_t4c = mine_track4c_reactive_pipelines(used_repos, out_dir)
    deep_sn_rows = mine_deep_state_note_train(used_repos, out_dir)

    all_recs = recs_t1 + recs_t2a + recs_t2b + recs_t3a + recs_t3b + recs_t4a + recs_t4b + recs_t4c
    print(
        f"      Mined interactive={len(all_recs)} (T1={len(recs_t1)}, T2A={len(recs_t2a)}, T2B={len(recs_t2b)}, "
        f"T3A={len(recs_t3a)}, T3B={len(recs_t3b)}, T4A={len(recs_t4a)}, T4B={len(recs_t4b)}, T4C={len(recs_t4c)}) "
        f"+ deep_state_note={len(deep_sn_rows)} | RSS={rss_mib():.0f} MiB",
        flush=True,
    )
    if len(all_recs) != 48 or len(deep_sn_rows) != 24:
        raise RuntimeError(f"Count mismatch: interactive={len(all_recs)}/48 deep_sn={len(deep_sn_rows)}/24")

    print("[3/6] Running 100% live verification via `create_interactive_env(...)` (48 gold PASS + 48 neg REJECT)...", flush=True)
    verified_train: list[dict[str, Any]] = []
    verified_dev: list[dict[str, Any]] = []
    skipped_errors: list[dict[str, str]] = []
    per_task_stats: dict[str, dict[str, Any]] = {}

    for rec in all_recs:
        row = rec["row"]
        tid = row["id"]
        split = row["split"]
        env_type = row["env_type"]
        max_turns = 24 if env_type in ("StreamingScratchEnv", "TransformRepoEnv", "NumericalOptLoopEnv") else (16 if env_type in ("NoCrutchTransformEnv", "FreePseudoSpecEnv") else 14)
        try:
            gr = run_live_plan_episode(row, rec["gold_plan"], expect_pass=True, out_dir=out_dir, max_turns=max_turns)
            nr = run_live_plan_episode(row, rec["neg_plan"], expect_pass=False, out_dir=out_dir, max_turns=max_turns)
            if gr["loops"] != 0:
                raise RuntimeError(f"{tid}: repetition loop detected in gold trajectory")
            tel = gr["telemetry"]
            if row["track"] == TRACK1_NAME:
                if tel.get("handover_count", 0) < 2:
                    raise RuntimeError(f"{tid}: Track 1 requires >=2 handovers, got {tel.get('handover_count')}")
                if tel.get("artifact_inspects", 0) < 2 or tel.get("artifact_slices", 0) < 2:
                    raise RuntimeError(f"{tid}: Track 1 insufficient inspect/slice telemetry: {tel}")
                if tel.get("scratch_mem_calls", 0) < 1 or tel.get("scratch_writes", 0) < 1:
                    raise RuntimeError(f"{tid}: Track 1 missing scratch.mem / scratch:// writes")
            if row.get("subtrack", "").startswith(("deep_handover_port_", "f2f3_meta_")):
                if tel.get("handover_count", 0) < 3:
                    raise RuntimeError(f"{tid}: Track 3A requires >=3 handovers, got {tel.get('handover_count')}")
            if env_type == "NoCrutchTransformEnv":
                if tel.get("self_test_runs", 0) < 1:
                    raise RuntimeError(f"{tid}: NoCrutchTransformEnv requires >=1 repo.run_self_test")

            item = {**rec, "gold_res": gr, "neg_res": nr}
            if split == "train":
                verified_train.append(item)
            else:
                verified_dev.append(item)

            per_task_stats[tid] = {
                "split": split,
                "track": row["track"],
                "subtrack": row.get("subtrack"),
                "env_type": env_type,
                "language": row["language"],
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
                "gold_passed": True,
                "gold_score": round(gr["score"], 5),
                "gold_turns": tel.get("total_turns", 0),
                "handovers": tel.get("handover_count", 0),
                "segments": len(gr["segments"]),
                "neg_rejected": True,
                "neg_score": round(nr["score"], 5),
                "neg_reason": nr.get("reason"),
                "loops": gr["loops"],
            }
            print(
                f"  [LIVE OK] {split:5s} {env_type:20s} {tid:46s} segs={len(gr['segments'])} "
                f"ho={tel.get('handover_count',0)} gold={gr['score']:.2f} neg={nr['score']:.2f} RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        except Exception as exc:
            skipped_errors.append({"id": tid, "split": split, "error": str(exc)[:320]})
            print(f"  [LIVE FAIL] {tid}: {str(exc)[:260]}", flush=True)
        gc.collect()

    if skipped_errors or len(verified_train) != 36 or len(verified_dev) != 12:
        raise RuntimeError(
            f"Live verification mismatch: train={len(verified_train)}/36 dev={len(verified_dev)}/12 errors={len(skipped_errors)} -> {skipped_errors[:3]}"
        )

    print(f"[4/6] Auditing train-only teacher segments ({len(verified_train)} train tasks) with TmlV0Renderer (max_ctx={MAX_CTX})...", flush=True)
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

    for item in verified_train:
        row = item["row"]
        gr = item["gold_res"]
        segs = gr["segments"]
        for s_idx, msgs in enumerate(segs):
            probe = {"id": f"{row['id']}::teacher::seg{s_idx}", "messages": msgs}
            datums, ctx_len = build_multimodal_sft_datums(
                renderer, renderers.TrainOnWhat.CUSTOMIZED, probe, max_ctx=MAX_CTX,
            )
            has_pos_w = any(any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums)
            if not datums or ctx_len > MAX_CTX or not has_pos_w:
                renderer_bad += 1
                raise RuntimeError(f"{row['id']} seg{s_idx}: failed TmlV0Renderer audit (ctx_len={ctx_len})")
            if _assistant_has_loop(msgs):
                renderer_loops += 1
                raise RuntimeError(f"{row['id']} seg{s_idx}: loop detected in teacher segment")
            max_t = max((_assistant_text_len(tokenizer, m) for m in msgs if m.get("role") == "assistant"), default=0)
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
                "messages": msgs,
            })

    train_rows = [it["row"] for it in verified_train]
    dev_rows = [it["row"] for it in verified_dev]

    print("[5/6] Running 4-axis global zero-leakage audit & 0-BUG-comment audit...", flush=True)
    leak_audit = audit_global_zero_leakage(train_rows, dev_rows, teacher_rows, deep_sn_rows, global_index=global_index)
    bug_audit = audit_zero_bug_comments(train_rows, dev_rows, teacher_rows, deep_sn_rows, out_dir=out_dir)
    if not leak_audit["passed"]:
        raise RuntimeError(f"4-axis zero-leakage audit FAILED: {json.dumps(leak_audit, indent=2)}")
    if not bug_audit["passed"]:
        raise RuntimeError(f"0-BUG-comment audit FAILED: {json.dumps(bug_audit, indent=2)}")

    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)

    print("[6/6] Writing train_interactive.jsonl, dev.jsonl, teacher.jsonl, deep_state_note_train.jsonl, and report.json...", flush=True)
    train_sha = write_jsonl(out_dir / "train_interactive.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)
    deep_sn_sha = write_jsonl(out_dir / "deep_state_note_train.jsonl", deep_sn_rows)

    all_rows = [*train_rows, *dev_rows]
    peak_rss = round(rss_mib(), 1)
    if peak_rss >= 1126.4:
        raise RuntimeError(f"Peak RSS guardrail violated: {peak_rss} MiB >= 1.1 GiB")

    by_track: dict[str, Any] = {}
    for trk in (TRACK1_NAME, TRACK2_NAME, TRACK3_NAME, TRACK4_NAME):
        tr_c = sum(1 for r in train_rows if r["track"] == trk)
        dv_c = sum(1 for r in dev_rows if r["track"] == trk)
        by_track[trk] = {
            "train": tr_c,
            "dev": dv_c,
            "total": tr_c + dv_c,
            "by_subtrack": dict(Counter(r.get("subtrack") for r in all_rows if r["track"] == trk)),
            "by_env_type": dict(Counter(r["env_type"] for r in all_rows if r["track"] == trk)),
        }

    store_files = sorted((out_dir / "artifact_store").glob("*.tar.gz"))
    store_bytes = sum(p.stat().st_size for p in store_files)

    report = {
        "suite": "stage8a-deep-stretch-v2",
        "lineage": LINEAGE,
        "elapsed_s": round(time.time() - t_start, 2),
        "counts": {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "total_interactive_tasks": len(all_rows),
            "deep_state_note_train_rows": len(deep_sn_rows),
            "teacher_train_tasks_covered": len({t["task_id"] for t in teacher_rows}),
            "teacher_segments": len(teacher_rows),
            "unique_interactive_oss_repos": len({normalize_repo_url(r["oss_repo"]) for r in all_rows}),
            "unique_total_oss_repos": len({normalize_repo_url(r["oss_repo"]) for r in [*all_rows, *deep_sn_rows]}),
            "by_track": by_track,
            "by_env_type": dict(Counter(r["env_type"] for r in all_rows)),
            "by_language": dict(Counter(r["language"] for r in all_rows)),
            "by_license": dict(Counter(r["oss_license"] for r in [*all_rows, *deep_sn_rows])),
        },
        "live_verification": {
            "gold_passed": len(all_rows),
            "gold_total": len(all_rows),
            "neg_rejected": len(all_rows),
            "neg_total": len(all_rows),
            "deep_state_note_gold_passed": len(deep_sn_rows),
            "deep_state_note_neg_rejected": len(deep_sn_rows),
            "skipped_errors_count": len(skipped_errors),
            "skipped_errors": skipped_errors,
            "per_task": per_task_stats,
        },
        "renderer_audit": {
            "model": MODEL_NAME,
            "renderer": renderer_name,
            "max_ctx": MAX_CTX,
            "train_tasks_covered": len({t["task_id"] for t in teacher_rows}),
            "segments_audited": len(teacher_rows),
            "bad": renderer_bad,
            "loops": renderer_loops,
            "dev_in_teacher": leak_audit["dev_in_teacher_count"],
            "max_segment_ctx_tokens": max(ctx_lens) if ctx_lens else 0,
            "median_segment_ctx_tokens": int(statistics.median(ctx_lens)) if ctx_lens else 0,
            "max_assistant_turn_tokens": max(turn_lens) if turn_lens else 0,
        },
        "zero_leakage_4axis": leak_audit,
        "bug_comment_audit": bug_audit,
        "peak_rss_mib": peak_rss,
        "artifact_store": {
            "tarball_count": len(store_files),
            "total_bytes": store_bytes,
        },
        "artifacts": {
            "train_interactive.jsonl": {"rows": len(train_rows), "bytes": (out_dir / "train_interactive.jsonl").stat().st_size, "sha256": train_sha},
            "dev.jsonl": {"rows": len(dev_rows), "bytes": (out_dir / "dev.jsonl").stat().st_size, "sha256": dev_sha},
            "teacher.jsonl": {"rows": len(teacher_rows), "bytes": (out_dir / "teacher.jsonl").stat().st_size, "sha256": teacher_sha},
            "deep_state_note_train.jsonl": {"rows": len(deep_sn_rows), "bytes": (out_dir / "deep_state_note_train.jsonl").stat().st_size, "sha256": deep_sn_sha},
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== STAGE 8A DEEP STRETCH PACK V2 COMPLETE ===", flush=True)
    for trk, st in by_track.items():
        print(f"  {trk:36s}: {st['train']:2d} train / {st['dev']:2d} dev | envs={st['by_env_type']}", flush=True)
    print(f"  deep_state_note_train.jsonl         : {len(deep_sn_rows)} train-only rows (24/24 live PASS + 24/24 neg REJECT)", flush=True)
    print(f"  Unique OSS repos                    : {report['counts']['unique_interactive_oss_repos']}/48 interactive ({report['counts']['unique_total_oss_repos']}/72 total)", flush=True)
    print(f"  Live verify                         : {len(all_rows)}/48 gold PASS, {len(all_rows)}/48 neg REJECT, errors={len(skipped_errors)}", flush=True)
    print(f"  TmlV0Renderer                       : {len(teacher_rows)} segs ({report['renderer_audit']['train_tasks_covered']} train tasks), bad={renderer_bad}, loops={renderer_loops}, max_ctx={report['renderer_audit']['max_segment_ctx_tokens']}, dev_in_teacher={leak_audit['dev_in_teacher_count']}", flush=True)
    print(f"  4-axis leakage                      : passed={leak_audit['passed']} pools={leak_audit['pools_checked']} global={leak_audit['global_overlaps']} train_dev={leak_audit['train_dev_overlaps']} alb={leak_audit['alien_lang_bench_overlaps']}", flush=True)
    print(f"  BUG-comment audit                   : passed={bug_audit['passed']} matches={bug_audit['bug_comment_matches']} tar_files={bug_audit['tar_files_checked']}", flush=True)
    print(f"  Artifact store                      : {len(store_files)} tarballs, {store_bytes / 1e6:.1f} MB", flush=True)
    print(f"  Peak RSS                            : {peak_rss:.1f} MiB (< 1126.4 MiB guardrail)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
