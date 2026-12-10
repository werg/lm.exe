"""Shared helpers, guardrails, live verifier, and auditors for Stage 8A Wave 6.

Stage 8A Wave 6 — Extreme Scale, Multi-Threaded/SIMD Numerical & Deep Systems/Reactive Stretch
(`runs/stage8a-wave6-extreme-stretch/`, 32 brand-new real-OSS tasks: 24 train / 8 dev):
  - Track 1 (10 tasks: 7 train / 3 dev): Extreme Multi-File Multi-Threaded/SIMD C++/Rust/Go & Coupled Multi-Physics
  - Track 2 ( 8 tasks: 6 train / 2 dev): Multi-Module `lm.pseudo/1` Futamura F2/F3 Specializers (4) & Stripped `-O3 -flto` Multi-Binary Chains (4)
  - Track 3 ( 8 tasks: 6 train / 2 dev): Multi-Handover Mega-OOC Streaming (4) & Multi-Module Formal/RTL Chains (4)
  - Track 4 ( 6 tasks: 5 train / 1 dev): Deep 20-28 Event Multi-Actor Causal Concurrency DAGs (3) & 6-Phase Rare-Language `<state_note>` (3)
"""
from __future__ import annotations

import os

# HARD RESOURCE GUARDRAILS (strictly serialized, low thread & RSS footprint)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("CARGO_BUILD_JOBS", "1")
os.environ.setdefault("MAKEFLAGS", "-j1")
os.environ.setdefault("GOMAXPROCS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("GIT_TERMINAL_PROMPT", "0")
os.environ.setdefault("GIT_ASKPASS", "true")

import base64
from collections import defaultdict
from contextlib import contextmanager
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.likelihood_opsd_rl import detect_repetition_loop
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env
from tinker_multimodal.transform_cli import build_native as cli_build_native, observe as cli_observe
from tinker_multimodal.transform_script import prepare as script_prepare

OUT_DIR = REPO_ROOT / "runs" / "stage8a-wave6-extreme-stretch"
LINEAGE = "stage8a_wave6_extreme_stretch_v1"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 60000
MAX_RSS_MIB = 1536.0  # < 1.5 GiB guardrail

TRACK1_NAME = "stage8a_w6_mt_simd_multiphysics"
TRACK2_NAME = "stage8a_w6_futamura_stripped_chains"
TRACK3_NAME = "stage8a_w6_ooc_streaming_formal_rtl"
TRACK4_NAME = "stage8a_w6_deep_causal_state_note"

STRICT_PERMISSIVE_LICENSES = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Zlib",
    "BSL-1.0",
    "Unlicense",
    "MPL-2.0",
})

BUG_COMMENT_RE = re.compile(
    r"(?://\s*BUG:|#\s*BUG:|--\s*BUG:|;\s*BUG:|/\*\s*BUG\b|\bTODO\s*\(\s*bug\s*\)|\bFIXME\s*\(\s*bug\s*\)|\bINTENTIONAL_BUG\b)",
    re.IGNORECASE,
)

REPO_URL_FAST_RE = re.compile(
    r"(?:https?://)?((?:github\.com|gitlab\.com|codeberg\.org|sr\.ht)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
)

SOURCE_CODE_EXTS = frozenset({
    ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh",
    ".rs", ".go", ".py", ".js", ".mjs", ".cjs", ".ts", ".rb",
    ".lua", ".ml", ".mli", ".erl", ".hrl", ".hs", ".fs", ".fth",
    ".4th", ".scm", ".janet", ".wren", ".fnl", ".wat", ".zig",
    ".nim", ".ex", ".exs", ".v", ".sv", ".lean", ".dfy",
})

# ZERO ALGORITHMIC HINTS IN TRACK 1 NUMERICAL PROMPTS!
FORBIDDEN_HINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("simd_vector_hint", re.compile(r"\b(?:simd|avx2?|avx512|sse[234]?|fma|neon|intrinsics?|_mm256|_mm_)\b", re.I)),
    ("threading_hint", re.compile(r"\b(?:pthreads?|std::thread|openmp|rayon|goroutines?|worker\s+pool|thread\s+pool|multi-?thread(?:ed|ing)?)\b", re.I)),
    ("cache_tiling_hint", re.compile(r"\b(?:cache[\s-]*block(?:ed|ing)?|cache[\s-]*oblivious|loop\s+tiling|register\s+blocking|loop\s+unroll(?:ing)?|struct[\s-]*of[\s-]*arrays|\bsoa\b)\b", re.I)),
    ("spatial_accel_hint", re.compile(r"\b(?:bvh|bounding\s+volume\s+hierarchy|kd[\s-]*tree|spatial\s+hash(?:ing)?|cell[\s-]*list|verlet\s+list|barnes[\s-]*hut|quadtree|octree)\b", re.I)),
    ("spectral_fft_hint", re.compile(r"\b(?:cooley[\s-]*tukey|radix[\s-]*2|\bfft\b|fast\s+fourier|butterfly\s+stage|\bdct\b)\b", re.I)),
    ("direct_solver_hint", re.compile(r"\b(?:cholesky|ldl\^?t|conjugate\s+gradient|\bpcg\b|\bgmres\b|bicgstab|multigrid|red[\s-]*black|gauss[\s-]*seidel|\bsor\b|preconditioner|incomplete\s+lu)\b", re.I)),
    ("symmetry_trick_hint", re.compile(r"\b(?:newton(?:'s)?\s+third\s+law|pairwise\s+symmetry|half[\s-]*loop|triangular\s+loop|matrix[\s-]*free)\b", re.I)),
)


def rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
    return re.sub(r"[^a-z0-9]+", "_", slug.lower()).strip("_")


def normalize_repo_url(url: str) -> str:
    u = str(url or "").strip().lower()
    u = re.sub(r"^(?:git\+)?https?://", "", u)
    if u.endswith(".git"):
        u = u[:-4]
    u = u.rstrip("/")
    parts = u.split("/")
    if len(parts) >= 3 and parts[0] in ("github.com", "gitlab.com", "codeberg.org", "sr.ht"):
        return "/".join(parts[:3])
    if len(parts) == 2 and "." not in parts[0] and parts[0] and parts[1]:
        return "github.com/" + "/".join(parts)
    return u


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
    txt = raw.decode("utf-8", errors="replace")
    txt = BUG_COMMENT_RE.sub("note:", txt)
    return txt.encode("utf-8")


def has_rep_loop(text: str) -> bool:
    return bool(detect_repetition_loop(text or "").get("is_loop"))


@contextmanager
def local_tempdir(out_dir: Path, prefix: str = "s8w6_") -> Iterator[Path]:
    base = out_dir / "_tmp"
    base.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))
    try:
        yield td
    finally:
        shutil.rmtree(td, ignore_errors=True)


def detect_license_from_text(txt: str) -> str | None:
    low = txt.lower()
    if (
        "gnu general public license" in low
        or "gnu lesser general public license" in low
        or "gnu affero general public license" in low
    ):
        return None
    if "boost software license" in low and "1.0" in low:
        return "BSL-1.0"
    if "mozilla public license" in low and ("2.0" in low or "version 2" in low):
        return "MPL-2.0"
    if "zlib license" in low or (
        "this software is provided 'as-is'" in low
        and "altered source versions must be plainly marked" in low
    ):
        return "Zlib"
    if "apache license" in low and ("2.0" in low or "version 2" in low):
        return "Apache-2.0"
    if "permission to use, copy, modify, and/or distribute" in low:
        return "ISC"
    if "permission is hereby granted, free of charge" in low and "the software is provided" in low:
        return "MIT"
    if "redistribution and use in source and binary forms" in low:
        if "neither the name of" in low or "nor the names of its contributors" in low:
            return "BSD-3-Clause"
        return "BSD-2-Clause"
    if "this is free and unencumbered software released into the public domain" in low or "unlicense.org" in low:
        return "Unlicense"
    return None


def detect_repo_license(repo_dir: Path, fallback_spdx: str) -> tuple[str, str]:
    lic_txt = ""
    for cand in (
        "LICENSE",
        "LICENSE.md",
        "LICENSE.txt",
        "LICENSE.rst",
        "COPYING",
        "COPYING.txt",
        "LICENSE-MIT",
        "LICENSE-APACHE",
        "LICENSE-BSD",
        "UNLICENSE",
    ):
        p = repo_dir / cand
        if p.is_file():
            raw = p.read_text(encoding="utf-8", errors="ignore")
            if not lic_txt:
                lic_txt = sanitize_upstream_text(raw[:16000])
            det = detect_license_from_text(raw[:10000])
            if det:
                return det, sanitize_upstream_text(raw[:16000])
    return fallback_spdx, lic_txt or f"Upstream license: {fallback_spdx}\n"


def clone_ephemeral_repo(
    slug: str,
    fallback_lic: str,
    out_dir: Path,
    used_repos: set[str],
) -> Iterator[tuple[Path, dict[str, Any], str]]:
    """Context manager: shallow --depth 1 clone in temp dir, deleted immediately after exit."""
    @contextmanager
    def _cm() -> Iterator[tuple[Path, dict[str, Any], str]]:
        nu = normalize_repo_url(slug)
        if nu in used_repos:
            raise RuntimeError(f"Repository overlap detected BEFORE clone: {slug} ({nu})")
        with local_tempdir(out_dir, f"clone_{slug_id(slug)[:16]}_") as td:
            rdir = td / "repo"
            url = f"https://github.com/{slug}.git"
            env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
            r = subprocess.run(
                ["git", "clone", "--depth", "1", "--no-tags", url, str(rdir)],
                capture_output=True,
                text=True,
                env=env,
                timeout=180,
            )
            if r.returncode != 0:
                raise RuntimeError(f"git clone failed for {slug}: {r.stderr.strip()[:240]}")
            commit = subprocess.check_output(
                ["git", "-C", str(rdir), "rev-parse", "HEAD"],
                text=True,
            ).strip()
            if len(commit) != 40:
                raise RuntimeError(f"Invalid commit SHA for {slug}: {commit!r}")
            lic, lic_txt = detect_repo_license(rdir, fallback_lic)
            if lic not in STRICT_PERMISSIVE_LICENSES:
                raise RuntimeError(f"Non-permissive license for {slug}: {lic}")
            src_count = sum(
                1 for p in rdir.rglob("*")
                if p.is_file() and not p.is_symlink() and ".git" not in p.parts and p.suffix.lower() in SOURCE_CODE_EXTS
            )
            prov = {
                "slug": f"https://github.com/{slug}",
                "repo": slug,
                "revision": commit,
                "license": lic,
                "upstream_source_files": src_count,
            }
            yield rdir, prov, lic_txt
    return _cm()


def collect_upstream_files(
    repo_dir: Path,
    *,
    exts: tuple[str, ...] = (".c", ".h", ".cc", ".cpp", ".hpp", ".rs", ".go", ".py", ".zig", ".nim", ".ex", ".ml", ".hs"),
    min_files: int = 5,
    max_files: int = 8,
    max_file_bytes: int = 80_000,
    max_total_bytes: int = 110_000,
    prefix: str = "upstream/",
) -> dict[str, bytes]:
    """Select 5-8 clean genuine upstream source files + LICENSE/README from a cloned OSS repo."""
    out: dict[str, bytes] = {}
    total = 0

    for doc in ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENSE-MIT", "LICENSE-APACHE", "COPYING", "README.md"):
        p = repo_dir / doc
        if p.is_file() and not p.is_symlink() and p.stat().st_size <= 20_000:
            raw = sanitize_upstream_bytes(p.read_bytes())
            out[f"{prefix}{doc}"] = raw
            total += len(raw)

    def _gather(limit_bytes: int, allow_examples: bool) -> list[tuple[int, int, Path]]:
        found: list[tuple[int, int, Path]] = []
        for p in repo_dir.rglob("*"):
            if not p.is_file() or p.is_symlink() or ".git" in p.parts:
                continue
            if p.suffix.lower() not in exts:
                continue
            rel = p.relative_to(repo_dir).as_posix()
            low = rel.lower()
            if not allow_examples and any(tok in low for tok in ("node_modules/", "vendor/", "third_party/", "testdata/", "bench", "example", "doc/")):
                continue
            sz = p.stat().st_size
            if sz < 60 or sz > limit_bytes:
                continue
            is_test = 1 if ("test" in low or "_test." in low) else 0
            found.append((is_test, abs(sz - 4500), p))
        found.sort(key=lambda x: (x[0], x[1], x[2].as_posix()))
        return found

    cands = _gather(max_file_bytes, False)
    if len(cands) < min_files:
        cands = _gather(250_000, True)

    picked = 0
    for _t, _score, p in cands:
        if picked >= max_files:
            break
        raw = sanitize_upstream_bytes(p.read_bytes())
        if b"\x00" in raw:
            continue
        if picked >= min_files and total + len(raw) > max_total_bytes:
            continue
        rel = p.relative_to(repo_dir).as_posix()
        out[f"{prefix}{rel}"] = raw
        total += len(raw)
        picked += 1

    if picked < min_files:
        raise RuntimeError(f"Only collected {picked} upstream source files (< {min_files}) from {repo_dir}")
    return out


def write_artifact_tar_gz(
    files: dict[str, bytes | str | tuple[bytes | str, int]],
    out_dir: Path,
    name: str,
    *,
    disk_files: dict[str, tuple[Path, int]] | None = None,
) -> tuple[str, str, int]:
    """Write deterministic .tar.gz under `out_dir/artifact_store/` supporting streaming large on-disk files."""
    store = out_dir / "artifact_store"
    store.mkdir(parents=True, exist_ok=True)
    tmp_tar = store / f".tmp_{name}.tar.gz"
    total_uncompressed = 0
    with tarfile.open(tmp_tar, mode="w:gz", compresslevel=6) as tf:
        for rel in sorted(files.keys()):
            val = files[rel]
            mode = 0o644
            if isinstance(val, tuple):
                val, mode = val
            raw = val.encode("utf-8") if isinstance(val, str) else bytes(val)
            if has_bug_comment(raw):
                raise RuntimeError(f"BUG: comment found while packing tarball {name}:{rel}")
            ti = tarfile.TarInfo(name=rel.lstrip("/"))
            ti.size = len(raw)
            ti.mtime = 1700000000
            ti.mode = mode
            tf.addfile(ti, io.BytesIO(raw))
            total_uncompressed += len(raw)
        if disk_files:
            for rel in sorted(disk_files.keys()):
                fpath, mode = disk_files[rel]
                sz = fpath.stat().st_size
                ti = tarfile.TarInfo(name=rel.lstrip("/"))
                ti.size = sz
                ti.mtime = 1700000000
                ti.mode = mode
                with fpath.open("rb") as fh:
                    tf.addfile(ti, fh)
                total_uncompressed += sz
    digest = sha256_file(tmp_tar)
    final_path = store / f"{name}_{digest[:12]}.tar.gz"
    tmp_tar.replace(final_path)
    rel_path = final_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    return rel_path, digest, total_uncompressed


def verify_stripped_binary_workspace(
    tar_rel_path: str,
    out_dir: Path,
    *,
    expected_bin_count: int = 2,
) -> dict[str, Any]:
    """Verify ZERO source code in src:// and >= expected_bin_count stripped ELF binaries with ZERO symbols."""
    tar_abs = REPO_ROOT / tar_rel_path
    src_exts = {".c", ".cc", ".cpp", ".h", ".hpp", ".rs", ".go", ".py", ".js", ".ts"}
    source_files: list[str] = []
    bin_checks: list[dict[str, Any]] = []
    with local_tempdir(out_dir, "chk_strip_") as td:
        with tarfile.open(tar_abs, "r:gz") as tf:
            tf.extractall(td, filter="data")
        for p in sorted(td.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(td).as_posix()
            if p.suffix.lower() in src_exts:
                source_files.append(rel)
            if rel.startswith("bin/"):
                f_out = subprocess.check_output(["file", str(p)], text=True).strip()
                nm_r = subprocess.run(["nm", str(p)], capture_output=True, text=True)
                nm_msg = (nm_r.stdout + nm_r.stderr).strip()
                no_syms = ("no symbols" in nm_msg.lower()) or (nm_r.returncode != 0 and not nm_r.stdout.strip())
                is_elf = "ELF" in f_out
                is_stripped = "stripped" in f_out and "not stripped" not in f_out
                bin_checks.append({
                    "path": rel,
                    "bytes": p.stat().st_size,
                    "is_elf": is_elf,
                    "is_stripped": is_stripped,
                    "no_symbols": no_syms,
                    "file": f_out[:180],
                })
    passed = (
        len(source_files) == 0
        and len(bin_checks) >= expected_bin_count
        and all(b["is_elf"] and b["is_stripped"] and b["no_symbols"] for b in bin_checks)
    )
    return {
        "passed": passed,
        "source_files_found": source_files,
        "binaries": bin_checks,
    }


def contract_py(entry: str = "main.py") -> dict[str, Any]:
    return {"language": "python", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}}


def contract_go(entry: str = "main.go") -> dict[str, Any]:
    return {
        "language": "go",
        "entry": entry,
        "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }


def contract_rust(entry: str = "main.rs", extra_flags: list[str] | None = None) -> dict[str, Any]:
    return {
        "language": "rust",
        "entry": entry,
        "build_cmd": [
            "/usr/bin/rustc", "-C", "opt-level=3",
            "-C", "target-feature=+crt-static",
            "-C", "relocation-model=static",
            "-C", "strip=symbols",
            *(extra_flags or []),
            entry, "-o", "/out/program",
        ],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }


def contract_c(entry: str = "main.c", extra_srcs: list[str] | None = None, extra_flags: list[str] | None = None) -> dict[str, Any]:
    srcs = [entry, *(extra_srcs or [])]
    flags = ["/usr/bin/cc", "-O3", "-static", "-I.", *(extra_flags or []), *srcs, "-o", "/out/program", "-lm"]
    return {"language": "c", "entry": entry, "build_cmd": flags, "run_interface": {"kind": "cli", "exports": ["program"]}}


def contract_cpp(entry: str = "main.cpp", extra_srcs: list[str] | None = None, extra_flags: list[str] | None = None) -> dict[str, Any]:
    srcs = [entry, *(extra_srcs or [])]
    flags = ["/usr/bin/c++", "-O3", "-std=c++17", "-static", "-I.", *(extra_flags or []), *srcs, "-o", "/out/program"]
    return {"language": "cpp", "entry": entry, "build_cmd": flags, "run_interface": {"kind": "cli", "exports": ["program"]}}


def contract_cpp_avx2_mt(entry: str = "main.cpp", extra_srcs: list[str] | None = None) -> dict[str, Any]:
    srcs = [entry, *(extra_srcs or [])]
    flags = [
        "/usr/bin/c++", "-O3", "-mavx2", "-mfma", "-std=c++17", "-pthread", "-static",
        "-I.", *srcs, "-o", "/out/program",
    ]
    return {"language": "cpp", "entry": entry, "build_cmd": flags, "run_interface": {"kind": "cli", "exports": ["program"]}}


def num_case(argv: list[str], stdin_obj: dict[str, Any]) -> dict[str, Any]:
    return {
        "argv": argv,
        "stdin": b64_text(json.dumps(stdin_obj, separators=(",", ":"))),
        "files": {},
        "expected": {"exit": 0, "stdout": b64_text('{"accuracy_passed":true}'), "stderr": ""},
    }


def observe_cli_case_live(
    files: dict[str, str | bytes],
    contract: dict[str, Any],
    *,
    argv: list[str] | None = None,
    stdin_bytes: bytes = b"",
    case_files: dict[str, bytes] | None = None,
    stdout_codec: str | None = "json",
    out_dir: Path,
) -> dict[str, Any]:
    """Compile/prepare files and run one CLI test case live inside Bubblewrap to record expected output."""
    with local_tempdir(out_dir, "obs_") as td:
        root = td / "pkg"
        root.mkdir(parents=True, exist_ok=True)
        for rel, content in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, str):
                p.write_text(content, encoding="utf-8")
            else:
                p.write_bytes(bytes(content))
        if contract["language"] in ("python", "javascript", "ruby"):
            cand = script_prepare(root, contract)
        else:
            cand = cli_build_native(root, contract)
        case: dict[str, Any] = {
            "argv": list(argv or []),
            "stdin": b64_bytes(stdin_bytes),
            "files": {k: b64_bytes(v) for k, v in (case_files or {}).items()},
        }
        if stdout_codec:
            case["stdout_codec"] = stdout_codec
        obs, _elapsed = cli_observe(case, cand)
        if int(obs.get("exit", 1)) != 0:
            err = base64.b64decode(obs.get("stderr", "")).decode("utf-8", errors="replace")
            out = base64.b64decode(obs.get("stdout", "")).decode("utf-8", errors="replace")
            raise RuntimeError(f"observe_cli_case_live nonzero exit={obs.get('exit')}: stderr={err[:300]} stdout={out[:200]}")
        case["expected"] = obs
        return case


def observe_binary_chain_case_live(
    stage1_bytes: bytes,
    stage2_bytes: bytes,
    *,
    stdin_bytes: bytes,
    stdout_codec: str = "json",
    out_dir: Path,
) -> dict[str, Any]:
    """Run stage1 | stage2 stripped binaries live inside Bubblewrap to record authoritative private case."""
    _ = out_dir
    c1: dict[str, Any] = {"argv": [], "stdin": b64_bytes(stdin_bytes), "files": {}}
    obs1, _ = cli_observe(c1, stage1_bytes)
    if int(obs1.get("exit", 1)) != 0:
        err = base64.b64decode(obs1.get("stderr", "")).decode("utf-8", errors="replace")
        raise RuntimeError(f"stage1 exit={obs1.get('exit')}: {err[:240]}")
    c2: dict[str, Any] = {
        "argv": [],
        "stdin": obs1["stdout"],
        "files": {},
        "stdout_codec": stdout_codec,
    }
    obs2, _ = cli_observe(c2, stage2_bytes)
    if int(obs2.get("exit", 1)) != 0:
        err = base64.b64decode(obs2.get("stderr", "")).decode("utf-8", errors="replace")
        raise RuntimeError(f"stage2 exit={obs2.get('exit')}: {err[:240]}")
    return {
        "argv": [],
        "stdin": b64_bytes(stdin_bytes),
        "files": {},
        "stdout_codec": stdout_codec,
        "expected": obs2,
    }


# =============================================================================
# 4-Axis Global Zero-Leakage Auditor (scans ALL of runs/)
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


def _extract_commit_shas_from_obj(obj: Any) -> set[str]:
    shas: set[str] = set()
    if isinstance(obj, dict):
        for k in ("oss_commit", "commit", "revision"):
            v = obj.get(k)
            if isinstance(v, str) and len(v) == 40 and re.fullmatch(r"[0-9a-f]{40}", v.lower()):
                shas.add(v.lower())
        for p in (obj.get("provenance") or []):
            if isinstance(p, dict):
                rev = p.get("revision")
                if isinstance(rev, str) and len(rev) == 40 and re.fullmatch(r"[0-9a-f]{40}", rev.lower()):
                    shas.add(rev.lower())
    return shas


def _row_workspace_hash(row: dict[str, Any]) -> str | None:
    for k in ("workspace_tar_sha256", "sourceHash", "artifact_sha256", "source_sha256"):
        if isinstance(row.get(k), str) and row[k]:
            return str(row[k])
    v = row.get("verifier") or {}
    wtar = v.get("workspace_tar_gz") or row.get("workspace_tar_gz")
    if isinstance(wtar, str) and wtar:
        return sha256_text(wtar)
    wfiles = v.get("workspace_files") or row.get("workspace_files")
    if isinstance(wfiles, dict) and wfiles:
        return sha256_text(json.dumps(wfiles, sort_keys=True, ensure_ascii=False))
    return None


def _row_message_hash(row: dict[str, Any]) -> str | None:
    if isinstance(row.get("messages"), list) and row["messages"]:
        return sha256_text(json.dumps(row["messages"][:2], sort_keys=True, ensure_ascii=False))
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return sha256_text(prompt.strip())
    return None


def load_global_leakage_index(exclude_self_dir: Path) -> dict[str, dict[str, set[str]]]:
    """Stream-scan ALL pools across `runs/` for strict 4-axis global zero-leakage."""
    self_res = exclude_self_dir.resolve()
    runs_dir = REPO_ROOT / "runs"
    pool_files: dict[str, list[Path]] = defaultdict(list)

    for sub in sorted(runs_dir.iterdir()):
        if not sub.is_dir() or sub.resolve() == self_res:
            continue
        pname = sub.name
        for jf in sorted(sub.rglob("*.jsonl")):
            pool_files[pname].append(jf)

    index: dict[str, dict[str, set[str]]] = {}

    commit_re = re.compile(r'"(?:oss_commit|revision)"\s*:\s*"([0-9a-fA-F]{40})"')
    rep_bucket: dict[str, set[str]] = {
        "ids": set(), "repo_urls": set(), "commit_shas": set(),
        "workspace_hashes": set(), "message_hashes": set(),
    }
    for rp in sorted(runs_dir.glob("*/report.json")):
        if rp.parent.resolve() == self_res:
            continue
        try:
            txt = rp.read_text(encoding="utf-8", errors="ignore")
            for m in REPO_URL_FAST_RE.finditer(txt):
                nu = normalize_repo_url(m.group(1))
                if nu.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
                    rep_bucket["repo_urls"].add(nu)
            for m in commit_re.finditer(txt):
                rep_bucket["commit_shas"].add(m.group(1).lower())
        except Exception:
            continue
    index["all_prior_reports"] = rep_bucket

    id_re = re.compile(r'"(?:id|task_id|_eval_id)"\s*:\s*"([^"]+)"')
    ws_re = re.compile(r'"(?:workspace_tar_sha256|sourceHash|artifact_sha256|source_sha256)"\s*:\s*"([^"]+)"')
    for pname, jfiles in sorted(pool_files.items()):
        bucket: dict[str, set[str]] = {
            "ids": set(), "repo_urls": set(), "commit_shas": set(),
            "workspace_hashes": set(), "message_hashes": set(),
        }
        for jf in jfiles:
            if not jf.is_file():
                continue
            try:
                sz = jf.stat().st_size
                if sz > 750_000_000:
                    continue
                if sz > 1_000_000 or jf.name.startswith(("trajectories", "rollouts", "distill_", "step_")):
                    with jf.open("r", encoding="utf-8", errors="ignore") as fh:
                        for line in fh:
                            for m in REPO_URL_FAST_RE.finditer(line):
                                nu = normalize_repo_url(m.group(1))
                                if nu.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
                                    bucket["repo_urls"].add(nu)
                            for m in id_re.finditer(line[:1024]):
                                bucket["ids"].add(m.group(1))
                            for m in ws_re.finditer(line[:2048]):
                                bucket["workspace_hashes"].add(m.group(1))
                            for m in commit_re.finditer(line[:4096]):
                                bucket["commit_shas"].add(m.group(1).lower())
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
                        bucket["commit_shas"].update(_extract_commit_shas_from_obj(obj))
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
    b: dict[str, set[str]] = {
        "ids": set(), "repo_urls": set(), "commit_shas": set(),
        "workspace_hashes": set(), "message_hashes": set(),
    }
    for r in rows:
        for k in ("id", "task_id"):
            if isinstance(r.get(k), str) and r[k]:
                b["ids"].add(r[k])
        b["repo_urls"].update(_extract_repo_urls_from_obj(r))
        b["commit_shas"].update(_extract_commit_shas_from_obj(r))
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
    *,
    global_index: dict[str, dict[str, set[str]]],
) -> dict[str, Any]:
    axes = ("ids", "repo_urls", "commit_shas", "workspace_hashes", "message_hashes")
    all_rows = [*train_rows, *dev_rows]
    ours = _bucket_from_rows(all_rows)
    tr_b = _bucket_from_rows(train_rows)
    dv_b = _bucket_from_rows(dev_rows)

    global_ov: dict[str, list[str]] = {ax: [] for ax in axes}
    for pname, pb in global_index.items():
        for ax in axes:
            pb_set = pb.get(ax)
            if not pb_set:
                continue
            hits = sorted(ours[ax] & pb_set)
            if hits:
                global_ov[ax].extend(f"{pname}:{h}" for h in hits[:10])

    td_ov = {ax: sorted(tr_b[ax] & dv_b[ax])[:10] for ax in axes}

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
        and len(dev_in_teacher) == 0
    )
    return {
        "passed": passed,
        "pools_checked": len(global_index),
        "global_overlaps": {k: len(v) for k, v in global_ov.items()},
        "global_overlap_samples": {k: v[:5] for k, v in global_ov.items() if v},
        "train_dev_overlaps": {k: len(v) for k, v in td_ov.items()},
        "dev_in_teacher_count": len(dev_in_teacher),
    }


def audit_zero_hints_and_bug_comments(
    all_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    *,
    out_dir: Path,
) -> dict[str, Any]:
    bug_matches: list[str] = []
    hint_matches: list[str] = []
    for r in [*all_rows, *teacher_rows]:
        tid = str(r.get("id", ""))
        prompt = str(r.get("prompt") or "")
        if has_bug_comment(prompt):
            bug_matches.append(f"{tid}:prompt")
        if has_bug_comment(json.dumps(r.get("messages") or [], ensure_ascii=False)):
            bug_matches.append(f"{tid}:messages")
        if r.get("track") == TRACK1_NAME and prompt:
            for hname, hre in FORBIDDEN_HINT_PATTERNS:
                if hre.search(prompt):
                    hint_matches.append(f"{tid}:{hname}")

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
                        bug_matches.append(f"tar:{tp.name}:{m.name}")

    return {
        "passed": len(bug_matches) == 0 and len(hint_matches) == 0,
        "bug_comment_matches": len(bug_matches),
        "bug_samples": bug_matches[:10],
        "hint_matches": len(hint_matches),
        "hint_samples": hint_matches[:10],
        "tar_files_checked": tar_files_checked,
    }


# =============================================================================
# Live Multi-Turn Verification Helpers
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


def make_gold_and_neg_plans(
    *,
    read_files: list[str],
    gold_files: dict[str, str],
    think_inspect: str,
    think_design: str,
    think_verify: str,
    summary: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    gold_plan: list[dict[str, Any]] = [
        {"thinking": think_inspect, "tool": "repo.atlas", "args": {"root": "dst://"}},
        {
            "thinking": "Read the multi-file starter implementation in parallel to inspect all module boundaries and baseline logic.",
            "parallel_reads": read_files,
        },
        {
            "thinking": "Run the public verification suite on the unmodified starter to observe baseline metrics and diagnostics.",
            "tool": "repo.run_test",
            "args": {},
        },
    ]
    items = list(gold_files.items())
    for f_idx, (path, content) in enumerate(items):
        th = think_design if f_idx == 0 else f"Now write the updated implementation for `{path}`."
        gold_plan.append({"thinking": th, "write_files": {path: content}})
    gold_plan.extend([
        {"thinking": think_verify, "tool": "repo.run_test", "args": {}},
        {
            "thinking": "Public suite passed all accuracy and performance SLAs cleanly. Submitting final solution.",
            "submit": summary,
        },
    ])
    neg_plan: list[dict[str, Any]] = [
        {"thinking": "Submit unmodified starter baseline as negative control.", "submit": "Baseline submitted unchanged."},
    ]
    return gold_plan, neg_plan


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


def assistant_has_loop(messages: list[dict[str, Any]]) -> bool:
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


def assistant_text_len(tokenizer: Any, msg: dict[str, Any]) -> int:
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
    persist_artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute a live interactive episode through `create_interactive_env` for ANY Wave 6 env type."""
    env_kind = classify_interactive_env(row)
    with local_tempdir(out_dir, "live_") as td:
        art_dir = persist_artifacts_dir if persist_artifacts_dir is not None else (td / "artifacts")
        art_dir.mkdir(parents=True, exist_ok=True)
        env = create_interactive_env(
            row,
            artifact_dir=art_dir,
            max_turns=max_turns,
            obs_role="tool",
        )
        try:
            final_res = None
            for idx, step_spec in enumerate(plan_steps):
                thinking = step_spec.get("thinking")
                if "raw_text" in step_spec:
                    res = env.step(str(step_spec["raw_text"]), thinking=thinking)
                    if res.done:
                        final_res = res
                        break
                elif "submit" in step_spec:
                    res = env.step(str(step_spec["submit"]), thinking=thinking)
                    final_res = res
                    break
                elif "parallel_calls" in step_spec:
                    txt = "\n".join(
                        format_compact_tool_call(tname, targs)
                        for tname, targs in step_spec["parallel_calls"]
                    )
                    res = env.step(txt, thinking=thinking)
                    if res.done:
                        final_res = res
                        break
                elif "parallel_reads" in step_spec:
                    txt = "\n".join(
                        format_compact_tool_call("repo.read", {"path": p})
                        for p in step_spec["parallel_reads"]
                    )
                    res = env.step(txt, thinking=thinking)
                    tr = getattr(res, "tool_result", None) or {}
                    if not tr.get("ok") and not step_spec.get("allow_fail"):
                        raise RuntimeError(f"{row['id']}: step {idx} parallel repo.read failed: {json.dumps(tr)[:400]}")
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
                    if tname not in ("repo.run_test", "repo.run_self_test") and not tr.get("ok") and not step_spec.get("allow_fail"):
                        raise RuntimeError(f"{row['id']}: step {idx} ({tname}) failed: {json.dumps(tr)[:400]}")
                    if res.done:
                        final_res = res
                        break
            if final_res is None:
                raise RuntimeError(f"{row['id']}: plan_steps ended without done/submit")

            passed = bool(final_res.passed)
            score = float(getattr(final_res, "reward", 1.0 if passed else 0.0))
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
            loops = 1 if any(assistant_has_loop(seg) for seg in segments) else 0
            return {
                "passed": passed,
                "score": score,
                "reason": metrics.get("reason"),
                "env_kind": env_kind,
                "metrics": metrics,
                "turns": int(getattr(env, "turn", 0)),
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


def run_live_single_turn_verify(
    row: dict[str, Any],
    gold_json: str,
    neg_json: str,
) -> dict[str, Any]:
    """Verify a single-turn `wave30_exec_json` row live (gold PASS + negative REJECT)."""
    import wave30_mainstream_multifile as w30
    g_ver = w30.verify_wave30_prediction(row, gold_json)
    n_ver = w30.verify_wave30_prediction(row, neg_json)
    if not g_ver.get("passed"):
        raise RuntimeError(f"{row['id']}: single-turn GOLD failed: {g_ver}")
    if n_ver.get("passed"):
        raise RuntimeError(f"{row['id']}: single-turn NEG unexpectedly passed: {n_ver}")
    return {
        "gold_passed": True,
        "gold_score": float(g_ver.get("score", 1.0)),
        "neg_rejected": True,
        "neg_score": float(n_ver.get("score", 0.0)),
        "neg_reason": str(n_ver.get("reason", "mismatch")),
    }
