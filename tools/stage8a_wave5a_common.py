"""Shared helpers, guardrails, live verifier, and auditors for Stage 8A Wave 5A.

Tier-1 Frontier Numerical Computing Pack (`runs/stage8a-wave5a-frontier-numerical/`):
  - Track 1 (8 tasks: 6 train / 2 dev): Sparse Direct Solvers, Fill-Reducing Orderings & Multigrid
  - Track 2 (8 tasks: 6 train / 2 dev): Conic Optimization, Entropic Optimal Transport & Exact MILP
  - Track 3 (8 tasks: 6 train / 2 dev): Inverse Problems, Adjoint PDE, Topology Optimization & SLAM/CT
  - Track 4 (8 tasks: 6 train / 2 dev): Hardware-Aware Numerical Kernels, Mixed Precision & Einsum Code-Gen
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

OUT_DIR = REPO_ROOT / "runs" / "stage8a-wave5a-frontier-numerical"
LINEAGE = "stage8a_wave5a_frontier_numerical_v1"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 64000
MAX_RSS_MIB = 1536.0  # < 1.5 GiB guardrail

TRACK1_NAME = "stage8a_w5a_sparse_direct_multigrid"
TRACK2_NAME = "stage8a_w5a_conic_ot_milp"
TRACK3_NAME = "stage8a_w5a_inverse_adjoint_topo_slam"
TRACK4_NAME = "stage8a_w5a_hw_mixedprec_einsum_codegen"

BUG_COMMENT_RE = re.compile(r"(?:#|//|/\*|--|;)\s*BUG\s*:", re.IGNORECASE)
REPO_URL_FAST_RE = re.compile(
    r"(?:https?://)?((?:github\.com|gitlab\.com|codeberg\.org|sr\.ht)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
)

# ZERO ALGORITHMIC HINTS IN PROMPTS across ALL 4 tracks!
# Never name the ordering, multigrid cycle, interior-point/ADMM/Sinkhorn/Anderson trick,
# adjoint/SIMP/Gauss-Newton/Chambolle-Pock method, or iterative-refinement/FlashAttention/tiling trick.
FORBIDDEN_HINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Track 1: orderings, preconditioners, multigrid
    ("rcm_cuthill_mckee", re.compile(r"\b(?:rcm|cuthill[\s-]*mckee)\b", re.I)),
    ("min_degree_amd", re.compile(r"\b(?:minimum\s+degree|approximate\s+minimum\s+degree|\bamd\b)\b", re.I)),
    ("nested_dissection", re.compile(r"\b(?:nested\s+dissection|metis)\b", re.I)),
    ("multigrid_hint", re.compile(r"\b(?:multigrid|v[\s-]*cycle|w[\s-]*cycle|f[\s-]*cycle|amg|gmg|ruge[\s-]*stuben|galerkin)\b", re.I)),
    ("smoother_hint", re.compile(r"\b(?:red[\s-]*black|gauss[\s-]*seidel|damped\s+jacobi|weighted\s+jacobi|ssor)\b", re.I)),
    ("precond_krylov", re.compile(r"\b(?:ilu|ic0|ichol|incomplete\s+lu|incomplete\s+cholesky|pcg|gmres|bicgstab|minres|conjugate\s+gradient)\b", re.I)),
    # Track 2: conic, OT, MILP
    ("mehrotra_ipm", re.compile(r"\b(?:mehrotra|predictor[\s-]*corrector|interior[\s-]*point|log[\s-]*barrier|central\s+path)\b", re.I)),
    ("admm_dr", re.compile(r"\b(?:admm|douglas[\s-]*rachford|primal[\s-]*dual\s+splitting)\b", re.I)),
    ("sinkhorn_anderson", re.compile(r"\b(?:sinkhorn|log[\s-]*sum[\s-]*exp|log[\s-]*domain|epsilon[\s-]*scaling|anderson\s+acceleration)\b", re.I)),
    ("bnb_cutting_plane", re.compile(r"\b(?:branch[\s-]*and[\s-]*bound|cutting[\s-]*plane|gomory|strong\s+branching|lp\s+relaxation|dantzig)\b", re.I)),
    # Track 3: adjoint, SIMP, SLAM, CT
    ("adjoint_hint", re.compile(r"\b(?:adjoint\s+(?:method|equation|state|gradient|pde)|reverse[\s-]*mode)\b", re.I)),
    ("simp_oc_hint", re.compile(r"\b(?:simp\b|optimality\s+criteria|method\s+of\s+moving\s+asymptotes|\bmma\b|sensitivity\s+filter)\b", re.I)),
    ("slam_gn_lm_hint", re.compile(r"\b(?:gauss[\s-]*newton|levenberg[\s-]*marquardt|lie\s+algebra|exponential\s+map|schur\s+complement)\b", re.I)),
    ("ct_tv_hint", re.compile(r"\b(?:filtered\s+backprojection|\bfbp\b|ram[\s-]*lak|chambolle[\s-]*pock|fista|l[\s-]*bfgs)\b", re.I)),
    # Track 4: mixed precision, FlashAttention, tiling, DP contraction
    ("iter_refine_hint", re.compile(r"\b(?:iterative\s+refinement|mixed[\s-]*precision\s+refinement)\b", re.I)),
    ("flash_online_softmax", re.compile(r"\b(?:flash[\s-]*attention|online\s+softmax|tiled\s+softmax)\b", re.I)),
    ("cache_tiling_simd", re.compile(r"\b(?:cache[\s-]*oblivious|cache\s+tiling|loop\s+tiling|register\s+blocking|loop\s+unroll|simd|avx2?|sse4|neon)\b", re.I)),
    ("einsum_dp_hint", re.compile(r"\b(?:dynamic\s+programming|netcon|greedy\s+contraction|bitmask\s+dp)\b", re.I)),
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


def b64_bytes(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def b64_text(text: str) -> str:
    return b64_bytes(text.encode("utf-8"))


def slug_id(slug: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", slug.lower()).strip("_")


def normalize_repo_url(url: str) -> str:
    u = str(url or "").strip().lower()
    u = re.sub(r"^https?://", "", u)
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
    txt = data.decode("utf-8", errors="ignore") if isinstance(data, (bytes, bytearray)) else str(data)
    return bool(BUG_COMMENT_RE.search(txt))


def sanitize_upstream_bytes(raw: bytes) -> bytes:
    if not has_bug_comment(raw):
        return raw
    txt = raw.decode("utf-8", errors="replace")
    txt = BUG_COMMENT_RE.sub("# NOTE:", txt)
    return txt.encode("utf-8")


def has_rep_loop(text: str) -> bool:
    return bool(detect_repetition_loop(text or "").get("is_loop"))


@contextmanager
def local_tempdir(out_dir: Path, prefix: str = "s8w5a_") -> Iterator[Path]:
    base = out_dir / "_tmp"
    base.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))
    try:
        yield td
    finally:
        shutil.rmtree(td, ignore_errors=True)


def detect_license_from_text(txt: str) -> str | None:
    low = txt.lower()
    if "mozilla public license" in low and "2.0" in low:
        return "MPL-2.0"
    if "apache license" in low and ("2.0" in low or "version 2" in low):
        return "Apache-2.0"
    if "permission is hereby granted, free of charge" in low and "the software is provided" in low:
        return "MIT"
    if "permission to use, copy, modify, and/or distribute" in low:
        return "ISC"
    if "redistribution and use in source and binary forms" in low:
        if "neither the name of" in low or "nor the names of its contributors" in low:
            return "BSD-3-Clause"
        return "BSD-2-Clause"
    if "this is free and unencumbered software released into the public domain" in low:
        return "Unlicense"
    return None


def detect_repo_license(repo_dir: Path, fallback_spdx: str) -> str:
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
    ):
        p = repo_dir / cand
        if p.is_file():
            det = detect_license_from_text(p.read_text(encoding="utf-8", errors="ignore")[:10000])
            if det:
                return det
    return fallback_spdx


def clone_ephemeral_repo(
    slug: str,
    fallback_lic: str,
    out_dir: Path,
    used_repos: set[str],
) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Context manager: shallow --depth 1 clone in temp dir, deleted immediately after exit."""
    @contextmanager
    def _cm() -> Iterator[tuple[Path, dict[str, Any]]]:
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
            lic = detect_repo_license(rdir, fallback_lic)
            allowed = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "MPL-2.0", "Unlicense"}
            if lic not in allowed:
                raise RuntimeError(f"Non-permissive license for {slug}: {lic}")
            src_exts = {".c", ".h", ".cc", ".cpp", ".hpp", ".rs", ".go", ".py", ".jl", ".cu", ".cuh"}
            src_count = sum(
                1 for p in rdir.rglob("*")
                if p.is_file() and ".git" not in p.parts and p.suffix.lower() in src_exts
            )
            prov = {
                "slug": f"https://github.com/{slug}",
                "repo": slug,
                "revision": commit,
                "license": lic,
                "upstream_source_files": src_count,
            }
            yield rdir, prov
    return _cm()


def collect_upstream_files(
    repo_dir: Path,
    *,
    exts: tuple[str, ...] = (".c", ".h", ".cc", ".cpp", ".hpp", ".rs", ".go", ".py", ".jl"),
    max_files: int = 8,
    max_file_bytes: int = 80_000,
    max_total_bytes: int = 96_000,
    prefix: str = "upstream/",
) -> dict[str, bytes]:
    """Select clean genuine upstream source files + LICENSE/README from a cloned OSS repo."""
    out: dict[str, bytes] = {}
    total = 0

    for doc in ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENSE-MIT", "LICENSE-APACHE", "COPYING", "README.md"):
        p = repo_dir / doc
        if p.is_file() and p.stat().st_size <= 20_000:
            raw = sanitize_upstream_bytes(p.read_bytes())
            out[f"{prefix}{doc}"] = raw
            total += len(raw)

    def _gather(limit_bytes: int, allow_examples: bool) -> list[tuple[int, int, Path]]:
        found: list[tuple[int, int, Path]] = []
        for p in repo_dir.rglob("*"):
            if not p.is_file() or ".git" in p.parts:
                continue
            if p.suffix.lower() not in exts:
                continue
            rel = p.relative_to(repo_dir).as_posix()
            low = rel.lower()
            if not allow_examples and any(tok in low for tok in ("node_modules/", "vendor/", "third_party/", "testdata/", "bench", "example", "doc/")):
                continue
            sz = p.stat().st_size
            if sz < 80 or sz > limit_bytes:
                continue
            is_test = 1 if ("test" in low or "_test." in low) else 0
            found.append((is_test, abs(sz - 4500), p))
        found.sort(key=lambda x: (x[0], x[1], x[2].as_posix()))
        return found

    cands = _gather(max_file_bytes, False)
    if not cands:
        cands = _gather(250_000, True)

    picked = 0
    for _t, _score, p in cands:
        if picked >= max_files:
            break
        raw = sanitize_upstream_bytes(p.read_bytes())
        if b"\x00" in raw:
            continue
        if picked > 0 and total + len(raw) > max_total_bytes:
            continue
        rel = p.relative_to(repo_dir).as_posix()
        out[f"{prefix}{rel}"] = raw
        total += len(raw)
        picked += 1

    if picked == 0:
        raise RuntimeError(f"Failed to collect any upstream source files from {repo_dir}")
    return out


def write_artifact_tar_gz(
    files: dict[str, bytes | str],
    out_dir: Path,
    name: str,
) -> tuple[str, str, int]:
    """Write deterministic .tar.gz under `out_dir/artifact_store/` and return `(repo_rel_path, sha256, bytes)`."""
    store = out_dir / "artifact_store"
    store.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for rel in sorted(files.keys()):
            val = files[rel]
            raw = val.encode("utf-8") if isinstance(val, str) else bytes(val)
            if has_bug_comment(raw):
                raise RuntimeError(f"BUG: comment found while packing tarball {name}:{rel}")
            ti = tarfile.TarInfo(name=rel.lstrip("/"))
            ti.size = len(raw)
            ti.mtime = 1700000000
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(raw))
    data = buf.getvalue()
    digest = sha256_bytes(data)
    tar_path = store / f"{name}_{digest[:12]}.tar.gz"
    tar_path.write_bytes(data)
    rel_path = tar_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    return rel_path, digest, len(data)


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


def num_case(argv: list[str], stdin_obj: dict[str, Any]) -> dict[str, Any]:
    return {
        "argv": argv,
        "stdin": b64_text(json.dumps(stdin_obj, separators=(",", ":"))),
        "files": {},
        "expected": {"exit": 0, "stdout": b64_text('{"accuracy_passed":true}'), "stderr": ""},
    }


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
        {
            "thinking": think_inspect,
            "tool": "repo.atlas",
            "args": {"root": "dst://"},
        },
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
        {
            "thinking": think_verify,
            "tool": "repo.run_test",
            "args": {},
        },
        {
            "thinking": "Public suite passed all accuracy and performance SLAs cleanly. Submitting final solution.",
            "submit": summary,
        },
    ])
    neg_plan: list[dict[str, Any]] = [
        {
            "thinking": "Submit unmodified starter baseline as negative control.",
            "submit": "Baseline submitted unchanged.",
        },
    ]
    return gold_plan, neg_plan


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


def build_numerical_record(
    *,
    sp: dict[str, Any],
    track_name: str,
    track_tag: str,
    idx: int,
    total_in_track: int,
    used_repos: set[str],
    out_dir: Path,
) -> dict[str, Any]:
    """Clone real OSS repo ephemerally, pack src/dst tarballs, construct NumericalOptLoopEnv row & plans."""
    slug = sp["slug"]
    with clone_ephemeral_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov):
        src_files = collect_upstream_files(rdir, max_files=8, max_total_bytes=96_000, prefix="upstream/")
        for k, v in sp["starter"].items():
            src_files[f"starter/{k}"] = v.encode("utf-8")
        src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, out_dir, f"{track_tag}_{idx:02d}_{slug_id(slug)}_src")
        dst_tar, _dst_sha, _dst_bytes = write_artifact_tar_gz(sp["starter"], out_dir, f"{track_tag}_{idx:02d}_{slug_id(slug)}_dst")

        tid = f"s8w5a_{track_tag}_{sp['subtrack']}_{slug_id(slug)}"
        num_cfg: dict[str, Any] = {
            "mode": sp["mode"],
            "target_tol": sp["target_tol"],
            "use_numerical_case_runner": True,
            "locked_driver": sp["locked_driver"],
            "driver_contract": sp["driver_contract"],
        }
        if "baseline_iters" in sp:
            num_cfg["baseline_iters"] = sp["baseline_iters"]
        if "min_speedup" in sp:
            num_cfg["min_speedup"] = sp["min_speedup"]

        row = {
            "id": tid,
            "task_id": tid,
            "split": sp["split"],
            "track": track_name,
            "subtrack": sp["subtrack"],
            "operator": "numerical_opt",
            "engine_family": "engine1_frontier_numerical",
            "env_type": "NumericalOptLoopEnv",
            "lineage": LINEAGE,
            "language": sp["lang"],
            "source_language": sp["lang"],
            "oss_repo": prov["slug"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "upstream_source_files": prov["upstream_source_files"],
            "file_count": len(src_files),
            "dst_file_count": len(sp["gold"]),
            "workspace_bytes": src_bytes,
            "workspace_tar_sha256": src_sha,
            "provenance": [prov],
            "prompt": sp["prompt"],
            "verifier": {
                "kind": "numerical_opt_loop",
                "workspace_tar_gz": src_tar,
                "target_starter_tar_gz": dst_tar,
                "target_contract": sp["target_contract"],
                "required_source_copies": {},
                "public_cases": sp["public_cases"],
                "private_cases": sp["private_cases"],
                "numerical_opt": num_cfg,
            },
        }
        read_files = [f"dst://{k}" for k in sp["starter"].keys()]
        changed_gold = {
            f"dst://{k}": v
            for k, v in sp["gold"].items()
            if sp["starter"].get(k) != v
        }
        if not changed_gold:
            changed_gold = {f"dst://{k}": v for k, v in sp["gold"].items()}
        gold_plan, neg_plan = make_gold_and_neg_plans(
            read_files=read_files,
            gold_files=changed_gold,
            think_inspect=f"Inspect the multi-file `dst://` workspace for {sp['subtrack']} to understand the starter implementation and module boundaries.",
            think_design=sp["think_design"],
            think_verify="Run public tests to verify accuracy, diagnostic plots/metrics, and performance SLAs.",
            summary=sp["summary"],
        )
        used_repos.add(normalize_repo_url(slug))
        print(
            f"  [{track_tag.upper()} {idx:02d}/{total_in_track:02d}] {sp['split']:5s} {sp['lang']:6s} "
            f"{tid:48s} ({prov['license']}) RSS={rss_mib():.0f}MiB",
            flush=True,
        )
        return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def build_transform_record(
    *,
    sp: dict[str, Any],
    track_name: str,
    track_tag: str,
    idx: int,
    total_in_track: int,
    used_repos: set[str],
    out_dir: Path,
) -> dict[str, Any]:
    """Clone real OSS repo ephemerally, record live gold CLI outputs, construct TransformRepoEnv row & plans."""
    slug = sp["slug"]
    with clone_ephemeral_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov):
        src_files = collect_upstream_files(rdir, max_files=8, max_total_bytes=96_000, prefix="upstream/")
        for k, v in sp["starter"].items():
            src_files[f"starter/{k}"] = v.encode("utf-8")
        src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, out_dir, f"{track_tag}_{idx:02d}_{slug_id(slug)}_src")
        dst_tar, _dst_sha, _dst_bytes = write_artifact_tar_gz(sp["starter"], out_dir, f"{track_tag}_{idx:02d}_{slug_id(slug)}_dst")

        def _to_bytes(inp: Any) -> bytes:
            if sp.get("raw_stdin"):
                return str(inp).encode("utf-8")
            return json.dumps(inp, separators=(",", ":")).encode("utf-8")

        pub_cases = [
            observe_cli_case_live(sp["gold"], sp["contract"], stdin_bytes=_to_bytes(x), stdout_codec="json", out_dir=out_dir)
            for x in sp["pub_inputs"]
        ]
        priv_cases = [
            observe_cli_case_live(sp["gold"], sp["contract"], stdin_bytes=_to_bytes(x), stdout_codec="json", out_dir=out_dir)
            for x in sp["priv_inputs"]
        ]

        tid = f"s8w5a_{track_tag}_{sp['subtrack']}_{slug_id(slug)}"
        row = {
            "id": tid,
            "task_id": tid,
            "split": sp["split"],
            "track": track_name,
            "subtrack": sp["subtrack"],
            "operator": "futamura_f23_specialize",
            "engine_family": "engine1_frontier_einsum_codegen",
            "env_type": "TransformRepoEnv",
            "lineage": LINEAGE,
            "language": sp["lang"],
            "source_language": sp["lang"],
            "oss_repo": prov["slug"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "upstream_source_files": prov["upstream_source_files"],
            "file_count": len(src_files),
            "dst_file_count": len(sp["gold"]),
            "workspace_bytes": src_bytes,
            "workspace_tar_sha256": src_sha,
            "provenance": [prov],
            "prompt": sp["prompt"],
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_tar_gz": src_tar,
                "target_starter_tar_gz": dst_tar,
                "target_contract": sp["contract"],
                "required_source_copies": {},
                "public_cases": pub_cases,
                "private_cases": priv_cases,
            },
        }
        read_files = [f"dst://{k}" for k in sp["starter"].keys()]
        changed_gold = {
            f"dst://{k}": v
            for k, v in sp["gold"].items()
            if sp["starter"].get(k) != v
        }
        if not changed_gold:
            changed_gold = {f"dst://{k}": v for k, v in sp["gold"].items()}
        gold_plan, neg_plan = make_gold_and_neg_plans(
            read_files=read_files,
            gold_files=changed_gold,
            think_inspect=f"Inspect the multi-file `dst://` workspace for {sp['subtrack']} to understand the code-generator interfaces.",
            think_design=sp["think_design"],
            think_verify="Run public tests to verify exact tensor outputs and contraction cost / buffer bounds.",
            summary=sp["summary"],
        )
        used_repos.add(normalize_repo_url(slug))
        print(
            f"  [{track_tag.upper()} {idx:02d}/{total_in_track:02d}] {sp['split']:5s} {sp['lang']:6s} "
            f"{tid:48s} ({prov['license']}) RSS={rss_mib():.0f}MiB",
            flush=True,
        )
        return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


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

    rep_bucket: dict[str, set[str]] = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
    for rp in sorted(runs_dir.glob("*/report.json")):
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

    id_re = re.compile(r'"(?:id|task_id|_eval_id)"\s*:\s*"([^"]+)"')
    ws_re = re.compile(r'"(?:workspace_tar_sha256|sourceHash|artifact_sha256|source_sha256)"\s*:\s*"([^"]+)"')
    for pname, jfiles in sorted(pool_files.items()):
        bucket: dict[str, set[str]] = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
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
    *,
    global_index: dict[str, dict[str, set[str]]],
) -> dict[str, Any]:
    all_rows = [*train_rows, *dev_rows]
    ours = _bucket_from_rows(all_rows)
    tr_b = _bucket_from_rows(train_rows)
    dv_b = _bucket_from_rows(dev_rows)

    global_ov: dict[str, list[str]] = {"ids": [], "repo_urls": [], "workspace_hashes": [], "message_hashes": []}
    for pname, pb in global_index.items():
        for ax in ("ids", "repo_urls", "workspace_hashes", "message_hashes"):
            hits = sorted(ours[ax] & pb[ax])
            if hits:
                global_ov[ax].extend(f"{pname}:{h}" for h in hits[:10])

    td_ov = {ax: sorted(tr_b[ax] & dv_b[ax])[:10] for ax in ("ids", "repo_urls", "workspace_hashes", "message_hashes")}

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
        # Check ALL 4 tracks' prompts for ZERO algorithmic hints!
        if prompt:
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
    max_turns: int = 16,
    persist_artifacts_dir: Path | None = None,
) -> dict[str, Any]:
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
                if "submit" in step_spec:
                    res = env.step(str(step_spec["submit"]), thinking=thinking)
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
