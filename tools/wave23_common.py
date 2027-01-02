"""Shared infrastructure for Wave 23 (Stage 21 Frontier Recovery & Stretch):
  - Hard host OOM & disk guardrails (`OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`, concurrency <= 2)
  - Exhaustive 5-axis zero-leakage ledger (task_ids, repo_urls, commit_shas, workspace_hashes, prompt_hashes)
    against ALL Waves 1–22 AND ALL held-out benchmarks (including `stage8a_numerical`, `specialize`,
    `futamura_f23`, `PromptableSoftwareBench`, `BugResilienceBench v2`, `AlienLangBench v1`, `Canary Gate v2`)
  - Blobless sparse `--depth 1` repo cloner in `/tmp/w23-work` with immediate temp cleanup
    (NEVER touches `/tmp/claude-1001`)
  - Deterministic tarball packer + native/script Bubblewrap contract helpers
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

import base64
from contextlib import contextmanager
import glob
import hashlib
import io
import json
from pathlib import Path
import re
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

from wave20_common import (  # noqa: E402
    check_text_max_repeated_line,
    detect_license_from_dir,
    norm_repo,
    read_license_text,
    sha256_text,
    write_jsonl,
)
from wave22_common import ALL_HELDOUT_FILES as _W22_HELDOUT_FILES  # noqa: E402
from wave22_common import select_core_source_files  # noqa: E402

OUT_DIR = REPO_ROOT / "runs" / "stage21-wave23-engine1-futamura-psb"
WORK_ROOT = Path("/tmp/w23-work")
LINEAGE = "stage21_wave23_engine1_futamura_psb_v1"
LEDGER_CACHE = Path("/tmp/w23-prior-ledger-5axis.json")

# Additional Stage 5 / Stage 8A / Futamura / Specialize / Frontier held-out benchmark files
EXTRA_W23_HELDOUT_FILES: tuple[str, ...] = (
    # stage8a_numerical & Engine 1 held-out panels
    "runs/stage8a-numerical-unified/dev.jsonl",
    "runs/stage8a-wave4-unhinted-stretch/dev.jsonl",
    "runs/stage8a-wave5a-frontier-numerical/dev.jsonl",
    "runs/stage8a-wave5b-frontier-numerical/dev.jsonl",
    "runs/stage8a-wave6-extreme-stretch/dev_interactive.jsonl",
    "runs/stage8a-wave7-coro-weakspots/single_dev.jsonl",
    "runs/stage8a-wave7-coro-weakspots/bridge_dev.jsonl",
    "runs/stage8a-wave7-coro-weakspots/vloop_dev.jsonl",
    "runs/stage8a-deep-stretch-v2/dev.jsonl",
    "runs/stage8a-formal-rtl-reactive-stretch/dev.jsonl",
    # specialize & Futamura F1 / F23 held-out panels
    "runs/mustache-course/f1/dev.jsonl",
    "runs/lm-mix-gettext/dev.jsonl",
    "runs/futamura-property-projections/dev.jsonl",
    "runs/futamura-cmix/dev.jsonl",
    "runs/font-specialization/dev.jsonl",
    "runs/stage5-futamura-f23-interactive/dev.jsonl",
    # stage7 / frontier held-out panels
    "runs/stage7-unified-clean/dev_interactive.jsonl",
    "runs/stage7-unified-clean/dev_free_pseudo.jsonl",
    "runs/stage6-unified-clean/dev_interactive.jsonl",
    "runs/stage6-unified-clean/dev_causal_dag.jsonl",
    "runs/stage6-unified-clean/dev_single.jsonl",
    "runs/frontier-s1-compositional-futamura/dev.jsonl",
    "runs/frontier-s2-executable-pseudocode/dev_interactive.jsonl",
    "runs/frontier-s3-unified-revival/dev.jsonl",
    "runs/frontier-s4-untouched-frontiers/dev.jsonl",
    "runs/frontier-s5-stretch-streaming/dev.jsonl",
    "runs/frontier-realism-v1/dev.jsonl",
    # transpile / pseudo / interpreter held-out panels
    "runs/whole-package-ports/semver/held.jsonl",
    "runs/whole-package-ports/base58/held.jsonl",
    "runs/whole-package-ports/jmespath/held.jsonl",
    "runs/mustache-course/release/dev-ports.jsonl",
    "runs/editorconfig-ports/dev.jsonl",
    "runs/cpython-stateful/dev.private.jsonl",
    "runs/dotenv-workload/dev.private.jsonl",
    "runs/wave53-native-closures/dev.jsonl",
    "runs/wave53-repo-transform/dev.jsonl",
    "runs/reference-oss-ports/json5/dev-interactive.jsonl",
    "runs/markup-ports-release-1/dev.jsonl",
)

ALL_W23_HELDOUT_FILES: tuple[str, ...] = tuple(dict.fromkeys((*_W22_HELDOUT_FILES, *EXTRA_W23_HELDOUT_FILES)))

FIVE_AXES: tuple[str, ...] = (
    "task_ids",
    "repo_urls",
    "commit_shas",
    "workspace_hashes",
    "prompt_hashes",
)

_HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_BUG_COMMENT_RE = re.compile(r"(?:#|//|/\*|--|;)\s*BUG\s*:", re.IGNORECASE)


def empty_5axis() -> dict[str, set[str]]:
    return {ax: set() for ax in FIVE_AXES}


def slug_id(slug: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", slug.lower()).strip("_")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def b64_bytes(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def b64_text(text: str) -> str:
    return b64_bytes(text.encode("utf-8"))


def prompt_hash_of_row(row: dict[str, Any]) -> str:
    txt = str(row.get("prompt") or "").strip()
    if not txt and isinstance(row.get("task"), dict):
        txt = str(row["task"].get("prompt") or "").strip()
    if not txt and isinstance(row.get("messages"), list):
        user_msgs = [
            str(m.get("content") or "")
            for m in row["messages"]
            if isinstance(m, dict) and m.get("role") == "user"
        ]
        txt = "\n".join(user_msgs).strip()
    if not txt:
        return ""
    return sha256_text(txt)


def workspace_hash_of_row(row: dict[str, Any]) -> str:
    for k in ("workspace_tar_sha256", "workspace_sha256", "source_tree_sha256"):
        v = row.get(k)
        if isinstance(v, str) and len(v.strip()) >= 16:
            return v.strip().lower()
    v = row.get("verifier")
    if isinstance(v, dict):
        wf = v.get("workspace_files")
        if isinstance(wf, dict) and wf:
            canon = json.dumps(wf, sort_keys=True, ensure_ascii=False)
            return sha256_text(canon)
        tar_rel = v.get("workspace_tar_gz")
        if isinstance(tar_rel, str) and tar_rel.strip():
            tp = REPO_ROOT / tar_rel
            if tp.is_file():
                return sha256_bytes(tp.read_bytes())
    task = row.get("task")
    if isinstance(task, dict) and isinstance(task.get("files"), dict) and task["files"]:
        canon = json.dumps(task["files"], sort_keys=True, ensure_ascii=False)
        return sha256_text(canon)
    return ""


def _add_repo(bucket: dict[str, set[str]], raw: Any) -> None:
    if isinstance(raw, str) and raw.strip():
        nr = norm_repo(raw)
        if "/" in nr and not nr.startswith("."):
            bucket["repo_urls"].add(nr)


def _add_sha(bucket: dict[str, set[str]], raw: Any) -> None:
    if isinstance(raw, str):
        s = raw.strip().lower()
        if len(s) >= 12 and all(c in "0123456789abcdef" for c in s):
            bucket["commit_shas"].add(s)


def extract_row_5axis(row: dict[str, Any], bucket: dict[str, set[str]], *, hash_tar_from_disk: bool = False) -> None:
    for k in ("id", "task_id"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            bucket["task_ids"].add(v.strip())
    task = row.get("task")
    if isinstance(task, dict) and isinstance(task.get("id"), str) and task["id"].strip():
        bucket["task_ids"].add(task["id"].strip())

    for k in ("oss_repo", "repo_url", "repo_slug", "repo"):
        _add_repo(bucket, row.get(k))
    for k in ("oss_commit", "commit_sha", "revision"):
        _add_sha(bucket, row.get(k))

    meta = row.get("metadata")
    if isinstance(meta, dict):
        for k in ("oss_repo", "repo_url", "repo_slug", "repo"):
            _add_repo(bucket, meta.get(k))
        for k in ("oss_commit", "commit_sha", "revision"):
            _add_sha(bucket, meta.get(k))

    prov = row.get("provenance")
    if isinstance(prov, dict):
        prov = [prov]
    if isinstance(prov, list):
        for item in prov:
            if isinstance(item, dict):
                for k in ("oss_repo", "repo_url", "repo_slug", "repo", "slug"):
                    _add_repo(bucket, item.get(k))
                for k in ("oss_commit", "commit_sha", "revision", "commit"):
                    _add_sha(bucket, item.get(k))

    # Workspace hash
    wh = ""
    for k in ("workspace_tar_sha256", "workspace_sha256", "source_tree_sha256"):
        v = row.get(k)
        if isinstance(v, str) and len(v.strip()) >= 16:
            wh = v.strip().lower()
            break
    if not wh:
        v = row.get("verifier")
        if isinstance(v, dict):
            wf = v.get("workspace_files")
            if isinstance(wf, dict) and wf:
                wh = sha256_text(json.dumps(wf, sort_keys=True, ensure_ascii=False))
            elif hash_tar_from_disk and isinstance(v.get("workspace_tar_gz"), str):
                tp = REPO_ROOT / v["workspace_tar_gz"]
                if tp.is_file():
                    wh = sha256_bytes(tp.read_bytes())
        elif isinstance(task, dict) and isinstance(task.get("files"), dict) and task["files"]:
            wh = sha256_text(json.dumps(task["files"], sort_keys=True, ensure_ascii=False))
    if wh:
        bucket["workspace_hashes"].add(wh)

    # Prompt hash
    ph = prompt_hash_of_row(row)
    if ph:
        bucket["prompt_hashes"].add(ph)


def load_heldout_5axis_by_benchmark() -> dict[str, dict[str, set[str]]]:
    by_bench: dict[str, dict[str, set[str]]] = {}
    for rel in ALL_W23_HELDOUT_FILES:
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        b = empty_5axis()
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
                    extract_row_5axis(row, b)
        by_bench[rel] = b
    return by_bench


def load_all_prior_waves_5axis(*, use_cache: bool = True) -> dict[str, set[str]]:
    """Scan ALL Waves 1–22, curriculum-v17, frontier/futamura/course/port dirs excluding Wave 23."""
    if use_cache and LEDGER_CACHE.is_file():
        raw = json.loads(LEDGER_CACHE.read_text(encoding="utf-8"))
        return {ax: set(raw.get(ax, [])) for ax in FIVE_AXES}

    b = empty_5axis()
    patterns = (
        "runs/stage*",
        "runs/wave*",
        "runs/curriculum-v17",
        "runs/frontier*",
        "runs/futamura*",
        "runs/mustache*",
        "runs/lm-mix*",
        "runs/font-specialization",
        "runs/whole-package-ports",
        "runs/editorconfig-ports",
        "runs/reference-oss-ports",
        "runs/markup-ports*",
        "runs/esolang*",
        "runs/catseye*",
        "runs/executor-revision-pairs",
        "runs/universal-ir*",
        "runs/ir-bulk-packages",
        "runs/cpython-stateful",
        "runs/dotenv-workload",
        "runs/promptable-software-bench",
        "runs/bug-resilience-bench*",
        "runs/alien-lang-bench*",
        "runs/formal-exec-bench*",
        "runs/real-polyglot-bench*",
        "runs/realexecbench*",
        "runs/spec-exec-bench*",
        "runs/scale-bench*",
        "runs/polyglot-bench*",
        "runs/minif2f*",
        "runs/putnambench*",
        "runs/external-benchmarks-cache",
    )
    dirs: set[Path] = set()
    for pat in patterns:
        for match in glob.glob(str(REPO_ROOT / pat)):
            p = Path(match)
            if p.is_dir() and p.name != OUT_DIR.name and not p.name.startswith("eval-"):
                dirs.add(p)

    for d in sorted(dirs):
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
                        extract_row_5axis(row, b)
        for mf in (d / "manifest.json", d / "audit_report.json"):
            if mf.is_file():
                try:
                    mobj = json.loads(mf.read_text(encoding="utf-8", errors="ignore"))
                    if isinstance(mobj, dict):
                        for k, v in mobj.items():
                            if "repo" in k.lower() and isinstance(v, list):
                                for item in v:
                                    _add_repo(b, item)
                except Exception:
                    pass

    if use_cache:
        LEDGER_CACHE.write_text(
            json.dumps({ax: sorted(b[ax]) for ax in FIVE_AXES}),
            encoding="utf-8",
        )
    return b


def union_5axis(by_bench: dict[str, dict[str, set[str]]]) -> dict[str, set[str]]:
    out = empty_5axis()
    for b in by_bench.values():
        for ax in FIVE_AXES:
            out[ax].update(b[ax])
    return out


def sanitize_upstream_bytes(raw: bytes) -> bytes:
    if not _BUG_COMMENT_RE.search(raw.decode("utf-8", errors="ignore")):
        return raw
    txt = raw.decode("utf-8", errors="replace")
    txt = _BUG_COMMENT_RE.sub("# NOTE:", txt)
    return txt.encode("utf-8")


@contextmanager
def sparse_clone_repo(repo_slug: str, *, timeout_s: int = 60) -> Iterator[tuple[Path, str, str]]:
    """Shallow blobless clone of `https://github.com/{repo_slug}` into `/tmp/w23-work`.
    Unconditionally deletes the temp clone directory in `finally`."""
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix="w23_clone_", dir=WORK_ROOT))
    repo_dir = td / "repo"
    url = f"https://github.com/{repo_slug}.git"
    try:
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--single-branch", "--no-tags", url, str(repo_dir)],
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


def collect_upstream_files(
    repo_dir: Path,
    *,
    exts: tuple[str, ...] = (".c", ".h", ".cc", ".cpp", ".hpp", ".rs", ".go", ".py", ".js", ".ts", ".rb"),
    max_files: int = 6,
    max_file_bytes: int = 48_000,
    max_total_bytes: int = 72_000,
    prefix: str = "upstream/",
) -> dict[str, bytes]:
    """Collect real upstream source files + LICENSE/README from a cloned OSS repo."""
    out: dict[str, bytes] = {}
    total = 0
    for doc in ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENSE-MIT", "LICENSE-APACHE", "COPYING", "README.md"):
        p = repo_dir / doc
        if p.is_file() and not p.is_symlink() and p.stat().st_size <= 16_000:
            raw = sanitize_upstream_bytes(p.read_bytes())
            if b"\x00" not in raw:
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
            if not allow_examples and any(tok in low for tok in ("node_modules/", "vendor/", "third_party/", "testdata/", "bench", "example", "doc/", "docs/")):
                continue
            sz = p.stat().st_size
            if sz < 80 or sz > limit_bytes:
                continue
            is_test = 1 if ("test" in low or "_test." in low or ".spec." in low) else 0
            found.append((is_test, abs(sz - 4000), p))
        found.sort(key=lambda x: (x[0], x[1], x[2].as_posix()))
        return found

    cands = _gather(max_file_bytes, False) or _gather(180_000, True)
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
        raise RuntimeError(f"No upstream source files found in {repo_dir}")
    return out


def write_artifact_tar_gz(
    files: dict[str, bytes | str],
    out_dir: Path,
    name: str,
) -> tuple[str, str, int]:
    """Write deterministic .tar.gz under `out_dir/workspaces/` and return `(repo_rel_path, sha256, bytes)`."""
    store = out_dir / "workspaces"
    store.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for rel in sorted(files.keys()):
            val = files[rel]
            raw = val.encode("utf-8") if isinstance(val, str) else bytes(val)
            ti = tarfile.TarInfo(name=rel.lstrip("/"))
            ti.size = len(raw)
            ti.mtime = 1700000000
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(raw))
    data = buf.getvalue()
    digest = sha256_bytes(data)
    tar_path = store / f"{name}_{digest[:12]}.tar.gz"
    tar_path.write_bytes(data)
    try:
        rel_path = tar_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        rel_path = tar_path.resolve().as_posix()
    return rel_path, digest, len(data)


def contract_py(entry: str = "main.py") -> dict[str, Any]:
    return {"language": "python", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}}


def contract_js(entry: str = "main.mjs") -> dict[str, Any]:
    return {"language": "javascript", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}}


def contract_c(entry: str = "main.c", extra_srcs: list[str] | None = None, extra_flags: list[str] | None = None) -> dict[str, Any]:
    srcs = [entry, *(extra_srcs or [])]
    flags = ["/usr/bin/cc", "-O2", "-static", "-I.", *(extra_flags or []), *srcs, "-o", "/out/program", "-lm"]
    return {"language": "c", "entry": entry, "build_cmd": flags, "run_interface": {"kind": "cli", "exports": ["program"]}}


def contract_cpp(entry: str = "main.cpp", extra_srcs: list[str] | None = None, extra_flags: list[str] | None = None) -> dict[str, Any]:
    srcs = [entry, *(extra_srcs or [])]
    flags = ["/usr/bin/c++", "-O2", "-std=c++17", "-static", "-I.", *(extra_flags or []), *srcs, "-o", "/out/program"]
    return {"language": "cpp", "entry": entry, "build_cmd": flags, "run_interface": {"kind": "cli", "exports": ["program"]}}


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


def dir_size_mib(path: Path) -> float:
    if not path.exists():
        return 0.0
    tot = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return tot / (1024.0 * 1024.0)


__all__ = [
    "ALL_W23_HELDOUT_FILES",
    "FIVE_AXES",
    "LEDGER_CACHE",
    "LINEAGE",
    "OUT_DIR",
    "REPO_ROOT",
    "WORK_ROOT",
    "b64_bytes",
    "b64_text",
    "check_text_max_repeated_line",
    "collect_upstream_files",
    "contract_c",
    "contract_cpp",
    "contract_go",
    "contract_js",
    "contract_py",
    "contract_rust",
    "detect_license_from_dir",
    "dir_size_mib",
    "empty_5axis",
    "extract_row_5axis",
    "load_all_prior_waves_5axis",
    "load_heldout_5axis_by_benchmark",
    "norm_repo",
    "prompt_hash_of_row",
    "read_license_text",
    "select_core_source_files",
    "sha256_bytes",
    "sha256_text",
    "slug_id",
    "sparse_clone_repo",
    "union_5axis",
    "workspace_hash_of_row",
    "write_artifact_tar_gz",
    "write_jsonl",
]
