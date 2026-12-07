"""Strictly single-process, low-RAM shared utilities for Stage 6.5 Stretch Phase 2.

CRITICAL SYSTEM SAFETY GUARDRAILS:
  - Strictly sequential execution (--workers 1, zero ThreadPool/ProcessPool for git/builds/browsers).
  - OMP_NUM_THREADS=1, CARGO_BUILD_JOBS=1, MAKEFLAGS=-j1, GOMAXPROCS=1 on all subprocesses.
  - Ephemeral shallow cloning (--depth 50) under `runs/stage6-stretch-visual-healing/_work/`
    with IMMEDIATE `shutil.rmtree` cleanup in `finally:` after every single repository.
  - BrowserUiLoopEnv / Chrome instances ALWAYS closed cleanly in `with ... as env:` after every task.
  - Global 4-axis zero-leakage audit across `stage6-unified-clean`, `stage6-stretch-polyglot-paradigm`,
    all Stage 6 batches, `specialist-inputs.json`, `eval-stage5-operators.py`,
    `real-polyglot-bench-v2`, `wave30*`, `wave31*`, `wave48*`, `wave52*`, `wave54*`, `wave55*`,
    `stage5-*`, and `frontier-*`.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_realism.common import (  # noqa: E402
    BUG_COMMENT_RE,
    MAX_CTX,
    MODEL_NAME,
    STRICT_PERMISSIVE_LICENSES,
    _collect_segments,
    _detect_strict_license,
    _extract_repo_urls_from_row,
    _row_message_hash,
    _row_workspace_hash,
    _step_from_spec,
    audit_no_bug_comments,
    b64_bytes,
    b64_text,
    sha256_bytes,
    sha256_file,
    write_jsonl,
)
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402
from tinker_multimodal.no_crutch_env import NoCrutchTransformEnv  # noqa: E402
from tinker_multimodal.transform_env import TransformRepoEnv  # noqa: E402
from tinker_multimodal.ui_interaction_env import BrowserUiLoopEnv  # noqa: E402

OUT_DIR = REPO_ROOT / "runs/stage6-stretch-visual-healing"
WORK_DIR = OUT_DIR / "_work"
WORKSPACES_DIR = OUT_DIR / "workspaces"
CHECKPOINTS_DIR = OUT_DIR / "checkpoints"
SCREENSHOTS_DIR = OUT_DIR / "screenshots"
TARGETS_DIR = OUT_DIR / "targets"
LINEAGE = "stage6_stretch_visual_healing_v1"

SKIP_PACK_DIRS: frozenset[str] = frozenset({
    ".git", ".github", ".gitlab", ".circleci", "__pycache__", "node_modules",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".venv", "venv",
    "target", "build", "dist", ".eggs", ".next", ".nuxt", "coverage",
    "_build", "_opam", "ebin", ".rebar3", "_checkouts", "vendor",
})

# Known upstream GitHub rename aliases (normalized lowercase github.com/owner/repo)
REPO_ALIASES: dict[str, str] = {
    "github.com/isaacs/ini": "github.com/npm/ini",
    "github.com/tj/commander.js": "github.com/commander/commander.js",
    "github.com/atlassian/commonmark-java": "github.com/commonmark/commonmark-java",
    "github.com/flori/json": "github.com/ruby/json",
    "github.com/seattlerb/minitest": "github.com/minitest/minitest",
    "github.com/vlucas/phpdotenv": "github.com/phpdotenv/phpdotenv",
    "github.com/bobthecow/mustache.php": "github.com/mustache/mustache.php",
    "github.com/onqtam/doctest": "github.com/doctest/doctest",
    "github.com/miloyip/rapidjson": "github.com/tencent/rapidjson",
    "github.com/philsquared/catch": "github.com/catchorg/catch2",
    "github.com/boltdb/bolt": "github.com/etcd-io/bbolt",
    "github.com/sdispater/tomlkit": "github.com/python-poetry/tomlkit",
    "github.com/willmcgugan/rich": "github.com/textualize/rich",
    "github.com/faiface/beep": "github.com/gopxl/beep",
    "github.com/knsv/mermaid": "github.com/mermaid-js/mermaid",
    "github.com/chjj/marked": "github.com/markedjs/marked",
    "github.com/oliver-moran/jimp": "github.com/jimp-dev/jimp",
    "github.com/aio-libs/aiosqlite": "github.com/omnilib/aiosqlite",
    "github.com/bmatcuk/doublestar": "github.com/bmatcuk/doublestar",
    "github.com/minitar/minitar": "github.com/halostatue/minitar",
    "github.com/configobj/configobj": "github.com/diffsk/configobj",
    "github.com/sindresorhus/write-file-atomic": "github.com/npm/write-file-atomic",
    "github.com/isaacs/node-tar": "github.com/isaacs/node-tar",
    "github.com/mathiasbynens/he": "github.com/mathiasbynens/he",
}


def low_ram_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a single-threaded, low-RAM subprocess environment with full toolchain PATH."""
    home = str(Path.home())
    env = dict(os.environ)
    preferred = [
        f"{home}/.local/bin",
        f"{home}/.local/go/bin",
        f"{home}/.nix-profile/bin",
        "/usr/local/bin",
        "/usr/bin",
        "/bin",
    ]
    existing = env.get("PATH", "")
    parts = [p for p in preferred if p]
    for p in existing.split(":"):
        if p and p not in parts:
            parts.append(p)
    env["PATH"] = ":".join(parts)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["CARGO_BUILD_JOBS"] = "1"
    env["MAKEFLAGS"] = "-j1"
    env["GOMAXPROCS"] = "1"
    env["RAYON_NUM_THREADS"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_ASKPASS"] = "true"
    if extra:
        env.update(extra)
    return env


def ensure_output_dirs(out_dir: Path = OUT_DIR) -> tuple[Path, Path, Path]:
    work = out_dir / "_work"
    ws = out_dir / "workspaces"
    ckpts = out_dir / "checkpoints"
    for d in (out_dir, work, ws, ckpts, out_dir / "screenshots", out_dir / "targets"):
        d.mkdir(parents=True, exist_ok=True)
    return work, ws, ckpts


@contextmanager
def make_work_tempdir(prefix: str = "s6vh_", *, out_dir: Path = OUT_DIR) -> Iterator[Path]:
    work = out_dir / "_work"
    work.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=prefix, dir=str(work)))
    try:
        yield td
    finally:
        shutil.rmtree(td, ignore_errors=True)


def normalize_repo_canon(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if not s:
        return ""
    s = re.sub(r"^(?:git\+)?https?://(?:www\.)?", "", s)
    s = re.sub(r"^git@github\.com:", "github.com/", s)
    s = re.sub(r"\.git$", "", s)
    s = s.strip("/")
    if not s:
        return ""
    if "/" in s and not s.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
        parts = [p for p in s.split("/") if p]
        if len(parts) >= 2:
            s = f"github.com/{parts[0]}/{parts[1]}"
    else:
        parts = [p for p in s.split("/") if p]
        if len(parts) >= 3 and parts[0] == "github.com":
            s = f"github.com/{parts[1]}/{parts[2]}"
    return REPO_ALIASES.get(s, s)


def extract_all_repos_from_row(row: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for u in _extract_repo_urls_from_row(row):
        c = normalize_repo_canon(u)
        if c:
            out.add(c)
    for container in (row, row.get("metadata"), row.get("meta"), row.get("task"), row.get("provenance")):
        if isinstance(container, dict):
            for k in ("oss_repo", "oss_url", "repo_url", "repo", "slug", "source_repo"):
                if container.get(k):
                    c = normalize_repo_canon(container[k])
                    if c:
                        out.add(c)
        elif isinstance(container, list):
            for item in container:
                if isinstance(item, dict):
                    for k in ("oss_repo", "oss_url", "repo_url", "repo", "slug", "source_repo"):
                        if item.get(k):
                            c = normalize_repo_canon(item[k])
                            if c:
                                out.add(c)
    return out


def extract_all_ws_hashes_from_row(row: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    wh = _row_workspace_hash(row)
    if wh:
        out.add(str(wh).strip().lower())
    for container in (row, row.get("verifier")):
        if isinstance(container, dict):
            for k in ("workspace_tar_sha256", "workspace_sha256", "src_sha256", "sourceHash"):
                if container.get(k):
                    out.add(str(container[k]).strip().lower())
    return out


def _collect_pool_paths(own_out_dir: Path = OUT_DIR) -> dict[str, list[Path]]:
    """Enumerate ALL external pools required for 4-axis zero-leakage auditing."""
    own_resolved = own_out_dir.resolve()
    pools: dict[str, list[Path]] = {}

    named_dirs = [
        "stage6-unified-clean",
        "stage6-stretch-polyglot-paradigm",
        "stage6-rehab-clean",
        "frontier-realism-v1",
        "frontier-realism-v2-scale",
        "frontier-realism-v2-systems",
        "frontier-scale-bigstep-megarepo",
        "factory-oss-scale-v1",
        "real-polyglot-bench-v2",
        "stage6-frontier-higher-order",
    ]
    for name in named_dirs:
        d = REPO_ROOT / "runs" / name
        if d.is_dir() and d.resolve() != own_resolved:
            files = sorted(p for p in d.glob("*.jsonl") if p.is_file())
            if files:
                pools[name] = files

    for pat in (
        "wave30*", "wave31*", "wave48*", "wave52*", "wave54*", "wave55*",
        "stage5-*", "stage6-stretch*", "frontier-s1*", "frontier-s2*",
        "frontier-s3*", "frontier-s4*", "frontier-s5*",
    ):
        for d in sorted((REPO_ROOT / "runs").glob(pat)):
            if d.is_dir() and d.resolve() != own_resolved and d.name not in pools:
                files = sorted(p for p in d.glob("*.jsonl") if p.is_file())
                if files:
                    pools[d.name] = files

    mp = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
    if mp.is_file():
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        sp_files: list[Path] = []
        for pools_d in manifest.get("specialists", {}).values():
            for items in pools_d.values():
                for it in items:
                    p = REPO_ROOT / it["path"]
                    if p.is_file() and p.resolve().parent != own_resolved:
                        sp_files.append(p)
        if sp_files:
            pools["specialist_inputs"] = sorted(set(sp_files))

    return pools


def load_excluded_repos(*, own_out_dir: Path = OUT_DIR) -> set[str]:
    """Repo-URL exclusion set across ALL external pools + eval-stage5-operators.py."""
    excl: set[str] = set()
    pools = _collect_pool_paths(own_out_dir=own_out_dir)
    seen_files: set[Path] = set()
    for files in pools.values():
        for jf in files:
            if jf in seen_files or jf.name == "teacher.jsonl":
                continue
            seen_files.add(jf)
            for line in jf.open(encoding="utf-8", errors="replace"):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                excl.update(extract_all_repos_from_row(r))

    try:
        spec = importlib.util.spec_from_file_location("eval_s5_s6vh", REPO_ROOT / "tools/eval-stage5-operators.py")
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            eval_tasks = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize"])[0]
            for t in eval_tasks:
                excl.update(extract_all_repos_from_row(t))
    except Exception:
        pass
    return excl


def audit_four_axis_zero_leakage(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    *,
    own_out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    """Global 4-axis zero-leakage audit (id, repo_url+aliases, workspace_sha256, message_sha256)."""

    def _index_rows(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        b: dict[str, set[str]] = {
            "ids": set(),
            "repo_urls": set(),
            "workspace_hashes": set(),
            "message_hashes": set(),
        }
        for r in rows:
            for k in ("id", "task_id", "_eval_id", "parent_task_id"):
                if r.get(k):
                    b["ids"].add(str(r[k]))
            b["repo_urls"].update(extract_all_repos_from_row(r))
            b["workspace_hashes"].update(extract_all_ws_hashes_from_row(r))
            mh = _row_message_hash(r)
            if mh:
                b["message_hashes"].add(mh)
        return b

    tr_idx = _index_rows(train_rows)
    dv_idx = _index_rows(dev_rows)
    tc_idx = _index_rows(teacher_rows)

    all_new = {
        axis: tr_idx[axis] | dv_idx[axis] | tc_idx[axis]
        for axis in ("ids", "repo_urls", "workspace_hashes", "message_hashes")
    }

    teacher_dev_overlaps = {
        "id_overlap": sorted(tc_idx["ids"] & dv_idx["ids"]),
        "repo_url_overlap": sorted(tc_idx["repo_urls"] & dv_idx["repo_urls"]),
    }
    train_dev_overlaps = {
        "id_overlap": sorted(tr_idx["ids"] & dv_idx["ids"]),
        "repo_url_overlap": sorted(tr_idx["repo_urls"] & dv_idx["repo_urls"]),
        "workspace_hash_overlap": sorted(tr_idx["workspace_hashes"] & dv_idx["workspace_hashes"]),
        "message_hash_overlap": sorted(tr_idx["message_hashes"] & dv_idx["message_hashes"]),
    }

    pools = _collect_pool_paths(own_out_dir=own_out_dir)
    external_buckets: dict[str, dict[str, set[str]]] = {}
    for pname, files in sorted(pools.items()):
        b: dict[str, set[str]] = {
            "ids": set(),
            "repo_urls": set(),
            "workspace_hashes": set(),
            "message_hashes": set(),
        }
        for jf in files:
            for line in jf.open(encoding="utf-8", errors="replace"):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                for k in ("id", "task_id", "_eval_id", "parent_task_id"):
                    if r.get(k):
                        b["ids"].add(str(r[k]))
                b["repo_urls"].update(extract_all_repos_from_row(r))
                b["workspace_hashes"].update(extract_all_ws_hashes_from_row(r))
                mh = _row_message_hash(r)
                if mh:
                    b["message_hashes"].add(mh)
        external_buckets[pname] = b

    try:
        spec = importlib.util.spec_from_file_location("eval_s5_audit_vh", REPO_ROOT / "tools/eval-stage5-operators.py")
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            eval_tasks = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize"])[0]
            external_buckets["eval_stage5_operators"] = _index_rows(eval_tasks)
    except Exception:
        pass

    per_pool: dict[str, Any] = {}
    totals = {"ids": 0, "repo_urls": 0, "workspace_hashes": 0, "message_hashes": 0}
    overlaps = {"ids": [], "repo_urls": [], "workspace_hashes": [], "message_hashes": []}
    for pname, bucket in sorted(external_buckets.items()):
        p_ov = {axis: sorted(all_new[axis] & bucket[axis]) for axis in totals}
        per_pool[pname] = {
            "checked": {axis: len(bucket[axis]) for axis in totals},
            "overlaps": {axis: len(p_ov[axis]) for axis in totals},
        }
        for axis in totals:
            totals[axis] += len(bucket[axis])
            if p_ov[axis]:
                overlaps[axis].extend([f"{pname}:{x}" for x in p_ov[axis][:5]])

    passed = (
        all(len(v) == 0 for v in train_dev_overlaps.values())
        and all(len(v) == 0 for v in teacher_dev_overlaps.values())
        and all(len(v) == 0 for v in overlaps.values())
    )
    return {
        "passed": passed,
        "train_repos_count": len(tr_idx["repo_urls"]),
        "dev_repos_count": len(dv_idx["repo_urls"]),
        "train_dev_overlaps": {k: len(v) for k, v in train_dev_overlaps.items()},
        "train_dev_overlap_examples": train_dev_overlaps,
        "teacher_dev_overlaps": {k: len(v) for k, v in teacher_dev_overlaps.items()},
        "global_checked_totals": totals,
        "global_overlaps": {k: len(v) for k, v in overlaps.items()},
        "global_overlap_examples": overlaps,
        "pools_checked": len(per_pool),
        "per_pool": per_pool,
    }


def detect_permissive_license_extended(repo_dir: Path) -> str | None:
    """Detect strict permissive license across standard files + package.json/composer.json/pyproject.toml."""
    lic = _detect_strict_license(repo_dir)
    if lic in STRICT_PERMISSIVE_LICENSES:
        return lic
    extra_names = (
        "BSDL", "LICENSE.txt", "LICENSE.md", "LICENSE.rst", "LICENSE.MIT",
        "LICENSE-APACHE", "LICENSE-MIT", "LICENSE-BSD", "COPYING", "COPYING.md",
        "LICENCE", "LICENCE.txt", "LICENCE.md", "UNLICENSE", "composer.json",
        "package.json", "pyproject.toml", "setup.cfg",
    )
    for name in extra_names:
        p = repo_dir / name
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")[:20000]
        low = txt.lower()
        if name in ("composer.json", "package.json"):
            try:
                cl = json.loads(txt).get("license")
                if isinstance(cl, list):
                    cl = cl[0] if cl else ""
                cl_s = str(cl or "").strip()
                if cl_s in STRICT_PERMISSIVE_LICENSES:
                    return cl_s
            except Exception:
                pass
        if "the unlicense" in low or "unlicense.org" in low:
            return "Unlicense"
        if "creative commons zero" in low or "cc0 1.0" in low:
            return "CC0-1.0"
        if "zlib license" in low:
            return "Zlib"
        if "apache license" in low and "2.0" in low:
            return "Apache-2.0"
        if "permission to use, copy, modify, and/or distribute this software" in low:
            return "ISC"
        if "permission is hereby granted, free of charge" in low:
            return "MIT"
        if "redistribution and use in source and binary forms" in low:
            if "neither the name of" in low:
                return "BSD-3-Clause"
            return "BSD-2-Clause"
    return None


@contextmanager
def clone_repo_ephemeral(
    slug: str,
    *,
    depth: int = 50,
    timeout_s: int = 90,
    out_dir: Path = OUT_DIR,
) -> Iterator[tuple[Path, dict[str, str]]]:
    """Shallow-clone (--depth 50) a single repo into `_work/` and IMMEDIATELY `shutil.rmtree` it on exit."""
    work, _, _ = ensure_output_dirs(out_dir)
    safe_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", slug)
    dest = Path(tempfile.mkdtemp(prefix=f"clone_{safe_slug}_", dir=str(work)))
    git_url = f"https://github.com/{slug}.git"
    env = low_ram_env()
    try:
        cmd = ["git", "clone", "--quiet", "--no-tags", "--single-branch"]
        if depth > 0:
            cmd.extend(["--depth", str(depth)])
        cmd.extend([git_url, str(dest)])
        subprocess.run(cmd, check=True, timeout=timeout_s, env=env, capture_output=True)

        resolved_sha = subprocess.check_output(
            ["git", "-C", str(dest), "rev-parse", "HEAD"],
            text=True,
            timeout=15,
            env=env,
        ).strip()
        lic = detect_permissive_license_extended(dest)
        if lic not in STRICT_PERMISSIVE_LICENSES:
            raise RuntimeError(f"Repository {slug} license {lic!r} is NOT strictly permissive")

        prov = {
            "repo": f"https://github.com/{slug}",
            "slug": slug,
            "revision": resolved_sha,
            "license": lic,
        }
        yield dest, prov
    finally:
        shutil.rmtree(dest, ignore_errors=True)


def dir_has_bug_comment(root_dir: Path) -> str | None:
    """Return the first relative path matching BUG_COMMENT_RE in root_dir, or None if clean."""
    for root, dirs, filenames in os.walk(root_dir, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_PACK_DIRS)
        for fn in sorted(filenames):
            p = Path(root) / fn
            if p.is_symlink() or not p.is_file():
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if sz > 2 * 1024 * 1024:
                continue
            raw = p.read_bytes()
            if b"\x00" in raw[:4096]:
                continue
            txt = raw.decode("utf-8", errors="ignore")
            if BUG_COMMENT_RE.search(txt):
                return p.relative_to(root_dir).as_posix()
    return None


def file_map_has_bug_comment(file_map: dict[str, str]) -> str | None:
    for rel, txt in sorted(file_map.items()):
        if BUG_COMMENT_RE.search(str(txt)):
            return rel
    return None


def audit_no_bug_comments_extended(
    out_dir: Path,
    all_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit `.tar.gz` workspaces, `workspace_files_gz_b64`, `workspace_files`, and all messages for BUG comments."""
    base = audit_no_bug_comments(out_dir)
    hits: list[str] = list(base.get("matches") or [])
    gz_checked = 0
    gz_files_checked = 0
    msgs_checked = 0

    for r in all_rows:
        v = r.get("verifier") or {}
        gz_b64 = v.get("workspace_files_gz_b64") or r.get("workspace_files_gz_b64")
        if isinstance(gz_b64, str) and gz_b64.strip():
            gz_checked += 1
            fmap = json.loads(gzip.decompress(base64.b64decode(gz_b64)).decode("utf-8"))
            for rel, content in fmap.items():
                gz_files_checked += 1
                if BUG_COMMENT_RE.search(str(content)):
                    hits.append(f"{r.get('id')}:gz:{rel}")
        wf = v.get("workspace_files") or r.get("workspace_files")
        if isinstance(wf, dict):
            for rel, content in wf.items():
                gz_files_checked += 1
                if BUG_COMMENT_RE.search(str(content)):
                    hits.append(f"{r.get('id')}:wf:{rel}")
        if BUG_COMMENT_RE.search(str(r.get("prompt") or "")):
            hits.append(f"{r.get('id')}:prompt")
        for m in r.get("messages") or []:
            msgs_checked += 1
            if BUG_COMMENT_RE.search(json.dumps(m, ensure_ascii=False)):
                hits.append(f"{r.get('id')}:row_message")
                break

    for tr in teacher_rows:
        for m in tr.get("messages") or []:
            msgs_checked += 1
            if BUG_COMMENT_RE.search(json.dumps(m, ensure_ascii=False)):
                hits.append(f"{tr.get('id')}:teacher_message")
                break

    return {
        "passed": len(hits) == 0,
        "archives_checked": int(base.get("archives_checked", 0)),
        "files_checked": int(base.get("files_checked", 0)) + gz_files_checked,
        "gz_workspaces_checked": gz_checked,
        "messages_checked": msgs_checked,
        "matches": hits[:20],
        "match_count": len(hits),
    }


def count_tree_scale(ws: Path) -> tuple[int, int]:
    count = 0
    total = 0
    for root, dirs, filenames in os.walk(ws, followlinks=False):
        dirs[:] = [d for d in dirs if d not in SKIP_PACK_DIRS]
        for fn in filenames:
            p = Path(root) / fn
            if p.is_symlink() or not p.is_file():
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            count += 1
            total += sz
    return count, total


def trim_huge_non_source_blobs(ws: Path, protect_paths: set[str], max_total_bytes: int = 20 * 1024 * 1024) -> None:
    files: list[tuple[int, Path, str]] = []
    total = 0
    for root, dirs, filenames in os.walk(ws, followlinks=False):
        dirs[:] = [d for d in dirs if d not in SKIP_PACK_DIRS]
        for fn in filenames:
            p = Path(root) / fn
            if p.is_symlink() or not p.is_file():
                continue
            sz = p.stat().st_size
            rel = p.relative_to(ws).as_posix()
            total += sz
            files.append((sz, p, rel))
    if total <= max_total_bytes:
        return
    code_exts = {
        ".py", ".go", ".rb", ".php", ".js", ".mjs", ".cjs", ".ts", ".mts",
        ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".html", ".css", ".svg",
        ".glsl", ".vert", ".frag", ".cmake", ".mk",
    }
    for sz, p, rel in sorted(files, reverse=True):
        if total <= max_total_bytes:
            break
        if rel in protect_paths or sz < 256 * 1024:
            continue
        if p.suffix.lower() in code_exts:
            continue
        try:
            p.unlink()
            total -= sz
        except OSError:
            pass


def pack_dir_to_workspace_tar_gz(
    task_id: str,
    src_dir: Path,
    *,
    out_dir: Path = OUT_DIR,
    max_file_bytes: int = 12 * 1024 * 1024,
) -> tuple[str, str, int, int]:
    """Pack a directory tree cleanly into deterministic `workspaces/<task_id>.tar.gz`."""
    ws_dir = out_dir / "workspaces"
    ws_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id) + ".tar.gz"
    tar_path = ws_dir / safe_name
    file_count = 0
    total_bytes = 0
    entries: list[tuple[str, Path]] = []
    for root, dirs, filenames in os.walk(src_dir, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_PACK_DIRS)
        for fn in sorted(filenames):
            p = Path(root) / fn
            if p.is_symlink() or not p.is_file():
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if sz > max_file_bytes:
                continue
            rel = p.relative_to(src_dir).as_posix()
            entries.append((rel, p))
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
        for rel, p in entries:
            raw = p.read_bytes()
            st_mode = p.stat().st_mode & 0o777
            mode = 0o755 if (st_mode & 0o111) else 0o644
            info = tarfile.TarInfo(name=rel)
            info.size = len(raw)
            info.mode = mode
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(raw))
            file_count += 1
            total_bytes += len(raw)
    return tar_path.relative_to(REPO_ROOT).as_posix(), sha256_file(tar_path), file_count, total_bytes


def pack_file_map_gz_b64(file_map: dict[str, str]) -> tuple[str, str, int, int]:
    """Deterministically gzip+base64 encode a multi-file workspace dict for BrowserUiLoopEnv."""
    canon = json.dumps(file_map, sort_keys=True, ensure_ascii=False).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        gz.write(canon)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, sha256_bytes(b64.encode("utf-8")), len(file_map), len(canon)


def append_jsonl_checkpoint(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def load_jsonl_checkpoint(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.open(encoding="utf-8", errors="replace"):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def run_env_episode_local(
    env_cls: type,
    row: dict[str, Any],
    plan_steps: list[dict[str, Any]],
    *,
    store: Path | None = None,
    expect_pass: bool = True,
    max_turns: int = 40,
    out_dir: Path = OUT_DIR,
    persistent_artifact_dir: Path | None = None,
) -> dict[str, Any]:
    """Run LargeRepoExecLoopEnv / NoCrutchTransformEnv / BrowserUiLoopEnv LIVE sequentially."""
    env_updates = low_ram_env()
    for k in ("PATH", "OMP_NUM_THREADS", "CARGO_BUILD_JOBS", "MAKEFLAGS", "GOMAXPROCS"):
        os.environ[k] = env_updates[k]

    if classify_interactive_env(row) is None:
        raise RuntimeError(f"{row['id']}: classify_interactive_env(row) returned None!")

    @contextmanager
    def _art_ctx() -> Iterator[Path]:
        if persistent_artifact_dir is not None:
            persistent_artifact_dir.mkdir(parents=True, exist_ok=True)
            yield persistent_artifact_dir
        else:
            with make_work_tempdir("env_", out_dir=out_dir) as td:
                yield td

    with _art_ctx() as art_dir:
        kw: dict[str, Any] = {
            "artifact_dir": art_dir,
            "max_turns": max_turns,
            "obs_role": "tool",
        }
        if issubclass(env_cls, BrowserUiLoopEnv):
            kw["image_part_type"] = "image_path"
            kw["file_prefix"] = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(row["id"]))
        if store is not None and issubclass(env_cls, TransformRepoEnv):
            kw["repo_store"] = store

        with env_cls(row, **kw) as env:
            if not issubclass(env_cls, BrowserUiLoopEnv):
                env.reset()
            initial_prompt = str(env.messages[0]["content"]) if env.messages else ""
            final_res = None
            last_test_res = None
            first_test_res = None
            for idx, step_spec in enumerate(plan_steps, 1):
                res, is_final = _step_from_spec(env, step_spec, row["id"], idx)
                if res.tool_name in ("repo.run_test", "repo.run_self_test"):
                    if first_test_res is None:
                        first_test_res = res.tool_result
                    last_test_res = res.tool_result
                if is_final:
                    final_res = res
                    break
            if final_res is None:
                raise RuntimeError(f"{row['id']}: plan_steps did not include a final submit step")
            passed = bool(final_res.passed)
            if expect_pass and not passed:
                raise RuntimeError(
                    f"{row['id']}: expected PASS but got FAIL (reason={final_res.metrics.get('reason')}, "
                    f"metrics={json.dumps(final_res.metrics, default=str)[:800]})"
                )
            if not expect_pass and passed:
                raise RuntimeError(f"{row['id']}: negative control unexpectedly PASSED!")

            segments, loops = _collect_segments(env)
            tel: dict[str, Any] = {}
            if hasattr(env, "streaming_telemetry"):
                tel.update(env.streaming_telemetry())
            if hasattr(env, "self_test_telemetry"):
                tel.update(env.self_test_telemetry())
            if hasattr(env, "navigation_metrics"):
                for k, v in env.navigation_metrics().items():
                    tel.setdefault(k, v)
            tel["total_turns"] = int(env.turn)
            tel["handover_count"] = int(getattr(env, "_context_resets", 0))
            if issubclass(env_cls, BrowserUiLoopEnv):
                tel["screenshots"] = len(getattr(env, "screenshot_paths", []))
                tel["edited_files"] = sorted(getattr(env, "_edited_files", set()))
                if "ssim" in final_res.metrics:
                    tel["ssim"] = final_res.metrics["ssim"]
            return {
                "passed": passed,
                "score": float(final_res.reward),
                "reason": final_res.metrics.get("reason"),
                "metrics": final_res.metrics,
                "first_test": first_test_res,
                "last_test": last_test_res,
                "telemetry": tel,
                "segments": segments,
                "loops": loops,
                "initial_prompt": initial_prompt,
            }


def observe_cli_case_local(
    target_files: dict[str, str | bytes],
    target_contract: dict[str, Any],
    *,
    argv: list[str] | None = None,
    stdin_bytes: bytes = b"",
    files: dict[str, bytes] | None = None,
    directories: list[str] | None = None,
    sqlite_databases: list[str] | None = None,
    stdout_codec: str | None = "json",
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    """Run candidate inside Bubblewrap via transform_cli.observe using `_work/`."""
    from tinker_multimodal import transform_cli, transform_script

    with make_work_tempdir("obs_", out_dir=out_dir) as td:
        root = td / "target"
        root.mkdir()
        for rel, content in target_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, (bytes, bytearray)):
                p.write_bytes(bytes(content))
            else:
                p.write_text(str(content), encoding="utf-8")
        if target_contract.get("build_cmd"):
            program = transform_cli.build_native(root, target_contract)
        else:
            program = transform_script.prepare(root, target_contract)
        case: dict[str, Any] = {
            "argv": list(argv or []),
            "stdin": b64_bytes(stdin_bytes),
        }
        if stdout_codec:
            case["stdout_codec"] = stdout_codec
        if directories:
            case["directories"] = list(directories)
        if files:
            case["files"] = {k: b64_bytes(v) for k, v in files.items()}
        if sqlite_databases:
            case["sqlite_databases"] = list(sqlite_databases)
        obs, _elapsed = transform_cli.observe(case, program)
        if obs["exit"] != 0:
            raise RuntimeError(
                f"Candidate exited {obs['exit']}: stderr={base64.b64decode(obs['stderr']).decode('utf-8', 'replace')[:500]}"
            )
        case["expected"] = obs
        return case
