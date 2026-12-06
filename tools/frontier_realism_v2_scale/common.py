"""Shared utilities for Frontier Realism v2 Track 1 (True Scale) mining, auditing, and verification.

Zero reliance on `/tmp`: all temporary staging/cloning uses workspace-local
`runs/frontier-realism-v2-scale/.work/` (cleaned up on completion).
"""
from __future__ import annotations

import base64
import copy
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
import threading
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_realism.common import (  # noqa: E402
    BUG_COMMENT_RE,
    MAX_CTX,
    MODEL_NAME,
    STRICT_PERMISSIVE_LICENSES,
    _assistant_has_loop,
    _collect_segments,
    _detect_strict_license,
    _extract_repo_urls_from_row,
    _row_message_hash,
    _row_workspace_hash,
    _step_from_spec,
    audit_no_bug_comments,
    b64_bytes,
    b64_text,
    find_license_text,
    format_compact_tool_call,
    format_write_files,
    load_global_leakage_index,
    normalize_repo_url,
    sha256_bytes,
    sha256_file,
    write_jsonl,
)
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv  # noqa: E402
from tinker_multimodal.streaming_scratch_env import StreamingScratchEnv  # noqa: E402
from tinker_multimodal.transform_env import TransformRepoEnv  # noqa: E402

OUT_DIR = REPO_ROOT / "runs/frontier-realism-v2-scale"
WORKSPACES_DIR = OUT_DIR / "workspaces"
CHECKPOINTS_DIR = OUT_DIR / "checkpoints"
WORK_ROOT = OUT_DIR / ".work"
CLONE_CACHE_DIR = WORK_ROOT / "clones"

SKIP_PACK_DIRS: frozenset[str] = frozenset({
    ".git", ".github", ".gitlab", ".circleci", "__pycache__", "node_modules",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".venv", "venv",
    "target", "build", "dist", ".eggs", ".next", ".nuxt", "coverage",
})

_CHECKPOINT_LOCK = threading.Lock()


def ensure_work_dirs(out_dir: Path = OUT_DIR) -> tuple[Path, Path, Path]:
    work = out_dir / ".work"
    clones = work / "clones"
    ckpts = out_dir / "checkpoints"
    for d in (out_dir, out_dir / "workspaces", ckpts, work, clones):
        d.mkdir(parents=True, exist_ok=True)
    return work, clones, ckpts


def make_local_tempdir(prefix: str = "fr2_", *, out_dir: Path = OUT_DIR) -> tempfile.TemporaryDirectory[str]:
    work = out_dir / ".work"
    work.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=str(work))


def append_jsonl_checkpoint(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _CHECKPOINT_LOCK:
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


def load_v2_global_leakage_index(*, own_out_dir: Path = OUT_DIR) -> dict[str, dict[str, set[str]]]:
    """Load the full 4-axis global leakage index INCLUDING `runs/frontier-realism-v1` and any sibling v2 dirs."""
    index = load_global_leakage_index()

    extra_dirs: list[tuple[str, Path]] = [
        ("frontier_realism_v1", REPO_ROOT / "runs/frontier-realism-v1"),
    ]
    own_resolved = own_out_dir.resolve()
    for d in sorted((REPO_ROOT / "runs").glob("frontier-realism-v2*")):
        if d.is_dir() and d.resolve() != own_resolved:
            extra_dirs.append((d.name, d))

    for pname, dpath in extra_dirs:
        if not dpath.is_dir():
            continue
        bucket: dict[str, set[str]] = {
            "ids": set(),
            "repo_urls": set(),
            "workspace_hashes": set(),
            "message_hashes": set(),
        }
        for jf in sorted(dpath.glob("*.jsonl")):
            for line in jf.open(encoding="utf-8", errors="replace"):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                for k in ("id", "task_id", "_eval_id", "parent_task_id"):
                    if r.get(k):
                        bucket["ids"].add(str(r[k]))
                bucket["repo_urls"].update(_extract_repo_urls_from_row(r))
                wh = _row_workspace_hash(r)
                if wh:
                    bucket["workspace_hashes"].add(wh)
                mh = _row_message_hash(r)
                if mh:
                    bucket["message_hashes"].add(mh)
        index[pname] = bucket
    return index


def get_excluded_repo_urls(*, own_out_dir: Path = OUT_DIR) -> set[str]:
    """Fast repo-URL-only exclusion scan across all prior pools + frontier-realism-v1 (skips tar hashing)."""
    pool_files: list[Path] = []
    mp = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
    if mp.is_file():
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        for pools_d in manifest.get("specialists", {}).values():
            for items in pools_d.values():
                for it in items:
                    p = REPO_ROOT / it["path"]
                    if p.is_file():
                        pool_files.append(p)
    named_dirs: list[Path] = [
        REPO_ROOT / "runs/real-polyglot-bench-v2",
        REPO_ROOT / "runs/stage6-frontier-higher-order",
        REPO_ROOT / "runs/frontier-realism-v1",
    ]
    own_resolved = own_out_dir.resolve()
    for pat in ("wave48*", "wave54*", "wave55*", "frontier-s1*", "frontier-s2*", "frontier-s3*", "frontier-s4*", "frontier-s5*", "frontier-realism-v2*"):
        for d in sorted((REPO_ROOT / "runs").glob(pat)):
            if d.is_dir() and d.resolve() != own_resolved:
                named_dirs.append(d)
    for dpath in named_dirs:
        if dpath.is_dir():
            pool_files.extend(sorted(dpath.glob("*.jsonl")))

    out: set[str] = set()
    # eval-stage5-operators.py
    spec = importlib.util.spec_from_file_location("eval_s5_fast", REPO_ROOT / "tools/eval-stage5-operators.py")
    if spec and spec.loader:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        eval_tasks = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize"])[0]
        for t in eval_tasks:
            out.update(_extract_repo_urls_from_row(t))

    for jf in sorted(set(pool_files)):
        for line in jf.open(encoding="utf-8", errors="replace"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            out.update(_extract_repo_urls_from_row(r))
    return out


def audit_v2_four_axis_leakage(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    *,
    own_out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    """Strict 4-axis global zero-leakage audit including `frontier-realism-v1` + repo-disjoint train/dev."""
    existing = load_v2_global_leakage_index(own_out_dir=own_out_dir)

    def _collect(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        out = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
        for r in rows:
            for k in ("id", "task_id"):
                if r.get(k):
                    out["ids"].add(str(r[k]))
            out["repo_urls"].update(_extract_repo_urls_from_row(r))
            wh = _row_workspace_hash(r)
            if wh:
                out["workspace_hashes"].add(wh)
            mh = _row_message_hash(r)
            if mh:
                out["message_hashes"].add(mh)
        return out

    tr_idx = _collect(train_rows)
    dv_idx = _collect(dev_rows)
    tc_idx = _collect(teacher_rows)

    all_new = {
        k: tr_idx[k] | dv_idx[k] | tc_idx[k]
        for k in ("ids", "repo_urls", "workspace_hashes", "message_hashes")
    }

    train_dev_overlaps = {
        "id_overlap": sorted(tr_idx["ids"] & dv_idx["ids"]),
        "repo_url_overlap": sorted(tr_idx["repo_urls"] & dv_idx["repo_urls"]),
        "workspace_hash_overlap": sorted(tr_idx["workspace_hashes"] & dv_idx["workspace_hashes"]),
        "message_hash_overlap": sorted(tr_idx["message_hashes"] & dv_idx["message_hashes"]),
    }

    per_pool: dict[str, Any] = {}
    totals = {"ids": 0, "repo_urls": 0, "workspace_hashes": 0, "message_hashes": 0}
    overlaps = {"ids": [], "repo_urls": [], "workspace_hashes": [], "message_hashes": []}
    for pname, bucket in sorted(existing.items()):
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
        and all(len(v) == 0 for v in overlaps.values())
    )
    return {
        "passed": passed,
        "train_repos_count": len(tr_idx["repo_urls"]),
        "dev_repos_count": len(dv_idx["repo_urls"]),
        "train_dev_overlaps": {k: len(v) for k, v in train_dev_overlaps.items()},
        "train_dev_overlap_examples": train_dev_overlaps,
        "global_checked_totals": totals,
        "global_overlaps": {k: len(v) for k, v in overlaps.items()},
        "global_overlap_examples": overlaps,
        "pools_checked": len(per_pool),
        "per_pool": per_pool,
    }


def clone_oss_repo_local(
    slug: str,
    *,
    depth: int = 250,
    timeout_s: int = 90,
    out_dir: Path = OUT_DIR,
) -> tuple[Path, dict[str, str]]:
    """Clone (or reuse workspace-local cached) permissive real-OSS repo without touching `/tmp`."""
    _, clones_dir, _ = ensure_work_dirs(out_dir)
    safe_slug = slug.replace("/", "__")
    dest = clones_dir / safe_slug
    git_url = f"https://github.com/{slug}.git"
    env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "true",
        "OMP_NUM_THREADS": "1",
    }
    if not (dest / ".git").exists():
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        cmd = ["git", "clone", "--quiet", "--no-tags", "--single-branch"]
        if depth > 0:
            cmd.extend(["--depth", str(depth)])
        cmd.extend([git_url, str(dest)])
        subprocess.run(cmd, check=True, timeout=timeout_s, env=env, capture_output=True)

    resolved_sha = subprocess.check_output(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        text=True,
        timeout=15,
    ).strip()
    lic = _detect_strict_license(dest)
    if lic not in STRICT_PERMISSIVE_LICENSES:
        raise RuntimeError(f"Repository {slug} license {lic!r} is NOT strictly permissive")

    prov = {
        "repo": f"https://github.com/{slug}",
        "slug": slug,
        "revision": resolved_sha,
        "license": lic,
    }
    return dest, prov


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
            if sz > 4 * 1024 * 1024:
                continue
            raw = p.read_bytes()
            if b"\x00" in raw[:4096]:
                continue
            txt = raw.decode("utf-8", errors="ignore")
            if BUG_COMMENT_RE.search(txt):
                return p.relative_to(root_dir).as_posix()
    return None


def pack_dir_to_workspace_tar_gz(
    task_id: str,
    src_dir: Path,
    *,
    out_dir: Path = OUT_DIR,
    max_file_bytes: int = 25 * 1024 * 1024,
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


def write_dict_to_workspace_tar_gz(
    task_id: str,
    files: dict[str, bytes | str | tuple[bytes | str, int]],
    *,
    out_dir: Path = OUT_DIR,
) -> tuple[str, str]:
    """Pack a dict of files into deterministic `workspaces/<task_id>.tar.gz`."""
    ws_dir = out_dir / "workspaces"
    ws_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id) + ".tar.gz"
    tar_path = ws_dir / safe_name
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
        for rel in sorted(files):
            val = files[rel]
            mode = 0o644
            if isinstance(val, tuple):
                val, mode = val[0], int(val[1])
            raw = bytes(val) if isinstance(val, (bytes, bytearray)) else str(val).encode("utf-8")
            info = tarfile.TarInfo(name=rel)
            info.size = len(raw)
            info.mode = mode
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(raw))
    return tar_path.relative_to(REPO_ROOT).as_posix(), sha256_file(tar_path)


def run_env_episode_local(
    env_cls: type,
    row: dict[str, Any],
    plan_steps: list[dict[str, Any]],
    *,
    store: Path | None = None,
    expect_pass: bool = True,
    max_turns: int = 50,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    """Run LargeRepoExecLoopEnv or StreamingScratchEnv LIVE using workspace-local temp dir (no `/tmp`)."""
    with make_local_tempdir("env_", out_dir=out_dir) as td:
        kw: dict[str, Any] = {
            "artifact_dir": Path(td),
            "max_turns": max_turns,
            "obs_role": "tool",
        }
        if store is not None and issubclass(env_cls, TransformRepoEnv):
            kw["repo_store"] = store
        with env_cls(row, **kw) as env:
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
                    f"metrics={json.dumps(final_res.metrics, default=str)[:600]})"
                )
            if not expect_pass and passed:
                raise RuntimeError(f"{row['id']}: negative control unexpectedly PASSED!")

            segments, loops = _collect_segments(env)
            tel: dict[str, Any] = {}
            if hasattr(env, "streaming_telemetry"):
                tel.update(env.streaming_telemetry())
            if hasattr(env, "navigation_metrics"):
                for k, v in env.navigation_metrics().items():
                    tel.setdefault(k, v)
            tel["total_turns"] = int(env.turn)
            tel["handover_count"] = int(getattr(env, "_context_resets", 0))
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
    stdout_codec: str | None = "json",
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    """Run candidate inside Bubblewrap via transform_cli.observe using workspace-local temp dir."""
    from tinker_multimodal import transform_cli, transform_script

    with make_local_tempdir("obs_", out_dir=out_dir) as td:
        root = Path(td)
        for rel, val in target_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(val, (bytes, bytearray)):
                p.write_bytes(bytes(val))
            else:
                p.write_text(str(val), encoding="utf-8")
        if target_contract["language"] in ("python", "javascript", "ruby"):
            candidate = transform_script.prepare(root, target_contract)
        else:
            candidate = transform_cli.build_native(root, target_contract)
        case: dict[str, Any] = {
            "argv": list(argv or []),
            "stdin": b64_bytes(stdin_bytes),
        }
        if stdout_codec:
            case["stdout_codec"] = stdout_codec
        if files:
            case["files"] = {k: b64_bytes(v) for k, v in files.items()}
        obs, _elapsed = transform_cli.observe(case, candidate)
        if obs["exit"] != 0:
            raise RuntimeError(
                f"Candidate exited {obs['exit']}: stderr={base64.b64decode(obs['stderr']).decode('utf-8', 'replace')[:400]}"
            )
        case["expected"] = obs
        return case
