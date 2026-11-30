"""Shared real-OSS shallow-clone harvester, chronological `strace -f` real-I/O pair builder,
live handover trajectory generator, and incremental shard writer for Wave 19
(Targeted Bottleneck 8-Language Real-OSS Scaling Pack).

Design guarantees:
  - 100% REAL GitHub OSS repositories (records exact oss_repo, oss_url, oss_ref, oss_commit,
    oss_license, oss_files).
  - Strictly sequential shallow clone (`--depth 1`) ONE repo at a time into `/tmp/wave19-oss/<slug>`
    with immediate `rm -rf` in `finally` to preserve tight disk space.
  - Real native stdlib/OS side-effect capture (`realIo=True`, `strace -f`, `_RecordingHttpProxy`,
    real sandbox FS & env, 2x native determinism).
  - Fault-tolerant per-repo/per-pair execution so a single failure never loses collected shards.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Iterator

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
_TOOLS_DIR = str(_REPO_ROOT / "tools")
for _p in (_TRAINING_DIR, _TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_multilang.execution import export_multilang_example  # noqa: E402
from wave17a_oss_lib import (  # noqa: E402
    _export_with_live_handover,
    detect_license,
    json_compact,
    read_oss_files,
    sha256_text,
    smart_code_load_plan,
)

TMP_OSS_ROOT = Path("/tmp/wave19-oss")
DEFAULT_SHARDS_DIR = _REPO_ROOT / "runs" / "wave19-bottleneck-oss" / "shards"
WAVE19_NAME = "wave19-bottleneck-oss"

FROZEN_AND_WAVE17_REFS = [
    _REPO_ROOT / "runs" / "realexecbench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1-ext" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1-fp" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "real-polyglot-bench-v2" / "benchmark_full_15lang.jsonl",
    _REPO_ROOT / "runs" / "spec-exec-bench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "spec-exec-bench-v2" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "wave17a-real-io-polyglot" / "wave17a-real-io-polyglot-strace.jsonl",
    _REPO_ROOT / "runs" / "wave17a-real-io-polyglot" / "wave17a-real-io-polyglot.jsonl",
    _REPO_ROOT / "runs" / "wave17b-real-io-remaining8" / "wave17b-real-io-remaining8.jsonl",
]

_CACHED_EXCLUDED_REPOS: set[str] | None = None


def extract_oss_repo(row: dict[str, Any]) -> str:
    m = row.get("metadata") or {}
    t = row.get("task") or {}
    for k in ("oss_repo", "repo", "sourceRepo"):
        v = m.get(k) or t.get(k)
        if isinstance(v, str) and "/" in v:
            return v.strip().lower()
    return ""


def get_excluded_oss_repos() -> set[str]:
    global _CACHED_EXCLUDED_REPOS
    if _CACHED_EXCLUDED_REPOS is not None:
        return _CACHED_EXCLUDED_REPOS
    repos: set[str] = set()
    for rp in FROZEN_AND_WAVE17_REFS:
        if not rp.is_file():
            continue
        with rp.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                rr = extract_oss_repo(rec)
                if rr:
                    repos.add(rr)
    _CACHED_EXCLUDED_REPOS = repos
    return repos


@contextmanager
def clone_oss_repo(
    repo: str,
    *,
    ref: str | None = None,
    timeout_s: int = 60,
    check_disjoint: bool = True,
) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Shallow-clone ONE real GitHub OSS repository into `/tmp/wave19-oss/<slug>` and delete immediately on exit."""
    if check_disjoint and repo.strip().lower() in get_excluded_oss_repos():
        raise RuntimeError(f"Disjointness violation: {repo} is already in frozen benchmarks or Wave 17A/17B!")

    TMP_OSS_ROOT.mkdir(parents=True, exist_ok=True)
    slug = repo.replace("/", "__") + (f"__{ref.replace('/', '_')}" if ref else "")
    dest = TMP_OSS_ROOT / slug
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    is_sha = bool(ref and len(ref) == 40 and all(c in "0123456789abcdefABCDEF" for c in ref))
    url = f"https://github.com/{repo}.git"
    try:
        last_err = ""
        for attempt in range(3):
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            if is_sha:
                dest.mkdir(parents=True, exist_ok=True)
                p1 = subprocess.run(
                    ["git", "init", "--quiet"], cwd=dest, capture_output=True, text=True, timeout=timeout_s, check=False
                )
                p2 = subprocess.run(
                    ["git", "fetch", "--depth", "1", "--quiet", url, str(ref)],
                    cwd=dest,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                p3 = (
                    subprocess.run(
                        ["git", "checkout", "--quiet", "FETCH_HEAD"],
                        cwd=dest,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                        check=False,
                    )
                    if p2.returncode == 0
                    else p2
                )
                proc = p3 if p1.returncode == 0 else p1
            else:
                cmd = ["git", "clone", "--depth", "1", "--quiet"]
                if ref:
                    cmd.extend(["--branch", ref])
                cmd.extend([url, str(dest)])
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
            if proc.returncode == 0:
                break
            last_err = proc.stderr.strip()[:400]
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
        else:
            raise RuntimeError(f"git clone {repo} (ref={ref}) failed: {last_err}")

        commit = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
        lic = detect_license(dest)
        meta = {
            "oss_repo": repo,
            "oss_url": f"https://github.com/{repo}",
            "oss_ref": ref or "HEAD",
            "oss_commit": commit,
            "oss_license": lic,
        }
        yield dest, meta
    finally:
        shutil.rmtree(dest, ignore_errors=True)


def cleanup_tmp_oss() -> None:
    shutil.rmtree(TMP_OSS_ROOT, ignore_errors=True)


def _outcome_signature(row: dict[str, Any]) -> str:
    t = row["task"]
    sig_obj = {
        "cli": t.get("expectedCli"),
        "outcome": t.get("expectedOutcome"),
        "world": t.get("expectedFinalWorld"),
        "calls": t.get("fixture", {}).get("calls"),
    }
    return sha256_text(json_compact(sig_obj))


def export_real_io_task(
    task: dict[str, Any],
    *,
    oss_meta: dict[str, Any],
    oss_files: list[str],
    pair_id: str,
    pair_role: str,
    track: str,
    wave: str = WAVE19_NAME,
    enable_handover: bool = False,
    handover_summary: str = "",
) -> dict[str, Any]:
    task_in = copy.deepcopy(task)
    task_in.setdefault("realIo", True)
    task_in.setdefault("worldMode", "stateful")
    if task_in.get("files") and "codeLoadPlan" not in task_in:
        task_in["codeLoadPlan"] = smart_code_load_plan(task_in["files"], task_in["entryFile"])

    if enable_handover and task_in.get("files") and len(task_in["files"]) >= 2:
        row = _export_with_live_handover(
            task_in,
            handover_summary=handover_summary
            or f"Continuing {task_in['language']} OSS task {task_in['id']} ({oss_meta['oss_repo']}).",
        )
    else:
        row = export_multilang_example(task_in, trace_format="compact")

    files = task_in.get("files") or {}
    codebase_chars = sum(len(str(v)) for v in files.values()) if files else len(str(task_in.get("code") or ""))
    rec_calls = (row.get("task") or {}).get("fixture", {}).get("calls") or []
    http_calls = sum(1 for c in rec_calls if c.get("operation") == "http.request")

    meta = copy.deepcopy(row.get("metadata") or {})
    meta.update({
        **oss_meta,
        "oss_files": list(oss_files),
        "wave": wave,
        "track": track,
        "pairId": pair_id,
        "pairRole": pair_role,
        "realOss": True,
        "realIo": True,
        "straceChronologicalCapture": True,
        "hasRealSideEffects": len(rec_calls) > 0,
        "httpCallCount": http_calls,
        "codebaseChars": codebase_chars,
        "fileCount": len(files) if files else 1,
        "enableHandover": bool(enable_handover and len(files) >= 2),
    })
    row["metadata"] = meta
    row["pairId"] = pair_id
    row["track"] = track
    row["wave"] = wave
    row["split_component"] = f"{task_in['family']}::{pair_id}"
    row["taskHash"] = sha256_text(json_compact(row["task"]))
    return row


def export_real_io_pair(
    task_a: dict[str, Any],
    task_b: dict[str, Any],
    *,
    oss_meta: dict[str, Any],
    oss_files: list[str],
    pair_id: str,
    track: str,
    wave: str = WAVE19_NAME,
    handover_a: bool = False,
    handover_b: bool = False,
) -> list[dict[str, Any]]:
    row_a = export_real_io_task(
        task_a,
        oss_meta=oss_meta,
        oss_files=oss_files,
        pair_id=pair_id,
        pair_role="base",
        wave=wave,
        track=track,
        enable_handover=handover_a,
    )
    row_b = export_real_io_task(
        task_b,
        oss_meta=oss_meta,
        oss_files=oss_files,
        pair_id=pair_id,
        pair_role="counterfactual",
        wave=wave,
        track=track,
        enable_handover=handover_b,
    )
    if _outcome_signature(row_a) == _outcome_signature(row_b):
        raise RuntimeError(f"Non-divergent pair {pair_id}: {task_a['id']} == {task_b['id']}")
    return [row_a, row_b]


def write_shard(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json_compact(r) + "\n")


def read_shard(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out
