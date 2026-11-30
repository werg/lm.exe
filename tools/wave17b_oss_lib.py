"""Shared real-OSS shallow-clone harvester, chronological `strace -f` real-I/O pair builder,
live handover trajectory generator, and incremental shard writer for Wave 17B & RealPolyglotBench v2 Part 2.

Design guarantees:
  - 100% REAL GitHub OSS repositories (records exact oss_repo, oss_url, oss_ref, oss_commit, oss_license, oss_files).
  - Strictly sequential, shallow clone (`--depth 1`) into `/tmp/wave17b-oss/` with immediate `rm -rf` in `finally`.
  - Real native stdlib/OS side-effect capture (`realIo=True`, `strace -f`, `_RecordingHttpProxy`, real sandbox FS & env).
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

from tinker_multilang.execution import (  # noqa: E402
    export_multilang_example,
)
from wave17a_oss_lib import (  # noqa: E402
    _export_with_live_handover,
    detect_license,
    json_compact,
    read_oss_files,
    sha256_text,
    smart_code_load_plan,
)

TMP_OSS_ROOT = Path("/tmp/wave17b-oss")
DEFAULT_TRAIN_SHARDS_DIR = _REPO_ROOT / "runs" / "wave17b-real-io-remaining8" / "shards"
DEFAULT_BENCH_SHARDS_DIR = _REPO_ROOT / "runs" / "real-polyglot-bench-v2" / "part2_shards"


@contextmanager
def clone_oss_repo(repo: str, *, ref: str | None = None, timeout_s: int = 60) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Shallow-clone a real GitHub OSS repository into `/tmp/wave17b-oss/` and delete on exit."""
    TMP_OSS_ROOT.mkdir(parents=True, exist_ok=True)
    slug = repo.replace("/", "__") + (f"__{ref.replace('/', '_')}" if ref else "")
    dest = TMP_OSS_ROOT / slug
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    url = f"https://github.com/{repo}.git"
    try:
        last_err = ""
        for attempt in range(3):
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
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
    wave: str,
    track: str,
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
            handover_summary=handover_summary or f"Continuing {task_in['language']} OSS task {task_in['id']} ({oss_meta['oss_repo']}).",
        )
    else:
        row = export_multilang_example(task_in, trace_format="compact")

    meta = copy.deepcopy(row.get("metadata") or {})
    meta.update({
        **oss_meta,
        "oss_files": list(oss_files),
        "wave": wave,
        "track": track,
        "pairId": pair_id,
        "pairRole": pair_role,
        "realIo": True,
        "straceChronologicalCapture": True,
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
    wave: str,
    track: str,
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
