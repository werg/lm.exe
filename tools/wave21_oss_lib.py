"""Shared real-OSS shallow-clone harvester, chronological `strace -f` real-I/O pair builder,
and incremental shard writer for Wave 21 (Targeted Weak-Language Real-OSS Scaling Pack).

Enforces strict 0-overlap on `oss_repo` against ALL 7 frozen benchmarks AND Waves 17A, 17B, 19, 20B.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
from typing import Any, Iterator

from wave19_oss_lib import (
    FROZEN_AND_WAVE17_REFS,
    clone_oss_repo as _w19_clone_oss_repo,
    export_real_io_pair as _w19_export_real_io_pair,
    export_real_io_task as _w19_export_real_io_task,
    extract_oss_repo,
    json_compact,
    read_oss_files,
    read_shard,
    sha256_text,
    write_shard,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHARDS_DIR = _REPO_ROOT / "runs" / "wave21-targeted-oss" / "shards"
WAVE21_NAME = "wave21-targeted-oss"

WAVE21_EXCLUDED_REFS = [
    *FROZEN_AND_WAVE17_REFS,
    _REPO_ROOT / "runs" / "wave19-bottleneck-oss" / "wave19-bottleneck-oss.jsonl",
    _REPO_ROOT / "runs" / "wave20-spec-and-deep-handover" / "wave20b-deep-oss-handover.jsonl",
]

_CACHED_W21_EXCLUDED: set[str] | None = None


def get_wave21_excluded_repos() -> set[str]:
    global _CACHED_W21_EXCLUDED
    if _CACHED_W21_EXCLUDED is not None:
        return _CACHED_W21_EXCLUDED
    repos: set[str] = set()
    for rp in WAVE21_EXCLUDED_REFS:
        if not rp.is_file():
            continue
        with rp.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rr = extract_oss_repo(json.loads(s))
                if rr:
                    repos.add(rr)
    _CACHED_W21_EXCLUDED = repos
    return repos


@contextmanager
def clone_oss_repo(
    repo: str,
    *,
    ref: str | None = None,
    timeout_s: int = 60,
    check_disjoint: bool = True,
) -> Iterator[tuple[Path, dict[str, Any]]]:
    if check_disjoint and repo.strip().lower() in get_wave21_excluded_repos():
        raise RuntimeError(f"Wave 21 disjointness violation: {repo} is already used in frozen benchmarks or earlier waves!")
    with _w19_clone_oss_repo(repo, ref=ref, timeout_s=timeout_s, check_disjoint=False) as res:
        yield res


def export_real_io_pair(
    task_a: dict[str, Any],
    task_b: dict[str, Any],
    *,
    oss_meta: dict[str, Any],
    oss_files: list[str],
    pair_id: str,
    track: str,
    wave: str = WAVE21_NAME,
    handover_a: bool = False,
    handover_b: bool = False,
) -> list[dict[str, Any]]:
    return _w19_export_real_io_pair(
        task_a,
        task_b,
        oss_meta=oss_meta,
        oss_files=oss_files,
        pair_id=pair_id,
        track=track,
        wave=wave,
        handover_a=handover_a,
        handover_b=handover_b,
    )


def export_real_io_task(
    task: dict[str, Any],
    *,
    oss_meta: dict[str, Any],
    oss_files: list[str],
    pair_id: str,
    pair_role: str,
    track: str,
    wave: str = WAVE21_NAME,
    enable_handover: bool = False,
    handover_summary: str = "",
) -> dict[str, Any]:
    return _w19_export_real_io_task(
        task,
        oss_meta=oss_meta,
        oss_files=oss_files,
        pair_id=pair_id,
        pair_role=pair_role,
        track=track,
        wave=wave,
        enable_handover=enable_handover,
        handover_summary=handover_summary,
    )


__all__ = [
    "DEFAULT_SHARDS_DIR",
    "WAVE21_NAME",
    "WAVE21_EXCLUDED_REFS",
    "clone_oss_repo",
    "export_real_io_pair",
    "export_real_io_task",
    "extract_oss_repo",
    "get_wave21_excluded_repos",
    "json_compact",
    "read_oss_files",
    "read_shard",
    "sha256_text",
    "write_shard",
]
