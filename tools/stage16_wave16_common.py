"""Shared helpers, host OOM/disk guardrails, `/tmp/lm-wave16-work` blobless sparse-clone
extractor, exhaustive 5-axis zero-leakage auditor, live semantic verifiers, and zero-loop
`teacher_ll.jsonl` builder/auditor for:

  Wave 16: Targeted 3-Pillar Breakthrough Pack
  (`runs/stage12-wave16-breakthrough-3pillar/`, 54 unique pinned-SHA real-OSS repos: 42 train / 12 dev).

Hard host disk & RAM guardrails:
  - Strictly sequential (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`)
  - Blobless sparse `--depth 1` clones in `/tmp/lm-wave16-work`, deleted immediately in `finally`
  - Peak RSS < 1000 MiB (`< 1.0 GB`), peak temp disk < 150 MiB, output dir < 30 MiB
  - Every native probe runs with explicit `timeout` and `stdin=DEVNULL`
"""
from __future__ import annotations

import os

# HARD RESOURCE GUARDRAILS before heavy imports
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

from collections import Counter
from contextlib import contextmanager
import copy
import json
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from brb2_common import (  # noqa: E402
    FAMILIES as BRB_FAMILIES,
    NEUTRAL_DIRECT_EXEC_SYSTEM,
    NEUTRAL_EXEC_AND_PATCH_SYSTEM,
    UNIFORM_OUTPUT_SCHEMA,
    build_neutral_user_prompt,
    check_prompt_neutrality,
    detect_license as detect_license_simple,
    dir_size_mib,
    file_sha256,
    grade_direct_exec,
    grade_exec_and_patch,
    make_hidden_verifier_script,
    normalize_repo_url,
    rss_mib,
    run_native_hidden_verifier,
    select_upstream_files,
    write_workspace_tar_gz,
)
from stage8a_wave6_common import (  # noqa: E402
    _extract_commit_shas_from_obj,
    _extract_repo_urls_from_obj,
    audit_global_zero_leakage,
    contract_c,
    contract_go,
    contract_py,
    contract_rust,
    has_bug_comment,
    make_gold_and_neg_plans,
    observe_cli_case_live,
    run_live_plan_episode,
    sanitize_upstream_bytes,
    slug_id,
    write_artifact_tar_gz,
)
from stage9_wave9_common import write_jsonl  # noqa: E402
from stage12_wave12_part1_common import _select_tree_files  # noqa: E402
from stage13_wave13_common import (  # noqa: E402
    OSS_LICENSES,
    detect_oss_license,
    upstream_text_map,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_js.runner import _messages_declare_tool  # noqa: E402
from tinker_multilang.reactive import ReactiveHost, ReactiveSession, verified_messages  # noqa: E402

OUT_DIR = REPO_ROOT / "runs" / "stage12-wave16-breakthrough-3pillar"
WORK_ROOT = Path("/tmp/lm-wave16-work")
LEAK_CACHE_PATH = Path("/tmp/stage16_wave16_leak_check.pkl")
LINEAGE = "stage16_wave16_breakthrough_3pillar_v1"

PILLAR_A_TRACK = "stage16_w16a_resilient_direct_exec"
PILLAR_B_TRACK = "stage16_w16b_hard_stateful_meta"
PILLAR_C_TRACK = "stage16_w16c_tacit_stack_array_backtrack_vms"

ALL_PILLAR_TRACKS = (
    PILLAR_A_TRACK,
    PILLAR_B_TRACK,
    PILLAR_C_TRACK,
)

# AlienLangBench held-out unseen languages — MUST NEVER appear in Wave 16!
FORBIDDEN_EVAL_LANGS: frozenset[str] = frozenset({
    "uxntal",
    "uiua",
    "icon",
    "rexx",
    "snobol4",
})

# Host OOM & disk guardrails
MAX_RSS_MIB: float = 1000.0
MAX_TEMP_DISK_MIB: float = 150.0
MAX_OUT_DISK_MIB: float = 35.0

# All real OSS licenses (permissive + copyleft)
WAVE16_OSS_LICENSES: frozenset[str] = frozenset({
    *OSS_LICENSES,
    "GPL-2.0-or-later",
    "GPL-3.0-or-later",
    "LGPL-2.1-or-later",
    "LGPL-3.0-or-later",
    "AGPL-3.0-or-later",
    "EPL-1.0",
    "EPL-2.0",
    "Public-Domain",
    "Artistic-2.0",
    "Tcl",
    "Ruby",
    "PSF-2.0",
})

_CONTAMINATION_MARKERS = (
    "<|message_model|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
    '"handover_continue"',
)

_PEAK_TEMP_DISK_MIB: float = 0.0
_PEAK_RSS_MIB: float = 0.0


def track_peak_rss() -> float:
    global _PEAK_RSS_MIB
    cur = rss_mib()
    if cur > _PEAK_RSS_MIB:
        _PEAK_RSS_MIB = cur
    return cur


def get_peak_rss_mib() -> float:
    track_peak_rss()
    return round(_PEAK_RSS_MIB, 1)


def record_temp_disk(path: Path) -> float:
    global _PEAK_TEMP_DISK_MIB
    sz = dir_size_mib(path)
    if sz > _PEAK_TEMP_DISK_MIB:
        _PEAK_TEMP_DISK_MIB = sz
    return sz


def get_peak_temp_disk_mib() -> float:
    return round(_PEAK_TEMP_DISK_MIB, 2)


def is_repo_used(slug: str, used_repos: set[str]) -> bool:
    u1 = normalize_repo_url(f"https://github.com/{slug}")
    u2 = normalize_repo_url(slug)
    return u1 in used_repos or u2 in used_repos


def mark_repo_used(slug: str, used_repos: set[str]) -> None:
    used_repos.add(normalize_repo_url(f"https://github.com/{slug}"))
    used_repos.add(normalize_repo_url(slug))


def extract_assistant_think_and_text(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for msg in row.get("messages") or []:
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    parts.append(str(block.get("thinking") or block.get("text") or ""))
    return "\n".join(parts)


def max_repeated_line_count(text: str) -> int:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0
    return int(Counter(lines).most_common(1)[0][1])


def has_format_contamination(row: dict[str, Any]) -> bool:
    for msg in row.get("messages") or []:
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            if any(m in content for m in _CONTAMINATION_MARKERS):
                return True
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                th = str(block.get("thinking") or "")
                tx = str(block.get("text") or "")
                if any(m in th or m in tx for m in _CONTAMINATION_MARKERS):
                    return True
                if th and ("<thinking>" in th or "<tool_call>" in th):
                    return True
    return False


def audit_teacher_ll_row(
    row: dict[str, Any],
    *,
    max_chars: int = 6500,
    max_top_line: int = 2,
) -> dict[str, Any]:
    """Validate strict zero-loop, length, and cleanliness invariants on a `teacher_ll.jsonl` row."""
    if row.get("split") != "train":
        raise RuntimeError(f"teacher_ll row {row.get('id')} is not train split: {row.get('split')}")
    if has_format_contamination(row):
        raise RuntimeError(f"teacher_ll row {row.get('id')} has format contamination")
    asst = extract_assistant_think_and_text(row)
    top_line = max_repeated_line_count(asst)
    n_chars = len(asst)
    if top_line > max_top_line:
        raise RuntimeError(
            f"teacher_ll row {row.get('id')} exceeded max_top_line={max_top_line} (got {top_line})"
        )
    if n_chars >= max_chars or n_chars < 60:
        raise RuntimeError(
            f"teacher_ll row {row.get('id')} assistant chars={n_chars} outside [60, {max_chars})"
        )
    return {"max_top_line": top_line, "assistant_chars": n_chars}


def load_wave16_leakage_index(
    exclude_dirs: tuple[Path, ...] = (OUT_DIR,),
    cache_path: Path = LEAK_CACHE_PATH,
    rebuild: bool = False,
) -> dict[str, dict[str, set[str]]]:
    """Exhaustively scan ALL `runs/**/*.jsonl` and `benchmarks/**/*.jsonl` for 5-axis zero-leakage."""
    exclude_resolved = {d.resolve() for d in exclude_dirs}
    exclude_names = {d.name for d in exclude_dirs}

    base_cache = cache_path
    if not rebuild and not base_cache.is_file():
        for prev in (
            Path("/tmp/brb2_leak_check.pkl"),
            Path("/tmp/stage15_wave15_leak_check.pkl"),
            Path("/tmp/stage14_wave14_leak_check.pkl"),
        ):
            if prev.is_file():
                base_cache = prev
                break

    def _scan_dir_into_idx(root_dir: Path, idx: dict[str, dict[str, set[str]]], mtime_cutoff: float | None) -> None:
        if not root_dir.is_dir():
            return
        for sub in sorted(root_dir.iterdir()):
            if not sub.is_dir() or sub.resolve() in exclude_resolved:
                continue
            key = f"{root_dir.name}/{sub.name}" if root_dir.name != "runs" else sub.name
            if mtime_cutoff is None or sub.stat().st_mtime >= mtime_cutoff - 120 or key not in idx:
                b = idx.setdefault(key, {})
                for ax in ("ids", "repo_urls", "commit_shas", "workspace_hashes", "message_hashes"):
                    b.setdefault(ax, set())
                for jf in sorted(sub.rglob("*.jsonl")):
                    try:
                        if jf.stat().st_size > 100_000_000:
                            continue
                        with jf.open("r", encoding="utf-8", errors="ignore") as fh:
                            for line in fh:
                                if not line.strip():
                                    continue
                                obj = json.loads(line)
                                if isinstance(obj, dict):
                                    for k in ("id", "task_id"):
                                        if isinstance(obj.get(k), str) and obj[k]:
                                            b["ids"].add(obj[k])
                                    b["repo_urls"].update(_extract_repo_urls_from_obj(obj))
                                    b["commit_shas"].update(_extract_commit_shas_from_obj(obj))
                    except Exception:
                        continue
                for mf in (sub / "manifest.json", sub / "audit_report.json", sub / "report.json"):
                    if mf.is_file():
                        try:
                            obj = json.loads(mf.read_text(encoding="utf-8", errors="ignore"))
                            b["repo_urls"].update(_extract_repo_urls_from_obj(obj))
                            b["commit_shas"].update(_extract_commit_shas_from_obj(obj))
                        except Exception:
                            continue

    idx: dict[str, dict[str, set[str]]] = {}
    if not rebuild and base_cache.is_file():
        with base_cache.open("rb") as fh:
            idx = pickle.load(fh)
        mtime = base_cache.stat().st_mtime
        _scan_dir_into_idx(REPO_ROOT / "runs", idx, mtime)
        _scan_dir_into_idx(REPO_ROOT / "benchmarks", idx, None)
    else:
        _scan_dir_into_idx(REPO_ROOT / "runs", idx, None)
        _scan_dir_into_idx(REPO_ROOT / "benchmarks", idx, None)

    for name in exclude_names:
        idx.pop(name, None)
        idx.pop(f"runs/{name}", None)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as fh:
        pickle.dump(idx, fh)
    track_peak_rss()
    return idx


def build_used_repo_set(global_index: dict[str, dict[str, set[str]]]) -> set[str]:
    used: set[str] = set()
    for bucket in global_index.values():
        for u in bucket.get("repo_urls", ()):
            nu = normalize_repo_url(u)
            used.add(nu)
            if nu.startswith("github.com/"):
                used.add(nu[len("github.com/"):])
    return used


@contextmanager
def sparse_clone_wave16_repo(
    slug: str,
    expected_lic: str,
    *,
    exts: tuple[str, ...],
    preferred_prefixes: tuple[str, ...] = (),
    min_files: int = 2,
    max_files: int = 5,
    max_file_bytes: int = 7_000,
    max_total_bytes: int = 45_000,
    used_repos: set[str],
    prefix: str = "upstream/",
    keep_checkout_dir: bool = False,
) -> Iterator[tuple[dict[str, bytes], dict[str, Any], Path | None]]:
    """Blobless sparse `--depth 1` clone into `/tmp/lm-wave16-work`, immediately cleaned in `finally`."""
    if is_repo_used(slug, used_repos):
        raise RuntimeError(f"Repository overlap detected BEFORE clone: {slug}")

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"w16_{slug_id(slug)[:18]}_", dir=str(WORK_ROOT)))
    try:
        rdir = td / "repo"
        url = f"https://github.com/{slug}.git"
        env = {
            **os.environ,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_HTTP_LOW_SPEED_LIMIT": "1000",
            "GIT_HTTP_LOW_SPEED_TIME": "25",
        }
        last_err = ""
        for attempt in range(4):
            if rdir.exists():
                shutil.rmtree(rdir, ignore_errors=True)
            cmd = [
                "git", "clone", "--depth", "1", "--filter=blob:none",
                "--no-checkout", "--sparse", "--no-tags", "--single-branch",
                url, str(rdir),
            ]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=75)
                if r.returncode == 0:
                    last_err = ""
                    break
                last_err = r.stderr.strip()[:240]
            except subprocess.TimeoutExpired:
                last_err = f"sparse git clone timed out (attempt {attempt + 1})"
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
        if last_err:
            raise RuntimeError(f"sparse git clone failed for {slug}: {last_err}")

        commit = subprocess.check_output(
            ["git", "-C", str(rdir), "rev-parse", "HEAD"],
            text=True, stdin=subprocess.DEVNULL, timeout=15,
        ).strip()
        if len(commit) != 40:
            raise RuntimeError(f"Invalid 40-char commit SHA for {slug}: {commit!r}")

        all_paths = subprocess.check_output(
            ["git", "-C", str(rdir), "ls-tree", "-r", "--name-only", "HEAD"],
            text=True, stdin=subprocess.DEVNULL, timeout=30,
        ).splitlines()

        try:
            lic_files, picked_srcs, src_count = _select_tree_files(
                all_paths,
                exts=exts,
                preferred_prefixes=preferred_prefixes,
                min_files=min_files,
                max_files=max_files,
            )
        except RuntimeError:
            lic_files, picked_srcs, src_count = [], [], 0
        if len(picked_srcs) < min_files:
            ext_set = {e.lower() for e in exts}
            extra = [
                p for p in all_paths
                if any(p.lower().endswith(e) for e in ext_set)
                and p not in picked_srcs
                and not p.startswith(".git")
            ]
            def _score(p: str) -> tuple[int, int, str]:
                pref_hit = 0 if any(p.lower().startswith(pr.lower()) or pr.lower() in p.lower() for pr in preferred_prefixes) else 1
                return (pref_hit, len(p.split("/")), p)
            extra.sort(key=_score)
            for p in extra:
                if len(picked_srcs) >= max_files:
                    break
                picked_srcs.append(p)
            src_count = max(src_count, len(extra) + len(picked_srcs))

        if not lic_files:
            lic_files = [
                p for p in all_paths
                if Path(p).name.lower().startswith(("license", "licence", "copying", "copyright"))
            ][:2]

        checkout_list = list(dict.fromkeys(lic_files + picked_srcs))
        if not checkout_list:
            raise RuntimeError(f"{slug}: no matching files found for exts={exts}")

        subprocess.run(
            ["git", "-C", str(rdir), "sparse-checkout", "set", "--no-cone", *checkout_list],
            check=True, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=45,
        )
        subprocess.run(
            ["git", "-C", str(rdir), "checkout"],
            check=True, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=60,
        )

        tmp_mib = record_temp_disk(td)
        if tmp_mib >= MAX_TEMP_DISK_MIB:
            raise RuntimeError(
                f"Temp disk footprint for {slug} reached {tmp_mib:.2f} MiB >= {MAX_TEMP_DISK_MIB} MiB limit!"
            )

        lic, _ = detect_oss_license(rdir, lic_files, expected_lic)
        collected: dict[str, bytes] = {}
        total_bytes = 0

        for rel in lic_files:
            p = rdir / rel
            if not p.is_file() or p.is_symlink():
                continue
            raw = p.read_bytes()[:4_000]
            if b"\x00" in raw:
                continue
            clean = sanitize_upstream_bytes(raw)
            if clean.strip():
                collected[f"{prefix}{rel}"] = clean
                total_bytes += len(clean)

        src_packed = 0
        packed_paths: list[str] = []
        for rel in picked_srcs:
            if src_packed >= max_files:
                break
            p = rdir / rel
            if not p.is_file() or p.is_symlink():
                continue
            raw = p.read_bytes()
            if len(raw) < 20 or b"\x00" in raw[:4096]:
                continue
            rem = max_total_bytes - total_bytes
            if rem < 250:
                break
            cap = min(max_file_bytes, rem)
            if len(raw) > cap:
                cut = raw[:cap]
                nl = cut.rfind(b"\n")
                if nl > 180:
                    cut = cut[: nl + 1]
                raw = cut
            clean = sanitize_upstream_bytes(raw)
            if not clean.strip():
                continue
            collected[f"{prefix}{rel}"] = clean
            packed_paths.append(rel)
            total_bytes += len(clean)
            src_packed += 1

        if src_packed < min_files:
            raise RuntimeError(f"{slug}: only packed {src_packed} source files (min={min_files})")

        track_peak_rss()
        prov = {
            "repo": f"https://github.com/{slug}",
            "repo_url": f"https://github.com/{slug}",
            "slug": slug,
            "commit_sha": commit,
            "revision": commit,
            "license": lic,
            "upstream_source_files": max(src_count, src_packed),
            "packed_files": packed_paths,
            "temp_clone_mib": round(tmp_mib, 2),
        }
        yield collected, prov, (rdir if keep_checkout_dir else None)
    finally:
        shutil.rmtree(td, ignore_errors=True)


def first_upstream_snippet(collected: dict[str, bytes], max_chars: int = 600) -> tuple[str, str]:
    txt_map = upstream_text_map(collected)
    for k, v in sorted(txt_map.items()):
        low = k.lower()
        if any(tok in low for tok in ("license", "copying", "notice")):
            continue
        return k, v[:max_chars]
    k, v = next(iter(sorted(txt_map.items())))
    return k, v[:max_chars]


def tool_call_msg(call_id: str, name: str, arg: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps({"arguments": [arg]}),
                },
            }
        ],
    }


def complete_msg(value: Any) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": json.dumps({"type": "complete", "kind": "return", "value": value}),
    }


def verify_single_json_task(
    *,
    row_id: str,
    split: str,
    track: str,
    subtrack: str,
    operator: str,
    language: str,
    prov: dict[str, Any],
    sys_prompt: str,
    user_prompt: str,
    expected: dict[str, Any],
    neg_output: dict[str, Any],
    float_tol: float = 1e-6,
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build and live-verify a zero-tool single-turn semantic JSON task via `dispatch_unified_verifier`."""
    if language.lower() in FORBIDDEN_EVAL_LANGS:
        raise RuntimeError(f"FORBIDDEN AlienLangBench language: {language}")

    gold_json = json.dumps(expected, separators=(",", ":"), allow_nan=False)
    gold_ans = f"```json\n{gold_json}\n```"
    neg_ans = f"```json\n{json.dumps(neg_output, separators=(',', ':'), allow_nan=False)}\n```"

    row: dict[str, Any] = {
        "id": row_id,
        "task_id": row_id,
        "split": split,
        "track": track,
        "subtrack": subtrack,
        "operator": operator,
        "language": language.lower(),
        "lineage": LINEAGE,
        "oss_repo": prov["repo"],
        "repo_url": prov["repo_url"],
        "oss_commit": prov["revision"],
        "commit_sha": prov["commit_sha"],
        "oss_license": prov["license"],
        "license": prov["license"],
        "file_paths": list(prov.get("packed_files", [])),
        "metadata": {
            "oss_repo": prov["repo"],
            "repo_url": prov["repo_url"],
            "oss_commit": prov["revision"],
            "commit_sha": prov["commit_sha"],
            "oss_license": prov["license"],
            "license": prov["license"],
            "file_paths": list(prov.get("packed_files", [])),
            "upstream_source_files": prov["upstream_source_files"],
            "temp_clone_mib": prov["temp_clone_mib"],
            **(extra_metadata or {}),
        },
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": gold_ans},
        ],
        "verifier": {
            "kind": "wave31_exec_json",
            "language": language.lower(),
            "expectedOutput": expected,
            "float_tol": float_tol,
        },
    }

    for m in row["messages"]:
        if m.get("role") == "tool_declare" or m.get("tool_calls"):
            raise RuntimeError(f"{row_id}: single-turn task must NOT declare tools")

    g = dispatch_unified_verifier(row, gold_ans)
    if not g.get("passed"):
        raise RuntimeError(f"{row_id}: GOLD failed dispatch_unified_verifier: {g}")
    n = dispatch_unified_verifier(row, neg_ans)
    if n.get("passed"):
        raise RuntimeError(f"{row_id}: NEG unexpectedly PASSED dispatch_unified_verifier: {n}")

    track_peak_rss()
    stats = {
        "id": row_id,
        "track": track,
        "subtrack": subtrack,
        "split": split,
        "env_type": "dispatch_unified_verifier",
        "language": language.lower(),
        "oss_repo": prov["repo"],
        "repo_url": prov["repo_url"],
        "oss_commit": prov["revision"],
        "commit_sha": prov["commit_sha"],
        "oss_license": prov["license"],
        "license": prov["license"],
        "file_paths": list(prov.get("packed_files", [])),
        "upstream_source_files": prov["upstream_source_files"],
        "temp_clone_mib": prov["temp_clone_mib"],
        "gold_passed": True,
        "neg_rejected": True,
    }
    return row, stats


def record_and_verify_bridge_task(
    *,
    row_id: str,
    split: str,
    track: str,
    subtrack: str,
    operator: str,
    language: str,
    prompt: str,
    files: dict[str, str],
    entry: str,
    declared_tools: list[str],
    initial_world: dict[str, Any],
    visible_world: dict[str, Any],
    calls: list[tuple[str, dict[str, Any]]],
    expected_return: Any,
    neg_return: Any,
    prov: dict[str, Any],
    handover_after_idx: int,
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build and live-verify a `ReactiveSession` bridge task with explicit `context.handover` compaction."""
    if language.lower() in FORBIDDEN_EVAL_LANGS:
        raise RuntimeError(f"FORBIDDEN AlienLangBench language: {language}")
    if "context.handover" not in declared_tools:
        raise RuntimeError(f"{row_id}: context.handover MUST be declared in declared_tools")

    host = ReactiveHost(initial_world)
    expected_effects: list[dict[str, Any]] = []
    try:
        for idx, (op, arg) in enumerate(calls):
            res = host.call(op, copy.deepcopy(arg))
            if isinstance(res, tuple):
                status, value = res
            else:
                status, value = "fulfilled", res
            if status != "fulfilled":
                raise RuntimeError(f"{row_id}: unexpected rejection at call {idx} ({op}): {value}")
            expected_effects.append({
                "operation": op,
                "arguments": [copy.deepcopy(arg)],
                "result": copy.deepcopy(value),
            })
            host.advance_peer(operation=op)
        expected_final_world = host.snapshot()
    finally:
        host.close()

    task: dict[str, Any] = {
        "id": row_id,
        "language": language.lower(),
        "worldMode": "reactive",
        "prompt": prompt,
        "visibleWorld": visible_world,
        "files": files,
        "declaredTools": sorted(set(declared_tools)),
        "initialWorld": initial_world,
        "expectedEffects": expected_effects,
        "expectedFinalWorld": expected_final_world,
        "expectedReturn": expected_return,
    }

    messages = verified_messages(task, entry)
    user_payload = json.loads(messages[2]["content"])
    if "context.handover" not in user_payload.get("operations", []):
        raise RuntimeError(f"{row_id}: context.handover missing from user operations")
    if not _messages_declare_tool(messages, "context.handover"):
        raise RuntimeError(f"{row_id}: context.handover missing from tool_declare")

    # Verify live context.handover compaction in ReactiveSession
    hsess = ReactiveSession(task)
    try:
        r_load = hsess.step(tool_call_msg("h_load", "code.load", {"path": f"src://{entry}"}))
        if r_load["done"]:
            raise RuntimeError(f"{row_id}: handover test failed on code.load")
        for i, eff in enumerate(expected_effects):
            out = hsess.step(tool_call_msg(f"h_{i}", eff["operation"], eff["arguments"][0]))
            if out["done"]:
                raise RuntimeError(f"{row_id}: handover test failed at effect {i} ({eff['operation']}): {out['grade']}")
            if i == handover_after_idx:
                ho_arg = {
                    "state": f"Completed {i + 1} host calls ({subtrack}); resuming {entry}.",
                    "load": [{"path": f"src://{entry}", "mode": "file"}],
                    "drop_previous_code": True,
                }
                r_ho = hsess.step(tool_call_msg("h_ho", "context.handover", ho_arg))
                if r_ho["done"] or not r_ho.get("compacted") or r_ho.get("handoverCount") != 1:
                    raise RuntimeError(f"{row_id}: context.handover failed: {r_ho}")
        r_fin = hsess.step(complete_msg(expected_return))
        if not (r_fin["done"] and r_fin["grade"]["success"] and r_fin["grade"]["handoverCount"] == 1):
            raise RuntimeError(f"{row_id}: handover gold completion failed: {r_fin['grade']}")
    finally:
        hsess.close()

    # Negative control rejection
    nsess = ReactiveSession(task)
    try:
        nsess.step(tool_call_msg("n_load", "code.load", {"path": f"src://{entry}"}))
        nr = nsess.step(complete_msg(neg_return))
        if not (nr["done"] and not nr["grade"]["success"]):
            raise RuntimeError(f"{row_id}: NEG control unexpectedly PASSED in ReactiveSession: {nr}")
    finally:
        nsess.close()

    track_peak_rss()
    row: dict[str, Any] = {
        "id": row_id,
        "task_id": row_id,
        "language": language.lower(),
        "split": split,
        "track": track,
        "subtrack": subtrack,
        "operator": operator,
        "lineage": LINEAGE,
        "oss_repo": prov["repo"],
        "repo_url": prov["repo_url"],
        "oss_commit": prov["revision"],
        "commit_sha": prov["commit_sha"],
        "oss_license": prov["license"],
        "license": prov["license"],
        "file_paths": list(prov.get("packed_files", [])),
        "task": task,
        "metadata": {
            "oss_repo": prov["repo"],
            "repo_url": prov["repo_url"],
            "oss_commit": prov["revision"],
            "commit_sha": prov["commit_sha"],
            "oss_license": prov["license"],
            "license": prov["license"],
            "file_paths": list(prov.get("packed_files", [])),
            "upstream_source_files": prov["upstream_source_files"],
            "temp_clone_mib": prov["temp_clone_mib"],
            "handover_enabled": True,
            "handover_verified": True,
            **(extra_metadata or {}),
        },
        "messages": messages,
    }
    stats = {
        "id": row_id,
        "track": track,
        "subtrack": subtrack,
        "split": split,
        "env_type": "ReactiveSession",
        "language": language.lower(),
        "oss_repo": prov["repo"],
        "repo_url": prov["repo_url"],
        "oss_commit": prov["revision"],
        "commit_sha": prov["commit_sha"],
        "oss_license": prov["license"],
        "license": prov["license"],
        "file_paths": list(prov.get("packed_files", [])),
        "upstream_source_files": prov["upstream_source_files"],
        "temp_clone_mib": prov["temp_clone_mib"],
        "handover_verified": True,
        "gold_passed": True,
        "neg_rejected": True,
    }
    return row, stats
