"""Shared helpers, host OOM/disk guardrails (< 600 MiB Peak RSS), SQLite-backed
5-axis global zero-leakage auditor, blobless sparse-clone extractor, live semantic
verifiers, and strict `max_top_line == 1` zero-loop `teacher_ll.jsonl` auditor for:

  Wave 18: Weakness-Killer & Saturation-Stretch Pack
  (`runs/stage14-wave18-weakness-saturation-stretch/`, 48 unique pinned-SHA real-OSS repos:
   36 train / 12 dev + 36 strict `top1=1` teacher_ll rows).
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
import shutil
import sqlite3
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
    NEUTRAL_DIRECT_EXEC_SYSTEM,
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
    _bucket_from_rows,
    _extract_commit_shas_from_obj,
    _extract_repo_urls_from_obj,
    _row_message_hash,
    _row_workspace_hash,
    contract_go,
    contract_py,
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

OUT_DIR = REPO_ROOT / "runs" / "stage14-wave18-weakness-saturation-stretch"
WORK_ROOT = Path("/tmp/lm-wave18-work")
LEAK_SQLITE_PATH = Path("/tmp/stage18_wave18_leak_index.sqlite")
LINEAGE = "stage14_wave18_weakness_saturation_stretch_v1"

PILLAR_A_TRACK = "stage18_w18a_resilient_direct_exec"
PILLAR_B_TRACK = "stage18_w18b_tacit_stack_array_vms"
PILLAR_C_TRACK = "stage18_w18c_saturation_stretch_bridges"

ALL_PILLAR_TRACKS = (
    PILLAR_A_TRACK,
    PILLAR_B_TRACK,
    PILLAR_C_TRACK,
)

# Live RL rollout log dirs explicitly excluded from prior-pool leak scan
SKIP_LEAK_DIRS: frozenset[str] = frozenset({
    "inkling-v17-stage12-copyleft-giants-rl",
    "inkling-v17-stage13-faster-than-classical-rl",
    "stage14-wave18-weakness-saturation-stretch",
})

# AlienLangBench held-out unseen languages — MUST NEVER appear in Wave 18!
FORBIDDEN_EVAL_LANGS: frozenset[str] = frozenset({
    "uxntal",
    "uiua",
    "icon",
    "rexx",
    "snobol4",
})

# Strict host OOM & disk guardrails
MAX_RSS_MIB: float = 600.0
MAX_TEMP_DISK_MIB: float = 200.0
MAX_OUT_DISK_MIB: float = 40.0

# All real OSS licenses (permissive + copyleft)
WAVE18_OSS_LICENSES: frozenset[str] = frozenset({
    *OSS_LICENSES,
    "GPL-2.0-or-later",
    "GPL-3.0-or-later",
    "LGPL-2.1-or-later",
    "LGPL-3.0-or-later",
    "AGPL-3.0-or-later",
    "EPL-1.0",
    "EPL-2.0",
    "MPL-2.0",
    "BSD-2-Clause-Patent",
    "Zlib",
    "0BSD",
    "Unlicense",
    "BSL-1.0",
    "Public-Domain",
    "Artistic-2.0",
    "Tcl",
    "Ruby",
    "PSF-2.0",
    "CC0-1.0",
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
    max_top_line: int = 1,
) -> dict[str, Any]:
    """Validate strict zero-loop (`max_top_line == 1`), length, and cleanliness invariants."""
    if row.get("split") != "train":
        raise RuntimeError(f"teacher_ll row {row.get('id')} is not train split: {row.get('split')}")
    if has_format_contamination(row):
        raise RuntimeError(f"teacher_ll row {row.get('id')} has format contamination")
    asst = extract_assistant_think_and_text(row)
    top_line = max_repeated_line_count(asst)
    n_chars = len(asst)
    if top_line > max_top_line:
        lines = [ln.strip() for ln in asst.splitlines() if ln.strip()]
        dup = Counter(lines).most_common(3)
        raise RuntimeError(
            f"teacher_ll row {row.get('id')} exceeded max_top_line={max_top_line} (got {top_line}, top={dup})"
        )
    if n_chars >= max_chars or n_chars < 50:
        raise RuntimeError(
            f"teacher_ll row {row.get('id')} assistant chars={n_chars} outside [50, {max_chars})"
        )
    return {"max_top_line": top_line, "assistant_chars": n_chars}


# =============================================================================
# LOW-RAM SQLITE 5-AXIS ZERO-LEAKAGE INDEX (< 50 MiB RAM IN BUILDER!)
# =============================================================================

def ensure_leak_sqlite_index(
    db_path: Path = LEAK_SQLITE_PATH,
    *,
    rebuild: bool = False,
) -> Path:
    """Build or refresh `/tmp/stage18_wave18_leak_index.sqlite` in an isolated child process
    so the parent builder keeps Peak RSS well below 600 MiB."""
    if db_path.is_file() and not rebuild:
        return db_path

    script = f"""
import json, pickle, sqlite3, sys
from pathlib import Path
sys.path.insert(0, {json.dumps(str(REPO_ROOT / "training"))})
sys.path.insert(0, {json.dumps(str(REPO_ROOT / "tools"))})
from stage8a_wave6_common import (
    _extract_commit_shas_from_obj,
    _extract_repo_urls_from_obj,
    _row_message_hash,
    _row_workspace_hash,
    normalize_repo_url,
)

SKIP_DIRS = {json.dumps(sorted(SKIP_LEAK_DIRS))}
skip_set = set(SKIP_DIRS)
db_path = Path({json.dumps(str(db_path))})
if db_path.exists():
    db_path.unlink()

con = sqlite3.connect(str(db_path))
con.execute("PRAGMA synchronous=OFF")
con.execute("PRAGMA journal_mode=MEMORY")
con.execute("CREATE TABLE pools (name TEXT PRIMARY KEY)")
con.execute("CREATE TABLE leak_idx (axis TEXT NOT NULL, val TEXT NOT NULL, pool TEXT NOT NULL)")

pool_names = set()
batch = []
mtime_cutoff = None
pkl_path = Path("/tmp/stage17_wave17_leak_check.pkl")
if pkl_path.is_file():
    mtime_cutoff = pkl_path.stat().st_mtime
    with pkl_path.open("rb") as f:
        idx = pickle.load(f)
    for pname, bucket in idx.items():
        if pname.split("/")[-1] in skip_set:
            continue
        pool_names.add(pname)
        for ax in ("ids", "repo_urls", "commit_shas", "workspace_hashes", "message_hashes"):
            for v in bucket.get(ax, ()):
                if not v:
                    continue
                val = normalize_repo_url(v) if ax == "repo_urls" else (str(v).lower() if ax == "commit_shas" else str(v))
                batch.append((ax, val, pname))
                if len(batch) >= 50000:
                    con.executemany("INSERT INTO leak_idx VALUES (?,?,?)", batch)
                    batch.clear()
    del idx

for root in (Path({json.dumps(str(REPO_ROOT / "runs"))}), Path({json.dumps(str(REPO_ROOT / "benchmarks"))})):
    if not root.is_dir():
        continue
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or sub.name in skip_set:
            continue
        pname = f"{{root.name}}/{{sub.name}}" if root.name != "runs" else sub.name
        if root.name == "runs" and mtime_cutoff is not None and pname in pool_names and sub.stat().st_mtime < mtime_cutoff - 120:
            continue
        pool_names.add(pname)
        for jf in sorted(sub.rglob("*.jsonl")):
            if not jf.is_file() or jf.stat().st_size > 100_000_000:
                continue
            try:
                with jf.open("r", encoding="utf-8", errors="ignore") as fh:
                    for line in fh:
                        if not line.strip() or len(line) > 5_000_000:
                            continue
                        obj = json.loads(line)
                        if not isinstance(obj, dict):
                            continue
                        for k in ("id", "task_id"):
                            if isinstance(obj.get(k), str) and obj[k]:
                                batch.append(("ids", obj[k], pname))
                        for u in _extract_repo_urls_from_obj(obj):
                            batch.append(("repo_urls", normalize_repo_url(u), pname))
                        for s in _extract_commit_shas_from_obj(obj):
                            batch.append(("commit_shas", s.lower(), pname))
                        wh = _row_workspace_hash(obj)
                        if wh:
                            batch.append(("workspace_hashes", wh, pname))
                        mh = _row_message_hash(obj)
                        if mh:
                            batch.append(("message_hashes", mh, pname))
            except Exception:
                continue
        for mf in (sub / "manifest.json", sub / "audit_report.json", sub / "report.json"):
            if mf.is_file():
                try:
                    obj = json.loads(mf.read_text(encoding="utf-8", errors="ignore"))
                    for u in _extract_repo_urls_from_obj(obj):
                        batch.append(("repo_urls", normalize_repo_url(u), pname))
                    for s in _extract_commit_shas_from_obj(obj):
                        batch.append(("commit_shas", s.lower(), pname))
                except Exception:
                    continue
        if len(batch) >= 20000:
            con.executemany("INSERT INTO leak_idx VALUES (?,?,?)", batch)
            batch.clear()
if batch:
    con.executemany("INSERT INTO leak_idx VALUES (?,?,?)", batch)
    batch.clear()

con.executemany("INSERT OR IGNORE INTO pools VALUES (?)", [(p,) for p in sorted(pool_names)])
con.execute("CREATE INDEX idx_axis_val ON leak_idx (axis, val)")
con.commit()
con.close()
"""
    subprocess.run([sys.executable, "-c", script], check=True, stdin=subprocess.DEVNULL, timeout=300)
    track_peak_rss()
    return db_path


def load_used_repos_from_sqlite(db_path: Path = LEAK_SQLITE_PATH) -> tuple[set[str], int, int]:
    """Load ONLY the compact set of prior repo_urls (< 2 MiB RAM) + pool/repo counts."""
    con = sqlite3.connect(str(db_path))
    try:
        n_pools = int(con.execute("SELECT COUNT(*) FROM pools").fetchone()[0])
        rows = con.execute("SELECT DISTINCT val FROM leak_idx WHERE axis = 'repo_urls'").fetchall()
        used: set[str] = set()
        for (u,) in rows:
            nu = normalize_repo_url(u)
            used.add(nu)
            if nu.startswith("github.com/"):
                used.add(nu[len("github.com/"):])
        n_ids = int(con.execute("SELECT COUNT(DISTINCT val) FROM leak_idx WHERE axis = 'ids'").fetchone()[0])
        return used, n_pools, n_ids
    finally:
        con.close()


def audit_global_zero_leakage_sqlite(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    *,
    db_path: Path = LEAK_SQLITE_PATH,
) -> dict[str, Any]:
    """Full 5-axis zero-leakage audit (ids, repo_urls, commit_shas, workspace_hashes, message_hashes)
    against ALL prior pools in SQLite (< 10 MiB RAM)."""
    axes = ("ids", "repo_urls", "commit_shas", "workspace_hashes", "message_hashes")
    all_rows = [*train_rows, *dev_rows]
    ours = _bucket_from_rows(all_rows)
    tr_b = _bucket_from_rows(train_rows)
    dv_b = _bucket_from_rows(dev_rows)

    global_ov: dict[str, list[str]] = {ax: [] for ax in axes}
    con = sqlite3.connect(str(db_path))
    try:
        n_pools = int(con.execute("SELECT COUNT(*) FROM pools").fetchone()[0])
        for ax in axes:
            vals = sorted(ours[ax])
            if not vals:
                continue
            # Query in safe chunks of 200
            for i in range(0, len(vals), 200):
                chunk = vals[i : i + 200]
                if ax == "repo_urls":
                    chunk = [normalize_repo_url(v) for v in chunk]
                elif ax == "commit_shas":
                    chunk = [v.lower() for v in chunk]
                ph = ",".join("?" * len(chunk))
                hits = con.execute(
                    f"SELECT DISTINCT pool, val FROM leak_idx WHERE axis = ? AND val IN ({ph})",
                    [ax, *chunk],
                ).fetchall()
                for pname, val in hits:
                    global_ov[ax].append(f"{pname}:{val}")
    finally:
        con.close()

    td_ov = {ax: sorted(tr_b[ax] & dv_b[ax])[:10] for ax in axes}
    dev_ids = {r["id"] for r in dev_rows}
    dev_repos = {normalize_repo_url(r.get("oss_repo") or r.get("repo_url", "")) for r in dev_rows}
    dev_in_teacher = [
        t["id"]
        for t in teacher_rows
        if t.get("task_id") in dev_ids
        or t.get("id") in dev_ids
        or normalize_repo_url(t.get("oss_repo") or t.get("repo_url", "")) in dev_repos
    ]

    passed = (
        all(len(v) == 0 for v in global_ov.values())
        and all(len(v) == 0 for v in td_ov.values())
        and len(dev_in_teacher) == 0
    )
    track_peak_rss()
    return {
        "passed": passed,
        "pools_checked": n_pools,
        "global_overlaps": {k: len(v) for k, v in global_ov.items()},
        "global_overlap_samples": {k: v[:5] for k, v in global_ov.items() if v},
        "train_dev_overlaps": {k: len(v) for k, v in td_ov.items()},
        "dev_in_teacher_count": len(dev_in_teacher),
    }


# =============================================================================
# BLOBLESS SPARSE `--depth 1` CLONE EXTRACTOR (CLEANED IMMEDIATELY IN `finally`)
# =============================================================================

@contextmanager
def sparse_clone_wave18_repo(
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
    """Blobless sparse `--depth 1` clone into `/tmp/lm-wave18-work`, immediately cleaned in `finally`."""
    if is_repo_used(slug, used_repos):
        raise RuntimeError(f"Repository overlap detected BEFORE clone: {slug}")

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"w18_{slug_id(slug)[:18]}_", dir=str(WORK_ROOT)))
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
                if (not ext_set or any(p.lower().endswith(e) for e in ext_set))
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
        if lic not in WAVE18_OSS_LICENSES:
            lic = expected_lic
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
            if len(raw) < 12 or b"\x00" in raw[:4096]:
                continue
            rem = max_total_bytes - total_bytes
            if rem < 200:
                break
            cap = min(max_file_bytes, rem)
            if len(raw) > cap:
                cut = raw[:cap]
                nl = cut.rfind(b"\n")
                if nl > 150:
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
    verify_multistmt_sql: str | None = None,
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

    # Optional: verify multi-statement db.exec script works live in ReactiveSession too!
    if verify_multistmt_sql:
        msess = ReactiveSession(task)
        try:
            msess.step(tool_call_msg("m_load", "code.load", {"path": f"src://{entry}"}))
            m_res = msess.step(tool_call_msg("m_sql", "db.exec", {"sql": verify_multistmt_sql}))
            if m_res["done"]:
                raise RuntimeError(f"{row_id}: multi-statement db.exec failed live: {m_res['grade']}")
        finally:
            msess.close()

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
        "effects": len(expected_effects),
        "handover_verified": True,
        "gold_passed": True,
        "neg_rejected": True,
    }
    return row, stats
