"""Shared helpers, host OOM/disk guardrails, `/tmp/lm-wave15-work` blobless sparse-clone
extractor, exhaustive zero-leakage auditor (scanning `runs/**` and `benchmarks/**`),
and live semantic verifiers for:
  - Stage 13 / Wave 15: Faster-Than-Classical 7-Domain Pack + Fresh 1-Epoch Browser & Stack/Array VM Upkeep
    (`runs/stage13-wave15-faster-than-classical/`, 36 unique pinned-SHA real OSS repos: 26 train / 10 dev).

Hard host disk & RAM guardrails:
  - Strictly sequential (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`)
  - Blobless sparse checkout (`git clone --depth 1 --filter=blob:none --no-checkout --sparse`)
    inside `/tmp/lm-wave15-work`, deleted immediately in `try/finally`
  - Peak RSS strictly < 1200 MiB (`< 1.2 GB`), peak temp clone disk < 190 MiB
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

from stage8a_wave6_common import (  # noqa: E402
    _extract_commit_shas_from_obj,
    _extract_repo_urls_from_obj,
    audit_global_zero_leakage,
    contract_c,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
    has_bug_comment,
    load_global_leakage_index,
    make_gold_and_neg_plans,
    normalize_repo_url,
    num_case,
    observe_cli_case_live,
    rss_mib,
    run_live_plan_episode,
    sanitize_upstream_bytes,
    sanitize_upstream_text,
    slug_id,
    write_artifact_tar_gz,
)
from stage9_wave9_common import write_jsonl  # noqa: E402
from stage10_wave10_common import dir_size_mib  # noqa: E402
from stage12_wave12_part1_common import _select_tree_files  # noqa: E402
from stage13_wave13_common import (  # noqa: E402
    EXTRA_TRACK13D_HINT_PATTERNS,
    FORBIDDEN_EVAL_LANGS,
    MAX_OUT_DISK_MIB,
    MAX_RSS_MIB,
    MAX_TEMP_DISK_MIB,
    OSS_LICENSES,
    detect_oss_license,
    file_sha256,
    upstream_text_map,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_js.runner import _messages_declare_tool  # noqa: E402
from tinker_multilang.reactive import ReactiveHost, ReactiveSession, verified_messages  # noqa: E402

OUT_DIR = REPO_ROOT / "runs" / "stage13-wave15-faster-than-classical"
WORK_ROOT = Path("/tmp/lm-wave15-work")
LINEAGE = "stage15_wave15_faster_than_classical_v1"

TRACK15A_NAME = "stage15_w15_np_hard_combinatorial_primal"
TRACK15B_NAME = "stage15_w15_amortized_bayesian_mcmc_ppl"
TRACK15C_NAME = "stage15_w15_superopt_symbolic_synth"
TRACK15D_NAME = "stage15_w15_physics_circuit_eda_render_surrogate"
TRACK15E_NAME = "stage15_w15_engine1_polybench_clbg_hpc"
TRACK15F_NAME = "stage15_w15_browser_and_stack_array_vm_upkeep"

ALL_TRACK_NAMES = (
    TRACK15A_NAME,
    TRACK15B_NAME,
    TRACK15C_NAME,
    TRACK15D_NAME,
    TRACK15E_NAME,
    TRACK15F_NAME,
)

# Extended OSS licenses including GPL/LGPL/AGPL/MPL/EPL/BSD/MIT/Apache/ISC/Unlicense/0BSD/BSL/Zlib/PostgreSQL
WAVE15_OSS_LICENSES = frozenset({
    *OSS_LICENSES,
    "GPL-2.0-or-later",
    "GPL-3.0-or-later",
    "LGPL-2.1-or-later",
    "LGPL-3.0-or-later",
    "AGPL-3.0-or-later",
    "EPL-1.0",
    "Public-Domain",
})

# Strict zero-hint patterns for Track 15E unhinted numerical optimization prompts
TRACK15E_HINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    *EXTRA_TRACK13D_HINT_PATTERNS,
    ("tiling_hint", re.compile(r"\b(?:cache[\s-]*block|loop[\s-]*interchange|register[\s-]*til|simd\s+intrinsic|avx2|avx512|fma\s+intrinsic|unroll\s+by\s+\d)\b", re.I)),
    ("minimax_hint", re.compile(r"\b(?:remez|estrins?\s+scheme|horner'?s?\s+method|cody[\s-]*waite|payne[\s-]*hanek)\b", re.I)),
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


def get_peak_temp_disk_mib() -> float:
    return round(_PEAK_TEMP_DISK_MIB, 2)


def has_unhinted_leak(text: str) -> list[str]:
    hits: list[str] = []
    for name, pat in TRACK15E_HINT_PATTERNS:
        if pat.search(text or ""):
            hits.append(name)
    return hits


def load_wave15_leakage_index(
    exclude_dirs: tuple[Path, ...],
    cache_path: Path,
    rebuild: bool = False,
) -> dict[str, dict[str, set[str]]]:
    """Load exhaustive 5-axis zero-leakage index across ALL of `runs/` and `benchmarks/`."""
    exclude_resolved = {d.resolve() for d in exclude_dirs}
    exclude_names = {d.name for d in exclude_dirs}

    base_cache = cache_path
    if not rebuild and not base_cache.is_file():
        for prev in (
            Path("/tmp/stage15_wave15_leak_check.pkl"),
            Path("/tmp/stage14_wave14_leak_check.pkl"),
            Path("/tmp/stage13_wave13_leak_check.pkl"),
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
            if mtime_cutoff is None or sub.stat().st_mtime >= mtime_cutoff - 60 or key not in idx:
                b = idx.setdefault(key, {})
                for ax in ("ids", "repo_urls", "commit_shas", "workspace_hashes", "message_hashes"):
                    b.setdefault(ax, set())
                for jf in sorted(sub.rglob("*.jsonl")):
                    try:
                        if jf.stat().st_size > 100_000_000:
                            continue
                        with jf.open("r", errors="ignore") as fh:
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

    if not rebuild and base_cache.is_file():
        with base_cache.open("rb") as fh:
            idx = pickle.load(fh)
        mtime = base_cache.stat().st_mtime
        _scan_dir_into_idx(REPO_ROOT / "runs", idx, mtime)
        _scan_dir_into_idx(REPO_ROOT / "benchmarks", idx, None)
    else:
        idx = load_global_leakage_index(exclude_self_dir=exclude_dirs[0])
        _scan_dir_into_idx(REPO_ROOT / "benchmarks", idx, None)

    for name in exclude_names:
        idx.pop(name, None)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as fh:
        pickle.dump(idx, fh)
    track_peak_rss()
    return idx


@contextmanager
def sparse_clone_wave15_repo(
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
    """Blobless sparse `--depth 1` clone into `/tmp/lm-wave15-work`, immediately cleaned in `finally`."""
    global _PEAK_TEMP_DISK_MIB
    nu = normalize_repo_url(slug)
    if nu in used_repos:
        raise RuntimeError(f"Repository overlap detected BEFORE clone: {slug} ({nu})")

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"w15_{slug_id(slug)[:18]}_", dir=str(WORK_ROOT)))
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

        lic_files, picked_srcs, src_count = _select_tree_files(
            all_paths,
            exts=exts,
            preferred_prefixes=preferred_prefixes,
            min_files=min_files,
            max_files=max_files,
        )
        # Fallback if a repo has unusual extensions (e.g. .stan, .k, .bqn, .ps, .fth, .factor, .v)
        if len(picked_srcs) < min_files:
            ext_set = {e.lower() for e in exts}
            extra = [
                p for p in all_paths
                if any(p.lower().endswith(e) for e in ext_set)
                and p not in picked_srcs
                and not p.startswith(".git")
            ]
            # Prefer preferred_prefixes first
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

        tmp_mib = dir_size_mib(td)
        if tmp_mib > _PEAK_TEMP_DISK_MIB:
            _PEAK_TEMP_DISK_MIB = tmp_mib
        if tmp_mib >= MAX_TEMP_DISK_MIB:
            raise RuntimeError(
                f"Temp disk footprint for {slug} reached {tmp_mib:.2f} MiB >= {MAX_TEMP_DISK_MIB} MiB limit!"
            )

        lic, _lic_txt = detect_oss_license(rdir, lic_files, expected_lic)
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
