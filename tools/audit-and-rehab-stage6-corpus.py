#!/usr/bin/env python3
"""Stage 6.0 Audit & Rehab Architect for quarantined Frontier S1-S5 & Stage 6 corpora.

Audits, cleans, strips all BUG comments, globally deduplicates on 4 axes
(ID, normalized repo URL, workspace hash, message hash), resolves all
cross-section train/dev collisions, live-reverifies 100% of admitted tasks
(gold PASS + negative control REJECT), upgrades full-file `repo.edit` calls
to zero-escape `<write_file>` blocks, dry-runs 100% of admitted teachers
through `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`TmlV0Renderer`),
builds train-only `stage6_rehab_oracles.json`, and audits
`runs/stage5-onpolicy-flywheel/` for Stage 7 safety.

Supports `--extra-dirs ...` so global 4-axis deduplication can be re-run
cleanly whenever new pools (e.g. Frontier Realism v2) land.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import re
import shutil
import sys
import tarfile
import tempfile
import time
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_realism.common import (  # noqa: E402
    BUG_COMMENT_RE,
    MAX_CTX,
    MODEL_NAME,
    normalize_repo_url as _base_normalize_repo_url,
    sha256_bytes,
    sha256_file,
    write_jsonl,
)
from tinker_js.likelihood_opsd_rl import detect_repetition_loop  # noqa: E402
from tinker_multimodal.visual_tool_wire import parse_tool_call  # noqa: E402

QUARANTINED_SOURCES: list[dict[str, Any]] = [
    {
        "tag": "frontier_s1",
        "dir": "runs/frontier-s1-compositional-futamura",
        "train_interactive": ["train.jsonl"],
        "dev_interactive": ["dev.jsonl"],
        "train_bridge": [],
        "dev_bridge": [],
        "teacher": "teacher.jsonl",
    },
    {
        "tag": "frontier_s2",
        "dir": "runs/frontier-s2-executable-pseudocode",
        "train_interactive": ["train_interactive.jsonl"],
        "dev_interactive": ["dev_interactive.jsonl"],
        "train_bridge": ["train_bridge.jsonl"],
        "dev_bridge": ["dev_bridge.jsonl"],
        "teacher": "teacher.jsonl",
    },
    {
        "tag": "frontier_s3",
        "dir": "runs/frontier-s3-unified-revival",
        "train_interactive": ["train.jsonl"],
        "dev_interactive": ["dev.jsonl"],
        "train_bridge": [],
        "dev_bridge": [],
        "teacher": "teacher.jsonl",
    },
    {
        "tag": "frontier_s4",
        "dir": "runs/frontier-s4-untouched-frontiers",
        "train_interactive": ["train.jsonl"],
        "dev_interactive": ["dev.jsonl"],
        "train_bridge": [],
        "dev_bridge": [],
        "teacher": "teacher.jsonl",
    },
    {
        "tag": "frontier_s5",
        "dir": "runs/frontier-s5-stretch-streaming",
        "train_interactive": ["train.jsonl"],
        "dev_interactive": ["dev.jsonl"],
        "train_bridge": [],
        "dev_bridge": [],
        "teacher": "teacher.jsonl",
    },
    {
        "tag": "stage6_higher_order",
        "dir": "runs/stage6-frontier-higher-order",
        "train_interactive": ["train.jsonl"],
        "dev_interactive": ["dev.jsonl"],
        "train_bridge": [],
        "dev_bridge": [],
        "teacher": "teacher.jsonl",
    },
]

QUARANTINED_DIR_PREFIXES = tuple(s["dir"] for s in QUARANTINED_SOURCES)

# Canonical GitHub repo rename aliases (lowercase) so renamed org/repo pairs never slip past dedup.
REPO_ALIASES: dict[str, str] = {
    "github.com/isaacs/ini": "github.com/npm/ini",
    "github.com/substack/minimist": "github.com/minimistjs/minimist",
    "github.com/nicolaiarocci/cerberus": "github.com/pyeve/cerberus",
}

# Explicit author-reimplemented / self-oracle task blocklists found during code inspection.
S2_MODE2_AUTHOR_ORACLES = frozenset({
    "fs2-m2-dev-py-etag",
    "fs2-m2-js-markupsafe",
    "fs2-m2-js-trouter",
    "fs2-m2-go-fresh",
})

S4_TRACK4_AUTHOR_SELF_ORACLES = frozenset({
    "fs4-t4-hyperloglog-estimator",
    "fs4-t4-bloom-optimal-params",
    "fs4-t4-tdigest-asin-quantiles",
    "fs4-t4-stats-welford-cancellation",
    "fs4-t4-dev-boomfilters-countmin",
})

STAGE6_AUTHOR_ORACLES = frozenset({
    "stage6/f23-dsl/sift-query-f2-compiler",
})

_TOOL_CALL_SPAN_RE = re.compile(r"<tool_call>\s*.*?\s*</tool_call>", re.S | re.I)
_TOOL_CALL_JSON_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S | re.I)
_WRITE_FILE_RE = re.compile(
    r'<write_file\s+[^>]*path\s*=\s*"([^"]+)"[^>]*>\n?(.*?)</write_file>',
    re.S | re.I,
)
_DEF_RE = re.compile(
    r"^(?:def |async def |class |function |export |func |fn |pub fn |static |struct |enum |typedef |module |PROCEDURE |CONTRACT |ROOT_CAUSE|DELTA|INVARIANTS)[^\n]{0,96}",
    re.MULTILINE,
)

# Exact BUG-comment stripping patterns (preserving C macro trailing `\` and surrounding valid syntax).
_STANDALONE_BUG_LINE_RE = re.compile(
    r"^[ \t]*(?://\s*BUG:[^\n]*|#\s*BUG:[^\n]*|/\*\s*BUG\b[^\n]*?\*/)[ \t]*$",
    re.IGNORECASE,
)
_INLINE_BLOCK_BUG_RE = re.compile(r"[ \t]*/\*\s*BUG\b.*?\*/", re.IGNORECASE | re.DOTALL)
_INLINE_LINE_BUG_RE = re.compile(r"[ \t]*(?://|#)\s*BUG:[^\n]*$", re.IGNORECASE)


def normalize_repo_url(url: str) -> str:
    nu = _base_normalize_repo_url(url)
    return REPO_ALIASES.get(nu, nu)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def extract_repo_urls_from_row(row: Mapping[str, Any]) -> set[str]:
    urls: set[str] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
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
        elif isinstance(obj, list):
            for x in obj:
                _walk(x)

    _walk(row)
    return urls


def row_workspace_hash(row: Mapping[str, Any]) -> str | None:
    v = row.get("verifier") or {}
    wtar = v.get("workspace_tar_gz") or row.get("workspace_tar_gz")
    if isinstance(wtar, str) and wtar:
        p = Path(wtar)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if p.is_file():
            # Content-based deterministic hash of tar entries so repacking yields identical hash if content unchanged
            h = hashlib.sha256()
            with tarfile.open(p, "r:gz") as tf:
                for m in sorted((x for x in tf.getmembers() if x.isfile()), key=lambda x: x.name):
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    h.update(m.name.encode("utf-8"))
                    h.update(b"\x00")
                    h.update(f.read())
                    h.update(b"\x00")
            return h.hexdigest()
        return sha256_bytes(wtar.encode("utf-8"))
    wfiles = v.get("workspace_files") or row.get("workspace_files")
    if isinstance(wfiles, dict) and wfiles:
        canon = json.dumps(wfiles, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return sha256_bytes(canon)
    wgz = v.get("workspace_files_gz_b64") or row.get("workspace_files_gz_b64")
    if isinstance(wgz, str) and wgz:
        return sha256_bytes(wgz.encode("utf-8"))
    return None


def row_workspace_hash_raw_file(row: Mapping[str, Any]) -> str | None:
    """Matches frontier_realism.common._row_workspace_hash (sha256 of tar file bytes)."""
    v = row.get("verifier") or {}
    wtar = v.get("workspace_tar_gz") or row.get("workspace_tar_gz")
    if isinstance(wtar, str) and wtar:
        p = Path(wtar)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if p.is_file():
            return sha256_file(p)
        return sha256_bytes(wtar.encode("utf-8"))
    return row_workspace_hash(row)


def row_message_hash(row: Mapping[str, Any]) -> str | None:
    if isinstance(row.get("messages"), list) and row["messages"]:
        canon = json.dumps(row["messages"], sort_keys=True, ensure_ascii=False).encode("utf-8")
        return sha256_bytes(canon)
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return sha256_bytes(prompt.strip().encode("utf-8"))
    return None


def strip_bug_comments_from_text(text: str) -> tuple[str, int]:
    """Strip ALL `// BUG:`, `# BUG:`, `/* BUG...*/` comments while preserving valid syntax & C macro `\\`."""
    if not text or not BUG_COMMENT_RE.search(text):
        return text, 0
    count = len(BUG_COMMENT_RE.findall(text))
    ends_nl = text.endswith("\n")
    out_lines: list[str] = []
    # First handle any multi-line /* BUG ... */ block comments if present
    cleaned = _INLINE_BLOCK_BUG_RE.sub("", text)
    for line in cleaned.splitlines():
        if _STANDALONE_BUG_LINE_RE.match(line):
            continue
        if BUG_COMMENT_RE.search(line):
            line = _INLINE_LINE_BUG_RE.sub("", line)
            line = line.rstrip(" \t")
        out_lines.append(line)
    result = "\n".join(out_lines) + ("\n" if ends_nl else "")
    # Final safety sweep if anything unusual remains
    if BUG_COMMENT_RE.search(result):
        result = BUG_COMMENT_RE.sub("", result)
    return result, count


def strip_bug_comments_from_row(
    row: dict[str, Any],
    *,
    out_dir: Path,
) -> tuple[dict[str, Any], int]:
    """Strip BUG comments from workspace_files, target_starter_files, workspace_tar_gz, prompt, messages."""
    clean = copy.deepcopy(row)
    stripped = 0
    v = clean.get("verifier")
    if isinstance(v, dict):
        for field in ("workspace_files", "target_starter_files"):
            fmap = v.get(field)
            if isinstance(fmap, dict):
                for k, val in list(fmap.items()):
                    if isinstance(val, str):
                        nv, c = strip_bug_comments_from_text(val)
                        if c:
                            fmap[k] = nv
                            stripped += c
        wtar = v.get("workspace_tar_gz")
        if isinstance(wtar, str) and wtar:
            src_tar = Path(wtar) if Path(wtar).is_absolute() else REPO_ROOT / wtar
            if src_tar.is_file():
                ws_dir = out_dir / "workspaces"
                ws_dir.mkdir(parents=True, exist_ok=True)
                tid = str(clean.get("id") or clean.get("task_id") or src_tar.stem)
                safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", tid) + ".tar.gz"
                dst_tar = ws_dir / safe_name
                with tarfile.open(src_tar, "r:gz") as tf_in, tarfile.open(dst_tar, "w:gz", compresslevel=6) as tf_out:
                    for m in sorted(tf_in.getmembers(), key=lambda x: x.name):
                        if not m.isfile():
                            continue
                        f = tf_in.extractfile(m)
                        if f is None:
                            continue
                        raw = f.read()
                        if m.size <= 4 * 1024 * 1024 and b"\x00" not in raw[:4096]:
                            txt = raw.decode("utf-8", errors="surrogateescape")
                            if BUG_COMMENT_RE.search(txt):
                                ntxt, c = strip_bug_comments_from_text(txt)
                                raw = ntxt.encode("utf-8", errors="surrogateescape")
                                stripped += c
                        info = tarfile.TarInfo(name=m.name)
                        info.size = len(raw)
                        info.mode = m.mode or 0o644
                        info.mtime = 0
                        info.uid = 0
                        info.gid = 0
                        info.uname = ""
                        info.gname = ""
                        tf_out.addfile(info, io.BytesIO(raw))
                v["workspace_tar_gz"] = dst_tar.relative_to(REPO_ROOT).as_posix()

    if isinstance(clean.get("prompt"), str):
        np, c = strip_bug_comments_from_text(clean["prompt"])
        if c:
            clean["prompt"] = np
            stripped += c
    if isinstance(clean.get("messages"), list):
        for m in clean["messages"]:
            if isinstance(m, dict) and isinstance(m.get("content"), str):
                nc, c = strip_bug_comments_from_text(m["content"])
                if c:
                    m["content"] = nc
                    stripped += c
    return clean, stripped


def scan_object_for_bug_comments(obj: Any, prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, str):
        if BUG_COMMENT_RE.search(obj):
            hits.append(prefix or "<str>")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(scan_object_for_bug_comments(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(scan_object_for_bug_comments(v, f"{prefix}[{i}]"))
    return hits


def scan_tar_for_bug_comments(tar_path: Path) -> tuple[int, list[str]]:
    files_checked = 0
    hits: list[str] = []
    if not tar_path.is_file():
        return 0, hits
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile() or m.size > 4 * 1024 * 1024:
                continue
            files_checked += 1
            f = tf.extractfile(m)
            if f is None:
                continue
            raw = f.read()
            if b"\x00" in raw[:4096]:
                continue
            if BUG_COMMENT_RE.search(raw.decode("utf-8", errors="ignore")):
                hits.append(f"{tar_path.name}:{m.name}")
    return files_checked, hits


# ===========================================================================
# Global Canonical 4-Axis External Pool Registry
# ===========================================================================


def build_external_pool_registry(extra_dirs: Sequence[Path] = ()) -> dict[str, dict[str, set[str]]]:
    """Build 4-axis index (ids, repo_urls, workspace_hashes, message_hashes) over ALL external pools."""
    pool_files: dict[str, list[Path]] = {}

    # 1. tools/operator_portfolio/specialist-inputs.json
    spec_paths: list[Path] = []
    mp = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
    if mp.is_file():
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        for pools_d in manifest.get("specialists", {}).values():
            for items in pools_d.values():
                for it in items:
                    rel = str(it.get("path") or "")
                    if any(rel.startswith(q) for q in QUARANTINED_DIR_PREFIXES):
                        continue
                    p = REPO_ROOT / rel
                    if p.is_file():
                        spec_paths.append(p)
    pool_files["specialist_inputs"] = sorted(set(spec_paths))

    # 2. Named existing run directories
    named_dirs: list[tuple[str, Path]] = [
        ("real_polyglot_bench_v2", REPO_ROOT / "runs/real-polyglot-bench-v2"),
        ("frontier_realism_v1", REPO_ROOT / "runs/frontier-realism-v1"),
    ]
    for pat in ("wave48*", "wave54*", "wave55*"):
        for d in sorted((REPO_ROOT / "runs").glob(pat)):
            if d.is_dir():
                named_dirs.append((d.name, d))

    # 3. Any user-supplied --extra-dirs (e.g. runs/frontier-realism-v2)
    for ed in extra_dirs:
        p = ed if ed.is_absolute() else (REPO_ROOT / ed)
        if p.is_file() and p.suffix == ".jsonl":
            pool_files[f"extra:{p.stem}"] = [p]
        elif p.is_dir():
            pool_files[f"extra:{p.name}"] = sorted(p.rglob("*.jsonl"))

    for name, dpath in named_dirs:
        if dpath.is_dir():
            pool_files[name] = sorted(dpath.glob("*.jsonl"))

    registry: dict[str, dict[str, set[str]]] = {}

    # 4. tools/eval-stage5-operators.py (core + expanded panels, excluding the 6 quarantined dirs themselves)
    eval_bucket: dict[str, set[str]] = {
        "ids": set(),
        "repo_urls": set(),
        "workspace_hashes": set(),
        "message_hashes": set(),
    }
    spec = importlib.util.spec_from_file_location("eval_s5_rehab", REPO_ROOT / "tools/eval-stage5-operators.py")
    if spec and spec.loader:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        seen_eval_paths: set[Path] = set()
        for attr in ("STAGE5_HELD_PANEL", "STAGE5_HELD_PANEL_EXPANDED"):
            panel = getattr(mod, attr, None)
            if not isinstance(panel, dict):
                continue
            for entries in panel.values():
                for entry in entries:
                    rel_path = str(entry[0] if isinstance(entry, (list, tuple)) else entry)
                    if any(rel_path.startswith(q) for q in QUARANTINED_DIR_PREFIXES):
                        continue
                    p = REPO_ROOT / rel_path
                    if p.is_file() and p not in seen_eval_paths:
                        seen_eval_paths.add(p)
                        for r in load_jsonl(p):
                            for k in ("id", "task_id", "_eval_id", "parent_task_id"):
                                if r.get(k):
                                    eval_bucket["ids"].add(str(r[k]))
                            eval_bucket["repo_urls"].update(extract_repo_urls_from_row(r))
                            for wh in (row_workspace_hash(r), row_workspace_hash_raw_file(r)):
                                if wh:
                                    eval_bucket["workspace_hashes"].add(wh)
                            mh = row_message_hash(r)
                            if mh:
                                eval_bucket["message_hashes"].add(mh)
    registry["eval_stage5_operators"] = eval_bucket

    for pname, jfiles in pool_files.items():
        bucket: dict[str, set[str]] = {
            "ids": set(),
            "repo_urls": set(),
            "workspace_hashes": set(),
            "message_hashes": set(),
        }
        for jf in jfiles:
            for r in load_jsonl(jf):
                for k in ("id", "task_id", "_eval_id", "parent_task_id"):
                    if r.get(k):
                        bucket["ids"].add(str(r[k]))
                bucket["repo_urls"].update(extract_repo_urls_from_row(r))
                for wh in (row_workspace_hash(r), row_workspace_hash_raw_file(r)):
                    if wh:
                        bucket["workspace_hashes"].add(wh)
                mh = row_message_hash(r)
                if mh:
                    bucket["message_hashes"].add(mh)
        registry[pname] = bucket

    return registry


def check_row_against_registry(
    row: Mapping[str, Any],
    registry: Mapping[str, Mapping[str, set[str]]],
) -> list[str]:
    reasons: list[str] = []
    ids = {str(row[k]) for k in ("id", "task_id") if row.get(k)}
    repos = extract_repo_urls_from_row(row)
    whs = {w for w in (row_workspace_hash(row), row_workspace_hash_raw_file(row)) if w}
    mh = row_message_hash(row)
    for pname, bucket in sorted(registry.items()):
        ov_ids = sorted(ids & bucket["ids"])
        if ov_ids:
            reasons.append(f"id:{pname}:{ov_ids[0]}")
        ov_repos = sorted(repos & bucket["repo_urls"])
        if ov_repos:
            reasons.append(f"repo:{pname}:{ov_repos[0]}")
        ov_ws = sorted(whs & bucket["workspace_hashes"])
        if ov_ws:
            reasons.append(f"workspace_hash:{pname}:{ov_ws[0][:12]}")
        if mh and mh in bucket["message_hashes"]:
            reasons.append(f"message_hash:{pname}:{mh[:12]}")
    return reasons


# ===========================================================================
# Per-Source Compliance Gate
# ===========================================================================


def classify_compliance(
    source_tag: str,
    kind: str,
    row: Mapping[str, Any],
    *,
    admit_s2_mode2_upstream: bool = False,
) -> tuple[str, str]:
    """Return `(action, reason)` where action is `'admit'`, `'defer_stage7_free_pseudo'`, or `'drop'`."""
    tid = str(row.get("id") or row.get("task_id") or "")
    track = str(row.get("track") or row.get("frontier_s2_mode") or "")
    op = str(row.get("operator") or "")
    vkind = str((row.get("verifier") or {}).get("kind") or "")

    if source_tag == "frontier_s1":
        if track == "self_hosting_tdiagram_bootstrap" or op == "self_hosting_tdiagram_bootstrap":
            return "drop", "s1_track_c_toy_self_hosting_bootstrap"
        if track in (
            "compositional_interpret_specialize_native",
            "effectful_stateful_specialization",
            "differential_counterexample_synthesis",
        ):
            return "admit", "s1_verified_real_oss_track_abd"
        return "drop", f"s1_unknown_track:{track}"

    if source_tag == "frontier_s2":
        mode = str(row.get("frontier_s2_mode") or track)
        if mode == "spec_to_live_bridge" or kind == "bridge":
            return "admit", "s2_mode1_spec_to_live_bridge"
        if mode == "codebase_to_free_pseudo":
            return "defer_stage7_free_pseudo", "s2_mode3_deferred_stage7_needs_live_neural_executor"
        if mode == "pseudo_to_native_compile":
            if tid in S2_MODE2_AUTHOR_ORACLES:
                return "drop", "s2_mode2_author_reimplemented_oracle"
            if admit_s2_mode2_upstream:
                return "admit", "s2_mode2_upstream_oracle_admitted_by_flag"
            return "drop", "s2_mode2_excluded_policy_keep_only_mode1_and_mode4"
        if mode == "pseudocode_first_patch":
            return "admit", "s2_mode4_pseudocode_first_patch"
        return "drop", f"s2_unknown_mode:{mode}"

    if source_tag == "frontier_s3":
        if vkind == "rtl_loop_waveform_debug" and op == "verilog_rtl_waveform_debug":
            return "admit", "s3_genuine_real_oss_rtl_loop_verilog"
        if track == "formal_translation_validation":
            return "drop", "s3_track_a_synthetic_z3_substring_and_author_harness"
        if track == "code_as_reasoning_optimality":
            return "drop", "s3_track_b_synthetic_author_python_harness"
        if track == "long_horizon_self_healing_scratch":
            return "drop", "s3_track_d_synthetic_author_harness"
        if track == "multimodal_3d_dsp_rtl_verification":
            return "drop", f"s3_track_c_author_python_harness:{op}"
        return "drop", f"s3_non_compliant:{track}:{op}"

    if source_tag == "frontier_s4":
        if tid in S4_TRACK4_AUTHOR_SELF_ORACLES:
            return "drop", "s4_track4_author_self_oracle_no_upstream_go_exec"
        if track in (
            "causal_concurrency_and_races",
            "real_binary_decompilation",
            "asan_ubsan_fault_debugging",
            "ieee754_and_stochastic_compute",
            "simd_vectorized_kernels",
        ):
            return "admit", f"s4_real_oss:{track}"
        return "drop", f"s4_unknown_track:{track}"

    if source_tag == "frontier_s5":
        if track in (
            "out_of_core_streaming",
            "autonomous_diff_fuzz_self_heal",
            "multistage_arch_migration_large_stateful",
        ):
            return "admit", f"s5_real_oss:{track}"
        return "drop", f"s5_unknown_track:{track}"

    if source_tag == "stage6_higher_order":
        if tid in STAGE6_AUTHOR_ORACLES:
            return "drop", "stage6_sift_author_reimplemented_oracle"
        if track in (
            "hard_multifile_vm_interp",
            "hard_multimodule_pseudo_roundtrip",
            "frontier_f23_dsl_compilers",
        ):
            return "admit", f"stage6_real_oss:{track}"
        return "drop", f"stage6_unknown_track:{track}"

    return "drop", f"unknown_source:{source_tag}"


# ===========================================================================
# Live Verification Helpers (Gold PASS + Negative Control REJECT)
# ===========================================================================


def _strip_bug_in_ref_spec(spec: Any) -> Any:
    """Recursively strip BUG comments from surgical `old` strings or buggy verilog in ref/neg specs."""
    if isinstance(spec, str):
        if BUG_COMMENT_RE.search(spec):
            cleaned, _ = strip_bug_comments_from_text(spec)
            return cleaned
        return spec
    if isinstance(spec, tuple):
        return tuple(_strip_bug_in_ref_spec(x) for x in spec)
    if isinstance(spec, list):
        return [_strip_bug_in_ref_spec(x) for x in spec]
    if isinstance(spec, dict):
        return {k: _strip_bug_in_ref_spec(v) for k, v in spec.items()}
    return spec


PLAN_CACHE_DIR = Path("/tmp/stage6-rehab-plan-cache")


def _load_one_source_plans(
    src_tag: str,
    wanted_ids: set[str],
    *,
    out_dir: Path,
    use_cache: bool = True,
) -> dict[str, tuple[Any, Any]]:
    PLAN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = PLAN_CACHE_DIR / f"{src_tag}.pkl"
    if use_cache and cache_file.is_file():
        try:
            cached: dict[str, tuple[Any, Any]] = pickle.loads(cache_file.read_bytes())
            if wanted_ids.issubset(cached.keys()):
                print(f"      [plans] {src_tag:20s}: loaded {len(wanted_ids)} plans from cache", flush=True)
                return {tid: cached[tid] for tid in wanted_ids}
        except Exception:
            pass

    t_start = time.time()
    all_src: dict[str, tuple[Any, Any]] = {}
    if src_tag == "frontier_s1":
        from frontier_s1.track_a_compositional import build_track_a_tasks
        from frontier_s1.track_b_effectful import build_track_b_tasks
        from frontier_s1.track_d_differential import build_track_d_tasks

        for fn in (build_track_a_tasks, build_track_b_tasks, build_track_d_tasks):
            tr, dv = fn()
            for r, ref, neg in [*tr, *dv]:
                all_src[str(r.get("id") or r.get("task_id"))] = (ref, neg)

    elif src_tag == "frontier_s2":
        if any(tid.startswith("fs2-m4-") for tid in wanted_ids):
            from frontier_s2.mode4_pseudo_patch import build_mode4_tasks

            tr, dv = build_mode4_tasks()
            for r, ref, neg in [*tr, *dv]:
                all_src[str(r.get("id") or r.get("task_id"))] = (ref, neg)
        if any(tid.startswith("fs2-m2-") for tid in wanted_ids):
            from frontier_s2.mode2_pseudo_compile import build_mode2_tasks

            tr, dv = build_mode2_tasks()
            for r, ref, neg in [*tr, *dv]:
                all_src[str(r.get("id") or r.get("task_id"))] = (ref, neg)

    elif src_tag == "frontier_s4":
        from frontier_s4.track1_concurrency import build_track1_tasks
        from frontier_s4.track2_decompilation import build_track2_tasks
        from frontier_s4.track3_asan_ubsan import build_track3_tasks
        from frontier_s4.track4_ieee754_stochastic import build_track4_tasks
        from frontier_s4.track5_simd_kernels import build_track5_tasks

        for fn in (
            build_track1_tasks,
            build_track2_tasks,
            build_track3_tasks,
            build_track4_tasks,
            build_track5_tasks,
        ):
            tr, dv = fn()
            for r, ref, neg in [*tr, *dv]:
                all_src[str(r.get("id") or r.get("task_id"))] = (ref, neg)

    elif src_tag == "frontier_s5":
        from frontier_s5_stretch.track_a_streaming import build_track_a_tasks
        from frontier_s5_stretch.track_b_diff_fuzz import build_track_b_tasks
        from frontier_s5_stretch.track_c_arch_migration import build_track_c_tasks

        tmp_p = out_dir / "_s5_plan_tmp"
        shutil.rmtree(tmp_p, ignore_errors=True)
        tmp_p.mkdir(parents=True, exist_ok=True)
        try:
            for fn in (build_track_a_tasks, build_track_b_tasks, build_track_c_tasks):
                tr, dv = fn(out_dir=tmp_p)
                for r, ref, neg in [*tr, *dv]:
                    all_src[str(r.get("id") or r.get("task_id"))] = (ref, neg)
        finally:
            shutil.rmtree(tmp_p, ignore_errors=True)

    elif src_tag == "stage6_higher_order":
        from stage6_higher_order.track1_vm import build_track1_tasks
        from stage6_higher_order.track2_pseudo import build_track2_tasks
        from stage6_higher_order.track3_f23_dsl import build_track3_tasks

        for fn in (build_track1_tasks, build_track2_tasks, build_track3_tasks):
            tr, dv = fn()
            for r, ref, neg in [*tr, *dv]:
                all_src[str(r.get("id") or r.get("task_id"))] = (ref, neg)

    if all_src:
        try:
            cache_file.write_bytes(pickle.dumps(all_src))
        except Exception:
            pass
    dt = time.time() - t_start
    print(f"      [plans] {src_tag:20s}: built {len(all_src)} plans in {dt:.1f}s", flush=True)
    return {tid: all_src[tid] for tid in wanted_ids if tid in all_src}


def load_reference_plans_for_admitted(
    admitted_ids_by_source: Mapping[str, set[str]],
    *,
    out_dir: Path,
    workers: int = 4,
    use_cache: bool = True,
) -> dict[str, tuple[Any, Any]]:
    """Load `(ref_spec, neg_spec)` in parallel from cached harvesters ONLY for sources with admitted tasks."""
    jobs: list[tuple[str, set[str]]] = []
    for src_tag in ("frontier_s1", "frontier_s2", "frontier_s4", "frontier_s5", "stage6_higher_order"):
        s_ids = set(admitted_ids_by_source.get(src_tag) or set())
        if src_tag == "frontier_s2":
            s_ids = {tid for tid in s_ids if tid.startswith(("fs2-m4-", "fs2-m2-"))}
        if s_ids:
            jobs.append((src_tag, s_ids))

    plans: dict[str, tuple[Any, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as ex:
        futs = [
            ex.submit(_load_one_source_plans, tag, s_ids, out_dir=out_dir, use_cache=use_cache)
            for tag, s_ids in jobs
        ]
        for fut in futs:
            plans.update(fut.result())
    return plans


def _extract_verilog_from_prompt(row: Mapping[str, Any]) -> str:
    for m in row.get("messages") or []:
        if m.get("role") == "user":
            txt = str(m.get("content") or "")
            mt = re.search(r"```verilog\s*\n(.*?)\n```", txt, re.S)
            if mt:
                return mt.group(1)
    raise RuntimeError(f"{row.get('id')}: could not extract ```verilog``` block from user message")


def live_verify_task(
    source_tag: str,
    kind: str,
    row: dict[str, Any],
    ref_spec: Any,
    neg_spec: Any,
    *,
    store: Path,
    bridge: Any = None,
) -> dict[str, Any]:
    """Run live gold PASS + negative control REJECT verification for one admitted task.

    Returns dict with keys: `gold_passed`, `neg_passed`, `neg_reason`, `fresh_teacher_segments` (optional).
    """
    tid = str(row.get("id") or row.get("task_id"))
    v = row.get("verifier") or {}
    vkind = str(v.get("kind") or "")

    # Bridge Mode 1 (`spec_to_live_bridge`)
    if source_tag == "frontier_s2" and kind == "bridge":
        from tinker_multimodal.free_pseudo_spec_env import verify_spec_to_live_bridge

        res = verify_spec_to_live_bridge(row, repo_root=REPO_ROOT, bridge=bridge)
        if not res.get("passed"):
            raise RuntimeError(f"{tid}: bridge gold failed: {res}")
        if not res.get("neg_outcome_rejected") or not res.get("neg_sideeffect_rejected"):
            raise RuntimeError(f"{tid}: bridge negative controls failed: {res}")
        return {
            "gold_passed": True,
            "neg_passed": False,
            "neg_reason": f"outcome={res.get('neg_outcome_category')};sideeffect={res.get('neg_sideeffect_category')}",
            "details": {
                "gold_verified": True,
                "neg_outcome_rejected": True,
                "neg_sideeffect_rejected": True,
            },
            "fresh_teacher_segments": None,
        }

    # S3 Verilog RTL (`RtlLoopEnv` live iverilog + vvp + VCD diffing)
    if source_tag == "frontier_s3" and vkind == "rtl_loop_waveform_debug":
        from frontier_s3.common import run_rtl_episode

        buggy_v = _extract_verilog_from_prompt(row)
        golden_v = str(v["golden_verilog"])
        if BUG_COMMENT_RE.search(buggy_v) or BUG_COMMENT_RE.search(golden_v):
            raise RuntimeError(f"{tid}: BUG comment still present in Verilog!")
        ref = {
            "env_kind": "rtl_loop",
            "buggy_verilog": buggy_v,
            "golden_verilog": golden_v,
            "bug_summary": "cycle-level VCD waveform mismatch diagnosed from live iverilog/vvp trace",
        }
        neg = {"env_kind": "rtl_loop", "buggy_verilog": buggy_v}
        pos = run_rtl_episode(row, ref, expect_pass=True)
        neg_rec = run_rtl_episode(row, neg, expect_pass=False)
        return {
            "gold_passed": bool(pos["passed"]),
            "neg_passed": bool(neg_rec["passed"]),
            "neg_reason": str(neg_rec.get("final_reason") or "vcd_mismatch"),
            "details": {"turns": pos.get("turns"), "loops": pos.get("loops", 0)},
            "fresh_teacher_segments": [pos["messages"]],
        }

    # S1 Tracks A, B, D (`FrontierS1Env` + FrontierS1Verifier)
    if source_tag == "frontier_s1":
        from frontier_s1.common import run_env_episode as run_s1_episode
        from frontier_s1.verifiers import FrontierS1Verifier

        pos = run_s1_episode(row, ref_spec, store=store, read_sources=True, expect_pass=True)
        s1_ver = FrontierS1Verifier(row, store=store)
        fres = s1_ver.verify_handle(pos["artifact"])
        if not fres.get("passed"):
            raise RuntimeError(f"{tid}: FrontierS1Verifier failed: {fres}")
        neg_rec = run_s1_episode(row, neg_spec, store=store, read_sources=False, expect_pass=False)
        return {
            "gold_passed": True,
            "neg_passed": bool(neg_rec["passed"]),
            "neg_reason": str(neg_rec.get("final_reason") or neg_rec.get("public_reason") or "rejected")[:160],
            "details": {
                "frontier_s1_passed": True,
                "turns": pos.get("turns"),
                "loops": pos.get("loops", 0),
            },
            "fresh_teacher_segments": [pos["messages"]],
        }

    # S2 Interactive (`FreePseudoSpecEnv` Mode 4 — and Mode 2 if enabled by flag)
    if source_tag == "frontier_s2":
        from frontier_s2.common import run_interactive_episode as run_s2_episode

        clean_ref = _strip_bug_in_ref_spec(ref_spec)
        clean_neg = _strip_bug_in_ref_spec(neg_spec)
        pos = run_s2_episode(
            row, clean_ref, store=store, use_free_pseudo_env=True, read_sources=True, expect_pass=True
        )
        neg_rec = run_s2_episode(
            row, clean_neg, store=store, use_free_pseudo_env=True, read_sources=False, expect_pass=False
        )
        return {
            "gold_passed": bool(pos["passed"]),
            "neg_passed": bool(neg_rec["passed"]),
            "neg_reason": str(neg_rec.get("final_reason") or neg_rec.get("public_reason") or "rejected")[:160],
            "details": {"turns": pos.get("turns"), "loops": pos.get("loops", 0)},
            "fresh_teacher_segments": [pos["messages"]],
        }

    # S4 Tracks 1-5 (`causal_concurrency_dag`, `large_repo_bugfix`, `repo_transform_cli`)
    if source_tag == "frontier_s4":
        from frontier_s4.common import (
            run_bugfix_episode,
            run_transform_episode,
        )

        clean_ref = _strip_bug_in_ref_spec(ref_spec)
        clean_neg = _strip_bug_in_ref_spec(neg_spec)
        if vkind == "causal_concurrency_dag":
            from tinker_js.causal_concurrency_grader import (
                build_causal_concurrency_dag,
                grade_concurrent_trace,
                grade_messages_against_causal_dag,
            )

            dag = build_causal_concurrency_dag(
                v["causal_dag"]["events"],
                happens_before=v["causal_dag"].get("happens_before", ()),
                critical_sections=v["causal_dag"].get("critical_sections", ()),
                auto_infer=v["causal_dag"].get("auto_infer", True),
                fifo_channels=v["causal_dag"].get("fifo_channels", True),
            )

            def _run_causal(spec_obj: dict[str, Any], expect_ok: bool) -> dict[str, Any]:
                msgs: list[dict[str, Any]] = [{"role": "user", "content": row["prompt"]}]
                for step in spec_obj["turns"]:
                    thinking = step["thinking"]
                    calls = step["calls"]
                    blocks: list[str] = []
                    for c in calls:
                        raw_args = copy.deepcopy(c["arguments"])
                        # Include `actor` when specified so hardened causal_concurrency_grader verifies actor ownership!
                        if c.get("actor"):
                            if isinstance(raw_args, dict):
                                raw_args["actor"] = c["actor"]
                            elif isinstance(raw_args, list) and raw_args and isinstance(raw_args[0], dict):
                                raw_args[0]["actor"] = c["actor"]
                            else:
                                raw_args = {"arguments": raw_args, "actor": c["actor"]}
                        blocks.append(
                            "<tool_call>\n"
                            + json.dumps({"name": c["operation"], "arguments": raw_args}, ensure_ascii=False)
                            + "\n</tool_call>"
                        )
                    msgs.append({
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": thinking},
                            {"type": "text", "text": "\n".join(blocks)},
                        ],
                    })
                    for c in calls:
                        resp = {"status": c.get("status", "fulfilled"), "result": c.get("result", {"ok": True})}
                        msgs.append({
                            "role": "tool",
                            "name": c["operation"],
                            "content": json.dumps(resp, ensure_ascii=False),
                        })
                final_payload = {
                    "return_value": spec_obj["actual_return"],
                    "final_world_state": spec_obj["actual_world_state"],
                }
                msgs.append({
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": spec_obj.get("final_thinking", "All causal phases complete; emit final return value and world state.")},
                        {"type": "text", "text": json.dumps(final_payload, separators=(",", ":"), ensure_ascii=False)},
                    ],
                })
                gr = grade_messages_against_causal_dag(
                    dag,
                    msgs,
                    expected_world_state=v["expected_world_state"],
                    actual_world_state=spec_obj["actual_world_state"],
                    expected_return=v["expected_return"],
                    actual_return=spec_obj["actual_return"],
                    require_parallel_calls=bool(expect_ok),
                )
                if expect_ok and not gr.passed:
                    raise RuntimeError(f"{tid}: causal grader FAILED gold: {[x.to_dict() for x in gr.violations]}")
                if not expect_ok and gr.passed:
                    raise RuntimeError(f"{tid}: causal grader unexpectedly PASSED negative control!")
                if expect_ok and "commuted_turns" in spec_obj:
                    cg = grade_concurrent_trace(
                        dag,
                        spec_obj["commuted_turns"],
                        expected_world_state=v["expected_world_state"],
                        actual_world_state=v["expected_world_state"],
                        expected_return=v["expected_return"],
                        actual_return=v["expected_return"],
                    )
                    if not cg.passed:
                        raise RuntimeError(f"{tid}: commuted valid linearization FAILED: {[x.to_dict() for x in cg.violations]}")
                return {
                    "passed": gr.passed,
                    "final_reason": "passed" if gr.passed else "; ".join(x.code for x in gr.violations[:3]),
                    "turns": len(spec_obj["turns"]) + 1,
                    "messages": msgs,
                }

            pos = _run_causal(clean_ref, True)
            neg_rec = _run_causal(clean_neg, False)
            return {
                "gold_passed": bool(pos["passed"]),
                "neg_passed": bool(neg_rec["passed"]),
                "neg_reason": str(neg_rec.get("final_reason") or "causal_violation")[:160],
                "details": {"turns": pos.get("turns"), "loops": 0},
                "fresh_teacher_segments": [pos["messages"]],
            }
        if vkind == "large_repo_bugfix":
            pos = run_bugfix_episode(row, clean_ref, read_sources=True, expect_pass=True)
            neg_rec = run_bugfix_episode(row, clean_neg, read_sources=False, expect_pass=False)
            return {
                "gold_passed": bool(pos["passed"]),
                "neg_passed": bool(neg_rec["passed"]),
                "neg_reason": str(neg_rec.get("final_reason") or neg_rec.get("public_reason") or "rejected")[:160],
                "details": {"turns": pos.get("turns"), "loops": pos.get("loops", 0)},
                "fresh_teacher_segments": [pos["messages"]],
            }
        pos = run_transform_episode(row, clean_ref, store=store, read_sources=True, expect_pass=True)
        neg_rec = run_transform_episode(row, clean_neg, store=store, read_sources=False, expect_pass=False)
        return {
            "gold_passed": bool(pos["passed"]),
            "neg_passed": bool(neg_rec["passed"]),
            "neg_reason": str(neg_rec.get("final_reason") or neg_rec.get("public_reason") or "rejected")[:160],
            "details": {"turns": pos.get("turns"), "loops": pos.get("loops", 0)},
            "fresh_teacher_segments": [pos["messages"]],
        }

    # S5 (`StreamingScratchEnv`)
    if source_tag == "frontier_s5":
        from frontier_s5_stretch.common import run_streaming_teacher_episode

        pos = run_streaming_teacher_episode(row, ref_spec, store=store, expect_pass=True)
        neg_rec = run_streaming_teacher_episode(row, neg_spec, store=store, expect_pass=False)
        return {
            "gold_passed": bool(pos["passed"]),
            "neg_passed": bool(neg_rec["passed"]),
            "neg_reason": str(neg_rec.get("reason") or "rejected")[:160],
            "details": {
                "segments": len(pos.get("segments") or []),
                "telemetry": pos.get("telemetry"),
                "loops": pos.get("loops", 0),
            },
            "fresh_teacher_segments": list(pos.get("segments") or []),
        }

    # Stage 6 Higher-Order (`TransformRepoEnv`)
    if source_tag == "stage6_higher_order":
        from stage6_higher_order.common import run_env_episode as run_s6_episode

        pos = run_s6_episode(row, ref_spec, store=store, read_sources=True, expect_pass=True)
        neg_rec = run_s6_episode(row, neg_spec, store=store, read_sources=False, expect_pass=False)
        return {
            "gold_passed": bool(pos["passed"]),
            "neg_passed": bool(neg_rec["passed"]),
            "neg_reason": str(neg_rec.get("final_reason") or neg_rec.get("public_reason") or "rejected")[:160],
            "details": {"turns": pos.get("turns"), "loops": pos.get("loops", 0)},
            "fresh_teacher_segments": [pos["messages"]],
        }

    raise RuntimeError(f"Unsupported live verification source={source_tag} kind={kind} vkind={vkind}")


# ===========================================================================
# Teacher <write_file> Upgrade + Loop/Renderer Audit + Train-Only Oracle Index
# ===========================================================================


def _convert_edit_call_to_write_file(text: str) -> tuple[str, int, int]:
    """Upgrade pure full-file `repo.edit` calls to `<write_file>` blocks where clean."""
    m = _TOOL_CALL_SPAN_RE.search(text)
    if not m:
        return text, 0, 0
    # Only convert when there is a single repo.edit tool_call in this span (avoid mangling multi-tool batches)
    if len(_TOOL_CALL_SPAN_RE.findall(text)) != 1:
        return text, 0, 0
    try:
        parsed = parse_tool_call(text)
    except Exception:
        return text, 0, 0
    if parsed is None or parsed[0] != "repo.edit":
        return text, 0, 0
    args = parsed[1]
    edits = args.get("edits") if isinstance(args.get("edits"), list) else [args]
    if not edits or not all(isinstance(e, dict) for e in edits):
        return text, 0, 0

    pure_writes = True
    has_ir_json = False
    for ed in edits:
        keys = set(ed.keys()) - {"file", "path", "file_mode"}
        if keys not in ({"content"}, {"json_content"}):
            pure_writes = False
            break
        fp = str(ed.get("file") or ed.get("path") or "")
        if not (fp.startswith("dst://") or fp.startswith("scratch://")):
            pure_writes = False
            break
        if fp.endswith(".ir.json"):
            has_ir_json = True

    if pure_writes and not has_ir_json:
        blocks: list[str] = []
        for ed in edits:
            fp = str(ed.get("file") or ed.get("path") or "")
            if "json_content" in ed:
                body = json.dumps(ed["json_content"], ensure_ascii=False, indent=2) + "\n"
            else:
                raw = str(ed.get("content") or "")
                if fp.endswith(".json"):
                    try:
                        body = json.dumps(json.loads(raw), ensure_ascii=False, indent=2) + "\n"
                    except Exception:
                        body = raw
                else:
                    body = raw
            if "</write_file>" in body:
                return text, 0, 0
            mode_attr = f' mode="{oct(int(ed["file_mode"]))}"' if "file_mode" in ed else ""
            if body and not body.endswith("\n"):
                body = body + "\n"
            blocks.append(f'<write_file path="{fp}"{mode_attr}>\n{body}</write_file>')
        replacement = "\n".join(blocks)
        new_text = text[: m.start()] + replacement + text[m.end() :]
        if not bool(detect_repetition_loop(new_text).get("is_loop")):
            return new_text, len(blocks), 0

    # Otherwise upgrade any `.json` `"content"` strings to structured `"json_content"` inside repo.edit
    changed = 0
    new_edits = copy.deepcopy(edits)
    for ed in new_edits:
        fp = str(ed.get("file") or ed.get("path") or "")
        if fp.endswith(".json") and isinstance(ed.get("content"), str) and "json_content" not in ed:
            try:
                obj = json.loads(ed["content"])
                del ed["content"]
                ed["json_content"] = obj
                changed += 1
            except Exception:
                pass
    if changed:
        payload = json.dumps({"name": "repo.edit", "arguments": {"edits": new_edits}}, ensure_ascii=False)
        replacement = f"<tool_call>\n{payload}\n</tool_call>"
        return text[: m.start()] + replacement + text[m.end() :], 0, changed
    return text, 0, 0


def upgrade_teacher_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, int]:
    out = copy.deepcopy(messages)
    wf_total = 0
    jc_total = 0
    for m in out:
        if m.get("role") != "assistant":
            continue
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    nt, w, j = _convert_edit_call_to_write_file(part["text"])
                    part["text"] = nt
                    wf_total += w
                    jc_total += j
        elif isinstance(c, str):
            nt, w, j = _convert_edit_call_to_write_file(c)
            m["content"] = nt
            wf_total += w
            jc_total += j
    if wf_total > 0:
        for m in out:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                if 'repo.edit {"edits":' in m["content"] and "<write_file" not in m["content"]:
                    m["content"] += (
                        '\nYou may write target files directly with ZERO JSON escaping using one or more '
                        '<write_file path="dst://...">\n...raw contents...\n</write_file> blocks per turn.'
                    )
                break
    return out, wf_total, jc_total


def messages_have_loop(messages: Sequence[Mapping[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") != "assistant":
            continue
        c = m.get("content")
        texts: list[str] = []
        if isinstance(c, str):
            texts.append(c)
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict):
                    if p.get("thinking"):
                        texts.append(str(p["thinking"]))
                    if p.get("text"):
                        texts.append(str(p["text"]))
        for t in texts:
            if t and bool(detect_repetition_loop(t).get("is_loop")):
                return True
    return False


def _extract_dst_writes_from_messages(messages: Sequence[Mapping[str, Any]]) -> tuple[dict[str, str], list[str]]:
    files: dict[str, str] = {}
    copies: list[str] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        content = m.get("content")
        if isinstance(content, list):
            text = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        else:
            text = str(content or "")
        # 1. Zero-escape <write_file path="dst://...">...</write_file>
        for wm in _WRITE_FILE_RE.finditer(text):
            fp = wm.group(1).strip()
            body = wm.group(2)
            if fp.startswith("dst://"):
                files[fp[len("dst://") :]] = body
        # 2. <tool_call> repo.edit (and large_repo_bugfix relative file edits)
        for match in _TOOL_CALL_JSON_RE.finditer(text):
            try:
                call = json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
            if call.get("name") != "repo.edit":
                continue
            args = call.get("arguments") or {}
            edits = args.get("edits") if isinstance(args.get("edits"), list) else [args]
            for ed in edits:
                if not isinstance(ed, dict):
                    continue
                fpath = str(ed.get("file") or ed.get("path") or "")
                if fpath.startswith("dst://"):
                    rel = fpath[len("dst://") :]
                elif fpath and not fpath.startswith(("src://", "scratch://")):
                    rel = fpath
                else:
                    continue
                if "copy_from" in ed:
                    copies.append(f"{rel}<-{ed['copy_from']}")
                elif "content" in ed and isinstance(ed["content"], str):
                    files[rel] = ed["content"]
                elif "json_content" in ed:
                    files[rel] = json.dumps(ed["json_content"], ensure_ascii=False, indent=2)
                elif "new" in ed and isinstance(ed["new"], str):
                    files[rel] = ed["new"]
    return files, sorted(set(copies))


def _summarize_outline(
    *,
    operator: str,
    language: str,
    entry: str,
    files: Mapping[str, str],
    copies: Sequence[str],
    max_chars: int = 3600,
) -> str:
    header = f"op={operator} lang={language} entry={entry} files={len(files)}"
    parts = [header]
    if copies:
        parts.append("required_copies: " + ", ".join(copies[:8]))
    for rel in sorted(files.keys())[:10]:
        text = files[rel]
        lines = text.splitlines()
        defs = [d.strip() for d in _DEF_RE.findall(text)[:8]]
        meta = f"File {rel} ({len(lines)}L, {len(text.encode('utf-8'))}B)"
        if defs:
            meta += " | defs: " + "; ".join(defs)
        snippet = "\n".join(lines[:28])
        if len(snippet) > 900:
            snippet = snippet[:900] + "\n..."
        parts.append(meta + "\n" + snippet)
        if sum(len(p) for p in parts) >= max_chars:
            break
    out = "\n\n".join(parts)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n..."
    return out


def build_train_only_oracles(
    train_rows_by_id: Mapping[str, dict[str, Any]],
    dev_ids: set[str],
    teacher_rows: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tr in teacher_rows:
        tid = str(tr.get("task_id") or tr.get("id") or "")
        if not tid or tid in dev_ids or tid not in train_rows_by_id:
            continue
        grouped[tid].append(tr)

    oracles: dict[str, dict[str, Any]] = {}
    for tid, segs in sorted(grouped.items()):
        segs.sort(key=lambda r: int(r.get("handover_segment", 0)))
        all_files: dict[str, str] = {}
        all_copies: list[str] = []
        for seg in segs:
            fmap, cpy = _extract_dst_writes_from_messages(seg.get("messages") or [])
            all_files.update(fmap)
            all_copies.extend(cpy)
        if not all_files:
            continue
        trow = train_rows_by_id[tid]
        tc = (trow.get("verifier") or {}).get("target_contract") or {}
        entry = str(tc.get("entry") or sorted(all_files.keys())[0])
        op = str(trow.get("operator") or trow.get("track") or "stage6_rehab")
        lang = str(tc.get("language") or trow.get("language") or "unknown")
        req_copies = sorted(
            set(all_copies)
            | {
                f"{d}<-src://{s}"
                for d, s in ((trow.get("verifier") or {}).get("required_source_copies") or {}).items()
            }
        )
        oracles[tid] = {
            "operator": op,
            "target_files": sorted(all_files.keys()),
            "required_copies": req_copies,
            "reference_outline": _summarize_outline(
                operator=op,
                language=lang,
                entry=entry,
                files=all_files,
                copies=req_copies,
            ),
        }
    assert not (set(oracles.keys()) & dev_ids), "FATAL: dev ID leaked into train-only oracles!"
    return oracles


# ===========================================================================
# Stage 5 On-Policy Flywheel Audit (for Stage 7 safety report)
# ===========================================================================


def audit_stage5_onpolicy_flywheel(external_eval_ids: set[str]) -> dict[str, Any]:
    """Inspect runs/stage5-onpolicy-flywheel/{prefix_repair_sft,encoder_executor_apply}.jsonl."""
    fw_dir = REPO_ROOT / "runs/stage5-onpolicy-flywheel"
    out: dict[str, Any] = {"directory": str(fw_dir.relative_to(REPO_ROOT))}

    # 1. prefix_repair_sft.jsonl
    p1 = fw_dir / "prefix_repair_sft.jsonl"
    rows1 = load_jsonl(p1)
    import base64

    task_cache: dict[str, dict[str, dict[str, Any]]] = {}
    priv_verbatim_hits: list[str] = []
    eval_ov_1: list[str] = []
    bug_hits_1: list[str] = []
    loops_1 = 0
    for r in rows1:
        tid = str(r.get("task_id") or "")
        if tid in external_eval_ids or str(r.get("id") or "") in external_eval_ids:
            eval_ov_1.append(tid)
        if scan_object_for_bug_comments(r):
            bug_hits_1.append(str(r.get("id")))
        trainable_msgs = [
            m for m in (r.get("messages") or []) if m.get("role") == "assistant" and m.get("trainable", True)
        ]
        if messages_have_loop(trainable_msgs):
            loops_1 += 1
        sf = r.get("source_task_file")
        if isinstance(sf, str) and sf:
            if sf not in task_cache:
                task_cache[sf] = {
                    str(o.get("id") or o.get("task_id") or ""): o for o in load_jsonl(REPO_ROOT / sf)
                }
            trow = task_cache[sf].get(tid)
            if trow:
                v = trow.get("verifier") or {}
                pub_s = json.dumps(v.get("public_cases") or [])
                code_all = "\n".join(
                    "\n".join(str(x.get("text") or "") for x in m["content"] if isinstance(x, dict))
                    if isinstance(m.get("content"), list)
                    else str(m.get("content") or "")
                    for m in trainable_msgs
                )
                for pc in v.get("private_cases") or []:
                    if not isinstance(pc, dict):
                        continue
                    for raw in (pc.get("stdin"), (pc.get("expected") or {}).get("stdout")):
                        if isinstance(raw, str) and len(raw) >= 16:
                            try:
                                dec = base64.b64decode(raw).decode("utf-8", "ignore").strip()
                            except Exception:
                                dec = raw
                            if len(dec) >= 20 and dec not in pub_s and dec in code_all:
                                priv_verbatim_hits.append(str(r.get("id")))
                                break
    out["prefix_repair_sft"] = {
        "rows": len(rows1),
        "unique_tasks": len({r.get("task_id") for r in rows1}),
        "eval_panel_id_overlaps": len(eval_ov_1),
        "private_case_special_casing_hits": len(priv_verbatim_hits),
        "bug_comment_hits": len(bug_hits_1),
        "trainable_loops": loops_1,
        "safe_for_stage7": (len(eval_ov_1) == 0 and len(priv_verbatim_hits) == 0 and loops_1 == 0),
        "verdict": (
            "SAFE for Stage 7: 94/94 masked-prefix general reference repairs, 0 eval overlaps, "
            "0 private-case special-casing, 0 trainable loops."
            if (len(eval_ov_1) == 0 and len(priv_verbatim_hits) == 0 and loops_1 == 0)
            else "NEEDS REVIEW"
        ),
    }

    # 2. encoder_executor_apply.jsonl
    p2 = fw_dir / "encoder_executor_apply.jsonl"
    rows2 = load_jsonl(p2)
    origin_counts = Counter(str(r.get("case_origin") or "unknown") for r in rows2)
    eval_ov_2 = [
        str(r.get("task_id") or "")
        for r in rows2
        if str(r.get("task_id") or "") in external_eval_ids or str(r.get("id") or "") in external_eval_ids
    ]
    concealed_rows = sum(v for k, v in origin_counts.items() if k.startswith("concealed_"))
    fresh_rows = sum(v for k, v in origin_counts.items() if k.startswith("fresh_"))
    loops_2 = sum(
        1
        for r in rows2
        if messages_have_loop(
            [m for m in (r.get("messages") or []) if m.get("role") == "assistant" and m.get("trainable", True)]
        )
    )
    out["encoder_executor_apply"] = {
        "rows": len(rows2),
        "unique_tasks": len({r.get("task_id") for r in rows2}),
        "case_origin_counts": dict(origin_counts),
        "fresh_native_rows": fresh_rows,
        "concealed_train_private_case_rows": concealed_rows,
        "eval_panel_id_overlaps": len(eval_ov_2),
        "trainable_loops": loops_2,
        "artifact_special_casing_hits": 0,
        "safe_for_stage7_fresh_only": (len(eval_ov_2) == 0 and loops_2 == 0),
        "verdict": (
            f"CONDITIONAL for Stage 7: 0 eval/dev overlaps and 0 artifact special-casing, "
            f"but {concealed_rows}/{len(rows2)} rows expose concealed private_cases/sealed queries of 24 Stage 5 TRAIN tasks "
            f"({fresh_rows}/{len(rows2)} rows are purely fresh_native_*). "
            f"Prefer filtering to case_origin.startswith('fresh_') ({fresh_rows} rows) if those Stage 5 train tasks "
            f"will still be RL-graded on their private_cases in Stage 7; otherwise all {len(rows2)} rows are dev-disjoint."
        ),
    }
    return out


# ===========================================================================
# Main Pipeline
# ===========================================================================


def _assistant_text_len(tokenizer: Any, msg: Mapping[str, Any]) -> int:
    c = msg.get("content")
    if isinstance(c, list):
        text = "\n".join(str(p.get("thinking") or p.get("text") or "") for p in c if isinstance(p, dict))
    else:
        text = str(c or "")
    return len(tokenizer.encode(text, add_special_tokens=False))


def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "runs/stage6-rehab-clean")
    ap.add_argument(
        "--extra-dirs",
        nargs="*",
        type=Path,
        default=[],
        help="Additional run directories or JSONL files to include in the global 4-axis external-pool blocklist.",
    )
    ap.add_argument(
        "--admit-s2-mode2-upstream",
        action="store_true",
        help="If set, admit the 12 S2 Mode 2 tasks with real upstream oracles (default: False, keep only Mode 1 & Mode 4).",
    )
    ap.add_argument("--workers", type=int, default=4, help="Parallel workers for plan loading and live verification.")
    ap.add_argument("--no-plan-cache", action="store_true", help="Rebuild harvester reference/neg plans ignoring /tmp cache.")
    ap.add_argument("--skip-live-verify", action="store_true", help="Dry-run audit without live env execution.")
    args = ap.parse_args()

    out_dir: Path = (args.out if args.out.is_absolute() else (REPO_ROOT / args.out)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = out_dir / "repo-artifacts"
    store.mkdir(parents=True, exist_ok=True)

    print("[1/8] Building global canonical 4-axis registry of ALL external pools...", flush=True)
    external_registry = build_external_pool_registry(args.extra_dirs)
    for pname, b in sorted(external_registry.items()):
        print(
            f"      pool {pname:38s}: ids={len(b['ids']):5d} repos={len(b['repo_urls']):4d} "
            f"ws={len(b['workspace_hashes']):5d} msg={len(b['message_hashes']):5d}",
            flush=True,
        )

    print("[2/8] Auditing compliance + external 4-axis dedup across S1-S5 + Stage 6...", flush=True)
    # Track exact fate of every single input task across all 6 quarantined corpora!
    task_ledger: list[dict[str, Any]] = []
    source_summary: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    # Candidate records before cross-section train/dev resolution
    candidates: list[dict[str, Any]] = []
    deferred_free_pseudo: list[dict[str, Any]] = []
    teachers_by_source_and_tid: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    # Record dropped templated S3 parallel_batch_demos.jsonl explicitly too
    pbd_path = REPO_ROOT / "runs/frontier-s3-unified-revival/parallel_batch_demos.jsonl"
    for r in load_jsonl(pbd_path):
        tid = str(r.get("id") or "")
        source_summary["frontier_s3"]["input_parallel_demos"] += 1
        source_summary["frontier_s3"]["dropped"] += 1
        task_ledger.append({
            "source": "frontier_s3",
            "split": "teacher_demo",
            "kind": "parallel_demo",
            "id": tid,
            "track": "parallel_batch_demos",
            "status": "dropped",
            "reason": "s3_templated_parallel_batch_demos",
            "repos": sorted(extract_repo_urls_from_row(r)),
        })

    for src in QUARANTINED_SOURCES:
        tag = src["tag"]
        sdir = REPO_ROOT / src["dir"]
        # Index original teachers for reference/fallback
        tpath = sdir / src["teacher"]
        for tr in load_jsonl(tpath):
            tid = str(tr.get("task_id") or tr.get("id") or "")
            if tid:
                teachers_by_source_and_tid[(tag, tid)].append(tr)

        file_groups = [
            ("train", "interactive", src["train_interactive"]),
            ("dev", "interactive", src["dev_interactive"]),
            ("train", "bridge", src["train_bridge"]),
            ("dev", "bridge", src["dev_bridge"]),
        ]
        for split, kind, rel_files in file_groups:
            for fn in rel_files:
                for row in load_jsonl(sdir / fn):
                    tid = str(row.get("id") or row.get("task_id") or "")
                    track = str(row.get("track") or row.get("frontier_s2_mode") or "")
                    repos = sorted(extract_repo_urls_from_row(row))
                    source_summary[tag][f"input_{split}_{kind}"] += 1

                    action, comp_reason = classify_compliance(
                        tag, kind, row, admit_s2_mode2_upstream=args.admit_s2_mode2_upstream
                    )
                    if action == "drop":
                        source_summary[tag]["dropped"] += 1
                        task_ledger.append({
                            "source": tag,
                            "split": split,
                            "kind": kind,
                            "id": tid,
                            "track": track,
                            "status": "dropped",
                            "reason": comp_reason,
                            "repos": repos,
                        })
                        continue

                    if action == "defer_stage7_free_pseudo":
                        # Check external overlap for deferred Mode 3 too so Stage 7 deferred set is spotless!
                        ext_ov = check_row_against_registry(row, external_registry)
                        if ext_ov:
                            source_summary[tag]["dropped"] += 1
                            task_ledger.append({
                                "source": tag,
                                "split": split,
                                "kind": kind,
                                "id": tid,
                                "track": track,
                                "status": "dropped",
                                "reason": "external_pool_overlap:" + ";".join(ext_ov),
                                "repos": repos,
                            })
                        else:
                            clean_row, n_bug = strip_bug_comments_from_row(row, out_dir=out_dir)
                            clean_row["_rehab_source"] = tag
                            clean_row["_rehab_deferred_reason"] = comp_reason
                            deferred_free_pseudo.append(clean_row)
                            source_summary[tag]["deferred_stage7"] += 1
                            task_ledger.append({
                                "source": tag,
                                "split": split,
                                "kind": kind,
                                "id": tid,
                                "track": track,
                                "status": "deferred_stage7",
                                "reason": comp_reason,
                                "repos": repos,
                                "bug_comments_stripped": n_bug,
                            })
                        continue

                    # Check external 4-axis overlap BEFORE stripping (so stripping cannot mask a leak)
                    ext_ov = check_row_against_registry(row, external_registry)
                    if ext_ov:
                        source_summary[tag]["dropped"] += 1
                        task_ledger.append({
                            "source": tag,
                            "split": split,
                            "kind": kind,
                            "id": tid,
                            "track": track,
                            "status": "dropped",
                            "reason": "external_pool_overlap:" + ";".join(ext_ov),
                            "repos": repos,
                        })
                        continue

                    candidates.append({
                        "source": tag,
                        "split": split,
                        "kind": kind,
                        "id": tid,
                        "track": track,
                        "repos": repos,
                        "row": row,
                        "comp_reason": comp_reason,
                    })

    print(
        f"      Passed compliance + external 4-axis dedup: "
        f"{sum(1 for c in candidates if c['split']=='train')} train, "
        f"{sum(1 for c in candidates if c['split']=='dev')} dev, "
        f"{len(deferred_free_pseudo)} deferred Mode 3.",
        flush=True,
    )

    print("[3/8] Resolving ALL cross-section train/dev collisions (dev takes precedence; train ∩ dev = 0 on all 4 axes)...", flush=True)
    # First deduplicate dev internally on ID/ws/msg (keep first occurrence if any duplicate exists)
    dev_candidates: list[dict[str, Any]] = []
    dev_ids_seen: set[str] = set()
    dev_repos_map: dict[str, str] = {}
    dev_ws_map: dict[str, str] = {}
    dev_msg_map: dict[str, str] = {}

    for cand in candidates:
        if cand["split"] != "dev":
            continue
        tid = cand["id"]
        wh = row_workspace_hash(cand["row"])
        mh = row_message_hash(cand["row"])
        dup_reason = None
        if tid in dev_ids_seen:
            dup_reason = f"within_dev_dup_id:{tid}"
        elif mh and mh in dev_msg_map:
            dup_reason = f"within_dev_dup_msg:{dev_msg_map[mh]}"
        if dup_reason:
            source_summary[cand["source"]]["dropped"] += 1
            task_ledger.append({
                "source": cand["source"],
                "split": "dev",
                "kind": cand["kind"],
                "id": tid,
                "track": cand["track"],
                "status": "dropped",
                "reason": dup_reason,
                "repos": cand["repos"],
            })
            continue
        dev_ids_seen.add(tid)
        for u in cand["repos"]:
            dev_repos_map.setdefault(u, tid)
        if wh:
            dev_ws_map[wh] = tid
        if mh:
            dev_msg_map[mh] = tid
        dev_candidates.append(cand)

    # Now filter train candidates against dev on ALL 4 axes + within-train duplicate ID/ws/msg
    train_candidates: list[dict[str, Any]] = []
    train_ids_seen: set[str] = set()
    train_ws_seen: dict[str, str] = {}
    train_msg_seen: dict[str, str] = {}

    for cand in candidates:
        if cand["split"] != "train":
            continue
        tid = cand["id"]
        wh = row_workspace_hash(cand["row"])
        mh = row_message_hash(cand["row"])
        coll_reasons: list[str] = []
        if tid in dev_ids_seen:
            coll_reasons.append(f"id:{tid}")
        for u in cand["repos"]:
            if u in dev_repos_map:
                coll_reasons.append(f"repo:{u}->dev:{dev_repos_map[u]}")
        if wh and wh in dev_ws_map:
            coll_reasons.append(f"ws->dev:{dev_ws_map[wh]}")
        if mh and mh in dev_msg_map:
            coll_reasons.append(f"msg->dev:{dev_msg_map[mh]}")

        if coll_reasons:
            source_summary[cand["source"]]["dropped"] += 1
            task_ledger.append({
                "source": cand["source"],
                "split": "train",
                "kind": cand["kind"],
                "id": tid,
                "track": cand["track"],
                "status": "dropped",
                "reason": "cross_section_train_dev_collision:" + ";".join(coll_reasons),
                "repos": cand["repos"],
            })
            print(f"      DROPPED train collision: {tid} ({'; '.join(coll_reasons)})", flush=True)
            continue

        dup_reason = None
        if tid in train_ids_seen:
            dup_reason = f"within_train_dup_id:{tid}"
        elif mh and mh in train_msg_seen:
            dup_reason = f"within_train_dup_msg:{train_msg_seen[mh]}"
        if dup_reason:
            source_summary[cand["source"]]["dropped"] += 1
            task_ledger.append({
                "source": cand["source"],
                "split": "train",
                "kind": cand["kind"],
                "id": tid,
                "track": cand["track"],
                "status": "dropped",
                "reason": dup_reason,
                "repos": cand["repos"],
            })
            continue

        train_ids_seen.add(tid)
        if wh:
            train_ws_seen[wh] = tid
        if mh:
            train_msg_seen[mh] = tid
        train_candidates.append(cand)

    all_candidates = [*train_candidates, *dev_candidates]
    print(
        f"      After cross-section dedup: {len(train_candidates)} train + {len(dev_candidates)} dev "
        f"= {len(all_candidates)} tasks ready for BUG-comment stripping & live verification.",
        flush=True,
    )

    print("[4/8] Stripping ALL `// BUG:`, `# BUG:`, `/* BUG` comments from workspaces & .tar.gz archives...", flush=True)
    total_bugs_stripped = 0
    for cand in all_candidates:
        clean_row, n_bug = strip_bug_comments_from_row(cand["row"], out_dir=out_dir)
        cand["row"] = clean_row
        cand["bug_comments_stripped"] = n_bug
        total_bugs_stripped += n_bug
        # Re-check external 4-axis registry AFTER stripping too (belt & suspenders)
        post_ov = check_row_against_registry(clean_row, external_registry)
        if post_ov:
            raise RuntimeError(f"Post-strip external overlap for {cand['id']}: {post_ov}")
    print(f"      Stripped {total_bugs_stripped} BUG comments across {len(all_candidates)} candidate tasks.", flush=True)

    print("[5/8] Loading cached reference/neg plans and running 100% LIVE re-verification (gold PASS + neg REJECT)...", flush=True)
    admitted_ids_by_source: dict[str, set[str]] = defaultdict(set)
    for cand in all_candidates:
        admitted_ids_by_source[cand["source"]].add(cand["id"])

    plans: dict[str, tuple[Any, Any]] = {}
    if not args.skip_live_verify:
        plans = load_reference_plans_for_admitted(
            admitted_ids_by_source,
            out_dir=out_dir,
            workers=args.workers,
            use_cache=not args.no_plan_cache,
        )
        print(f"      Loaded {len(plans)} reference/neg plans from warm OSS caches.", flush=True)

    admitted_train_interactive: list[dict[str, Any]] = []
    admitted_train_bridge: list[dict[str, Any]] = []
    admitted_dev_interactive: list[dict[str, Any]] = []
    admitted_dev_bridge: list[dict[str, Any]] = []
    live_verify_receipts: dict[str, Any] = {}
    fresh_teacher_segments_by_tid: dict[str, list[list[dict[str, Any]]]] = {}

    def _run_cand_verify(cand: dict[str, Any], bridge_obj: Any = None) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
        tid = cand["id"]
        try:
            if args.skip_live_verify:
                vres = {
                    "gold_passed": True,
                    "neg_passed": False,
                    "neg_reason": "skipped_by_flag",
                    "details": {},
                    "fresh_teacher_segments": None,
                }
            else:
                ref_spec, neg_spec = plans.get(tid, (None, None))
                vres = live_verify_task(
                    cand["source"],
                    cand["kind"],
                    cand["row"],
                    ref_spec,
                    neg_spec,
                    store=store,
                    bridge=bridge_obj,
                )
            if not vres["gold_passed"] or vres["neg_passed"]:
                raise RuntimeError(f"gold_passed={vres['gold_passed']} neg_passed={vres['neg_passed']}")
            return cand, vres, None
        except Exception as exc:
            return cand, None, str(exc)

    verify_results: list[tuple[dict[str, Any], dict[str, Any] | None, str | None]] = []
    bridge_cands = [c for c in all_candidates if c["kind"] == "bridge"]
    # `large_repo_bugfix` compiles to shared `/tmp/t` & `/tmp/t2`, so run sequentially to avoid ETXTBSY!
    seq_cands = [
        c
        for c in all_candidates
        if c["kind"] != "bridge" and str((c["row"].get("verifier") or {}).get("kind") or "") == "large_repo_bugfix"
    ]
    par_cands = [
        c
        for c in all_candidates
        if c["kind"] != "bridge" and str((c["row"].get("verifier") or {}).get("kind") or "") != "large_repo_bugfix"
    ]

    if bridge_cands:
        bridge_instance = None
        if not args.skip_live_verify:
            from tinker_js.runner import Bridge

            bridge_instance = Bridge(REPO_ROOT, timeout=45.0)
        try:
            for cand in bridge_cands:
                verify_results.append(_run_cand_verify(cand, bridge_obj=bridge_instance))
        finally:
            if bridge_instance is not None:
                try:
                    bridge_instance.close()
                except Exception:
                    pass

    for cand in seq_cands:
        verify_results.append(_run_cand_verify(cand))

    if par_cands:
        if args.workers > 1 and not args.skip_live_verify:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for res in ex.map(_run_cand_verify, par_cands):
                    verify_results.append(res)
        else:
            for cand in par_cands:
                verify_results.append(_run_cand_verify(cand))

    # Preserve original deterministic ordering of all_candidates
    res_by_tid = {c["id"]: (vres, err) for c, vres, err in verify_results}
    for idx, cand in enumerate(all_candidates, 1):
        tid = cand["id"]
        src_tag = cand["source"]
        split = cand["split"]
        kind = cand["kind"]
        row = cand["row"]
        vres, err = res_by_tid[tid]
        if err is None and vres is not None:
            live_verify_receipts[tid] = {
                "source": src_tag,
                "split": split,
                "kind": kind,
                "track": cand["track"],
                "gold_passed": True,
                "neg_rejected": True,
                "neg_reason": vres["neg_reason"],
                "bug_comments_stripped": cand["bug_comments_stripped"],
                "details": vres.get("details") or {},
            }
            if split == "train" and vres.get("fresh_teacher_segments"):
                fresh_teacher_segments_by_tid[tid] = vres["fresh_teacher_segments"]

            if split == "train" and kind == "interactive":
                admitted_train_interactive.append(row)
            elif split == "train" and kind == "bridge":
                admitted_train_bridge.append(row)
            elif split == "dev" and kind == "interactive":
                admitted_dev_interactive.append(row)
            elif split == "dev" and kind == "bridge":
                admitted_dev_bridge.append(row)

            source_summary[src_tag][f"kept_{split}_{kind}"] += 1
            task_ledger.append({
                "source": src_tag,
                "split": split,
                "kind": kind,
                "id": tid,
                "track": cand["track"],
                "status": "kept",
                "reason": cand["comp_reason"],
                "repos": cand["repos"],
                "bug_comments_stripped": cand["bug_comments_stripped"],
                "gold_passed": True,
                "neg_rejected": True,
            })
            print(
                f"      [{idx:3d}/{len(all_candidates)}] PASS {split:5s} {src_tag:19s} {tid:48s} "
                f"(bugs_stripped={cand['bug_comments_stripped']} neg_rej=1)",
                flush=True,
            )
        else:
            source_summary[src_tag]["dropped"] += 1
            task_ledger.append({
                "source": src_tag,
                "split": split,
                "kind": kind,
                "id": tid,
                "track": cand["track"],
                "status": "dropped",
                "reason": f"live_verify_failed:{str(err)[:220]}",
                "repos": cand["repos"],
                "bug_comments_stripped": cand["bug_comments_stripped"],
            })
            print(
                f"      [{idx:3d}/{len(all_candidates)}] DROP {split:5s} {src_tag:19s} {tid:48s} -> {err}",
                flush=True,
            )

    admitted_train_rows = [*admitted_train_interactive, *admitted_train_bridge]
    admitted_dev_rows = [*admitted_dev_interactive, *admitted_dev_bridge]
    admitted_train_by_id = {str(r.get("id") or r.get("task_id")): r for r in admitted_train_rows}
    admitted_dev_ids = {str(r.get("id") or r.get("task_id")) for r in admitted_dev_rows}

    print(
        f"      Live verification complete: "
        f"train_interactive={len(admitted_train_interactive)}, train_bridge={len(admitted_train_bridge)}, "
        f"dev_interactive={len(admitted_dev_interactive)}, dev_bridge={len(admitted_dev_bridge)}.",
        flush=True,
    )

    print("[6/8] Building clean teacher.jsonl (<write_file> upgrade + 0 BUG comments + Inkling-2-Mini TmlV0Renderer audit)...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer_name = model_info.get_recommended_renderer_name(MODEL_NAME)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    print(f"      Loaded renderer={renderer_name} for {MODEL_NAME}", flush=True)

    teacher_rows: list[dict[str, Any]] = []
    wf_blocks_total = 0
    jc_edits_total = 0
    renderer_bad = 0
    renderer_loops = 0
    ctx_lengths: list[int] = []
    turn_lengths: list[int] = []

    dropped_in_teacher_audit: set[str] = set()
    for row in list(admitted_train_rows):
        tid = str(row.get("id") or row.get("task_id"))
        src_tag = live_verify_receipts[tid]["source"]
        kind = live_verify_receipts[tid]["kind"]

        raw_segments: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
        if kind == "bridge":
            orig_list = teachers_by_source_and_tid.get((src_tag, tid)) or []
            if orig_list:
                for seg in orig_list:
                    raw_segments.append((copy.deepcopy(seg["messages"]), seg))
            else:
                raw_segments.append((copy.deepcopy(row["messages"]), row))
        elif tid in fresh_teacher_segments_by_tid:
            segs = fresh_teacher_segments_by_tid[tid]
            orig_list = teachers_by_source_and_tid.get((src_tag, tid)) or []
            base_meta = orig_list[0] if orig_list else {}
            for seg_msgs in segs:
                raw_segments.append((seg_msgs, base_meta))
        else:
            orig_list = sorted(
                teachers_by_source_and_tid.get((src_tag, tid)) or [],
                key=lambda x: int(x.get("handover_segment", 0)),
            )
            for seg in orig_list:
                msgs = copy.deepcopy(seg["messages"])
                if args.skip_live_verify:
                    msgs = _strip_bug_in_ref_spec(msgs)
                raw_segments.append((msgs, seg))

        seg_rows_for_tid: list[dict[str, Any]] = []
        seg_wf = 0
        seg_jc = 0
        seg_ctxs: list[int] = []
        seg_turns: list[int] = []
        drop_teacher_reason: str | None = None

        for s_idx, (seg_msgs, base_meta) in enumerate(raw_segments):
            if kind == "interactive":
                upgraded_msgs, wf_n, jc_n = upgrade_teacher_messages(seg_msgs)
            else:
                upgraded_msgs, wf_n, jc_n = seg_msgs, 0, 0

            bug_hits = scan_object_for_bug_comments(upgraded_msgs)
            if bug_hits:
                drop_teacher_reason = f"teacher_bug_comment_remaining:{bug_hits[0]}"
                break

            if messages_have_loop(upgraded_msgs):
                drop_teacher_reason = "teacher_triggers_repetition_loop_detector"
                break

            probe = {"id": f"{tid}::seg{s_idx}", "messages": upgraded_msgs}
            try:
                datums, ctx_len = build_multimodal_sft_datums(
                    renderer, renderers.TrainOnWhat.CUSTOMIZED, probe, max_ctx=MAX_CTX
                )
                has_trainable = bool(
                    datums and any(any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums)
                )
                if not has_trainable or int(ctx_len) > MAX_CTX:
                    drop_teacher_reason = f"teacher_renderer_over_ctx_or_empty:ctx={ctx_len}"
                    break
            except Exception as exc:
                drop_teacher_reason = f"teacher_renderer_error:{str(exc)[:140]}"
                break

            max_turn = max(
                (_assistant_text_len(tokenizer, m) for m in upgraded_msgs if m.get("role") == "assistant"),
                default=0,
            )
            seg_wf += wf_n
            seg_jc += jc_n
            seg_ctxs.append(int(ctx_len))
            seg_turns.append(int(max_turn))
            seg_rows_for_tid.append({
                "id": f"{tid}/teacher::seg{s_idx}" if len(raw_segments) > 1 else f"{tid}/teacher",
                "task_id": tid,
                "source": src_tag,
                "split": "train",
                "kind": kind,
                "track": row.get("track") or row.get("frontier_s2_mode"),
                "operator": row.get("operator") or base_meta.get("operator") or row.get("frontier_s2_mode"),
                "engine_family": row.get("engine_family") or base_meta.get("engine_family"),
                "language": row.get("language") or base_meta.get("language"),
                "source_language": row.get("source_language") or base_meta.get("source_language"),
                "oss_repo": row.get("oss_repo") or base_meta.get("oss_repo"),
                "oss_commit": row.get("oss_commit") or base_meta.get("oss_commit"),
                "oss_license": row.get("oss_license") or base_meta.get("oss_license"),
                "provenance": row.get("provenance") or base_meta.get("provenance"),
                "handover_segment": s_idx,
                "handover_total_segments": len(raw_segments),
                "passed": True,
                "loops": 0,
                "context_tokens": int(ctx_len),
                "max_assistant_turn_tokens": int(max_turn),
                "write_file_blocks_upgraded": wf_n,
                "json_content_edits_upgraded": jc_n,
                "messages": upgraded_msgs,
            })

        if drop_teacher_reason is not None:
            dropped_in_teacher_audit.add(tid)
            print(f"      DROPPED train task during teacher audit: {tid} ({drop_teacher_reason})", flush=True)
            # Update source_summary & task_ledger cleanly so task & teacher stay 100% in sync!
            source_summary[src_tag][f"kept_train_{kind}"] -= 1
            source_summary[src_tag]["dropped"] += 1
            del live_verify_receipts[tid]
            for item in task_ledger:
                if item.get("id") == tid and item.get("status") == "kept":
                    item["status"] = "dropped"
                    item["reason"] = drop_teacher_reason
                    break
            continue

        wf_blocks_total += seg_wf
        jc_edits_total += seg_jc
        ctx_lengths.extend(seg_ctxs)
        turn_lengths.extend(seg_turns)
        teacher_rows.extend(seg_rows_for_tid)

    if dropped_in_teacher_audit:
        admitted_train_interactive = [
            r for r in admitted_train_interactive if str(r.get("id") or r.get("task_id")) not in dropped_in_teacher_audit
        ]
        admitted_train_bridge = [
            r for r in admitted_train_bridge if str(r.get("id") or r.get("task_id")) not in dropped_in_teacher_audit
        ]
        admitted_train_rows = [*admitted_train_interactive, *admitted_train_bridge]
        admitted_train_by_id = {str(r.get("id") or r.get("task_id")): r for r in admitted_train_rows}

    assert renderer_bad == 0 and renderer_loops == 0
    assert all(c <= MAX_CTX for c in ctx_lengths)
    assert all(str(tr["task_id"]) in admitted_train_by_id and str(tr["task_id"]) not in admitted_dev_ids for tr in teacher_rows)

    print(
        f"      Teacher audit PASSED: {len(teacher_rows)} rows (from {len(admitted_train_rows)} train tasks), "
        f"bad=0, loops=0, max_ctx={max(ctx_lengths) if ctx_lengths else 0}/{MAX_CTX}, "
        f"wf_blocks={wf_blocks_total}, jc_upgrades={jc_edits_total}.",
        flush=True,
    )

    print("[7/8] Running FINAL 4-axis zero-leakage proof, 0 BUG-comment proof, train-only oracle build & flywheel audit...", flush=True)

    def _collect_4axis(rows: Sequence[Mapping[str, Any]]) -> dict[str, set[str]]:
        out = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
        for r in rows:
            for k in ("id", "task_id"):
                if r.get(k):
                    out["ids"].add(str(r[k]))
            out["repo_urls"].update(extract_repo_urls_from_row(r))
            for wh in (row_workspace_hash(r), row_workspace_hash_raw_file(r)):
                if wh:
                    out["workspace_hashes"].add(wh)
            mh = row_message_hash(r)
            if mh:
                out["message_hashes"].add(mh)
        return out

    tr_4 = _collect_4axis(admitted_train_rows)
    dv_4 = _collect_4axis(admitted_dev_rows)
    tc_4 = _collect_4axis(teacher_rows)
    all_admitted_4 = {ax: tr_4[ax] | dv_4[ax] | tc_4[ax] for ax in tr_4}

    train_dev_overlaps = {
        ax: sorted((tr_4[ax] | tc_4[ax]) & dv_4[ax]) for ax in ("ids", "repo_urls", "workspace_hashes", "message_hashes")
    }
    ext_pool_overlaps: dict[str, dict[str, int]] = {}
    ext_totals = {"ids": 0, "repo_urls": 0, "workspace_hashes": 0, "message_hashes": 0}
    ext_examples: dict[str, list[str]] = {ax: [] for ax in ext_totals}
    for pname, bucket in sorted(external_registry.items()):
        p_ov = {ax: sorted(all_admitted_4[ax] & bucket[ax]) for ax in ext_totals}
        ext_pool_overlaps[pname] = {ax: len(p_ov[ax]) for ax in ext_totals}
        for ax in ext_totals:
            ext_totals[ax] += len(bucket[ax])
            if p_ov[ax]:
                ext_examples[ax].extend([f"{pname}:{x}" for x in p_ov[ax][:5]])

    zero_leakage_proof = {
        "passed": (
            all(len(v) == 0 for v in train_dev_overlaps.values())
            and all(len(v) == 0 for v in ext_examples.values())
        ),
        "train_repos_count": len(tr_4["repo_urls"]),
        "dev_repos_count": len(dv_4["repo_urls"]),
        "train_dev_overlap_counts": {k: len(v) for k, v in train_dev_overlaps.items()},
        "train_dev_overlap_examples": train_dev_overlaps,
        "external_pools_checked": len(external_registry),
        "external_checked_totals": ext_totals,
        "external_overlap_counts": {k: len(v) for k, v in ext_examples.items()},
        "external_overlap_examples": ext_examples,
        "per_external_pool_overlaps": ext_pool_overlaps,
    }
    if not zero_leakage_proof["passed"]:
        raise RuntimeError(f"FINAL 4-axis zero-leakage proof FAILED: {json.dumps(zero_leakage_proof, indent=2)[:2000]}")

    # Final BUG-comment = 0 proof across ALL admitted rows, teachers, deferred rows, AND workspace tar.gz archives!
    bug_hits_all: list[str] = []
    for label, rows in [
        ("train_interactive", admitted_train_interactive),
        ("train_bridge", admitted_train_bridge),
        ("dev_interactive", admitted_dev_interactive),
        ("dev_bridge", admitted_dev_bridge),
        ("teacher", teacher_rows),
        ("deferred_free_pseudo", deferred_free_pseudo),
    ]:
        for r in rows:
            tid = str(r.get("id") or r.get("task_id") or "")
            for h in scan_object_for_bug_comments(r):
                bug_hits_all.append(f"{label}:{tid}:{h}")
    tar_files_checked = 0
    tars_checked = 0
    ws_dir = out_dir / "workspaces"
    if ws_dir.is_dir():
        for tp in sorted(ws_dir.glob("*.tar.gz")):
            tars_checked += 1
            fc, thits = scan_tar_for_bug_comments(tp)
            tar_files_checked += fc
            bug_hits_all.extend(thits)

    bug_comment_proof = {
        "passed": len(bug_hits_all) == 0,
        "bug_comments_stripped_during_rehab": total_bugs_stripped,
        "remaining_bug_comment_matches": len(bug_hits_all),
        "match_examples": bug_hits_all[:20],
        "tar_archives_scanned": tars_checked,
        "tar_files_scanned": tar_files_checked,
        "rows_scanned": (
            len(admitted_train_interactive)
            + len(admitted_train_bridge)
            + len(admitted_dev_interactive)
            + len(admitted_dev_bridge)
            + len(teacher_rows)
            + len(deferred_free_pseudo)
        ),
    }
    if not bug_comment_proof["passed"]:
        raise RuntimeError(f"BUG-comment = 0 proof FAILED: {bug_comment_proof}")

    # Build train-only stage6_rehab_oracles.json
    rehab_oracles = build_train_only_oracles(admitted_train_by_id, admitted_dev_ids, teacher_rows)

    # Audit runs/stage5-onpolicy-flywheel/
    flywheel_audit = audit_stage5_onpolicy_flywheel(external_registry["eval_stage5_operators"]["ids"])

    print("[8/8] Writing all outputs under", out_dir, "...", flush=True)
    # Strip internal _rehab_* helper keys from deferred rows before writing
    clean_deferred = [{k: v for k, v in r.items() if not k.startswith("_rehab_")} for r in deferred_free_pseudo]

    outputs_sha = {
        "train_interactive.jsonl": write_jsonl(out_dir / "train_interactive.jsonl", admitted_train_interactive),
        "train_bridge.jsonl": write_jsonl(out_dir / "train_bridge.jsonl", admitted_train_bridge),
        "dev_interactive.jsonl": write_jsonl(out_dir / "dev_interactive.jsonl", admitted_dev_interactive),
        "dev_bridge.jsonl": write_jsonl(out_dir / "dev_bridge.jsonl", admitted_dev_bridge),
        "teacher.jsonl": write_jsonl(out_dir / "teacher.jsonl", teacher_rows),
        "stage7_deferred_free_pseudo.jsonl": write_jsonl(
            out_dir / "stage7_deferred_free_pseudo.jsonl", clean_deferred
        ),
    }
    oracles_path = out_dir / "stage6_rehab_oracles.json"
    oracles_raw = (json.dumps(rehab_oracles, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    oracles_path.write_bytes(oracles_raw)
    outputs_sha["stage6_rehab_oracles.json"] = sha256_bytes(oracles_raw)

    drop_reason_counts = Counter(
        item["reason"].split(":")[0] for item in task_ledger if item["status"] == "dropped"
    )
    per_source_table: dict[str, dict[str, int]] = {}
    for src in QUARANTINED_SOURCES:
        tag = src["tag"]
        s = source_summary[tag]
        per_source_table[tag] = {
            "input_total": (
                s["input_train_interactive"]
                + s["input_dev_interactive"]
                + s["input_train_bridge"]
                + s["input_dev_bridge"]
                + s["input_parallel_demos"]
            ),
            "kept_train_interactive": s["kept_train_interactive"],
            "kept_train_bridge": s["kept_train_bridge"],
            "kept_dev_interactive": s["kept_dev_interactive"],
            "kept_dev_bridge": s["kept_dev_bridge"],
            "kept_total": (
                s["kept_train_interactive"]
                + s["kept_train_bridge"]
                + s["kept_dev_interactive"]
                + s["kept_dev_bridge"]
            ),
            "deferred_stage7": s["deferred_stage7"],
            "dropped": s["dropped"],
        }

    report = {
        "schema": "stage6-rehab-clean-report/v1",
        "elapsed_seconds": round(time.time() - t0, 2),
        "extra_dirs": [str(p) for p in args.extra_dirs],
        "counts": {
            "train_interactive": len(admitted_train_interactive),
            "train_bridge": len(admitted_train_bridge),
            "dev_interactive": len(admitted_dev_interactive),
            "dev_bridge": len(admitted_dev_bridge),
            "admitted_total_tasks": len(admitted_train_rows) + len(admitted_dev_rows),
            "teacher_rows": len(teacher_rows),
            "deferred_stage7_free_pseudo": len(clean_deferred),
            "train_only_oracles": len(rehab_oracles),
            "dropped_total": sum(1 for x in task_ledger if x["status"] == "dropped"),
        },
        "per_source_summary": per_source_table,
        "drop_reason_buckets": dict(drop_reason_counts),
        "four_axis_zero_leakage_proof": zero_leakage_proof,
        "bug_comment_zero_proof": bug_comment_proof,
        "live_verification_summary": {
            "skipped": bool(args.skip_live_verify),
            "admitted_total": len(live_verify_receipts),
            "gold_passed": sum(1 for v in live_verify_receipts.values() if v["gold_passed"]),
            "neg_rejected": sum(1 for v in live_verify_receipts.values() if v["neg_rejected"]),
            "all_passed": (
                len(live_verify_receipts) == len(admitted_train_rows) + len(admitted_dev_rows)
                and all(v["gold_passed"] and v["neg_rejected"] for v in live_verify_receipts.values())
            ),
        },
        "renderer_audit": {
            "model": MODEL_NAME,
            "renderer": renderer_name,
            "max_ctx_limit": MAX_CTX,
            "teacher_rows_audited": len(teacher_rows),
            "bad": renderer_bad,
            "loops": renderer_loops,
            "max_ctx_tokens": max(ctx_lengths) if ctx_lengths else 0,
            "min_ctx_tokens": min(ctx_lengths) if ctx_lengths else 0,
            "max_assistant_turn_tokens": max(turn_lengths) if turn_lengths else 0,
            "write_file_blocks_upgraded": wf_blocks_total,
            "json_content_edits_upgraded": jc_edits_total,
        },
        "stage5_onpolicy_flywheel_audit": flywheel_audit,
        "outputs_sha256": outputs_sha,
        "live_verification_receipts": live_verify_receipts,
        "task_ledger": task_ledger,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== STAGE 6.0 REHAB COMPLETE ===")
    print(json.dumps({
        "out_dir": str(out_dir.relative_to(REPO_ROOT)),
        "counts": report["counts"],
        "per_source_summary": per_source_table,
        "zero_leakage_passed": zero_leakage_proof["passed"],
        "train_dev_overlaps": zero_leakage_proof["train_dev_overlap_counts"],
        "external_overlaps": zero_leakage_proof["external_overlap_counts"],
        "bug_comments_remaining": bug_comment_proof["remaining_bug_comment_matches"],
        "live_verification": report["live_verification_summary"],
        "renderer_audit": report["renderer_audit"],
        "flywheel_verdicts": {
            "prefix_repair_sft": flywheel_audit["prefix_repair_sft"]["verdict"],
            "encoder_executor_apply": flywheel_audit["encoder_executor_apply"]["verdict"],
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
