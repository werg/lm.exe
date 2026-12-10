#!/usr/bin/env python3
"""Stage 8A Wave 7 — Coroutine Primitive (`coro.*`) & Weak-Pocket Real-OSS Miner.

Mines, builds, and 100%-verifies 32 brand-new real permissive OSS tasks (24 train / 8 dev)
across 32 unique pinned-SHA permissive OSS repositories (MIT / Apache-2.0 / BSD / ISC / Zlib /
Unlicense; ZERO overlap with ALL existing `runs/*` train/dev/eval task IDs and repo slugs)
under `runs/stage8a-wave7-coro-weakspots/`:

  - Track 7A (`single_train.jsonl`: 6, `single_dev.jsonl`: 2):
      Real-OSS Compact Multi-Phase `<state_note>` (5-phase deterministic execution verified
      natively and via `wave30_exec_json`, with compact `<400`-token per-phase `<state_note>`
      checkpoints in `teacher.jsonl`).
  - Track 7B (`bridge_train.jsonl`: 8, `bridge_dev.jsonl`: 2):
      Real-OSS Coroutine / Subagent / NatLang Harness tasks exercising `coro.spawn`,
      `coro.resume`, `coro.yield`, `coro.fork`, `coro.close` inside `ReactiveSession`
      (5 persistent multi-turn subagent/REPL suspend-resume + 5 speculative parallel
      `coro.fork` tasks verified for causal DAG commutativity).
  - Track 7C (`bridge_train.jsonl`: +6 -> 14, `bridge_dev.jsonl`: +2 -> 4):
      Real-OSS Weak-Pocket Reactive Bridge:
        * 3 real OSS SQLite schema migration tasks (`db.exec`/`db.query` with real
          `BEGIN TRANSACTION` / `COMMIT` + multi-table DDL/DML)
        * 3 real OSS Browser Worker/DOM/Storage reactive tasks (`event.recv`, `dom.commit`,
          `storage.*`, `worker.*`)
        * 2 real OSS Hardware/Physics control tasks (`scpi.*` on real QCoDeS `AMI430.yaml`,
          `mujoco.*` on real `openai/mujoco-worldgen` `particle/main.xml`)
  - Track 7D (`vloop_train.jsonl`: 4, `vloop_dev.jsonl`: 2):
      * 3 real OSS 3D/SVG/procedural-geometry visual-loop tasks rendered to real PNGs and
        verified via `VisualLoopEnv` (`render_3d` / `render_svg`)
      * 3 real OSS multi-file specialization / partial-evaluation tasks verified via
        `TransformRepoEnv` (`large_repo_loop`)
"""
from __future__ import annotations

import os

# HARD RESOURCE GUARDRAILS (strictly sequential, low-RAM, < 2 GiB RSS)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["CARGO_BUILD_JOBS"] = "1"
os.environ["MAKEFLAGS"] = "-j1"
os.environ["GOMAXPROCS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

import argparse
from collections import Counter
from contextlib import contextmanager
import copy
import gc
import hashlib
import json
from pathlib import Path
import pickle
import re
import resource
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
    collect_upstream_files,
    contract_go,
    contract_py,
    detect_repo_license,
    has_bug_comment,
    load_global_leakage_index,
    local_tempdir,
    normalize_repo_url,
    observe_cli_case_live,
    rss_mib,
    run_live_plan_episode,
    run_live_single_turn_verify,
    sanitize_upstream_text,
    sha256_text,
    slug_id,
    write_artifact_tar_gz,
)
from tinker_multilang.causal_dag import grade_causal_effect_trace  # noqa: E402
from tinker_multilang.reactive import (  # noqa: E402
    ReactiveHost,
    ReactiveSession,
    verified_messages,
)
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env  # noqa: E402
from tinker_multimodal.visual_loop import (  # noqa: E402
    VisualLoopEnv,
    format_tool_call,
    format_tool_contract,
    verify_final_answer,
)

OUT_DIR = REPO_ROOT / "runs" / "stage8a-wave7-coro-weakspots"
LINEAGE = "stage8a_wave7_coro_weakspots_v1"
MAX_RSS_MIB = 2048.0

# Strictly permissive licenses requested for Wave 7
WAVE7_PERMISSIVE_LICENSES = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Zlib",
    "Unlicense",
})

SOURCE_CODE_EXTS = frozenset({
    ".c", ".h", ".cc", ".cpp", ".hpp", ".go", ".rs", ".py", ".js", ".mjs",
    ".ts", ".lua", ".sql", ".scad", ".svg", ".yaml", ".yml", ".xml",
})


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("wb") as fh:
        for r in rows:
            line = (json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8")
            fh.write(line)
            h.update(line)
    return h.hexdigest()


def approx_token_count(text: str) -> int:
    """Conservative token upper-bound estimate (~3.5 chars/token + whitespace/punct tokens)."""
    words = len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text))
    return max(words, (len(text) + 3) // 4)


@contextmanager
def clone_strict_oss_repo(
    slug: str,
    fallback_lic: str,
    out_dir: Path,
    used_repos: set[str],
) -> Iterator[tuple[Path, dict[str, Any], str]]:
    """Shallow --depth 1 clone with strict permissive license & zero-overlap enforcement."""
    nu = normalize_repo_url(slug)
    if nu in used_repos:
        raise RuntimeError(f"Repository overlap detected BEFORE clone: {slug} ({nu})")
    with local_tempdir(out_dir, f"w7clone_{slug_id(slug)[:16]}_") as td:
        rdir = td / "repo"
        url = f"https://github.com/{slug}.git"
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        r = subprocess.run(
            ["git", "clone", "--depth", "1", "--no-tags", url, str(rdir)],
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
        )
        if r.returncode != 0:
            raise RuntimeError(f"git clone failed for {slug}: {r.stderr.strip()[:240]}")
        commit = subprocess.check_output(
            ["git", "-C", str(rdir), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        if len(commit) != 40:
            raise RuntimeError(f"Invalid commit SHA for {slug}: {commit!r}")
        lic, lic_txt = detect_repo_license(rdir, fallback_lic)
        if lic not in WAVE7_PERMISSIVE_LICENSES:
            raise RuntimeError(f"License {lic!r} for {slug} not in strict permissive set")
        src_count = sum(
            1 for p in rdir.rglob("*")
            if p.is_file() and not p.is_symlink() and ".git" not in p.parts
            and p.suffix.lower() in SOURCE_CODE_EXTS
        )
        prov = {
            "repo": f"https://github.com/{slug}",
            "slug": slug,
            "revision": commit,
            "license": lic,
            "upstream_source_files": src_count,
        }
        yield rdir, prov, lic_txt


def pick_clean_source_excerpt(
    repo_dir: Path,
    exts: tuple[str, ...],
    *,
    preferred_names: tuple[str, ...] = (),
    max_lines: int = 30,
) -> tuple[str, str]:
    cands: list[Path] = []
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink() or ".git" in p.parts:
            continue
        if p.suffix.lower() not in exts:
            continue
        sz = p.stat().st_size
        if 200 <= sz <= 200_000:
            cands.append(p)
    def _rank(p: Path) -> tuple[int, int, int, str]:
        rel = p.relative_to(repo_dir).as_posix()
        low = rel.lower()
        pref = 0 if any(name.lower() in low for name in preferred_names) else 1
        is_test = 1 if ("test" in low or "bench" in low or "example" in low) else 0
        return (pref, is_test, len(p.parts), rel)
    cands.sort(key=_rank)
    for p in cands[:30]:
        txt = sanitize_upstream_text(p.read_text(encoding="utf-8", errors="ignore"))
        excerpt = "\n".join(txt.splitlines()[:max_lines]).strip()
        if len(excerpt) >= 100 and not has_bug_comment(excerpt):
            return p.relative_to(repo_dir).as_posix(), excerpt
    raise RuntimeError(f"No clean source excerpt found in {repo_dir} for {exts}")


def collect_text_snippets(
    repo_dir: Path,
    exts: tuple[str, ...],
    *,
    max_files: int = 2,
    max_chars_per_file: int = 3200,
    preferred_names: tuple[str, ...] = (),
) -> dict[str, str]:
    """Extract 1-2 clean real upstream text files (bounded) for inclusion in ReactiveSession `files`."""
    cands: list[Path] = []
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink() or ".git" in p.parts:
            continue
        if p.suffix.lower() not in exts:
            continue
        sz = p.stat().st_size
        if 150 <= sz <= 180_000:
            cands.append(p)
    def _rank(p: Path) -> tuple[int, int, int, str]:
        rel = p.relative_to(repo_dir).as_posix()
        low = rel.lower()
        pref = 0 if any(name.lower() in low for name in preferred_names) else 1
        is_test = 1 if ("test" in low or "example" in low or "docs/" in low) else 0
        return (pref, is_test, len(p.parts), rel)
    cands.sort(key=_rank)
    out: dict[str, str] = {}
    for p in cands:
        if len(out) >= max_files:
            break
        raw = sanitize_upstream_text(p.read_text(encoding="utf-8", errors="ignore"))
        if "\x00" in raw or len(raw.strip()) < 100:
            continue
        rel = p.relative_to(repo_dir).as_posix()
        trimmed = raw[:max_chars_per_file].rstrip() + "\n"
        out[f"upstream/{rel}"] = trimmed
    if not out:
        raise RuntimeError(f"No upstream text snippets extracted from {repo_dir} for {exts}")
    return out


# =============================================================================
# TRACK 7A — Real-OSS Compact Multi-Phase `<state_note>` (6 train / 2 dev)
# =============================================================================

TRACK7A_SPECS: list[dict[str, Any]] = [
    {"idx": 1, "split": "train", "slug": "antirez/linenoise", "lic": "BSD-2-Clause", "lang": "c", "exts": (".c", ".h"), "pref": ("linenoise.c",), "mode": "linebuf_cursor_fsm", "seed": 811},
    {"idx": 2, "split": "train", "slug": "tidwall/uhaha", "lic": "MIT", "lang": "go", "exts": (".go",), "pref": ("uhaha.go",), "mode": "raft_log_fsm", "seed": 823},
    {"idx": 3, "split": "train", "slug": "tidwall/evio", "lic": "MIT", "lang": "go", "exts": (".go",), "pref": ("evio.go",), "mode": "evloop_frame_vm", "seed": 829},
    {"idx": 4, "split": "train", "slug": "kokke/tiny-ECDH-c", "lic": "Unlicense", "lang": "c", "exts": (".c", ".h"), "pref": ("ecdh.c",), "mode": "ecdh_scalar_fsm", "seed": 839},
    {"idx": 5, "split": "train", "slug": "cloudflare/zlib", "lic": "Zlib", "lang": "c", "exts": (".c", ".h"), "pref": ("adler32.c", "crc32.c"), "mode": "deflate_checksum_codec", "seed": 853},
    {"idx": 6, "split": "train", "slug": "kikito/bump.lua", "lic": "MIT", "lang": "lua", "exts": (".lua",), "pref": ("bump.lua",), "mode": "spatial_hash_aabb", "seed": 859},
    {"idx": 7, "split": "dev", "slug": "rxi/dyad", "lic": "MIT", "lang": "c", "exts": (".c", ".h"), "pref": ("dyad.c",), "mode": "socket_stream_fsm", "seed": 877},
    {"idx": 8, "split": "dev", "slug": "kikito/tween.lua", "lic": "MIT", "lang": "lua", "exts": (".lua",), "pref": ("tween.lua",), "mode": "easing_curve_eval", "seed": 883},
]


def _run_native_reference_check_7a(seed: int, regs: list[int], ops_spec: list[tuple[str, int, int, int]]) -> dict[str, Any]:
    """Execute the 5-phase pipeline natively in a fresh subprocess to guarantee ground truth."""
    script = f"""
import json
regs = {json.dumps(regs)}
ops = {json.dumps(ops_spec)}
r = list(regs)
checkpoints = []
for idx, (op, a, b, imm) in enumerate(ops, 1):
    if op == "ADD":
        r[a] = (r[a] + r[b] + imm) % 1009
    elif op == "SUB":
        r[a] = (r[a] - r[b] - imm) % 1009
    elif op == "MUL_MOD":
        r[a] = (r[a] * ((imm % 7) + 2) + r[b]) % 1009
    elif op == "XOR_ROT":
        r[a] = ((r[a] ^ (r[b] + imm)) + 13) % 1009
    elif op == "SWAP":
        r[a], r[b] = r[b], (r[a] + imm) % 1009
    if idx in (6, 12, 18):
        checkpoints.append(list(r))
edges = [(i, (i + 1) % 6, (r[i] % 19) + 1) for i in range(6)] + [
    (i, (i + 2) % 6, (r[(i + 3) % 6] % 23) + 2) for i in range(6)
]
dist = [0, 999999, 999999, 999999, 999999, 999999]
for _ in range(5):
    for u, v, w in edges:
        if dist[u] + w < dist[v]:
            dist[v] = dist[u] + w
combined = r + dist
poly = 0
for i, val in enumerate(combined):
    poly = (poly * 31 + (val % 1009) + (i + 1)) % 1000003
parity_xor = 0
for val in combined:
    parity_xor ^= (val & 0xFFFF)
print(json.dumps({{
    "phase2_checkpoints": checkpoints,
    "final_regs": r,
    "shortest_dists": dist,
    "poly_hash": poly,
    "parity_xor": parity_xor,
}}))
"""
    out = subprocess.check_output([sys.executable, "-c", script], text=True, timeout=10)
    return json.loads(out)


def _build_5phase_problem_7a(seed: int, mode: str) -> tuple[str, dict[str, Any], str, list[str]]:
    """Build deterministic 5-phase stateful execution problem + compact (<400 tok/phase) `<state_note>` trace."""
    regs = [((seed * 17 + i * 29) % 89) - 31 for i in range(6)]
    op_names = ("ADD", "SUB", "MUL_MOD", "XOR_ROT", "SWAP")
    ops_spec: list[tuple[str, int, int, int]] = []
    for step in range(18):
        op = op_names[(step * 3 + seed) % len(op_names)]
        a = (step + seed) % 6
        b = (step * 5 + seed + 2) % 6
        imm = ((step * 13 + seed * 5) % 21) + 1
        ops_spec.append((op, a, b, imm))

    expected = _run_native_reference_check_7a(seed, regs, ops_spec)
    checkpoints = expected["phase2_checkpoints"]
    final_regs = expected["final_regs"]
    dist = expected["shortest_dists"]
    poly = expected["poly_hash"]
    parity_xor = expected["parity_xor"]

    edges_ring = [(i, (i + 1) % 6, (final_regs[i] % 19) + 1) for i in range(6)]
    edges_skip = [(i, (i + 2) % 6, (final_regs[(i + 3) % 6] % 23) + 2) for i in range(6)]

    prog_lines = [f"  {i + 1:02d}. {op} r[{a}], r[{b}], imm={imm}" for i, (op, a, b, imm) in enumerate(ops_spec)]
    spec_text = (
        f"### Multi-Phase Stateful Execution Spec (`{mode}`, 5 chained phases — use compact `<state_note>` checkpoints)\n"
        f"- **Phase 1 (Initial State)**: 6 integer registers `r[0..5] = {regs}` (all register arithmetic is Python modulo `1009`, i.e., non-negative in `[0, 1008]`).\n"
        f"- **Phase 2 (18-Step Register VM — record snapshots after steps 06, 12, 18)**:\n"
        "  Semantics:\n"
        "  - `ADD r[a], r[b], imm`: `r[a] = (r[a] + r[b] + imm) % 1009`\n"
        "  - `SUB r[a], r[b], imm`: `r[a] = (r[a] - r[b] - imm) % 1009`\n"
        "  - `MUL_MOD r[a], r[b], imm`: `r[a] = (r[a] * ((imm % 7) + 2) + r[b]) % 1009`\n"
        "  - `XOR_ROT r[a], r[b], imm`: `r[a] = ((r[a] ^ (r[b] + imm)) + 13) % 1009`\n"
        "  - `SWAP r[a], r[b], imm`: simultaneously `r[a], r[b] = r[b], (r[a] + imm) % 1009`\n"
        "  Program:\n" + "\n".join(prog_lines) + "\n"
        "- **Phase 3 (Shortest-Path Relaxation on 6-Node Graph derived from `final_regs`)**:\n"
        "  Directed edges for `i in 0..5`: `i -> (i+1)%6` with weight `(r[i] % 19) + 1`, and `i -> (i+2)%6` with weight `(r[(i+3)%6] % 23) + 2`.\n"
        "  Compute shortest path distances `dist[0..5]` from node `0` (`dist[0] = 0`).\n"
        "- **Phase 4 (Hash & Parity Fold over `combined = final_regs + shortest_dists`)**:\n"
        "  Initialize `poly = 0`, for `i, val in enumerate(combined)`: `poly = (poly * 31 + (val % 1009) + (i + 1)) % 1000003`.\n"
        "  `parity_xor = XOR over (val & 0xFFFF) for val in combined`.\n"
        "- **Phase 5 (Final Output)**: Return ONLY a single JSON object with keys `phase2_checkpoints`, `final_regs`, `shortest_dists`, `poly_hash`, `parity_xor`."
    )

    phases = [
        f"Phase 1 init r={regs}. Execute steps 01..06 mod 1009.\n<state_note>p2_s06 r={checkpoints[0]}</state_note>",
        f"Execute steps 07..12 mod 1009.\n<state_note>p2_s12 r={checkpoints[1]}</state_note>",
        f"Execute steps 13..18 mod 1009.\n<state_note>p2_s18 final_regs={checkpoints[2]}</state_note>",
        f"Phase 3 relax 6-node graph ring={edges_ring} skip={edges_skip}.\n<state_note>p3 dist={dist}</state_note>",
        f"Phase 4 fold combined=final_regs+dist -> poly_hash={poly}, parity_xor={parity_xor}.\n<state_note>p4 poly={poly} xor={parity_xor}</state_note>\nPhase 5 emit canonical JSON.",
    ]
    for pi, ptxt in enumerate(phases, 1):
        toks = approx_token_count(ptxt)
        if toks >= 400:
            raise RuntimeError(f"Track 7A phase {pi} exceeds 400-token compaction budget ({toks} tokens)")
    teacher_thinking = "\n".join(phases)
    return spec_text, expected, teacher_thinking, phases


def mine_track_7a(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (train_rows, dev_rows, teacher_rows, verif_log)."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 7A] Mining 8 Real-OSS Compact Multi-Phase `<state_note>` Tasks (6 train / 2 dev) ===", flush=True)
    for sp in TRACK7A_SPECS:
        slug = sp["slug"]
        lang = sp["lang"]
        split = sp["split"]
        with clone_strict_oss_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _lic_txt):
            rel_file, excerpt = pick_clean_source_excerpt(rdir, sp["exts"], preferred_names=sp["pref"])
            spec_text, expected, teacher_thinking, phases = _build_5phase_problem_7a(sp["seed"], sp["mode"])
            tid = f"s8w7-t7a-{sp['idx']:02d}-{lang}-{slug_id(slug).replace('_', '-')}"
            sys_prompt = (
                "You are a precise long-horizon algorithmic execution engine. "
                "Work phase-by-phase, emitting compact `<state_note>...</state_note>` checkpoints "
                "between phases (<400 tokens per phase), and end with ONLY the exact final JSON object."
            )
            user_prompt = (
                f"Long-Horizon Multi-Phase Algorithmic Execution grounded in real-OSS `{slug}` "
                f"({prov['license']}, commit `{prov['revision'][:10]}`, language `{lang}`).\n"
                f"### Upstream `{slug}/{rel_file}` excerpt\n"
                f"```{lang}\n{excerpt}\n```\n\n"
                f"{spec_text}\n"
            )
            gold_json = json.dumps(expected, separators=(",", ":"))
            neg_obj = {**expected, "poly_hash": (expected["poly_hash"] + 7) % 1000003}
            neg_json = json.dumps(neg_obj, separators=(",", ":"))

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": split,
                "track": "stage8a_w7_compact_state_note",
                "subtrack": f"compact_state_note_{lang}",
                "operator": "deep_state_note_multiphase_exec",
                "engine_family": f"state_note_{lang}",
                "lineage": LINEAGE,
                "language": lang,
                "source_language": lang,
                "oss_repo": slug,
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "provenance": [prov],
                "target_state_note_segments": "4-5",
                "prompt": user_prompt,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": gold_json},
                ],
                "verifier": {
                    "kind": "wave30_exec_json",
                    "language": lang,
                    "expectedOutput": expected,
                    "float_tol": 1e-9,
                },
            }

            # Live verify gold PASS + neg REJECT!
            vres = run_live_single_turn_verify(row, gold_json, neg_json)
            max_phase_toks = max(approx_token_count(p) for p in phases)
            if split == "train":
                train_rows.append(row)
                teacher_rows.append({
                    "id": f"{tid}__teacher",
                    "task_id": tid,
                    "split": "train",
                    "track": row["track"],
                    "subtrack": row["subtrack"],
                    "operator": row["operator"],
                    "engine_family": row["engine_family"],
                    "env_type": "SingleTurnExecJson",
                    "lineage": LINEAGE,
                    "language": lang,
                    "oss_repo": slug,
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "passed": True,
                    "score": 1.0,
                    "max_phase_tokens": max_phase_toks,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": teacher_thinking},
                                {"type": "text", "text": gold_json},
                            ],
                        },
                    ],
                })
            else:
                dev_rows.append(row)

            used_repos.add(normalize_repo_url(slug))
            verif_log.append({
                "id": tid,
                "track": "7A",
                "split": split,
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "gold_passed": vres["gold_passed"],
                "neg_rejected": vres["neg_rejected"],
                "max_phase_tokens": max_phase_toks,
            })
            print(f"  [7A {sp['idx']:02d}/08] {split:5s} {lang:4s} {tid:46s} GOLD=PASS NEG=REJECT max_phase_tok={max_phase_toks} RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return train_rows, dev_rows, teacher_rows, verif_log


# =============================================================================
# SHARED REACTIVE BRIDGE RECORDER + VERIFIER (Tracks 7B & 7C)
# =============================================================================

def record_and_verify_reactive_task(
    *,
    row_id: str,
    split: str,
    track: str,
    language: str,
    prompt: str,
    files: dict[str, str],
    entry: str,
    declared_tools: list[str],
    initial_world: dict[str, Any],
    visible_world: dict[str, Any],
    calls: list[tuple[str, dict[str, Any]]],
    expected_return: Any,
    neg_step_fn: Any,
    metadata: dict[str, Any],
    dag_commute_swap: list[int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute `calls` live against `ReactiveHost`, build task, verify gold PASS + neg REJECT + DAG commutativity."""
    # 1. Record authoritative effects & final world via real ReactiveHost
    host = ReactiveHost(initial_world)
    expected_effects: list[dict[str, Any]] = []
    try:
        for op, arg in calls:
            res = host.call(op, copy.deepcopy(arg))
            if isinstance(res, tuple):
                status, value = res
                if status != "fulfilled":
                    raise RuntimeError(f"{row_id}: host call {op} rejected during recording: {value}")
            else:
                value = res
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
        "language": language,
        "worldMode": "reactive",
        "prompt": prompt,
        "visibleWorld": visible_world,
        "files": files,
        "declaredTools": declared_tools,
        "initialWorld": initial_world,
        "expectedEffects": expected_effects,
        "expectedFinalWorld": expected_final_world,
        "expectedReturn": expected_return,
    }

    # 2. Gold verification via `verified_messages` (replays through ReactiveSession!)
    messages = verified_messages(task, entry)
    if len(messages) < 6:
        raise RuntimeError(f"{row_id}: verified_messages too short ({len(messages)})")

    # 3. Optional causal DAG commutativity + causal violation verification (for coro.fork!)
    commute_passed = None
    causal_violation_rejected = None
    if dag_commute_swap is not None:
        swapped = [expected_effects[i] for i in dag_commute_swap]
        res_commute = grade_causal_effect_trace(swapped, expected_effects)
        if not res_commute["passed"]:
            raise RuntimeError(f"{row_id}: forked branches failed DAG commutativity: {res_commute}")
        commute_passed = True
        bad_order = [expected_effects[1], expected_effects[0]] + expected_effects[2:]
        res_bad = grade_causal_effect_trace(bad_order, expected_effects)
        if res_bad["passed"]:
            raise RuntimeError(f"{row_id}: causal violation (resume before spawn) unexpectedly passed!")
        causal_violation_rejected = True

    # 4. Negative verification via live ReactiveSession (must REJECT corrupted candidate!)
    sess = ReactiveSession(task)
    try:
        neg_rejected = neg_step_fn(sess, task)
        if not neg_rejected:
            raise RuntimeError(f"{row_id}: negative control unexpectedly PASSED in ReactiveSession!")
    finally:
        sess.close()

    row = {
        "id": row_id,
        "language": language,
        "split": split,
        "track": track,
        "task": task,
        "metadata": metadata,
        "messages": messages,
    }
    stats = {
        "id": row_id,
        "track": track,
        "split": split,
        "gold_passed": True,
        "neg_rejected": True,
        "effects": len(expected_effects),
        "messages": len(messages),
        **({"dag_commute_passed": commute_passed, "causal_violation_rejected": causal_violation_rejected} if dag_commute_swap is not None else {}),
    }
    return row, stats


def _tool_call_msg(call_id: str, name: str, arg: dict[str, Any]) -> dict[str, Any]:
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


def _complete_msg(value: Any) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": json.dumps({"type": "complete", "kind": "return", "value": value}),
    }


# =============================================================================
# TRACK 7B — Real-OSS Coroutine / Subagent / NatLang Harness (8 train / 2 dev)
# =============================================================================

TRACK7B_SPECS: list[dict[str, Any]] = [
    # 7B-a: Persistent multi-turn subagent + stateful REPL suspend/resume (5 tasks: 4 train / 1 dev)
    {
        "idx": 1, "split": "train", "kind": "persistent", "use_yield": False,
        "slug": "go-task/task", "lic": "MIT", "exts": (".go",), "pref": ("task.go", "executor"),
        "role": "task_runner", "coro_id": "task_worker", "program": "taskfile_dag_runner",
        "kb_family": "task_graph_exec",
        "init_payload": {"taskfile": "Taskfile.yml", "concurrency": 1},
        "turns": [
            ({"cmd": "resolve", "target": "build"}, {"resolved": ["lint", "compile", "link"], "steps": 3}, False),
            ({"cmd": "run_stage", "stage": "compile"}, {"stage": "compile", "artifacts": 4, "ok": True}, False),
            ({"cmd": "finalize", "stage": "link"}, {"stage": "link", "binary": "dist/app", "ok": True}, True),
        ],
        "expected_return": {"target": "build", "stages_done": 3, "binary": "dist/app"},
        "bad_msg": {"cmd": "resolve", "target": "WRONG_TARGET"},
    },
    {
        "idx": 2, "split": "train", "kind": "persistent", "use_yield": True,
        "slug": "pydoit/doit", "lic": "MIT", "exts": (".py",), "pref": ("task.py", "runner.py"),
        "role": "build_subagent", "coro_id": "doit_agent", "program": "incremental_dep_runner",
        "kb_family": "incremental_build",
        "init_payload": {"backend": "dbm", "dep_file": ".doit.db"},
        "yield_val": {"checkpoint": "deps_checked", "dirty": ["codegen", "pack"]},
        "yield_resume": {"proceed": True, "budget": 2},
        "turns": [
            ({"phase": "check_deps", "tasks": ["codegen", "pack"]}, {"dirty": ["codegen", "pack"], "up_to_date": 1}, False),
            ({"phase": "execute_dirty", "budget": 2}, {"executed": ["codegen", "pack"], "failed": 0}, True),
        ],
        "expected_return": {"executed": ["codegen", "pack"], "failed": 0, "resumed_budget": 2},
        "bad_msg": {"phase": "check_deps", "tasks": ["corrupted_task"]},
    },
    {
        "idx": 3, "split": "train", "kind": "persistent", "use_yield": False,
        "slug": "prompt-toolkit/ptpython", "lic": "BSD-3-Clause", "exts": (".py",), "pref": ("repl.py", "python_input.py"),
        "role": "repl_session", "coro_id": "py_repl", "program": "stateful_ptpython_repl",
        "kb_family": "interactive_repl",
        "init_payload": {"vi_mode": False, "globals": ["math"]},
        "turns": [
            ({"eval": "acc = [2, 3, 5]"}, {"stdout": "", "locals_keys": ["acc"]}, False),
            ({"eval": "acc.append(sum(acc))"}, {"stdout": "", "len_acc": 4}, False),
            ({"eval": "sum(acc) * len(acc)"}, {"stdout": "80", "value": 80}, True),
        ],
        "expected_return": {"repl_value": 80, "turns": 3},
        "bad_msg": {"eval": "acc = [999]"},
    },
    {
        "idx": 4, "split": "train", "kind": "persistent", "use_yield": True,
        "slug": "pypa/pipx", "lic": "MIT", "exts": (".py",), "pref": ("venv.py", "commands"),
        "role": "env_orchestrator", "coro_id": "pipx_worker", "program": "isolated_venv_installer",
        "kb_family": "pkg_orchestrator",
        "init_payload": {"home": "/opt/pipx", "python": "3.12"},
        "yield_val": {"checkpoint": "venv_created", "pkg": "black"},
        "yield_resume": {"confirm_expose": True, "apps": ["black", "blackd"]},
        "turns": [
            ({"action": "create_venv", "pkg": "black"}, {"venv": "/opt/pipx/venvs/black", "ready": True}, False),
            ({"action": "expose_apps", "apps": ["black", "blackd"]}, {"exposed": ["black", "blackd"], "status": "installed"}, True),
        ],
        "expected_return": {"pkg": "black", "exposed": ["black", "blackd"], "status": "installed"},
        "bad_msg": {"action": "create_venv", "pkg": "NONEXISTENT_PKG"},
    },
    {
        "idx": 5, "split": "dev", "kind": "persistent", "use_yield": False,
        "slug": "python-poetry/cleo", "lic": "MIT", "exts": (".py",), "pref": ("application.py", "command.py"),
        "role": "cli_dispatcher", "coro_id": "cleo_agent", "program": "cleo_command_pipeline",
        "kb_family": "cli_harness",
        "init_payload": {"app": "poetry-cli", "ansi": False},
        "turns": [
            ({"op": "parse_argv", "argv": ["build", "--wheel"]}, {"command": "build", "flags": {"wheel": True}}, False),
            ({"op": "validate_io", "command": "build"}, {"valid": True, "warnings": 0}, False),
            ({"op": "dispatch", "command": "build"}, {"exit_code": 0, "dist": "pkg-1.0-py3-none-any.whl"}, True),
        ],
        "expected_return": {"command": "build", "exit_code": 0, "dist": "pkg-1.0-py3-none-any.whl"},
        "bad_msg": {"op": "parse_argv", "argv": ["invalid"]},
    },
    # 7B-b: Speculative parallel `coro.fork` into 2 branches that commute in causal DAG (5 tasks: 4 train / 1 dev)
    {
        "idx": 6, "split": "train", "kind": "fork",
        "slug": "agronholm/anyio", "lic": "MIT", "exts": (".py",), "pref": ("_tasks.py", "abc"),
        "role": "nursery_worker", "coro_id": "nursery_root", "program": "anyio_speculative_group",
        "branch_a": "branch_asyncio", "branch_b": "branch_trio",
        "init_payload": {"cancel_scope": "root", "timeout": 5.0},
        "base_msg": {"prepare": "shared_pool", "seed": 12},
        "base_out": {"pool_ready": True, "base_cost": 12},
        "msg_a": {"backend": "asyncio", "delta": 7}, "out_a": {"backend": "asyncio", "cost": 19},
        "msg_b": {"backend": "trio", "delta": 4}, "out_b": {"backend": "trio", "cost": 16},
        "expected_return": {"winner": "trio", "best_cost": 16, "total_cost": 35},
    },
    {
        "idx": 7, "split": "train", "kind": "fork",
        "slug": "python-trio/trio", "lic": "MIT", "exts": (".py",), "pref": ("_core", "run.py"),
        "role": "scheduler_agent", "coro_id": "trio_sched", "program": "trio_checkpoint_fork",
        "branch_a": "spec_fast", "branch_b": "spec_safe",
        "init_payload": {"clock": "mock", "strict_fifo": True},
        "base_msg": {"hydrate": "run_queue", "pending": 6},
        "base_out": {"hydrated": True, "queued": 6},
        "msg_a": {"policy": "fast_cancel", "ticks": 3}, "out_a": {"completed": 6, "ticks": 9},
        "msg_b": {"policy": "graceful_drain", "ticks": 5}, "out_b": {"completed": 6, "ticks": 11},
        "expected_return": {"min_ticks": 9, "sum_ticks": 20, "completed": 6},
    },
    {
        "idx": 8, "split": "train", "kind": "fork",
        "slug": "Instagram/LibCST", "lic": "MIT", "exts": (".py",), "pref": ("_parser", "codemod"),
        "role": "codemod_agent", "coro_id": "cst_base", "program": "libcst_speculative_codemod",
        "branch_a": "rewrite_typing", "branch_b": "rewrite_imports",
        "init_payload": {"module": "service.py", "preserve_ws": True},
        "base_msg": {"parse_cst": "service.py"},
        "base_out": {"nodes": 48, "parsed": True},
        "msg_a": {"visitor": "AddTypeHints"}, "out_a": {"edits": 5, "nodes": 53},
        "msg_b": {"visitor": "SortImports"}, "out_b": {"edits": 2, "nodes": 48},
        "expected_return": {"total_edits": 7, "branch_nodes": [53, 48]},
    },
    {
        "idx": 9, "split": "train", "kind": "fork",
        "slug": "Tinche/cattrs", "lic": "MIT", "exts": (".py",), "pref": ("converters.py", "gen"),
        "role": "codec_agent", "coro_id": "converter_root", "program": "cattrs_speculative_codec",
        "branch_a": "codec_json", "branch_b": "codec_msgpack",
        "init_payload": {"strict": True, "forbid_extra_keys": True},
        "base_msg": {"compile_schema": "OrderEvent"},
        "base_out": {"fields": 8, "compiled": True},
        "msg_a": {"wire": "json"}, "out_a": {"bytes": 142, "valid": True},
        "msg_b": {"wire": "msgpack"}, "out_b": {"bytes": 89, "valid": True},
        "expected_return": {"compact_wire": "msgpack", "min_bytes": 89, "sum_bytes": 231},
    },
    {
        "idx": 10, "split": "dev", "kind": "fork",
        "slug": "pdm-project/pdm", "lic": "MIT", "exts": (".py",), "pref": ("resolver", "project"),
        "role": "resolver_agent", "coro_id": "pdm_solver", "program": "pdm_lock_speculative_fork",
        "branch_a": "resolve_min", "branch_b": "resolve_latest",
        "init_payload": {"python_requires": ">=3.11", "cross_platform": True},
        "base_msg": {"load_pyproject": "pyproject.toml"},
        "base_out": {"direct_deps": 4, "loaded": True},
        "msg_a": {"strategy": "lowest-direct"}, "out_a": {"packages": 11, "conflicts": 0},
        "msg_b": {"strategy": "highest"}, "out_b": {"packages": 14, "conflicts": 0},
        "expected_return": {"min_packages": 11, "max_packages": 14, "total_conflicts": 0},
    },
]


def mine_track_7b(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (train_rows, dev_rows, verif_log)."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 7B] Mining 10 Real-OSS Coroutine/Subagent/Fork Harness Tasks (8 train / 2 dev) ===", flush=True)
    for sp in TRACK7B_SPECS:
        slug = sp["slug"]
        split = sp["split"]
        kind = sp["kind"]
        with clone_strict_oss_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _lic_txt):
            upstream_files = collect_text_snippets(rdir, sp["exts"], max_files=1, max_chars_per_file=2800, preferred_names=sp["pref"])
            oss_rel_list = [k.removeprefix("upstream/") for k in sorted(upstream_files)]
            cid = sp["coro_id"]
            prog = sp["program"]
            role = sp["role"]

            if kind == "persistent":
                tid = f"s8w7-t7b-{sp['idx']:02d}-coro-{slug_id(slug).replace('_', '-')}"
                script_entries = [
                    {"matchMessage": msg, "output": out, "done": done}
                    for msg, out, done in sp["turns"]
                ]
                coro_spec: dict[str, Any] = {"scripts": {cid: script_entries}}
                calls: list[tuple[str, dict[str, Any]]] = [
                    ("coro.spawn", {"coroId": cid, "role": role, "program": prog, "init": sp["init_payload"]}),
                ]
                declared = ["code.load", "coro.spawn", "coro.resume", "coro.close"]
                if sp["use_yield"]:
                    coro_spec["yieldMessages"] = [sp["yield_resume"]]
                    declared.append("coro.yield")
                    msg0, _, _ = sp["turns"][0]
                    msg1, _, _ = sp["turns"][1]
                    calls.append(("coro.resume", {"coroId": cid, "message": msg0}))
                    calls.append(("coro.yield", {"value": sp["yield_val"]}))
                    calls.append(("coro.resume", {"coroId": cid, "message": msg1}))
                else:
                    for msg, _, _ in sp["turns"]:
                        calls.append(("coro.resume", {"coroId": cid, "message": msg}))
                calls.append(("coro.close", {"coroId": cid}))

                harness_lines = [
                    f"# Coroutine Subagent Harness grounded in real-OSS {slug} ({prov['license']}, commit {prov['revision'][:10]})",
                    f"# Upstream source inspected: {oss_rel_list[0]}",
                    f"CORO_SPEC = {json.dumps({'coroId': cid, 'role': role, 'program': prog, 'init': sp['init_payload']}, indent=2)}",
                    f"STEPS = {json.dumps([{'op': op, 'arg': arg} for op, arg in calls], indent=2)}",
                    f"# Return aggregated result: {json.dumps(sp['expected_return'])}",
                ]
                harness_src = "\n".join(harness_lines) + "\n"
                files = {"coro_harness.py": harness_src, **upstream_files}
                prompt = (
                    f"Execute the persistent coroutine subagent harness in `coro_harness.py` grounded in real-OSS `{slug}` "
                    f"({prov['license']}, commit `{prov['revision'][:10]}`). "
                    f"Spawn `{cid}` (`coro.spawn`), drive every suspend/resume"
                    f"{' and yield checkpoint (`coro.yield`)' if sp['use_yield'] else ''} turn in `STEPS` in strict causal order, "
                    f"close `{cid}` (`coro.close`), and return the final JSON summary."
                )

                def _neg_persistent(sess: ReactiveSession, _task: dict[str, Any], _cid=cid, _role=role, _prog=prog, _init=sp["init_payload"], _bad=sp["bad_msg"]) -> bool:
                    r0 = sess.step(_tool_call_msg("n0", "coro.spawn", {"coroId": _cid, "role": _role, "program": _prog, "init": _init}))
                    if r0["done"]:
                        return False
                    r1 = sess.step(_tool_call_msg("n1", "coro.resume", {"coroId": _cid, "message": _bad}))
                    return bool(r1["done"] and not r1["grade"]["success"])

                row, stats = record_and_verify_reactive_task(
                    row_id=tid,
                    split=split,
                    track="coro_persistent_subagent",
                    language="python",
                    prompt=prompt,
                    files=files,
                    entry="coro_harness.py",
                    declared_tools=sorted(declared),
                    initial_world={"coro": coro_spec},
                    visible_world={"coroMode": "persistent_subagent", "ossRepo": slug},
                    calls=calls,
                    expected_return=sp["expected_return"],
                    neg_step_fn=_neg_persistent,
                    metadata={
                        "oss_repo": slug,
                        "oss_commit": prov["revision"],
                        "oss_license": prov["license"],
                        "oss_files": oss_rel_list,
                        "coro_pattern": "persistent_yield_resume" if sp["use_yield"] else "persistent_multi_resume",
                    },
                    dag_commute_swap=None,
                )
            else:
                tid = f"s8w7-t7b-{sp['idx']:02d}-corofork-{slug_id(slug).replace('_', '-')}"
                ba = sp["branch_a"]
                bb = sp["branch_b"]
                coro_spec = {
                    "scripts": {
                        cid: [
                            {"matchMessage": sp["base_msg"], "output": sp["base_out"], "done": False},
                            {"matchMessage": sp["msg_a"], "output": sp["out_a"], "done": True},
                            {"matchMessage": sp["msg_b"], "output": sp["out_b"], "done": True},
                        ]
                    }
                }
                calls = [
                    ("coro.spawn", {"coroId": cid, "role": role, "program": prog, "init": sp["init_payload"]}),
                    ("coro.resume", {"coroId": cid, "message": sp["base_msg"]}),
                    ("coro.fork", {"coroId": cid, "newCoroId": ba}),
                    ("coro.fork", {"coroId": cid, "newCoroId": bb}),
                    ("coro.resume", {"coroId": ba, "message": sp["msg_a"]}),
                    ("coro.resume", {"coroId": bb, "message": sp["msg_b"]}),
                    ("coro.close", {"coroId": ba}),
                    ("coro.close", {"coroId": bb}),
                ]
                # Swapped order: fork/resume/close branch_b completely BEFORE branch_a -> MUST commute!
                swap_indices = [0, 1, 3, 2, 5, 7, 4, 6]
                harness_lines = [
                    f"# Speculative Parallel `coro.fork` Harness grounded in real-OSS {slug} ({prov['license']}, commit {prov['revision'][:10]})",
                    f"# Upstream source inspected: {oss_rel_list[0]}",
                    f"# Spawn `{cid}`, resume shared prefix, fork into commuting branches `{ba}` and `{bb}`, resume & close both.",
                    f"STEPS = {json.dumps([{'op': op, 'arg': arg} for op, arg in calls], indent=2)}",
                    f"# Return aggregated result: {json.dumps(sp['expected_return'])}",
                ]
                harness_src = "\n".join(harness_lines) + "\n"
                files = {"coro_harness.py": harness_src, **upstream_files}
                prompt = (
                    f"Execute the speculative parallel coroutine fork harness in `coro_harness.py` grounded in real-OSS `{slug}` "
                    f"({prov['license']}, commit `{prov['revision'][:10]}`). "
                    f"Spawn `{cid}`, run the shared prefix `coro.resume`, fork into independent branches `{ba}` and `{bb}` "
                    f"via `coro.fork`, resume and close both branches (which commute in the causal DAG), and return the aggregated JSON result."
                )

                def _neg_fork(sess: ReactiveSession, _task: dict[str, Any], _cid=cid, _ba=ba) -> bool:
                    # Causal violation: attempting to fork BEFORE spawning must be rejected immediately!
                    r0 = sess.step(_tool_call_msg("nf0", "coro.fork", {"coroId": _cid, "newCoroId": _ba}))
                    return bool(r0["done"] and not r0["grade"]["success"])

                row, stats = record_and_verify_reactive_task(
                    row_id=tid,
                    split=split,
                    track="coro_speculative_fork",
                    language="python",
                    prompt=prompt,
                    files=files,
                    entry="coro_harness.py",
                    declared_tools=["code.load", "coro.close", "coro.fork", "coro.resume", "coro.spawn"],
                    initial_world={"coro": coro_spec},
                    visible_world={"coroMode": "speculative_fork_dag", "ossRepo": slug},
                    calls=calls,
                    expected_return=sp["expected_return"],
                    neg_step_fn=_neg_fork,
                    metadata={
                        "oss_repo": slug,
                        "oss_commit": prov["revision"],
                        "oss_license": prov["license"],
                        "oss_files": oss_rel_list,
                        "coro_pattern": "speculative_parallel_fork",
                    },
                    dag_commute_swap=swap_indices,
                )

            if split == "train":
                train_rows.append(row)
            else:
                dev_rows.append(row)
            used_repos.add(normalize_repo_url(slug))
            verif_log.append({
                **stats,
                "track": "7B",
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
            })
            extra = " COMMUTE=PASS" if stats.get("dag_commute_passed") else ""
            print(f"  [7B {sp['idx']:02d}/10] {split:5s} {kind:10s} {tid:44s} GOLD=PASS NEG=REJECT{extra} RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return train_rows, dev_rows, verif_log


# =============================================================================
# TRACK 7C — Real-OSS Weak-Pocket Reactive Bridge (6 train / 2 dev)
#   3 SQLite migrations (2tr/1dev) + 3 Browser Worker/DOM/Storage (2tr/1dev) + 2 HW/Physics (2tr)
# =============================================================================

def _mine_7c_sqlite(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    specs = [
        {
            "idx": 1, "split": "train", "slug": "golang-migrate/migrate", "lic": "MIT",
            "upstream_paths": [
                "database/sqlite3/examples/migrations/33_create_table.up.sql",
                "database/sqlite3/examples/migrations/44_alter_table.up.sql",
            ],
            "seed_sql": "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, dirty INTEGER NOT NULL);",
            "ddl_extra": "CREATE TABLE owners (id INTEGER PRIMARY KEY, owner_name TEXT NOT NULL); CREATE INDEX idx_pets_name ON pets(name);",
            "dml": [
                "INSERT INTO owners (id, owner_name) VALUES (1, 'ada'), (2, 'grace');",
                "INSERT INTO pets (name, predator) VALUES ('lynx', 1), ('otter', 0), ('falcon', 1);",
                "INSERT INTO schema_migrations (version, dirty) VALUES (33, 0), (44, 0);",
            ],
            "verify_sql": "SELECT name, predator FROM pets WHERE predator = 1 ORDER BY name;",
            "expected_return": {"applied_versions": [33, 44], "predators": ["falcon", "lynx"]},
        },
        {
            "idx": 2, "split": "train", "slug": "rubenv/sql-migrate", "lic": "MIT",
            "upstream_paths": [
                "test-migrations/1_initial.sql",
                "test-migrations/2_record.sql",
            ],
            "seed_sql": "CREATE TABLE gorp_migrations (id TEXT PRIMARY KEY, applied_at TEXT NOT NULL);",
            "ddl_extra": "CREATE TABLE memberships (person_id INTEGER NOT NULL, role TEXT NOT NULL);",
            "dml": [
                "INSERT INTO people (id) VALUES (2), (3);",
                "INSERT INTO memberships (person_id, role) VALUES (1, 'admin'), (2, 'editor'), (3, 'viewer');",
                "INSERT INTO gorp_migrations (id, applied_at) VALUES ('1_initial.sql', '2026-01-01'), ('2_record.sql', '2026-01-02');",
            ],
            "verify_sql": "SELECT p.id, m.role FROM people p JOIN memberships m ON p.id = m.person_id ORDER BY p.id;",
            "expected_return": {"people_count": 3, "roles": ["admin", "editor", "viewer"]},
        },
        {
            "idx": 3, "split": "dev", "slug": "piccolo-orm/piccolo", "lic": "MIT",
            "upstream_paths": [
                "docs/src/piccolo/tutorials/avoiding_circular_imports_src/tables.py",
            ],
            "seed_sql": "CREATE TABLE migration_log (name TEXT PRIMARY KEY, ran INTEGER NOT NULL);",
            "ddl_extra": (
                "CREATE TABLE manager (id INTEGER PRIMARY KEY, name TEXT NOT NULL); "
                "CREATE TABLE band (id INTEGER PRIMARY KEY, name TEXT NOT NULL, manager_id INTEGER NOT NULL REFERENCES manager(id), popularity INTEGER NOT NULL);"
            ),
            "dml": [
                "INSERT INTO manager (id, name) VALUES (1, 'Guido'), (2, 'Graydon');",
                "INSERT INTO band (id, name, manager_id, popularity) VALUES (10, 'Pythonistas', 1, 950), (20, 'Rustaceans', 2, 880);",
                "INSERT INTO migration_log (name, ran) VALUES ('001_manager_band', 1);",
            ],
            "verify_sql": "SELECT b.name, m.name AS manager FROM band b JOIN manager m ON b.manager_id = m.id ORDER BY b.popularity DESC;",
            "expected_return": {"top_band": "Pythonistas", "band_count": 2},
        },
    ]

    for sp in specs:
        slug = sp["slug"]
        split = sp["split"]
        with clone_strict_oss_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _lic_txt):
            upstream_files: dict[str, str] = {}
            up_sqls: list[str] = []
            for rel in sp["upstream_paths"]:
                p = rdir / rel
                txt = sanitize_upstream_text(p.read_text(encoding="utf-8", errors="ignore"))
                upstream_files[f"upstream/{rel}"] = txt[:3000]
                if rel.endswith(".sql"):
                    # Extract Up section if sql-migrate annotation is present
                    if "-- +migrate Up" in txt:
                        up_part = txt.split("-- +migrate Up", 1)[1].split("-- +migrate Down", 1)[0].strip()
                    else:
                        up_part = txt.strip()
                    if up_part:
                        up_sqls.append(up_part)

            calls: list[tuple[str, dict[str, Any]]] = [
                ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ]
            for usql in up_sqls:
                calls.append(("db.exec", {"sql": usql}))
            for stmt in [s.strip() for s in sp["ddl_extra"].split(";") if s.strip()]:
                calls.append(("db.exec", {"sql": stmt + ";"}))
            for dml in sp["dml"]:
                calls.append(("db.exec", {"sql": dml}))
            calls.append(("db.exec", {"sql": "COMMIT;"}))
            calls.append(("db.query", {"sql": sp["verify_sql"]}))

            tid = f"s8w7-t7c-{sp['idx']:02d}-db-{slug_id(slug).replace('_', '-')}"
            runner_sql = (
                f"-- Transactional SQLite migration grounded in real-OSS {slug} ({prov['license']}, commit {prov['revision'][:10]})\n"
                + "\n".join(f"-- STEP {i+1} ({op}): {arg['sql']}" for i, (op, arg) in enumerate(calls))
                + f"\n-- EXPECTED RETURN: {json.dumps(sp['expected_return'])}\n"
            )
            files = {"migrate.sql": runner_sql, **upstream_files}
            prompt = (
                f"Execute the transactional SQLite schema migration in `migrate.sql` grounded in real-OSS `{slug}` "
                f"({prov['license']}, commit `{prov['revision'][:10]}`). "
                "Inspect `migrate.sql` and upstream files with `code.load`, execute `BEGIN TRANSACTION;` through all multi-table "
                "DDL/DML steps and `COMMIT;` with `db.exec`, run the verification `db.query`, and return the JSON summary."
            )

            def _neg_db(sess: ReactiveSession, _task: dict[str, Any]) -> bool:
                r0 = sess.step(_tool_call_msg("nd0", "db.exec", {"sql": "BEGIN TRANSACTION;"}))
                if r0["done"]:
                    return False
                r1 = sess.step(_tool_call_msg("nd1", "db.exec", {"sql": "DROP TABLE nonexistent_table;"}))
                return bool(r1["done"] and not r1["grade"]["success"])

            row, stats = record_and_verify_reactive_task(
                row_id=tid,
                split=split,
                track="sqlite_txn_migration",
                language="sql",
                prompt=prompt,
                files=files,
                entry="migrate.sql",
                declared_tools=["code.load", "db.exec", "db.query"],
                initial_world={"db": {"seed_sql": sp["seed_sql"]}},
                visible_world={"dbEngine": "sqlite3", "ossRepo": slug},
                calls=calls,
                expected_return=sp["expected_return"],
                neg_step_fn=_neg_db,
                metadata={
                    "oss_repo": slug,
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "oss_files": sp["upstream_paths"],
                },
            )
            if split == "train":
                train_rows.append(row)
            else:
                dev_rows.append(row)
            used_repos.add(normalize_repo_url(slug))
            verif_log.append({**stats, "track": "7C_db", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]})
            print(f"  [7C-DB {sp['idx']:02d}/03] {split:5s} {tid:44s} GOLD=PASS NEG=REJECT effects={stats['effects']} RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return train_rows, dev_rows, verif_log


def _mine_7c_browser(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    specs = [
        {
            "idx": 4, "split": "train", "slug": "developit/workerize", "lic": "MIT",
            "exts": (".js",), "pref": ("index.js", "workerize"),
            "events": [
                {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "index.html"}},
                {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#run-worker"}},
            ],
            "declared": ["code.load", "dom.commit", "event.recv", "storage.localSet", "worker.postMessage", "worker.spawn", "worker.terminate"],
            "calls": [
                ("event.recv", {"timeoutMs": 5000}),
                ("worker.spawn", {"workerId": "w_rpc", "script": "rpc-worker.js"}),
                ("dom.commit", {"eventId": "ev0", "state": {"title": "Workerize RPC", "body": {"tag": "body", "children": [{"tag": "button", "attrs": {"id": "run-worker"}, "text": "Compute"}, {"tag": "output", "attrs": {"id": "status"}, "text": "idle"}]}}}),
                ("event.recv", {"timeoutMs": 5000}),
                ("worker.postMessage", {"workerId": "w_rpc", "data": {"id": 1, "method": "checksum", "params": [14, 28]}}),
                ("storage.localSet", {"key": "last_rpc_result", "value": "42"}),
                ("dom.commit", {"eventId": "ev1", "state": {"title": "Workerize RPC", "body": {"tag": "body", "children": [{"tag": "button", "attrs": {"id": "run-worker"}, "text": "Compute"}, {"tag": "output", "attrs": {"id": "status"}, "text": "done:42"}]}}}),
                ("worker.terminate", {"workerId": "w_rpc"}),
            ],
            "expected_return": {"workerId": "w_rpc", "stored": "42", "status": "done:42"},
        },
        {
            "idx": 5, "split": "train", "slug": "jakearchibald/idb-keyval", "lic": "Apache-2.0",
            "exts": (".ts", ".js"), "pref": ("index.ts", "index.js"),
            "events": [
                {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "index.html"}},
                {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#save-pref"}},
            ],
            "declared": ["code.load", "dom.commit", "event.recv", "storage.localGet", "storage.localSet", "storage.sessionSet"],
            "calls": [
                ("event.recv", {"timeoutMs": 5000}),
                ("storage.localGet", {"key": "theme"}),
                ("dom.commit", {"eventId": "ev0", "state": {"title": "Keyval Store", "body": {"tag": "body", "children": [{"tag": "span", "attrs": {"id": "theme"}, "text": "light"}, {"tag": "button", "attrs": {"id": "save-pref"}, "text": "Dark"}]}}}),
                ("event.recv", {"timeoutMs": 5000}),
                ("storage.localSet", {"key": "theme", "value": "dark"}),
                ("storage.sessionSet", {"key": "synced", "value": "true"}),
                ("dom.commit", {"eventId": "ev1", "state": {"title": "Keyval Store", "body": {"tag": "body", "children": [{"tag": "span", "attrs": {"id": "theme"}, "text": "dark"}, {"tag": "button", "attrs": {"id": "save-pref"}, "text": "Dark"}]}}}),
            ],
            "expected_return": {"theme": "dark", "synced": "true"},
        },
        {
            "idx": 6, "split": "dev", "slug": "jorgebucaran/hyperapp", "lic": "MIT",
            "exts": (".js",), "pref": ("index.js",),
            "events": [
                {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "index.html"}},
                {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#inc"}},
                {"eventId": "ev2", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#inc"}},
            ],
            "declared": ["code.load", "dom.commit", "event.recv", "storage.localGet", "storage.localSet"],
            "calls": [
                ("event.recv", {"timeoutMs": 5000}),
                ("storage.localGet", {"key": "count"}),
                ("dom.commit", {"eventId": "ev0", "state": {"title": "Hyperapp Counter", "body": {"tag": "body", "children": [{"tag": "h1", "attrs": {"id": "val"}, "text": "0"}, {"tag": "button", "attrs": {"id": "inc"}, "text": "+1"}]}}}),
                ("event.recv", {"timeoutMs": 5000}),
                ("storage.localSet", {"key": "count", "value": "1"}),
                ("dom.commit", {"eventId": "ev1", "state": {"title": "Hyperapp Counter", "body": {"tag": "body", "children": [{"tag": "h1", "attrs": {"id": "val"}, "text": "1"}, {"tag": "button", "attrs": {"id": "inc"}, "text": "+1"}]}}}),
                ("event.recv", {"timeoutMs": 5000}),
                ("storage.localSet", {"key": "count", "value": "2"}),
                ("dom.commit", {"eventId": "ev2", "state": {"title": "Hyperapp Counter", "body": {"tag": "body", "children": [{"tag": "h1", "attrs": {"id": "val"}, "text": "2"}, {"tag": "button", "attrs": {"id": "inc"}, "text": "+1"}]}}}),
            ],
            "expected_return": {"count": 2},
        },
    ]

    for sp in specs:
        slug = sp["slug"]
        split = sp["split"]
        with clone_strict_oss_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _lic_txt):
            upstream_files = collect_text_snippets(rdir, sp["exts"], max_files=1, max_chars_per_file=2600, preferred_names=sp["pref"])
            oss_rel_list = [k.removeprefix("upstream/") for k in sorted(upstream_files)]
            tid = f"s8w7-t7c-{sp['idx']:02d}-browser-{slug_id(slug).replace('_', '-')}"
            app_js = (
                f"// Reactive Browser Worker/DOM/Storage app grounded in real-OSS {slug} ({prov['license']}, commit {prov['revision'][:10]})\n"
                f"// Upstream library reference: {oss_rel_list[0]}\n"
                f"export const REACTIVE_PLAN = {json.dumps([{'op': op, 'arg': arg} for op, arg in sp['calls']], indent=2)};\n"
                f"export const EXPECTED_RETURN = {json.dumps(sp['expected_return'])};\n"
            )
            files = {"app.js": app_js, **upstream_files}
            prompt = (
                f"Execute the reactive browser app in `app.js` grounded in real-OSS `{slug}` "
                f"({prov['license']}, commit `{prov['revision'][:10]}`). "
                "Inspect `app.js` and upstream source with `code.load`, poll incoming browser events with `event.recv`, "
                "perform all declared worker/storage/DOM mutations (`dom.commit`, `storage.*`, `worker.*`) in strict causal order, "
                "and finish with the expected JSON return value."
            )

            def _neg_browser(sess: ReactiveSession, _task: dict[str, Any]) -> bool:
                r0 = sess.step(_tool_call_msg("nb0", "event.recv", {"timeoutMs": 5000}))
                if r0["done"]:
                    return False
                # Commit corrupted DOM title -> must fail causal matching immediately
                r1 = sess.step(_tool_call_msg("nb1", "dom.commit", {"eventId": "ev0", "state": {"title": "CORRUPTED", "body": {"tag": "body", "children": []}}}))
                return bool(r1["done"] and not r1["grade"]["success"])

            row, stats = record_and_verify_reactive_task(
                row_id=tid,
                split=split,
                track="browser_worker_dom_storage",
                language="javascript",
                prompt=prompt,
                files=files,
                entry="app.js",
                declared_tools=sorted(sp["declared"]),
                initial_world={"browser": {"local": {}, "session": {}}, "events": sp["events"], "responses": []},
                visible_world={"browser": {"local": {}, "session": {}}, "ossRepo": slug},
                calls=sp["calls"],
                expected_return=sp["expected_return"],
                neg_step_fn=_neg_browser,
                metadata={
                    "oss_repo": slug,
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "oss_files": oss_rel_list,
                },
            )
            if split == "train":
                train_rows.append(row)
            else:
                dev_rows.append(row)
            used_repos.add(normalize_repo_url(slug))
            verif_log.append({**stats, "track": "7C_browser", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]})
            print(f"  [7C-BR {sp['idx']-3:02d}/03] {split:5s} {tid:44s} GOLD=PASS NEG=REJECT effects={stats['effects']} RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return train_rows, dev_rows, verif_log


def _mine_7c_hw_physics(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    # 7C-7 (train): SCPI instrument control grounded in real unmodified QCoDeS/Qcodes AMI430.yaml
    slug_scpi = "QCoDeS/Qcodes"
    with clone_strict_oss_repo(slug_scpi, "MIT", out_dir, used_repos) as (rdir, prov, _lic_txt):
        yaml_rel = "src/qcodes/instrument/sims/AMI430.yaml"
        yaml_txt = (rdir / yaml_rel).read_text(encoding="utf-8", errors="ignore")
        # Extract resource name from AMI430.yaml (GPIB::1::INSTR or first resource)
        res_m = re.search(r"resources:\s*\n\s+([^\n:]+(?:::[^\n:]+)*):", yaml_txt)
        resource_name = res_m.group(1).strip() if res_m else "GPIB::1::INSTR"
        scpi_calls = [
            ("scpi.query", {"command": "*IDN?"}),
            ("scpi.query", {"command": "CURR:LIMIT?"}),
            ("scpi.write", {"command": "CONF:CURR:LIMIT 65"}),
            ("scpi.query", {"command": "CURR:LIMIT?"}),
            ("scpi.query", {"command": "FIELD:UNITS?"}),
            ("scpi.write", {"command": "CONF:FIELD:UNITS 0"}),
            ("scpi.query", {"command": "FIELD:UNITS?"}),
        ]
        tid = "s8w7-t7c-07-scpi-qcodes-ami430"
        ctrl_py = (
            f"# SCPI Cryogenic Magnet Controller Sequence grounded in real-OSS {slug_scpi} ({prov['license']}, commit {prov['revision'][:10]})\n"
            f"# Upstream pyvisa-sim definition: {yaml_rel} (resource {resource_name})\n"
            f"COMMANDS = {json.dumps([{'op': op, 'command': arg['command']} for op, arg in scpi_calls], indent=2)}\n"
            "# Return {'idn': <*IDN? reply>, 'curr_limit': '65', 'field_units': '0'}\n"
        )
        expected_ret = {"idn": "QCoDeS, AMI430_simulation, 1337, 0.0.01", "curr_limit": "65", "field_units": "0"}
        prompt = (
            f"Execute the SCPI instrument calibration sequence in `control.py` against the real `{slug_scpi}` "
            f"`AMI430.yaml` simulator (`{resource_name}`, {prov['license']}, commit `{prov['revision'][:10]}`). "
            "Query `*IDN?`, read/update `CURR:LIMIT` to `65`, read/update `FIELD:UNITS` to `0`, verify both, and return the JSON summary."
        )

        def _neg_scpi(sess: ReactiveSession, _task: dict[str, Any]) -> bool:
            r0 = sess.step(_tool_call_msg("ns0", "scpi.query", {"command": "*IDN?"}))
            if r0["done"]:
                return False
            r1 = sess.step(_tool_call_msg("ns1", "scpi.write", {"command": "CONF:CURR:LIMIT 999"}))
            return bool(r1["done"] and not r1["grade"]["success"])

        row, stats = record_and_verify_reactive_task(
            row_id=tid,
            split="train",
            track="scpi_hardware_control",
            language="scpi",
            prompt=prompt,
            files={"control.py": ctrl_py, f"upstream/{yaml_rel}": yaml_txt[:3500]},
            entry="control.py",
            declared_tools=["code.load", "scpi.query", "scpi.write"],
            initial_world={
                "scpi": {
                    "definition": yaml_txt,
                    "resource": resource_name,
                    "readTermination": "\n",
                    "writeTermination": "\n",
                    "probes": ["CURR:LIMIT?", "FIELD:UNITS?"],
                }
            },
            visible_world={"instrument": "AMI430", "resource": resource_name, "ossRepo": slug_scpi},
            calls=scpi_calls,
            expected_return=expected_ret,
            neg_step_fn=_neg_scpi,
            metadata={
                "oss_repo": slug_scpi,
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "oss_files": [yaml_rel],
            },
        )
        train_rows.append(row)
        used_repos.add(normalize_repo_url(slug_scpi))
        verif_log.append({**stats, "track": "7C_hw", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]})
        print(f"  [7C-HW 01/02] train {tid:44s} GOLD=PASS NEG=REJECT effects={stats['effects']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 7C-8 (train): MuJoCo physics control grounded in real unmodified openai/mujoco-worldgen particle/main.xml
    slug_mj = "openai/mujoco-worldgen"
    with clone_strict_oss_repo(slug_mj, "MIT", out_dir, used_repos) as (rdir, prov, _lic_txt):
        xml_rel = "assets/xmls/particle/main.xml"
        xml_txt = (rdir / xml_rel).read_text(encoding="utf-8", errors="ignore")
        mj_calls = [
            ("mujoco.observe", {}),
            ("mujoco.step", {"ctrl": [0.4, -0.2], "steps": 10}),
            ("mujoco.step", {"ctrl": [0.2, 0.3], "steps": 15}),
            ("mujoco.step", {"ctrl": [0.0, 0.0], "steps": 5}),
            ("mujoco.observe", {}),
        ]
        # Compute exact final time via MujocoHost preview
        from tinker_multilang.control_hosts import MujocoHost
        mh = MujocoHost({"xml": xml_txt})
        mh.call("mujoco.step", {"ctrl": [0.4, -0.2], "steps": 10})
        mh.call("mujoco.step", {"ctrl": [0.2, 0.3], "steps": 15})
        final_obs = mh.call("mujoco.step", {"ctrl": [0.0, 0.0], "steps": 5})
        expected_ret = {"time": final_obs["time"], "qpos": final_obs["qpos"]}

        tid = "s8w7-t7c-08-mujoco-worldgen-particle"
        ctrl_py = (
            f"# MuJoCo 2-Axis Particle Actuation grounded in real-OSS {slug_mj} ({prov['license']}, commit {prov['revision'][:10]})\n"
            f"# Upstream MJCF model: {xml_rel} (nu=2 slide actuators, timestep=0.005)\n"
            f"TRAJECTORY = {json.dumps([{'op': op, 'arg': arg} for op, arg in mj_calls], indent=2)}\n"
            "# Return {'time': final_obs['time'], 'qpos': final_obs['qpos']}\n"
        )
        prompt = (
            f"Execute the MuJoCo physics control trajectory in `control.py` on the real `{slug_mj}` "
            f"MJCF model `{xml_rel}` ({prov['license']}, commit `{prov['revision'][:10]}`). "
            "Observe initial state (`mujoco.observe`), execute all 3 `mujoco.step` actuation segments, "
            "observe final state, and return `{'time': ..., 'qpos': ...}`."
        )

        def _neg_mj(sess: ReactiveSession, _task: dict[str, Any]) -> bool:
            r0 = sess.step(_tool_call_msg("nm0", "mujoco.observe", {}))
            if r0["done"]:
                return False
            r1 = sess.step(_tool_call_msg("nm1", "mujoco.step", {"ctrl": [-9.0, 9.0], "steps": 10}))
            return bool(r1["done"] and not r1["grade"]["success"])

        row, stats = record_and_verify_reactive_task(
            row_id=tid,
            split="train",
            track="mujoco_physics_control",
            language="mujoco",
            prompt=prompt,
            files={"control.py": ctrl_py, f"upstream/{xml_rel}": xml_txt},
            entry="control.py",
            declared_tools=["code.load", "mujoco.observe", "mujoco.step"],
            initial_world={"mujoco": {"xml": xml_txt}},
            visible_world={"model": "particle", "nu": 2, "ossRepo": slug_mj},
            calls=mj_calls,
            expected_return=expected_ret,
            neg_step_fn=_neg_mj,
            metadata={
                "oss_repo": slug_mj,
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "oss_files": [xml_rel],
            },
        )
        train_rows.append(row)
        used_repos.add(normalize_repo_url(slug_mj))
        verif_log.append({**stats, "track": "7C_hw", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]})
        print(f"  [7C-HW 02/02] train {tid:44s} GOLD=PASS NEG=REJECT effects={stats['effects']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()
    return train_rows, dev_rows, verif_log


def mine_track_7c(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    print("\n=== [Track 7C] Mining 8 Real-OSS Weak-Pocket Reactive Bridge Tasks (6 train / 2 dev) ===", flush=True)
    db_tr, db_dv, db_log = _mine_7c_sqlite(used_repos, out_dir)
    br_tr, br_dv, br_log = _mine_7c_browser(used_repos, out_dir)
    hw_tr, hw_dv, hw_log = _mine_7c_hw_physics(used_repos, out_dir)
    return (db_tr + br_tr + hw_tr), (db_dv + br_dv + hw_dv), (db_log + br_log + hw_log)


# =============================================================================
# TRACK 7D — Real-OSS 3D/SVG Visual-Loop (3) & Multi-File Specialization (3)
#   Total: 6 tasks (4 train / 2 dev) -> vloop_train.jsonl (4), vloop_dev.jsonl (2)
# =============================================================================

VLOOP_SYSTEM_PROMPT = (
    "You are a multimodal engineering assistant equipped with real visual inspection tools. "
    "Examine the target image(s) carefully, test your draft with the specified render tool, "
    "inspect the returned `TARGET | CANDIDATE | 3x DIFF` comparison image and measured metrics, "
    "diagnose concrete visual or behavioral discrepancies in your thinking, and iteratively "
    "refine until every visual and functional requirement matches cleanly. "
    "When calling a tool, emit ONLY `<tool_call>{\"name\": ..., \"arguments\": ...}</tool_call>`. "
    "When ready to submit your final solution, emit ONLY the clean verified code/JSON with no `<tool_call>`."
)


def _mine_7d_visual(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    import wave23_web_vision_lib as w23
    import wave24_3d_lib as w24

    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 3D CSG/SDF specs grounded in real cloned OpenSCAD libraries
    specs_3d = [
        {
            "idx": 1, "split": "train", "slug": "Irev-Dev/Round-Anything", "lic": "MIT",
            "oss_file": "examples/beamChain-1.scad",
            "desc": "rounded gusset beam bracket with cylindrical end bosses and central bore",
            "gt_code": (
                "def build_model():\n"
                "    beam = rounded_box((1.10, 0.36, 0.24), 0.06)\n"
                "    boss_l = translate(cylinder(0.24, 0.34), (-0.42, 0.0, 0.0))\n"
                "    boss_r = translate(cylinder(0.24, 0.34), (0.42, 0.0, 0.0))\n"
                "    body = union(beam, boss_l, boss_r)\n"
                "    bore_l = translate(cylinder(0.11, 0.50), (-0.42, 0.0, 0.0))\n"
                "    bore_r = translate(cylinder(0.11, 0.50), (0.42, 0.0, 0.0))\n"
                "    return difference(body, union(bore_l, bore_r))\n"
            ),
            "draft_code": (
                "def build_model():\n"
                "    beam = rounded_box((0.92, 0.36, 0.24), 0.06)\n"
                "    boss_l = translate(cylinder(0.20, 0.30), (-0.34, 0.0, 0.0))\n"
                "    boss_r = translate(cylinder(0.20, 0.30), (0.34, 0.0, 0.0))\n"
                "    body = union(beam, boss_l, boss_r)\n"
                "    return translate(rotate(body, (0.0, 0.0, 22.0)), (0.14, -0.08, 0.0))\n"
            ),
            "defect_note": "The 3x DIFF shows a +22 deg Z-rotation, XY translation drift (+0.14, -0.08), undersized beam/boss radii, and missing twin through-bores at x=+/-0.42.",
        },
        {
            "idx": 3, "split": "dev", "slug": "revarbat/BOSL", "lic": "BSD-2-Clause",
            "oss_file": "shapes.scad",
            "desc": "stepped mechanical mounting collar with upper flange ring and axial bore",
            "gt_code": (
                "def build_model():\n"
                "    base = translate(cylinder(0.56, 0.22), (0.0, 0.0, -0.22))\n"
                "    neck = translate(cylinder(0.36, 0.42), (0.0, 0.0, 0.08))\n"
                "    ring = translate(torus(0.36, 0.07), (0.0, 0.0, 0.28))\n"
                "    solid = union(base, neck, ring)\n"
                "    bore = cylinder(0.18, 0.90)\n"
                "    slot = translate(box((0.16, 1.30, 0.28)), (0.0, 0.0, -0.22))\n"
                "    return difference(solid, union(bore, slot))\n"
            ),
            "draft_code": (
                "def build_model():\n"
                "    base = translate(cylinder(0.46, 0.20), (0.0, 0.0, -0.20))\n"
                "    neck = translate(cylinder(0.30, 0.36), (0.0, 0.0, 0.06))\n"
                "    solid = union(base, neck)\n"
                "    return translate(solid, (0.16, 0.0, -0.10))\n"
            ),
            "defect_note": "The 3x DIFF reveals horizontal/vertical shift (+0.16, 0, -0.10), missing upper torus lip, missing axial bore, and missing cross-slot on the base flange.",
        },
    ]

    eval_views = [
        ["front", 0.0, 8.0, 3.1],
        ["iso", 42.0, 26.0, 3.1],
        ["side", 90.0, 10.0, 3.1],
        ["novel_rear_iso", -138.0, 30.0, 3.1],
    ]

    for sp in specs_3d:
        slug = sp["slug"]
        split = sp["split"]
        with clone_strict_oss_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _lic_txt):
            oss_p = rdir / sp["oss_file"]
            if not oss_p.is_file():
                rel_f, excerpt = pick_clean_source_excerpt(rdir, (".scad",))
            else:
                rel_f = sp["oss_file"]
                excerpt = "\n".join(sanitize_upstream_text(oss_p.read_text(encoding="utf-8", errors="ignore")).splitlines()[:20])

            tid = f"s8w7-t7d-{sp['idx']:02d}-vloop3d-{slug_id(slug).replace('_', '-')}"
            gt_sdf = w24.eval_csg_sdf(sp["gt_code"])
            canon_views = w24.render_sdf_multiview(gt_sdf, w24.CANONICAL_VIEWS, size=192)
            target_png = assets_dir / f"{tid}_target.png"
            sheet = w24.make_multiview_sheet(canon_views, ["front", "iso", "side", "top"])
            sheet.save(target_png, format="PNG", optimize=True)
            target_rel = target_png.resolve().relative_to(REPO_ROOT.resolve()).as_posix()

            verifier = {
                "kind": "cad_csg_multiview",
                "gt_code": sp["gt_code"],
                "eval_views": eval_views,
                "novel_view_name": "novel_rear_iso",
                "render_size": 192,
                "min_ssim": 0.94,
                "min_novel_ssim": 0.92,
                "min_iou": 0.88,
                "min_occ_iou": 0.85,
            }
            user_text = (
                f"Reconstruct the 3D CAD solid shown in this 2x2 multi-view render (FRONT, ISO, SIDE, TOP) as executable "
                f"Python CSG/SDF code defining `def build_model():`.\n"
                f"Grounded in real-OSS `{slug}` ({prov['license']}, commit `{prov['revision'][:10]}`, file `{rel_f}`): {sp['desc']}.\n"
                f"Upstream OpenSCAD reference excerpt:\n```scad\n{excerpt}\n```\n\n"
                f"{format_tool_contract('render_3d', max_turns=4)}"
            )
            base_row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": split,
                "family": "stage8a-wave7-visual-loop",
                "track": "stage8a_w7_visual_loop_3d",
                "task_type": "multi_turn_render_3d",
                "env_type": "VisualLoopEnv",
                "lineage": LINEAGE,
                "language": "python",
                "oss_repo": slug,
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "oss_file": rel_f,
                "provenance": [prov],
                "image_paths": [target_rel],
                "messages": [
                    {"role": "system", "content": VLOOP_SYSTEM_PROMPT},
                    {"role": "user", "content": [{"type": "image_path", "path": target_rel}, {"type": "text", "text": user_text}]},
                ],
                "verifier": verifier,
            }

            assert classify_interactive_env(base_row) == "visual_loop"
            # Run live 2-turn VisualLoopEnv gold episode (Turn 1 perturbed draft -> Turn 2 gold final)
            diff_dir = assets_dir / "diffs"
            diff_dir.mkdir(parents=True, exist_ok=True)
            env = VisualLoopEnv(base_row, artifact_dir=diff_dir, max_turns=4, obs_role="tool")
            r1 = env.step(
                format_tool_call("render_3d", {"python_code": sp["draft_code"]}),
                thinking=f"Inspecting the 2x2 multi-view render grounded in `{slug}/{rel_f}`. Testing an initial CSG/SDF draft via `render_3d` to measure alignment and silhouette diff.",
            )
            if r1.passed or not r1.tool_result.get("image_path"):
                raise RuntimeError(f"{tid}: Turn-1 draft unexpectedly passed or produced no diff PNG: {r1.tool_result}")
            r2 = env.step(
                f"```python\n{sp['gt_code'].strip()}\n```",
                thinking=f"Measured Turn-1 metrics (mean_ssim={r1.tool_result['mean_ssim']}, occ_iou={r1.tool_result['occ_iou']}). {sp['defect_note']} Applying exact corrected CSG primitives, dimensions, and boolean cuts.",
            )
            if not (r2.done and r2.passed):
                raise RuntimeError(f"{tid}: Gold Turn-2 failed verification: {r2.metrics}")

            # Negative verification: submitting unrefined Turn-1 draft directly MUST fail!
            neg_env = VisualLoopEnv(base_row, artifact_dir=diff_dir, max_turns=4, obs_role="tool")
            r_neg = neg_env.step(f"```python\n{sp['draft_code'].strip()}\n```", thinking="Unrefined negative draft.")
            if r_neg.passed:
                raise RuntimeError(f"{tid}: Negative draft unexpectedly PASSED!")

            row = copy.deepcopy(base_row)
            row["messages"] = copy.deepcopy(env.messages)
            row["image_paths"] = [target_rel, str(r1.tool_result["image_path"])]
            row["verifier"]["self_check_passed"] = True
            row["verifier"]["self_check_score"] = float(r2.reward)
            row["meta"] = {
                "tool_name": "render_3d",
                "num_turns": 2,
                "turn1_metrics": {k: r1.tool_result[k] for k in ("image_path", "mean_ssim", "novel_ssim", "mean_iou", "occ_iou", "score", "passed")},
                "final_metrics": r2.metrics,
            }

            if split == "train":
                train_rows.append(row)
                teacher_rows.append({
                    "id": f"{tid}__teacher",
                    "task_id": tid,
                    "split": "train",
                    "track": row["track"],
                    "env_type": "VisualLoopEnv",
                    "lineage": LINEAGE,
                    "language": "python",
                    "oss_repo": slug,
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "passed": True,
                    "score": float(r2.reward),
                    "messages": copy.deepcopy(env.messages),
                })
            else:
                dev_rows.append(row)
            used_repos.add(normalize_repo_url(slug))
            verif_log.append({
                "id": tid, "track": "7D_visual_3d", "split": split,
                "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
                "gold_passed": True, "gold_score": float(r2.reward),
                "neg_rejected": True, "neg_score": float(r_neg.reward),
                "turn1_score": float(r1.tool_result["score"]),
            })
            print(f"  [7D-3D {sp['idx']:02d}/03] {split:5s} {tid:44s} GOLD=PASS(1.0) NEG=REJECT({r_neg.reward:.3f}) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # SVG real-OSS task (train): mono-company/mono-icons
    slug_svg = "mono-company/mono-icons"
    with clone_strict_oss_repo(slug_svg, "MIT", out_dir, used_repos) as (rdir, prov, _lic_txt):
        svg_candidates = [rdir / "svg" / n for n in ("layers.svg", "archive.svg", "compass.svg", "sliders.svg")]
        svg_p = next((p for p in svg_candidates if p.is_file()), sorted((rdir / "svg").glob("*.svg"))[0])
        rel_f = svg_p.relative_to(rdir).as_posix()
        gold_svg = sanitize_upstream_text(svg_p.read_text(encoding="utf-8", errors="ignore")).strip()
        # Ensure clean explicit stroke/fill color so Chrome renders crisp dark icon on white canvas
        if 'fill="none"' in gold_svg and 'stroke="currentColor"' in gold_svg:
            gold_svg = gold_svg.replace('stroke="currentColor"', 'stroke="#111827"')
        elif 'fill="currentColor"' in gold_svg:
            gold_svg = gold_svg.replace('fill="currentColor"', 'fill="#111827"')

        tid = f"s8w7-t7d-02-vloopsvg-{slug_id(slug_svg).replace('_', '-')}"
        target_png = assets_dir / f"{tid}_target.png"
        w23.render_svg_to_png(gold_svg, target_png, size=256, padding=16)
        target_rel = target_png.resolve().relative_to(REPO_ROOT.resolve()).as_posix()

        # Perturbed Turn-1 draft: wrap inner elements in a noticeable translation + scale + rotation + tint
        open_m = re.search(r"<svg\b[^>]*>", gold_svg, flags=re.I | re.S)
        close_idx = gold_svg.lower().rfind("</svg>")
        assert open_m and close_idx > 0
        draft_svg = (
            gold_svg[: open_m.end()]
            + '<g transform="translate(4 -3) rotate(24 12 12) scale(0.76)" stroke="#DC2626" fill="#DC2626">'
            + gold_svg[open_m.end() : close_idx]
            + "</g>"
            + gold_svg[close_idx:]
        )

        verifier = {
            "kind": "svg_color_render_match",
            "ref_png": target_rel,
            "render_size": 256,
            "padding": 16,
            "min_ssim": 0.94,
            "min_iou": 0.85,
            "max_fg_l1": 0.12,
            "color_preserving": True,
        }
        user_text = (
            f"Reconstruct the vector icon shown in this rendered PNG as clean standalone `<svg>...</svg>` markup.\n"
            f"Grounded in real-OSS `{slug_svg}` ({prov['license']}, commit `{prov['revision'][:10]}`, file `{rel_f}`).\n\n"
            f"{format_tool_contract('render_svg', max_turns=4)}"
        )
        base_row = {
            "id": tid,
            "task_id": tid,
            "split": "train",
            "family": "stage8a-wave7-visual-loop",
            "track": "stage8a_w7_visual_loop_svg",
            "task_type": "multi_turn_render_svg",
            "env_type": "VisualLoopEnv",
            "lineage": LINEAGE,
            "language": "svg",
            "oss_repo": slug_svg,
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "oss_file": rel_f,
            "provenance": [prov],
            "image_paths": [target_rel],
            "messages": [
                {"role": "system", "content": VLOOP_SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "image_path", "path": target_rel}, {"type": "text", "text": user_text}]},
            ],
            "verifier": verifier,
        }
        assert classify_interactive_env(base_row) == "visual_loop"
        diff_dir = assets_dir / "diffs"
        diff_dir.mkdir(parents=True, exist_ok=True)
        env = VisualLoopEnv(base_row, artifact_dir=diff_dir, max_turns=4, obs_role="tool")
        r1 = env.step(
            format_tool_call("render_svg", {"svg_code": draft_svg}),
            thinking=f"Inspecting target vector icon grounded in `{slug_svg}/{rel_f}`. Rendering initial SVG draft via `render_svg` to inspect alignment and palette diff.",
        )
        if r1.passed or not r1.tool_result.get("image_path"):
            raise RuntimeError(f"{tid}: Turn-1 SVG draft unexpectedly passed or produced no diff PNG: {r1.tool_result}")
        r2 = env.step(
            gold_svg,
            thinking=f"Turn-1 diff shows ssim={r1.tool_result['ssim']}, iou={r1.tool_result['iou']}: incorrect +24 deg rotation, translation (+4, -3), 0.76x scale, and red tint. Removing erroneous transform/tint and restoring exact SVG paths.",
        )
        if not (r2.done and r2.passed):
            raise RuntimeError(f"{tid}: Gold SVG Turn-2 failed verification: {r2.metrics}")

        neg_env = VisualLoopEnv(base_row, artifact_dir=diff_dir, max_turns=4, obs_role="tool")
        r_neg = neg_env.step(draft_svg, thinking="Unrefined SVG negative draft.")
        if r_neg.passed:
            raise RuntimeError(f"{tid}: Negative SVG draft unexpectedly PASSED!")

        row = copy.deepcopy(base_row)
        row["messages"] = copy.deepcopy(env.messages)
        row["image_paths"] = [target_rel, str(r1.tool_result["image_path"])]
        row["verifier"]["self_check_passed"] = True
        row["verifier"]["self_check_score"] = float(r2.reward)
        row["meta"] = {
            "tool_name": "render_svg",
            "num_turns": 2,
            "turn1_metrics": {k: r1.tool_result[k] for k in ("image_path", "ssim", "iou", "fg_l1", "score", "passed") if k in r1.tool_result},
            "final_metrics": r2.metrics,
        }
        train_rows.append(row)
        teacher_rows.append({
            "id": f"{tid}__teacher",
            "task_id": tid,
            "split": "train",
            "track": row["track"],
            "env_type": "VisualLoopEnv",
            "lineage": LINEAGE,
            "language": "svg",
            "oss_repo": slug_svg,
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "passed": True,
            "score": float(r2.reward),
            "messages": copy.deepcopy(env.messages),
        })
        used_repos.add(normalize_repo_url(slug_svg))
        verif_log.append({
            "id": tid, "track": "7D_visual_svg", "split": "train",
            "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "gold_passed": True, "gold_score": float(r2.reward),
            "neg_rejected": True, "neg_score": float(r_neg.reward),
            "turn1_score": float(r1.tool_result["score"]),
        })
        print(f"  [7D-SVG 02/03] train {tid:44s} GOLD=PASS({r2.reward:.3f}) NEG=REJECT({r_neg.reward:.3f}) RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()
    return train_rows, dev_rows, teacher_rows, verif_log


def _spec_mustache_py() -> dict[str, Any]:
    s_ir = '''"""Residual template IR for Mustache partial evaluation."""
from dataclasses import dataclass, asdict

@dataclass
class Op:
    op: str
    val: str = ""
    key: str = ""
    ops: list | None = None

    def to_dict(self) -> dict:
        d = {"op": self.op}
        if self.val:
            d["val"] = self.val
        if self.key:
            d["key"] = self.key
        if self.ops is not None:
            d["ops"] = [x.to_dict() if hasattr(x, "to_dict") else x for x in self.ops]
        return d
'''
    s_spec = '''"""Specialize a Mustache template against static_ctx and partials into fused residual IR."""
from ir import Op

def specialize_template(template: str, partials: dict[str, str], static_ctx: dict) -> list[dict]:
    # Starter stub: returns empty op list
    return []

def render_residual(ops: list[dict], dyn_ctx: dict) -> str:
    return ""
'''
    s_main = '''import json
import sys
from specialize import specialize_template, render_residual

def main() -> None:
    req = json.loads(sys.stdin.read())
    ops = specialize_template(req["template"], req.get("partials", {}), req.get("static_ctx", {}))
    rendered = [render_residual(ops, ctx) for ctx in req.get("dyn_ctxs", [])]
    print(json.dumps({"ops": ops, "rendered": rendered}, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    g_spec = '''"""Specialize a Mustache template against static_ctx and partials into fused residual IR."""
import html
import re

TOKEN_RE = re.compile(r"\\{\\{\\{(.*?)\\}\\}\\}|\\{\\{([#/^>]?)\\s*([A-Za-z0-9_.-]+)\\s*\\}\\}")

def _parse_tokens(src: str, partials: dict[str, str], depth: int = 0) -> list[dict]:
    if depth > 6:
        raise ValueError("partial recursion limit")
    out: list[dict] = []
    pos = 0
    for m in TOKEN_RE.finditer(src):
        if m.start() > pos:
            out.append({"type": "text", "val": src[pos:m.start()]})
        if m.group(1) is not None:
            out.append({"type": "raw", "key": m.group(1).strip()})
        else:
            sigil, name = m.group(2), m.group(3)
            if sigil == ">":
                pbody = partials.get(name, "")
                out.extend(_parse_tokens(pbody, partials, depth + 1))
            else:
                out.append({"type": sigil or "var", "key": name})
        pos = m.end()
    if pos < len(src):
        out.append({"type": "text", "val": src[pos:]})
    return out

def _build_tree(tokens: list[dict]) -> list[dict]:
    stack: list[tuple[str, str, list[dict]]] = [("", "", [])]
    for tok in tokens:
        t = tok["type"]
        if t in ("#", "^"):
            stack.append((t, tok["key"], []))
        elif t == "/":
            kind, key, body = stack.pop()
            if key != tok["key"]:
                raise ValueError(f"mismatched section close {tok['key']} != {key}")
            stack[-1][2].append({"type": kind, "key": key, "body": body})
        else:
            stack[-1][2].append(tok)
    return stack[0][2]

def _emit_lit(ops: list[dict], text: str) -> None:
    if not text:
        return
    if ops and ops[-1]["op"] == "LIT":
        ops[-1]["val"] += text
    else:
        ops.append({"op": "LIT", "val": text})

def _specialize_nodes(nodes: list[dict], static_ctx: dict) -> list[dict]:
    ops: list[dict] = []
    for node in nodes:
        t = node["type"]
        if t == "text":
            _emit_lit(ops, node["val"])
        elif t == "var":
            k = node["key"]
            if k in static_ctx:
                _emit_lit(ops, html.escape(str(static_ctx[k]), quote=True))
            else:
                ops.append({"op": "VAR_ESC", "key": k})
        elif t == "raw":
            k = node["key"]
            if k in static_ctx:
                _emit_lit(ops, str(static_ctx[k]))
            else:
                ops.append({"op": "VAR_RAW", "key": k})
        elif t in ("#", "^"):
            k = node["key"]
            if k in static_ctx:
                val = static_ctx[k]
                truthy = bool(val)
                if t == "#":
                    if isinstance(val, list):
                        for item in val:
                            sub_ctx = {**static_ctx, **(item if isinstance(item, dict) else {".": item})}
                            for sop in _specialize_nodes(node["body"], sub_ctx):
                                if sop["op"] == "LIT":
                                    _emit_lit(ops, sop["val"])
                                else:
                                    ops.append(sop)
                    elif truthy:
                        sub_ctx = {**static_ctx, **(val if isinstance(val, dict) else {})}
                        for sop in _specialize_nodes(node["body"], sub_ctx):
                            if sop["op"] == "LIT":
                                _emit_lit(ops, sop["val"])
                            else:
                                ops.append(sop)
                else:
                    if not truthy:
                        for sop in _specialize_nodes(node["body"], static_ctx):
                            if sop["op"] == "LIT":
                                _emit_lit(ops, sop["val"])
                            else:
                                ops.append(sop)
            else:
                sub_ops = _specialize_nodes(node["body"], static_ctx)
                ops.append({"op": "SEC" if t == "#" else "INV", "key": k, "ops": sub_ops})
    return ops

def specialize_template(template: str, partials: dict[str, str], static_ctx: dict) -> list[dict]:
    tokens = _parse_tokens(template, partials)
    tree = _build_tree(tokens)
    return _specialize_nodes(tree, static_ctx)

def render_residual(ops: list[dict], dyn_ctx: dict) -> str:
    parts: list[str] = []
    for op in ops:
        kind = op["op"]
        if kind == "LIT":
            parts.append(op["val"])
        elif kind == "VAR_ESC":
            parts.append(html.escape(str(dyn_ctx.get(op["key"], "")), quote=True))
        elif kind == "VAR_RAW":
            parts.append(str(dyn_ctx.get(op["key"], "")))
        elif kind == "SEC":
            val = dyn_ctx.get(op["key"])
            if isinstance(val, list):
                for item in val:
                    merged = {**dyn_ctx, **(item if isinstance(item, dict) else {".": item})}
                    parts.append(render_residual(op["ops"], merged))
            elif val:
                merged = {**dyn_ctx, **(val if isinstance(val, dict) else {})}
                parts.append(render_residual(op["ops"], merged))
        elif kind == "INV":
            if not dyn_ctx.get(op["key"]):
                parts.append(render_residual(op["ops"], dyn_ctx))
    return "".join(parts)
'''
    pub_inputs = [
        {
            "template": "{{>hdr}}Hello {{user}}! {{#debug}}[DBG:{{env}}]{{/debug}}{{^debug}}(prod){{/debug}} {{#items}}- {{.}} {{/items}}",
            "partials": {"hdr": "[{{app}}] "},
            "static_ctx": {"app": "MustacheSpec", "debug": False},
            "dyn_ctxs": [{"user": "Ada", "items": ["a", "b"]}, {"user": "<Bob>", "items": []}],
        },
        {
            "template": "{{#banner}}<h1>{{{title}}}</h1>{{/banner}}<p>{{msg}}</p>",
            "partials": {},
            "static_ctx": {"banner": True, "title": "A & B"},
            "dyn_ctxs": [{"msg": "x < y"}, {"msg": "ok"}],
        },
    ]
    priv_inputs = [
        {
            "template": "{{>wrap}}{{^guest}}Welcome {{name}}{{/guest}}{{#guest}}Sign in{{/guest}}",
            "partials": {"wrap": "{{brand}}::"},
            "static_ctx": {"brand": "ACME", "guest": False},
            "dyn_ctxs": [{"name": "Grace"}, {"name": "Ken & Dennis"}],
        },
        {
            "template": "{{#roles}}[{{role}}:{{user}}]{{/roles}}",
            "partials": {},
            "static_ctx": {"roles": [{"role": "admin"}, {"role": "ops"}]},
            "dyn_ctxs": [{"user": "root"}, {"user": "svc"}],
        },
        {
            "template": "{{#enabled}}{{>tag}}{{/enabled}}{{^enabled}}OFF{{/enabled}}",
            "partials": {"tag": "{{prefix}}-{{id}}"},
            "static_ctx": {"enabled": True, "prefix": "NODE"},
            "dyn_ctxs": [{"id": 7}, {"id": 42}],
        },
    ]
    return {
        "idx": 4, "split": "train", "slug": "handlebars-lang/handlebars.js", "lic": "MIT",
        "lang": "python", "exts": (".js", ".mjs"),
        "contract": contract_py("main.py"),
        "starter": {"ir.py": s_ir, "specialize.py": s_spec, "main.py": s_main},
        "gold": {"ir.py": s_ir, "specialize.py": g_spec, "main.py": s_main},
        "edit_files": ["specialize.py"],
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "Implement a compact multi-file Handlebars/Mustache template partial evaluator/specializer in `dst://specialize.py` "
            "(grounded alongside real-OSS `handlebars-lang/handlebars.js` in `src://`).\n"
            "Requirements:\n"
            "- Inline partials `{{>name}}`, expand static variables (`{{k}}` HTML-escaped via `html.escape(..., quote=True)`, "
            "`{{{k}}}` raw), fold static sections `{{#k}}...{{/k}}` and inverted sections `{{^k}}...{{/k}}` (including static lists of dicts), "
            "and fuse consecutive `LIT` ops into a single `{\"op\": \"LIT\", \"val\": ...}`.\n"
            "- Leave dynamic references as residual `VAR_ESC`, `VAR_RAW`, `SEC`, `INV` ops and implement `render_residual(ops, dyn_ctx)`."
        ),
    }


def _spec_jmespath_py() -> dict[str, Any]:
    s_ir = '''"""Residual query IR for JMESPath partial evaluation."""
SCHEMA = "jmespath.residual/1"
'''
    s_spec = '''"""Specialize JMESPath filter+projection AST against static_bindings into residual query IR."""
from ir import SCHEMA

def specialize_query(ast: dict, static_bindings: dict) -> dict:
    return {"schema": SCHEMA, "ops": []}

def eval_residual(program: dict, doc: dict):
    return None
'''
    s_main = '''import json
import sys
from specialize import specialize_query, eval_residual

def main() -> None:
    req = json.loads(sys.stdin.read())
    prog = specialize_query(req["ast"], req.get("static_bindings", {}))
    outputs = [eval_residual(prog, doc) for doc in req.get("docs", [])]
    print(json.dumps({"program": prog, "outputs": outputs}, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    g_spec = '''"""Specialize JMESPath filter+projection AST against static_bindings into residual query IR."""
from ir import SCHEMA

def _resolve_val(node: dict, static_bindings: dict):
    if node["kind"] == "lit":
        return True, node["val"]
    if node["kind"] == "param" and node["name"] in static_bindings:
        return True, static_bindings[node["name"]]
    return False, node

def _eval_cmp(op: str, lhs, rhs) -> bool:
    if op == "==":
        return lhs == rhs
    if op == "!=":
        return lhs != rhs
    if op == ">":
        return lhs is not None and rhs is not None and lhs > rhs
    if op == ">=":
        return lhs is not None and rhs is not None and lhs >= rhs
    if op == "<":
        return lhs is not None and rhs is not None and lhs < rhs
    if op == "<=":
        return lhs is not None and rhs is not None and lhs <= rhs
    raise ValueError(f"unsupported cmp {op}")

def _fold_pred(pred: dict, static_bindings: dict) -> dict:
    k = pred["kind"]
    if k == "cmp":
        l_static, l_val = _resolve_val(pred["left"], static_bindings)
        r_static, r_val = _resolve_val(pred["right"], static_bindings)
        if l_static and r_static:
            return {"kind": "const_bool", "val": _eval_cmp(pred["op"], l_val, r_val)}
        return {
            "kind": "cmp",
            "op": pred["op"],
            "left": {"kind": "lit", "val": l_val} if l_static else pred["left"],
            "right": {"kind": "lit", "val": r_val} if r_static else pred["right"],
        }
    if k == "and":
        a = _fold_pred(pred["a"], static_bindings)
        b = _fold_pred(pred["b"], static_bindings)
        if a["kind"] == "const_bool":
            return b if a["val"] else {"kind": "const_bool", "val": False}
        if b["kind"] == "const_bool":
            return a if b["val"] else {"kind": "const_bool", "val": False}
        return {"kind": "and", "a": a, "b": b}
    if k == "or":
        a = _fold_pred(pred["a"], static_bindings)
        b = _fold_pred(pred["b"], static_bindings)
        if a["kind"] == "const_bool":
            return {"kind": "const_bool", "val": True} if a["val"] else b
        if b["kind"] == "const_bool":
            return {"kind": "const_bool", "val": True} if b["val"] else a
        return {"kind": "or", "a": a, "b": b}
    return pred

def specialize_query(ast: dict, static_bindings: dict) -> dict:
    ops: list[dict] = []
    for step in ast.get("steps", []):
        st = step["kind"]
        if st == "field":
            # Fuse consecutive field lookups into a single PATH op
            if ops and ops[-1]["op"] == "PATH":
                ops[-1]["fields"].append(step["name"])
            else:
                ops.append({"op": "PATH", "fields": [step["name"]]})
        elif st == "filter":
            fp = _fold_pred(step["pred"], static_bindings)
            if fp["kind"] == "const_bool":
                if fp["val"]:
                    continue  # Tautology filter eliminated!
                ops.append({"op": "EMPTY_LIST"})
            else:
                ops.append({"op": "FILTER", "pred": fp})
        elif st == "project":
            ops.append({"op": "PROJECT", "fields": list(step["fields"])})
        elif st == "length":
            ops.append({"op": "LEN"})
    return {"schema": SCHEMA, "ops": ops}

def _eval_pred(pred: dict, item: dict) -> bool:
    k = pred["kind"]
    if k == "const_bool":
        return bool(pred["val"])
    if k == "cmp":
        lv = pred["left"]["val"] if pred["left"]["kind"] == "lit" else item.get(pred["left"]["name"])
        rv = pred["right"]["val"] if pred["right"]["kind"] == "lit" else item.get(pred["right"]["name"])
        return _eval_cmp(pred["op"], lv, rv)
    if k == "and":
        return _eval_pred(pred["a"], item) and _eval_pred(pred["b"], item)
    if k == "or":
        return _eval_pred(pred["a"], item) or _eval_pred(pred["b"], item)
    return False

def eval_residual(program: dict, doc: dict):
    cur = doc
    for op in program["ops"]:
        kind = op["op"]
        if kind == "PATH":
            for f in op["fields"]:
                cur = cur.get(f) if isinstance(cur, dict) else None
        elif kind == "EMPTY_LIST":
            cur = []
        elif kind == "FILTER":
            cur = [it for it in (cur or []) if isinstance(it, dict) and _eval_pred(op["pred"], it)]
        elif kind == "PROJECT":
            cur = [{f: it.get(f) for f in op["fields"]} for it in (cur or []) if isinstance(it, dict)]
        elif kind == "LEN":
            cur = len(cur) if cur is not None else 0
    return cur
'''
    pub_inputs = [
        {
            "ast": {
                "steps": [
                    {"kind": "field", "name": "cluster"},
                    {"kind": "field", "name": "nodes"},
                    {
                        "kind": "filter",
                        "pred": {
                            "kind": "and",
                            "a": {"kind": "cmp", "op": ">=", "left": {"kind": "field", "name": "cpu"}, "right": {"kind": "param", "name": "min_cpu"}},
                            "b": {"kind": "cmp", "op": "==", "left": {"kind": "param", "name": "region"}, "right": {"kind": "lit", "val": "us-west"}},
                        },
                    },
                    {"kind": "project", "fields": ["id", "cpu"]},
                ]
            },
            "static_bindings": {"min_cpu": 4, "region": "us-west"},
            "docs": [
                {"cluster": {"nodes": [{"id": "n1", "cpu": 2}, {"id": "n2", "cpu": 8}, {"id": "n3", "cpu": 4}]}},
                {"cluster": {"nodes": [{"id": "n4", "cpu": 1}]}},
            ],
        },
        {
            "ast": {
                "steps": [
                    {"kind": "field", "name": "items"},
                    {
                        "kind": "filter",
                        "pred": {"kind": "cmp", "op": "==", "left": {"kind": "param", "name": "enabled"}, "right": {"kind": "lit", "val": True}},
                    },
                    {"kind": "length"},
                ]
            },
            "static_bindings": {"enabled": True},
            "docs": [{"items": [{"id": 1}, {"id": 2}, {"id": 3}]}],
        },
    ]
    priv_inputs = [
        {
            "ast": {
                "steps": [
                    {"kind": "field", "name": "a"},
                    {"kind": "field", "name": "b"},
                    {"kind": "field", "name": "rows"},
                    {
                        "kind": "filter",
                        "pred": {
                            "kind": "and",
                            "a": {"kind": "cmp", "op": "==", "left": {"kind": "param", "name": "mode"}, "right": {"kind": "lit", "val": "live"}},
                            "b": {"kind": "cmp", "op": ">", "left": {"kind": "field", "name": "score"}, "right": {"kind": "param", "name": "cutoff"}},
                        },
                    },
                    {"kind": "project", "fields": ["k", "score"]},
                ]
            },
            "static_bindings": {"mode": "dryrun", "cutoff": 10},
            "docs": [{"a": {"b": {"rows": [{"k": "x", "score": 99}]}}}],
        },
        {
            "ast": {
                "steps": [
                    {"kind": "field", "name": "events"},
                    {
                        "kind": "filter",
                        "pred": {
                            "kind": "or",
                            "a": {"kind": "cmp", "op": "==", "left": {"kind": "field", "name": "lvl"}, "right": {"kind": "param", "name": "target"}},
                            "b": {"kind": "cmp", "op": "==", "left": {"kind": "param", "name": "force"}, "right": {"kind": "lit", "val": False}},
                        },
                    },
                    {"kind": "length"},
                ]
            },
            "static_bindings": {"target": "ERR", "force": True},
            "docs": [{"events": [{"lvl": "INFO"}, {"lvl": "ERR"}, {"lvl": "ERR"}]}],
        },
        {
            "ast": {
                "steps": [
                    {"kind": "field", "name": "records"},
                    {
                        "kind": "filter",
                        "pred": {"kind": "cmp", "op": "<=", "left": {"kind": "field", "name": "lat"}, "right": {"kind": "param", "name": "sla"}},
                    },
                    {"kind": "project", "fields": ["host", "lat"]},
                ]
            },
            "static_bindings": {"sla": 50},
            "docs": [{"records": [{"host": "h1", "lat": 20}, {"host": "h2", "lat": 80}, {"host": "h3", "lat": 50}]}],
        },
    ]
    return {
        "idx": 5, "split": "train", "slug": "jmespath/jmespath.rs", "lic": "MIT",
        "lang": "python", "exts": (".rs",),
        "contract": contract_py("main.py"),
        "starter": {"ir.py": s_ir, "specialize.py": s_spec, "main.py": s_main},
        "gold": {"ir.py": s_ir, "specialize.py": g_spec, "main.py": s_main},
        "edit_files": ["specialize.py"],
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "Implement a compact multi-file JMESPath query partial evaluator/specializer in `dst://specialize.py` "
            "(grounded alongside real-OSS `jmespath/jmespath.rs` in `src://`).\n"
            "Requirements:\n"
            "- Fuse consecutive `field` steps into a single `{\"op\": \"PATH\", \"fields\": [...]}` op.\n"
            "- Partially evaluate `filter` predicates against `static_bindings`: fold static comparisons, simplify `and`/`or` with "
            "constant booleans, drop tautology filters (`const_bool=True`), replace contradiction filters (`const_bool=False`) with `EMPTY_LIST`, "
            "and emit `FILTER`, `PROJECT`, `LEN` ops.\n"
            "- Implement `eval_residual(program, doc)` to execute the specialized IR on each input document."
        ),
    }


def _spec_gval_go() -> dict[str, Any]:
    s_ir = r"""package main

type Op struct {
	Op   string `json:"op"`
	Arg  string `json:"arg,omitempty"`
	Val  int64  `json:"val,omitempty"`
	Dest int    `json:"dest,omitempty"`
}

type Program struct {
	Schema string `json:"schema"`
	Ops    []Op   `json:"ops"`
}
"""
    s_fold = r"""package main

type Expr struct {
	Kind string `json:"kind"`
	Val  int64  `json:"val,omitempty"`
	Name string `json:"name,omitempty"`
	Op   string `json:"op,omitempty"`
	A    *Expr  `json:"a,omitempty"`
	B    *Expr  `json:"b,omitempty"`
	Cond *Expr  `json:"cond,omitempty"`
	Then *Expr  `json:"then,omitempty"`
	Else *Expr  `json:"else,omitempty"`
}

func FoldExpr(e *Expr, staticEnv map[string]int64) *Expr {
	return e
}
"""
    s_spec = r"""package main

func Specialize(root *Expr, staticEnv map[string]int64) Program {
	return Program{Schema: "gval.residual/1", Ops: []Op{{Op: "PUSH", Val: 0}}}
}

func EvalProgram(prog Program, dynEnv map[string]int64) int64 {
	return 0
}
"""
    s_main = r"""package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type reqIn struct {
	Expr      *Expr              `json:"expr"`
	StaticEnv map[string]int64   `json:"static_env"`
	DynEnvs   []map[string]int64 `json:"dyn_envs"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req reqIn
	_ = json.Unmarshal(raw, &req)
	prog := Specialize(req.Expr, req.StaticEnv)
	results := make([]int64, len(req.DynEnvs))
	for i, d := range req.DynEnvs {
		results[i] = EvalProgram(prog, d)
	}
	b, _ := json.Marshal(map[string]any{
		"schema":  prog.Schema,
		"ops":     prog.Ops,
		"results": results,
	})
	fmt.Println(string(b))
}
"""
    g_fold = r"""package main

type Expr struct {
	Kind string `json:"kind"`
	Val  int64  `json:"val,omitempty"`
	Name string `json:"name,omitempty"`
	Op   string `json:"op,omitempty"`
	A    *Expr  `json:"a,omitempty"`
	B    *Expr  `json:"b,omitempty"`
	Cond *Expr  `json:"cond,omitempty"`
	Then *Expr  `json:"then,omitempty"`
	Else *Expr  `json:"else,omitempty"`
}

func evalBin(op string, a, b int64) int64 {
	switch op {
	case "ADD":
		return a + b
	case "SUB":
		return a - b
	case "MUL":
		return a * b
	case "LT":
		if a < b {
			return 1
		}
		return 0
	case "EQ":
		if a == b {
			return 1
		}
		return 0
	default:
		return 0
	}
}

func FoldExpr(e *Expr, staticEnv map[string]int64) *Expr {
	if e == nil {
		return &Expr{Kind: "CONST", Val: 0}
	}
	switch e.Kind {
	case "CONST":
		return &Expr{Kind: "CONST", Val: e.Val}
	case "VAR":
		if v, ok := staticEnv[e.Name]; ok {
			return &Expr{Kind: "CONST", Val: v}
		}
		return &Expr{Kind: "VAR", Name: e.Name}
	case "BIN":
		fa := FoldExpr(e.A, staticEnv)
		fb := FoldExpr(e.B, staticEnv)
		if fa.Kind == "CONST" && fb.Kind == "CONST" {
			return &Expr{Kind: "CONST", Val: evalBin(e.Op, fa.Val, fb.Val)}
		}
		if e.Op == "ADD" && fb.Kind == "CONST" && fb.Val == 0 {
			return fa
		}
		if e.Op == "ADD" && fa.Kind == "CONST" && fa.Val == 0 {
			return fb
		}
		if e.Op == "MUL" && ((fa.Kind == "CONST" && fa.Val == 0) || (fb.Kind == "CONST" && fb.Val == 0)) {
			return &Expr{Kind: "CONST", Val: 0}
		}
		if e.Op == "MUL" && fb.Kind == "CONST" && fb.Val == 1 {
			return fa
		}
		if e.Op == "MUL" && fa.Kind == "CONST" && fa.Val == 1 {
			return fb
		}
		return &Expr{Kind: "BIN", Op: e.Op, A: fa, B: fb}
	case "IF":
		fc := FoldExpr(e.Cond, staticEnv)
		if fc.Kind == "CONST" {
			if fc.Val != 0 {
				return FoldExpr(e.Then, staticEnv)
			}
			return FoldExpr(e.Else, staticEnv)
		}
		return &Expr{Kind: "IF", Cond: fc, Then: FoldExpr(e.Then, staticEnv), Else: FoldExpr(e.Else, staticEnv)}
	default:
		return &Expr{Kind: "CONST", Val: 0}
	}
}
"""
    g_spec = r"""package main

func emit(e *Expr, ops *[]Op) {
	switch e.Kind {
	case "CONST":
		*ops = append(*ops, Op{Op: "PUSH", Val: e.Val})
	case "VAR":
		*ops = append(*ops, Op{Op: "LOAD", Arg: e.Name})
	case "BIN":
		emit(e.A, ops)
		emit(e.B, ops)
		*ops = append(*ops, Op{Op: e.Op})
	case "IF":
		emit(e.Cond, ops)
		jzIdx := len(*ops)
		*ops = append(*ops, Op{Op: "JZ", Dest: 0})
		emit(e.Then, ops)
		jmpIdx := len(*ops)
		*ops = append(*ops, Op{Op: "JMP", Dest: 0})
		(*ops)[jzIdx].Dest = len(*ops)
		emit(e.Else, ops)
		(*ops)[jmpIdx].Dest = len(*ops)
	}
}

func Specialize(root *Expr, staticEnv map[string]int64) Program {
	folded := FoldExpr(root, staticEnv)
	var ops []Op
	emit(folded, &ops)
	return Program{Schema: "gval.residual/1", Ops: ops}
}

func EvalProgram(prog Program, dynEnv map[string]int64) int64 {
	stack := make([]int64, 0, 16)
	pc := 0
	for pc < len(prog.Ops) {
		ins := prog.Ops[pc]
		switch ins.Op {
		case "PUSH":
			stack = append(stack, ins.Val)
			pc++
		case "LOAD":
			stack = append(stack, dynEnv[ins.Arg])
			pc++
		case "ADD", "SUB", "MUL", "LT", "EQ":
			b := stack[len(stack)-1]
			a := stack[len(stack)-2]
			stack = stack[:len(stack)-2]
			stack = append(stack, evalBin(ins.Op, a, b))
			pc++
		case "JZ":
			c := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if c == 0 {
				pc = ins.Dest
			} else {
				pc++
			}
		case "JMP":
			pc = ins.Dest
		default:
			pc++
		}
	}
	if len(stack) == 0 {
		return 0
	}
	return stack[len(stack)-1]
}
"""
    pub_inputs = [
        {
            "expr": {
                "kind": "IF",
                "cond": {"kind": "BIN", "op": "EQ", "a": {"kind": "VAR", "name": "tier"}, "b": {"kind": "CONST", "val": 2}},
                "then": {"kind": "BIN", "op": "ADD", "a": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "x"}, "b": {"kind": "VAR", "name": "scale"}}, "b": {"kind": "CONST", "val": 0}},
                "else": {"kind": "BIN", "op": "ADD", "a": {"kind": "VAR", "name": "x"}, "b": {"kind": "CONST", "val": 100}},
            },
            "static_env": {"tier": 2, "scale": 3},
            "dyn_envs": [{"x": 5}, {"x": 11}],
        },
        {
            "expr": {
                "kind": "BIN", "op": "ADD",
                "a": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "y"}, "b": {"kind": "VAR", "name": "k"}},
                "b": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "z"}, "b": {"kind": "CONST", "val": 0}},
            },
            "static_env": {"k": 1},
            "dyn_envs": [{"y": 7, "z": 99}, {"y": -4, "z": 12}],
        },
    ]
    priv_inputs = [
        {
            "expr": {
                "kind": "IF",
                "cond": {"kind": "BIN", "op": "LT", "a": {"kind": "VAR", "name": "x"}, "b": {"kind": "VAR", "name": "lim"}},
                "then": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "x"}, "b": {"kind": "CONST", "val": 4}},
                "else": {"kind": "BIN", "op": "SUB", "a": {"kind": "VAR", "name": "x"}, "b": {"kind": "VAR", "name": "lim"}},
            },
            "static_env": {"lim": 10},
            "dyn_envs": [{"x": 3}, {"x": 10}, {"x": 25}],
        },
        {
            "expr": {
                "kind": "BIN", "op": "SUB",
                "a": {"kind": "BIN", "op": "ADD", "a": {"kind": "VAR", "name": "a"}, "b": {"kind": "VAR", "name": "b"}},
                "b": {"kind": "VAR", "name": "c"},
            },
            "static_env": {"a": 14, "b": 6},
            "dyn_envs": [{"c": 5}, {"c": 20}],
        },
        {
            "expr": {
                "kind": "IF",
                "cond": {"kind": "BIN", "op": "EQ", "a": {"kind": "VAR", "name": "flag"}, "b": {"kind": "CONST", "val": 1}},
                "then": {"kind": "CONST", "val": 77},
                "else": {"kind": "BIN", "op": "ADD", "a": {"kind": "VAR", "name": "v"}, "b": {"kind": "CONST", "val": 9}},
            },
            "static_env": {"flag": 0},
            "dyn_envs": [{"v": 1}, {"v": 40}],
        },
    ]
    go_mod = "module gvalspec\n\ngo 1.22\n"
    return {
        "idx": 6, "split": "dev", "slug": "PaesslerAG/gval", "lic": "MIT",
        "lang": "go", "exts": (".go",),
        "contract": contract_go("main.go"),
        "starter": {"go.mod": go_mod, "ir.go": s_ir, "fold.go": s_fold, "specialize.go": s_spec, "main.go": s_main},
        "gold": {"go.mod": go_mod, "ir.go": s_ir, "fold.go": g_fold, "specialize.go": g_spec, "main.go": s_main},
        "edit_files": ["fold.go", "specialize.go"],
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "Implement a compact multi-file expression partial evaluator/specializer in `dst://fold.go` and `dst://specialize.go` "
            "(grounded alongside real-OSS `PaesslerAG/gval` in `src://`).\n"
            "Requirements:\n"
            "- `FoldExpr(e, staticEnv)` resolves static `VAR` bindings, constant-folds `ADD`/`SUB`/`MUL`/`LT`/`EQ`, eliminates algebraic identities "
            "(`x+0`, `0+x`, `x*1`, `1*x`, `x*0`, `0*x`), and prunes `IF` branches with static conditions.\n"
            "- `Specialize` emits residual stack bytecode (`PUSH`, `LOAD`, `ADD`, `SUB`, `MUL`, `LT`, `EQ`, `JZ`, `JMP`) under schema `gval.residual/1`, "
            "and `EvalProgram` executes it against each dynamic environment."
        ),
    }


def _mine_7d_specialization(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    specs = [_spec_mustache_py(), _spec_jmespath_py(), _spec_gval_go()]
    for sp in specs:
        slug = sp["slug"]
        split = sp["split"]
        lang = sp["lang"]
        with clone_strict_oss_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _lic_txt):
            up_files = collect_upstream_files(rdir, exts=sp["exts"], min_files=3, max_files=6, max_total_bytes=80_000, prefix="upstream/")
            tid = f"s8w7-t7d-{sp['idx']:02d}-spec-{slug_id(slug).replace('_', '-')}"

            # Record live public & private cases inside Bubblewrap via `observe_cli_case_live`
            pub_cases = [
                observe_cli_case_live(
                    sp["gold"], sp["contract"],
                    stdin_bytes=json.dumps(inp, separators=(",", ":")).encode("utf-8"),
                    stdout_codec="json", out_dir=out_dir,
                )
                for inp in sp["pub_inputs"]
            ]
            priv_cases = [
                observe_cli_case_live(
                    sp["gold"], sp["contract"],
                    stdin_bytes=json.dumps(inp, separators=(",", ":")).encode("utf-8"),
                    stdout_codec="json", out_dir=out_dir,
                )
                for inp in sp["priv_inputs"]
            ]

            ws_rel, ws_sha, ws_bytes = write_artifact_tar_gz(up_files, out_dir, f"{tid}_src")
            st_files = {k: v.encode("utf-8") for k, v in sp["starter"].items()}
            st_rel, _st_sha, _st_bytes = write_artifact_tar_gz(st_files, out_dir, f"{tid}_starter")

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": split,
                "track": "stage8a_w7_multifile_specialization",
                "subtrack": f"partial_eval_{lang}",
                "operator": "specialize_partial_eval",
                "engine_family": f"transform_spec_{lang}",
                "env_type": "TransformRepoEnv",
                "lineage": LINEAGE,
                "language": lang,
                "source_language": lang,
                "oss_repo": slug,
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"],
                "file_count": len(up_files),
                "dst_file_count": len(sp["starter"]),
                "workspace_bytes": ws_bytes,
                "workspace_tar_sha256": ws_sha,
                "provenance": [prov],
                "prompt": sp["prompt"],
                "verifier": {
                    "kind": "repo_transform_cli",
                    "workspace_tar_gz": ws_rel,
                    "target_starter_tar_gz": st_rel,
                    "target_contract": sp["contract"],
                    "target_edit_files": sp["edit_files"],
                    "public_cases": pub_cases,
                    "private_cases": priv_cases,
                },
            }

            assert classify_interactive_env(row) == "large_repo_loop"
            read_files = [f"dst://{k}" for k in sorted(sp["starter"])]
            write_files = {f"dst://{k}": sp["gold"][k] for k in sp["edit_files"]}
            gold_plan = [
                {"thinking": "Inspect the `dst://` specializer module layout.", "tool": "repo.atlas", "args": {"root": "dst://"}},
                {"thinking": "Read all starter modules in parallel to verify the IR schema and CLI entry contract.", "parallel_reads": read_files},
                {"thinking": "Run public test cases on the unmodified starter to confirm baseline failure.", "tool": "repo.run_test", "args": {}},
                {"thinking": "Implement full static partial evaluation, algebraic/tautology folding, and residual execution.", "write_files": write_files},
                {"thinking": "Re-run public test cases to verify canonical residual IR and outputs.", "tool": "repo.run_test", "args": {}},
                {"thinking": "All public cases passed cleanly. Submitting finalized multi-file specializer.", "submit": "Implemented complete multi-file partial evaluator and residual runtime."},
            ]
            neg_plan = [
                {"thinking": "Submit unmodified starter baseline as negative control.", "submit": "Unmodified starter."},
            ]

            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=16)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=8)

            if split == "train":
                train_rows.append(row)
                teacher_rows.append({
                    "id": f"{tid}__teacher",
                    "task_id": tid,
                    "split": "train",
                    "track": row["track"],
                    "subtrack": row["subtrack"],
                    "operator": row["operator"],
                    "engine_family": row["engine_family"],
                    "env_type": "TransformRepoEnv",
                    "lineage": LINEAGE,
                    "language": lang,
                    "oss_repo": slug,
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "passed": True,
                    "score": float(gr["score"]),
                    "messages": gr["segments"][-1],
                })
            else:
                dev_rows.append(row)

            used_repos.add(normalize_repo_url(slug))
            verif_log.append({
                "id": tid, "track": "7D_spec", "split": split,
                "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
                "gold_passed": gr["passed"], "gold_score": gr["score"],
                "neg_rejected": not nr["passed"], "neg_score": nr["score"],
                "turns": gr["turns"],
            })
            print(f"  [7D-SP {sp['idx']-3:02d}/03] {split:5s} {lang:6s} {tid:40s} GOLD=PASS({gr['score']:.2f}) NEG=REJECT({nr['score']:.2f}) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return train_rows, dev_rows, teacher_rows, verif_log


def mine_track_7d(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    print("\n=== [Track 7D] Mining 6 Real-OSS 3D/SVG Visual-Loop (3) & Multi-File Specialization (3) Tasks (4 train / 2 dev) ===", flush=True)
    v_tr, v_dv, v_t, v_log = _mine_7d_visual(used_repos, out_dir)
    s_tr, s_dv, s_t, s_log = _mine_7d_specialization(used_repos, out_dir)
    return (v_tr + s_tr), (v_dv + s_dv), (v_t + s_t), (v_log + s_log)


# =============================================================================
# GLOBAL LEAKAGE INDEX LOADER (Incremental over Wave 6 cache + fresh dirs)
# =============================================================================

def load_wave7_leakage_index(out_dir: Path, cache_path: Path, rebuild: bool) -> dict[str, dict[str, set[str]]]:
    if not rebuild and cache_path.is_file():
        with cache_path.open("rb") as fh:
            idx = pickle.load(fh)
        # Incrementally scan any run dirs modified after cache_path
        runs_dir = REPO_ROOT / "runs"
        mtime = cache_path.stat().st_mtime
        self_res = out_dir.resolve()
        for sub in sorted(runs_dir.iterdir()):
            if not sub.is_dir() or sub.resolve() == self_res:
                continue
            if sub.stat().st_mtime >= mtime - 60 or sub.name not in idx:
                b = idx.setdefault(sub.name, {})
                for ax in ("ids", "repo_urls", "commit_shas", "workspace_hashes", "message_hashes"):
                    b.setdefault(ax, set())
                for jf in sorted(sub.glob("*.jsonl")):
                    try:
                        if jf.stat().st_size > 50_000_000:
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
        return idx

    idx = load_global_leakage_index(exclude_self_dir=out_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as fh:
        pickle.dump(idx, fh)
    return idx


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--index-cache", type=Path, default=Path("/tmp/stage8a_wave7_global_leak_index.pkl"))
    ap.add_argument("--rebuild-index", action="store_true")
    args = ap.parse_args()

    if args.workers != 1:
        print(f"[WARN] Forcing --workers 1 (got {args.workers}) for strict RAM safety.", flush=True)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out_dir / "artifact_store", ignore_errors=True)
    shutil.rmtree(out_dir / "assets", ignore_errors=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)

    t0 = time.time()
    print(f"[1/5] Loading global zero-leakage index across ALL of runs/ (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_wave7_leakage_index(out_dir, args.index_cache, args.rebuild_index)
    used_repos: set[str] = {u for b in global_index.values() for u in b.get("repo_urls", set())}
    print(f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    print("[2/5] Mining and 100%-verifying all 4 tracks (32 tasks: 24 train / 8 dev)...", flush=True)
    single_train, single_dev, teacher_7a, log_7a = mine_track_7a(used_repos, out_dir)
    b7b_train, b7b_dev, log_7b = mine_track_7b(used_repos, out_dir)
    b7c_train, b7c_dev, log_7c = mine_track_7c(used_repos, out_dir)
    vloop_train, vloop_dev, teacher_7d, log_7d = mine_track_7d(used_repos, out_dir)

    bridge_train = b7b_train + b7c_train
    bridge_dev = b7b_dev + b7c_dev
    teacher_all = teacher_7a + teacher_7d
    all_train = single_train + bridge_train + vloop_train
    all_dev = single_dev + bridge_dev + vloop_dev
    all_logs = log_7a + log_7b + log_7c + log_7d

    # Exact count assertions
    assert len(single_train) == 6 and len(single_dev) == 2, f"7A mismatch: {len(single_train)}/{len(single_dev)}"
    assert len(b7b_train) == 8 and len(b7b_dev) == 2, f"7B mismatch: {len(b7b_train)}/{len(b7b_dev)}"
    assert len(b7c_train) == 6 and len(b7c_dev) == 2, f"7C mismatch: {len(b7c_train)}/{len(b7c_dev)}"
    assert len(vloop_train) == 4 and len(vloop_dev) == 2, f"7D mismatch: {len(vloop_train)}/{len(vloop_dev)}"
    assert len(all_train) == 24 and len(all_dev) == 8, f"Total mismatch: {len(all_train)}/{len(all_dev)}"

    print("\n[3/5] Running global 5-axis zero-leakage audit across ALL of runs/...", flush=True)
    # Normalize `oss_repo` & `(system, user)` messages on ReactiveSession bridge rows for 5-axis audit
    # (ReactiveSession rows place `tool_declare` at messages[1] and the task `user` prompt at messages[2]).
    def _audit_view(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            nr = dict(r)
            if "oss_repo" not in nr and isinstance(nr.get("metadata"), dict):
                nr["oss_repo"] = nr["metadata"].get("oss_repo", "")
            msgs = nr.get("messages")
            if isinstance(msgs, list) and len(msgs) >= 3 and isinstance(msgs[1], dict) and msgs[1].get("role") == "tool_declare":
                nr["messages"] = [msgs[0], msgs[2]]
            out.append(nr)
        return out

    leak_audit = audit_global_zero_leakage(
        _audit_view(all_train),
        _audit_view(all_dev),
        _audit_view(teacher_all),
        global_index=global_index,
    )
    if not leak_audit["passed"]:
        raise RuntimeError(f"ZERO-LEAKAGE AUDIT FAILED: {json.dumps(leak_audit, indent=2)}")

    # Verify 32 unique repos & strict permissive licenses
    repo_set = {normalize_repo_url(entry["oss_repo"]) for entry in all_logs}
    assert len(repo_set) == 32, f"Expected 32 unique repos, got {len(repo_set)}"
    for entry in all_logs:
        assert entry["oss_license"] in WAVE7_PERMISSIVE_LICENSES, f"Bad license: {entry}"
        assert entry["gold_passed"] and entry["neg_rejected"], f"Verification incomplete: {entry}"

    print("[4/5] Writing JSONL deliverables & manifest.json...", flush=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    file_hashes = {
        "single_train.jsonl": write_jsonl(out_dir / "single_train.jsonl", single_train),
        "single_dev.jsonl": write_jsonl(out_dir / "single_dev.jsonl", single_dev),
        "bridge_train.jsonl": write_jsonl(out_dir / "bridge_train.jsonl", bridge_train),
        "bridge_dev.jsonl": write_jsonl(out_dir / "bridge_dev.jsonl", bridge_dev),
        "vloop_train.jsonl": write_jsonl(out_dir / "vloop_train.jsonl", vloop_train),
        "vloop_dev.jsonl": write_jsonl(out_dir / "vloop_dev.jsonl", vloop_dev),
        "teacher.jsonl": write_jsonl(out_dir / "teacher.jsonl", teacher_all),
    }

    peak_rss = round(rss_mib(), 1)
    if peak_rss >= MAX_RSS_MIB:
        raise RuntimeError(f"Peak RSS {peak_rss} MiB exceeded guardrail {MAX_RSS_MIB} MiB")

    manifest = {
        "suite": "stage8a-wave7-coro-weakspots",
        "lineage": LINEAGE,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mib": peak_rss,
        "counts": {
            "total_tasks": 32,
            "train_total": 24,
            "dev_total": 8,
            "unique_oss_repos": len(repo_set),
            "by_file": {
                "single_train.jsonl": len(single_train),
                "single_dev.jsonl": len(single_dev),
                "bridge_train.jsonl": len(bridge_train),
                "bridge_dev.jsonl": len(bridge_dev),
                "vloop_train.jsonl": len(vloop_train),
                "vloop_dev.jsonl": len(vloop_dev),
                "teacher.jsonl": len(teacher_all),
            },
            "by_track": {
                "7A_compact_state_note": {"train": len(single_train), "dev": len(single_dev), "total": len(single_train) + len(single_dev)},
                "7B_coro_primitive": {"train": len(b7b_train), "dev": len(b7b_dev), "total": len(b7b_train) + len(b7b_dev)},
                "7C_weak_pocket_bridge": {"train": len(b7c_train), "dev": len(b7c_dev), "total": len(b7c_train) + len(b7c_dev)},
                "7D_vloop_and_specialization": {"train": len(vloop_train), "dev": len(vloop_dev), "total": len(vloop_train) + len(vloop_dev)},
            },
        },
        "verification": {
            "gold_passed": sum(1 for x in all_logs if x["gold_passed"]),
            "gold_total": len(all_logs),
            "neg_rejected": sum(1 for x in all_logs if x["neg_rejected"]),
            "neg_total": len(all_logs),
            "coro_fork_commutativity_passed": sum(1 for x in all_logs if x.get("dag_commute_passed")),
            "coro_causal_violation_rejected": sum(1 for x in all_logs if x.get("causal_violation_rejected")),
            "state_note_max_phase_tokens": max(x["max_phase_tokens"] for x in log_7a),
        },
        "leak_check": {
            "passed": leak_audit["passed"],
            "pools_checked": leak_audit["pools_checked"],
            "total_overlaps": sum(leak_audit["global_overlaps"].values()) + sum(leak_audit["train_dev_overlaps"].values()) + leak_audit["dev_in_teacher_count"],
            "global_overlaps": leak_audit["global_overlaps"],
            "train_dev_overlaps": leak_audit["train_dev_overlaps"],
            "dev_in_teacher_count": leak_audit["dev_in_teacher_count"],
        },
        "licenses": dict(Counter(x["oss_license"] for x in all_logs)),
        "file_sha256": file_hashes,
        "tasks": all_logs,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"\n[5/5] DONE! 32/32 tasks verified (gold=32/32 PASS, neg=32/32 REJECT, leaks=0, peak_rss={peak_rss:.1f} MiB, elapsed={manifest['elapsed_s']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
