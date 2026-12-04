#!/usr/bin/env python3
"""Unified, Protocol-Locked Held-Out Evaluator for All 15 Wave 26–29 Suites.

Covers every Wave 26–29 held-out eval split under `runs/`:
  - `wave26a`:          runs/wave26a-hairy-3d/eval.jsonl (single-turn)
  - `wave26b`:          runs/wave26b-hairy-web/eval.jsonl (single-turn)
  - `wave26c`:          runs/wave26c-hairy-sql-jq-formal/eval.jsonl (single-turn)
  - `wave27d`:          runs/wave27d-deep-formal/eval.jsonl (single-turn)
  - `wave28a`:          runs/wave28a-asm-binary/eval.jsonl (single-turn)
  - `wave28b`:          runs/wave28b-glsl-shaders/eval.jsonl (single-turn / interactive `ShaderLoopEnv`)
  - `wave28c`:          runs/wave28c-constraints-logic/eval.jsonl (single-turn / interactive `SolverLoopEnv`)
  - `wave28d`:          runs/wave28d-tensor-sparse-symbolic/eval.jsonl (single-turn)
  - `wave28e`:          runs/wave28e-verilog-rtl/eval.jsonl (single-turn / interactive `RtlLoopEnv` + `FWT`)
  - `wave28f`:          runs/wave28f-dsp-ffmpeg/eval.jsonl (single-turn / interactive `DspLoopEnv`)
  - `wave29a_cues`:     runs/wave29a-counterfactual-cues/eval.jsonl (single-turn; tracks `fell_for_shortcut` rate)
  - `wave29a_triplets`: runs/wave29a-counterfactual-triplets/eval.jsonl (single-turn; strict `causal_pair_accuracy`)
  - `wave29b_inspect`:  runs/wave29b-active-inspection/eval.jsonl (live multi-turn `InspectLoopEnv`)
  - `wave29b_boundary`: runs/wave29b-boundary-checkpoints/eval.jsonl (single-turn; trace prefix / LCS / final)
  - `wave29c_comp`:     runs/wave29c-compositional-workflows/eval.jsonl (hybrid: live `CompositionalLoopEnv` Track 1 + single-turn Tracks 2 & 3; by `compositional_pattern`)

Features:
  - Uses `tinker_js.multimodal_stage17.{dispatch_unified_verifier, hydrate_multimodal_messages,
    extract_tml_thinking_and_text}` and `tinker_multimodal.multi_env.create_interactive_env`.
  - Strict final submission check on ALL interactive episodes: ending on `<tool_call>` at
    `max_turns` NEVER counts as passed!
  - Full protocol-locked `--resume` persisting `run_config.json` (`model`, `checkpoint`, `suites`,
    `suite_sha256s`, `effort`, `temperature`, `max_tokens`, `max_turns`, `mode`, etc.) and raising
    `ValueError` on any protocol mismatch.
  - Zero-API-call `--gold-smoke` replaying every suite's gold answers / multi-turn trajectories
    through the exact verifier & interactive environment pipeline.
  - Emits crisp `summary.json`, `scoreboard.md`, and `results.jsonl`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
from dataclasses import dataclass
import hashlib
import json
import platform
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.multimodal_stage17 import (  # noqa: E402
    dispatch_unified_verifier,
    extract_tml_thinking_and_text,
    hydrate_multimodal_messages,
)
from tinker_multimodal.multi_env import (  # noqa: E402
    classify_interactive_env,
    create_interactive_env,
)


DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_MAX_TOKENS = 8192
FULL_FILE_SUITE_MAX_TOKENS_FLOOR: dict[str, int] = {
    "wave26b": 16384,
    "wave27d": 16384,
}
VALID_MODES: tuple[str, ...] = ("auto", "single-turn", "interactive")


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    rel_path: str
    kind: str  # "single-turn" | "hybrid" | "interactive"
    description: str

    @property
    def path(self) -> Path:
        return _REPO_ROOT / self.rel_path


SUITE_SPECS: tuple[SuiteSpec, ...] = (
    SuiteSpec("wave26a", "runs/wave26a-hairy-3d/eval.jsonl", "single-turn", "Hairy 3D CAD, CSG & Mesh Algorithms"),
    SuiteSpec("wave26b", "runs/wave26b-hairy-web/eval.jsonl", "single-turn", "Hairy Web Triage, XSS, Charts & WCAG"),
    SuiteSpec("wave26c", "runs/wave26c-hairy-sql-jq-formal/eval.jsonl", "single-turn", "Hairy SQL, jq & Multi-Lemma Formal"),
    SuiteSpec("wave27d", "runs/wave27d-deep-formal/eval.jsonl", "single-turn", "Deep Multi-File Lean 4 & Dafny 4"),
    SuiteSpec("wave28a", "runs/wave28a-asm-binary/eval.jsonl", "single-turn", "x86-64 -O2 Assembly & Binary Dissection"),
    SuiteSpec("wave28b", "runs/wave28b-glsl-shaders/eval.jsonl", "hybrid", "GLSL Shaders & ShaderLoopEnv"),
    SuiteSpec("wave28c", "runs/wave28c-constraints-logic/eval.jsonl", "hybrid", "Z3 SMT-LIB2, Clingo ASP & SolverLoopEnv"),
    SuiteSpec("wave28d", "runs/wave28d-tensor-sparse-symbolic/eval.jsonl", "single-turn", "Tensor/Einsum, Sparse LinAlg & SymPy"),
    SuiteSpec("wave28e", "runs/wave28e-verilog-rtl/eval.jsonl", "hybrid", "Verilog RTL, RtlLoopEnv & FWT"),
    SuiteSpec("wave28f", "runs/wave28f-dsp-ffmpeg/eval.jsonl", "hybrid", "Spectral DSP, ffmpeg & DspLoopEnv"),
    SuiteSpec("wave29a_cues", "runs/wave29a-counterfactual-cues/eval.jsonl", "single-turn", "Counterfactual Cues (Anti-Shortcut)"),
    SuiteSpec("wave29a_triplets", "runs/wave29a-counterfactual-triplets/eval.jsonl", "single-turn", "Counterfactual Cross-Rep Triplets"),
    SuiteSpec("wave29b_inspect", "runs/wave29b-active-inspection/eval.jsonl", "interactive", "Budgeted Active Inspection (InspectLoopEnv)"),
    SuiteSpec("wave29b_boundary", "runs/wave29b-boundary-checkpoints/eval.jsonl", "single-turn", "Natural Function-Boundary Checkpoints"),
    SuiteSpec(
        "wave29c_comp",
        "runs/wave29c-compositional-workflows/eval.jsonl",
        "hybrid",
        "Compositional Workflows (CompositionalLoopEnv + Single-Turn)",
    ),
    SuiteSpec(
        "wave30",
        "runs/wave30-mainstream-multifile/eval.jsonl",
        "single-turn",
        "Core Mainstream 6-Language Real-OSS Multi-File (Go, Java, Rust, TS, C++, Py)",
    ),
    SuiteSpec(
        "wave30b",
        "runs/wave30b-ruby-php-oss/eval.jsonl",
        "single-turn",
        "Real-OSS Multi-File Ruby & PHP Execution and Bugfix",
    ),
    SuiteSpec(
        "wave31",
        "runs/wave31-prolog-forth-ocaml-erlang/eval.jsonl",
        "single-turn",
        "Paradigm-Diverse Real-OSS (SWI-Prolog, OCaml, Erlang, Forth)",
    ),
    SuiteSpec(
        "wave32",
        "runs/wave32-long-horizon-dsl/eval.jsonl",
        "single-turn",
        "Long-Horizon Stateful Execution & Spec-Guided Real-DSL Execution",
    ),
    SuiteSpec(
        "wave34",
        "runs/wave34-systems-protocols-security/eval.jsonl",
        "single-turn",
        "Real-OSS Network Protocols, Concurrency/Actor Systems & Security Audit",
    ),
    SuiteSpec(
        "wave35",
        "runs/wave35-compilers-interpreters-vms/eval.jsonl",
        "single-turn",
        "Real-OSS Compilers, Interpreters, Typecheckers, Parsers & Bytecode VMs",
    ),
    SuiteSpec(
        "wave36",
        "runs/wave36-algorithms-codecs-geometry/eval.jsonl",
        "single-turn",
        "Real-OSS Compression, ECC Codecs, Spatial Geometry & Graph Optimization",
    ),
    SuiteSpec(
        "wave37",
        "runs/wave37-storage-databases-crdt/eval.jsonl",
        "single-turn",
        "Real-OSS Storage Engines, Databases, B-Trees/LSM/WAL & CRDT/Consensus/Merkle",
    ),
    SuiteSpec(
        "wave38",
        "runs/wave38-prolog-functional-rtl-jq/eval.jsonl",
        "single-turn",
        "Real-OSS Deep Logic/Functional/Stack/RTL/jq (Prolog, Forth, OCaml, Erlang, Verilog, jq, Haskell)",
    ),
    SuiteSpec(
        "wave39",
        "runs/wave39-boundary-trace-formal-web/eval.jsonl",
        "single-turn",
        "Real-OSS Boundary Checkpoints, Formal Verification (Lean4/Dafny4/Z3/Clingo) & Web/DOM Security+UI",
    ),
    SuiteSpec("wave53_closures", "runs/wave53-native-closures/dev.jsonl", "interactive", "Native program closures"),
    SuiteSpec("wave54_ir", "runs/universal-ir/dev.jsonl", "interactive", "Direct and IR-mediated translations"),
    SuiteSpec("wave55_active_jq", "runs/jq-active/dev.jsonl", "interactive", "Active native probes and interpreter induction"),
    SuiteSpec("wave53", "runs/wave53-repo-transform/dev.jsonl", "interactive", "Upstream CLI repository translations"),
    SuiteSpec("wave41", "runs/wave41-large-repos/eval.jsonl", "interactive", "Large OSS repository repairs"),
    SuiteSpec(
        "wave49",
        "runs/wave49-dwim-self-healing-bridge/eval.jsonl",
        "single-turn",
        "Real-OSS 3-Way Strict/Safe-DWIM/Fail-Closed & API-Drift Recovery (single-turn rows)",
    ),
    SuiteSpec(
        "wave50",
        "runs/wave50-end-to-end-optimality-rl/eval.jsonl",
        "single-turn",
        "Real-OSS 8-Track Compact-Output End-to-End Outcome Optimality RL",
    ),
    SuiteSpec(
        "wave51",
        "runs/wave51-code-as-reasoning-step/eval.jsonl",
        "single-turn",
        "Real-OSS Code-as-a-Reasoning-Step (Analytics, Algo, Sci/Signal, Protocol/Binary single-turn rows)",
    ),
)

SUITE_BY_NAME: dict[str, SuiteSpec] = {s.name: s for s in SUITE_SPECS}
SUITE_ORDER: tuple[str, ...] = tuple(s.name for s in SUITE_SPECS)
DEFAULT_WAVE26_29_SUITES: tuple[str, ...] = tuple(
    s.name
    for s in SUITE_SPECS
    if s.name not in ("wave30", "wave30b", "wave31", "wave32", "wave34", "wave35", "wave36", "wave37", "wave38", "wave39", "wave41", "wave53", "wave53_closures", "wave54_ir", "wave55_active_jq", "wave49", "wave50", "wave51")
)

HYBRID_SUITES: frozenset[str] = frozenset({"wave28b", "wave28c", "wave28e", "wave28f", "wave29c_comp"})
LOOP_VERIFIER_KINDS: frozenset[str] = frozenset(
    {
        "glsl_vloop_refine",
        "solver_loop_smt2_repair",
        "solver_loop_asp_repair",
        "rtl_loop_waveform_debug",
        "dsp_vloop_spectral",
        "comp_pose_closed_loop",
        "comp_shader_closed_loop",
        "comp_dsp_closed_loop",
    }
)
# Pure single-turn verifier kinds inside hybrid suites that must NEVER run in an interactive loop.
SINGLE_TURN_ONLY_KINDS: frozenset[str] = frozenset(
    {
        "smt2_witness_or_core",
        "comp_db_browser_reload",
        "comp_midrun_fs_cli",
        "comp_midrun_gdb_x86",
        "comp_midrun_iverilog_vcd",
        "wave30_exec_json",
        "wave30b_exec_json",
        "wave31_exec_json",
        "wave32_exec_json",
        "wave34_exec_json",
        "wave35_exec_json",
        "wave36_exec_json",
        "wave37_exec_json",
        "wave38_exec_json",
        "wave39_exec_json",
    }
)


def effective_max_tokens_for_suite(suite_name: str, requested_max_tokens: int) -> int:
    """Return the effective per-suite generation token budget.

    Full-file rewrite suites (`wave26b`, `wave27d`) receive a `16384`-token floor when
    `--max-tokens` is at its default `8192` so multi-file HTML/JS or Lean/Dafny responses
    do not truncate mid-file. Explicit non-default `--max-tokens` values are honored verbatim.
    """
    req = int(requested_max_tokens)
    if req == DEFAULT_MAX_TOKENS and suite_name in FULL_FILE_SUITE_MAX_TOKENS_FLOOR:
        return max(req, FULL_FILE_SUITE_MAX_TOKENS_FLOOR[suite_name])
    return req


def select_stratified_rows(
    rows: list[dict[str, Any]],
    limit: int,
    *,
    preserve_pairs: bool = False,
) -> list[dict[str, Any]]:
    """Deterministically select up to `limit` rows via round-robin stratification across tracks.

    Groups rows by `row.get("track")` (preserving track encounter order and file order within
    each track) and selects 1 item from each track in turn until `limit` rows are chosen.
    When `preserve_pairs=True` (used for `wave29a_triplets`), keeps `(A, B)` rows sharing a
    `pairId` together as atomic units so causal pair accuracy remains well-defined.
    """
    if limit <= 0 or limit >= len(rows):
        return list(rows)

    if not preserve_pairs:
        by_track: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            tr = str(r.get("track") or "unknown")
            by_track.setdefault(tr, []).append(r)
        selected: list[dict[str, Any]] = []
        queues = [list(bucket) for bucket in by_track.values()]
        while len(selected) < limit and any(queues):
            for q in queues:
                if q and len(selected) < limit:
                    selected.append(q.pop(0))
        return selected

    by_track_units: dict[str, list[list[dict[str, Any]]]] = {}
    pair_index: dict[tuple[str, str], int] = {}
    for r in rows:
        tr = str(r.get("track") or "unknown")
        units = by_track_units.setdefault(tr, [])
        pid = str(r.get("pairId") or "")
        if pid:
            key = (tr, pid)
            if key in pair_index:
                units[pair_index[key]].append(r)
            else:
                pair_index[key] = len(units)
                units.append([r])
        else:
            units.append([r])

    selected = []
    unit_queues = [list(u) for u in by_track_units.values()]
    next_q = 0
    while len(selected) < limit and any(unit_queues):
        progressed = False
        n_q = len(unit_queues)
        start_q = next_q
        for offset in range(n_q):
            idx = (start_q + offset) % n_q
            q = unit_queues[idx]
            if not q or len(selected) >= limit:
                continue
            if len(selected) + len(q[0]) <= limit:
                selected.extend(q.pop(0))
                next_q = (idx + 1) % n_q
                progressed = True
        if not progressed:
            start_q = next_q
            for offset in range(n_q):
                idx = (start_q + offset) % n_q
                q = unit_queues[idx]
                if q and q[0] and len(selected) < limit:
                    selected.append(q[0].pop(0))
                    if not q[0]:
                        q.pop(0)
                    next_q = (idx + 1) % n_q
    return selected


def parse_suites_arg(raw: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """Parse `--suites all` (15 Wave 26-29 suites), `all_waves` (incl. 30-31), or comma-separated names."""
    if raw is None:
        return list(DEFAULT_WAVE26_29_SUITES)
    if isinstance(raw, (list, tuple)):
        items = [str(x).strip() for x in raw if str(x).strip()]
    else:
        s = str(raw).strip()
        if not s or s.lower() == "all":
            return list(DEFAULT_WAVE26_29_SUITES)
        if s.lower() == "all_waves":
            return list(SUITE_ORDER)
        items = [p.strip() for p in s.split(",") if p.strip()]
    if not items or (len(items) == 1 and items[0].lower() == "all"):
        return list(DEFAULT_WAVE26_29_SUITES)
    if len(items) == 1 and items[0].lower() == "all_waves":
        return list(SUITE_ORDER)
    unknown = [x for x in items if x not in SUITE_BY_NAME]
    if unknown:
        raise ValueError(f"Unknown suite name(s): {unknown}. Valid suites: {list(SUITE_ORDER)}")
    # Preserve user order while deduplicating cleanly
    seen: set[str] = set()
    ordered: list[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            ordered.append(x)
    return ordered


def normalize_mode(mode: str) -> str:
    m = str(mode or "auto").strip().lower().replace("_", "-")
    if m not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of {VALID_MODES}")
    return m


def should_run_interactive(suite_name: str, row: dict[str, Any], mode: str) -> bool:
    """Decide whether `(suite_name, row)` executes interactively via `create_interactive_env`."""
    if suite_name in ("wave41", "wave53", "wave53_closures", "wave54_ir", "wave55_active_jq"):
        return True
    if suite_name == "wave29b_inspect" or row.get("schema") == "wave29b-active-inspection/v1":
        return True
    if mode == "single-turn":
        return False
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind in SINGLE_TURN_ONLY_KINDS:
        return False
    if mode == "auto":
        return suite_name in HYBRID_SUITES and kind in LOOP_VERIFIER_KINDS
    if mode == "interactive":
        return suite_name in HYBRID_SUITES
    return False


def prompt_messages_for_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract initial pre-assistant messages (system + user), never leaking gold turns."""
    out: list[dict[str, Any]] = []
    for msg in row.get("messages") or []:
        if msg.get("role") == "assistant":
            break
        out.append(msg)
    return out


def gold_assistant_turns(row: dict[str, Any]) -> list[tuple[str | None, str]]:
    """Extract all gold assistant `(thinking, visible_text)` turns from a dataset row."""
    turns: list[tuple[str | None, str]] = []
    for msg in row.get("messages") or []:
        if msg.get("role") == "assistant":
            turns.append(extract_tml_thinking_and_text(msg))
    return turns


def _synthetic_token_count(thinking: str | None, visible: str) -> int:
    """Deterministic zero-API-call token proxy for `--gold-smoke`."""
    total_chars = len(thinking or "") + len(visible or "")
    return max(1, total_chars // 4)


def _extract_score(ver: dict[str, Any], passed: bool) -> float:
    raw = ver.get("score")
    if raw is not None:
        try:
            return float(raw)
        except (TypeError, ValueError):
            pass
    return 1.0 if passed else 0.0


def _extract_reason(ver: dict[str, Any], passed: bool) -> str:
    for key in ("reason", "error"):
        val = ver.get(key)
        if val:
            return str(val)
    return "ok" if passed else "failed"


def _extract_special_fields(
    suite_name: str,
    row: dict[str, Any],
    metrics: dict[str, Any],
    *,
    passed: bool,
    submitted_final: bool,
    tool_calls: int,
) -> dict[str, Any]:
    """Extract suite-specific diagnostic fields for summary tables & scoreboards."""
    extra: dict[str, Any] = {}

    if suite_name == "wave28e":
        fwt = metrics.get("first_wrong_transition")
        fwt_dict = fwt if isinstance(fwt, dict) else None
        if passed:
            fwt_frac = 1.0
            fwt_fail_frac = None
        elif fwt_dict is not None and fwt_dict.get("fraction") is not None:
            fwt_frac = float(fwt_dict["fraction"])
            fwt_fail_frac = fwt_frac
        else:
            fwt_frac = 0.0
            fwt_fail_frac = None
        extra.update(
            {
                "compile_ok": bool(metrics.get("compile_ok", False)),
                "sim_ok": bool(metrics.get("sim_ok", False)),
                "cycle_accuracy": round(float(metrics.get("cycle_accuracy") or 0.0), 4),
                "signal_accuracy": round(float(metrics.get("signal_accuracy") or 0.0), 4),
                "first_wrong_transition": fwt_dict,
                "fwt_fraction": round(fwt_frac, 4),
                "fwt_failure_fraction": round(fwt_fail_frac, 4) if fwt_fail_frac is not None else None,
            }
        )

    elif suite_name == "wave29a_cues":
        extra.update(
            {
                "fell_for_shortcut": bool(metrics.get("fell_for_shortcut", False)),
                "cue_family": str(metrics.get("cue_family") or row.get("track") or ""),
            }
        )

    elif suite_name == "wave29a_triplets":
        extra.update(
            {
                "pair_id": str(row.get("pairId") or ""),
                "variant": str(row.get("variant") or ""),
                "representation": str(row.get("representation") or ""),
                "counterfactual_partner_id": str(row.get("counterfactualPartnerId") or ""),
                "representation_partner_id": str(row.get("representationPartnerId") or ""),
            }
        )

    elif suite_name == "wave29b_inspect":
        v_cfg = row.get("verifier") or {}
        max_ic = int(metrics.get("max_inspect_calls", v_cfg.get("max_inspect_calls", 3)))
        ic = int(metrics.get("inspect_calls", tool_calls))
        overruns = int(metrics.get("budget_overruns", 0))
        budget_ok = bool(metrics.get("budget_ok", (overruns == 0 and ic <= max_ic)))
        extra.update(
            {
                "budget_ok": budget_ok,
                "budget_overruns": overruns,
                "inspected_ok": bool(metrics.get("inspected_ok", False)),
                "verifier_passed": bool(metrics.get("verifier_passed", False)) and submitted_final,
                "inspect_calls": ic,
                "successful_inspect_calls": int(metrics.get("successful_inspect_calls", 0)),
                "max_inspect_calls": max_ic,
            }
        )

    elif suite_name == "wave29b_boundary":
        extra.update(
            {
                "exact_trace_match": bool(metrics.get("exact_trace_match", False)),
                "prefix_match_ratio": round(float(metrics.get("prefix_match_ratio") or 0.0), 4),
                "lcs_f1": round(float(metrics.get("lcs_f1") or 0.0), 4),
                "final_ok": bool(metrics.get("final_ok", False)),
            }
        )

    elif suite_name == "wave29c_comp":
        extra.update(
            {
                "compositional_pattern": str(
                    row.get("compositional_pattern") or row.get("subtask") or row.get("track") or ""
                ),
            }
        )

    return extra


# ---------------------------------------------------------------------------
# Strict Episode Evaluation (Single-Turn & Live Multi-Turn Interactive)
# ---------------------------------------------------------------------------


def evaluate_single_turn_row(
    *,
    suite_name: str,
    row: dict[str, Any],
    gold_smoke: bool,
    renderer: Any = None,
    sampler: Any = None,
    stop_seqs: list[Any] | None = None,
    effort: float = 0.5,
    temperature: float = 0.0,
    max_tokens: int = 8192,
    max_ctx: int = 65536,
    enhance_prompts: bool = True,
    allow_state_note: bool = False,
) -> dict[str, Any]:
    """Run one single-turn task through `hydrate_multimodal_messages` + `dispatch_unified_verifier`."""
    tid = str(row.get("id", "unknown"))
    track = str(row.get("track", "unknown"))
    vkind = str((row.get("verifier") or {}).get("kind") or "")
    st = time.monotonic()

    prompt_tokens = 0
    gen_tokens = 0
    think_chars: int | None = None
    loop_top_line_cnt = 0
    truncated = False
    state_note_segments = 1
    budget_checkpoints = 0
    error: str | None = None
    ver: dict[str, Any] = {"passed": False, "score": 0.0, "reason": "not_run"}

    try:
        pmsgs = prompt_messages_for_row(row)
        hydrated = hydrate_multimodal_messages(pmsgs, repo_root=_REPO_ROOT, training=False)

        if gold_smoke:
            gold_turns = gold_assistant_turns(row)
            if not gold_turns:
                error = "missing_gold_assistant_turn"
                ver = {"passed": False, "score": 0.0, "reason": error}
            else:
                thinking, visible = gold_turns[-1]
                think_chars = len((thinking or "").strip())
                gen_tokens = _synthetic_token_count(thinking, visible)
                ver = dispatch_unified_verifier(row, visible)
        else:
            from collections import Counter as _Ctr
            from tinker import types
            from tinker_js.prompt_standards import enhance_messages_prompts
            from tinker_js.state_note import run_state_note_rollout

            if enhance_prompts:
                hydrated = enhance_messages_prompts(hydrated, mode="core", allow_state_note=allow_state_note)
            if allow_state_note:
                sn_res = run_state_note_rollout(
                    sampler,
                    renderer,
                    hydrated,
                    effort=effort,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stop_seqs=stop_seqs or [],
                    max_segments=3,
                    max_ctx=max_ctx,
                    prompt_mode="core",
                )
                segs = sn_res.get("segments") or []
                state_note_segments = max(1, len(segs))
                budget_checkpoints = int(sn_res.get("budget_checkpoints") or 0)
                prompt_tokens = int(segs[0]["prompt_mi"].length) if segs else 0
                gen_tokens = int(sn_res.get("total_gen_tokens") or 0)
                visible = str(sn_res.get("final_visible") or "")
                th_s = str(sn_res.get("final_thinking") or "").strip()
                think_chars = int(sn_res.get("total_think_chars") or len(th_s))
                truncated = bool(sn_res.get("truncated", False))
                # Aggregate worst repetition across ALL segments (not just the final segment!)
                for _seg in segs:
                    _seg_th = str(_seg.get("thinking") or "").strip()
                    if _seg_th:
                        _lines = [" ".join(ln.split()) for ln in _seg_th.splitlines() if len(ln.strip()) >= 12]
                        if _lines:
                            loop_top_line_cnt = max(loop_top_line_cnt, _Ctr(_lines).most_common(1)[0][1])
                if loop_top_line_cnt == 0 and th_s:
                    _lines = [" ".join(ln.split()) for ln in th_s.splitlines() if len(ln.strip()) >= 12]
                    if _lines:
                        loop_top_line_cnt = _Ctr(_lines).most_common(1)[0][1]
                ver = dispatch_unified_verifier(row, visible)
            else:
                prompt_mi = renderer.build_generation_prompt(hydrated, effort=effort)
                prompt_tokens = int(prompt_mi.length)
                avail = max_ctx - prompt_tokens - 16
                if avail < 256:
                    error = f"context_exhausted:{prompt_tokens}"
                    ver = {"passed": False, "score": 0.0, "reason": error}
                else:
                    step_max_toks = min(max_tokens, avail)
                    out = sampler.sample(
                        prompt=prompt_mi,
                        num_samples=1,
                        sampling_params=types.SamplingParams(
                            max_tokens=step_max_toks,
                            temperature=temperature,
                            stop=stop_seqs or [],
                        ),
                    ).result()
                    seq = out.sequences[0]
                    toks = list(seq.tokens)
                    gen_tokens = len(toks)
                    stop_r = str(getattr(seq, "stop_reason", "") or "")
                    truncated = (stop_r in ("length", "max_tokens", "max_length")) or (gen_tokens >= step_max_toks - 16)
                    parsed_msg, _ok = renderer.parse_response(toks)
                    _thinking, visible = extract_tml_thinking_and_text(parsed_msg)
                    th_s = (_thinking or "").strip()
                    think_chars = len(th_s)
                    if th_s:
                        _lines = [" ".join(ln.split()) for ln in th_s.splitlines() if len(ln.strip()) >= 12]
                        if _lines:
                            loop_top_line_cnt = _Ctr(_lines).most_common(1)[0][1]
                    ver = dispatch_unified_verifier(row, visible)
    except Exception as exc:
        error = f"eval_error:{type(exc).__name__}:{exc}"
        ver = {"passed": False, "score": 0.0, "reason": error}

    passed = bool(ver.get("passed")) and (error is None)
    score = _extract_score(ver, passed)
    reason = error or _extract_reason(ver, passed)
    extra = _extract_special_fields(
        suite_name,
        row,
        ver,
        passed=passed,
        submitted_final=True,
        tool_calls=0,
    )

    return {
        "cache_key": f"{suite_name}::{tid}",
        "suite": suite_name,
        "id": tid,
        "track": track,
        "verifier_kind": vkind,
        "execution_mode": "single-turn",
        "env_kind": None,
        "passed": passed,
        "score": round(score, 4),
        "reason": reason,
        "submitted_final": True,
        "turns": 1,
        "tool_calls": 0,
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens,
        "truncated": truncated,
        "state_note_segments": state_note_segments,
        "budget_checkpoints": budget_checkpoints,
        "think_chars": think_chars,
        "loop_top_line_cnt": loop_top_line_cnt,
        "error": error,
        "extra": extra,
        "elapsed_s": round(time.monotonic() - st, 2),
    }


def evaluate_interactive_row(
    *,
    suite_name: str,
    row: dict[str, Any],
    gold_smoke: bool,
    max_turns: int = 5,
    renderer: Any = None,
    sampler: Any = None,
    stop_seqs: list[Any] | None = None,
    effort: float = 0.5,
    temperature: float = 0.0,
    max_tokens: int = 8192,
    max_ctx: int = 65536,
    custom_turns: list[tuple[str | None, str]] | None = None,
    enhance_prompts: bool = True,
    allow_state_note: bool = False,
    repo_context: str = "stored",
    repo_store: Path | None = None,
) -> dict[str, Any]:
    """Run one live multi-turn interactive episode via `create_interactive_env`.

    Enforces the STRICT final-submission rule:
      Ending on `<tool_call>` at `max_turns` NEVER counts as passed!
    """
    tid = str(row.get("id", "unknown"))
    track = str(row.get("track", "unknown"))
    vkind = str((row.get("verifier") or {}).get("kind") or "")
    env_kind = classify_interactive_env(row)
    st = time.monotonic()

    prompt_tokens = 0
    total_gen_tokens = 0
    turns_trace: list[dict[str, Any]] = []
    last_metrics: dict[str, Any] = {}
    error: str | None = None

    scripted_turns: list[tuple[str | None, str]] | None = custom_turns
    if scripted_turns is None and gold_smoke:
        scripted_turns = gold_assistant_turns(row)

    try:
        with tempfile.TemporaryDirectory(prefix=f"w2629_{suite_name}_") as td:
            env_obj = create_interactive_env(
                row,
                artifact_dir=Path(td),
                max_turns=max_turns,
                repo_context=repo_context, repo_store=repo_store,
                obs_role="tool",
            )
            env_ctx = env_obj if hasattr(env_obj, "__enter__") else contextlib.nullcontext(env_obj)
            with env_ctx as env:
                turn_idx = 0
                while not env.done:
                    hydrated = hydrate_multimodal_messages(env.messages, repo_root=_REPO_ROOT, training=False)

                    if scripted_turns is not None:
                        if turn_idx >= len(scripted_turns):
                            error = "scripted_turns_exhausted_before_done"
                            break
                        thinking, visible = scripted_turns[turn_idx]
                        turn_idx += 1
                        step_toks = _synthetic_token_count(thinking, visible)
                        total_gen_tokens += step_toks
                    else:
                        from tinker import types
                        from tinker_js.prompt_standards import enhance_messages_prompts

                        if enhance_prompts:
                            hydrated = enhance_messages_prompts(hydrated, mode="core", allow_state_note=False)
                        prompt_mi = renderer.build_generation_prompt(hydrated, effort=effort)
                        prompt_len = int(prompt_mi.length)
                        avail = max_ctx - prompt_len - 16
                        if avail < min(768, max_tokens) and env_kind == "large_repo_loop" and env.compact_for_budget():
                            continue
                        prompt_tokens += prompt_len
                        if avail < 256:
                            error = f"context_exhausted:{prompt_len}"
                            break
                        step_max_toks = min(max_tokens, avail)
                        out = sampler.sample(
                            prompt=prompt_mi,
                            num_samples=1,
                            sampling_params=types.SamplingParams(
                                max_tokens=step_max_toks,
                                temperature=temperature,
                                stop=stop_seqs or [],
                            ),
                        ).result()
                        seq = out.sequences[0]
                        toks = list(seq.tokens)
                        step_toks = len(toks)
                        total_gen_tokens += step_toks
                        parsed_msg, _ok = renderer.parse_response(toks)
                        thinking, visible = extract_tml_thinking_and_text(parsed_msg)

                    step_res = env.step(visible, thinking=thinking)
                    step_metrics = dict(getattr(step_res, "metrics", None) or {})
                    step_tool_res = dict(getattr(step_res, "tool_result", None) or {})
                    score_here = float(
                        step_metrics.get("score", step_tool_res.get("score", getattr(step_res, "reward", 0.0)))
                    )
                    last_metrics = step_metrics or step_tool_res
                    if env_kind == "large_repo_loop":
                        last_metrics.update(env.navigation_metrics())
                    turns_trace.append(
                        {
                            "turn": int(step_res.turn),
                            "is_tool_call": bool(step_res.is_tool_call),
                            "tool_name": getattr(step_res, "tool_name", None),
                            "passed": bool(step_res.passed),
                            "score": round(score_here, 4),
                            "gen_tokens": step_toks,
                            "error": step_tool_res.get("error") or step_metrics.get("error"),
                        }
                    )
    except Exception as exc:
        error = f"interactive_error:{type(exc).__name__}:{exc}"

    # STRICT final submission rule: ending on `<tool_call>` at max_turns NEVER counts as passed!
    submitted_final = bool(turns_trace) and (not bool(turns_trace[-1]["is_tool_call"]))
    last_passed = bool(turns_trace[-1]["passed"]) if turns_trace else False
    passed = bool(last_passed and submitted_final and (error is None))

    turn1_score = float(turns_trace[0]["score"]) if turns_trace else 0.0
    turn1_passed = bool(turns_trace[0]["passed"]) and (not bool(turns_trace[0]["is_tool_call"])) if turns_trace else False
    last_turn_score = float(turns_trace[-1]["score"]) if turns_trace else 0.0
    final_score = last_turn_score if submitted_final else 0.0
    best_score = max((float(t["score"]) for t in turns_trace), default=0.0)
    any_passed = any(bool(t["passed"]) for t in turns_trace)
    tool_calls = sum(1 for t in turns_trace if t["is_tool_call"])

    if error:
        reason = error
    elif not submitted_final:
        reason = str(last_metrics.get("reason") or "no_final_submission_at_max_turns")
    else:
        reason = _extract_reason(last_metrics, passed)

    extra = _extract_special_fields(
        suite_name,
        row,
        last_metrics,
        passed=passed,
        submitted_final=submitted_final,
        tool_calls=tool_calls,
    )
    if env_kind == "large_repo_loop":
        for key in ("context_resets", "read_calls", "read_observation_bytes", "candidate_sha256", "read_files", "edited_files",
                    "artifact", "binary_bytes", "binary_sha256", "verified_cases", "run_seconds", "source_sha256"):
            if key in last_metrics:
                extra[key] = last_metrics[key]
    extra.update(
        {
            "final_tool_passed": last_passed,
            "turn1_passed": turn1_passed,
            "turn1_score": round(turn1_score, 4),
            "last_turn_score": round(last_turn_score, 4),
            "best_score": round(best_score, 4),
            "any_passed": any_passed,
            "lift": round(final_score - turn1_score, 4),
        }
    )

    return {
        "cache_key": f"{suite_name}::{tid}",
        "suite": suite_name,
        "id": tid,
        "track": track,
        "verifier_kind": vkind,
        "execution_mode": "interactive",
        "env_kind": env_kind,
        "passed": passed,
        "score": round(final_score, 4),
        "reason": reason,
        "submitted_final": submitted_final,
        "turns": len(turns_trace),
        "tool_calls": tool_calls,
        "prompt_tokens": prompt_tokens,
        "gen_tokens": total_gen_tokens,
        "error": error,
        "trace": turns_trace,
        "extra": extra,
        "elapsed_s": round(time.monotonic() - st, 2),
    }


# ---------------------------------------------------------------------------
# Aggregation & Scoreboard Formatting
# ---------------------------------------------------------------------------


def _aggregate_bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    passed = sum(1 for r in records if r.get("passed"))
    errors = sum(1 for r in records if r.get("error"))
    tot_tokens = sum(int(r.get("gen_tokens") or 0) for r in records)
    acc = passed / n if n > 0 else 0.0
    mean_tokens = tot_tokens / n if n > 0 else 0.0
    tpvs = (tot_tokens / passed) if passed > 0 else None
    mean_score = float(np.mean([float(r.get("score") or 0.0) for r in records])) if n > 0 else 0.0
    return {
        "count": n,
        "passed": passed,
        "errors": errors,
        "accuracy": round(acc, 4),
        "mean_score": round(mean_score, 4),
        "total_tokens": tot_tokens,
        "mean_tokens": round(mean_tokens, 1),
        "tokens_per_verified_success": round(tpvs, 1) if tpvs is not None else None,
    }


def _agg_wave29a_cues(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _one(rs: list[dict[str, Any]]) -> dict[str, Any]:
        base = _aggregate_bucket(rs)
        n = max(1, len(rs))
        shortcut_cnt = sum(1 for r in rs if (r.get("extra") or {}).get("fell_for_shortcut"))
        other_fail = sum(
            1 for r in rs if (not r.get("passed")) and (not (r.get("extra") or {}).get("fell_for_shortcut"))
        )
        return {
            **base,
            "fell_for_shortcut_count": shortcut_cnt,
            "fell_for_shortcut_rate": round(shortcut_cnt / n, 4),
            "other_failure_count": other_fail,
            "other_failure_rate": round(other_fail / n, 4),
        }

    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        fam = str((r.get("extra") or {}).get("cue_family") or r.get("track") or "unknown")
        by_fam.setdefault(fam, []).append(r)

    return {
        "overall": _one(records),
        "by_cue_family": {k: _one(v) for k, v in sorted(by_fam.items())},
    }


def _agg_wave29a_triplets(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _one(rs: list[dict[str, Any]]) -> dict[str, Any]:
        base = _aggregate_bucket(rs)
        by_pair: dict[str, list[dict[str, Any]]] = {}
        for r in rs:
            pid = str((r.get("extra") or {}).get("pair_id") or "")
            if pid:
                by_pair.setdefault(pid, []).append(r)
        complete_pairs = 0
        both_passed = 0
        exactly_one_passed = 0
        both_failed = 0
        incomplete_pairs = 0
        for _pid, members in by_pair.items():
            variants = {str((m.get("extra") or {}).get("variant") or "") for m in members}
            is_complete = len(members) >= 2 and ({"A", "B"}.issubset(variants) or len(members) == 2)
            if not is_complete:
                incomplete_pairs += 1
                continue
            complete_pairs += 1
            n_pass = sum(1 for m in members if m.get("passed"))
            if n_pass == len(members):
                both_passed += 1
            elif n_pass == 0:
                both_failed += 1
            else:
                exactly_one_passed += 1
        pair_acc = round(both_passed / complete_pairs, 4) if complete_pairs > 0 else None
        return {
            **base,
            "complete_pairs": complete_pairs,
            "causal_pairs_passed": both_passed,
            "causal_pair_accuracy": pair_acc,
            "exactly_one_passed": exactly_one_passed,
            "both_failed": both_failed,
            "incomplete_pairs": incomplete_pairs,
        }

    by_track: dict[str, list[dict[str, Any]]] = {}
    by_rep: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_track.setdefault(str(r.get("track") or "unknown"), []).append(r)
        rep = str((r.get("extra") or {}).get("representation") or "unknown")
        by_rep.setdefault(rep, []).append(r)

    return {
        "overall": _one(records),
        "by_track": {k: _one(v) for k, v in sorted(by_track.items())},
        "by_representation": {k: _one(v) for k, v in sorted(by_rep.items())},
    }


def _agg_wave29b_inspect(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _one(rs: list[dict[str, Any]]) -> dict[str, Any]:
        base = _aggregate_bucket(rs)
        n = max(1, len(rs))
        sub_ok = sum(1 for r in rs if r.get("submitted_final"))
        budget_ok = sum(1 for r in rs if (r.get("extra") or {}).get("budget_ok"))
        insp_ok = sum(1 for r in rs if (r.get("extra") or {}).get("inspected_ok"))
        ver_ok = sum(1 for r in rs if (r.get("extra") or {}).get("verifier_passed"))
        ic_vals = [int((r.get("extra") or {}).get("inspect_calls", r.get("tool_calls", 0))) for r in rs]
        sic_vals = [int((r.get("extra") or {}).get("successful_inspect_calls", 0)) for r in rs]
        ov_vals = [int((r.get("extra") or {}).get("budget_overruns", 0)) for r in rs]
        turns_vals = [int(r.get("turns") or 0) for r in rs]
        return {
            **base,
            "pass_rate": base["accuracy"],
            "submitted_final_rate": round(sub_ok / n, 4),
            "verifier_pass_rate": round(ver_ok / n, 4),
            "budget_ok_count": budget_ok,
            "budget_ok_rate": round(budget_ok / n, 4),
            "inspected_ok_rate": round(insp_ok / n, 4),
            "mean_inspect_calls": round(float(np.mean(ic_vals)) if rs else 0.0, 2),
            "mean_successful_inspect_calls": round(float(np.mean(sic_vals)) if rs else 0.0, 2),
            "mean_budget_overruns": round(float(np.mean(ov_vals)) if rs else 0.0, 2),
            "mean_turns": round(float(np.mean(turns_vals)) if rs else 0.0, 2),
        }

    by_track: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_track.setdefault(str(r.get("track") or "unknown"), []).append(r)

    return {
        "overall": _one(records),
        "by_track": {k: _one(v) for k, v in sorted(by_track.items())},
    }


def _agg_wave29b_boundary(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _one(rs: list[dict[str, Any]]) -> dict[str, Any]:
        base = _aggregate_bucket(rs)
        n = max(1, len(rs))
        exact_cnt = sum(1 for r in rs if (r.get("extra") or {}).get("exact_trace_match"))
        final_cnt = sum(1 for r in rs if (r.get("extra") or {}).get("final_ok"))
        pref_vals = [float((r.get("extra") or {}).get("prefix_match_ratio") or 0.0) for r in rs]
        lcs_vals = [float((r.get("extra") or {}).get("lcs_f1") or 0.0) for r in rs]
        return {
            **base,
            "exact_trace_match_count": exact_cnt,
            "exact_trace_match": round(exact_cnt / n, 4),
            "mean_prefix_match_ratio": round(float(np.mean(pref_vals)) if rs else 0.0, 4),
            "mean_lcs_f1": round(float(np.mean(lcs_vals)) if rs else 0.0, 4),
            "final_ok_count": final_cnt,
            "final_ok_rate": round(final_cnt / n, 4),
        }

    by_track: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_track.setdefault(str(r.get("track") or "unknown"), []).append(r)

    return {
        "overall": _one(records),
        "by_track": {k: _one(v) for k, v in sorted(by_track.items())},
    }


def _agg_wave28e_fwt(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _one(rs: list[dict[str, Any]]) -> dict[str, Any]:
        base = _aggregate_bucket(rs)
        n = max(1, len(rs))
        fwt_vals = [float((r.get("extra") or {}).get("fwt_fraction", 1.0 if r.get("passed") else 0.0)) for r in rs]
        fail_fwts = [
            float((r.get("extra") or {})["fwt_failure_fraction"])
            for r in rs
            if (r.get("extra") or {}).get("fwt_failure_fraction") is not None
        ]
        comp_ok = sum(1 for r in rs if (r.get("extra") or {}).get("compile_ok"))
        sim_ok = sum(1 for r in rs if (r.get("extra") or {}).get("sim_ok"))
        cyc_vals = [float((r.get("extra") or {}).get("cycle_accuracy") or 0.0) for r in rs]
        sig_vals = [float((r.get("extra") or {}).get("signal_accuracy") or 0.0) for r in rs]
        return {
            **base,
            "fwt_mean_fraction": round(float(np.mean(fwt_vals)) if rs else 0.0, 4),
            "fwt_failure_count": len(fail_fwts),
            "fwt_failure_mean_fraction": round(float(np.mean(fail_fwts)), 4) if fail_fwts else None,
            "compile_ok_rate": round(comp_ok / n, 4),
            "sim_ok_rate": round(sim_ok / n, 4),
            "mean_cycle_accuracy": round(float(np.mean(cyc_vals)) if rs else 0.0, 4),
            "mean_signal_accuracy": round(float(np.mean(sig_vals)) if rs else 0.0, 4),
        }

    by_track: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_track.setdefault(str(r.get("track") or "unknown"), []).append(r)

    return {
        "overall": _one(records),
        "by_track": {k: _one(v) for k, v in sorted(by_track.items())},
    }


def _agg_wave29c_comp(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_pat: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        pat = str((r.get("extra") or {}).get("compositional_pattern") or r.get("track") or "unknown")
        by_pat.setdefault(pat, []).append(r)
    out_pat: dict[str, Any] = {}
    for pat, rs in sorted(by_pat.items()):
        agg = _aggregate_bucket(rs)
        agg["track"] = str(rs[0].get("track") or "")
        out_pat[pat] = agg
    return {
        "overall": _aggregate_bucket(records),
        "by_compositional_pattern": out_pat,
    }


def _agg_interactive_loops(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _one(rs: list[dict[str, Any]]) -> dict[str, Any]:
        base = _aggregate_bucket(rs)
        n = max(1, len(rs))
        sub_ok = sum(1 for r in rs if r.get("submitted_final"))
        t1_ok = sum(1 for r in rs if (r.get("extra") or {}).get("turn1_passed"))
        any_ok = sum(1 for r in rs if (r.get("extra") or {}).get("any_passed"))
        tool_used = sum(1 for r in rs if int(r.get("tool_calls") or 0) > 0)
        lifts = [float((r.get("extra") or {}).get("lift") or 0.0) for r in rs]
        turns = [int(r.get("turns") or 0) for r in rs]
        tcalls = [int(r.get("tool_calls") or 0) for r in rs]
        return {
            **base,
            "submitted_final_rate": round(sub_ok / n, 4),
            "turn1_pass_rate": round(t1_ok / n, 4),
            "final_pass_rate": base["accuracy"],
            "any_pass_rate": round(any_ok / n, 4),
            "tool_use_rate": round(tool_used / n, 4),
            "mean_lift": round(float(np.mean(lifts)) if rs else 0.0, 4),
            "mean_turns": round(float(np.mean(turns)) if rs else 0.0, 2),
            "mean_tool_calls": round(float(np.mean(tcalls)) if rs else 0.0, 2),
        }

    by_suite: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_suite.setdefault(str(r.get("suite") or "unknown"), []).append(r)

    return {
        "overall": _one(records),
        "by_suite": {k: _one(v) for k, v in sorted(by_suite.items())},
    }


def _fmt_pct(v: float | None) -> str:
    return f"{v * 100:.1f}%" if v is not None else "N/A"


def _fmt_num(v: float | None, decimals: int = 1) -> str:
    return f"{v:.{decimals}f}" if v is not None else "N/A"


def build_summary_and_markdown(
    *,
    records: list[dict[str, Any]],
    selected_suites: list[str],
    suite_sha256s: dict[str, str],
    label: str,
    model: str,
    checkpoint: str | None,
    elapsed_seconds: float,
    protocol: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    overall = _aggregate_bucket(records)

    by_suite_records: dict[str, list[dict[str, Any]]] = {s: [] for s in selected_suites}
    for r in records:
        by_suite_records.setdefault(str(r["suite"]), []).append(r)

    # Special metrics
    special_metrics: dict[str, Any] = {}
    if by_suite_records.get("wave29a_cues"):
        special_metrics["wave29a_cues"] = _agg_wave29a_cues(by_suite_records["wave29a_cues"])
    if by_suite_records.get("wave29a_triplets"):
        special_metrics["wave29a_triplets"] = _agg_wave29a_triplets(by_suite_records["wave29a_triplets"])
    if by_suite_records.get("wave29b_inspect"):
        special_metrics["wave29b_inspect"] = _agg_wave29b_inspect(by_suite_records["wave29b_inspect"])
    if by_suite_records.get("wave29b_boundary"):
        special_metrics["wave29b_boundary"] = _agg_wave29b_boundary(by_suite_records["wave29b_boundary"])
    if by_suite_records.get("wave28e"):
        special_metrics["wave28e_fwt"] = _agg_wave28e_fwt(by_suite_records["wave28e"])
    if by_suite_records.get("wave29c_comp"):
        special_metrics["wave29c_comp"] = _agg_wave29c_comp(by_suite_records["wave29c_comp"])

    interactive_recs = [r for r in records if r.get("execution_mode") == "interactive"]
    if interactive_recs:
        special_metrics["interactive_loops"] = _agg_interactive_loops(interactive_recs)

    # Per-suite summary
    by_suite: dict[str, Any] = {}
    for s in selected_suites:
        rs = by_suite_records.get(s, [])
        agg = _aggregate_bucket(rs)
        n_inter = sum(1 for r in rs if r.get("execution_mode") == "interactive")
        n_single = len(rs) - n_inter
        exec_label = (
            "interactive"
            if n_inter > 0 and n_single == 0
            else ("hybrid" if n_inter > 0 and n_single > 0 else "single-turn")
        )
        agg["execution_mode"] = exec_label
        agg["interactive_count"] = n_inter
        agg["single_turn_count"] = n_single
        agg["sha256"] = suite_sha256s.get(s)
        by_suite[s] = agg

    # Per-track summary
    by_track_records: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        by_track_records.setdefault((str(r["suite"]), str(r["track"])), []).append(r)

    by_track: dict[str, Any] = {}
    for s in selected_suites:
        tracks_for_s = sorted(t for (sn, t) in by_track_records if sn == s)
        for tr in tracks_for_s:
            rs = by_track_records[(s, tr)]
            agg = _aggregate_bucket(rs)
            agg["suite"] = s
            agg["track"] = tr
            by_track[f"{s}/{tr}"] = agg

    summary = {
        "schema": "wave26-29-suite/eval-summary/v1",
        "label": label,
        "model": model,
        "checkpoint": checkpoint,
        "mode": protocol["mode"],
        "elapsed_seconds": round(elapsed_seconds, 2),
        "protocol": protocol,
        "overall": overall,
        "by_suite": by_suite,
        "by_track": by_track,
        "special_metrics": special_metrics,
    }

    # Helper for one-line highlight in the main per-suite table
    def _suite_highlight(s: str) -> str:
        if s == "wave29a_cues" and "wave29a_cues" in special_metrics:
            ov = special_metrics["wave29a_cues"]["overall"]
            return f"shortcut={_fmt_pct(ov['fell_for_shortcut_rate'])}"
        if s == "wave29a_triplets" and "wave29a_triplets" in special_metrics:
            ov = special_metrics["wave29a_triplets"]["overall"]
            return f"pair_acc={_fmt_pct(ov['causal_pair_accuracy'])} ({ov['causal_pairs_passed']}/{ov['complete_pairs']})"
        if s == "wave29b_inspect" and "wave29b_inspect" in special_metrics:
            ov = special_metrics["wave29b_inspect"]["overall"]
            return f"budget_ok={_fmt_pct(ov['budget_ok_rate'])}, calls={_fmt_num(ov['mean_inspect_calls'], 2)}"
        if s == "wave29b_boundary" and "wave29b_boundary" in special_metrics:
            ov = special_metrics["wave29b_boundary"]["overall"]
            return (
                f"exact={_fmt_pct(ov['exact_trace_match'])}, "
                f"pref={_fmt_num(ov['mean_prefix_match_ratio'], 3)}, lcs={_fmt_num(ov['mean_lcs_f1'], 3)}"
            )
        if s == "wave28e" and "wave28e_fwt" in special_metrics:
            ov = special_metrics["wave28e_fwt"]["overall"]
            return f"fwt={_fmt_num(ov['fwt_mean_fraction'], 3)}"
        if s == "wave29c_comp" and "wave29c_comp" in special_metrics:
            n_pat = len(special_metrics["wave29c_comp"]["by_compositional_pattern"])
            return f"{n_pat} patterns"
        return "-"

    lines: list[str] = [
        f"# Wave 26–29 Held-Out Suite Scoreboard — `{label}`",
        "",
        f"- **Model**: `{model}`",
        f"- **Checkpoint**: `{checkpoint or ('(gold-smoke)' if protocol.get('gold_smoke') else '(base)')}`",
        f"- **Protocol**: `mode={protocol['mode']}`, `effort={protocol['effort']}`, "
        f"`temp={protocol['temperature']}`, `max_tokens={protocol['max_tokens']}`, "
        f"`max_turns={protocol['max_turns']}`, `suites={len(selected_suites)}`",
        f"- **Overall**: `{overall['passed']}/{overall['count']}` verified (**{_fmt_pct(overall['accuracy'])}**) | "
        f"**Mean Score**: `{_fmt_num(overall['mean_score'], 4)}` | "
        f"**Mean Tokens**: `{_fmt_num(overall['mean_tokens'])}` | "
        f"**Tokens / Verified Success**: `{_fmt_num(overall['tokens_per_verified_success'])}` | "
        f"**Elapsed**: `{elapsed_seconds:.1f}s`",
        "",
        "## Per-Suite Summary",
        "",
        "| Suite | Exec Mode | Passed | Accuracy | Mean Score | Mean Tokens | Tokens / Verified Success | Special Highlight |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for s in selected_suites:
        st_agg = by_suite[s]
        lines.append(
            f"| `{s}` | `{st_agg['execution_mode']}` | {st_agg['passed']}/{st_agg['count']} | "
            f"{_fmt_pct(st_agg['accuracy'])} | {_fmt_num(st_agg['mean_score'], 4)} | "
            f"{_fmt_num(st_agg['mean_tokens'])} | {_fmt_num(st_agg['tokens_per_verified_success'])} | "
            f"{_suite_highlight(s)} |"
        )
    lines.append(
        f"| **OVERALL** | `{protocol['mode']}` | **{overall['passed']}/{overall['count']}** | "
        f"**{_fmt_pct(overall['accuracy'])}** | **{_fmt_num(overall['mean_score'], 4)}** | "
        f"**{_fmt_num(overall['mean_tokens'])}** | **{_fmt_num(overall['tokens_per_verified_success'])}** | - |"
    )

    lines.extend(
        [
            "",
            "## Per-Track Breakdown",
            "",
            "| Suite | Track | Passed | Accuracy | Mean Score | Mean Tokens | Tokens / Verified Success |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for key, tr_agg in by_track.items():
        lines.append(
            f"| `{tr_agg['suite']}` | `{tr_agg['track']}` | {tr_agg['passed']}/{tr_agg['count']} | "
            f"{_fmt_pct(tr_agg['accuracy'])} | {_fmt_num(tr_agg['mean_score'], 4)} | "
            f"{_fmt_num(tr_agg['mean_tokens'])} | {_fmt_num(tr_agg['tokens_per_verified_success'])} |"
        )

    # --- Special Metrics Tables ---
    if "wave29a_cues" in special_metrics:
        sm = special_metrics["wave29a_cues"]
        ov = sm["overall"]
        lines.extend(
            [
                "",
                "## Special Metrics — Wave 29A Counterfactual Cues (`fell_for_shortcut`)",
                "",
                "| Cue Family | Passed | Accuracy | Fell For Shortcut | Shortcut Rate | Other Failure Rate |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for fam, m in sm["by_cue_family"].items():
            lines.append(
                f"| `{fam}` | {m['passed']}/{m['count']} | {_fmt_pct(m['accuracy'])} | "
                f"{m['fell_for_shortcut_count']}/{m['count']} | {_fmt_pct(m['fell_for_shortcut_rate'])} | "
                f"{_fmt_pct(m['other_failure_rate'])} |"
            )
        lines.append(
            f"| **OVERALL** | **{ov['passed']}/{ov['count']}** | **{_fmt_pct(ov['accuracy'])}** | "
            f"**{ov['fell_for_shortcut_count']}/{ov['count']}** | **{_fmt_pct(ov['fell_for_shortcut_rate'])}** | "
            f"{_fmt_pct(ov['other_failure_rate'])} |"
        )

    if "wave29a_triplets" in special_metrics:
        sm = special_metrics["wave29a_triplets"]
        ov = sm["overall"]
        lines.extend(
            [
                "",
                "## Special Metrics — Wave 29A Counterfactual Triplets (Strict `causal_pair_accuracy`)",
                "",
                "| Track | Row Acc | Complete `(A,B)` Pairs | Both Passed | Strict `causal_pair_accuracy` | Only 1 Passed | Both Failed |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for tr, m in sm["by_track"].items():
            lines.append(
                f"| `{tr}` | {_fmt_pct(m['accuracy'])} | {m['complete_pairs']} | {m['causal_pairs_passed']} | "
                f"**{_fmt_pct(m['causal_pair_accuracy'])}** | {m['exactly_one_passed']} | {m['both_failed']} |"
            )
        lines.append(
            f"| **OVERALL** | **{_fmt_pct(ov['accuracy'])}** | **{ov['complete_pairs']}** | "
            f"**{ov['causal_pairs_passed']}** | **{_fmt_pct(ov['causal_pair_accuracy'])}** | "
            f"{ov['exactly_one_passed']} | {ov['both_failed']} |"
        )

    if "wave29b_inspect" in special_metrics:
        sm = special_metrics["wave29b_inspect"]
        ov = sm["overall"]
        lines.extend(
            [
                "",
                "## Special Metrics — Wave 29B Active Inspection (`InspectLoopEnv`)",
                "",
                "| Track | Passed | Pass Rate | Submitted Final | `budget_ok_rate` | `mean_inspect_calls` | Mean Turns |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for tr, m in sm["by_track"].items():
            lines.append(
                f"| `{tr}` | {m['passed']}/{m['count']} | {_fmt_pct(m['pass_rate'])} | "
                f"{_fmt_pct(m['submitted_final_rate'])} | {_fmt_pct(m['budget_ok_rate'])} | "
                f"{_fmt_num(m['mean_inspect_calls'], 2)} | {_fmt_num(m['mean_turns'], 2)} |"
            )
        lines.append(
            f"| **OVERALL** | **{ov['passed']}/{ov['count']}** | **{_fmt_pct(ov['pass_rate'])}** | "
            f"{_fmt_pct(ov['submitted_final_rate'])} | **{_fmt_pct(ov['budget_ok_rate'])}** | "
            f"**{_fmt_num(ov['mean_inspect_calls'], 2)}** | {_fmt_num(ov['mean_turns'], 2)} |"
        )

    if "wave29b_boundary" in special_metrics:
        sm = special_metrics["wave29b_boundary"]
        ov = sm["overall"]
        lines.extend(
            [
                "",
                "## Special Metrics — Wave 29B Boundary Checkpoints",
                "",
                "| Track | Passed | `exact_trace_match` | `mean_prefix_match_ratio` | `mean_lcs_f1` | `final_ok_rate` |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for tr, m in sm["by_track"].items():
            lines.append(
                f"| `{tr}` | {m['passed']}/{m['count']} | {_fmt_pct(m['exact_trace_match'])} | "
                f"{_fmt_num(m['mean_prefix_match_ratio'], 4)} | {_fmt_num(m['mean_lcs_f1'], 4)} | "
                f"{_fmt_pct(m['final_ok_rate'])} |"
            )
        lines.append(
            f"| **OVERALL** | **{ov['passed']}/{ov['count']}** | **{_fmt_pct(ov['exact_trace_match'])}** | "
            f"**{_fmt_num(ov['mean_prefix_match_ratio'], 4)}** | **{_fmt_num(ov['mean_lcs_f1'], 4)}** | "
            f"**{_fmt_pct(ov['final_ok_rate'])}** |"
        )

    if "wave28e_fwt" in special_metrics:
        sm = special_metrics["wave28e_fwt"]
        ov = sm["overall"]
        lines.extend(
            [
                "",
                "## Special Metrics — Wave 28E Verilog RTL (`fwt_mean_fraction`)",
                "",
                "| Track | Passed | Accuracy | `fwt_mean_fraction` | Failure FWT Mean | Compile OK | Sim OK | Mean Cycle Acc |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for tr, m in sm["by_track"].items():
            lines.append(
                f"| `{tr}` | {m['passed']}/{m['count']} | {_fmt_pct(m['accuracy'])} | "
                f"**{_fmt_num(m['fwt_mean_fraction'], 4)}** | {_fmt_num(m['fwt_failure_mean_fraction'], 4)} | "
                f"{_fmt_pct(m['compile_ok_rate'])} | {_fmt_pct(m['sim_ok_rate'])} | "
                f"{_fmt_pct(m['mean_cycle_accuracy'])} |"
            )
        lines.append(
            f"| **OVERALL** | **{ov['passed']}/{ov['count']}** | **{_fmt_pct(ov['accuracy'])}** | "
            f"**{_fmt_num(ov['fwt_mean_fraction'], 4)}** | {_fmt_num(ov['fwt_failure_mean_fraction'], 4)} | "
            f"{_fmt_pct(ov['compile_ok_rate'])} | {_fmt_pct(ov['sim_ok_rate'])} | "
            f"{_fmt_pct(ov['mean_cycle_accuracy'])} |"
        )

    if "wave29c_comp" in special_metrics:
        sm = special_metrics["wave29c_comp"]
        ov = sm["overall"]
        lines.extend(
            [
                "",
                "## Special Metrics — Wave 29C Compositional Workflows (By Pattern)",
                "",
                "| Compositional Pattern | Track | Passed | Accuracy | Mean Score | Mean Tokens | Tokens / Verified Success |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for pat, m in sm["by_compositional_pattern"].items():
            lines.append(
                f"| `{pat}` | `{m['track']}` | {m['passed']}/{m['count']} | {_fmt_pct(m['accuracy'])} | "
                f"{_fmt_num(m['mean_score'], 4)} | {_fmt_num(m['mean_tokens'])} | "
                f"{_fmt_num(m['tokens_per_verified_success'])} |"
            )
        lines.append(
            f"| **OVERALL** | - | **{ov['passed']}/{ov['count']}** | **{_fmt_pct(ov['accuracy'])}** | "
            f"**{_fmt_num(ov['mean_score'], 4)}** | **{_fmt_num(ov['mean_tokens'])}** | "
            f"**{_fmt_num(ov['tokens_per_verified_success'])}** |"
        )

    if "interactive_loops" in special_metrics:
        sm = special_metrics["interactive_loops"]
        ov = sm["overall"]
        lines.extend(
            [
                "",
                "## Special Metrics — Interactive Multi-Turn Loops (Strict Final Submission)",
                "",
                "| Suite | Tasks | Submitted Final | Turn-1 Pass | Final Pass | Any Pass | Tool Use | Mean Lift | Mean Turns |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sn, m in sm["by_suite"].items():
            lines.append(
                f"| `{sn}` | {m['count']} | {_fmt_pct(m['submitted_final_rate'])} | "
                f"{_fmt_pct(m['turn1_pass_rate'])} | **{_fmt_pct(m['final_pass_rate'])}** | "
                f"{_fmt_pct(m['any_pass_rate'])} | {_fmt_pct(m['tool_use_rate'])} | "
                f"{m['mean_lift']:+.4f} | {_fmt_num(m['mean_turns'], 2)} |"
            )
        lines.append(
            f"| **OVERALL** | **{ov['count']}** | **{_fmt_pct(ov['submitted_final_rate'])}** | "
            f"{_fmt_pct(ov['turn1_pass_rate'])} | **{_fmt_pct(ov['final_pass_rate'])}** | "
            f"{_fmt_pct(ov['any_pass_rate'])} | {_fmt_pct(ov['tool_use_rate'])} | "
            f"{ov['mean_lift']:+.4f} | {_fmt_num(ov['mean_turns'], 2)} |"
        )

    return summary, "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Protocol-Locked Evaluator Driver
# ---------------------------------------------------------------------------


def _runner_digest() -> str:
    """Identify local grader/prompt code, including uncommitted changes."""
    digest = hashlib.sha256()
    for pattern in ("tools/*.py", "tools/*.mjs", "tools/lm_pseudo/*.mjs", "tools/universal_ir/*.mjs", "tools/interpreter_encoder/**/*.mjs", "training/tinker*/*.py", "src/**/*.js",
                    "training/uv.lock", "package-lock.json"):
        for path in sorted(_REPO_ROOT.glob(pattern)):
            digest.update(str(path.relative_to(_REPO_ROOT)).encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    digest.update(sys.version.encode())
    return digest.hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(text)
            out.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def evaluate_wave26_29_suite(
    *,
    model: str = DEFAULT_MODEL,
    checkpoint: str | None = None,
    suites: str | list[str] | tuple[str, ...] = "all",
    mode: str = "auto",
    effort: float = 0.5,
    temperature: float = 0.0,
    max_tokens: int = 8192,
    max_turns: int = 5,
    max_ctx: int = 65536,
    limit_per_suite: int = 0,
    concurrency: int = 4,
    output_dir: Path,
    label: str = "wave26-29-suite",
    resume: bool = False,
    gold_smoke: bool = False,
    enhance_prompts: bool = True,
    allow_state_note: bool = False,
    repo_context: str = "stored",
) -> dict[str, Any]:
    selected_suites = parse_suites_arg(suites)
    norm_mode = normalize_mode(mode)

    suite_sha256s: dict[str, str] = {}
    suite_paths: dict[str, str] = {}
    suite_max_tokens: dict[str, int] = {
        sname: effective_max_tokens_for_suite(sname, max_tokens) for sname in selected_suites
    }
    tasks: list[tuple[str, dict[str, Any]]] = []
    for sname in selected_suites:
        spec = SUITE_BY_NAME[sname]
        if not spec.path.is_file():
            raise FileNotFoundError(f"Missing eval split for suite `{sname}`: {spec.path}")
        raw_bytes = spec.path.read_bytes()
        suite_sha256s[sname] = hashlib.sha256(raw_bytes).hexdigest()
        suite_paths[sname] = str(spec.path)
        rows = [json.loads(ln) for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
        if sname in ("wave49", "wave51"):
            rows = [r for r in rows if not isinstance(r.get("task"), dict)]
        if limit_per_suite > 0:
            rows = select_stratified_rows(
                rows,
                limit_per_suite,
                preserve_pairs=(sname == "wave29a_triplets"),
            )
        for r in rows:
            tasks.append((sname, r))

    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / "results.jsonl"
    config_file = output_dir / "run_config.json"

    run_protocol: dict[str, Any] = {
        "model": str(model),
        "checkpoint": checkpoint,
        "suites": list(selected_suites),
        "suite_sha256s": suite_sha256s,
        "effort": float(effort),
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "suite_max_tokens": suite_max_tokens,
        "max_turns": int(max_turns),
        "repo_context": repo_context,
        "max_ctx": int(max_ctx),
        "mode": norm_mode,
        "limit_per_suite": int(limit_per_suite),
        "limit_stratification": "track_round_robin_v1",
        "gold_smoke": bool(gold_smoke),
        "enhance_prompts": bool(enhance_prompts),
        "allow_state_note": bool(allow_state_note),
    }

    run_protocol["runner_sha256"] = _runner_digest()
    run_protocol["platform"] = [platform.system(), platform.release(), platform.machine()]
    if {"wave41", "wave53", "wave53_closures", "wave54_ir", "wave55_active_jq"}.intersection(selected_suites):
        from tinker_multimodal.large_repo_env import repository_toolchain_digests
        run_protocol["toolchain_sha256s"] = repository_toolchain_digests()
    archive_paths = {(row.get("verifier") or {}).get("repo_archive_path") for _, row in tasks}
    run_protocol["archive_sha256s"] = {
        path: hashlib.sha256((_REPO_ROOT / path).read_bytes()).hexdigest()
        if (_REPO_ROOT / path).is_file() else None for path in sorted(p for p in archive_paths if p)
    }
    existing: dict[str, dict[str, Any]] = {}
    if resume and (results_file.is_file() or config_file.is_file()):
        if not config_file.is_file():
            raise ValueError(
                f"Cannot --resume in {output_dir}: missing run_config.json protocol metadata; run fresh without --resume."
            )
        saved_cfg = json.loads(config_file.read_text(encoding="utf-8"))
        for key, expected_val in run_protocol.items():
            if saved_cfg.get(key) != expected_val:
                raise ValueError(
                    f"Cannot --resume in {output_dir}: protocol mismatch on {key}: "
                    f"saved={saved_cfg.get(key)!r} != requested={expected_val!r}"
                )
        if results_file.is_file():
            with results_file.open("rb+") as log:
                while True:
                    start = log.tell()
                    line = log.readline()
                    if not line:
                        break
                    if not line.endswith(b"\n"):
                        # An interrupted append can leave only the final record incomplete.
                        try:
                            json.loads(line)
                        except (ValueError, UnicodeDecodeError):
                            log.truncate(start)
                            break
                        log.seek(0, 2)
                        log.write(b"\n")
                    if line.strip():
                        rec = json.loads(line)
                        ck = rec.get("cache_key") or f"{rec['suite']}::{rec['id']}"
                        if not rec.get("error"):
                            existing[str(ck)] = rec
        print(
            f"[eval-wave26-29] protocol-locked resume: {len(existing)}/{len(tasks)} cached tasks",
            flush=True,
        )
    elif results_file.is_file() and not resume:
        results_file.unlink()

    _atomic_text(config_file, json.dumps({**run_protocol, "label": label, "suite_paths": suite_paths}, indent=2) + "\n")

    t0 = time.monotonic()
    sc = None
    sampler = None
    renderer = None
    stop_seqs: list[Any] = []

    if not gold_smoke:
        import tinker
        from tinker_cookbook import model_info, renderers, tokenizer_utils

        tok = tokenizer_utils.get_tokenizer(model)
        rname = model_info.get_recommended_renderer_name(model)
        renderer = renderers.get_renderer(rname, tok)
        stop_seqs = renderer.get_stop_sequences()
        sc = tinker.ServiceClient()
        if checkpoint:
            sampler = sc.create_sampling_client(model_path=checkpoint).result()
        else:
            sampler = sc.create_sampling_client(base_model=model).result()

    write_lock = threading.Lock()

    def _run_one(item: tuple[str, dict[str, Any]]) -> dict[str, Any]:
        sname, row = item
        ck = f"{sname}::{row.get('id', 'unknown')}"
        if ck in existing:
            return existing[ck]

        interactive = should_run_interactive(sname, row, norm_mode)
        eff_max_tokens = suite_max_tokens[sname]
        if interactive:
            rec = evaluate_interactive_row(
                suite_name=sname,
                row=row,
                gold_smoke=gold_smoke,
                max_turns=max_turns,
                repo_context=repo_context, repo_store=output_dir / "repo-artifacts",
                renderer=renderer,
                sampler=sampler,
                stop_seqs=stop_seqs,
                effort=effort,
                temperature=temperature,
                max_tokens=eff_max_tokens,
                max_ctx=max_ctx,
                enhance_prompts=enhance_prompts,
                allow_state_note=allow_state_note,
            )
        else:
            rec = evaluate_single_turn_row(
                suite_name=sname,
                row=row,
                gold_smoke=gold_smoke,
                renderer=renderer,
                sampler=sampler,
                stop_seqs=stop_seqs,
                effort=effort,
                temperature=temperature,
                max_tokens=eff_max_tokens,
                max_ctx=max_ctx,
                enhance_prompts=enhance_prompts,
                allow_state_note=allow_state_note,
            )

        rec["row_sha256"] = hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        rec["runner_sha256"] = run_protocol["runner_sha256"]
        with write_lock:
            with results_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    try:
        records: list[dict[str, Any]] = []
        done = 0
        workers = max(1, min(4, concurrency) if gold_smoke else concurrency)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_one, item): item for item in tasks}
            for fut in as_completed(futs):
                try:
                    rec = fut.result()
                except Exception as exc:
                    sname, row = futs[fut]
                    tid = str(row.get("id", "unknown"))
                    reason = f"worker_error:{type(exc).__name__}:{str(exc)[:500]}"
                    rec = {"cache_key": f"{sname}::{tid}", "suite": sname, "id": tid,
                           "track": row.get("track", "unknown"), "execution_mode": norm_mode,
                           "passed": False, "score": 0.0, "error": reason, "reason": reason,
                           "gen_tokens": 0, "elapsed_s": 0.0, "extra": {}}
                    with write_lock, results_file.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                records.append(rec)
                done += 1
                if done % 10 == 0 or done == len(tasks) or not rec["passed"]:
                    print(
                        f"[eval-wave26-29] {done:3d}/{len(tasks)} {rec['suite']:16s} {rec['execution_mode']:11s} "
                        f"{rec['id'][:42]:42s} pass={int(rec['passed'])} score={rec['score']:.3f} "
                        f"toks={rec['gen_tokens']} ({rec['elapsed_s']}s)"
                        f"{'' if rec['passed'] else ' ' + rec['reason'][:120]}",
                        flush=True,
                    )

        # Deduplicate & order cleanly matching `(suite, row_order)`
        by_ck = {r["cache_key"]: r for r in records}
        ordered = [
            by_ck[f"{sname}::{row.get('id', 'unknown')}"]
            for sname, row in tasks
            if f"{sname}::{row.get('id', 'unknown')}" in by_ck
        ]
        _atomic_text(results_file, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered))

        summary, md = build_summary_and_markdown(
            records=ordered,
            selected_suites=selected_suites,
            suite_sha256s=suite_sha256s,
            label=label,
            model=model,
            checkpoint=checkpoint,
            elapsed_seconds=time.monotonic() - t0,
            protocol=run_protocol,
        )
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (output_dir / "scoreboard.md").write_text(md, encoding="utf-8")
        print(md, flush=True)
        return summary
    finally:
        if sc is not None:
            try:
                sc.close("success", f"eval-wave26-29-{label}").result()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--checkpoint", default=None, help="Optional Tinker sampler checkpoint URI (tinker://...)")
    ap.add_argument(
        "--suites",
        default="all",
        help=f"Comma-separated suite names or 'all'. Choices: {', '.join(SUITE_ORDER)}",
    )
    ap.add_argument(
        "--mode",
        default="auto",
        choices=list(VALID_MODES),
        help="Evaluation mode: 'auto' (default), 'single-turn', or 'interactive'",
    )
    ap.add_argument("--repo-context", choices=("stored", "expanded", "inline"), default="stored")
    ap.add_argument("--effort", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-turns", type=int, default=5)
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--limit-per-suite", type=int, default=0, help="Max eval tasks per suite (0 = all)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--label", default="wave26-29-suite")
    ap.add_argument("--resume", action="store_true", help="Protocol-locked incremental resume")
    ap.add_argument(
        "--gold-smoke",
        action="store_true",
        help="Zero-API-call local smoke verification using gold answers / trajectories",
    )
    ap.add_argument(
        "--no-enhance-prompts",
        action="store_true",
        help="Disable upgraded execution-discipline system prompt guidance (legacy bare prompt)",
    )
    ap.add_argument(
        "--allow-state-note",
        action="store_true",
        help="Enable optional multi-segment <state_note> self-interrupt reasoning checkpoints (up to 3 segments)",
    )
    args = ap.parse_args(argv)

    evaluate_wave26_29_suite(
        repo_context=args.repo_context,
        model=args.model,
        checkpoint=args.checkpoint,
        suites=args.suites,
        mode=args.mode,
        effort=args.effort,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_turns=args.max_turns,
        max_ctx=args.max_ctx,
        limit_per_suite=args.limit_per_suite,
        concurrency=args.concurrency,
        output_dir=args.output_dir,
        label=args.label,
        resume=args.resume,
        gold_smoke=args.gold_smoke,
        enhance_prompts=not args.no_enhance_prompts,
        allow_state_note=args.allow_state_note,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
