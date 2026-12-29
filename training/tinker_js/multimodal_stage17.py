"""Stage 17 Unified Multimodal + Differentiable Numerical Trainer & Verifier Router.

Unifies ALL `lm.exe` capabilities onto a SINGLE shared `thinkingmachines/Inkling-2-Mini:peft:65536:free`
LoRA adapter (`train_attn=True, train_mlp=True, train_unembed=True`, continuing directly from
Stage 16A-SFT50 without a cold start):
  1. 20-language real-OSS execution & formal-contract `spec_to_exec` + proof repair (Waves 1-22C)
  2. Multimodal Vision, HTML/SVG, Un-minification, Multi-file Stateful Web (Waves 23/23B/23C)
  3. 3D Modeling, Editing, Native `trimesh`/`manifold3d`, & Multi-Turn Visual-Feedback Loops (Waves 24/24B/25)
  4. Differentiable Continuous Numerical Output (`tinker_num` Tracks 0 & A-F + autonomous `<|num_readout|>`
     protocol), interleaved via `forward_backward_custom` using zero-collision unused/non-ASCII tail
     vocabulary token IDs (`select_safe_candidate_pool`)!

Features:
  - Lossless hydration for BOTH multi-turn `lm.exe` tool-calling (`tool_declare`, `tool_calls`, `tool`)
    AND multimodal `ImageChunk` conversations (`image_path` -> `PIL.Image`, `mi.length` budgeting).
  - Fault-tolerant per-row error skipping, per-step `metrics.jsonl` logging, periodic recovery
    checkpointing with automatic pruning of superseded `stage17-rec-*` remote checkpoints,
    `--resume` support, and automatic held-out `tinker_num` single-prefill evaluation + scoreboard.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import importlib
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
from PIL import Image
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.course_mix import axes_for_row, dedup_identity, source_options  # noqa: E402

from tinker_num.autonomous_protocol import (  # noqa: E402
    format_num_readout_trigger,
)
from tinker_num.eval_compare import format_comparison_markdown  # noqa: E402
from tinker_num.log_odds_head import (  # noqa: E402
    SAFE_UNUSED_SPECIAL_IDS,
    LogOddsReadoutSpec,
    build_multislot_datum,
    build_prompt_with_readout_slots,
    extract_multislot_log_odds,
    readout_single_prefill,
    select_safe_candidate_pool,
)
from tinker_num.train_prototype import (  # noqa: E402
    _build_datasets as build_num_datasets,
    _compute_any_loss as compute_num_loss,
    _task_track_name as num_task_track_name,
)


# ---------------------------------------------------------------------------
# 1. Lossless Multimodal + Tool-Call Hydration & `mi.length` Datum Builder
# ---------------------------------------------------------------------------

def hydrate_multimodal_messages(
    messages: list[dict[str, Any]],
    *,
    repo_root: Path = _REPO_ROOT,
    training: bool = False,
) -> list[dict[str, Any]]:
    """Losslessly hydrate `image_path` parts into live RGB `PIL.Image` parts for `TmlV0Renderer`.

    Preserves `tool_declare`, `tool_calls`, `tool_call_id`, `name`, `thinking`, and all
    multi-turn fields across both `lm.exe` tool trajectories and multimodal visual loops.
    """
    hydrated: list[dict[str, Any]] = []
    for msg in messages:
        item = copy.deepcopy(dict(msg))
        role = str(item["role"])
        content = item.get("content")
        if isinstance(content, list):
            new_parts: list[dict[str, Any]] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_path":
                    img_path = Path(part["path"])
                    if not img_path.is_absolute():
                        img_path = repo_root / img_path
                    with Image.open(img_path) as im:
                        rgb = im.convert("RGB")
                    new_parts.append({"type": "image", "image": rgb})
                else:
                    new_parts.append(part)
            item["content"] = new_parts
        if training:
            item["trainable"] = role == "assistant" and item.get("trainable", True) is not False
        hydrated.append(item)
    return hydrated


def _row_has_thinking_or_tools(messages: list[dict[str, Any]]) -> bool:
    """Return True if any assistant message has structured thinking or tool_calls."""
    for m in messages:
        if m.get("role") == "tool_declare":
            return True
        if m.get("role") == "assistant":
            if m.get("tool_calls"):
                return True
            content = m.get("content")
            if isinstance(content, list) and any(
                isinstance(p, dict) and p.get("type") == "thinking" and p.get("thinking")
                for p in content
            ):
                return True
    return False


def _row_has_tool_protocol(messages: list[dict[str, Any]]) -> bool:
    """Return True if the conversation uses tool declarations or tool calls."""
    for m in messages:
        if m.get("role") in ("tool_declare", "tool"):
            return True
        if m.get("role") == "assistant" and m.get("tool_calls"):
            return True
    return False


def _maybe_strip_synthetic_thinking(
    messages: list[dict[str, Any]],
    *,
    force_strip: bool = False,
    min_thinking_chars: int = 0,
) -> list[dict[str, Any]]:
    """Strip terse synthetic `thinking` stubs from non-tool SFT rows so they render at `effort=0.0`.

    Empirically (AlienLangBench v1 Pillar B), supervising `effort=0.5` on short synthetic `<thinking>`
    summaries compresses test-time CoT and induces premature wrong answers, whereas stripping them
    (while keeping authentic long model rollouts and tool trajectories at `effort=0.5`) preserves
    generalization.
    """
    if not force_strip and min_thinking_chars <= 0:
        return messages
    if _row_has_tool_protocol(messages):
        return messages
    if not force_strip:
        think_lens: list[int] = []
        for m in messages:
            if m.get("role") == "assistant" and isinstance(m.get("content"), list):
                for p in m["content"]:
                    if isinstance(p, dict) and p.get("type") == "thinking":
                        t = str(p.get("thinking") or "").strip()
                        if t:
                            think_lens.append(len(t))
        if not think_lens or any(ln >= min_thinking_chars for ln in think_lens):
            return messages
    cleaned: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "assistant" and isinstance(m.get("content"), list):
            kept = [
                p for p in m["content"]
                if not (isinstance(p, dict) and p.get("type") == "thinking")
            ]
            if kept:
                nm = dict(m)
                if len(kept) == 1 and isinstance(kept[0], dict) and kept[0].get("type") == "text":
                    nm["content"] = str(kept[0].get("text") or "")
                else:
                    nm["content"] = kept
                cleaned.append(nm)
                continue
        cleaned.append(m)
    return cleaned


_THINKING_SPAN_IDS_CACHE: dict[int, tuple[int, int] | None] = {}


def _resolve_thinking_span_ids(renderer: Any) -> tuple[int, int] | None:
    """Resolve `(content_thinking_id, end_message_id)` for `renderer` (cached per renderer)."""
    key = id(renderer)
    if key in _THINKING_SPAN_IDS_CACHE:
        return _THINKING_SPAN_IDS_CACHE[key]
    tok = getattr(renderer, "tokenizer", None)
    ct_id: int | None = None
    em_id: int | None = None
    if tok is not None:
        if hasattr(tok, "convert_tokens_to_ids"):
            try:
                c_cand = tok.convert_tokens_to_ids("<|content_thinking|>")
                e_cand = tok.convert_tokens_to_ids("<|end_message|>")
                if isinstance(c_cand, int) and c_cand >= 0 and isinstance(e_cand, int) and e_cand >= 0:
                    ct_id, em_id = c_cand, e_cand
            except Exception:
                pass
        if (ct_id is None or em_id is None) and hasattr(renderer, "build_supervised_example"):
            try:
                probe = [
                    {"role": "user", "content": "x"},
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": "y"}, {"type": "text", "text": "z"}]},
                ]
                probe_mi, _ = renderer.build_supervised_example(probe)
                for tid in probe_mi.to_ints():
                    piece = tok.decode([int(tid)])
                    if piece == "<|content_thinking|>":
                        ct_id = int(tid)
                    elif piece == "<|end_message|>":
                        em_id = int(tid)
            except Exception:
                pass
    res = (ct_id, em_id) if (ct_id is not None and em_id is not None) else None
    _THINKING_SPAN_IDS_CACHE[key] = res
    return res


def _zero_thinking_span_weights(
    mi: Any,
    w_t: torch.Tensor,
    renderer: Any,
) -> torch.Tensor:
    """Zero loss weights across `[<|content_thinking|> ... <|end_message|>]` spans (ImageChunk-safe)."""
    span_ids = _resolve_thinking_span_ids(renderer)
    if span_ids is None:
        return w_t
    content_thinking_id, end_message_id = span_ids
    chunks = getattr(mi, "chunks", None)
    if not chunks:
        return w_t
    w_out = w_t.clone()
    n_w = int(w_out.shape[0])
    offset = 0
    in_thinking = False
    for chunk in chunks:
        toks = getattr(chunk, "tokens", None)
        if toks is not None:
            for tid in toks:
                if offset >= n_w:
                    break
                t_int = int(tid)
                if t_int == content_thinking_id:
                    in_thinking = True
                    w_out[offset] = 0.0
                elif in_thinking:
                    w_out[offset] = 0.0
                    if t_int == end_message_id:
                        in_thinking = False
                offset += 1
        else:
            clen = int(getattr(chunk, "length", 0))
            if in_thinking and clen > 0:
                w_out[offset : min(n_w, offset + clen)] = 0.0
            offset += clen
    return w_out


def build_multimodal_sft_datums(
    renderer: Any,
    train_on_what: Any,
    row: dict[str, Any],
    *,
    effort: float = 0.5,
    max_ctx: int = 65536,
    repo_root: Path = _REPO_ROOT,
    strip_short_synthetic_thinking_chars: int = 0,
    mask_thinking_tokens: bool = False,
) -> tuple[list[Any], int]:
    """Render any text, tool-calling, or multimodal JSONL row into Tinker `Datum` objects using `mi.length`.

    - Renders rows without structured `thinking` or `tool_calls` at `effort=0.0` so training
      direct-answer datasets NEVER teaches empty thinking blocks at `effort=0.5`!
    - Optionally strips short synthetic `thinking` blocks (via source `strip_thinking: true` or
      `strip_short_synthetic_thinking_chars > 0`) so harvested OSS waves don't compress `effort=0.5` CoT.
    - Optionally zeroes loss weights across thinking token spans (`mask_thinking_tokens=True`) so
      replay anchors supervise visible actions/tool calls without reinforcing off-policy CoT styles.
    - Normalizes per-example weights (`example` weighting, matching Stage 16A) so 16K-token
      multi-file rows never drown out shorter tool-calling trajectories.
    """
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    if (row.get("verifier") or {}).get("kind") == "neural_guest_apply":
        from tinker_multimodal.interpreter_apply import validate_guest_message

        validate_guest_message(row)
    msgs = hydrate_multimodal_messages(row["messages"], repo_root=repo_root, training=True)
    msgs = _maybe_strip_synthetic_thinking(
        msgs,
        force_strip=bool(row.get("_strip_thinking", False)),
        min_thinking_chars=int(strip_short_synthetic_thinking_chars or 0),
    )
    row_effort = effort if _row_has_thinking_or_tools(msgs) else 0.0
    rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=row_effort)
    if not rendered:
        raise ValueError(f"No supervised examples rendered for row {row.get('id')}")
    datums: list[Any] = []
    max_len = 0
    for mi, weights in rendered:
        n_tok = int(mi.length)  # safe for ImageChunk + EncodedTextChunk (never calls to_ints()!)
        max_len = max(max_len, n_tok)
        if n_tok > max_ctx:
            raise ValueError(f"Row {row.get('id')} length {n_tok} exceeds max_ctx {max_ctx}")
        # Example-level weight normalization (matching Stage16A `sft_weighting: "example"`)
        w_t = weights if isinstance(weights, torch.Tensor) else torch.tensor(weights, dtype=torch.float32)
        if mask_thinking_tokens:
            w_t = _zero_thinking_span_weights(mi, w_t, renderer)
        w_sum = float(w_t[1:].sum().item()) if len(w_t) > 1 else 0.0
        if w_sum > 0.0:
            w_t = (w_t.to(dtype=torch.float32) / w_sum) * 256.0
        datums.append(datum_from_model_input_weights(mi, w_t, max_length=None))
    return datums, max_len


# ---------------------------------------------------------------------------
# 2. Unified Multi-Domain Verifier Router (Waves 22C / 23 / 23B / 23C / 24 / 24B / 25)
# ---------------------------------------------------------------------------

_VERIFIER_ROUTES: dict[str, tuple[str, str]] = {
    "neural_package_apply": ("tinker_multimodal.downstream_package", "verify_downstream"),
    "neural_filesystem_delta": ("tinker_multimodal.filesystem_apply", "verify_filesystem_delta"),
    "neural_interpreter_apply": ("tinker_multimodal.semantic_json", "verify_neural_apply"),
    "neural_guest_apply": ("tinker_multimodal.interpreter_apply", "verify_guest_apply"),
    # Wave 23B
    "html_messy_debug": ("wave23b_verifiers", "verify_prediction_23b"),
    "html_rich_render_and_dom": ("wave23b_verifiers", "verify_prediction_23b"),
    "js_unminify_effectful_oracle": ("wave23b_verifiers", "verify_prediction_23b"),
    "svg_color_render_match": ("wave23b_verifiers", "verify_prediction_23b"),
    # Wave 23C multi-file stateful web
    "multifile_web_stateful": ("wave23c_multifile_web", "verify_multifile_web_prediction"),
    "multifile_web_app": ("wave23c_multifile_web", "verify_multifile_web_prediction"),
    "multifile_web_build": ("wave23c_multifile_web", "verify_multifile_web_prediction"),
    "multifile_web_bugfix": ("wave23c_multifile_web", "verify_multifile_web_prediction"),
    # Wave 24 3D
    "cad_csg_multiview": ("wave24_3d_lib", "verify_3d_prediction"),
    "cad_edit_multiview": ("wave24_3d_lib", "verify_3d_prediction"),
    "mesh_pose_rerender": ("wave24_3d_lib", "verify_3d_prediction"),
    "mesh_script_invariants": ("wave24_3d_lib", "verify_3d_prediction"),
    "sdf_program_multiview": ("wave24_3d_lib", "verify_3d_prediction"),
    "svg_extrude_3d_multiview": ("wave24_3d_lib", "verify_3d_prediction"),
    # Wave 24B native trimesh/manifold3d/shapely
    "native_trimesh_boolean_csg": ("wave24b_native_3d", "verify_native_3d_prediction"),
    "native_mesh_repair_export": ("wave24b_native_3d", "verify_native_3d_prediction"),
    "native_svg_shapely_extrude": ("wave24b_native_3d", "verify_native_3d_prediction"),
    # Wave 22C native formal proof/contract repair
    "lean4_proof_repair": ("wave22c_formal_native", "verify_formal_repair_prediction"),
    "dafny_verify_repair": ("wave22c_formal_native", "verify_formal_repair_prediction"),
    # Wave 26A hairy blind 3D & computational geometry mesh algorithms
    "blind_trimesh_csg_edit": ("wave26a_hairy_3d", "verify_wave26a_prediction"),
    "hard_mesh_algorithm": ("wave26a_hairy_3d", "verify_wave26a_prediction"),
    # Wave 26B hairy web / XSS / charts / WCAG
    "blind_web_visual_js_triage": ("wave26b_hairy_web", "verify_wave26b_prediction"),
    "adversarial_xss_sanitize": ("wave26b_hairy_web", "verify_wave26b_prediction"),
    "hard_chart_to_json": ("wave26b_hairy_web", "verify_wave26b_prediction"),
    "hard_a11y_wcag_audit_fix": ("wave26b_hairy_web", "verify_wave26b_prediction"),
    # Wave 26C hairy SQL analytics/ACID, hard jq, & multi-lemma Dafny/Lean
    "wave26c_sql_exec": ("wave26c_hairy_sql_jq_formal", "verify_wave26c_prediction"),
    "wave26c_jq_transform": ("wave26c_hairy_sql_jq_formal", "verify_wave26c_prediction"),
    "wave26c_formal_multi_lemma": ("wave26c_hairy_sql_jq_formal", "verify_wave26c_prediction"),
    # Wave 27D deep multi-file Lean 4 & Dafny 4 proof repair
    "wave27d_deep_formal": ("wave27d_deep_formal", "verify_wave27d_prediction"),
    # Wave 28A x86-64 -O2 Assembly & Real Binary Format Dissection
    "x86_64_asm_trace": ("wave28a_asm_binary", "verify_wave28a_prediction"),
    "x86_64_decompile_equiv": ("wave28a_asm_binary", "verify_wave28a_prediction"),
    "binary_format_dissect": ("wave28a_asm_binary", "verify_wave28a_prediction"),
    # Wave 28B GLSL / WebGL2 Fragment & Multi-Frame Shaders + ShaderLoopEnv
    "glsl_shader_render": ("wave28b_glsl_shaders", "verify_wave28b_prediction"),
    "glsl_sim_debug": ("wave28b_glsl_shaders", "verify_wave28b_prediction"),
    "glsl_vloop_refine": ("wave28b_glsl_shaders", "verify_wave28b_prediction"),
    # Wave 28C Z3/SMT-LIB2 + Clingo ASP + SolverLoopEnv
    "smt2_witness_or_core": ("wave28c_constraints_logic", "verify_wave28c_prediction"),
    "smt2_encoding_repair": ("wave28c_constraints_logic", "verify_wave28c_prediction"),
    "clingo_asp_modeling": ("wave28c_constraints_logic", "verify_wave28c_prediction"),
    "solver_loop_smt2_repair": ("wave28c_constraints_logic", "verify_wave28c_prediction"),
    "solver_loop_asp_repair": ("wave28c_constraints_logic", "verify_wave28c_prediction"),
    # Wave 28D Vectorized Tensor/Einsum, Sparse Linear Algebra, & Symbolic-Numerical SymPy
    "vectorized_tensor_einsum": ("wave28d_tensor_sparse_symbolic", "verify_wave28d_prediction"),
    "sparse_linalg_graph": ("wave28d_tensor_sparse_symbolic", "verify_wave28d_prediction"),
    "symbolic_to_numerical_sympy": ("wave28d_tensor_sparse_symbolic", "verify_wave28d_prediction"),
    # Wave 28E Verilog RTL & RtlLoopEnv
    "verilog_rtl_bugfix": ("wave28e_verilog_rtl", "verify_wave28e_prediction"),
    "verilog_rtl_synthesize": ("wave28e_verilog_rtl", "verify_wave28e_prediction"),
    "rtl_loop_waveform_debug": ("wave28e_verilog_rtl", "verify_wave28e_prediction"),
    # Wave 28F Spectral DSP, ffmpeg filtergraphs, & DspLoopEnv
    "dsp_spectral_filter": ("wave28f_dsp_ffmpeg", "verify_wave28f_prediction"),
    "ffmpeg_filtergraph": ("wave28f_dsp_ffmpeg", "verify_wave28f_prediction"),
    "dsp_vloop_spectral": ("wave28f_dsp_ffmpeg", "verify_wave28f_prediction"),
    # Wave 29A Counterfactual-Cue Anti-Shortcut Suite (PyINE-inspired)
    "counterfactual_cue_exec": ("wave29a_counterfactual_cues", "verify_wave29a_prediction"),
    # Wave 29A Counterfactual Cross-Representation Triplets (Source <-> Spec <-> -O2 x86-64 Asm)
    "cf_source_vs_spec": ("wave29a_counterfactual_triplets", "verify_wave29a_prediction"),
    "cf_source_vs_asm_o2": ("wave29a_counterfactual_triplets", "verify_wave29a_prediction"),
    "cf_stateful_prefix_flip": ("wave29a_counterfactual_triplets", "verify_wave29a_prediction"),
    # Wave 29B Natural Function-Boundary Return Checkpoints (SYREN + StepCodeReasoner, zero instrumentation)
    "natural_boundary_events": ("wave29b_boundary_checkpoints", "verify_wave29b_prediction"),
    # Wave 29C Compositional Multi-Capability Workflows & Mid-Run Resume-from-Snapshot
    "comp_pose_closed_loop": ("wave29c_compositional_workflows", "verify_wave29c_prediction"),
    "comp_shader_closed_loop": ("wave29c_compositional_workflows", "verify_wave29c_prediction"),
    "comp_dsp_closed_loop": ("wave29c_compositional_workflows", "verify_wave29c_prediction"),
    "comp_db_browser_reload": ("wave29c_compositional_workflows", "verify_wave29c_prediction"),
    "comp_midrun_fs_cli": ("wave29c_compositional_workflows", "verify_wave29c_prediction"),
    "comp_midrun_gdb_x86": ("wave29c_compositional_workflows", "verify_wave29c_prediction"),
    "comp_midrun_iverilog_vcd": ("wave29c_compositional_workflows", "verify_wave29c_prediction"),
    # Wave 30 Core Mainstream 6-Language Real-OSS Multi-File (Go, Java, Rust, TS, C++, Python)
    "wave30_exec_json": ("wave30_mainstream_multifile", "verify_wave30_prediction"),
    "wave30_native_bugfix": ("wave30_mainstream_multifile", "verify_wave30_prediction"),
    # Wave 30B Real-OSS Multi-File Ruby & PHP Execution and Bugfix
    "wave30b_exec_json": ("wave30b_ruby_php_oss", "verify_wave30b_prediction"),
    "wave30b_native_bugfix": ("wave30b_ruby_php_oss", "verify_wave30b_prediction"),
    # Wave 31 Paradigm-Diverse Real-OSS (SWI-Prolog, OCaml, Erlang, Forth)
    "wave31_exec_json": ("wave31_prolog_forth_ocaml_erlang", "verify_wave31_prediction"),
    "wave31_native_bugfix": ("wave31_prolog_forth_ocaml_erlang", "verify_wave31_prediction"),
    # Wave 32 Long-Horizon Stateful Execution & Spec-Guided Real-DSL Execution
    "wave32_exec_json": ("wave32_long_horizon_dsl", "verify_wave32_prediction"),
    "wave32_native_bugfix": ("wave32_long_horizon_dsl", "verify_wave32_prediction"),
    # Wave 34 Real-OSS Network Protocols, Concurrency/Actor Systems & Security Audit
    "wave34_exec_json": ("wave34_systems_protocols_security", "verify_wave34_prediction"),
    "wave34_native_bugfix": ("wave34_systems_protocols_security", "verify_wave34_prediction"),
    # Wave 35 Real-OSS Compilers, Interpreters, Typecheckers, Parsers & Bytecode VMs
    "wave35_exec_json": ("wave35_compilers_interpreters_vms", "verify_wave35_prediction"),
    "wave35_native_bugfix": ("wave35_compilers_interpreters_vms", "verify_wave35_prediction"),
    # Wave 36 Real-OSS Compression, Error-Correcting Codes, Spatial Geometry & Graph Optimization
    "wave36_exec_json": ("wave36_algorithms_codecs_geometry", "verify_wave36_prediction"),
    "wave36_native_bugfix": ("wave36_algorithms_codecs_geometry", "verify_wave36_prediction"),
    # Wave 37 Real-OSS Storage Engines, Databases, B-Trees/LSM/WAL & CRDT/Consensus/Merkle
    "wave37_exec_json": ("wave37_storage_databases_crdt", "verify_wave37_prediction"),
    "wave37_native_bugfix": ("wave37_storage_databases_crdt", "verify_wave37_prediction"),
    # Wave 38 Real-OSS Deep Logic/Functional/Stack/Hardware RTL & jq (Prolog, Forth, OCaml, Erlang, Verilog, jq, Haskell)
    "wave38_exec_json": ("wave38_prolog_functional_rtl_jq", "verify_wave38_prediction"),
    "wave38_native_bugfix": ("wave38_prolog_functional_rtl_jq", "verify_wave38_prediction"),
    # Wave 39 Real-OSS Boundary Checkpoints, Formal Verification (Lean4/Dafny4/Z3/Clingo) & Web/DOM Security+UI
    "wave39_exec_json": ("wave39_boundary_trace_formal_web", "verify_wave39_prediction"),
    "wave39_native_bugfix": ("wave39_boundary_trace_formal_web", "verify_wave39_prediction"),
    # Wave 40 Real-OSS Capture v2 Effects, Chaos Pairs & Hard Paradigms
    "wave40_v2_capture": ("wave40_v2_effects_chaos_hard", "verify_wave40_prediction"),
    "wave40_exec_json": ("wave40_v2_effects_chaos_hard", "verify_wave40_prediction"),
    "wave40_native_bugfix": ("wave40_v2_effects_chaos_hard", "verify_wave40_prediction"),
    # Wave 43 Real-OSS Systems Resilience & Cross-Interface (Restic, Ninja, Fossil, SQLite Crash/WAL/IOERR)
    "wave43_restic_resilience": ("wave43_systems_resilience", "verify_wave43_prediction"),
    "wave43_ninja_incremental": ("wave43_systems_resilience", "verify_wave43_prediction"),
    "wave43_fossil_cross_interface": ("wave43_systems_resilience", "verify_wave43_prediction"),
    "wave43_sqlite_crash_wal_ioerr": ("wave43_systems_resilience", "verify_wave43_prediction"),
    # Wave 44 Real-OSS Frontier Systems (libuv, SuiteSparse/HiGHS, PostgreSQL 18, Unicode/ICU, QBE/GCC/rustc, GDAL/GStreamer)
    "wave44a_libuv_live_c": ("wave44_frontier_systems", "verify_wave44_prediction"),
    "wave44b_suitesparse_linear": ("wave44_frontier_systems", "verify_wave44_prediction"),
    "wave44b_miplib_milp": ("wave44_frontier_systems", "verify_wave44_prediction"),
    "wave44c_postgres18_live": ("wave44_frontier_systems", "verify_wave44_prediction"),
    "wave44d_unicode_ucd_conformance": ("wave44_frontier_systems", "verify_wave44_prediction"),
    "wave44d_unicode_stateful_editing": ("wave44_frontier_systems", "verify_wave44_prediction"),
    "wave44e_qbe_ssa_live": ("wave44_frontier_systems", "verify_wave44_prediction"),
    "wave44e_gcc_gimple_live": ("wave44_frontier_systems", "verify_wave44_prediction"),
    "wave44e_rustc_mir_llvm_live": ("wave44_frontier_systems", "verify_wave44_prediction"),
    "wave44f_geospatial_live": ("wave44_frontier_systems", "verify_wave44_prediction"),
    "wave44f_gstreamer_live": ("wave44_frontier_systems", "verify_wave44_prediction"),
    # Wave 45 Real-OSS Simulated Hardware, Instruments & Control (SCPI/VISA, EPICS, Modbus/CAN, RTL/VCD, ngspice/RF, MuJoCo)
    "wave45a_scpi_visa_live_v1": ("wave45_hardware_instruments_control", "verify_wave45_prediction"),
    "wave45b_epics_caproto_live_v1": ("wave45_hardware_instruments_control", "verify_wave45_prediction"),
    "wave45c_modbus_can_dbc_live_v1": ("wave45_hardware_instruments_control", "verify_wave45_prediction"),
    "wave45d_rtl_iverilog_vcd_live_v1": ("wave45_hardware_instruments_control", "verify_wave45_prediction"),
    "wave45e_ngspice_skrf_live_v1": ("wave45_hardware_instruments_control", "verify_wave45_prediction"),
    "wave45f_mujoco_control_live_v1": ("wave45_hardware_instruments_control", "verify_wave45_prediction"),
    # Wave 46 Real-OSS Self-Healing & Buggy-vs-Clean OPSD
    "wave46a_faithful_buggy_exec": ("wave46_self_healing_opsd", "verify_wave46_prediction"),
    "wave46a_self_healing_repair": ("wave46_self_healing_opsd", "verify_wave46_prediction"),
    "wave46b_corrupted_state_self_healing": ("wave46_self_healing_opsd", "verify_wave46_prediction"),
    "wave46c_perf_leak_self_healing": ("wave46_self_healing_opsd", "verify_wave46_prediction"),
    # Wave 47 Real-OSS Ambiguous-Symptom Quadrads, NATS JetStream, etcd & Two-Phase Damaged-State Self-Healing
    "wave47a_ambiguous_recovery_quadrad": ("wave47_ambiguous_recovery_idempotency", "verify_wave47_prediction"),
    "wave47b_nats_jetstream_idempotency": ("wave47_ambiguous_recovery_idempotency", "verify_wave47_prediction"),
    "wave47c_etcd_watch_compaction_cas": ("wave47_ambiguous_recovery_idempotency", "verify_wave47_prediction"),
    "wave47d_two_phase_damaged_state_healing": ("wave47_ambiguous_recovery_idempotency", "verify_wave47_prediction"),
    # Wave 49 Real-OSS Multi-Turn Bridge Strict-vs-DWIM & Fail-Closed Self-Healing Suite
    "wave49b_three_way_boundary": ("wave49_dwim_bridge", "verify_wave49_prediction"),
    "wave49c_dwim_invariant_exec": ("wave49_dwim_bridge", "verify_wave49_prediction"),
    # Wave 51 Real-OSS Code-as-Reasoning-Step (Self-Synthesized Computation & Problem-to-Answer)
    "wave51_code_as_reasoning_semantic": ("wave51_code_as_reasoning", "verify_wave51_prediction"),
    "wave51_bridge_spec_to_exec": ("wave51_code_as_reasoning", "verify_wave51_prediction"),
    # Wave 50 Real-OSS End-to-End Optimality RL Suite (8 compact-output outcome-driven domains)
    "wave50a_combinatorial_or": ("wave50_optimality_rl", "verify_wave50_prediction"),
    "wave50b_sqlite_query_plan_opt": ("wave50_optimality_rl", "verify_wave50_prediction"),
    "wave50c_algo_code_perf_opt": ("wave50_optimality_rl", "verify_wave50_prediction"),
    "wave50d_expr_cse_rtl_opt": ("wave50_optimality_rl", "verify_wave50_prediction"),
    "wave50e_lossless_mdl_compression": ("wave50_optimality_rl", "verify_wave50_prediction"),
    "wave50f_2d_geom_packing_routing": ("wave50_optimality_rl", "verify_wave50_prediction"),
    "wave50g_compact_control_dsp_opt": ("wave50_optimality_rl", "verify_wave50_prediction"),
    "wave50h_maxsmt_resource_scheduling": ("wave50_optimality_rl", "verify_wave50_prediction"),
}


def _format_native_tool_calls(tool_calls: Any) -> str:
    """Serialize `TmlV0Renderer` native `tool_calls` (dicts OR dataclass objects like `ToolCall`/`FunctionBody`) into canonical `<tool_call>` XML blocks."""
    if not isinstance(tool_calls, (list, tuple)) or not tool_calls:
        return ""
    blocks: list[str] = []
    for tc in tool_calls:
        if isinstance(tc, dict):
            fn = tc.get("function") if tc.get("function") is not None else tc
        else:
            fn = getattr(tc, "function", None)
            if fn is None:
                fn = tc
        if isinstance(fn, dict):
            name = str(fn.get("name") or "").strip()
            raw_args = fn.get("arguments", fn.get("args", {}))
        else:
            name = str(getattr(fn, "name", "") or "").strip()
            raw_args = getattr(fn, "arguments", getattr(fn, "args", {}))
        if not name:
            continue
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except Exception:
                args_obj = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
        else:
            args_obj = {"value": raw_args}
        payload = json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False)
        blocks.append(f"<tool_call>\n{payload}\n</tool_call>")
    return "\n".join(blocks)


def extract_tml_thinking_and_text(parsed_msg: dict[str, Any]) -> tuple[str | None, str]:
    """Robustly split a `TmlV0Renderer.parse_response()` message into `(thinking, visible_text)`.

    Handles structured `[{"type": "thinking"}, {"type": "text"}]` outputs, native `tool_calls`
    emitted by `TmlV0Renderer`, AND the `malformed` fallback where `TmlV0Renderer` returns raw
    `<|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>...` strings.
    """
    import re as _re

    tc_text = _format_native_tool_calls(parsed_msg.get("tool_calls"))
    content = parsed_msg.get("content")
    if isinstance(content, list):
        thinks = [str(p.get("thinking") or "") for p in content if isinstance(p, dict) and p.get("type") == "thinking"]
        texts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        thinking = "\n".join(t for t in thinks if t.strip()) or None
        visible = "\n".join(texts)
        if tc_text and "<tool_call>" not in visible:
            visible = (visible + "\n" + tc_text).strip() if visible.strip() else tc_text
        return thinking, visible

    raw = str(content or "")
    if (
        "<|content_text|>" in raw
        or "<|content_thinking|>" in raw
        or "<|content_invoke_tool_json|>" in raw
        or "<|content_invoke_tool|>" in raw
    ):
        # Strip trailing stop markers first
        cleaned = _re.sub(r"(?:<\|end_message\|>|<\|content_model_end_sampling\|>)+\s*$", "", raw)
        thinks: list[str] = []
        texts: list[str] = []
        raw_tool_blocks: list[str] = []

        # Split into individual TML message blocks first so `<|end_message|><|message_model|>tool_name<|content_invoke_tool_json|>...`
        # never leaks tool names or payloads into the preceding `<|content_thinking|>` block.
        msg_blocks = _re.split(r"<\|end_message\|>(?:\s*<\|message_model\|>)?", cleaned)
        for blk in msg_blocks:
            blk = _re.sub(r"^\s*<\|message_model\|>", "", blk)
            blk = _re.sub(r"<\|content_model_end_sampling\|>", "", blk)
            if not blk.strip():
                continue

            tool_marker_match = _re.search(r"<\|content_invoke_tool(?:_json)?\|>", blk)
            if tool_marker_match:
                prefix_name = _re.sub(r"<\|[^|]+\|>", "", blk[: tool_marker_match.start()]).strip()
                payload_str = _re.sub(r"<\|[^|]+\|>", "", blk[tool_marker_match.end() :]).strip()
                if payload_str:
                    formatted_tc = ""
                    try:
                        obj = json.loads(payload_str)
                        if isinstance(obj, dict):
                            if "name" in obj and ("arguments" in obj or "args" in obj):
                                args_val = obj.get("arguments", obj.get("args", {}))
                                formatted_tc = _format_native_tool_calls(
                                    [{"name": str(obj["name"]), "arguments": args_val}]
                                )
                            elif prefix_name:
                                formatted_tc = _format_native_tool_calls(
                                    [{"name": prefix_name, "arguments": obj}]
                                )
                            else:
                                formatted_tc = f"<tool_call>\n{json.dumps(obj, ensure_ascii=False)}\n</tool_call>"
                    except Exception:
                        if prefix_name:
                            formatted_tc = _format_native_tool_calls(
                                [{"name": prefix_name, "arguments": payload_str}]
                            )
                        else:
                            formatted_tc = f"<tool_call>\n{payload_str}\n</tool_call>"
                    if formatted_tc:
                        raw_tool_blocks.append(formatted_tc)
                continue

            parts = _re.split(r"(<\|content_thinking\|>|<\|content_text\|>)", blk)
            mode: str | None = None
            for seg in parts:
                if seg == "<|content_thinking|>":
                    mode = "thinking"
                    continue
                if seg == "<|content_text|>":
                    mode = "text"
                    continue
                seg_clean = _re.sub(r"<\|(?:end_message|message_model|content_model_end_sampling)\|>", "", seg)
                if mode == "thinking":
                    if seg_clean.strip():
                        thinks.append(seg_clean.strip())
                elif mode == "text":
                    texts.append(seg_clean)

        thinking = "\n".join(thinks) or None
        visible = "\n".join(texts).strip()
        combined_tc = "\n".join(b for b in [tc_text, *raw_tool_blocks] if b)
        if combined_tc and "<tool_call>" not in visible:
            visible = (visible + "\n" + combined_tc).strip() if visible else combined_tc
        if visible or thinking:
            return thinking, visible
    if tc_text and "<tool_call>" not in raw:
        raw = (raw + "\n" + tc_text).strip() if raw.strip() else tc_text
    return None, raw


def dispatch_unified_verifier(row: dict[str, Any], pred_text: str) -> dict[str, Any]:
    """Deterministically verify any Wave 22C / 23 / 23B / 23C / 24 / 24B / 25 row."""
    if row.get("schema") == "tinker-formal-repair/v1" or row.get("track") in (
        "lean4-proof-repair",
        "dafny-verify-repair",
    ):
        mod = importlib.import_module("wave22c_formal_native")
        return mod.verify_formal_repair_prediction(row, pred_text)
    if row.get("schema") == "wave29b-active-inspection/v1":
        mod = importlib.import_module("wave29b_active_inspection")
        return mod.verify_wave29b_prediction(row, pred_text)
    verifier = row.get("verifier") or {}
    kind = str(verifier.get("kind") or "")
    if kind.startswith("visual_loop_") and isinstance(verifier.get("inner_verifier"), dict):
        inner_row = {**row, "verifier": verifier["inner_verifier"]}
        return dispatch_unified_verifier(inner_row, pred_text)
    if kind in _VERIFIER_ROUTES:
        mod_name, fn_name = _VERIFIER_ROUTES[kind]
        mod = importlib.import_module(mod_name)
        return getattr(mod, fn_name)(row, pred_text)
    mod = importlib.import_module("wave23_web_vision_lib")
    return mod.verify_prediction(row, pred_text)


# ---------------------------------------------------------------------------
# 3. Safe Tail-Vocab Numerical Datum Preparation + Autonomous Trigger Mixing
# ---------------------------------------------------------------------------

def bind_safe_candidate_pool(
    spec: LogOddsReadoutSpec,
    candidate_pool: tuple[int, ...],
    *,
    shared_candidate_ids: bool = False,
    logit_scale: float = 1.0,
) -> LogOddsReadoutSpec:
    """Bind a tokenizer-verified zero-collision tail candidate pool onto a `LogOddsReadoutSpec`.

    When `shared_candidate_ids=True`, all readout slots share the same K <= 20 pure
    `<|unused_*|>` candidate IDs (`SAFE_UNUSED_SPECIAL_IDS[25:42]`), enabling 1-prefill
    multi-slot readout, 100% unembedding transfer across slots, and zero non-unused vocab touch.
    """
    return LogOddsReadoutSpec(
        num_slots=spec.num_slots,
        floats_per_slot=spec.floats_per_slot,
        base_token_id=spec.base_token_id,
        output_dim=spec.output_dim,
        candidate_pool=candidate_pool,
        shared_candidate_ids=shared_candidate_ids,
        logit_scale=float(logit_scale),
    )


def prepare_num_task_datum(
    renderer: Any,
    task: Any,
    candidate_pool: tuple[int, ...],
    *,
    effort: float = 0.0,
    include_autonomous_trigger_prefix: bool = True,
    shared_candidate_ids: bool = False,
    logit_scale: float = 1.0,
) -> tuple[Any, list[int], LogOddsReadoutSpec, Any]:
    """Prepare a multimodal/text `tinker_num` task datum with safe zero-collision tail token IDs."""
    from tinker import types

    safe_spec = bind_safe_candidate_pool(
        task.readout_spec,
        candidate_pool,
        shared_candidate_ids=shared_candidate_ids,
        logit_scale=logit_scale,
    )
    img = getattr(task, "input_image", None)
    imgs = [img] if img is not None else None
    kind_name = num_task_track_name(task).replace("/", "_")

    if include_autonomous_trigger_prefix:
        trig = format_num_readout_trigger(kind_name, safe_spec.effective_dim, safe_spec.num_slots)
        prompt_with_hint = (
            f"{task.prompt}\n"
            f"Emit `{trig}` followed by the continuous readout slots."
        )
        base_mi, base_pos = build_prompt_with_readout_slots(
            renderer, prompt_with_hint, safe_spec, images=imgs, effort=effort
        )
        trig_toks = renderer.tokenizer.encode(trig, add_special_tokens=False)
        chunks = list(base_mi.chunks)
        marker_chunk = chunks.pop()
        chunks.append(types.EncodedTextChunk(tokens=list(trig_toks) + list(marker_chunk.tokens)))
        mi = types.ModelInput(chunks=chunks)
        shift = len(trig_toks)
        pos = [p + shift for p in base_pos]
    else:
        mi, pos = build_prompt_with_readout_slots(renderer, task.prompt, safe_spec, images=imgs, effort=effort)

    datum = build_multislot_datum(mi, pos, safe_spec)
    return mi, pos, safe_spec, datum


def readout_linear_system_iterative(
    sampler: Any,
    renderer: Any,
    task: Any,
    mi: Any,
    pos: list[int],
    safe_spec: LogOddsReadoutSpec,
    candidate_pool: tuple[int, ...],
    *,
    iterative_steps: int = 2,
    residual_guard: bool = True,
    shared_candidate_ids: bool = False,
    logit_scale: float = 1.0,
    include_autonomous_trigger_prefix: bool = True,
    effort: float = 0.0,
    readout_fn: Any | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run 1-shot or multi-step iterative residual-feedback readout (`x_0 -> r_0 = b - A x_0 -> dx`).

    - For non-`linear_system` tasks or `iterative_steps <= 1`, performs standard 1-prefill readout.
    - For `TrackATask(kind="linear_system")` with `iterative_steps >= 2`:
        1. Runs initial readout `z_0`. Full iterate is `x_0 = (x_init + z_0)` if `x_init is not None` else `z_0`.
        2. For each refinement step `s = 1 .. iterative_steps - 1`:
           Computes exact observable residual `r = b - A x_cur` (uses ONLY problem `(A, b)`, zero peeking at `x_star`),
           builds the shared-template refinement prompt via `build_linear_system_refine_task`,
           and runs a second prefill to predict continuous correction `dx`.
        3. Tracks BOTH raw neural iterate (`x_raw = x_cur + dx`) and residual-guarded iterate
           (`x_best = x_next` iff `||A x_next - b||_2 < ||A x_cur - b||_2`, else `x_cur`).
    - Returns `(z_final, info)` where `z_final` lives in `task`'s native output space
      (`x` if `task.x_init is None`, else `x - task.x_init`), ready for `compute_num_loss(z_final, task)`.
    """
    from tinker_num.track_a_linalg_qp import (
        TrackATask,
        build_linear_system_refine_task,
        evaluate_linear_system_residual,
    )

    _readout = readout_fn or readout_single_prefill
    z0 = _readout(sampler, mi, pos, safe_spec)
    total_tokens = int(safe_spec.num_slots)

    if not isinstance(task, TrackATask) or task.kind != "linear_system" or int(iterative_steps) <= 1:
        return z0, {
            "iterative_used": False,
            "steps_run": 1,
            "accepted_steps": 0,
            "total_readout_tokens": total_tokens,
        }

    dim = int(task.dim)
    x_init_np = task.x_init.astype(np.float32) if task.x_init is not None else None
    z0_vec = z0[:dim].detach().cpu().numpy().astype(np.float32)
    x0_np = (x_init_np + z0_vec) if x_init_np is not None else z0_vec.copy()
    res0 = evaluate_linear_system_residual(task, x0_np)

    x_cur = x0_np.copy()
    res_cur = res0
    x_raw_cur = x0_np.copy()
    accepted = 0
    step_residuals: list[float] = [res0]

    for step_idx in range(1, int(iterative_steps)):
        ref_task = build_linear_system_refine_task(task, x_cur, suffix=f"iter{step_idx}")
        mi_r, pos_r, spec_r, _ = prepare_num_task_datum(
            renderer,
            ref_task,
            candidate_pool,
            effort=effort,
            include_autonomous_trigger_prefix=include_autonomous_trigger_prefix,
            shared_candidate_ids=shared_candidate_ids,
            logit_scale=logit_scale,
        )
        dz = _readout(sampler, mi_r, pos_r, spec_r)
        total_tokens += int(spec_r.num_slots)
        dx_np = dz[:dim].detach().cpu().numpy().astype(np.float32)
        x_cand = (x_cur + dx_np).astype(np.float32)
        res_cand = evaluate_linear_system_residual(task, x_cand)
        x_raw_cur = (x_raw_cur + dx_np).astype(np.float32)
        step_residuals.append(res_cand)
        if not residual_guard or res_cand < res_cur:
            x_cur = x_cand
            res_cur = res_cand
            accepted += 1

    res_raw = evaluate_linear_system_residual(task, x_raw_cur)
    z_out_np = (x_cur - x_init_np) if x_init_np is not None else x_cur
    z_raw_np = (x_raw_cur - x_init_np) if x_init_np is not None else x_raw_cur
    z_final = z0.clone()
    z_final[:dim] = torch.from_numpy(z_out_np.astype(np.float32)).to(dtype=z0.dtype, device=z0.device)
    z_raw = z0.clone()
    z_raw[:dim] = torch.from_numpy(z_raw_np.astype(np.float32)).to(dtype=z0.dtype, device=z0.device)

    with torch.no_grad():
        loss_1shot, _ = compute_num_loss(z0, task)
        loss_raw, _ = compute_num_loss(z_raw, task)
        loss_final, _ = compute_num_loss(z_final, task)

    return z_final, {
        "iterative_used": True,
        "steps_run": int(iterative_steps),
        "accepted_steps": accepted,
        "residual_guard": bool(residual_guard),
        "total_readout_tokens": total_tokens,
        "one_shot_rel_residual": round(res0, 5),
        "raw_final_rel_residual": round(res_raw, 5),
        "final_rel_residual": round(res_cur, 5),
        "one_shot_loss": round(float(loss_1shot.item()), 5),
        "raw_final_loss": round(float(loss_raw.item()), 5),
        "final_loss": round(float(loss_final.item()), 5),
        "step_residuals": [round(r, 5) for r in step_residuals],
    }


DEFAULT_NUM_FOCUS_PRIORS: dict[str, float] = {
    "track_a/linear_system": 1.40,
    "track_a/box_qp": 1.30,
    "track_0/calib_q10_decode": 1.25,
    "track_c/2dgs": 1.05,
    "track_d/ml_gmm_cluster": 1.25,
    "track_e/wsp_lora_adapt": 1.05,
    "track_f/3d_pose_edit": 1.25,
    "track_f/3dgs": 1.25,
    "track_f/3dgs_hd": 1.25,
    "track_g/inverse_poisson_2d": 1.18,
    "track_g/robot_ik_trajopt": 1.18,
    "track_h/bayesian_posterior_map": 1.18,
    "track_h/qubo_maxcut_relax": 1.18,
    "track_h/spice_rc_circuit_sizing": 1.18,
}


def compute_num_subtrack_weights(ema_norm_ratios: dict[str, float] | None) -> dict[str, float]:
    """Convert per-subtrack EMA loss/zero_loss ratios into bounded sampling weights.
    Passing subtracks (< 0.98) keep floor weight 1.0 so they never regress; razor-close
    subtracks (0.98..1.15) get 2.5x focus; hard outliers (>= 1.15) get 3.5x focus.
    """
    if not ema_norm_ratios:
        return {}
    out: dict[str, float] = {}
    for sk, ratio in ema_norm_ratios.items():
        if not isinstance(ratio, (int, float)) or not math.isfinite(float(ratio)):
            out[sk] = 1.0
        elif ratio >= 1.15:
            out[sk] = 3.5
        elif ratio >= 0.98:
            out[sk] = 2.5
        else:
            out[sk] = 1.0
    return out


def sample_stratified_num_batch(
    pool_src: list[Any],
    batch_size: int,
    rng: np.random.Generator,
    subtrack_weights: dict[str, float] | None = None,
) -> list[Any]:
    """Sample a subtrack-stratified batch from `prepared_num` so all 21 numerical subtracks
    receive balanced gradients without starving smaller subtracks or ping-ponging LoRA weights.
    When `subtrack_weights` is provided, underperforming subtracks receive proportionally
    more draws while every subtrack maintains >= 1.0 floor weight.
    """
    n = len(pool_src)
    k = min(max(0, int(batch_size)), n)
    if k == 0:
        return []
    by_subtrack: dict[str, list[int]] = {}
    for idx, item in enumerate(pool_src):
        sub = num_task_track_name(item[0])
        by_subtrack.setdefault(sub, []).append(idx)
    sub_keys = sorted(by_subtrack.keys())
    if len(sub_keys) <= 1:
        idxs = rng.choice(n, size=k, replace=False)
        return [pool_src[int(i)] for i in idxs]

    chosen: list[int] = []
    # Shuffle each subtrack's indices and take round-robin (or weighted without replacement)
    shuffled_buckets: dict[str, list[int]] = {}
    for sk in sub_keys:
        perm = rng.permutation(len(by_subtrack[sk]))
        shuffled_buckets[sk] = [by_subtrack[sk][int(p)] for p in perm]
    cursors = {sk: 0 for sk in sub_keys}
    if subtrack_weights:
        while len(chosen) < k:
            avail = [sk for sk in sub_keys if cursors[sk] < len(shuffled_buckets[sk])]
            if not avail:
                break
            wts = np.array([max(0.25, float(subtrack_weights.get(sk, 1.0))) for sk in avail], dtype=np.float64)
            wts /= wts.sum()
            # Draw up to min(k - len(chosen), len(avail)) distinct subtracks per round
            take = min(k - len(chosen), len(avail))
            picks = rng.choice(len(avail), size=take, replace=False, p=wts)
            for p_idx in picks:
                sk = avail[int(p_idx)]
                c = cursors[sk]
                chosen.append(shuffled_buckets[sk][c])
                cursors[sk] = c + 1
        return [pool_src[i] for i in chosen]

    while len(chosen) < k:
        order = [sub_keys[int(p)] for p in rng.permutation(len(sub_keys))]
        progressed = False
        for sk in order:
            c = cursors[sk]
            if c < len(shuffled_buckets[sk]):
                chosen.append(shuffled_buckets[sk][c])
                cursors[sk] = c + 1
                progressed = True
                if len(chosen) >= k:
                    break
        if not progressed:
            break
    return [pool_src[i] for i in chosen]


# ---------------------------------------------------------------------------
# 4. Unified Stage 17 Interleaved SFT + Differentiable Numerical Runner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Stage17MixConfig:
    model: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    initial_checkpoint: str | None = None
    output_dir: str = "runs/inkling-v15-stage17-unified"
    max_ctx: int = 65536
    effort: float = 0.5
    lora_rank: int = 32
    total_steps: int = 150
    sft_batch_size: int = 12
    num_batch_size: int = 8
    num_every_n_steps: int = 2
    calib_warmup_steps: int = 12
    checkpoint_every: int = 25
    lr: float = 1.5e-5
    num_lr: float = 1.2e-4
    num_grad_clip_norm: float = 0.5
    shared_candidate_ids: bool = False
    num_logit_scale: float = 1.0
    num_train_tasks: int = 36
    num_eval_tasks: int = 12
    num_scaled_corpus: bool = False
    num_tracks: tuple[str, ...] = ("0", "a", "b", "c", "d", "e", "f")
    strip_short_synthetic_thinking_chars: int = 0
    sft_sources: tuple[dict[str, Any], ...] = ()


_NON_TRAIN_SPLITS = frozenset({"validation", "val", "eval", "test", "holdout", "heldout", "held-out",
                               "dev", "development", "blind", "promotion", "sealed", "hidden"})


def _reserved_evaluation_split(row):
    # A train label at the top level cannot override a sealed underlying task.
    for scope in (row, row.get("task"), row.get("metadata")):
        if isinstance(scope, dict):
            for field in ("split", "partition"):
                if str(scope.get(field) or "").strip().lower().replace("_", "-") in _NON_TRAIN_SPLITS:
                    return True
    return False


def _row_stratification_bucket(row: dict[str, Any]) -> str:
    """Extract a canonical language/track stratification bucket so `max_rows` never starves minority languages."""
    task_obj = row.get("task") if isinstance(row.get("task"), dict) else {}
    for candidate in (
        row.get("language"),
        row.get("lang"),
        task_obj.get("language"),
        task_obj.get("lang"),
        row.get("track"),
        task_obj.get("track"),
        row.get("task_type"),
        row.get("family"),
    ):
        val = str(candidate or "").strip().lower()
        if val and val not in ("unknown", "none", "null"):
            return val
    return "default"


def _stratified_downsample_rows(
    loaded: list[dict[str, Any]],
    max_rows: int,
    rng: np.random.Generator,
    axes: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically downsample `loaded` to `max_rows` via round-robin stratification across language/track buckets."""
    if len(loaded) <= max_rows:
        return loaded
    buckets: dict[tuple[str, ...], list[int]] = {}
    for idx, row in enumerate(loaded):
        if axes:
            coordinates = axes_for_row(row)
            key = tuple(coordinates[axis] for axis in axes)
        else:
            key = (_row_stratification_bucket(row),)
        buckets.setdefault(key, []).append(idx)
    if len(buckets) <= 1:
        sel = sorted(rng.choice(len(loaded), size=max_rows, replace=False).tolist())
        return [loaded[i] for i in sel]
    # Shuffle deterministically within each bucket, then pull round-robin across sorted bucket names
    ordered_keys = sorted(buckets)
    if axes:
        # Seed the bucket order too, so caps smaller than the number of families do
        # not systematically favor alphabetically early names.
        ordered_keys = [ordered_keys[i] for i in rng.permutation(len(ordered_keys))]
    shuffled: dict[tuple[str, ...], list[int]] = {}
    for k in ordered_keys:
        arr = list(buckets[k])
        perm = rng.permutation(len(arr)).tolist()
        shuffled[k] = [arr[p] for p in perm]
    picked: list[int] = []
    cursors = {k: 0 for k in ordered_keys}
    while len(picked) < max_rows:
        progressed = False
        for k in ordered_keys:
            c = cursors[k]
            if c < len(shuffled[k]):
                picked.append(shuffled[k][c])
                cursors[k] = c + 1
                progressed = True
                if len(picked) >= max_rows:
                    break
        if not progressed:
            break
    picked.sort()
    return [loaded[i] for i in picked]


def load_weighted_sft_pool(
    sources: list[dict[str, Any]],
    *,
    repo_root: Path = _REPO_ROOT,
    seed: int = 17,
    allow_non_train: bool = False,
    row_filter: Callable[[dict[str, Any]], bool] | None = None,
) -> list[dict[str, Any]]:
    """Load and deterministically interleave existing JSONL sources with `max_rows` & `repeat`.

    Automatically excludes rows tagged with an evaluation split (including blind, promotion, and sealed) unless `allow_non_train=True` or the source dict sets
    `"allow_non_train": true`, preventing accidental holdout leakage into SFT/RL pools.
    When `max_rows` downsamples a source, selection is round-robin stratified across
    `language`/`track` buckets so minority languages (e.g. Java, Go, Rust, Racket) are never starved.
    Course sources can declare balancing axes and a shared deduplication identity to select disjoint
    renderings of the same upstream programs. A staged source can declare exact
    `training_row_ids`, each of which must resolve to one eligible training row.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    seen_groups: dict[str, tuple[tuple[str, ...], set[tuple[str, ...]]]] = {}
    for src in sources:
        mix = source_options(src) if any(
            key in src for key in ("balance_by", "dedup_group", "dedup_fields", "training_row_ids")
        ) else {}
        selected_ids = set(mix.get("training_row_ids", ()))
        p = Path(src["path"])
        if not p.is_absolute():
            p = repo_root / p
        if not p.is_file():
            if src.get("optional") and not (src.get("required") or selected_ids):
                continue
            if src.get("required") or selected_ids:
                raise ValueError(f"Missing required training source: {p}")
            raise FileNotFoundError(f"Missing training source: {p}")
        weight = max(1, int(src.get("repeat", 1)))
        max_rows = src.get("max_rows")
        src_allow_non_train = not selected_ids and bool(allow_non_train or src.get("allow_non_train", False))
        with p.open("rb") as fh:
            if "sha256" in src:
                actual = hashlib.file_digest(fh, "sha256").hexdigest()
                if actual != src["sha256"]:
                    raise ValueError(f"Training source digest mismatch: {p}")
                fh.seek(0)
            loaded = []
            for lineno, ln in enumerate(fh, 1):
                if not ln.strip():
                    continue
                try:
                    loaded.append(json.loads(ln))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Malformed JSONL in {p} at line {lineno}: {exc.msg} (col {exc.colno})"
                    ) from exc
        src_allow_failed = not selected_ids and bool(src.get("allow_failed", False))
        raw_langs = src.get("languages")
        allowed_langs = (
            {str(x).strip().lower() for x in raw_langs if str(x).strip()}
            if isinstance(raw_langs, (list, tuple, set)) and raw_langs
            else None
        )
        if not src_allow_non_train or not src_allow_failed or allowed_langs is not None:
            filtered: list[dict[str, Any]] = []
            for r in loaded:
                if not src_allow_non_train:
                    if _reserved_evaluation_split(r):
                        continue
                if not src_allow_failed and r.get("passed") is False:
                    continue
                if allowed_langs is not None:
                    lang_val = str(r.get("language") or (r.get("task") or {}).get("language") or "").strip().lower()
                    if lang_val not in allowed_langs:
                        continue
                filtered.append(r)
            loaded = filtered
        if selected_ids:
            loaded = [row for row in loaded if row.get("split") == "train"
                      and isinstance(row.get("id"), str) and row["id"] in selected_ids]
            actual_ids = {row["id"] for row in loaded}
            if actual_ids != selected_ids:
                raise ValueError(f"{p}: missing or ineligible training row IDs: {sorted(selected_ids - actual_ids)[:5]}")
            if len(loaded) != len(actual_ids):
                raise ValueError(f"{p}: duplicate selected training row ID")
        if not loaded and src.get("required"):
            raise ValueError(f"No eligible rows in required training source: {p}")
        if row_filter is not None and loaded:
            loaded = [r for r in loaded if row_filter(r)]
        if group := mix.get("dedup_group"):
            if weight != 1:
                raise ValueError(f"{group}: repeated sources break course deduplication")
            fields = tuple(mix["dedup_fields"])
            group_fields, selected = seen_groups.setdefault(group, (fields, set()))
            if fields != group_fields:
                raise ValueError(f"course deduplication fields differ for group {group!r}")
            unique = {}
            for row in loaded:
                identity = dedup_identity(row, fields)
                if identity not in selected:
                    unique.setdefault(identity, row)
            loaded = list(unique.values())
        if max_rows is not None and len(loaded) > int(max_rows):
            loaded = _stratified_downsample_rows(loaded, int(max_rows), rng, mix.get("balance_by"))
        if group:
            selected.update(dedup_identity(row, fields) for row in loaded)
        strip_thinking = bool(src.get("strip_thinking", False))
        ignore_antisat = bool(src.get("ignore_antisat", False))
        src_family = str(src.get("family") or "").strip()
        for _ in range(weight):
            for r in loaded:
                row_copy = {**r, "_source_name": src.get("name", p.stem)}
                if src_family:
                    row_copy["_source_family"] = src_family
                if strip_thinking:
                    row_copy["_strip_thinking"] = True
                if ignore_antisat:
                    row_copy["_ignore_antisat"] = True
                rows.append(row_copy)
    return rows


def _safe_delete_remote_checkpoint(tinker_path: str | None) -> None:
    if not tinker_path:
        return
    try:
        import tinker
        rc = tinker.RestClient()
        rc.delete_checkpoint_from_tinker_path(tinker_path).result()
        print(f"[stage17] pruned superseded checkpoint: {tinker_path}", flush=True)
    except Exception as exc:
        print(f"[stage17] warn: failed to prune {tinker_path}: {exc}", flush=True)


def run_stage17_unified_sft(
    cfg: Stage17MixConfig,
    *,
    dry_run: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Run Stage 17 Unified Interleaved SFT (Text + Tool + Multimodal + Visual-Loop + `tinker_num`)."""
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(cfg.model)
    rname = model_info.get_recommended_renderer_name(cfg.model)
    renderer = get_renderer(rname, tokenizer)
    if cfg.shared_candidate_ids:
        # 17 pure `<|unused_*|>` special tokens (disjoint from slots 0..24 markers!)
        candidate_pool = tuple(SAFE_UNUSED_SPECIAL_IDS[25:42])
    else:
        candidate_pool = select_safe_candidate_pool(tokenizer, num_slots=24, floats_per_slot=16)

    sft_pool = load_weighted_sft_pool(list(cfg.sft_sources))
    num_train, num_eval = build_num_datasets(
        set(cfg.num_tracks),
        num_train=cfg.num_train_tasks,
        num_eval=cfg.num_eval_tasks,
        allow_fallback_images=dry_run,
        scaled=cfg.num_scaled_corpus,
    )
    calib_tasks = [t for t in num_train if num_task_track_name(t).startswith("track_0/")]

    if dry_run:
        # Check at least 1 row from EVERY configured SFT source so tool_declare + multimodal both verify!
        seen_src: set[str] = set()
        sample_rows: list[dict[str, Any]] = []
        for row in sft_pool:
            sn = str(row.get("_source_name", ""))
            if sn not in seen_src:
                seen_src.add(sn)
                sample_rows.append(row)
        sft_checked = 0
        max_sft_len = 0
        for row in sample_rows:
            if "messages" in row:
                datums, ln = build_multimodal_sft_datums(
                    renderer,
                    TrainOnWhat.CUSTOMIZED,
                    row,
                    effort=cfg.effort,
                    max_ctx=cfg.max_ctx,
                    strip_short_synthetic_thinking_chars=cfg.strip_short_synthetic_thinking_chars,
                )
                assert datums
                max_sft_len = max(max_sft_len, ln)
                sft_checked += 1
        num_checked = 0
        for task in num_train[:12]:
            mi, pos, safe_spec, datum = prepare_num_task_datum(
                renderer,
                task,
                candidate_pool,
                shared_candidate_ids=cfg.shared_candidate_ids,
                logit_scale=cfg.num_logit_scale,
            )
            assert int(mi.length) <= cfg.max_ctx
            assert len(pos) == safe_spec.num_slots
            assert datum is not None
            num_checked += 1
        return {
            "mode": "dry_run",
            "sft_sources_checked": sorted(seen_src),
            "sft_pool_size": len(sft_pool),
            "sft_checked": sft_checked,
            "max_sft_len": max_sft_len,
            "num_train_size": len(num_train),
            "num_eval_size": len(num_eval),
            "num_checked": num_checked,
            "calib_tasks": len(calib_tasks),
            "candidate_pool_size": len(candidate_pool),
            "candidate_pool_min_id": min(candidate_pool),
            "candidate_pool_max_id": max(candidate_pool),
        }

    # Live Tinker unified training loop
    import tinker
    from tinker import types

    out_dir = Path(cfg.output_dir)
    if not out_dir.is_absolute():
        out_dir = _REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    state_file = out_dir / "state.json"
    metrics_file = out_dir / "metrics.jsonl"
    t0 = time.monotonic()

    start_step = 1
    load_ckpt = cfg.initial_checkpoint
    prev_rec_train: str | None = None
    prev_rec_sampler: str | None = None
    history: list[dict[str, Any]] = []

    resuming_same_run = False
    if resume and state_file.is_file():
        st = json.loads(state_file.read_text(encoding="utf-8"))
        start_step = int(st.get("completed_step", 0)) + 1
        if st.get("recovery_training_checkpoint"):
            load_ckpt = str(st["recovery_training_checkpoint"])
            prev_rec_train = load_ckpt
            prev_rec_sampler = st.get("recovery_sampler_checkpoint")
            resuming_same_run = True
        print(f"[stage17] resuming from step {start_step} via {load_ckpt} (restore_optimizer={resuming_same_run})", flush=True)

    print(
        f"[stage17] starting unified SFT+Num: steps={start_step}..{cfg.total_steps}, "
        f"sft_pool={len(sft_pool)}, num_train={len(num_train)}, num_eval={len(num_eval)}, "
        f"init={load_ckpt}",
        flush=True,
    )

    sc = tinker.ServiceClient()
    try:
        if load_ckpt:
            if resuming_same_run and hasattr(sc, "create_training_client_from_state_with_optimizer"):
                tc = sc.create_training_client_from_state_with_optimizer(load_ckpt).result()
            else:
                tc = sc.create_training_client_from_state(load_ckpt).result()
        else:
            tc = sc.create_lora_training_client(
                base_model=cfg.model,
                rank=cfg.lora_rank,
                seed=42,
                train_mlp=True,
                train_attn=True,
                train_unembed=True,
            ).result()

        rng = np.random.default_rng(17 + start_step)
        num_train_pool = [(t,) for t in num_train]
        num_calib_pool = [
            item for item in num_train_pool if num_task_track_name(item[0]).startswith("track_0/")
        ] or num_train_pool
        print(
            f"[stage17] lazy tinker_num ready ({len(num_train_pool)} train, {len(num_calib_pool)} calib, "
            f"{len(num_eval)} eval) in {time.monotonic() - t0:.1f}s; starting step {start_step}...",
            flush=True,
        )

        sft_cursor = 0
        sft_order = list(rng.permutation(len(sft_pool))) if sft_pool else []
        num_subtrack_ema: dict[str, float] = dict(DEFAULT_NUM_FOCUS_PRIORS)

        for step in range(start_step, cfg.total_steps + 1):
            st0 = time.monotonic()
            step_rec: dict[str, Any] = {"step": step}
            prog = (step - 1) / max(1, cfg.total_steps - 1)
            cos_mult = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))

            # 1) Differentiable numerical batch (soft-bounded log1p loss to prevent gradient spikes,
            #    using Track 0 calibration heavily in first 20 steps while ALWAYS running SFT alongside!)
            do_num = step % max(1, cfg.num_every_n_steps) == 0
            if do_num and num_train_pool:
                if step <= cfg.calib_warmup_steps:
                    pool_src = num_calib_pool
                    sub_wts = None
                else:
                    pool_src = num_train_pool
                    sub_wts = compute_num_subtrack_weights(num_subtrack_ema)
                sampled_tasks = [
                    item[0] for item in sample_stratified_num_batch(pool_src, cfg.num_batch_size, rng, subtrack_weights=sub_wts)
                ]
                batch_items = [
                    (
                        t,
                        *prepare_num_task_datum(
                            renderer,
                            t,
                            candidate_pool,
                            shared_candidate_ids=cfg.shared_candidate_ids,
                            logit_scale=cfg.num_logit_scale,
                        ),
                    )
                    for t in sampled_tasks
                ]
                datums = [item[4] for item in batch_items]
                num_losses: list[float] = []
                by_tr: dict[str, list[float]] = {}
                by_tr_ratio: dict[str, list[float]] = {}

                def _num_loss_fn(_data: list[Any], logprobs_list: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
                    losses = []
                    for (task, _mi, pos, safe_spec, _d), lp in zip(batch_items, logprobs_list):
                        z = extract_multislot_log_odds(lp, pos, safe_spec)
                        lv, _m = compute_num_loss(z, task)
                        if torch.isfinite(lv):
                            # Normalize by the task's trivial z=0 baseline loss so low-scale tracks
                            # (box_qp ~0.026, 3dgs ~0.16) and high-scale tracks (ode_cheb ~13.3)
                            # contribute perfectly balanced gradients, bounded softly via log1p!
                            with torch.no_grad():
                                lv0, _ = compute_num_loss(torch.zeros_like(z), task)
                            z0_scale = (
                                lv0.detach().clamp_min(1e-3)
                                if torch.isfinite(lv0)
                                else torch.tensor(1.0, device=lv.device, dtype=lv.dtype)
                            )
                            ratio_t = lv.clamp_min(0.0) / z0_scale
                            lv_bounded = torch.log1p(ratio_t)
                            losses.append(lv_bounded)
                            val = float(lv.detach().item())
                            sk_name = num_task_track_name(task)
                            num_losses.append(val)
                            by_tr.setdefault(sk_name, []).append(val)
                            by_tr_ratio.setdefault(sk_name, []).append(float(ratio_t.detach().item()))
                    tot = torch.stack(losses).mean() if losses else torch.tensor(0.0, requires_grad=True)
                    return tot, {"num_loss": float(tot.detach().item())}

                # Linear warmup for first 10% of steps
                warmup_mult = min(1.0, step / max(1, cfg.total_steps // 10))
                tc.forward_backward_custom(datums, _num_loss_fn).result(timeout=600.0)
                tc.optim_step(
                    types.AdamParams(
                        learning_rate=cfg.num_lr * cos_mult * warmup_mult,
                        grad_clip_norm=cfg.num_grad_clip_norm,
                    )
                ).result(timeout=600.0)
                for sk_name, r_list in by_tr_ratio.items():
                    if r_list:
                        mean_r = float(sum(r_list) / len(r_list))
                        prev_r = num_subtrack_ema.get(sk_name, mean_r)
                        num_subtrack_ema[sk_name] = 0.65 * prev_r + 0.35 * mean_r
                if num_losses:
                    step_rec["num_loss"] = round(float(np.mean(num_losses)), 5)
                    step_rec["num_tracks"] = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_tr.items())}

            # 2) Unified multimodal + tool + text SFT batch (EVERY step from Step 1 — never unanchored!)
            if sft_pool:
                batch_datums: list[Any] = []
                skipped = 0
                src_counts: dict[str, int] = {}
                for _ in range(cfg.sft_batch_size):
                    if sft_cursor >= len(sft_order):
                        sft_order = list(rng.permutation(len(sft_pool)))
                        sft_cursor = 0
                    row = sft_pool[int(sft_order[sft_cursor])]
                    sft_cursor += 1
                    try:
                        ds, _ln = build_multimodal_sft_datums(
                            renderer,
                            TrainOnWhat.CUSTOMIZED,
                            row,
                            effort=cfg.effort,
                            max_ctx=cfg.max_ctx,
                            strip_short_synthetic_thinking_chars=cfg.strip_short_synthetic_thinking_chars,
                        )
                        batch_datums.extend(ds)
                        sn = str(row.get("_source_name", "unknown"))
                        src_counts[sn] = src_counts.get(sn, 0) + 1
                    except Exception as exc:
                        skipped += 1
                        if skipped <= 2:
                            print(f"[stage17] skip row {row.get('id')}: {type(exc).__name__}: {exc}", flush=True)
                if batch_datums:
                    warmup_mult = min(1.0, step / max(1, cfg.total_steps // 10))
                    fb = tc.forward_backward(batch_datums, loss_fn="cross_entropy").result(timeout=600.0)
                    tc.optim_step(types.AdamParams(learning_rate=cfg.lr * cos_mult * warmup_mult, grad_clip_norm=1.0)).result(timeout=600.0)
                    step_rec["sft_loss"] = round(float(fb.metrics.get("loss:sum", 0.0)), 5)
                    step_rec["sft_datums"] = len(batch_datums)
                    step_rec["sft_skipped"] = skipped
                    step_rec["sft_sources"] = src_counts

            step_rec["elapsed_s"] = round(time.monotonic() - st0, 2)
            history.append(step_rec)
            with metrics_file.open("a", encoding="utf-8") as mfh:
                mfh.write(json.dumps(step_rec) + "\n")

            if step <= 5 or step % 5 == 0 or step == cfg.total_steps:
                print(
                    f"[stage17] step {step:3d}/{cfg.total_steps}: "
                    f"sft={step_rec.get('sft_loss', '-')} num={step_rec.get('num_loss', '-')} "
                    f"t={step_rec['elapsed_s']}s",
                    flush=True,
                )

            # Periodic recovery checkpoint + auto-prune previous recovery checkpoint
            if cfg.checkpoint_every > 0 and step < cfg.total_steps and step % cfg.checkpoint_every == 0:
                rec_tr = tc.save_state(name=f"stage17-rec-{step:06d}").result()
                rec_sm = tc.save_weights_for_sampler(name=f"stage17-step-{step:06d}").result()
                state_payload = {
                    "completed_step": step,
                    "recovery_training_checkpoint": rec_tr.path,
                    "recovery_sampler_checkpoint": rec_sm.path,
                    "candidate_pool_size": len(candidate_pool),
                }
                state_file.write_text(json.dumps(state_payload, indent=2), encoding="utf-8")
                print(f"[stage17] saved recovery checkpoint @ step {step}: {rec_sm.path}", flush=True)
                if prev_rec_train and prev_rec_train != cfg.initial_checkpoint:
                    _safe_delete_remote_checkpoint(prev_rec_train)
                if prev_rec_sampler and prev_rec_sampler != rec_sm.path:
                    _safe_delete_remote_checkpoint(prev_rec_sampler)
                prev_rec_train = rec_tr.path
                prev_rec_sampler = rec_sm.path

        # Final save: atomically publish state pointer BEFORE pruning previous recovery checkpoint!
        saved = tc.save_state(name=f"stage17-final-{cfg.total_steps:06d}").result()
        sampler_saved = tc.save_weights_for_sampler(name=f"stage17-final-{cfg.total_steps:06d}").result()
        final_state_tmp = state_file.with_suffix(".json.tmp")
        final_state_tmp.write_text(
            json.dumps(
                {
                    "completed_step": cfg.total_steps,
                    "recovery_training_checkpoint": saved.path,
                    "recovery_sampler_checkpoint": sampler_saved.path,
                    "final": True,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        final_state_tmp.replace(state_file)
        if prev_rec_train and prev_rec_train != cfg.initial_checkpoint and prev_rec_train != saved.path:
            _safe_delete_remote_checkpoint(prev_rec_train)
        if prev_rec_sampler and prev_rec_sampler != sampler_saved.path:
            _safe_delete_remote_checkpoint(prev_rec_sampler)

        # Held-out single-prefill `tinker_num` evaluation (Tracks 0 & A-F)
        print(f"[stage17] evaluating held-out tinker_num ({len(num_eval)} tasks)...", flush=True)
        sampler = sc.create_sampling_client(model_path=sampler_saved.path).result()
        eval_by_sub: dict[str, list[dict[str, float]]] = {}
        for task in num_eval:
            try:
                mi, pos, safe_spec, _d = prepare_num_task_datum(
                    renderer,
                    task,
                    candidate_pool,
                    shared_candidate_ids=cfg.shared_candidate_ids,
                    logit_scale=cfg.num_logit_scale,
                )
                z_infer = readout_single_prefill(sampler, mi, pos, safe_spec)
                with torch.no_grad():
                    loss_e, m_e = compute_num_loss(z_infer, task)
                m_e["loss"] = float(loss_e.item())
                m_e["readout_tokens"] = float(safe_spec.num_slots)
                m_e["continuous_floats"] = float(safe_spec.effective_dim)
                eval_by_sub.setdefault(num_task_track_name(task), []).append(m_e)
            except Exception as exc:
                print(f"[stage17] num eval skip {task.task_id}: {exc}", flush=True)

        eval_num_summary = {
            k: {mk: round(float(np.mean([r[mk] for r in rows])), 5) for mk in rows[0]}
            for k, rows in sorted(eval_by_sub.items())
        }
        (out_dir / "num_scoreboard.md").write_text(
            format_comparison_markdown(eval_num_summary), encoding="utf-8"
        )

        summary = {
            "model": cfg.model,
            "initial_checkpoint": cfg.initial_checkpoint,
            "training_checkpoint": saved.path,
            "sampler_checkpoint": sampler_saved.path,
            "total_steps": cfg.total_steps,
            "sft_pool_size": len(sft_pool),
            "num_train_size": len(num_train),
            "num_eval_size": len(num_eval),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "eval_num_summary": eval_num_summary,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[stage17] DONE! sampler={sampler_saved.path}", flush=True)
        return summary
    finally:
        try:
            sc.close("success", "stage17-unified").result()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    cfg = Stage17MixConfig(
        model=str(raw.get("model", Stage17MixConfig.model)),
        initial_checkpoint=raw.get("initial_checkpoint"),
        output_dir=str(raw.get("output_dir", Stage17MixConfig.output_dir)),
        max_ctx=int(raw.get("max_ctx", 65536)),
        effort=float(raw.get("effort", 0.5)),
        lora_rank=int(raw.get("lora_rank", 32)),
        total_steps=int(raw.get("total_steps", 150)),
        sft_batch_size=int(raw.get("sft_batch_size", 12)),
        num_batch_size=int(raw.get("num_batch_size", 8)),
        num_every_n_steps=int(raw.get("num_every_n_steps", 2)),
        calib_warmup_steps=int(raw.get("calib_warmup_steps", 12)),
        checkpoint_every=int(raw.get("checkpoint_every", 25)),
        lr=float(raw.get("lr", 1.5e-5)),
        num_lr=float(raw.get("num_lr", 1.2e-4)),
        num_grad_clip_norm=float(raw.get("num_grad_clip_norm", 0.5)),
        shared_candidate_ids=bool(raw.get("shared_candidate_ids", False)),
        num_logit_scale=float(raw.get("num_logit_scale", 1.0)),
        num_train_tasks=int(raw.get("num_train_tasks", 36)),
        num_eval_tasks=int(raw.get("num_eval_tasks", 12)),
        num_scaled_corpus=bool(raw.get("num_scaled_corpus", False)),
        num_tracks=tuple(raw.get("num_tracks", ("0", "a", "b", "c", "d", "e", "f"))),
        strip_short_synthetic_thinking_chars=int(raw.get("strip_short_synthetic_thinking_chars", 0)),
        sft_sources=tuple(raw.get("sft_sources", ())),
    )
    res = run_stage17_unified_sft(cfg, dry_run=args.dry_run, resume=args.resume)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
