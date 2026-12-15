"""Shared, model-agnostic execution & reasoning discipline prompts for training and evals.

Designed to provide realistic, fair operational context across all models (Base, lm.exe, and
external baselines) without relying on training-only conventions:
- Clear step-once execution discipline (avoiding anxious re-checking loops and cap truncation)
- Explicit budget & commit discipline (emit final JSON/code immediately once execution halts)
- Optional free-form `<state_note>...</state_note>` mid-reasoning self-interrupt protocol for
  long computations (distinct from multi-turn `context.handover` external tool compaction)
"""
from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

_DISCIPLINE_MARKER = "[Execution Discipline]"
_STATE_NOTE_MARKER = "<state_note>"
_WASM_STRATEGY_MARKER = "[WASM Lift-First Strategy]"
_OPT_STRATEGY_MARKER = "[Optimization Budget Strategy]"
_TRANSFORM_STRATEGY_MARKER = "[Bounded Transform & Verify Strategy]"
_PSEUDO_STRATEGY_MARKER = "[Shared IR Discipline]"
_SCRATCH_STRATEGY_MARKER = "[External Scratch Memory]"

EXTERNAL_SCRATCH_MEMORY_STRATEGY = (
    "\n\n[External Scratch Memory]\n"
    "- Private, passive, untracked scratch storage (`scratch://` via `repo.edit`/`repo.read`/`repo.search`/`repo.list`, "
    "or `scratch.mem` batched `set`/`get`/`patch`/`bytes_set`/`bytes_get`/`keys`/`search`) persists across "
    "`context.handover` and is NEVER graded as task output.\n"
    "- Follow this offload pseudocode on large-data / multi-file tasks:\n"
    "  ```pseudo\n"
    "  if state_size > 30 lines or mutable_entries > 64:\n"
    "      offload(scratch, key_or_path, data)          # write once; do NOT re-copy inline in thinking\n"
    "      keep_pointer_in_thinking(key_or_path)        # track only keys/paths & invariants\n"
    "  before context.handover:\n"
    "      flush_live_tables_to_scratch(); pass only scratch keys/paths in handover state\n"
    "  when accessing large scratch state:\n"
    "      scan with keys/search/repo.search, then read only needed path/start..end/bytes_get slice\n"
    "  ```\n"
    "- On small tasks, skip scratch and solve directly. Final deliverables still go to `dst://` or final answer."
)

TRANSFORM_BOUNDED_VERIFY_STRATEGY = (
    "\n\n[Bounded Transform & Verify Strategy]\n"
    "- Inspect `src://` first with `repo.atlas` and parallel-batched `repo.read` calls (`{\"requests\":[...]}` for up to 12 files/slices per turn — NEVER waste turns reading 1 file at a time) before writing.\n"
    "- Keep `<thinking>` brief (~300–800 tokens max per turn) before emitting `<write_file>` or `<tool_call>`—NEVER draft full target source files or full `.ir.json` verbatim inside `<thinking>` (drafting full files in thinking causes per-turn truncation!). Write directly to `dst://` or `scratch://` and iterate via `repo.run_test`.\n"
    "- Prefer zero-escape `<write_file path=\"dst://...\">\n...raw file contents...\n</write_file>` blocks (you can emit multiple `<write_file>` blocks in one turn to write related modules in parallel with zero JSON string escaping!), or `repo.edit` with `json_content` for `.json`/`.ir.json` files.\n"
    "- Use `context.handover` with a concise `state` work note (referencing `scratch://` paths) before running low on context on large repositories.\n"
    "- Always run `repo.run_test` with `{}` and fix every reported build or semantic mismatch, then end with a "
    "concise final text response with NO `<tool_call>` or `<write_file>` once public tests pass."
)

SHARED_IR_DISCIPLINE_STRATEGY = (
    "\n\n[Shared IR Discipline]\n"
    "- Follow the exact `lm.pseudo/1` node structure, export ABI, and value types.\n"
    "- Keep `<thinking>` brief (<500 tokens) before writing `.ir.json` files and emit compact minified JSON (or one module per turn) so `<write_file>` closes cleanly without hitting per-turn token limits.\n"
    "- When executing or verifying a shared-IR module, track every return value, exception/exit status, "
    "stdout/stderr stream, and final filesystem byte/mode delta—never omit the return value."
)

WASM_LIFT_FIRST_STRATEGY = (
    "\n\n[WASM Lift-First Strategy]\n"
    "- Lift lazily from the entry function only up to the next host import call—emit host tool calls "
    "immediately as you reach them instead of lifting the entire WASM module before your first tool call.\n"
    "- Lift each relevant WASM/binary function and data segment into a compact high-level C/pseudocode "
    "summary (recognizing string, buffer, decompression, parsing, or arithmetic helpers), then execute that lifted logic "
    "directly. Do NOT simulate loops or byte/string parsing one instruction at a time.\n"
    "- If linear memory or buffer state spans multiple phases, checkpoint concise live buffer/offset summaries "
    "via `context.handover` before approaching turn token limits."
)

OPTIMALITY_FEASIBLE_FIRST_STRATEGY = (
    "\n\n[Optimization Budget Strategy]\n"
    "- Derive a clean, verified feasible baseline solution FIRST within a concise scratchpad (<2,500 "
    "thought tokens), then make at most 1–2 high-leverage refinements before emitting the exact requested "
    "JSON/code well before the output limit.\n"
    "- Never spend your entire token budget chasing marginal algebraic rewrites or hand-simulating long "
    "rollouts with no final output."
)

CORE_EXECUTION_DISCIPLINE = (
    "\n\n[Execution Discipline]\n"
    "- Work cleanly and forward: trace each state transition once in order, tracking live mutable "
    "variables, files, and outputs explicitly.\n"
    "- Batch independent tool calls in a single turn whenever data dependencies allow (e.g., independent "
    "read/stat/env/code.load calls or multi-op `scratch.mem` batches) instead of 1-call-per-turn chains.\n"
    "- Do not re-derive or repeatedly double-check steps you have already verified.\n"
    "- Respect your finite output budget: as soon as execution halts or your fix is verified, "
    "stop reasoning and emit the exact requested output format immediately."
)

SPEC_LANGUAGE_DISCIPLINE = (
    "\n\n[Execution Discipline]\n"
    "- Start stepping through the program immediately, consulting the language manual inline only "
    "for the exact operator or rule you need — do NOT summarize or restate the manual upfront.\n"
    "- Use a compact 1-line-per-step state table (`step | op | stack/array/registers`) instead of "
    "prose paragraphs, recording live stores concisely.\n"
    "- Do not re-derive already-verified steps or loop over syntax uncertainty; if you catch yourself "
    "re-checking a step, stop immediately and continue forward from the last recorded state. Once "
    "execution halts, emit the exact requested JSON output immediately."
)

STATE_NOTE_PROTOCOL_PROMPT = (
    "\n\n[Optional Reasoning Checkpoint — Computational State Note]\n"
    "- On very long or multi-phase computations, if your reasoning gets long or after completing a "
    "major phase, you may pause BEFORE the final answer and emit a compact "
    "<state_note>...</state_note> block recording your exact current computational state "
    "(prefer structured key-value/JSON fields: phase, files_read, live_state, invariants, next_step).\n"
    "- When you emit a <state_note> without the final answer, the harness clears your prior "
    "scratchpad and resumes cleanly from your note with a fresh reasoning budget.\n"
    "- Only use <state_note> when the task genuinely benefits from resetting scratchpad length; "
    "if you can finish directly in one pass, emit the final answer straight away."
)


def _detect_strategy_cues(messages: Sequence[Mapping[str, Any]]) -> tuple[bool, bool, bool, bool]:
    """Detect WASM, Wave-50 optimization, Stage 5 repo-transform, and lm.pseudo/1 IR tasks.

    Inspects ONLY the initial `user` task prompt(s) before the first `assistant`/`tool` turn
    so tool outputs (e.g. reading a repo file mentioning "huffman" or "(module") never trigger
    spurious mid-episode strategy blocks.
    """
    chunks: list[str] = []
    for m in messages:
        role = m.get("role")
        if role in ("assistant", "tool"):
            break
        if role != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, Mapping) and p.get("type") == "text":
                    chunks.append(str(p.get("text") or ""))
        elif isinstance(c, str):
            chunks.append(c)
    body = "\n".join(chunks).lower()
    is_wasm = (
        "```wasm-ir" in body
        or "```wat" in body
        or "execute this webassembly module" in body
        or ".wasm" in body
        or "webassembly" in body
        or "wasm-oss" in body
        or "stripped elf" in body
        or ("(module" in body and "(func" in body)
    )
    is_opt = any(
        sig in body
        for sig in (
            "minimize weighted arithmetic operation cost",
            "minimal-cost combinational verilog rtl",
            "pack these ",
            "plan the shortest collision-free 2d polyline",
            "optimize compact scalar controller parameters",
            "fit 4 compact physical",
            "lossless mdl",
            "compression codec",
            "minimize makespan",
            "maximize cut weight",
            "minimum vertex cover",
            "2d convex hull",
            "connected weighted subgraph",
            "minimum spanning tree",
            "huffman",
            "shortest path",
            "discrete fourier",
            "spectral",
            "polyline",
        )
    )
    is_transform = ("target contract" in body and "repo.run_test" in body)
    is_pseudo = ("lm.pseudo/1" in body or "lm.pseudo" in body)
    return is_wasm, is_opt, is_transform, is_pseudo


def enhance_system_prompt(
    content: Any,
    *,
    mode: str = "core",
    allow_state_note: bool = False,
    wasm_lift_first: bool = False,
    optimality_budget: bool = False,
    transform_verify: bool = False,
    shared_ir: bool = False,
    allow_scratch_memory: bool = False,
) -> Any:
    """Idempotently append execution-discipline (and optional strategy/state-note) guidance to a system message."""
    addon = ""
    base_txt = (
        "".join(
            str(p.get("text") or "")
            for p in content
            if isinstance(p, Mapping) and p.get("type") == "text"
        )
        if isinstance(content, list)
        else str(content or "")
    )
    if _DISCIPLINE_MARKER not in base_txt:
        addon += SPEC_LANGUAGE_DISCIPLINE if mode == "spec" else CORE_EXECUTION_DISCIPLINE
    if wasm_lift_first and _WASM_STRATEGY_MARKER not in base_txt:
        addon += WASM_LIFT_FIRST_STRATEGY
    if optimality_budget and _OPT_STRATEGY_MARKER not in base_txt:
        addon += OPTIMALITY_FEASIBLE_FIRST_STRATEGY
    if transform_verify and _TRANSFORM_STRATEGY_MARKER not in base_txt:
        addon += TRANSFORM_BOUNDED_VERIFY_STRATEGY
    if shared_ir and _PSEUDO_STRATEGY_MARKER not in base_txt:
        addon += SHARED_IR_DISCIPLINE_STRATEGY
    if allow_state_note and _STATE_NOTE_MARKER not in base_txt:
        addon += STATE_NOTE_PROTOCOL_PROMPT
    if allow_scratch_memory and _SCRATCH_STRATEGY_MARKER not in base_txt:
        addon += EXTERNAL_SCRATCH_MEMORY_STRATEGY
    if not addon:
        return copy.deepcopy(content)
    if isinstance(content, list):
        out = copy.deepcopy(content)
        out.append({"type": "text", "text": addon})
        return out
    return str(content or "") + addon


def enhance_messages_prompts(
    messages: Sequence[Mapping[str, Any]],
    *,
    mode: str = "core",
    allow_state_note: bool = False,
    allow_scratch_memory: bool = False,
    auto_strategy: bool = True,
) -> list[dict[str, Any]]:
    """Return a copy of `messages` with upgraded system-prompt discipline applied idempotently."""
    out = [copy.deepcopy(dict(m)) for m in messages]
    wasm_cue, opt_cue, tf_cue, ir_cue = _detect_strategy_cues(out) if auto_strategy else (False, False, False, False)
    for m in out:
        if m.get("role") == "system":
            m["content"] = enhance_system_prompt(
                m.get("content", ""),
                mode=mode,
                allow_state_note=allow_state_note,
                wasm_lift_first=wasm_cue,
                optimality_budget=opt_cue,
                transform_verify=tf_cue,
                shared_ir=ir_cue,
                allow_scratch_memory=allow_scratch_memory,
            )
            return out
    # No system message present — prepend one cleanly
    sys_text = enhance_system_prompt(
        "You are a precise software execution and verification engine.",
        mode=mode,
        allow_state_note=allow_state_note,
        wasm_lift_first=wasm_cue,
        optimality_budget=opt_cue,
        transform_verify=tf_cue,
        shared_ir=ir_cue,
        allow_scratch_memory=allow_scratch_memory,
    )
    out.insert(0, {"role": "system", "content": sys_text})
    return out
