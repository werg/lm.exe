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

CORE_EXECUTION_DISCIPLINE = (
    "\n\n[Execution Discipline]\n"
    "- Work cleanly and forward: trace each state transition once in order, tracking live mutable "
    "variables, files, and outputs explicitly.\n"
    "- Do not re-derive or repeatedly double-check steps you have already verified.\n"
    "- Respect your finite output budget: as soon as execution halts or your fix is verified, "
    "stop reasoning and emit the exact requested output format immediately."
)

SPEC_LANGUAGE_DISCIPLINE = (
    "\n\n[Execution Discipline]\n"
    "- Start stepping through the program immediately, consulting the language manual inline only "
    "for the exact operator or rule you need — do NOT summarize or restate the manual upfront.\n"
    "- Trace each state transition once in order, recording live registers/stack/stores concisely.\n"
    "- Do not re-derive already-verified steps or loop over syntax uncertainty; once execution "
    "halts, stop reasoning and emit the exact requested JSON output immediately."
)

STATE_NOTE_PROTOCOL_PROMPT = (
    "\n\n[Optional Reasoning Checkpoint — Computational State Note]\n"
    "- On very long or multi-phase computations, if your reasoning gets long or after completing a "
    "major phase, you may pause BEFORE the final answer and emit a free-form "
    "<state_note>...</state_note> block recording your exact current computational state "
    "(live variables, stack/memory/files mutated so far, invariants established, and the exact "
    "next step).\n"
    "- When you emit a <state_note> without the final answer, the harness clears your prior "
    "scratchpad and resumes cleanly from your note with a fresh reasoning budget.\n"
    "- Only use <state_note> when the task genuinely benefits from resetting scratchpad length; "
    "if you can finish directly in one pass, emit the final answer straight away."
)


def enhance_system_prompt(
    content: Any,
    *,
    mode: str = "core",
    allow_state_note: bool = False,
) -> Any:
    """Idempotently append execution-discipline (and optional state-note) guidance to a system message."""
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
    if allow_state_note and _STATE_NOTE_MARKER not in base_txt:
        addon += STATE_NOTE_PROTOCOL_PROMPT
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
) -> list[dict[str, Any]]:
    """Return a copy of `messages` with upgraded system-prompt discipline applied idempotently."""
    out = [copy.deepcopy(dict(m)) for m in messages]
    for m in out:
        if m.get("role") == "system":
            m["content"] = enhance_system_prompt(
                m.get("content", ""),
                mode=mode,
                allow_state_note=allow_state_note,
            )
            return out
    # No system message present — prepend one cleanly
    sys_text = enhance_system_prompt(
        "You are a precise software execution and verification engine.",
        mode=mode,
        allow_state_note=allow_state_note,
    )
    out.insert(0, {"role": "system", "content": sys_text})
    return out
