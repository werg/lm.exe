"""Free-form Computational State Note: mid-reasoning self-interrupt & continuation-scored OPSD.

Cleanly distinct from multi-turn `context.handover`:
- `context.handover` compacts *external* multi-turn tool/observation history across Bridge calls.
- `<state_note>...</state_note>` checkpoints *internal* long-horizon reasoning mid-computation,
  resetting thinking-buffer drift while preserving exact live computational state, invariants,
  and next-step plan in free-form notes-to-self.

Provides:
1. `extract_state_note` / `has_final_answer_payload` / `build_state_note_continuation_messages`
2. `run_state_note_rollout`: multi-segment inference & RL rollout loop (up to `max_segments`)
3. `run_state_note_opsd_group`: continuation-likelihood + privileged OPSD training on real OSS rows
"""
from __future__ import annotations

import copy
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from tinker_js.prompt_standards import enhance_messages_prompts

_STATE_NOTE_RE = re.compile(r"<state_note>\s*(.*?)\s*</state_note>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json|python|rust|c|cpp|go|java|js|ts|sql|sh|bash|prolog|ocaml|erlang|forth|lean|dafny|verilog|diff)?\s*\n.+?```", re.DOTALL)


def extract_state_note(visible_text: str) -> str | None:
    """Extract the last `<state_note>...</state_note>` block from visible assistant text."""
    s = str(visible_text or "")
    matches = _STATE_NOTE_RE.findall(s)
    if not matches:
        return None
    note = matches[-1].strip()
    return note if len(note) >= 12 else None


def is_state_note_interrupt(visible_text: str) -> bool:
    """Return True iff the visible output is a mid-reasoning `<state_note>` checkpoint (not a final answer)."""
    s = str(visible_text or "").strip()
    note = extract_state_note(s)
    if not note:
        return False
    # Strip the `<state_note>...</state_note>` block(s); if a fenced JSON/code final answer or
    # tool/file effect also appears outside the note, treat the turn as an action/completion rather than an interrupt.
    outside = _STATE_NOTE_RE.sub("", s).strip()
    if _CODE_FENCE_RE.search(outside):
        return False
    if "<tool_call>" in outside or "<write_file" in outside:
        return False
    if outside.startswith("{") and outside.endswith("}") and len(outside) >= 10:
        return False
    return True


def build_state_note_continuation_messages(
    base_messages: Sequence[Mapping[str, Any]],
    state_note: str,
    *,
    segment_idx: int,
    max_segments: int,
) -> list[dict[str, Any]]:
    """Append a clean `<state_note>` checkpoint turn (with prior thinking completely stripped)."""
    msgs = [copy.deepcopy(dict(m)) for m in base_messages]
    msgs.append({"role": "assistant", "content": f"<state_note>\n{state_note.strip()}\n</state_note>"})
    if segment_idx >= max_segments - 1:
        user_nudge = (
            f"[Computational State Note Recorded — Final Segment {segment_idx + 1}/{max_segments}] "
            "Continue directly from your state note above without re-deriving completed steps, "
            "and emit the exact final output now."
        )
    else:
        user_nudge = (
            f"[Computational State Note Recorded — Segment {segment_idx + 1}/{max_segments}] "
            "Continue directly from your state note above without re-deriving completed steps. "
            "Emit the final output as soon as computation terminates (or another <state_note> "
            "only if another major phase finishes)."
        )
    msgs.append({"role": "user", "content": user_nudge})
    return msgs


def _trim_partial_reasoning(thinking: str | None, visible: str | None, *, max_chars: int = 24000) -> str:
    """Assemble partial reasoning/output from a budget-capped segment while keeping context compact."""
    parts: list[str] = []
    th_s = str(thinking or "").strip()
    vis_s = str(visible or "").strip()
    if th_s:
        parts.append(th_s)
    if vis_s:
        parts.append(f"[Partial Output]\n{vis_s}")
    combined = "\n\n".join(parts).strip()
    if len(combined) <= max_chars:
        return combined
    head_len = min(4000, max_chars // 5)
    tail_len = max_chars - head_len - 64
    return combined[:head_len] + "\n\n... [earlier trace elided] ...\n\n" + combined[-tail_len:]


def build_budget_checkpoint_messages(
    base_messages: Sequence[Mapping[str, Any]],
    partial_thinking: str | None,
    partial_visible: str | None,
    *,
    segment_idx: int,
    max_segments: int,
) -> list[dict[str, Any]]:
    """Build a checkpoint-compression prompt when a non-looping segment hits its token budget."""
    msgs = [copy.deepcopy(dict(m)) for m in base_messages]
    partial = _trim_partial_reasoning(partial_thinking, partial_visible)
    msgs.append(
        {
            "role": "user",
            "content": (
                f"[Reasoning Budget Checkpoint — Segment {segment_idx + 1}/{max_segments}]\n"
                "You reached the per-segment reasoning budget before finishing. Below is your partial "
                "progress so far:\n"
                "<partial_reasoning>\n"
                f"{partial}\n"
                "</partial_reasoning>\n\n"
                "Keep thinking brief (<200 tokens) and do NOT restart from scratch. Write ONLY a concise <state_note>...</state_note> block "
                "capturing your exact verified intermediate state (live variables/stacks/tables/files, "
                "completed steps, and the exact next step to finish cleanly in the next segment). "
                "If the computation is already completely finished, you may emit the exact final answer directly."
            ),
        }
    )
    return msgs


def _looks_like_final_payload(visible_text: str) -> bool:
    """Return True if visible text contains a direct final answer payload (fenced block or JSON object)."""
    s = str(visible_text or "").strip()
    if not s:
        return False
    outside = _STATE_NOTE_RE.sub("", s).strip()
    if _CODE_FENCE_RE.search(outside):
        return True
    if outside.startswith("{") and outside.endswith("}") and len(outside) >= 10:
        return True
    return False


_DEFAULT_RPC_TIMEOUT_S = 600.0


def _fut_result(fut: Any, timeout: float = _DEFAULT_RPC_TIMEOUT_S) -> Any:
    try:
        return fut.result(timeout=timeout)
    except TypeError:
        return fut.result()


def run_state_note_rollout(
    sampler: Any,
    renderer: Any,
    base_messages: Sequence[Mapping[str, Any]],
    *,
    effort: float = 0.5,
    max_tokens: int = 8192,
    temperature: float = 0.0,
    stop_seqs: Any = None,
    max_segments: int = 3,
    max_ctx: int = 65536,
    prompt_mode: str = "core",
    budget_checkpoint_fallback: bool = True,
    budget_checkpoint_max_tokens: int = 2048,
    non_final_segment_cap: int | None = None,
) -> dict[str, Any]:
    """Run an interactive multi-segment rollout supporting spontaneous AND budget-triggered `<state_note>` checkpoints.

    Easy tasks finish in 1 segment with zero extra turns. Hard long-horizon tasks can either:
    1. Spontaneously pause with `<state_note>...</state_note>`, clear prior `<thinking>`, and continue; OR
    2. When a non-looping segment reaches `max_tokens` without finishing (`budget_checkpoint_fallback=True`),
       compress its partial reasoning into a compact `<state_note>` checkpoint and continue cleanly in the next segment.
    """
    from tinker import types
    from tinker_js.likelihood_opsd_rl import detect_turn_repetition_loop
    from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text

    msgs = enhance_messages_prompts(base_messages, mode=prompt_mode, allow_state_note=True)
    if stop_seqs is None:
        stop_seqs = renderer.get_stop_sequences()

    segments: list[dict[str, Any]] = []
    state_notes: list[str] = []
    total_gen_tokens = 0
    total_think_chars = 0
    any_loop = False
    any_trunc = False
    final_truncated = False
    budget_checkpoints = 0
    final_visible = ""
    final_thinking = ""
    final_tokens: list[int] = []

    n_segs = max(1, int(max_segments))
    for seg in range(n_segs):
        pmi = renderer.build_generation_prompt(msgs, effort=effort)
        avail = int(max_ctx) - int(pmi.length) - 16
        if avail < 256:
            any_trunc = True
            final_truncated = True
            break
        seg_budget = int(max_tokens)
        if (
            non_final_segment_cap is not None
            and int(non_final_segment_cap) > 0
            and budget_checkpoint_fallback
            and n_segs >= 2
            and seg < n_segs - 1
            and seg_budget > int(non_final_segment_cap)
        ):
            seg_budget = min(seg_budget, int(non_final_segment_cap))
        step_max = min(seg_budget, avail)
        out = _fut_result(
            sampler.sample(
                prompt=pmi,
                num_samples=1,
                sampling_params=types.SamplingParams(
                    max_tokens=step_max,
                    temperature=float(temperature),
                    stop=stop_seqs,
                ),
            )
        )
        seq = out.sequences[0]
        toks = [int(t) for t in seq.tokens]
        lps = [float(lp) for lp in (seq.logprobs or [])]
        total_gen_tokens += len(toks)
        parsed_raw = renderer.parse_response(toks)
        parsed = parsed_raw[0] if isinstance(parsed_raw, tuple) else parsed_raw
        th, vis = extract_tml_thinking_and_text(parsed)
        stop_r = str(getattr(seq, "stop_reason", "") or "")
        seg_trunc = bool(stop_r in ("length", "max_tokens", "max_length") or len(toks) >= step_max - 16)
        seg_loop = detect_turn_repetition_loop(toks, th, vis, truncated=seg_trunc)
        any_loop = any_loop or seg_loop
        any_trunc = any_trunc or seg_trunc
        final_truncated = seg_trunc
        total_think_chars += len(th or "")
        segments.append(
            {
                "segment_index": seg,
                "prompt_mi": pmi,
                "token_ids": toks,
                "logprobs": lps,
                "thinking": th,
                "visible": vis,
                "truncated": seg_trunc,
                "loop_detected": seg_loop,
            }
        )
        final_visible = vis
        final_thinking = th
        final_tokens = toks

        # Path 1: Spontaneous mid-reasoning `<state_note>` self-interrupt
        if seg < max_segments - 1 and (not seg_loop) and is_state_note_interrupt(vis):
            note = extract_state_note(vis)
            if note:
                segments[-1]["note_emitted"] = note
                segments[-1]["next_segment_idx"] = seg + 1
                state_notes.append(note)
                msgs = build_state_note_continuation_messages(
                    msgs, note, segment_idx=seg + 1, max_segments=max_segments
                )
                continue

        # Path 2: Budget-triggered `<state_note>` compression when a non-looping segment hits `max_tokens`
        if (
            budget_checkpoint_fallback
            and seg < max_segments - 1
            and seg_trunc
            and (not seg_loop)
            and (not _looks_like_final_payload(vis))
            and (th or vis)
        ):
            ck_msgs = build_budget_checkpoint_messages(
                msgs, th, vis, segment_idx=seg, max_segments=max_segments
            )
            # Use zero thinking effort on budget-checkpoint turns so the model immediately emits
            # a compact `<state_note>...</state_note>` instead of burning the checkpoint budget in <think>
            ck_pmi = renderer.build_generation_prompt(ck_msgs, effort=0.0)
            ck_avail = int(max_ctx) - int(ck_pmi.length) - 16
            if ck_avail >= 256:
                ck_max = min(int(budget_checkpoint_max_tokens), ck_avail)
                ck_out = _fut_result(
                    sampler.sample(
                        prompt=ck_pmi,
                        num_samples=1,
                        sampling_params=types.SamplingParams(
                            max_tokens=ck_max,
                            temperature=float(temperature),
                            stop=stop_seqs,
                        ),
                    )
                )
                ck_seq = ck_out.sequences[0]
                ck_toks = [int(t) for t in ck_seq.tokens]
                ck_lps = [float(lp) for lp in (ck_seq.logprobs or [])]
                total_gen_tokens += len(ck_toks)
                ck_parsed_raw = renderer.parse_response(ck_toks)
                ck_parsed = ck_parsed_raw[0] if isinstance(ck_parsed_raw, tuple) else ck_parsed_raw
                ck_th, ck_vis = extract_tml_thinking_and_text(ck_parsed)
                ck_stop_r = str(getattr(ck_seq, "stop_reason", "") or "")
                ck_trunc = bool(ck_stop_r in ("length", "max_tokens", "max_length") or len(ck_toks) >= ck_max - 16)
                ck_loop = detect_turn_repetition_loop(ck_toks, ck_th, ck_vis, truncated=ck_trunc)
                any_loop = any_loop or ck_loop
                total_think_chars += len(ck_th or "")
                segments.append(
                    {
                        "segment_index": seg,
                        "is_checkpoint_turn": True,
                        "prompt_mi": ck_pmi,
                        "token_ids": ck_toks,
                        "logprobs": ck_lps,
                        "thinking": ck_th,
                        "visible": ck_vis,
                        "truncated": ck_trunc,
                        "loop_detected": ck_loop,
                    }
                )
                if not ck_loop:
                    # If the model was already done and emitted the final JSON/code directly, accept it!
                    if (not ck_trunc) and _looks_like_final_payload(ck_vis) and (not is_state_note_interrupt(ck_vis)):
                        final_visible = ck_vis
                        final_thinking = ck_th or th
                        final_tokens = ck_toks
                        final_truncated = False
                        budget_checkpoints += 1
                        break
                    note = extract_state_note(ck_vis)
                    if not note and ck_vis:
                        # Recover unclosed `<state_note>` body or clean visible summary if cap clipped closing tag
                        _open_m = re.search(r"<state_note>\s*(.+)", ck_vis, re.DOTALL | re.IGNORECASE)
                        if _open_m and len(_open_m.group(1).strip()) >= 24:
                            note = _open_m.group(1).strip()[:4000]
                        elif len(ck_vis.strip()) >= 24:
                            note = ck_vis.strip()[:4000]
                    if not note:
                        # Last-resort compact recovery from thinking tail when checkpoint turn emitted no visible text
                        fallback_src = (ck_th or th or "").strip()
                        if len(fallback_src) >= 48:
                            note = fallback_src[-2400:].strip()
                    if note:
                        segments[-1]["note_emitted"] = note
                        segments[-1]["next_segment_idx"] = seg + 1
                        budget_checkpoints += 1
                        state_notes.append(note)
                        msgs = build_state_note_continuation_messages(
                            msgs, note, segment_idx=seg + 1, max_segments=max_segments
                        )
                        continue
        break

    return {
        "segments": segments,
        "state_notes": state_notes,
        "state_note_count": len(state_notes),
        "budget_checkpoints": budget_checkpoints,
        "max_segments": max(1, int(max_segments)),
        "final_visible": final_visible,
        "final_thinking": final_thinking,
        "final_tokens": final_tokens,
        "total_gen_tokens": total_gen_tokens,
        "total_think_chars": total_think_chars,
        "truncated": final_truncated,
        "any_segment_truncated": any_trunc,
        "loop_detected": any_loop,
        "messages": msgs,
    }


def _format_segment_assistant_message(
    thinking: str | None,
    visible: str,
    *,
    trainable: bool = True,
) -> dict[str, Any]:
    th = str(thinking or "").strip()
    vis = str(visible or "")
    if th:
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": th},
                {"type": "text", "text": vis},
            ],
        }
    else:
        msg = {"role": "assistant", "content": vis}
    if not trainable:
        msg["trainable"] = False
    return msg


def build_state_note_distill_messages(
    base_prompt_msgs: Sequence[Mapping[str, Any]],
    sn_res: Mapping[str, Any],
    *,
    prompt_mode: str = "core",
) -> list[dict[str, Any]]:
    """Build clean multi-segment distill messages preserving intermediate `<state_note>` turns.

    - Single-segment rollouts (no `<state_note>`) produce `base_prompt_msgs + [final_assistant]`.
    - Spontaneous `<state_note>` rollouts keep all `<state_note>` assistant turns (`trainable=True`)
      plus their continuation nudges and the final completion so both SFT and Lane 2d train
      writing AND resuming from `<state_note>`.
    - Budget-triggered checkpoint rollouts mark the recovered `<state_note>` assistant turn
      `trainable=False` (excluding the truncated Segment 0 / partial_reasoning wrapper) while
      keeping the clean post-note continuation segment `trainable=True`.
    """
    final_msg = _format_segment_assistant_message(
        sn_res.get("final_thinking"),
        str(sn_res.get("final_visible") or ""),
        trainable=True,
    )
    if int(sn_res.get("state_note_count") or 0) <= 0:
        return [copy.deepcopy(dict(m)) for m in base_prompt_msgs] + [final_msg]

    max_segs = max(2, int(sn_res.get("max_segments") or 3))
    msgs = enhance_messages_prompts(base_prompt_msgs, mode=prompt_mode, allow_state_note=True)
    segments = list(sn_res.get("segments") or [])
    notes_added = 0
    for sg in segments:
        note = sg.get("note_emitted")
        if not note:
            continue
        next_idx = int(sg.get("next_segment_idx") or (notes_added + 1))
        is_ck = bool(sg.get("is_checkpoint_turn"))
        cont_step = build_state_note_continuation_messages(
            [], str(note), segment_idx=next_idx, max_segments=max_segs
        )
        # cont_step[0] is assistant `<state_note>`, cont_step[1] is continuation user nudge
        if is_ck:
            note_msg = dict(cont_step[0])
            note_msg["trainable"] = False
        else:
            note_msg = _format_segment_assistant_message(
                sg.get("thinking"),
                str(sg.get("visible") or cont_step[0]["content"]),
                trainable=True,
            )
        msgs.append(note_msg)
        msgs.append(dict(cont_step[1]))
        notes_added += 1

    # Fallback if caller supplied an sn_res without `note_emitted` markers on segments
    if notes_added == 0:
        for idx, note in enumerate(sn_res.get("state_notes") or []):
            cont_step = build_state_note_continuation_messages(
                [], str(note), segment_idx=idx + 1, max_segments=max_segs
            )
            note_msg = dict(cont_step[0])
            if int(sn_res.get("budget_checkpoints") or 0) > 0:
                note_msg["trainable"] = False
            msgs.append(note_msg)
            msgs.append(dict(cont_step[1]))

    msgs.append(final_msg)
    return msgs


def select_state_note_target_turn(
    turns: Sequence[Mapping[str, Any]],
    *,
    rng: Any = None,
    tool_turn_boost: float = 1.8,
) -> dict[str, Any] | None:
    """Pick a substantial non-state-note target turn (favoring heavy tool/effect and synthesis turns)."""
    candidates = [
        dict(t)
        for t in turns
        if t.get("target_action_tokens")
        and (not t.get("is_state_note"))
        and str(t.get("operation") or "") != "state_note"
    ]
    if not candidates:
        return None
    substantial = [t for t in candidates if len(t.get("target_action_tokens") or ()) >= 16]
    pool = substantial if substantial else candidates
    if len(pool) == 1:
        return pool[0]
    boost = max(1.0, float(tool_turn_boost))
    weights = np.array(
        [
            (boost if t.get("is_tool_call") else 1.0)
            * math.log2(2.0 + float(len(t.get("target_action_tokens") or ())))
            for t in pool
        ],
        dtype=np.float64,
    )
    if rng is not None:
        probs = weights / float(weights.sum())
        idx = int(rng.choice(len(pool), p=probs))
        return pool[idx]
    # Deterministic fallback: highest weight, tie-breaking toward later turn
    best_idx = max(range(len(pool)), key=lambda i: (float(weights[i]), i))
    return pool[best_idx]


def _build_state_note_request_messages(
    prefix_messages: Sequence[Mapping[str, Any]],
    *,
    is_tool_turn: bool = False,
    operation: str = "complete",
) -> list[dict[str, Any]]:
    """Ask the student to emit a compact mid-computation `<state_note>...</state_note>` checkpoint."""
    msgs = enhance_messages_prompts(prefix_messages, mode="core", allow_state_note=True)
    if is_tool_turn:
        op_hint = f" (`{operation}`)" if operation and operation != "complete" else ""
        prompt_text = (
            f"[Mid-Computation Checkpoint] Before emitting the next tool action / file edit{op_hint}, "
            "pause and write ONLY a concise <state_note>...</state_note> block recording the exact "
            "intermediate state, verified findings/invariants/target file paths, and the exact next "
            "effect to execute in the next segment. Do NOT emit <tool_call>, <write_file>, or final JSON/code yet."
        )
    else:
        prompt_text = (
            "[Mid-Computation Checkpoint] Before producing the final answer, pause and write ONLY a "
            "concise <state_note>...</state_note> block recording the exact intermediate state, "
            "key variables/data structures/invariants, and the exact remaining steps needed to finish "
            "this computation cleanly in the next segment. Do NOT emit the final JSON/code yet."
        )
    msgs.append({"role": "user", "content": prompt_text})
    return msgs


def run_state_note_opsd_group(
    sampler: Any,
    teacher_sampler: Any | None,
    renderer: Any,
    row: Mapping[str, Any],
    thinking_ids: tuple[int, int, int],
    *,
    effort: float = 0.5,
    group_size: int = 4,
    max_ctx: int = 65536,
    max_note_tokens: int = 2048,
    temperature: float = 0.85,
    temperature_spread: float = 0.0,
    opsd_coef: float = 0.20,
    opsd_clip: float = 5.0,
    opsd_center_deltas: bool = False,
    reference_sampler: Any | None = None,
    reference_kl_coef: float = 0.0,
    reference_kl_clip: float = 20.0,
    std_floor: float = 0.5,
    length_norm_power: float = 1.0,
    delta_norm: float | None = None,
    clamp_fail_positive_adv: bool = True,
    rng: Any = None,
    tool_turn_boost: float = 1.8,
    train_continuation: bool = True,
    continuation_max_thought_tokens: int = 2048,
    continuation_group_size: int = 2,
    continuation_concise_bonus_nats: float = 1.0,
    continuation_target_anchor_weight: float = 0.0,
    continuation_tool_turn_anchor_weight: float = 0.0,
) -> dict[str, Any]:
    """Train two-sided `<state_note>` checkpoints via continuation log-likelihood + privileged OPSD.

    For a hard/long real-OSS row (single-turn OR multi-turn effect segment):
    1. Select a substantial non-note target turn (favoring heavy `<write_file>`/tool effect & synthesis turns).
    2. Side 1 (Writer): Student generates `group_size` candidate `<state_note>...</state_note>` checkpoints;
       for each valid note, strip pre-note `<thinking>` and score exact continuation log-likelihood
       `log P(gold_target | prefix, <state_note>)` (effort=0.0) + privileged OPSD + Ref-KL.
    3. Side 2 (Reader/Resumer, when `train_continuation=True`): Take the highest-scoring valid `<state_note>`
       and run a fast effect-segment `run_likelihood_opsd_turn_group` on
       `prefix + <state_note> + continuation_nudge -> <thinking> -> gold_target` so the policy also learns
       to resume cleanly from `<state_note>` without re-deriving completed steps.
    """
    from tinker import types
    from tinker_js.likelihood_opsd_rl import (
        _append_tokens_to_model_input,
        _prepend_hint_to_prefix,
        build_privileged_hint_text,
        combine_token_deltas,
        compute_opsd_token_deltas,
        compute_reference_kl_deltas,
        detect_repetition_loop,
        detect_token_repetition_loop,
        extract_turn_targets_from_row,
        run_likelihood_opsd_turn_group,
    )
    from tinker_js.multimodal_stage17 import (
        extract_tml_thinking_and_text,
        hydrate_multimodal_messages,
    )
    from tinker_js.stage17b_unified_rl import build_multimodal_rl_datum

    turns = extract_turn_targets_from_row(renderer, row, thinking_ids, effort=effort, max_ctx=max_ctx)
    if not turns:
        return {"skipped": True, "datums": []}
    target_turn = select_state_note_target_turn(turns, rng=rng, tool_turn_boost=tool_turn_boost)
    if target_turn is None:
        return {"skipped": True, "datums": []}
    target_tokens = list(target_turn["target_action_tokens"])
    if not target_tokens:
        return {"skipped": True, "datums": []}

    raw_msgs = row.get("messages") or []
    t_msg_idx = int(target_turn["message_index"])
    is_tool_turn = bool(target_turn.get("is_tool_call"))
    target_op = str(target_turn.get("operation") or "complete")
    prefix_msgs = hydrate_multimodal_messages(raw_msgs[:t_msg_idx], training=False)
    enhanced_prefix_msgs = enhance_messages_prompts(prefix_msgs, mode="core", allow_state_note=True)
    note_req_msgs = _build_state_note_request_messages(
        enhanced_prefix_msgs, is_tool_turn=is_tool_turn, operation=target_op
    )
    note_prompt_mi = renderer.build_generation_prompt(note_req_msgs, effort=effort)
    avail = int(max_ctx) - int(note_prompt_mi.length) - 32
    if avail < 512:
        return {"skipped": True, "datums": []}

    step_max = min(int(max_note_tokens), avail)
    stop_seqs = renderer.get_stop_sequences()
    out = _fut_result(
        sampler.sample(
            prompt=note_prompt_mi,
            num_samples=int(group_size),
            sampling_params=types.SamplingParams(
                max_tokens=step_max,
                temperature=float(temperature),
                stop=stop_seqs,
            ),
        )
    )

    # Build globally-prepended teacher prompt for OPSD on the state note tokens (reused for Side 2)
    hint_text: str = ""
    teacher_note_mi: Any = None
    if teacher_sampler is not None and opsd_coef > 0.0:
        hint_text = build_privileged_hint_text(
            raw_msgs, turn_msg_index=t_msg_idx, row=row, max_hint_chars=4000
        )
        if hint_text:
            t_msgs = _prepend_hint_to_prefix(note_req_msgs, hint_text)
            cand_t_mi = renderer.build_generation_prompt(t_msgs, effort=effort)
            if int(cand_t_mi.length) + step_max + 32 <= int(max_ctx):
                teacher_note_mi = cand_t_mi

    msg_model_id, content_thinking_id, _end_id = thinking_ids
    cont_lls: list[float] = []
    valid_flags: list[bool] = []
    loop_count = 0
    note_lens: list[int] = []
    cand_records: list[dict[str, Any]] = []

    for seq in out.sequences:
        toks = [int(t) for t in seq.tokens]
        lps = [float(lp) for lp in (seq.logprobs or [])]
        if not toks or len(toks) != len(lps):
            continue
        tok_loop, _ = detect_token_repetition_loop(toks)
        parsed_raw = renderer.parse_response(toks)
        parsed = parsed_raw[0] if isinstance(parsed_raw, tuple) else parsed_raw
        th, vis = extract_tml_thinking_and_text(parsed)
        txt_loop = bool(detect_repetition_loop(th or "")["is_loop"] or detect_repetition_loop(vis or "")["is_loop"])
        is_loop = bool(tok_loop or txt_loop)
        is_trunc = bool(len(toks) >= step_max - 16)
        note = extract_state_note(vis)
        is_valid = bool(note is not None and (not is_loop) and (not is_trunc) and is_state_note_interrupt(vis))
        if is_loop:
            loop_count += 1

        cont_ll = -12.0
        if is_valid and note is not None:
            note_lens.append(len(note))
            cont_msgs = build_state_note_continuation_messages(
                enhanced_prefix_msgs, note, segment_idx=1, max_segments=2
            )
            cont_prompt_mi = renderer.build_generation_prompt(cont_msgs, effort=0.0)
            if int(cont_prompt_mi.length) + len(target_tokens) + 16 <= int(max_ctx):
                full_cont_mi = _append_tokens_to_model_input(cont_prompt_mi, target_tokens)
                lp_vals = _fut_result(sampler.compute_logprobs(full_cont_mi))
                if lp_vals is not None and len(lp_vals) >= len(target_tokens):
                    t_lps = [float(v) for v in lp_vals[-len(target_tokens) :] if v is not None]
                    if t_lps:
                        cont_ll = float(np.mean(t_lps))
        elif is_loop:
            cont_ll = -18.0
        elif is_trunc:
            cont_ll = -15.0

        cont_lls.append(cont_ll)
        valid_flags.append(is_valid)
        cand_records.append(
            {
                "toks": toks,
                "lps": lps,
                "note": note,
                "is_valid": is_valid,
                "is_loop": is_loop,
                "is_trunc": is_trunc,
                "cont_ll": cont_ll,
            }
        )

    if len(cand_records) < 2:
        return {"skipped": True, "datums": [], "loop_count": loop_count}

    arr = np.asarray(cont_lls, dtype=np.float64)
    mean_v = float(np.mean(arr))
    std_v = max(float(std_floor), float(np.std(arr)))
    advs = [float(np.clip((v - mean_v) / std_v, -3.0, 3.0)) for v in cont_lls]
    if clamp_fail_positive_adv:
        advs = [min(0.0, a) if not ok else a for a, ok in zip(advs, valid_flags)]

    datums: list[Any] = []
    opsd_active = 0
    ref_kls: list[float] = []
    cand_lens = [len(r["toks"]) for r in cand_records if r.get("toks")]
    if delta_norm is not None:
        eff_delta_norm = max(1.0, float(delta_norm))
    elif cand_lens and float(length_norm_power) > 0.0:
        eff_delta_norm = max(1.0, float(np.mean(cand_lens)) ** float(length_norm_power))
    else:
        eff_delta_norm = 1.0
    for rec, adv in zip(cand_records, advs):
        toks = rec["toks"]
        lps = rec["lps"]
        opsd_deltas: list[float] | None = None
        if (
            teacher_note_mi is not None
            and teacher_sampler is not None
            and rec["is_valid"]
            and opsd_coef > 0.0
            and int(teacher_note_mi.length) + len(toks) <= int(max_ctx)
        ):
            try:
                t_full_mi = _append_tokens_to_model_input(teacher_note_mi, toks)
                t_vals = _fut_result(teacher_sampler.compute_logprobs(t_full_mi))
                if t_vals is not None and len(t_vals) >= len(toks):
                    t_lps = [float(v) for v in t_vals[-len(toks) :] if v is not None]
                    if len(t_lps) == len(toks):
                        od, _mr = compute_opsd_token_deltas(
                            lps,
                            t_lps,
                            opsd_coef=opsd_coef,
                            opsd_clip=opsd_clip,
                            center_deltas=opsd_center_deltas,
                        )
                        opsd_deltas = od
                        opsd_active += 1
            except Exception:
                pass

        if abs(adv) <= 1e-6 and opsd_deltas is None:
            continue

        kl_deltas: list[float] | None = None
        if reference_sampler is not None and reference_kl_coef > 0.0:
            try:
                kd, mkl = compute_reference_kl_deltas(
                    reference_sampler,
                    note_prompt_mi,
                    toks,
                    lps,
                    kl_coef=reference_kl_coef,
                    kl_clip=reference_kl_clip,
                    max_ctx=max_ctx,
                )
                if kd is not None:
                    kl_deltas = kd
                    ref_kls.append(mkl)
            except Exception:
                pass

        comb = combine_token_deltas(opsd_deltas, kl_deltas, length=len(toks))
        d = build_multimodal_rl_datum(
            note_prompt_mi,
            toks,
            lps,
            adv,
            max_ctx=max_ctx,
            length_norm_power=length_norm_power,
            token_advantage_deltas=comb,
            delta_norm=eff_delta_norm,
        )
        if d is not None:
            datums.append(d)

    # Side 2 (Reader/Resumer): train post-`<state_note>` continuation thinking via effect-segment Likelihood RL
    cont_datums_count = 0
    cont_terminated_count = 0
    cont_group_size_actual = 0
    cont_mean_ll: float | None = None
    cont_anchor_datums = 0
    cont_opsd_active = 0
    valid_recs = [r for r in cand_records if r["is_valid"] and r.get("note")]
    if train_continuation and valid_recs:
        best_rec = max(valid_recs, key=lambda r: float(r["cont_ll"]))
        try:
            best_cont_msgs = build_state_note_continuation_messages(
                enhanced_prefix_msgs,
                str(best_rec["note"]),
                segment_idx=1,
                max_segments=2,
            )
            cont_prefix_mi = renderer.build_generation_prompt(best_cont_msgs, effort=effort)
            cont_think_mi = _append_tokens_to_model_input(
                cont_prefix_mi, [msg_model_id, content_thinking_id]
            )
            if int(cont_think_mi.length) + len(target_tokens) + 128 <= int(max_ctx):
                teacher_cont_think_mi: Any = None
                if teacher_sampler is not None and opsd_coef > 0.0 and hint_text:
                    t_cont_msgs = _prepend_hint_to_prefix(best_cont_msgs, hint_text)
                    t_cont_pref = renderer.build_generation_prompt(t_cont_msgs, effort=effort)
                    cand_t_cont = _append_tokens_to_model_input(
                        t_cont_pref, [msg_model_id, content_thinking_id]
                    )
                    if int(cand_t_cont.length) + len(target_tokens) + 128 <= int(max_ctx):
                        teacher_cont_think_mi = cand_t_cont

                cont_turn_target = {
                    "turn_index": int(target_turn.get("turn_index", 0)),
                    "message_index": t_msg_idx,
                    "is_tool_call": is_tool_turn,
                    "is_state_note": False,
                    "after_state_note": True,
                    "operation": target_op,
                    "thinking_prompt_mi": cont_think_mi,
                    "target_action_tokens": target_tokens,
                    "teacher_thinking_prompt_mi": teacher_cont_think_mi,
                }
                c_gs = max(2, min(int(group_size), int(continuation_group_size)))
                eff_cont_target_w = float(continuation_target_anchor_weight)
                eff_cont_tool_w = float(continuation_tool_turn_anchor_weight)
                # Guard against off-policy CE spikes (e.g., sn_cont_ll=-1343.46):
                # best_rec["cont_ll"] is the per-token mean LL of target_tokens given best_rec["note"].
                if (eff_cont_target_w > 0.0 or eff_cont_tool_w > 0.0) and float(best_rec["cont_ll"]) < -3.0:
                    eff_cont_target_w = 0.0
                    eff_cont_tool_w = 0.0
                cont_res = run_likelihood_opsd_turn_group(
                    sampler,
                    cont_turn_target,
                    thinking_ids,
                    group_size=c_gs,
                    max_thought_tokens=min(int(continuation_max_thought_tokens), max(256, int(max_note_tokens))),
                    temperature=float(temperature),
                    temperature_spread=float(temperature_spread),
                    max_ctx=max_ctx,
                    std_floor=std_floor,
                    concise_bonus_nats=float(continuation_concise_bonus_nats),
                    target_anchor_weight=eff_cont_target_w,
                    tool_turn_anchor_weight=eff_cont_tool_w,
                    opsd_coef=opsd_coef,
                    opsd_clip=opsd_clip,
                    opsd_center_deltas=opsd_center_deltas,
                    teacher_sampler=teacher_sampler,
                    reference_sampler=reference_sampler,
                    reference_kl_coef=reference_kl_coef,
                    reference_kl_clip=reference_kl_clip,
                    datum_length_norm_power=length_norm_power,
                    delta_norm=eff_delta_norm,
                )
                if not cont_res.get("skipped"):
                    c_datums = list(cont_res.get("datums") or [])
                    cont_terminated_count = int(cont_res.get("terminated_count", 0))
                    cont_group_size_actual = int(cont_res.get("group_size", 0))
                    cont_anchor_datums = int(cont_res.get("anchor_datums", 0))
                    cont_opsd_active = int(cont_res.get("opsd_active", 0))
                    loop_count += int(cont_res.get("loop_count", 0))
                    if cont_terminated_count > 0:
                        cont_mean_ll = float(cont_res.get("mean_ll", -200.0))
                    # Post-hoc guard: if an explicit continuation anchor weight > 0 was requested
                    # but continuation mean per-token LL is < -3.0 nats/tok, drop anchor datums.
                    if (
                        cont_anchor_datums > 0
                        and cont_mean_ll is not None
                        and (cont_mean_ll / max(1, len(target_tokens))) < -3.0
                    ):
                        tgt_len = len(target_tokens)
                        tgt_seq = [int(t) for t in target_tokens]
                        filtered_c_datums: list[Any] = []
                        dropped_anchors = 0
                        for cd in c_datums:
                            tt_td = getattr(cd, "loss_fn_inputs", {}).get("target_tokens")
                            tt_vals = (
                                tt_td.to_numpy().tolist()
                                if hasattr(tt_td, "to_numpy")
                                else list(getattr(tt_td, "data", []) or [])
                            )
                            if tgt_len > 0 and len(tt_vals) >= tgt_len and [int(x) for x in tt_vals[-tgt_len:]] == tgt_seq:
                                dropped_anchors += 1
                                continue
                            filtered_c_datums.append(cd)
                        c_datums = filtered_c_datums
                        cont_anchor_datums = max(0, cont_anchor_datums - dropped_anchors)
                    datums.extend(c_datums)
                    cont_datums_count = len(c_datums)
                    if float(cont_res.get("ref_kl_mean", 0.0)) != 0.0:
                        ref_kls.append(float(cont_res["ref_kl_mean"]))
        except Exception:
            pass

    valid_lls = [r["cont_ll"] for r in cand_records if r["is_valid"]]
    return {
        "skipped": False,
        "datums": datums,
        "valid_count": sum(1 for v in valid_flags if v),
        "group_size": len(cand_records),
        "mean_cont_ll": float(np.mean(valid_lls)) if valid_lls else -12.0,
        "mean_note_chars": float(np.mean(note_lens)) if note_lens else 0.0,
        "opsd_active": opsd_active,
        "loop_count": loop_count,
        "ref_kl_mean": float(np.mean(ref_kls)) if ref_kls else 0.0,
        "target_operation": target_op,
        "target_is_tool_call": is_tool_turn,
        "cont_datums_count": cont_datums_count,
        "cont_terminated_count": cont_terminated_count,
        "cont_group_size": cont_group_size_actual,
        "cont_mean_ll": cont_mean_ll,
        "cont_anchor_datums": cont_anchor_datums,
        "cont_opsd_active": cont_opsd_active,
    }
