"""Unified Constrained Reasoning-Only Likelihood RL + Per-Turn Chain Splitting + Privileged-Hint OPSD.

Brings the three core Stage 6–16B mechanisms directly into the unified multimodal Stage 17B+ RL trainer:
  1. **Per-Turn Chain Splitting (`extract_turn_targets_from_row`)**:
     Decomposes ANY multi-turn Bridge conversation (fixed native side-effect tool calls) OR
     single-turn verified row (Waves 30–39) into independent per-turn targets
     `(thinking_prompt_mi, target_action_tokens, teacher_thinking_prompt_mi)`.
  2. **Constrained Reasoning-Only Likelihood RL (`run_likelihood_opsd_turn_group`)**:
     Samples `G` free `<|content_thinking|>` chains `z_i` stopping at `<|end_message|>`,
     then scores exact `ll_i = sum log P(fixed_target_action | prefix, z_i)` via `compute_logprobs`,
     yielding dense, smooth, non-zero-variance advantages even on hard `0/4` tasks — with
     flat-floor conciseness shaping and empty-thinking / truncation guards.
  3. **Privileged-Hint On-Policy Self-Distillation (`OPSD`)**:
     Scores the student's OWN on-policy `<thinking>` tokens `z_i` under a privileged teacher
     prompt containing `<privileged_hint>` (gold trace / fixed action sequence / reference answer),
     adding clipped per-token reverse-KL deltas `opsd_coef * clip(log p_teacher - log p_student)`
     directly onto the `<thinking>` token advantages.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

import numpy as np

from tinker_js.multimodal_stage17 import hydrate_multimodal_messages

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _append_tokens_to_model_input(mi: Any, extra_tokens: Sequence[int]) -> Any:
    """Append integer tokens to a (possibly multimodal `ImageChunk`-bearing) Tinker `ModelInput`."""
    from tinker import types

    if not extra_tokens:
        return mi
    chunks = list(mi.chunks) + [types.EncodedTextChunk(tokens=[int(t) for t in extra_tokens])]
    return types.ModelInput(chunks=chunks)


def resolve_thinking_token_ids(renderer: Any, tokenizer: Any) -> tuple[int, int, int]:
    """Resolve `(message_model_id, content_thinking_id, end_message_id)` for `tml_v0`."""
    probe = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "y"}, {"type": "text", "text": "z"}]},
    ]
    model_input, _weights = renderer.build_supervised_example(probe)
    wanted = ("<|message_model|>", "<|content_thinking|>", "<|end_message|>")
    found: dict[str, int] = {}
    for tid in model_input.to_ints():
        piece = tokenizer.decode([int(tid)])
        if piece in wanted:
            found[piece] = int(tid)
    missing = [w for w in wanted if w not in found]
    if missing:
        raise RuntimeError(f"Could not locate tml_v0 thinking special tokens: {missing}")
    return (found["<|message_model|>"], found["<|content_thinking|>"], found["<|end_message|>"])


def _strip_thinking_from_msg(msg: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of `msg` with assistant `<thinking>` parts removed (leaving visible text / tool_calls)."""
    if msg.get("role") != "assistant":
        return copy.deepcopy(dict(msg))
    out = {k: copy.deepcopy(v) for k, v in msg.items() if k != "content"}
    if msg.get("tool_calls"):
        out["content"] = ""
    else:
        c = msg.get("content", "")
        if isinstance(c, list):
            visible = "".join(
                str(part.get("text") or "")
                for part in c
                if isinstance(part, Mapping) and part.get("type") == "text"
            )
            out["content"] = visible
        else:
            out["content"] = str(c or "")
    return out


def _extract_visible_action_summary(msg: Mapping[str, Any]) -> str:
    """Summarize an assistant turn's gold tool_calls or visible text for privileged-hint construction."""
    tcs = msg.get("tool_calls") or []
    parts: list[str] = []
    for tc in tcs:
        if isinstance(tc, Mapping):
            fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
            name = fn.get("name") or tc.get("name") or "tool"
            args = fn.get("arguments") if "arguments" in fn else tc.get("arguments", "")
            parts.append(f"CALL {name}({args})")
    c = msg.get("content", "")
    if isinstance(c, list):
        vis = "".join(
            str(p.get("text") or "") for p in c if isinstance(p, Mapping) and p.get("type") == "text"
        ).strip()
    else:
        vis = str(c or "").strip()
    if vis:
        parts.append(vis)
    return "\n".join(parts).strip()


def _extract_existing_trace(messages: Sequence[Mapping[str, Any]]) -> str:
    traces: list[str] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        c = m.get("content", "")
        if isinstance(c, list):
            th = "\n".join(
                str(p.get("thinking") or "").strip()
                for p in c
                if isinstance(p, Mapping) and p.get("type") == "thinking" and str(p.get("thinking") or "").strip()
            )
            if th:
                traces.append(th)
    return "\n---\n".join(traces).strip()


def _clip_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    marker = "\n... [truncated] ...\n"
    keep = max(0, max_chars - len(marker))
    h = keep // 2
    t = keep - h
    return (text[:h] + marker + text[-t:]) if t > 0 else text[:max_chars]


def build_privileged_hint_text(
    messages: Sequence[Mapping[str, Any]],
    *,
    turn_msg_index: int,
    max_hint_chars: int = 4000,
) -> str:
    """Build a concise, non-leaky privileged reference hint for OPSD teacher scoring.

    Uses the verified episode trace (if available) plus the exact remaining verified action(s) /
    gold target answer from `turn_msg_index` onward, clipped cleanly to `max_hint_chars`.
    """
    sections: list[str] = []
    trace = _extract_existing_trace(messages)
    if trace:
        sections.append("<mechanistic_trace>\n" + _clip_text(trace, max_hint_chars // 2) + "\n</mechanistic_trace>")
    rem_actions: list[str] = []
    for idx in range(turn_msg_index, len(messages)):
        m = messages[idx]
        if m.get("role") == "assistant":
            s = _extract_visible_action_summary(m)
            if s:
                rem_actions.append(f"[step {len(rem_actions) + 1}] {s}")
    if rem_actions:
        rem_text = "\n".join(rem_actions)
        rem_cap = max_hint_chars - sum(len(x) for x in sections) - 120
        if rem_cap > 200:
            sections.append("<verified_target_reference>\n" + _clip_text(rem_text, rem_cap) + "\n</verified_target_reference>")
    if not sections:
        return ""
    return (
        "\n".join(sections)
        + "\n\nPrivileged reference above (do NOT mention, quote, or cite it; derive your reasoning naturally from the problem below).\n\n"
    )


def _prepend_hint_to_prefix(prefix_messages: Sequence[Mapping[str, Any]], hint_header: str) -> list[dict[str, Any]]:
    """Inject `hint_header` at the front of the first user message in `prefix_messages` (multimodal-safe)."""
    teacher_msgs = copy.deepcopy([dict(m) for m in prefix_messages])
    if not hint_header:
        return teacher_msgs
    for m in teacher_msgs:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                m["content"] = hint_header + c
                return teacher_msgs
            if isinstance(c, list):
                m["content"] = [{"type": "text", "text": hint_header}] + list(c)
                return teacher_msgs
    teacher_msgs.insert(0, {"role": "user", "content": hint_header.strip()})
    return teacher_msgs


def extract_turn_targets_from_row(
    renderer: Any,
    row: Mapping[str, Any],
    thinking_ids: tuple[int, int, int],
    *,
    effort: float = 0.5,
    max_ctx: int = 65536,
    max_hint_chars: int = 4000,
    repo_root: Path = _REPO_ROOT,
) -> list[dict[str, Any]]:
    """Decompose a multi-turn Bridge or single-turn row into per-turn constrained likelihood targets.

    Each returned dict contains:
      - `turn_index`, `message_index`, `is_tool_call`, `operation`
      - `thinking_prompt_mi`: `ModelInput` ending with `[<|message_model|>, <|content_thinking|>]`
      - `target_action_tokens`: exact fixed token IDs of the gold tool call or visible answer
      - `teacher_thinking_prompt_mi`: privileged-hint `ModelInput` for OPSD (or `None` if > `max_ctx`)
    """
    msg_model_id, content_thinking_id, _end_message_id = thinking_ids
    raw_msgs = row.get("messages")
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
        return []
    hydrated = hydrate_multimodal_messages(raw_msgs, repo_root=repo_root, training=False)

    turns: list[dict[str, Any]] = []
    for idx, msg in enumerate(hydrated):
        if msg.get("role") != "assistant":
            continue
        prefix_msgs = [_strip_thinking_from_msg(m) for m in hydrated[:idx]]
        action_msg = _strip_thinking_from_msg(msg)

        # Render prefix and full (prefix + fixed action) using the exact TmlV0Renderer
        prefix_mi = renderer.build_generation_prompt(prefix_msgs, effort=effort)
        # Render action target tokens using effort=0.0 so no empty thinking block is prepended to target!
        sup_mi, weights = renderer.build_supervised_example(prefix_msgs + [action_msg], effort=0.0)
        # Extract the trailing positive-weight token slice cleanly (works even if prefix has ImageChunks!)
        w_vals = weights.tolist() if hasattr(weights, "tolist") else list(weights)
        last_zero = max((i for i, wt in enumerate(w_vals) if float(wt) <= 0.0), default=-1)
        n_target = len(w_vals) - (last_zero + 1)
        if n_target <= 0:
            continue
        # Last chunk of `sup_mi` is the text chunk carrying the final assistant turn tokens
        tail_tokens: list[int] = []
        for ch in reversed(sup_mi.chunks):
            toks = getattr(ch, "tokens", None)
            if toks is not None:
                tail_tokens = [int(t) for t in toks] + tail_tokens
                if len(tail_tokens) >= n_target:
                    break
        if len(tail_tokens) < n_target:
            continue
        target_action_tokens = tail_tokens[-n_target:]
        if not target_action_tokens:
            continue

        thinking_prompt_mi = _append_tokens_to_model_input(prefix_mi, [msg_model_id, content_thinking_id])
        if int(thinking_prompt_mi.length) + len(target_action_tokens) + 128 > max_ctx:
            continue

        # Privileged-hint OPSD teacher prompt
        hint_header = build_privileged_hint_text(hydrated, turn_msg_index=idx, max_hint_chars=max_hint_chars)
        teacher_thinking_prompt_mi = None
        if hint_header:
            t_msgs = _prepend_hint_to_prefix(prefix_msgs, hint_header)
            t_prefix_mi = renderer.build_generation_prompt(t_msgs, effort=effort)
            t_mi = _append_tokens_to_model_input(t_prefix_mi, [msg_model_id, content_thinking_id])
            if int(t_mi.length) + 256 <= max_ctx:
                teacher_thinking_prompt_mi = t_mi

        tcs = msg.get("tool_calls") or []
        op_name = "complete"
        if tcs and isinstance(tcs[0], Mapping):
            fn = tcs[0].get("function") if isinstance(tcs[0].get("function"), Mapping) else {}
            op_name = str(fn.get("name") or tcs[0].get("name") or "tool")

        turns.append(
            {
                "turn_index": len(turns),
                "message_index": idx,
                "is_tool_call": bool(tcs),
                "operation": op_name,
                "thinking_prompt_mi": thinking_prompt_mi,
                "target_action_tokens": target_action_tokens,
                "teacher_thinking_prompt_mi": teacher_thinking_prompt_mi,
            }
        )
    return turns


def compute_likelihood_effective_scores(
    ll_values: Sequence[float],
    *,
    terminated_flags: Sequence[bool],
    gen_tokens_list: Sequence[int],
    max_thought_tokens: int,
    concise_bonus_nats: float = 1.5,
    concise_floor_frac: float = 0.20,
    min_healthy_tokens: int = 24,
    empty_penalty_nats: float = 12.0,
    truncation_penalty_nats: float = 20.0,
    ll_clamp_min: float = -200.0,
) -> list[float]:
    """Combine exact target log-likelihood with flat-floor conciseness & empty/truncation guards.

    - Only rewards conciseness when `terminated` AND `ll >= -4.0` AND `gen_tokens >= min_healthy_tokens`,
      with a flat cap below `concise_floor_frac` (~800 tokens at 4K thought budget) so healthy thinking
      is NEVER compressed toward zero.
    - Penalizes empty/trivial thinking (`< min_healthy_tokens`) and non-terminated truncation.
    """
    out: list[float] = []
    fl = float(np.clip(concise_floor_frac, 0.0, 0.9))
    for ll, term, gtok in zip(ll_values, terminated_flags, gen_tokens_list):
        val = max(ll_clamp_min, float(ll)) if (term and math.isfinite(ll)) else ll_clamp_min
        if not term:
            val = max(ll_clamp_min, val - truncation_penalty_nats)
        elif gtok < min_healthy_tokens:
            val -= empty_penalty_nats
        elif concise_bonus_nats > 0.0 and val >= -4.0:
            frac = min(1.0, float(gtok) / float(max(1, max_thought_tokens)))
            eff = 1.0 if frac <= fl else max(0.0, 1.0 - (frac - fl) / max(1e-6, 1.0 - fl))
            val += concise_bonus_nats * eff
        out.append(float(val))
    return out


def compute_std_floored_advantages(
    scores: Sequence[float],
    *,
    std_floor: float = 0.5,
    clip_val: float = 3.0,
) -> list[float]:
    """Group-relative z-score advantages with a minimum std floor (prevents noise amplification)."""
    if not scores:
        return []
    arr = np.asarray(scores, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < 1e-8:
        return [0.0] * len(scores)
    denom = max(std, float(std_floor))
    return [float(np.clip((x - mean) / denom, -clip_val, clip_val)) for x in arr]


def compute_opsd_token_deltas(
    student_logprobs: Sequence[float],
    teacher_logprobs: Sequence[float],
    *,
    opsd_coef: float = 0.25,
    opsd_clip: float = 5.0,
    center_deltas: bool = True,
) -> tuple[list[float], float]:
    """Compute clipped per-token reverse-KL OPSD deltas `opsd_coef * clip(t_lp - s_lp)` and mean log-ratio."""
    if opsd_coef <= 0.0 or not student_logprobs or len(student_logprobs) != len(teacher_logprobs):
        return [], 0.0
    clipped: list[float] = []
    raw_sum = 0.0
    for s_lp, t_lp in zip(student_logprobs, teacher_logprobs):
        diff = float(t_lp) - float(s_lp)
        if not math.isfinite(diff):
            diff = 0.0
        clipped.append(max(-opsd_clip, min(opsd_clip, diff)))
        raw_sum += diff
    center = statistics.fmean(clipped) if (center_deltas and clipped) else 0.0
    deltas = [opsd_coef * (c - center) for c in clipped]
    return deltas, raw_sum / max(1, len(clipped))


def run_likelihood_opsd_turn_group(
    sampler: Any,
    turn_target: Mapping[str, Any],
    thinking_ids: tuple[int, int, int],
    *,
    group_size: int = 4,
    max_thought_tokens: int = 4096,
    temperature: float = 0.8,
    max_ctx: int = 65536,
    std_floor: float = 0.5,
    concise_bonus_nats: float = 1.5,
    concise_floor_frac: float = 0.20,
    opsd_coef: float = 0.25,
    opsd_clip: float = 5.0,
    opsd_ll_threshold: float = -0.5,
    opsd_center_deltas: bool = True,
    teacher_sampler: Any | None = None,
) -> dict[str, Any]:
    """Execute one constrained reasoning-only likelihood RL + privileged-hint OPSD group on `turn_target`."""
    from tinker import types
    from tinker_js.stage17b_unified_rl import build_multimodal_rl_datum

    _msg_model_id, _content_thinking_id, end_message_id = thinking_ids
    thinking_prompt_mi = turn_target["thinking_prompt_mi"]
    target_tokens = list(turn_target["target_action_tokens"])
    teacher_prompt_mi = turn_target.get("teacher_thinking_prompt_mi")

    headroom = 64
    avail = max_ctx - headroom - int(thinking_prompt_mi.length) - len(target_tokens)
    budget = min(int(max_thought_tokens), avail)
    if budget < 64:
        return {"datums": [], "skipped": True, "reason": "context_budget_too_small"}

    out = sampler.sample(
        prompt=thinking_prompt_mi,
        num_samples=group_size,
        sampling_params=types.SamplingParams(
            max_tokens=budget,
            temperature=temperature,
            stop=[end_message_id],
        ),
    ).result()

    seqs = list(out.sequences or [])
    if not seqs:
        return {"datums": [], "skipped": True, "reason": "empty_sequences"}

    z_tokens_list: list[list[int]] = []
    z_lps_list: list[list[float]] = []
    terminated_flags: list[bool] = []
    valid_flags: list[bool] = []

    t_client = teacher_sampler or sampler

    for seq in seqs:
        z_toks = [int(t) for t in seq.tokens]
        z_lps = [float(x) for x in (seq.logprobs or [])]
        valid = bool(z_toks) and len(z_lps) == len(z_toks) and all(math.isfinite(x) for x in z_lps)
        term = valid and (z_toks[-1] == end_message_id)
        z_tokens_list.append(z_toks if valid else [])
        z_lps_list.append(z_lps if valid else [])
        terminated_flags.append(term)
        valid_flags.append(valid)

    # 1) Score exact log P(fixed_target_action | prefix, z_i) concurrently across the group
    ll_futs: list[Any] = []
    for z_toks, term in zip(z_tokens_list, terminated_flags):
        if term:
            full_mi = _append_tokens_to_model_input(thinking_prompt_mi, z_toks + target_tokens)
            ll_futs.append(sampler.compute_logprobs(full_mi, prompt_logprobs_last_n=len(target_tokens)))
        else:
            ll_futs.append(None)

    raw_lls: list[float] = []
    for fut in ll_futs:
        ll_val = -200.0
        if fut is not None:
            vals = fut.result()
            if len(vals) >= len(target_tokens):
                tail = vals[-len(target_tokens) :]
                if all(v is not None and math.isfinite(float(v)) for v in tail):
                    ll_val = float(sum(float(v) for v in tail))
        raw_lls.append(ll_val)

    # 2) Privileged-Hint OPSD teacher scoring on student's own <thinking> tokens (concurrent)
    opsd_futs: list[Any] = []
    for z_toks, valid, term, ll_val in zip(z_tokens_list, valid_flags, terminated_flags, raw_lls):
        needs_opsd = (
            opsd_coef > 0.0
            and valid
            and teacher_prompt_mi is not None
            and (int(teacher_prompt_mi.length) + len(z_toks) <= max_ctx)
            and (opsd_ll_threshold is None or (not term) or (ll_val < opsd_ll_threshold))
        )
        if needs_opsd:
            t_full_mi = _append_tokens_to_model_input(teacher_prompt_mi, z_toks)
            opsd_futs.append(t_client.compute_logprobs(t_full_mi, prompt_logprobs_last_n=len(z_toks)))
        else:
            opsd_futs.append(None)

    teacher_lps_list: list[list[float] | None] = []
    for z_toks, fut in zip(z_tokens_list, opsd_futs):
        t_lps: list[float] | None = None
        if fut is not None:
            t_vals = fut.result()
            if len(t_vals) >= len(z_toks):
                tail_t = t_vals[-len(z_toks) :]
                if all(v is not None and math.isfinite(float(v)) for v in tail_t):
                    t_lps = [float(v) for v in tail_t]
        teacher_lps_list.append(t_lps)

    gen_lens = [len(z) for z in z_tokens_list]
    eff_scores = compute_likelihood_effective_scores(
        raw_lls,
        terminated_flags=terminated_flags,
        gen_tokens_list=gen_lens,
        max_thought_tokens=budget,
        concise_bonus_nats=concise_bonus_nats,
        concise_floor_frac=concise_floor_frac,
    )
    advs = compute_std_floored_advantages(eff_scores, std_floor=std_floor)

    datums: list[Any] = []
    opsd_active = 0
    opsd_ratios: list[float] = []

    for z_toks, z_lps, adv, t_lps in zip(z_tokens_list, z_lps_list, advs, teacher_lps_list):
        if not z_toks or not z_lps:
            continue
        tok_deltas: list[float] | None = None
        if t_lps is not None:
            tok_deltas, mean_ratio = compute_opsd_token_deltas(
                z_lps,
                t_lps,
                opsd_coef=opsd_coef,
                opsd_clip=opsd_clip,
                center_deltas=opsd_center_deltas,
            )
            if tok_deltas:
                opsd_active += 1
                opsd_ratios.append(mean_ratio)
        d = build_multimodal_rl_datum(
            thinking_prompt_mi,
            z_toks,
            z_lps,
            float(adv),
            max_ctx=max_ctx,
            token_advantage_deltas=tok_deltas,
        )
        if d is not None:
            datums.append(d)

    term_lls = [ll for ll, t in zip(raw_lls, terminated_flags) if t]
    return {
        "datums": datums,
        "skipped": False,
        "group_size": len(seqs),
        "terminated_count": sum(1 for t in terminated_flags if t),
        "mean_ll": float(np.mean(term_lls)) if term_lls else -200.0,
        "best_ll": float(max(term_lls)) if term_lls else -200.0,
        "mean_think_tokens": float(np.mean(gen_lens)) if gen_lens else 0.0,
        "opsd_active": opsd_active,
        "opsd_mean_log_ratio": float(np.mean(opsd_ratios)) if opsd_ratios else 0.0,
    }


__all__ = [
    "build_privileged_hint_text",
    "compute_likelihood_effective_scores",
    "compute_opsd_token_deltas",
    "compute_std_floored_advantages",
    "extract_turn_targets_from_row",
    "resolve_thinking_token_ids",
    "run_likelihood_opsd_turn_group",
]
