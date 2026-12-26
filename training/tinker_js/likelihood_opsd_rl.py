"""Unified Constrained Reasoning-Only Likelihood RL + Per-Turn Chain Splitting + Privileged-Hint OPSD + EM Anchors + Reference KL.

Brings FULL Stage 6–16B RL parity directly into the unified multimodal Stage 17B+ RL trainer:
  1. **Per-Turn Chain Splitting (`extract_turn_targets_from_row` + `select_turn_targets`)**:
     Decomposes ANY multi-turn Bridge conversation (fixed native side-effect tool calls) OR
     single-turn verified row (Waves 24–39) into independent per-turn targets with `tool_turn_boost`
     weighted sampling (`1.8x` toward external tool calls).
  2. **Rich, Non-Leaky Per-Language Privileged Hints (`build_privileged_hint_for_row`)**:
     - `spec_to_exec`: dispatches to `build_spec_to_exec_opsd_teacher_messages` (`<hidden_source>` + `<pseudocode_plan>` + `<reference_trace>`).
     - Native mechanistic traces (Stage 16B / Wave 27B): preserves real runtime traces while **rejecting**
       boilerplate template stubs (`"Let's trace the multi-file..."`) from Waves 30/30B/31.
     - `native_bugfix` (Waves 30–39): builds a compact `difflib.unified_diff(buggy, gold)` root-cause patch
       + target passing assertion instead of dumping full rewritten files.
     - Wave 33 Bridge side-effect repos: builds a structured `<side_effect_execution_plan>` from
       `codeLoadPlan`, `initialWorld -> expectedFinalWorld` diff, `httpFixtures`, and `expectedCli`.
     - Boundary-checkpoint rows (Wave 39A / Wave 29B): compact `<execution_checkpoints>` summary.
  3. **Constrained Reasoning-Only Likelihood RL (`run_likelihood_opsd_turn_group`)**:
     Samples `G` free `<|content_thinking|>` chains `z_i` (with per-rollout temperature spread)
     stopping at `<|end_message|>`, scores exact `ll_i = sum log P(fixed_target | prefix, z_i)` via
     prefix-cached `compute_logprobs`, and applies **accurate-only compression** with a
     trace/prompt-complexity-scaled free thinking budget.
  4. **Posterior-Weighted EM Target-Action Anchor (`target_anchor_weight`, `tool_turn_anchor_weight`)**:
     Reuses the exact `target_lps` already computed in step 3 (ZERO extra Tinker API calls!) to
     build an on-policy anchor Datum on `(prefix + z_i -> fixed_target_action)` weighted by
     `eff_weight * softmax(ll_i) * len(valid)`.
  5. **Privileged-Hint On-Policy Self-Distillation (`OPSD`) & Failure OPSD (`score_failure_opsd_deltas`)**:
     Scores the student's OWN on-policy `<thinking>` tokens under the privileged teacher (either
     frozen Base teacher or on-policy self-teacher), adding clipped centered reverse-KL per-token
     deltas onto `<thinking>` token advantages — both in likelihood RL and on failing live rollouts.
  6. **Reference-Policy KL Regularization (`compute_reference_kl_deltas`)**:
     Computes per-token `-kl_coef * clip(old_lp - ref_lp, -kl_clip, kl_clip)` against a frozen
     reference policy across ALL RL branches (skipping target-action anchors), preventing drift and CoT bloat.
"""

from __future__ import annotations

from collections import Counter
import copy
import difflib
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any, Mapping, Sequence

import numpy as np

from tinker_js.multimodal_stage17 import hydrate_multimodal_messages

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_PRIVILEGED_TRACE_SIDECAR = _REPO_ROOT / "runs/clean-slate-v1-bootstrap/privileged_traces.jsonl"
_PRIVILEGED_TRACE_CACHE: dict[str, dict[str, str]] = {}


def load_privileged_trace_sidecar(path: Path | str | None = None) -> dict[str, str]:
    """Load (and cache) non-leaky native execution traces keyed by `row['id']`."""
    p = Path(path) if path is not None else _DEFAULT_PRIVILEGED_TRACE_SIDECAR
    if not p.is_absolute():
        p = _REPO_ROOT / p
    key = str(p.resolve())
    cached = _PRIVILEGED_TRACE_CACHE.get(key)
    if cached is not None:
        return cached
    out: dict[str, str] = {}
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            rid = str(rec.get("id") or "").strip()
            tr = str(rec.get("trace") or "").strip()
            src_kind = str(rec.get("source") or "").strip()
            # Never load tool-call-only fallbacks as `<mechanistic_trace>` (avoids tool-call leakage!)
            if src_kind == "tool_call_fallback":
                continue
            tr_lines = [ln.strip() for ln in tr.splitlines() if ln.strip()]
            if tr_lines and all(ln.startswith("io ") for ln in tr_lines):
                continue
            if rid and tr and not is_boilerplate_thinking_stub(tr):
                out[rid] = tr
    _PRIVILEGED_TRACE_CACHE[key] = out
    return out

# Regex patterns identifying low-value boilerplate synthetic thinking stubs from Waves 30/30B/31
# that MUST NOT be fed to the OPSD teacher as a `<mechanistic_trace>`.
_BOILERPLATE_TRACE_PATTERNS = (
    re.compile(r"^\s*Let's trace the (?:real )?multi-file [A-Z0-9_+# -]+ (?:workspace|library|repo|repository)", re.IGNORECASE),
    re.compile(r"^\s*Tracing `[^`]+` \([^)]+\) execution:", re.IGNORECASE),
    re.compile(r"^\s*Step-by-step analysis of [^\n]+:\s*Files in workspace:", re.IGNORECASE),
)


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


def _compact_repetitive_trace_lines(trace: str) -> str:
    """Collapse single-line and multi-line (period 1..8) cyclic repeats in OPSD teacher hints."""
    lines = trace.splitlines()
    if len(lines) < 4:
        return trace

    # Pass 1: Collapse consecutive multi-line periodic blocks (period 1..8, repeating >= 2 times)
    norms = [" ".join(ln.split()) for ln in lines]
    collapsed: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        matched_period = 0
        matched_reps = 0
        for p in range(1, 9):
            if i + 2 * p > n:
                break
            block = norms[i : i + p]
            if not any(len(b) >= 6 for b in block):
                continue
            reps = 1
            while i + (reps + 1) * p <= n and norms[i + reps * p : i + (reps + 1) * p] == block:
                reps += 1
            if (p == 1 and reps >= 3) or (p >= 2 and reps >= 2):
                matched_period = p
                matched_reps = reps
                break
        if matched_period == 1:
            collapsed.append(f"{lines[i]}  # (repeated x{matched_reps})")
            i += matched_reps
        elif matched_period >= 2:
            collapsed.extend(lines[i : i + matched_period])
            collapsed.append(f"# ... ({matched_period}-line cycle repeated x{matched_reps})")
            i += matched_period * matched_reps
        else:
            collapsed.append(lines[i])
            i += 1

    # Pass 2: Cap non-adjacent duplicate lines (>= 16 chars) at 3 occurrences
    out: list[str] = []
    seen_counts: Counter[str] = Counter()
    for ln in collapsed:
        norm = " ".join(ln.split())
        seen_counts[norm] += 1
        if len(norm) >= 16 and seen_counts[norm] > 3:
            if seen_counts[norm] == 4:
                out.append(f"# ... (further repetitions of `{norm[:60]}` omitted)")
            continue
        out.append(ln)
    return "\n".join(out)


def detect_token_repetition_loop(
    tokens: Sequence[int],
    *,
    window: int = 16,
    min_repeats: int = 4,
    stride: int = 8,
) -> tuple[bool, int]:
    """Fast O(N) token-level repetition-loop detector (catches cyclic CoT loops without decoding).

    Checks fixed-stride n-grams of length `window` plus short periodic cycles (e.g., repeating
    2-to-8-token patterns like `` ``` ``` ``` `` or repeated delimiter phrases).
    Returns `(is_loop, max_repeats)`.
    """
    n = len(tokens)
    if n < window * 2:
        return False, 0
    counts: Counter[tuple[int, ...]] = Counter()
    step = max(1, min(int(stride), int(window)))
    for i in range(0, n - window + 1, step):
        gram = tuple(int(t) for t in tokens[i : i + window])
        counts[gram] += 1
    max_rep = counts.most_common(1)[0][1] if counts else 0
    if max_rep >= min_repeats:
        return True, int(max_rep)
    # Also detect tight tail self-cycles (period p in 1..12 repeating >= 6 times consecutively at tail)
    tail = [int(t) for t in tokens[-min(n, 256) :]]
    tn = len(tail)
    for p in range(1, 13):
        if tn < p * 6:
            continue
        pat = tail[-p:]
        reps = 1
        pos = tn - 2 * p
        while pos >= 0 and tail[pos : pos + p] == pat:
            reps += 1
            pos -= p
        if reps >= 6:
            return True, max(int(max_rep), reps)
    return False, int(max_rep)


_CODE_OR_TOOL_BLOCK_RE = re.compile(
    r"<(?:write_file|edit_file|tool_call)\b[^>]*>.*?</(?:write_file|edit_file|tool_call)>|```.*?```",
    re.DOTALL | re.IGNORECASE,
)
_XML_TAG_LINE_RE = re.compile(r"^</?[a-zA-Z0-9_.:-]+(?:\s+[^>]*)?/?>$")


def detect_repetition_loop(
    text: str,
    *,
    line_threshold: int = 6,
    min_line_chars: int = 12,
    ngram_n: int = 12,
    ngram_threshold: int = 4,
) -> dict[str, Any]:
    """Detect degenerate line or n-gram repetition loops in decoded thinking/visible text.

    Avoids false-positiving on legitimate multi-turn XML tool framing (`</tool_call>`) and
    repeated idiomatic code lines inside `<write_file>` / `<edit_file>` / fenced code blocks,
    while still catching both extreme consecutive stuck loops (even inside code) and prose/thinking
    repetition loops.
    """
    s = str(text or "")
    if not s.strip():
        return {"is_loop": False, "top_line_count": 0, "top_ngram_count": 0}

    # 1. Extreme consecutive identical-line loop anywhere (even inside code blocks)
    raw_lines = [" ".join(ln.split()) for ln in s.splitlines() if len(ln.strip()) >= min_line_chars]
    max_consec = 0
    cur_consec = 0
    prev_ln = None
    for ln in raw_lines:
        if _XML_TAG_LINE_RE.match(ln):
            cur_consec = 0
            prev_ln = None
            continue
        if ln == prev_ln:
            cur_consec += 1
        else:
            prev_ln = ln
            cur_consec = 1
        if cur_consec > max_consec:
            max_consec = cur_consec

    # 2. Strip <write_file>/<edit_file>/<tool_call>/fenced code payloads for prose/thinking checks
    prose = _CODE_OR_TOOL_BLOCK_RE.sub("\n", s)
    prose_lines = [
        " ".join(ln.split())
        for ln in prose.splitlines()
        if len(ln.strip()) >= min_line_chars and not _XML_TAG_LINE_RE.match(ln.strip())
    ]

    # Local sliding-window line count (catches real loops without punishing spread-out idioms)
    win = 24
    top_win_cnt = 0
    if prose_lines:
        if len(prose_lines) <= win:
            top_win_cnt = Counter(prose_lines).most_common(1)[0][1]
        else:
            win_counts: Counter[str] = Counter(prose_lines[:win])
            top_win_cnt = win_counts.most_common(1)[0][1]
            for idx in range(win, len(prose_lines)):
                add_ln = prose_lines[idx]
                rem_ln = prose_lines[idx - win]
                win_counts[add_ln] += 1
                win_counts[rem_ln] -= 1
                if win_counts[rem_ln] <= 0:
                    del win_counts[rem_ln]
                if win_counts[add_ln] > top_win_cnt:
                    top_win_cnt = win_counts[add_ln]

    # Global long-line count (for lines >= 24 chars, higher bar to avoid short code/header collisions)
    long_lines = [ln for ln in prose_lines if len(ln) >= max(24, min_line_chars)]
    top_long_cnt = Counter(long_lines).most_common(1)[0][1] if long_lines else 0
    top_line_cnt = max(max_consec, top_win_cnt, top_long_cnt)

    # 3. N-gram repetition loop on prose/thinking text
    words = prose.split()
    top_ng_cnt = 0
    if len(words) >= ngram_n * 2:
        step = max(1, ngram_n // 2)
        ng_counts: Counter[tuple[str, ...]] = Counter()
        for i in range(0, len(words) - ngram_n + 1, step):
            ng_counts[tuple(words[i : i + ngram_n])] += 1
        if ng_counts:
            top_ng_cnt = ng_counts.most_common(1)[0][1]

    is_loop = (
        (max_consec >= max(line_threshold, 6))
        or (top_win_cnt >= line_threshold)
        or (top_long_cnt >= max(line_threshold + 2, 8))
        or (top_ng_cnt >= ngram_threshold)
    )
    return {
        "is_loop": bool(is_loop),
        "top_line_count": int(top_line_cnt),
        "top_ngram_count": int(top_ng_cnt),
    }


def detect_turn_repetition_loop(
    tokens: Sequence[int],
    thinking: str | None,
    visible: str | None,
    *,
    truncated: bool = False,
) -> bool:
    """Detect genuine repetition loops on an assistant turn WITHOUT false-positiving on valid code/IR/JSON.

    `detect_repetition_loop` already strips `<write_file>`/`<edit_file>`/`<tool_call>`/fenced code payloads
    for prose n-gram checks while still catching consecutive stuck lines even inside code.
    Raw token n-gram detection (`detect_token_repetition_loop`) is only run when there is NO structured
    code/tool payload in `visible` (or when the turn truncated with empty `visible`), eliminating the
    ~19% false-positive rate on passing multi-file code/IR/DOM turns.
    """
    th = str(thinking or "")
    vis = str(visible or "")
    if detect_repetition_loop(th)["is_loop"] or detect_repetition_loop(vis)["is_loop"]:
        return True
    has_structured_payload = bool(
        _CODE_OR_TOOL_BLOCK_RE.search(vis)
        or "<write_file" in vis
        or "<edit_file" in vis
        or "<tool_call" in vis
        or "```" in vis
        or (vis.lstrip().startswith(("{", "[")) and len(vis) >= 120)
    )
    if (not has_structured_payload) or (truncated and not vis.strip()):
        return bool(detect_token_repetition_loop(tokens)[0])
    return False


_VOLATILE_OBS_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r'"remaining_turns"\s*:\s*\d+'), '"remaining_turns":0'),
    (re.compile(r'\\"remaining_turns\\"\s*:\s*\d+'), '\\"remaining_turns\\":0'),
    (re.compile(r'"tool_call_id"\s*:\s*"[^"]*"'), '"tool_call_id":""'),
    (re.compile(r'\\"tool_call_id\\"\s*:\s*\\"[^"\\]*\\"'), '\\"tool_call_id\\":\\"\\"'),
    (re.compile(r'"call_id"\s*:\s*"[^"]*"'), '"call_id":""'),
    (re.compile(r'\\"call_id\\"\s*:\s*\\"[^"\\]*\\"'), '\\"call_id\\":\\"\\"'),
    (re.compile(r"_t\d+\.png\b"), "_tN.png"),
    (re.compile(r"/tmp/[A-Za-z0-9_.\-/]+"), "/tmp/<TMP>"),
)


def normalize_obs_signature(text: str) -> str:
    """Normalize volatile per-turn counters/temp paths so identical tool observations compare equal."""
    s = str(text or "")
    for pat, repl in _VOLATILE_OBS_PATTERNS:
        s = pat.sub(repl, s)
    return " ".join(s.split())


class MidRolloutLoopGuard:
    """Mid-rollout loop breaker for multi-turn Bridge and Interactive/VisualLoop rollouts.

    Stops runaway token-burning rollouts early when any of three loop modes triggers:
      1. A turn trips `detect_turn_repetition_loop` (e.g. `wave48-wasm-oss-bytecode` thinking
         spirals across truncation recovery, `protobuf_descriptor` hex-count spirals, or
         malformed `<scratch_mem_tool_name>` tag spam).
      2. 1-cycle identical `(action, observation)` repeat (`repeat_1cycle` consecutive identical
         turns, e.g. `protobuf_descriptor` calling `scratch.mem bytes_get` 8x in a row).
      3. 2-cycle ping-pong `(action, observation)` repeat (`[A, B, A, B]`, e.g.
         `stage8a_w5a_sparse_direct_multigrid` alternating `repo.read` <-> `repo.run_test` 26x).
    """

    def __init__(
        self,
        *,
        abort_on_turn_loop: bool = True,
        repeat_1cycle: int = 2,
        repeat_2cycle: int = 2,
    ) -> None:
        self.abort_on_turn_loop = bool(abort_on_turn_loop)
        self.repeat_1cycle = max(2, int(repeat_1cycle))
        self.repeat_2cycle = max(2, int(repeat_2cycle))
        self.history: list[tuple[str, str]] = []
        self.triggered: bool = False
        self.reason: str = ""

    def record_turn(
        self,
        *,
        action_sig: str,
        obs_sig: str,
        turn_loop: bool = False,
    ) -> tuple[bool, str]:
        """Record one completed turn and return `(should_abort, reason)`."""
        if turn_loop and self.abort_on_turn_loop:
            self.triggered = True
            self.reason = "turn_repetition_loop"
            return True, self.reason

        a = " ".join(str(action_sig or "").split()) or "<empty>"
        o = normalize_obs_signature(obs_sig)
        self.history.append((a, o))
        n = len(self.history)
        # 1-cycle check: last `repeat_1cycle` turns have identical (action, normalized_obs)
        if n >= self.repeat_1cycle:
            tail = self.history[-self.repeat_1cycle :]
            if all(item == tail[0] for item in tail[1:]):
                self.triggered = True
                self.reason = f"identical_tool_obs_1cycle_x{self.repeat_1cycle}"
                return True, self.reason
        # 2-cycle check: [A, B, A, B] (where A != B) repeated `repeat_2cycle` times
        span2 = 2 * self.repeat_2cycle
        if n >= span2:
            seg = self.history[-span2:]
            pair0 = (seg[0], seg[1])
            if pair0[0] != pair0[1] and all(
                (seg[2 * i], seg[2 * i + 1]) == pair0 for i in range(1, self.repeat_2cycle)
            ):
                self.triggered = True
                self.reason = f"alternating_tool_obs_2cycle_x{self.repeat_2cycle}"
                return True, self.reason
        return False, ""


def is_boilerplate_thinking_stub(text: str) -> bool:
    """Return True if `text` is a template/boilerplate stub rather than a real mechanistic trace."""
    s = str(text or "").strip()
    if not s:
        return True
    for pat in _BOILERPLATE_TRACE_PATTERNS:
        if pat.search(s):
            return True
    # Also reject ultra-short generic summaries with no runtime symbols / values
    if len(s) < 120 and ("->" not in s and "=" not in s and "(" not in s):
        return True
    return False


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
    """Summarize an assistant turn's gold tool_calls or visible text."""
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
                if isinstance(p, Mapping)
                and p.get("type") == "thinking"
                and str(p.get("thinking") or "").strip()
                and not is_boilerplate_thinking_stub(str(p.get("thinking") or ""))
            )
            if th:
                traces.append(th)
    return "\n---\n".join(traces).strip()


def _clip_text(text: str, max_chars: int) -> str:
    """Clip text cleanly on line boundaries so teacher hints never break mid-escape or mid-token."""
    if len(text) <= max_chars:
        return text
    marker = "\n... [clipped for brevity] ...\n"
    keep = max(0, max_chars - len(marker))
    if keep <= 80:
        return text[:max_chars]
    h = int(keep * 0.65)
    t = keep - h
    head_cut = text.rfind("\n", 0, h)
    head = text[: head_cut if head_cut > h // 2 else h]
    tail_start = len(text) - t
    tail_cut = text.find("\n", tail_start)
    tail = text[(tail_cut + 1) if (0 <= tail_cut < len(text) - t // 3) else tail_start :]
    return head + marker + tail


def _format_structured_reference_hint(
    raw_text: str,
    verifier: Mapping[str, Any] | None = None,
    max_chars: int = 2400,
) -> tuple[str, str] | None:
    """Parse JSON-wrapped gold targets (e.g., Waves 43/44/45/46) into clean, unescaped teacher outlines.

    Avoids feeding raw escaped `\\n` JSON strings or verbose repetitive JSON command arrays to the OPSD teacher.
    Returns `(xml_tag_name, body_text)` or `None` if `raw_text` is not a structured JSON object.
    """
    fenced = _extract_fenced_code(raw_text)
    body = fenced[1].strip() if fenced else raw_text.strip()
    if not body.startswith("{"):
        return None
    try:
        obj = json.loads(body)
    except Exception:
        return None
    if not isinstance(obj, dict) or not obj:
        return None

    lines: list[str] = []
    # 1. Fault / diagnosis summary (never raw JSON syntax)
    diag = obj.get("diagnosis")
    if isinstance(diag, Mapping):
        for k, v in diag.items():
            lines.append(f"- diagnosis.{k}: {v}")
    for key in ("fault_mechanism", "root_cause", "actual_behavior", "intended_behavior", "chosen_action", "strategy"):
        if key in obj and obj[key] not in (None, ""):
            lines.append(f"- {key}: {obj[key]}")
    if "exit_code" in obj:
        lines.append(f"- expected_exit_code: {obj['exit_code']}")

    # 2. Compact shell / instrument command plans (list of argv lists or dicts -> 1 clean line each!)
    for cmd_key in ("commands", "recovery_commands", "scpi_commands", "steps", "actions", "sequence"):
        cmds = obj.get(cmd_key)
        if isinstance(cmds, list) and cmds:
            lines.append(f"{cmd_key}:")
            for idx, item in enumerate(cmds[:16], start=1):
                if isinstance(item, list):
                    lines.append(f"  {idx}. {' '.join(str(x) for x in item)}")
                elif isinstance(item, Mapping):
                    compact = ", ".join(f"{ik}={iv}" for ik, iv in list(item.items())[:6])
                    lines.append(f"  {idx}. {compact}")
                else:
                    lines.append(f"  {idx}. {item}")
            if len(cmds) > 16:
                lines.append(f"  ... ({len(cmds) - 16} more entries)")

    # 3. Unescape embedded source code / SQL / patch strings cleanly (avoiding raw `\\n` JSON noise!)
    code_keys = ("c_source", "source", "code", "patch", "sql", "script", "heal_script", "python_code", "verilog", "ir")
    for ck in code_keys:
        val = obj.get(ck)
        if isinstance(val, str) and len(val.strip()) >= 20:
            code_clean = val.strip()
            # Drop boilerplate event-emitter harness helper if present so the teacher sees the real logic
            marker = "static void emit_ev("
            if marker in code_clean:
                end_brace = code_clean.find("\n}\n", code_clean.find(marker))
                if end_brace > 0:
                    code_clean = code_clean[: code_clean.find(marker)].rstrip() + "\n/* emit_ev helper omitted */\n" + code_clean[end_brace + 3 :].lstrip()
            lines.append(f"### {ck}\n{_clip_text(_compact_repetitive_trace_lines(code_clean), max(600, max_chars - 500))}")

    # 4. Remaining compact scalar/summary fields (e.g., measurements, expected_summary)
    if isinstance(verifier, Mapping):
        if verifier.get("expected_diagnosis") and not any("diagnosis" in ln for ln in lines):
            lines.append(f"- expected_diagnosis: {verifier['expected_diagnosis']}")
        if isinstance(verifier.get("expected_summary"), Mapping):
            lines.append(f"- expected_summary: {json.dumps(verifier['expected_summary'], ensure_ascii=False)[:300]}")
    for k, v in obj.items():
        if k in {"diagnosis", "fault_mechanism", "root_cause", "actual_behavior", "intended_behavior", "chosen_action", "strategy", "exit_code", "commands", "recovery_commands", "scpi_commands", "steps", "actions", "sequence", *code_keys}:
            continue
        if isinstance(v, (bool, int, float, str)):
            sv = str(v)
            if len(sv) <= 180:
                lines.append(f"- {k}: {sv}")
        elif isinstance(v, Mapping) and len(v) <= 8:
            lines.append(f"- {k}: {json.dumps(v, ensure_ascii=False)[:220]}")

    if not lines:
        return None
    body_out = _clip_text(_compact_repetitive_trace_lines("\n".join(lines)), max_chars)
    tag = "fault_diagnosis_hint" if any(k in obj for k in ("fault_mechanism", "buggy_fails")) else "privileged_solution_outline"
    return tag, body_out


def _extract_fenced_code(text: str) -> tuple[str, str] | None:
    """Return `(lang, body)` of the first fenced code block in `text`, or None."""
    m = re.search(r"```([A-Za-z0-9_+#-]*)\n(.*?)```", text, flags=re.DOTALL)
    if not m:
        return None
    return m.group(1).strip().lower(), m.group(2)


def _apply_gold_fix_to_buggy(buggy: str, bug_file: str, gold_text: str) -> str | None:
    """Apply either a `{"edits":[...]}` JSON patch or full-file fenced replacement to `buggy`."""
    fenced = _extract_fenced_code(gold_text)
    raw_body = fenced[1] if fenced else gold_text
    lang = fenced[0] if fenced else ""
    # Try JSON edits patch first
    if lang in ("", "json") and '"edits"' in raw_body:
        try:
            obj = json.loads(raw_body.strip())
            if isinstance(obj, dict) and isinstance(obj.get("edits"), list):
                cur = buggy
                changed = False
                for ed in obj["edits"]:
                    if not isinstance(ed, Mapping):
                        continue
                    f_ed = str(ed.get("file") or bug_file).strip()
                    if bug_file and f_ed and f_ed != bug_file and not bug_file.endswith("/" + f_ed):
                        continue
                    old_s = str(ed.get("old") or "")
                    new_s = str(ed.get("new") or "")
                    if old_s and old_s in cur:
                        cur = cur.replace(old_s, new_s, 1)
                        changed = True
                if changed:
                    return cur
        except Exception:
            pass
    # Fallback: full-file fenced replacement
    if fenced and raw_body.strip() and raw_body != buggy:
        return raw_body
    return None


def _build_bugfix_diff_hint(
    verifier: Mapping[str, Any],
    gold_visible_text: str = "",
    max_chars: int = 3200,
) -> str:
    """Build a minimal unified-diff root-cause hint from `workspace_files`/`buggy_files` vs gold fix."""
    ws = verifier.get("workspace_files")
    if not isinstance(ws, Mapping) or not ws:
        ws = verifier.get("buggy_files")
    if not isinstance(ws, Mapping) or not ws:
        return ""
    exp = verifier.get("expected_final_files") if isinstance(verifier.get("expected_final_files"), Mapping) else {}
    bug_file = str(verifier.get("bug_file") or verifier.get("target_file") or "").strip()
    diffs: list[str] = []

    if exp:
        candidate_files = [bug_file] if (bug_file and bug_file in exp) else sorted(exp.keys())
        for fname in candidate_files:
            before = str(ws.get(fname, ""))
            after = str(exp.get(fname, ""))
            if before == after:
                continue
            udiff = "".join(
                difflib.unified_diff(
                    before.splitlines(keepends=True),
                    after.splitlines(keepends=True),
                    fromfile=f"buggy/{fname}",
                    tofile=f"fixed/{fname}",
                    n=2,
                )
            ).strip()
            if udiff:
                diffs.append(udiff)
    elif bug_file and bug_file in ws and gold_visible_text:
        before = str(ws.get(bug_file, ""))
        after = _apply_gold_fix_to_buggy(before, bug_file, gold_visible_text)
        if after is not None and after != before:
            udiff = "".join(
                difflib.unified_diff(
                    before.splitlines(keepends=True),
                    after.splitlines(keepends=True),
                    fromfile=f"buggy/{bug_file}",
                    tofile=f"fixed/{bug_file}",
                    n=2,
                )
            ).strip()
            if udiff:
                diffs.append(udiff)

    if not diffs:
        return ""
    parts = ["<root_cause_diff>\n" + _clip_text("\n\n".join(diffs), max_chars - 350) + "\n</root_cause_diff>"]
    exp_stdout = str(verifier.get("expected_stdout") or verifier.get("pass_marker") or "").strip()
    if exp_stdout:
        parts.append("<expected_verification>\n" + _clip_text(exp_stdout, 300) + "\n</expected_verification>")
    return "\n".join(parts)


def _build_bridge_world_plan_hint(task: Mapping[str, Any], max_chars: int = 3200) -> str:
    """Build a causal side-effect world-transition hint for Bridge tasks without native line traces (e.g. Wave 33)."""
    lines: list[str] = []
    lang = str(task.get("language") or "").strip()
    entry = str(task.get("entryFile") or task.get("entry") or "").strip()
    if lang or entry:
        lines.append(f"Language: {lang} | Entry: {entry}")

    if task.get("worldMode") == "reactive":
        sequence = []
        for effect in task.get("expectedEffects", []):
            op = effect.get("operation")
            if op == "event.recv" and isinstance(effect.get("result"), Mapping):
                event = effect["result"]
                label = event.get("name", event.get("signal", ""))
                op = f"receive {event.get('kind', 'event')} {label}".strip()
            if isinstance(op, str):
                sequence.append(op)
        if sequence:
            lines.append("Recorded host steps: " + " → ".join(sequence[:48]))
    clp = task.get("codeLoadPlan")
    if isinstance(clp, list) and clp:
        loaded = []
        for item in clp[:12]:
            if isinstance(item, Mapping):
                loaded.append(str(item.get("path") or item.get("file") or item.get("symbol") or item))
            else:
                loaded.append(str(item))
        lines.append("Files/symbols needed: " + ", ".join(loaded))

    init_w = task.get("initialWorld") if isinstance(task.get("initialWorld"), Mapping) else {}
    final_w = task.get("expectedFinalWorld") if isinstance(task.get("expectedFinalWorld"), Mapping) else {}
    init_fs = init_w.get("files") if isinstance(init_w.get("files"), Mapping) else {}
    final_fs = final_w.get("files") if isinstance(final_w.get("files"), Mapping) else {}
    if init_fs or final_fs:
        created = sorted(set(final_fs) - set(init_fs))
        deleted = sorted(set(init_fs) - set(final_fs))
        modified = sorted(k for k in (set(init_fs) & set(final_fs)) if init_fs[k] != final_fs[k])
        if created:
            lines.append(f"FS created: {created[:10]}")
        if modified:
            lines.append(f"FS modified: {modified[:10]}")
        if deleted:
            lines.append(f"FS deleted: {deleted[:10]}")

    http_fx = task.get("httpFixtures")
    if isinstance(http_fx, list) and http_fx:
        urls = [
            f"{fx.get('method', 'GET')} {fx.get('url') or fx.get('path', '')} -> {fx.get('status', 200)}"
            for fx in http_fx[:8]
            if isinstance(fx, Mapping)
        ]
        if urls:
            lines.append("HTTP fixtures: " + "; ".join(urls))

    exp_cli = task.get("expectedCli")
    if isinstance(exp_cli, Mapping):
        ec = exp_cli.get("exitCode", exp_cli.get("exit_code"))
        out = str(exp_cli.get("stdout") or "").strip()
        err = str(exp_cli.get("stderr") or "").strip()
        summary = f"exit={ec}"
        if out:
            summary += f" | stdout={_clip_text(out, 450)!r}"
        if err:
            summary += f" | stderr={_clip_text(err, 250)!r}"
        lines.append("Expected outcome: " + summary)

    if len(lines) <= 1:
        return ""
    return "<side_effect_execution_plan>\n" + _clip_text("\n".join(lines), max_chars) + "\n</side_effect_execution_plan>"


def _build_clean_reference_opsd_hint(
    row: Mapping[str, Any] | None,
    verifier: Mapping[str, Any] | None,
    *,
    max_chars: int = 3600,
) -> str:
    """Build a privileged `<clean_reference_implementation>` OPSD teacher hint for self-healing rows.

    Allows the teacher to condition on the clean/fixed implementation (plus optional root-cause
    diff and clean execution trace) while the student sees ONLY the messy/buggy implementation
    and failing symptoms — directly counteracting buggy-code anchoring!
    """
    src_obj: Any = None
    diff_txt = ""
    clean_trace = ""
    for container in (row, verifier):
        if not isinstance(container, Mapping):
            continue
        pth = container.get("privileged_teacher_hint")
        if isinstance(pth, Mapping):
            if src_obj is None and pth.get("clean_reference_implementation"):
                src_obj = pth.get("clean_reference_implementation")
            if not diff_txt and isinstance(pth.get("root_cause_diff"), str):
                diff_txt = pth["root_cause_diff"].strip()
            if not clean_trace and isinstance(pth.get("clean_mechanistic_trace"), str):
                clean_trace = pth["clean_mechanistic_trace"].strip()
        if src_obj is None and container.get("clean_reference_implementation"):
            src_obj = container.get("clean_reference_implementation")
        if not diff_txt and isinstance(container.get("root_cause_diff"), str):
            diff_txt = container["root_cause_diff"].strip()
        if not clean_trace and isinstance(container.get("clean_mechanistic_trace"), str):
            clean_trace = container["clean_mechanistic_trace"].strip()

    if src_obj is None:
        return ""

    if isinstance(src_obj, Mapping):
        chunks = [f"### {fname}\n{str(code).rstrip()}" for fname, code in sorted(src_obj.items())]
        clean_code_text = "\n\n".join(chunks).strip()
    else:
        clean_code_text = str(src_obj).strip()
    if not clean_code_text:
        return ""

    parts: list[str] = []
    code_budget = max(800, int(max_chars * 0.62))
    parts.append("<clean_reference_implementation>\n" + _clip_text(clean_code_text, code_budget) + "\n</clean_reference_implementation>")
    rem = max_chars - len(parts[0]) - 120
    if diff_txt and rem > 240:
        d_cap = min(rem // 2 if clean_trace else rem, 1200)
        parts.append("<root_cause_diff>\n" + _clip_text(diff_txt, d_cap) + "\n</root_cause_diff>")
        rem -= len(parts[-1])
    if clean_trace and rem > 240:
        parts.append("<clean_execution_trace>\n" + _clip_text(clean_trace, rem) + "\n</clean_execution_trace>")
    return "\n".join(parts)


def _decode_b64_preview(raw: Any, max_chars: int = 180) -> str:
    if not isinstance(raw, str) or not raw:
        return ""
    try:
        import base64

        data = base64.b64decode(raw, validate=True)
        txt = data.decode("utf-8", errors="replace")
        return _clip_text(txt, max_chars)
    except Exception:
        return _clip_text(raw, max_chars)


_STAGE5_ORACLE_CACHE: dict[str, dict[str, Any]] | None = None


def _load_stage5_reference_oracles() -> dict[str, dict[str, Any]]:
    """Lazily load train-split-only Stage 5 reference target outlines for Failure-OPSD teachers."""
    global _STAGE5_ORACLE_CACHE
    if _STAGE5_ORACLE_CACHE is not None:
        return _STAGE5_ORACLE_CACHE
    oracle_path = _REPO_ROOT / "runs/curriculum-v17/stage5_reference_oracles.json"
    if not oracle_path.exists():
        _STAGE5_ORACLE_CACHE = {}
        return _STAGE5_ORACLE_CACHE
    try:
        raw = json.loads(oracle_path.read_text(encoding="utf-8"))
        _STAGE5_ORACLE_CACHE = raw if isinstance(raw, dict) else {}
    except Exception:
        _STAGE5_ORACLE_CACHE = {}
    return _STAGE5_ORACLE_CACHE


def _build_repo_transform_opsd_hint(
    row: Mapping[str, Any] | None,
    verifier: Mapping[str, Any] | None,
    *,
    max_chars: int = 4800,
) -> str:
    """Build a compact teacher-only oracle hint for Stage 5 interactive transform & interpreter-encode tasks."""
    if not isinstance(verifier, Mapping):
        return ""
    vkind = str(verifier.get("kind") or "")
    lines: list[str] = []
    if vkind in ("repo_transform_cli", "repo_transform_effects"):
        contract = verifier.get("target_contract")
        if isinstance(contract, Mapping):
            lines.append(
                "Target contract: "
                + json.dumps(
                    {
                        k: contract.get(k)
                        for k in ("language", "entry", "run_interface", "build_cmd")
                        if k in contract
                    },
                    ensure_ascii=False,
                )
            )
        edit_files = verifier.get("target_edit_files")
        if isinstance(edit_files, list) and edit_files:
            lines.append("Required target edit files: " + json.dumps(edit_files, ensure_ascii=False))
        req_copies = verifier.get("required_source_copies")
        if isinstance(req_copies, Mapping) and req_copies:
            copy_ops = [{"file": f"dst://{dst}", "copy_from": f"src://{src}"} for dst, src in req_copies.items()]
            lines.append("Required repo.edit copy_from ops (MUST execute before submitting): " + json.dumps(copy_ops, ensure_ascii=False))
        pub_cases = verifier.get("public_cases")
        cases = pub_cases if (isinstance(pub_cases, list) and pub_cases) else []
        if cases:
            lines.append(f"Public verification cases ({len(cases)} total; solve generally, never hardcode):")
            for idx, case in enumerate(cases[:4]):
                if not isinstance(case, Mapping):
                    continue
                if isinstance(case.get("expected"), Mapping):
                    exp = case["expected"]
                    entry: dict[str, Any] = {"exit": exp.get("exit")}
                    if case.get("argv"):
                        entry["argv"] = case["argv"][:8]
                    st_in = _decode_b64_preview(case.get("stdin"), 120)
                    if st_in:
                        entry["stdin"] = st_in
                    st_out = _decode_b64_preview(exp.get("stdout"), 180)
                    if st_out:
                        entry["expected_stdout"] = st_out
                    st_err = _decode_b64_preview(exp.get("stderr"), 120)
                    if st_err:
                        entry["expected_stderr"] = st_err
                    if isinstance(case.get("files"), Mapping) and case["files"]:
                        entry["input_files"] = sorted(str(k) for k in case["files"].keys())[:8]
                    lines.append(f"  case[{idx}]: {json.dumps(entry, ensure_ascii=False)}")
                elif "arguments" in case and "expected_json" in case:
                    lines.append(
                        f"  case[{idx}]: args={_clip_text(json.dumps(case['arguments'], ensure_ascii=False), 160)} -> expected={_clip_text(str(case['expected_json']), 180)}"
                    )
                elif "hex" in case and "value" in case:
                    lines.append(
                        f"  case[{idx}]: hex={_clip_text(str(case['hex']), 80)} -> value={_clip_text(json.dumps(case['value'], ensure_ascii=False), 200)}"
                    )
                elif "counts" in case and "indices" in case:
                    lines.append(
                        f"  case[{idx}]: counts={case['counts'][:12]} -> indices={case['indices'][:12]}"
                    )
                elif "fixture" in case and "observable" in case:
                    lines.append(
                        f"  case[{idx}]: fixture={_clip_text(json.dumps(case['fixture'], ensure_ascii=False), 160)} -> observable={_clip_text(json.dumps(case['observable'], ensure_ascii=False), 200)}"
                    )
                else:
                    brief = {k: case[k] for k in list(case.keys())[:5]}
                    lines.append(f"  case[{idx}]: {_clip_text(json.dumps(brief, ensure_ascii=False), 220)}")
    elif vkind == "native_language_probe_encode":
        if verifier.get("interpreter_format"):
            lines.append(f"Interpreter format: {verifier['interpreter_format']}")
        if verifier.get("query") is not None:
            lines.append("Hidden probe query: " + _clip_text(json.dumps(verifier["query"], ensure_ascii=False), 400))
        if verifier.get("reconstruction") is not None:
            lines.append(
                "Target reconstruction oracle: "
                + _clip_text(json.dumps(verifier["reconstruction"], ensure_ascii=False), 1200)
            )
    else:
        return ""

    if isinstance(row, Mapping):
        rid = str(row.get("id") or "").strip()
        if rid:
            oracle = _load_stage5_reference_oracles().get(rid)
            if isinstance(oracle, Mapping):
                tfiles = oracle.get("target_files")
                if isinstance(tfiles, list) and tfiles:
                    lines.append("Verified reference target files: " + json.dumps(tfiles[:12], ensure_ascii=False))
                outline = str(oracle.get("reference_outline") or "").strip()
                if outline:
                    lines.append("<reference_target_outline>\n" + _clip_text(outline, 2400) + "\n</reference_target_outline>")

    if not lines:
        return ""
    body = _clip_text("\n".join(lines), max_chars)
    return "<privileged_transform_oracle>\n" + body + "\n</privileged_transform_oracle>"


def build_privileged_hint_text(
    messages: Sequence[Mapping[str, Any]],
    *,
    turn_msg_index: int,
    row: Mapping[str, Any] | None = None,
    max_hint_chars: int = 4000,
) -> str:
    """Build a rich, non-leaky privileged reference hint for OPSD teacher scoring.

    Priority order (avoiding boilerplate stubs and minimizing raw answer shortcutting):
      0. Privileged `<clean_reference_implementation>` (+ diff & clean trace) for self-healing
         buggy-vs-clean rows (Wave 46+): teacher sees the clean program, student sees the buggy one!
      1. Minimal `<root_cause_diff>` + `<expected_verification>` for `native_bugfix` rows (Waves 30–39).
      2. Genuine `<mechanistic_trace>` from native runtime instrumentation (Stage 16B / Wave 27B).
      3. Causal `<side_effect_execution_plan>` for Bridge tasks without native line traces (Wave 33).
      4. Compact `<verified_target_reference>` fallback (for exec_json / remaining actions), strictly clipped.
    """
    sections: list[str] = []

    verifier = row.get("verifier") if (isinstance(row, Mapping) and isinstance(row.get("verifier"), Mapping)) else None
    task = row.get("task") if (isinstance(row, Mapping) and isinstance(row.get("task"), Mapping)) else None

    # 0) Clean-reference self-healing teacher hint (teacher gets good program, student gets buggy one!)
    clean_ref_hint = _build_clean_reference_opsd_hint(row, verifier, max_chars=max(max_hint_chars, 5600))
    if clean_ref_hint:
        return (
            clean_ref_hint
            + "\n\nPrivileged clean reference implementation above (do NOT mention, quote, or copy it verbatim; "
            + "do not be misled by bugs or red herrings in the broken implementation below—diagnose and heal step-by-step).\n\n"
        )

    # 0b) Description -> lm.pseudo/free OPSD teacher hint (teacher sees real multi-file OSS codebase in <hidden_source>)
    if isinstance(row, Mapping):
        try:
            from tinker_multimodal.free_pseudo_spec_env import (
                build_description_to_pseudo_opsd_teacher_messages,
                is_description_to_pseudo_opsd_row,
            )

            if is_description_to_pseudo_opsd_row(row):
                probe = build_description_to_pseudo_opsd_teacher_messages(
                    [{"role": "user", "content": ""}],
                    row,
                    max_source_chars=max(max_hint_chars * 2, 10000),
                )
                if probe and isinstance(probe[0].get("content"), str) and probe[0]["content"].strip():
                    return probe[0]["content"]
        except Exception:
            pass

    # 1) Minimal root-cause diff for native_bugfix rows (Waves 30–39: 780/780 = 100%!)
    if verifier is not None and "bugfix" in str(verifier.get("kind") or ""):
        gold_vis = ""
        for m in reversed(messages):
            if m.get("role") == "assistant":
                gold_vis = _extract_visible_action_summary(m)
                if gold_vis:
                    break
        diff_hint = _build_bugfix_diff_hint(
            verifier,
            gold_visible_text=gold_vis,
            max_chars=min(3200, max_hint_chars),
        )
        if diff_hint:
            note = _extract_existing_trace(messages)
            if note and len(note) <= 1200:
                sections.append("<root_cause_note>\n" + note + "\n</root_cause_note>")
            sections.append(diff_hint)
            return (
                "\n".join(sections)
                + "\n\nPrivileged root-cause patch reference above (do NOT mention or quote it; reason step-by-step from the source files and failing behavior below).\n\n"
            )

    # Generated only by the train-split native/VM differential builder. Keep the
    # program whole or fall back: cutting an instruction tree breaks its meaning.
    if isinstance(row, Mapping) and row.get("split") == "train":
        scaffold = row.get("verified_pseudo_scaffold")
        if isinstance(scaffold, Mapping) and scaffold.get("format") == "lm.pseudo/1-positional":
            notation = scaffold.get("notation")
            if (isinstance(notation, str) and 0 < len(notation) <= max_hint_chars
                    and hashlib.sha256(notation.encode()).hexdigest() == scaffold.get("sha256")):
                return (
                    "<verified_pseudo_ir>\n" + notation + "\n</verified_pseudo_ir>\n"
                    "The reference program uses positional lm.pseudo instructions. Use it when it helps "
                    "derive the answer. The student can use any reasoning representation.\n\n"
                )

    # 2) Authentic native mechanistic trace:
    #    (a) in-row genuine trace (Stage 16B / Wave 27B / Wave 46 `row['mechanistic_trace']`; rejects boilerplate stubs!), OR
    #    (b) enriched real runtime execution trace sidecar (`runs/clean-slate-v1-bootstrap/privileged_traces.jsonl`)!
    trace = _extract_existing_trace(messages)
    if not trace and isinstance(row, Mapping):
        raw_row_trace = str(row.get("mechanistic_trace") or "").strip()
        if raw_row_trace and not is_boilerplate_thinking_stub(raw_row_trace):
            trace = raw_row_trace
    if not trace and isinstance(row, Mapping):
        rid = str(row.get("id") or "").strip()
        if rid:
            sidecar_tr = load_privileged_trace_sidecar().get(rid, "")
            if sidecar_tr:
                trace = sidecar_tr
    if trace:
        compact_trace = _compact_repetitive_trace_lines(trace)
        sections.append("<mechanistic_trace>\n" + _clip_text(compact_trace, max_hint_chars) + "\n</mechanistic_trace>")
        # When we have a real mechanistic trace, do NOT append raw tool-call/completion JSON
        # (matching adapter.py:752 — prevents last-line shortcutting!).
        return (
            "\n".join(sections)
            + "\n\nReference execution trace above (do NOT cite it; derive your reasoning concisely and naturally from the problem below without repeating steps).\n\n"
        )

    # 3) Causal side-effect world transition plan for Bridge rows without line traces (e.g., Wave 33)
    if task is not None:
        plan_hint = _build_bridge_world_plan_hint(task, max_chars=min(2400, max_hint_chars // 2))
        if plan_hint:
            sections.append(plan_hint)

    # 3b) Privileged transform / native probe oracle (uses stage5_reference_oracles.json BEFORE rem_actions fallback)
    if verifier is not None and str(verifier.get("kind") or "") in (
        "repo_transform_cli",
        "repo_transform_effects",
        "native_language_probe_encode",
    ):
        tf_hint = _build_repo_transform_opsd_hint(row, verifier, max_chars=min(3200, max_hint_chars))
        if tf_hint:
            sections.append(tf_hint)

    # 4) Compact structured solution outline (for JSON-wrapped targets like Waves 43/44/45/46)
    #    or globally prefix-invariant full-trajectory action outline (independent of `turn_msg_index`
    #    so the prepended teacher hint stays 100% KV-cache-reusable across all turns of a trajectory!).
    rem_actions: list[str] = []
    raw_last_action = ""
    for m in messages:
        if m.get("role") == "assistant":
            s = _extract_visible_action_summary(m)
            if s:
                raw_last_action = s
                rem_actions.append(f"[step {len(rem_actions) + 1}] {s}")
    if rem_actions:
        rem_cap = max_hint_chars - sum(len(x) for x in sections) - 160
        if rem_cap > 200:
            structured = (
                _format_structured_reference_hint(raw_last_action, verifier=verifier, max_chars=rem_cap)
                if len(rem_actions) == 1
                else None
            )
            if structured is not None:
                stag, sbody = structured
                sections.append(f"<{stag}>\n{sbody}\n</{stag}>")
            else:
                rem_text = _compact_repetitive_trace_lines("\n".join(rem_actions))
                sections.append(
                    "<verified_target_reference>\n" + _clip_text(rem_text, rem_cap) + "\n</verified_target_reference>"
                )

    if not sections and verifier is not None:
        tf_hint = _build_repo_transform_opsd_hint(row, verifier, max_chars=min(3200, max_hint_chars))
        if tf_hint:
            sections.append(tf_hint)

    if not sections:
        return ""
    return (
        "\n".join(sections)
        + "\n\nPrivileged reference above (do NOT mention, quote, or copy it verbatim; derive each intermediate step naturally from the code/spec below).\n\n"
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


def build_teacher_thinking_prompt(
    renderer: Any,
    prefix_messages: Sequence[Mapping[str, Any]],
    full_messages: Sequence[Mapping[str, Any]],
    thinking_ids: tuple[int, int, int],
    *,
    turn_msg_index: int,
    row: Mapping[str, Any] | None = None,
    effort: float = 0.5,
    max_ctx: int = 65536,
    max_hint_chars: int = 4000,
) -> Any | None:
    """Build the privileged OPSD teacher `ModelInput` ending in `[<|message_model|>, <|content_thinking|>]`.

    Automatically dispatches `spec_to_exec` rows to `build_spec_to_exec_opsd_teacher_messages`
    (`hidden_source` + `pseudocode_plan` + `reference_trace`).
    """
    msg_model_id, content_thinking_id, _end_message_id = thinking_ids
    task = row.get("task") if (isinstance(row, Mapping) and isinstance(row.get("task"), Mapping)) else None

    teacher_msgs: list[dict[str, Any]] | None = None
    if isinstance(row, Mapping) or task is not None:
        try:
            from tinker_multimodal.free_pseudo_spec_env import (
                build_description_to_pseudo_opsd_teacher_messages,
                is_description_to_pseudo_opsd_row,
            )

            target_obj = row if is_description_to_pseudo_opsd_row(row) else (task if is_description_to_pseudo_opsd_row(task) else None)
            if target_obj is not None:
                teacher_msgs = build_description_to_pseudo_opsd_teacher_messages(
                    prefix_messages,
                    target_obj,
                    max_source_chars=max(max_hint_chars * 2, 10000),
                )
        except Exception:
            teacher_msgs = None

    if teacher_msgs is None and task is not None:
        try:
            from tinker_js.spec_to_exec import (
                build_spec_to_exec_opsd_teacher_messages,
                is_spec_to_exec_row,
            )

            if is_spec_to_exec_row(row) or is_spec_to_exec_row(task):
                ref_trace = _extract_existing_trace(full_messages)
                teacher_msgs = build_spec_to_exec_opsd_teacher_messages(
                    prefix_messages,
                    task,
                    reference_trace=ref_trace or None,
                    max_trace_chars=max_hint_chars,
                )
        except Exception:
            teacher_msgs = None

    if teacher_msgs is None:
        hint_header = build_privileged_hint_text(
            full_messages,
            turn_msg_index=turn_msg_index,
            row=row,
            max_hint_chars=max_hint_chars,
        )
        if not hint_header:
            return None
        teacher_msgs = _prepend_hint_to_prefix(prefix_messages, hint_header)

    t_prefix_mi = renderer.build_generation_prompt(teacher_msgs, effort=effort)
    t_mi = _append_tokens_to_model_input(t_prefix_mi, [msg_model_id, content_thinking_id])
    if int(t_mi.length) + 256 > max_ctx:
        return None
    return t_mi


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
    """Decompose a multi-turn Bridge or single-turn row into per-turn constrained likelihood targets."""
    msg_model_id, content_thinking_id, _end_message_id = thinking_ids
    raw_msgs = row.get("messages")
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
        return []
    hydrated = hydrate_multimodal_messages(raw_msgs, repo_root=repo_root, training=False)

    turns: list[dict[str, Any]] = []
    for idx, msg in enumerate(hydrated):
        if msg.get("role") != "assistant" or msg.get("trainable") is False:
            continue
        prefix_msgs = [_strip_thinking_from_msg(m) for m in hydrated[:idx]]
        action_msg = _strip_thinking_from_msg(msg)

        prefix_mi = renderer.build_generation_prompt(prefix_msgs, effort=effort)
        # Render fixed target action tokens at effort=0.0 so no empty thinking block is prepended
        sup_mi, weights = renderer.build_supervised_example(prefix_msgs + [action_msg], effort=0.0)
        w_vals = weights.tolist() if hasattr(weights, "tolist") else list(weights)
        last_zero = max((i for i, wt in enumerate(w_vals) if float(wt) <= 0.0), default=-1)
        n_target = len(w_vals) - (last_zero + 1)
        if n_target <= 0:
            continue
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

        teacher_thinking_prompt_mi = build_teacher_thinking_prompt(
            renderer,
            prefix_msgs,
            hydrated,
            thinking_ids,
            turn_msg_index=idx,
            row=row,
            effort=effort,
            max_ctx=max_ctx,
            max_hint_chars=max_hint_chars,
        )

        from tinker_js.state_note import is_state_note_interrupt

        tcs = msg.get("tool_calls") or []
        op_name = "complete"
        is_tc = bool(tcs)
        is_sn = False
        if tcs and isinstance(tcs[0], Mapping):
            fn = tcs[0].get("function") if isinstance(tcs[0].get("function"), Mapping) else {}
            op_name = str(fn.get("name") or tcs[0].get("name") or "tool")
        else:
            vis = _extract_visible_action_summary(action_msg)
            if "<write_file" in vis:
                is_tc = True
                op_name = "repo.write_file"
            elif "<tool_call>" in vis:
                is_tc = True
                m_op = re.search(r'"name"\s*:\s*"([^"]+)"', vis)
                op_name = m_op.group(1) if m_op else "tool_call"
            elif is_state_note_interrupt(vis):
                is_sn = True
                op_name = "state_note"

        after_sn = any(
            m.get("role") == "assistant" and is_state_note_interrupt(_extract_visible_action_summary(m))
            for m in prefix_msgs
        )

        turns.append(
            {
                "turn_index": len(turns),
                "message_index": idx,
                "is_tool_call": is_tc,
                "is_state_note": is_sn,
                "after_state_note": after_sn,
                "operation": op_name,
                "thinking_prompt_mi": thinking_prompt_mi,
                "target_action_tokens": target_action_tokens,
                "teacher_thinking_prompt_mi": teacher_thinking_prompt_mi,
            }
        )
    return turns


def select_turn_targets(
    turns: Sequence[Mapping[str, Any]],
    max_turns: int,
    rng: Any,
    *,
    tool_turn_boost: float = 1.8,
) -> list[dict[str, Any]]:
    """Select up to `max_turns` split turns, biasing `tool_turn_boost` toward side-effect & post-state-note turns."""
    n = len(turns)
    if n == 0 or max_turns <= 0:
        return []
    if n <= max_turns:
        return [dict(t) for t in turns]
    boost = max(1.0, float(tool_turn_boost))
    weights = np.array(
        [boost if (t.get("is_tool_call") or t.get("after_state_note")) else 1.0 for t in turns],
        dtype=np.float64,
    )
    probs = weights / float(weights.sum())
    picks = sorted(int(i) for i in rng.choice(n, size=min(max_turns, n), replace=False, p=probs))
    return [dict(turns[i]) for i in picks]


def compute_trace_aware_free_budget(
    *,
    prompt_tokens: int,
    max_thought_tokens: int,
    base_floor_frac: float = 0.20,
    min_tokens: int = 400,
    max_frac: float = 0.50,
) -> float:
    """Scale the compression-free thinking budget with prompt/codebase complexity (Stage 16B parity)."""
    base = float(max_thought_tokens) * float(np.clip(base_floor_frac, 0.05, max_frac))
    scaled = base + 0.12 * float(max(0, prompt_tokens))
    hi = float(max_thought_tokens) * float(max_frac)
    lo = min(float(min_tokens), hi)
    return float(np.clip(scaled, lo, hi))


def compute_likelihood_effective_scores(
    ll_values: Sequence[float],
    *,
    terminated_flags: Sequence[bool],
    gen_tokens_list: Sequence[int],
    max_thought_tokens: int,
    prompt_tokens: int = 0,
    target_token_count: int = 16,
    concise_bonus_nats: float = 1.5,
    relative_concise_bonus_nats: float = 0.0,
    concise_floor_frac: float = 0.20,
    compress_only_accurate_groups: bool = True,
    compression_ll_threshold: float = -0.25,
    min_healthy_tokens: int = 24,
    empty_penalty_nats: float = 12.0,
    truncation_penalty_nats: float = 20.0,
    loop_flags: Sequence[bool] | None = None,
    loop_penalty_nats: float = 15.0,
    ll_clamp_min: float = -200.0,
) -> list[float]:
    """Combine exact target log-likelihood with accurate-only trace-aware conciseness & empty/truncation/loop guards.

    Uses per-16-token linear scaling (`max(1.0, target_token_count / 16.0)`) so multi-hundred-token
    target actions (e.g., 150-300 tokens) are evaluated on an equivalent per-token NLL scale rather
    than leaving `compression_ll_threshold` unreachable. When `relative_concise_bonus_nats > 0` and
    every rollout in the group cleanly terminated without loops, ties near `best_ll` receive a gentle
    conciseness tie-breaker even on harder multi-token groups so exhaustive over-tracing is bounded.
    """
    len_scale = max(1.0, float(max(1, target_token_count)) / 16.0)
    scaled_threshold = float(compression_ll_threshold) * len_scale
    loops = list(loop_flags) if loop_flags is not None else [False] * len(ll_values)
    valid_lls = [
        max(ll_clamp_min, float(ll))
        for ll, term, is_lp in zip(ll_values, terminated_flags, loops)
        if term and (not is_lp) and math.isfinite(ll)
    ]
    all_term = bool(terminated_flags) and all(terminated_flags) and (not any(loops))
    mean_valid_ll = float(np.mean(valid_lls)) if valid_lls else ll_clamp_min
    best_ll = max(valid_lls) if valid_lls else ll_clamp_min

    allow_compression = bool(valid_lls) and (concise_bonus_nats > 0.0)
    if compress_only_accurate_groups:
        if (not all_term) or (mean_valid_ll < scaled_threshold):
            allow_compression = False
    allow_relative_compression = (
        (not allow_compression)
        and all_term
        and len(valid_lls) >= 2
        and (relative_concise_bonus_nats > 0.0)
        and (best_ll >= max(ll_clamp_min + 20.0, -60.0 * len_scale))
    )

    free_budget = compute_trace_aware_free_budget(
        prompt_tokens=prompt_tokens,
        max_thought_tokens=max_thought_tokens,
        base_floor_frac=concise_floor_frac,
    )
    span = max(1.0, float(max_thought_tokens) - free_budget)

    out: list[float] = []
    for ll, term, gtok, is_lp in zip(ll_values, terminated_flags, gen_tokens_list, loops):
        val = max(ll_clamp_min, float(ll)) if (term and math.isfinite(ll)) else ll_clamp_min
        if not term:
            val = max(ll_clamp_min, val - truncation_penalty_nats)
        if is_lp:
            val = max(ll_clamp_min, val - loop_penalty_nats)
        elif term and gtok < min_healthy_tokens:
            val -= empty_penalty_nats
        elif term and allow_compression and (val >= best_ll - 0.5 * len_scale) and (val >= max(-1.0 * len_scale, scaled_threshold)):
            eff = 1.0 if float(gtok) <= free_budget else max(0.0, 1.0 - (float(gtok) - free_budget) / span)
            val += concise_bonus_nats * eff
        elif term and allow_relative_compression and (val >= best_ll - 0.5 * len_scale):
            eff = 1.0 if float(gtok) <= free_budget else max(0.0, 1.0 - (float(gtok) - free_budget) / span)
            val += float(relative_concise_bonus_nats) * eff
        out.append(float(val))
    return out


def compute_std_floored_advantages(
    scores: Sequence[float],
    *,
    std_floor: float = 0.5,
    clip_val: float = 2.5,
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


def compute_posterior_target_anchor_weights(
    raw_lls: Sequence[float],
    terminated_flags: Sequence[bool],
    *,
    anchor_weight: float = 0.25,
    loop_flags: Sequence[bool] | None = None,
) -> list[float]:
    """Compute Stage 16B posterior-weighted EM target-action anchor weights `eff_weight * softmax(ll_i) * N_valid`."""
    if anchor_weight <= 0.0:
        return [0.0] * len(raw_lls)
    loops = list(loop_flags) if loop_flags is not None else [False] * len(raw_lls)
    valid_idxs = [
        i
        for i, (ll, term, is_lp) in enumerate(zip(raw_lls, terminated_flags, loops))
        if term and (not is_lp) and math.isfinite(ll)
    ]
    if not valid_idxs:
        return [0.0] * len(raw_lls)
    valid_lls = [max(-200.0, float(raw_lls[i])) for i in valid_idxs]
    max_ll = max(valid_lls)
    exps = [math.exp(max(ll - max_ll, -50.0)) for ll in valid_lls]
    tot = sum(exps) or 1.0
    out = [0.0] * len(raw_lls)
    for idx, ev in zip(valid_idxs, exps):
        out[idx] = float(anchor_weight) * (ev / tot) * float(len(valid_idxs))
    return out


def compute_opsd_token_deltas(
    student_logprobs: Sequence[float],
    teacher_logprobs: Sequence[float],
    *,
    opsd_coef: float = 0.25,
    opsd_clip: float = 5.0,
    center_deltas: bool = False,
    suppress_confident_echo_boost: bool = True,
) -> tuple[list[float], float]:
    """Compute clipped per-token reverse-KL OPSD deltas `opsd_coef * clip(t_lp - s_lp)` and mean log-ratio.

    Guard against repetition-loop inversion:
      1. When `center_deltas=True` and `mean(t_lp - s_lp) < 0` (common when the student explores
         without the privileged hint), subtracting a negative mean turns tokens where `t_lp ≈ s_lp ≈ 0`
         (e.g., deterministic repetition loops!) into POSITIVE advantages. Clamping `center >= 0.0`
         when `suppress_confident_echo_boost=True` eliminates that inversion.
      2. Even without centering, tokens where both student and teacher are already >95% confident
         (`s_lp > -0.05` and `t_lp > -0.05`) are never granted positive OPSD advantage.
    """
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
    raw_center = statistics.fmean(clipped) if (center_deltas and clipped) else 0.0
    center = max(0.0, raw_center) if suppress_confident_echo_boost else raw_center
    deltas: list[float] = []
    for s_lp, t_lp, c in zip(student_logprobs, teacher_logprobs, clipped):
        d = opsd_coef * (c - center)
        if suppress_confident_echo_boost and d > 0.0 and float(s_lp) > -0.05 and float(t_lp) > -0.05:
            d = 0.0
        deltas.append(d)
    return deltas, raw_sum / max(1, len(clipped))


_DEFAULT_RPC_TIMEOUT_S = 600.0


def _fut_result(fut: Any, timeout: float = _DEFAULT_RPC_TIMEOUT_S) -> Any:
    try:
        return fut.result(timeout=timeout)
    except TypeError:
        return fut.result()


def compute_reference_kl_deltas(
    ref_sampler: Any | None,
    prompt_mi: Any,
    gen_tokens: Sequence[int],
    gen_logprobs: Sequence[float],
    *,
    kl_coef: float = 0.08,
    kl_clip: float = 20.0,
    max_ctx: int = 65536,
) -> tuple[list[float] | None, float]:
    """Compute per-token frozen reference-policy KL penalty deltas `-kl_coef * clip(old_lp - ref_lp)`.

    Matches Stage 16B `adapter.py:1889-1896`, keeping the LoRA anchored against drift & CoT bloat.
    Returns `(deltas, mean_kl)` or `(None, 0.0)` if disabled / out of context.
    """
    if ref_sampler is None or kl_coef <= 0.0 or not gen_tokens or len(gen_tokens) != len(gen_logprobs):
        return None, 0.0
    if int(prompt_mi.length) + len(gen_tokens) > max_ctx:
        return None, 0.0
    full_mi = _append_tokens_to_model_input(prompt_mi, gen_tokens)
    vals = _fut_result(ref_sampler.compute_logprobs(full_mi, prompt_logprobs_last_n=len(gen_tokens)))
    if len(vals) < len(gen_tokens):
        return None, 0.0
    tail = vals[-len(gen_tokens) :]
    if not all(v is not None and math.isfinite(float(v)) for v in tail):
        return None, 0.0
    deltas: list[float] = []
    kl_sum = 0.0
    for old_lp, ref_lp in zip(gen_logprobs, tail):
        ratio = float(old_lp) - float(ref_lp)
        bounded = max(-float(kl_clip), min(float(kl_clip), ratio))
        deltas.append(-float(kl_coef) * bounded)
        kl_sum += ratio
    return deltas, kl_sum / max(1, len(gen_tokens))


def combine_token_deltas(
    *delta_lists: Sequence[float] | None,
    length: int,
) -> list[float] | None:
    """Element-wise sum of optional per-token advantage delta lists (e.g. OPSD + Reference KL)."""
    active = [dl for dl in delta_lists if dl is not None and len(dl) == length]
    if not active:
        return None
    out = [0.0] * length
    for dl in active:
        for i, v in enumerate(dl):
            out[i] += float(v)
    return out


def score_failure_opsd_deltas(
    teacher_sampler: Any | None,
    renderer: Any,
    row: Mapping[str, Any],
    prefix_messages: Sequence[Mapping[str, Any]],
    gen_tokens: Sequence[int],
    gen_logprobs: Sequence[float],
    thinking_ids: tuple[int, int, int],
    *,
    turn_msg_index: int = 0,
    effort: float = 0.5,
    max_ctx: int = 65536,
    opsd_coef: float = 0.25,
    opsd_clip: float = 5.0,
    opsd_center_deltas: bool = True,
    truncation_prefix_tokens: int = 0,
) -> tuple[list[float] | None, float]:
    """Score a failing live rollout's `<thinking>` span under the privileged OPSD teacher (Stage 16B failure OPSD).

    Extracts the `[<|content_thinking|> ... <|end_message|>]` token span inside `gen_tokens`,
    scores ONLY those thinking tokens under the privileged teacher, and returns a full-length
    per-token delta vector (zeros outside the thinking span) + mean teacher-student log ratio.

    When `gen_tokens` is a non-looping `max_tokens` truncation (no closing `<|end_message|>`)
    and `truncation_prefix_tokens > 0`, verifies the full unclosed span is loop-free and scores
    ONLY the leading prefix (`<= truncation_prefix_tokens`) so the teacher can steer the initial
    strategy choice (e.g., lift-then-execute or feasible-first) without reinforcing runaway tails.
    """
    if teacher_sampler is None or opsd_coef <= 0.0 or not gen_tokens or len(gen_tokens) != len(gen_logprobs):
        return None, 0.0
    msg_model_id, content_thinking_id, end_message_id = thinking_ids

    think_start: int | None = None
    if len(gen_tokens) >= 2 and gen_tokens[0] == msg_model_id and gen_tokens[1] == content_thinking_id:
        think_start = 2
    elif len(gen_tokens) >= 1 and gen_tokens[0] == content_thinking_id:
        think_start = 1
    if think_start is None:
        return None, 0.0

    try:
        think_end = think_start + list(gen_tokens[think_start:]).index(end_message_id) + 1
    except ValueError:
        # Unclosed (truncated) thinking span: only allow prefix-clipped OPSD when explicitly enabled
        # AND the full unclosed thinking span is verified loop-free!
        if int(truncation_prefix_tokens) <= 0:
            return None, 0.0
        full_unclosed = [int(t) for t in gen_tokens[think_start:]]
        if not full_unclosed:
            return None, 0.0
        is_full_loop, _ = detect_token_repetition_loop(full_unclosed)
        if is_full_loop:
            return None, 0.0
        think_end = min(len(gen_tokens), think_start + int(truncation_prefix_tokens))
    z_tokens = [int(t) for t in gen_tokens[think_start:think_end]]
    z_s_lps = [float(x) for x in gen_logprobs[think_start:think_end]]
    if not z_tokens or not all(math.isfinite(x) for x in z_s_lps):
        return None, 0.0
    is_loop, _loop_reps = detect_token_repetition_loop(z_tokens)
    if is_loop:
        return None, 0.0

    raw_msgs = row.get("messages") if isinstance(row.get("messages"), list) else []
    teacher_prompt_mi = build_teacher_thinking_prompt(
        renderer,
        prefix_messages,
        raw_msgs,
        thinking_ids,
        turn_msg_index=turn_msg_index,
        row=row,
        effort=effort,
        max_ctx=max_ctx,
    )
    if teacher_prompt_mi is None or (int(teacher_prompt_mi.length) + len(z_tokens) > max_ctx):
        return None, 0.0

    t_full_mi = _append_tokens_to_model_input(teacher_prompt_mi, z_tokens)
    t_vals = _fut_result(teacher_sampler.compute_logprobs(t_full_mi, prompt_logprobs_last_n=len(z_tokens)))
    if len(t_vals) < len(z_tokens):
        return None, 0.0
    tail_t = t_vals[-len(z_tokens) :]
    if not all(v is not None and math.isfinite(float(v)) for v in tail_t):
        return None, 0.0

    z_deltas, mean_ratio = compute_opsd_token_deltas(
        z_s_lps,
        [float(v) for v in tail_t],
        opsd_coef=opsd_coef,
        opsd_clip=opsd_clip,
        center_deltas=opsd_center_deltas,
    )
    if not z_deltas:
        return None, 0.0
    full_deltas = [0.0] * len(gen_tokens)
    for off, d in enumerate(z_deltas):
        full_deltas[think_start + off] = d
    return full_deltas, mean_ratio


def _group_temperatures(base_temp: float, group_size: int, spread: float) -> list[float]:
    if group_size <= 1 or spread <= 1e-6:
        return [float(base_temp)] * max(1, group_size)
    return [
        float(np.clip(base_temp + spread * (-1.0 + 2.0 * i / (group_size - 1)), 0.3, 1.3))
        for i in range(group_size)
    ]


def run_likelihood_opsd_turn_group(
    sampler: Any,
    turn_target: Mapping[str, Any],
    thinking_ids: tuple[int, int, int],
    *,
    group_size: int = 4,
    max_thought_tokens: int = 4096,
    temperature: float = 0.8,
    temperature_spread: float = 0.1,
    max_ctx: int = 65536,
    std_floor: float = 0.5,
    concise_bonus_nats: float = 1.5,
    relative_concise_bonus_nats: float = 0.0,
    concise_floor_frac: float = 0.20,
    compress_only_accurate_groups: bool = True,
    compression_ll_threshold: float = -0.25,
    target_anchor_weight: float = 0.25,
    tool_turn_anchor_weight: float = 0.25,
    opsd_coef: float = 0.25,
    opsd_clip: float = 5.0,
    opsd_ll_threshold: float = -0.5,
    opsd_center_deltas: bool = False,
    teacher_sampler: Any | None = None,
    reference_sampler: Any | None = None,
    reference_kl_coef: float = 0.08,
    reference_kl_clip: float = 20.0,
    anchor_kl_scale: float = 0.0,
    datum_length_norm_power: float = 0.5,
    delta_norm: float | None = None,
) -> dict[str, Any]:
    """Execute one full Stage-16B-parity Constrained Likelihood RL + EM Anchor + OPSD + Ref-KL turn group."""
    from tinker import types
    from tinker_js.stage17b_unified_rl import build_multimodal_rl_datum

    _msg_model_id, _content_thinking_id, end_message_id = thinking_ids
    thinking_prompt_mi = turn_target["thinking_prompt_mi"]
    target_tokens = list(turn_target["target_action_tokens"])
    teacher_prompt_mi = turn_target.get("teacher_thinking_prompt_mi")
    is_tool_call = bool(turn_target.get("is_tool_call", False))

    headroom = 64
    avail = max_ctx - headroom - int(thinking_prompt_mi.length) - len(target_tokens)
    budget = min(int(max_thought_tokens), avail)
    if budget < 64:
        return {"datums": [], "skipped": True, "reason": "context_budget_too_small"}

    # Sample G thinking chains — with per-rollout temperature spread when spread > 0 (Stage 16B parity!)
    temps = _group_temperatures(temperature, group_size, temperature_spread)
    if temperature_spread > 1e-6 and group_size > 1:
        sample_futs = [
            sampler.sample(
                prompt=thinking_prompt_mi,
                num_samples=1,
                sampling_params=types.SamplingParams(
                    max_tokens=budget,
                    temperature=t_i,
                    stop=[end_message_id],
                ),
            )
            for t_i in temps
        ]
        seqs = []
        for sf in sample_futs:
            s_out = _fut_result(sf)
            if s_out.sequences:
                seqs.append(s_out.sequences[0])
    else:
        out = _fut_result(
            sampler.sample(
                prompt=thinking_prompt_mi,
                num_samples=group_size,
                sampling_params=types.SamplingParams(
                    max_tokens=budget,
                    temperature=temperature,
                    stop=[end_message_id],
                ),
            )
        )
        seqs = list(out.sequences or [])

    if not seqs:
        return {"datums": [], "skipped": True, "reason": "empty_sequences"}

    z_tokens_list: list[list[int]] = []
    z_lps_list: list[list[float]] = []
    terminated_flags: list[bool] = []
    loop_flags: list[bool] = []
    valid_flags: list[bool] = []

    t_client = teacher_sampler or sampler

    for seq in seqs:
        z_toks = [int(t) for t in seq.tokens]
        z_lps = [float(x) for x in (seq.logprobs or [])]
        valid = bool(z_toks) and len(z_lps) == len(z_toks) and all(math.isfinite(x) for x in z_lps)
        term = valid and (z_toks[-1] == end_message_id)
        is_lp = valid and detect_token_repetition_loop(z_toks)[0]
        z_tokens_list.append(z_toks if valid else [])
        z_lps_list.append(z_lps if valid else [])
        terminated_flags.append(term)
        loop_flags.append(is_lp)
        valid_flags.append(valid)

    # 1) Score exact log P(fixed_target_action | prefix, z_i) concurrently across the group
    #    (and retain per-token target logprobs for ZERO-EXTRA-COST Posterior EM Target Anchors!)
    ll_futs: list[Any] = []
    for z_toks, term in zip(z_tokens_list, terminated_flags):
        if term:
            full_mi = _append_tokens_to_model_input(thinking_prompt_mi, z_toks + target_tokens)
            ll_futs.append(sampler.compute_logprobs(full_mi, prompt_logprobs_last_n=len(target_tokens)))
        else:
            ll_futs.append(None)

    raw_lls: list[float] = []
    target_lps_list: list[list[float] | None] = []
    for fut in ll_futs:
        ll_val = -200.0
        t_tok_lps: list[float] | None = None
        if fut is not None:
            vals = _fut_result(fut)
            if len(vals) >= len(target_tokens):
                tail = vals[-len(target_tokens) :]
                if all(v is not None and math.isfinite(float(v)) for v in tail):
                    t_tok_lps = [float(v) for v in tail]
                    ll_val = float(sum(t_tok_lps))
        raw_lls.append(ll_val)
        target_lps_list.append(t_tok_lps)

    # 2) Privileged-Hint OPSD teacher scoring + Frozen Reference-Policy KL scoring (concurrent!)
    #    Length-scale `opsd_ll_threshold` linearly by `len(target_tokens)/16` so long targets aren't unfairly biased.
    #    NEVER run OPSD on truncated (`not term`) or looping (`is_lp`) thoughts (prevents loop reinforcement!).
    ll_len_scale = max(1.0, float(max(1, len(target_tokens))) / 16.0)
    eff_opsd_thresh = (float(opsd_ll_threshold) * ll_len_scale) if opsd_ll_threshold is not None else None
    opsd_futs: list[Any] = []
    ref_futs: list[Any] = []
    for z_toks, valid, term, is_lp, ll_val in zip(z_tokens_list, valid_flags, terminated_flags, loop_flags, raw_lls):
        needs_opsd = (
            opsd_coef > 0.0
            and valid
            and term
            and (not is_lp)
            and teacher_prompt_mi is not None
            and (int(teacher_prompt_mi.length) + len(z_toks) <= max_ctx)
            and (eff_opsd_thresh is None or (ll_val < eff_opsd_thresh))
        )
        if needs_opsd:
            t_full_mi = _append_tokens_to_model_input(teacher_prompt_mi, z_toks)
            opsd_futs.append(t_client.compute_logprobs(t_full_mi, prompt_logprobs_last_n=len(z_toks)))
        else:
            opsd_futs.append(None)

        if reference_sampler is not None and reference_kl_coef > 0.0 and valid and (int(thinking_prompt_mi.length) + len(z_toks) <= max_ctx):
            r_full_mi = _append_tokens_to_model_input(thinking_prompt_mi, z_toks)
            ref_futs.append(reference_sampler.compute_logprobs(r_full_mi, prompt_logprobs_last_n=len(z_toks)))
        else:
            ref_futs.append(None)

    teacher_lps_list: list[list[float] | None] = []
    for z_toks, fut in zip(z_tokens_list, opsd_futs):
        t_lps: list[float] | None = None
        if fut is not None:
            t_vals = _fut_result(fut)
            if len(t_vals) >= len(z_toks):
                tail_t = t_vals[-len(z_toks) :]
                if all(v is not None and math.isfinite(float(v)) for v in tail_t):
                    t_lps = [float(v) for v in tail_t]
        teacher_lps_list.append(t_lps)

    ref_lps_list: list[list[float] | None] = []
    for z_toks, fut in zip(z_tokens_list, ref_futs):
        r_lps: list[float] | None = None
        if fut is not None:
            r_vals = _fut_result(fut)
            if len(r_vals) >= len(z_toks):
                tail_r = r_vals[-len(z_toks) :]
                if all(v is not None and math.isfinite(float(v)) for v in tail_r):
                    r_lps = [float(v) for v in tail_r]
        ref_lps_list.append(r_lps)

    gen_lens = [len(z) for z in z_tokens_list]
    eff_scores = compute_likelihood_effective_scores(
        raw_lls,
        terminated_flags=terminated_flags,
        gen_tokens_list=gen_lens,
        max_thought_tokens=budget,
        prompt_tokens=int(thinking_prompt_mi.length),
        target_token_count=len(target_tokens),
        concise_bonus_nats=concise_bonus_nats,
        relative_concise_bonus_nats=relative_concise_bonus_nats,
        concise_floor_frac=concise_floor_frac,
        compress_only_accurate_groups=compress_only_accurate_groups,
        compression_ll_threshold=compression_ll_threshold,
        loop_flags=loop_flags,
    )
    raw_advs = compute_std_floored_advantages(eff_scores, std_floor=std_floor)
    # Never assign positive advantage to truncated or looping thoughts!
    advs = [
        min(0.0, a) if ((not term) or is_lp) else a
        for a, term, is_lp in zip(raw_advs, terminated_flags, loop_flags)
    ]

    # 3) Posterior-Weighted EM Target-Action Anchor weights (excluding looping thoughts)
    eff_anchor_w = float(tool_turn_anchor_weight if is_tool_call else target_anchor_weight)
    anchor_weights = compute_posterior_target_anchor_weights(
        raw_lls, terminated_flags, anchor_weight=eff_anchor_w, loop_flags=loop_flags
    )

    datums: list[Any] = []
    opsd_active = 0
    opsd_ratios: list[float] = []
    kl_means: list[float] = []
    anchor_count = 0

    valid_gen_lens = [ln for ln in gen_lens if ln > 0]
    if delta_norm is not None:
        eff_delta_norm = max(1.0, float(delta_norm))
    elif valid_gen_lens and float(datum_length_norm_power) > 0.0:
        eff_delta_norm = max(1.0, float(np.mean(valid_gen_lens)) ** float(datum_length_norm_power))
    else:
        eff_delta_norm = 1.0

    for z_toks, z_lps, adv, t_lps, r_lps, tgt_lps, a_w in zip(
        z_tokens_list, z_lps_list, advs, teacher_lps_list, ref_lps_list, target_lps_list, anchor_weights
    ):
        if not z_toks or not z_lps:
            continue

        opsd_deltas: list[float] | None = None
        if t_lps is not None:
            od, mean_ratio = compute_opsd_token_deltas(
                z_lps,
                t_lps,
                opsd_coef=opsd_coef,
                opsd_clip=opsd_clip,
                center_deltas=opsd_center_deltas,
            )
            if od:
                opsd_deltas = od
                opsd_active += 1
                opsd_ratios.append(mean_ratio)

        kl_deltas: list[float] | None = None
        if r_lps is not None and reference_kl_coef > 0.0:
            kd: list[float] = []
            k_sum = 0.0
            for old_lp, ref_lp in zip(z_lps, r_lps):
                ratio = float(old_lp) - float(ref_lp)
                bounded = max(-float(reference_kl_clip), min(float(reference_kl_clip), ratio))
                kd.append(-float(reference_kl_coef) * bounded)
                k_sum += ratio
            kl_deltas = kd
            kl_means.append(k_sum / max(1, len(z_lps)))

        combined_deltas = combine_token_deltas(opsd_deltas, kl_deltas, length=len(z_toks))
        d = build_multimodal_rl_datum(
            thinking_prompt_mi,
            z_toks,
            z_lps,
            float(adv),
            max_ctx=max_ctx,
            length_norm_power=datum_length_norm_power,
            token_advantage_deltas=combined_deltas,
            delta_norm=eff_delta_norm,
        )
        if d is not None:
            datums.append(d)

        # Posterior-Weighted EM Target-Action Anchor Datum (optional mild Reference-KL via `anchor_kl_scale`)
        if a_w > 1e-6 and tgt_lps is not None and len(tgt_lps) == len(target_tokens):
            anchor_prompt_mi = _append_tokens_to_model_input(thinking_prompt_mi, z_toks)
            anc_kl_deltas: list[float] | None = None
            eff_anc_kl_coef = float(reference_kl_coef) * max(0.0, float(anchor_kl_scale))
            if reference_sampler is not None and eff_anc_kl_coef > 0.0:
                anc_kl_deltas, _anc_mkl = compute_reference_kl_deltas(
                    reference_sampler,
                    anchor_prompt_mi,
                    target_tokens,
                    tgt_lps,
                    kl_coef=eff_anc_kl_coef,
                    kl_clip=reference_kl_clip,
                    max_ctx=max_ctx,
                )
            d_anc = build_multimodal_rl_datum(
                anchor_prompt_mi,
                target_tokens,
                tgt_lps,
                float(a_w),
                max_ctx=max_ctx,
                length_norm_power=datum_length_norm_power,
                token_advantage_deltas=anc_kl_deltas,
                delta_norm=eff_delta_norm,
            )
            if d_anc is not None:
                datums.append(d_anc)
                anchor_count += 1

    term_lls = [ll for ll, t in zip(raw_lls, terminated_flags) if t]
    return {
        "datums": datums,
        "skipped": False,
        "group_size": len(seqs),
        "terminated_count": sum(1 for t in terminated_flags if t),
        "loop_count": sum(1 for lp in loop_flags if lp),
        "mean_ll": float(np.mean(term_lls)) if term_lls else -200.0,
        "best_ll": float(max(term_lls)) if term_lls else -200.0,
        "mean_think_tokens": float(np.mean(gen_lens)) if gen_lens else 0.0,
        "opsd_active": opsd_active,
        "opsd_mean_log_ratio": float(np.mean(opsd_ratios)) if opsd_ratios else 0.0,
        "ref_kl_mean": float(np.mean(kl_means)) if kl_means else 0.0,
        "anchor_datums": anchor_count,
    }


__all__ = [
    "MidRolloutLoopGuard",
    "build_privileged_hint_text",
    "build_teacher_thinking_prompt",
    "combine_token_deltas",
    "compute_likelihood_effective_scores",
    "compute_opsd_token_deltas",
    "compute_posterior_target_anchor_weights",
    "compute_reference_kl_deltas",
    "compute_std_floored_advantages",
    "compute_trace_aware_free_budget",
    "detect_repetition_loop",
    "detect_token_repetition_loop",
    "detect_turn_repetition_loop",
    "extract_turn_targets_from_row",
    "is_boilerplate_thinking_stub",
    "normalize_obs_signature",
    "resolve_thinking_token_ids",
    "run_likelihood_opsd_turn_group",
    "score_failure_opsd_deltas",
    "select_turn_targets",
]
