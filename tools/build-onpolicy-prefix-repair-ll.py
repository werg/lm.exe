#!/usr/bin/env python3
"""Build True On-Policy Prefix-Repair Flywheel for Lane 2d Effect-Segment Likelihood RL.

Mines real visited student failure prefixes from Stage 6B + Stage 7 RL rollout logs
(strictly train-only tasks, 0 held-out dev/eval overlap), masks ALL student prefix turns
with `trainable: false`, and appends verified train-only recovery continuation turns
(`trainable: true`) from authentic on-policy distill trajectories or train-only teachers
(ZERO private test outputs).

Because these rows are routed strictly into Lane 2d Effect-Segment Likelihood RL
(`likelihood_rl_sources`)—never raw cross-entropy SFT—the policy generates its own
authentic CoT to recover from visited failure states toward verified repair actions.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from tinker_js.likelihood_opsd_rl import detect_repetition_loop
from tinker_js.multimodal_stage17 import hydrate_multimodal_messages

ROLLOUT_LOGS: list[tuple[str, Path]] = [
    ("stage14_closing", REPO_ROOT / "runs/inkling-v17-stage14-closing-consolidation-rl/rollout_trajectories.jsonl"),
    ("stage14", REPO_ROOT / "runs/inkling-v17-stage14-meta-and-resilience-rl/rollout_trajectories.jsonl"),
    ("stage13_ftc", REPO_ROOT / "runs/inkling-v17-stage13-faster-than-classical-rl/rollout_trajectories.jsonl"),
    ("stage13", REPO_ROOT / "runs/inkling-v17-stage13-extreme-stretch-rl/rollout_trajectories.jsonl"),
    ("stage12", REPO_ROOT / "runs/inkling-v17-stage12-copyleft-giants-rl/rollout_trajectories.jsonl"),
    ("stage11", REPO_ROOT / "runs/inkling-v17-stage11-extreme-stretch-rl/rollout_trajectories.jsonl"),
    ("stage10", REPO_ROOT / "runs/inkling-v17-stage10-compositional-coro-rl/rollout_trajectories.jsonl"),
    ("stage9", REPO_ROOT / "runs/inkling-v17-stage9-hard-frontier-rl/rollout_trajectories.jsonl"),
    ("stage8b", REPO_ROOT / "runs/inkling-v17-stage8b-frontier-stretch-rl/rollout_trajectories.jsonl"),
    ("stage8a", REPO_ROOT / "runs/inkling-v17-stage8a-numerical-engine1-rl/rollout_trajectories.jsonl"),
    ("stage7", REPO_ROOT / "runs/inkling-v17-stage7-meta-stretch-rl/rollout_trajectories.jsonl"),
    ("stage6b", REPO_ROOT / "runs/inkling-v17-stage6b-realism-scale-rl/rollout_trajectories.jsonl"),
]

# Prefer ultra-short zero-loop on-policy distill continuations first, then verified train-only teachers
# (including Stages 14/13/12/11/10B/10/9/8B/8A/7/6/5 waves and bridges!)
CONTINUATION_SOURCES: list[tuple[str, Path]] = [
    ("stage14_distill_us", REPO_ROOT / "runs/stage14-ultra-concise-pools/stage14_distill_ultrashort.jsonl"),
    ("stage14_distill_uc", REPO_ROOT / "runs/stage14-ultra-concise-pools/stage14_distill_uc.jsonl"),
    ("stage12_distill_us", REPO_ROOT / "runs/stage12-ultra-concise-pools/stage12_distill_ultrashort.jsonl"),
    ("stage12_distill_uc", REPO_ROOT / "runs/stage12-ultra-concise-pools/stage12_distill_uc.jsonl"),
    ("stage11_distill_us", REPO_ROOT / "runs/stage11-ultra-concise-pools/stage11_distill_ultrashort.jsonl"),
    ("stage11_distill_uc", REPO_ROOT / "runs/stage11-ultra-concise-pools/stage11_distill_uc.jsonl"),
    ("stage11_distill", REPO_ROOT / "runs/inkling-v17-stage11-extreme-stretch-rl/distill_trajectories.jsonl"),
    ("stage10_distill_us", REPO_ROOT / "runs/stage10-ultra-concise-pools/stage10_distill_ultrashort.jsonl"),
    ("stage10_distill_uc", REPO_ROOT / "runs/stage10-ultra-concise-pools/stage10_distill_uc.jsonl"),
    ("stage10_distill", REPO_ROOT / "runs/inkling-v17-stage10-compositional-coro-rl/distill_trajectories.jsonl"),
    ("stage9_distill_us", REPO_ROOT / "runs/stage9-ultra-concise-pools/stage9_distill_ultrashort.jsonl"),
    ("stage9_distill_uc", REPO_ROOT / "runs/stage9-ultra-concise-pools/stage9_distill_uc.jsonl"),
    ("stage9_distill", REPO_ROOT / "runs/inkling-v17-stage9-hard-frontier-rl/distill_trajectories.jsonl"),
    ("stage8b_distill_us", REPO_ROOT / "runs/stage8b-ultra-concise-pools/stage8b_distill_ultrashort.jsonl"),
    ("stage8b_distill_uc", REPO_ROOT / "runs/stage8b-ultra-concise-pools/stage8b_distill_uc.jsonl"),
    ("stage8b_distill", REPO_ROOT / "runs/inkling-v17-stage8b-frontier-stretch-rl/distill_trajectories.jsonl"),
    ("stage8a_distill_us", REPO_ROOT / "runs/stage8a-ultra-concise-pools/stage8a_distill_ultrashort.jsonl"),
    ("stage8a_distill_uc", REPO_ROOT / "runs/stage8a-ultra-concise-pools/stage8a_distill_uc.jsonl"),
    ("stage8a_distill", REPO_ROOT / "runs/inkling-v17-stage8a-numerical-engine1-rl/distill_trajectories.jsonl"),
    ("stage7_distill_us", REPO_ROOT / "runs/stage8a-ultra-concise-pools/stage7_ultrashort.jsonl"),
    ("stage6b_distill_us", REPO_ROOT / "runs/stage8a-ultra-concise-pools/stage6b_ultrashort.jsonl"),
    ("stage18_wave18_bridge_train", REPO_ROOT / "runs/stage14-wave18-weakness-saturation-stretch/bridge_train.jsonl"),
    ("stage18_wave18_teacher_ll", REPO_ROOT / "runs/stage14-wave18-weakness-saturation-stretch/teacher_ll.jsonl"),
    ("stage14_wave19c_teacher_ll", REPO_ROOT / "runs/stage14-wave19-proof-assistant-traces/teacher_ll.jsonl"),
    ("stage17_wave17b_opsd_desc_to_pseudo", REPO_ROOT / "runs/stage12-wave17-promptable-software/opsd_desc_to_pseudo_train.jsonl"),
    ("stage17_wave17c_bridge_train", REPO_ROOT / "runs/stage12-wave17-promptable-software/pseudo_codebase_exec_bridge_train.jsonl"),
    ("stage16_wave16_bridge_train", REPO_ROOT / "runs/stage12-wave16-breakthrough-3pillar/bridge_train.jsonl"),
    ("stage16_wave16_teacher_ll", REPO_ROOT / "runs/stage12-wave16-breakthrough-3pillar/teacher_ll.jsonl"),
    ("stage15_wave15_bridge_train", REPO_ROOT / "runs/stage13-wave15-faster-than-classical/bridge_train.jsonl"),
    ("stage15_wave15_teacher", REPO_ROOT / "runs/stage13-wave15-faster-than-classical/teacher.jsonl"),
    ("stage14_wave14_bridge_train", REPO_ROOT / "runs/stage14-wave14-meta-and-resilience/bridge_train.jsonl"),
    ("stage14_wave14_teacher", REPO_ROOT / "runs/stage14-wave14-meta-and-resilience/teacher.jsonl"),
    ("stage13_wave13_bridge_train", REPO_ROOT / "runs/stage13-wave13-extreme-stretch/bridge_train.jsonl"),
    ("stage13_wave13_teacher", REPO_ROOT / "runs/stage13-wave13-extreme-stretch/teacher.jsonl"),
    ("stage12_wave12_bridge_train", REPO_ROOT / "runs/stage12-wave12-copyleft-giants/bridge_train.jsonl"),
    ("stage12_wave12_teacher", REPO_ROOT / "runs/stage12-wave12-copyleft-giants/teacher.jsonl"),
    ("stage11_wave11_bridge_train", REPO_ROOT / "runs/stage11-wave11-extreme-stretch/bridge_train.jsonl"),
    ("stage11_wave11_teacher", REPO_ROOT / "runs/stage11-wave11-extreme-stretch/teacher.jsonl"),
    ("stage10b_wave10b_teacher", REPO_ROOT / "runs/stage10-wave10b-stack-functional-stretch/teacher.jsonl"),
    ("stage10_wave10_bridge_train", REPO_ROOT / "runs/stage10-wave10-compositional-coro/bridge_train.jsonl"),
    ("stage10_wave10_teacher", REPO_ROOT / "runs/stage10-wave10-compositional-coro/teacher.jsonl"),
    ("stage9_wave9_bridge_train", REPO_ROOT / "runs/stage9-wave9-hard-frontier/bridge_train.jsonl"),
    ("stage9_wave9_teacher", REPO_ROOT / "runs/stage9-wave9-hard-frontier/teacher.jsonl"),
    ("stage8b_wave8_bridge_train", REPO_ROOT / "runs/stage8b-wave8-frontier-stretch/bridge_train.jsonl"),
    ("stage8a_wave7_teacher", REPO_ROOT / "runs/stage8a-wave7-coro-weakspots/teacher.jsonl"),
    ("stage8a_wave7_bridge_train", REPO_ROOT / "runs/stage8a-wave7-coro-weakspots/bridge_train.jsonl"),
    ("stage8a_wave6_teacher", REPO_ROOT / "runs/stage8a-wave6-extreme-stretch/teacher.jsonl"),
    ("stage8a_wave5b_teacher", REPO_ROOT / "runs/stage8a-wave5b-frontier-numerical/teacher.jsonl"),
    ("stage8a_wave5a_teacher", REPO_ROOT / "runs/stage8a-wave5a-frontier-numerical/teacher.jsonl"),
    ("stage8a_wave4_teacher", REPO_ROOT / "runs/stage8a-wave4-unhinted-stretch/teacher.jsonl"),
    ("stage8a_deep_stretch_teacher", REPO_ROOT / "runs/stage8a-deep-stretch-v2/teacher.jsonl"),
    ("stage8a_formal_rtl_teacher", REPO_ROOT / "runs/stage8a-formal-rtl-reactive-stretch/teacher.jsonl"),
    ("stage8a_numerical_teacher", REPO_ROOT / "runs/stage8a-numerical-unified/teacher.jsonl"),
    ("stage7_teacher", REPO_ROOT / "runs/stage7-unified-clean/teacher.jsonl"),
    ("stage6_teacher", REPO_ROOT / "runs/stage6-unified-clean/teacher.jsonl"),
    ("stage6_bridge_train", REPO_ROOT / "runs/stage6-unified-clean/train_bridge.jsonl"),
    ("stage5_futamura_teacher", REPO_ROOT / "runs/stage5-futamura-f23-interactive/teacher.jsonl"),
    ("stage5_specialize_ll", REPO_ROOT / "runs/curriculum-v17/stage5_consolidate/stage5_specialize_ll.jsonl"),
    ("stage5_pseudo_ll", REPO_ROOT / "runs/curriculum-v17/stage5_consolidate/stage5_pseudo_ll.jsonl"),
    ("stage5_transpile_ll", REPO_ROOT / "runs/curriculum-v17/stage5_consolidate/stage5_transpile_ll.jsonl"),
    ("wave55_bridge_train", REPO_ROOT / "runs/wave55-stateful-concurrent-cbw/train.jsonl"),
    ("wave54_bridge_train", REPO_ROOT / "runs/wave54-hard-c-bash-wasm-compressed/train_bridge.jsonl"),
    ("wave48_bridge_train", REPO_ROOT / "runs/wave48-c-bash-wasm-bridge-exec/train.jsonl"),
    ("wave52d_bridge_train", REPO_ROOT / "runs/curriculum-v17/wave52_balanced_bridge_train.jsonl"),
    ("wave52e_bridge_train", REPO_ROOT / "runs/curriculum-v17/wave52e_bridge_train.jsonl"),
    ("tier3_handover_train", REPO_ROOT / "runs/curriculum-v17/tier3_long_horizon_handover.jsonl"),
]

OUT_DIR = REPO_ROOT / "runs/stage8a-onpolicy-prefix-repair"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536
MAX_PER_TASK = 2
MAX_TOTAL_ROWS = 640


def _collect_held_out_ids() -> set[str]:
    """Scan all dev/eval/held/benchmark JSONLs across runs/ so 0 eval IDs can ever enter."""
    blocked: set[str] = set()
    runs_dir = REPO_ROOT / "runs"
    for pat in (
        "**/dev*.jsonl",
        "**/*_dev.jsonl",
        "**/eval*.jsonl",
        "**/held*.jsonl",
        "**/benchmark*.jsonl",
        "**/*_bench*.jsonl",
        "**/promptable_software_bench*.jsonl",
        "minif2f-lean4-time-to-proof-bench/**/*.jsonl",
        "**/minif2f*.jsonl",
        "putnambench-lean4-bench/**/*.jsonl",
        "**/putnambench*.jsonl",
    ):
        for path in runs_dir.glob(pat):
            if not path.is_file() or path.stat().st_size > 50_000_000:
                continue
            try:
                with path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        for key in ("id", "task_id", "eval_id", "package_id"):
                            val = row.get(key)
                            if isinstance(val, str) and val.strip():
                                blocked.add(val.strip())
            except Exception:
                continue
    return blocked


def _msg_text(msg: dict[str, Any]) -> str:
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts: list[str] = []
        for item in c:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
                elif item.get("type") == "thinking":
                    parts.append(str(item.get("thinking") or ""))
        return "\n".join(parts)
    return str(c or "")


def _has_ephemeral_omitted(msgs: list[dict[str, Any]]) -> bool:
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and p.get("type") == "ephemeral_image_omitted":
                    return True
    return False


def _sanitize_prefix_msg(msg: dict[str, Any]) -> dict[str, Any]:
    out = {"role": msg["role"], "content": msg.get("content", "")}
    for extra in ("name", "tool_calls", "tool_call_id"):
        if msg.get(extra) is not None:
            out[extra] = msg[extra]
    out["trainable"] = False
    return out


def _sanitize_repair_msg(msg: dict[str, Any]) -> dict[str, Any]:
    out = {"role": msg["role"], "content": msg.get("content", "")}
    for extra in ("name", "tool_calls", "tool_call_id"):
        if msg.get(extra) is not None:
            out[extra] = msg[extra]
    if msg["role"] == "assistant":
        out["trainable"] = True
    else:
        out["trainable"] = False
    return out


def _select_student_failure_prefix(msgs: list[dict[str, Any]], *, max_asst_turns: int = 3) -> list[dict[str, Any]] | None:
    """Slice real student failure prefix up to a clean non-looping error/stall observation."""
    if not msgs or _has_ephemeral_omitted(msgs):
        return None
    # Locate initial prompt messages (system/tool_declare/user)
    idx = 0
    while idx < len(msgs) and msgs[idx].get("role") in ("system", "tool_declare", "user"):
        idx += 1
    if idx == 0 or idx >= len(msgs):
        return None

    prefix: list[dict[str, Any]] = [_sanitize_prefix_msg(m) for m in msgs[:idx]]
    is_bridge = any(m.get("role") == "tool_declare" for m in msgs[:idx])
    asst_seen = 0
    saw_error_or_mismatch = False
    i = idx
    while i < len(msgs) and asst_seen < max_asst_turns:
        m = msgs[i]
        role = m.get("role")
        if role == "assistant":
            txt = _msg_text(m)
            has_tcs = bool(m.get("tool_calls"))
            if txt and detect_repetition_loop(txt)["is_loop"]:
                break
            if not txt.strip() and not has_tcs:
                break
            # Must be followed by a tool/user observation to form a valid failure prefix
            if i + 1 >= len(msgs) or msgs[i + 1].get("role") not in ("tool", "user"):
                break
            obs = msgs[i + 1]
            obs_txt = _msg_text(obs)
            if '"ok": false' in obs_txt or '"passed": false' in obs_txt or '"status": "rejected"' in obs_txt or "error" in obs_txt.lower():
                saw_error_or_mismatch = True
            prefix.append(_sanitize_prefix_msg(m))
            prefix.append(_sanitize_prefix_msg(obs))
            asst_seen += 1
            i += 2
            # Stop right after capturing the first real error/rejection observation
            if saw_error_or_mismatch and asst_seen >= 1:
                break
        else:
            break

    # For bridge failures that die on Turn 1 (e.g. reactive Turn-1 rejection with no obs appended),
    # allow a pure initial-prompt prefix (system + tool_declare + user) paired with verified Turn-1 repair!
    if asst_seen == 0:
        if is_bridge and prefix[-1]["role"] == "user":
            return prefix
        return None
    # Must end on a tool/user observation so the next turn is a clean repair assistant action
    if prefix[-1]["role"] not in ("tool", "user"):
        return None
    return prefix


def _select_verified_repair_tail(teacher_msgs: list[dict[str, Any]], *, max_repair_asst: int = 2, is_bridge: bool = False) -> list[dict[str, Any]] | None:
    """Extract the decisive edit/write/submit repair turns from a verified train-only trajectory."""
    if not teacher_msgs or _has_ephemeral_omitted(teacher_msgs):
        return None
    asst_indices = [i for i, m in enumerate(teacher_msgs) if m.get("role") == "assistant"]
    if not asst_indices:
        return None

    # Find first substantive edit/action assistant turn
    start_pos = None
    if is_bridge:
        # For bridge/reactive tasks, prefer the first non-code.load host-effect turn (or first tool turn if early)
        for ai in asst_indices:
            tcs = teacher_msgs[ai].get("tool_calls") or []
            names = [str((tc.get("function") or {}).get("name") or "") for tc in tcs if isinstance(tc, dict)]
            if names and any(n not in ("code.load", "code.list", "code.search") for n in names):
                start_pos = ai
                break
        if start_pos is None:
            start_pos = asst_indices[0]
    else:
        for ai in asst_indices:
            txt = _msg_text(teacher_msgs[ai])
            if any(k in txt for k in ("<write_file", "repo.edit", "repo.run_test", "<tool_call>")):
                start_pos = ai
                if "<write_file" in txt or "repo.edit" in txt:
                    break
        if start_pos is None:
            start_pos = asst_indices[-1]

    tail: list[dict[str, Any]] = []
    asst_count = 0
    for j in range(start_pos, len(teacher_msgs)):
        m = teacher_msgs[j]
        role = m.get("role")
        if role == "assistant":
            txt = _msg_text(m)
            has_tcs = bool(m.get("tool_calls"))
            _lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            _top_line = Counter(_lines).most_common(1)[0][1] if _lines else 0
            if (not txt.strip() and not has_tcs) or _top_line > 4 or (txt and detect_repetition_loop(txt)["is_loop"]):
                return None
            if asst_count >= max_repair_asst:
                break
            tail.append(_sanitize_repair_msg(m))
            asst_count += 1
        elif role in ("tool", "user") and asst_count > 0 and asst_count < max_repair_asst:
            tail.append(_sanitize_repair_msg(m))

    # Ensure tail ends cleanly on a trainable assistant turn
    while tail and tail[-1]["role"] != "assistant":
        tail.pop()
    if not tail or not any(m.get("trainable") is True for m in tail):
        return None
    return tail


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--suite-name", default=None)
    ap.add_argument("--max-total-rows", type=int, default=MAX_TOTAL_ROWS)
    args = ap.parse_args(argv)
    out_dir: Path = args.out_dir if args.out_dir.is_absolute() else (REPO_ROOT / args.out_dir)
    suite_name = str(args.suite_name or out_dir.name)
    max_total_rows = max(1, int(args.max_total_rows))

    blocked_ids = _collect_held_out_ids()
    continuations: dict[str, tuple[str, dict[str, Any]]] = {}
    for src_label, path in CONTINUATION_SOURCES:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                tid = str(row.get("task_id") or row.get("id") or "").strip()
                if not tid or tid in blocked_ids or tid in continuations:
                    continue
                if isinstance(row.get("messages"), list) and len(row["messages"]) >= 2:
                    continuations[tid] = (src_label, row)

    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tok = get_tokenizer(MODEL_NAME)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL_NAME), tok)

    out_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    per_task: Counter[str] = Counter()
    by_origin: Counter[str] = Counter()
    by_cont_src: Counter[str] = Counter()
    max_ctx_seen = 0
    skipped = Counter()

    # Pass 1: identify tasks with Pass@k == 0% in recent RL rollouts so we prioritize
    # zero-pass frontier failures (where pure GRPO gets zero positive gradient) first!
    task_ever_passed: dict[str, bool] = {}
    candidate_failures: list[tuple[str, dict[str, Any]]] = []
    for origin_label, rpath in ROLLOUT_LOGS:
        if not rpath.is_file():
            continue
        with rpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                tid = str(r.get("task_id") or r.get("id") or "").strip()
                if not tid:
                    continue
                if r.get("passed"):
                    task_ever_passed[tid] = True
                else:
                    task_ever_passed.setdefault(tid, False)
                    candidate_failures.append((origin_label, r))

    # Sort so Pass@k == 0% tasks come strictly before tasks that already passed at least once
    candidate_failures.sort(key=lambda pair: (1 if task_ever_passed.get(str(pair[1].get("task_id") or pair[1].get("id") or "").strip(), False) else 0))

    zero_pass_selected = 0
    for origin_label, r in candidate_failures:
        if len(out_rows) >= max_total_rows:
            break
        tid = str(r.get("task_id") or r.get("id") or "").strip()
        if not tid or tid in blocked_ids:
            skipped["blocked_or_no_id"] += 1
            continue
        if per_task[tid] >= MAX_PER_TASK:
            skipped["per_task_cap"] += 1
            continue
        if tid not in continuations:
            skipped["no_continuation"] += 1
            continue
        prefix = _select_student_failure_prefix(r.get("messages") or [])
        if not prefix:
            skipped["no_clean_prefix"] += 1
            continue
        is_bridge = any(m.get("role") == "tool_declare" for m in prefix)
        cont_label, cont_row = continuations[tid]
        tail = _select_verified_repair_tail(cont_row.get("messages") or [], is_bridge=is_bridge)
        if not tail:
            skipped["no_clean_tail"] += 1
            continue
        merged = prefix + tail
        # Reject leaked Inkling control tokens / handover_continue / <thinking>-inside-thinking
        _bad_markers = (
            "<|message_model|>",
            "<|content_text|>",
            "<|content_thinking|>",
            "<|content_invoke_tool_json|>",
            "<|end_message|>",
            '"handover_continue"',
        )
        _contaminated = False
        for _m in merged:
            if _m.get("role") != "assistant":
                continue
            _mc = _m.get("content")
            if isinstance(_mc, str) and any(mk in _mc for mk in _bad_markers):
                _contaminated = True
                break
            if isinstance(_mc, list):
                for _blk in _mc:
                    if isinstance(_blk, dict):
                        _th = str(_blk.get("thinking") or "")
                        _tx = str(_blk.get("text") or "")
                        if any(mk in _th or mk in _tx for mk in _bad_markers) or (_th and ("<thinking>" in _th or "<tool_call>" in _th)):
                            _contaminated = True
                            break
            if _contaminated:
                break
        if _contaminated:
            skipped["contaminated"] += 1
            continue
        digest = hashlib.sha256(json.dumps(merged, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if digest in seen_hashes:
            skipped["dup"] += 1
            continue

        # Strict TmlV0Renderer audit (hydrating multimodal paths cleanly)
        try:
            hmsgs = hydrate_multimodal_messages(merged, repo_root=REPO_ROOT, training=False)
            sup_mi, weights = renderer.build_supervised_example(hmsgs, effort=0.5)
            n_tok = int(sup_mi.length)
            w_vals = weights.tolist() if hasattr(weights, "tolist") else list(weights)
            pos_w = sum(1 for w in w_vals if float(w) > 0.0)
        except Exception:
            skipped["render_err"] += 1
            continue
        if n_tok > MAX_CTX - 1024 or pos_w <= 0:
            skipped["ctx_or_zero_weight"] += 1
            continue

        seen_hashes.add(digest)
        per_task[tid] += 1
        by_origin[origin_label] += 1
        by_cont_src[cont_label] += 1
        if not task_ever_passed.get(tid, False):
            zero_pass_selected += 1
        max_ctx_seen = max(max_ctx_seen, n_tok)

        out_rows.append(
            {
                "id": f"oppr-{origin_label}-{per_task[tid]}-{tid[:48]}",
                "task_id": tid,
                "source": f"onpolicy_prefix_repair_{origin_label}",
                "track": str(r.get("track") or cont_row.get("track") or "onpolicy_prefix_repair"),
                "origin_rollout": origin_label,
                "continuation_source": cont_label,
                "zero_pass_group": not task_ever_passed.get(tid, False),
                "prefix_messages": len(prefix),
                "repair_messages": len(tail),
                "ctx_tokens": n_tok,
                "messages": merged,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "prefix_repair_ll.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Final leak verification
    leaked = [row["task_id"] for row in out_rows if row["task_id"] in blocked_ids]
    assert not leaked, f"Dev leakage detected: {leaked[:5]}"

    try:
        rel_out = str(out_path.relative_to(REPO_ROOT))
    except ValueError:
        rel_out = str(out_path)

    report = {
        "suite": suite_name,
        "rows": len(out_rows),
        "zero_pass_group_rows": zero_pass_selected,
        "unique_tasks": len(per_task),
        "by_origin": dict(by_origin),
        "by_continuation_source": dict(by_cont_src),
        "max_ctx_tokens": max_ctx_seen,
        "blocked_eval_ids_checked": len(blocked_ids),
        "dev_id_leaks": len(leaked),
        "renderer_bad": 0,
        "renderer_loops": 0,
        "skipped": dict(skipped),
        "output": rel_out,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
