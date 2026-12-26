#!/usr/bin/env python3
"""Held-out Stage 5 Higher-Order Operator Benchmark (`transpile`, `pseudo`, `interpreter`, `specialize`).

Evaluates any Tinker checkpoint on a deterministic, zero-leakage 64-task held-out panel
(16 tasks per operator, drawn exclusively from `split=dev/heldout` files with verified
native/VM verifiers and zero ID overlap against `tools/operator_portfolio/specialist-inputs.json`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
from collections import Counter
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.likelihood_opsd_rl import detect_turn_repetition_loop
from tinker_js.multimodal_stage17 import (
    dispatch_unified_verifier,
    extract_tml_thinking_and_text,
    hydrate_multimodal_messages,
)
from tinker_js.prompt_standards import enhance_messages_prompts
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env

# Deterministic, zero-leakage held-out Stage 5 operator panel (16 tasks per operator = 64 total).
STAGE5_HELD_PANEL: dict[str, list[tuple[str, int, str]]] = {
    "transpile": [
        ("runs/whole-package-ports/semver/held.jsonl", 3, "interactive"),
        ("runs/whole-package-ports/base58/held.jsonl", 3, "interactive"),
        ("runs/whole-package-ports/jmespath/held.jsonl", 3, "interactive"),
        ("runs/mustache-course/release/dev-ports.jsonl", 3, "interactive"),
        ("runs/editorconfig-ports/dev.jsonl", 2, "interactive"),
        ("runs/cpython-stateful/dev.private.jsonl", 1, "interactive"),
        ("runs/dotenv-workload/dev.private.jsonl", 1, "interactive"),
    ],
    "transpile_disjoint": [
        ("runs/wave53-native-closures/dev.jsonl", 4, "interactive"),
        ("runs/wave53-repo-transform/dev.jsonl", 3, "interactive"),
        ("runs/reference-oss-ports/json5/dev-interactive.jsonl", 1, "interactive"),
        ("runs/markup-ports-release-1/dev.jsonl", 1, "interactive"),
    ],
    "pseudo": [
        ("runs/universal-ir-positional/dev.jsonl", 6, "interactive"),
        ("runs/ir-bulk-packages/debian/merged/dev.jsonl", 6, "interactive"),
        ("runs/universal-ir-package-routes-v2/dev.jsonl", 2, "interactive"),
        ("runs/universal-ir-package-expansion/dev.jsonl", 2, "interactive"),
    ],
    "interpreter": [
        ("runs/esolang-native-units/release/dev-write.jsonl", 4, "interactive"),
        ("runs/catseye-breadth/host-course/dev-write.jsonl", 2, "interactive"),
        ("runs/esolang-native-units/release/dev-apply.jsonl", 4, "single"),
        ("runs/catseye-breadth/host-course/dev-apply.jsonl", 2, "single"),
        ("runs/executor-revision-pairs/held.jsonl", 4, "single"),
    ],
    "specialize": [
        ("runs/mustache-course/f1/dev.jsonl", 5, "interactive"),
        ("runs/lm-mix-gettext/dev.jsonl", 4, "interactive"),
        ("runs/futamura-property-projections/dev.jsonl", 4, "interactive"),
        ("runs/futamura-cmix/dev.jsonl", 1, "interactive"),
        ("runs/font-specialization/dev.jsonl", 2, "interactive"),
    ],
    "futamura_f23": [
        ("runs/stage5-futamura-f23-interactive/dev.jsonl", 7, "interactive"),
    ],
    "stage6_frontier": [
        ("runs/stage6-frontier-higher-order/dev.jsonl", 9, "interactive"),
    ],
    "frontier_s1": [
        ("runs/frontier-s1-compositional-futamura/dev.jsonl", 8, "interactive"),
    ],
    "frontier_s2": [
        ("runs/frontier-s2-executable-pseudocode/dev_interactive.jsonl", 12, "interactive"),
    ],
    "frontier_s3": [
        ("runs/frontier-s3-unified-revival/dev.jsonl", 12, "interactive"),
    ],
    "frontier_s4": [
        ("runs/frontier-s4-untouched-frontiers/dev.jsonl", 14, "interactive"),
    ],
    "frontier_s5": [
        ("runs/frontier-s5-stretch-streaming/dev.jsonl", 9, "interactive"),
    ],
    "realism_v1": [
        ("runs/frontier-realism-v1/dev.jsonl", 14, "interactive"),
    ],
    "stage6_unified": [
        ("runs/stage6-unified-clean/dev_interactive.jsonl", 32, "interactive"),
        ("runs/stage6-unified-clean/dev_causal_dag.jsonl", 4, "interactive"),
        ("runs/stage6-unified-clean/dev_single.jsonl", 5, "single"),
    ],
    "stage6_canary": [
        ("runs/stage6-unified-clean/dev_interactive.jsonl", 6, "interactive"),
        ("runs/stage6-unified-clean/dev_causal_dag.jsonl", 2, "interactive"),
        ("runs/stage6-unified-clean/dev_single.jsonl", 4, "single"),
    ],
    "stage7_unified": [
        ("runs/stage7-unified-clean/dev_interactive.jsonl", 26, "interactive"),
        ("runs/stage7-unified-clean/dev_free_pseudo.jsonl", 4, "interactive"),
    ],
    "stage8a_numerical": [
        ("runs/stage8a-numerical-unified/dev.jsonl", 40, "interactive"),
    ],
    "stage8a_formal_rtl_reactive": [
        ("runs/stage8a-formal-rtl-reactive-stretch/dev.jsonl", 5, "interactive"),
    ],
    "stage8a_deep_stretch_v2": [
        ("runs/stage8a-deep-stretch-v2/dev.jsonl", 12, "interactive"),
    ],
    "stage8a_wave4_unhinted": [
        ("runs/stage8a-wave4-unhinted-stretch/dev.jsonl", 8, "auto"),
    ],
    "stage8a_wave5a_frontier": [
        ("runs/stage8a-wave5a-frontier-numerical/dev.jsonl", 8, "interactive"),
    ],
    "stage8a_wave5b_frontier": [
        ("runs/stage8a-wave5b-frontier-numerical/dev.jsonl", 12, "interactive"),
    ],
    "stage8a_wave6_extreme": [
        ("runs/stage8a-wave6-extreme-stretch/dev_interactive.jsonl", 8, "interactive"),
    ],
    "stage8a_wave7_coro_weakspots": [
        ("runs/stage8a-wave7-coro-weakspots/single_dev.jsonl", 2, "single"),
        ("runs/stage8a-wave7-coro-weakspots/bridge_dev.jsonl", 4, "bridge"),
        ("runs/stage8a-wave7-coro-weakspots/vloop_dev.jsonl", 2, "interactive"),
    ],
    "stage8b_wave8_frontier_stretch": [
        ("runs/stage8b-wave8-frontier-stretch/single_dev.jsonl", 2, "single"),
        ("runs/stage8b-wave8-frontier-stretch/bridge_dev.jsonl", 4, "bridge"),
        ("runs/stage8b-wave8-frontier-stretch/vloop_dev.jsonl", 6, "interactive"),
    ],
    "stage9_wave9_hard_frontier": [
        ("runs/stage9-wave9-hard-frontier/single_dev.jsonl", 3, "single"),
        ("runs/stage9-wave9-hard-frontier/bridge_dev.jsonl", 3, "bridge"),
        ("runs/stage9-wave9-hard-frontier/vloop_dev.jsonl", 6, "interactive"),
    ],
    "stage10_wave10_compositional_coro": [
        ("runs/stage10-wave10-compositional-coro/single_dev.jsonl", 2, "single"),
        ("runs/stage10-wave10-compositional-coro/bridge_dev.jsonl", 4, "bridge"),
        ("runs/stage10-wave10-compositional-coro/vloop_dev.jsonl", 6, "interactive"),
    ],
    "stage10_wave10b_stack_functional": [
        ("runs/stage10-wave10b-stack-functional-stretch/single_dev.jsonl", 8, "single"),
    ],
    "stage11_wave11_extreme_stretch": [
        ("runs/stage11-wave11-extreme-stretch/single_dev.jsonl", 4, "single"),
        ("runs/stage11-wave11-extreme-stretch/bridge_dev.jsonl", 4, "bridge"),
        ("runs/stage11-wave11-extreme-stretch/vloop_dev.jsonl", 4, "interactive"),
    ],
    "stage12_wave12_copyleft_giants": [
        ("runs/stage12-wave12-copyleft-giants/single_dev.jsonl", 3, "single"),
        ("runs/stage12-wave12-copyleft-giants/bridge_dev.jsonl", 3, "bridge"),
        ("runs/stage12-wave12-copyleft-giants/vloop_dev.jsonl", 6, "interactive"),
    ],
    "stage13_wave13_extreme_stretch": [
        ("runs/stage13-wave13-extreme-stretch/single_dev.jsonl", 2, "single"),
        ("runs/stage13-wave13-extreme-stretch/bridge_dev.jsonl", 2, "bridge"),
        ("runs/stage13-wave13-extreme-stretch/vloop_dev.jsonl", 4, "interactive"),
    ],
    "stage14_wave14_meta_and_resilience": [
        ("runs/stage14-wave14-meta-and-resilience/single_dev.jsonl", 4, "single"),
        ("runs/stage14-wave14-meta-and-resilience/bridge_dev.jsonl", 2, "bridge"),
        ("runs/stage14-wave14-meta-and-resilience/vloop_dev.jsonl", 4, "interactive"),
    ],
    "stage15_wave15_faster_than_classical": [
        ("runs/stage13-wave15-faster-than-classical/single_dev.jsonl", 4, "single"),
        ("runs/stage13-wave15-faster-than-classical/bridge_dev.jsonl", 2, "bridge"),
        ("runs/stage13-wave15-faster-than-classical/vloop_dev.jsonl", 4, "interactive"),
    ],
    "stage16_wave16_breakthrough_3pillar": [
        ("runs/stage12-wave16-breakthrough-3pillar/single_dev.jsonl", 4, "single"),
        ("runs/stage12-wave16-breakthrough-3pillar/bridge_dev.jsonl", 2, "bridge"),
        ("runs/stage12-wave16-breakthrough-3pillar/vloop_dev.jsonl", 6, "interactive"),
    ],
    "stage17_wave17_promptable_software": [
        ("runs/promptable-software-bench/promptable_software_bench.jsonl", 36, "auto"),
    ],
    "stage18_wave18_weakness_saturation_stretch": [
        ("runs/stage14-wave18-weakness-saturation-stretch/single_dev.jsonl", 3, "single"),
        ("runs/stage14-wave18-weakness-saturation-stretch/bridge_dev.jsonl", 4, "bridge"),
        ("runs/stage14-wave18-weakness-saturation-stretch/vloop_dev.jsonl", 5, "interactive"),
    ],
    "bug_resilience_bench": [
        ("runs/bug-resilience-bench/bug_resilience_bench.jsonl", 20, "auto"),
    ],
    "stage7_8a_canary": [
        ("runs/stage7-unified-clean/dev_interactive.jsonl", 6, "interactive"),
        ("runs/stage8a-numerical-unified/dev.jsonl", 6, "interactive"),
    ],
}

# Expanded high-precision held-out panel (~2.5x larger core: 50 transpile + 32 pseudo + 48 interpreter + 32 specialize = 162 core).
STAGE5_HELD_PANEL_EXPANDED: dict[str, list[tuple[str, int, str]]] = {
    **STAGE5_HELD_PANEL,
    "transpile": [
        ("runs/whole-package-ports/semver/held.jsonl", 6, "interactive"),
        ("runs/whole-package-ports/base58/held.jsonl", 6, "interactive"),
        ("runs/whole-package-ports/jmespath/held.jsonl", 12, "interactive"),
        ("runs/mustache-course/release/dev-ports.jsonl", 16, "interactive"),
        ("runs/editorconfig-ports/dev.jsonl", 7, "interactive"),
        ("runs/cpython-stateful/dev.private.jsonl", 2, "interactive"),
        ("runs/dotenv-workload/dev.private.jsonl", 1, "interactive"),
    ],
    "transpile_disjoint": [
        ("runs/wave53-native-closures/dev.jsonl", 4, "interactive"),
        ("runs/wave53-repo-transform/dev.jsonl", 3, "interactive"),
        ("runs/reference-oss-ports/json5/dev-interactive.jsonl", 1, "interactive"),
        ("runs/markup-ports-release-1/dev.jsonl", 1, "interactive"),
    ],
    "pseudo": [
        ("runs/universal-ir-positional/dev.jsonl", 15, "interactive"),
        ("runs/ir-bulk-packages/debian/merged/dev.jsonl", 13, "interactive"),
        ("runs/universal-ir-package-routes-v2/dev.jsonl", 2, "interactive"),
        ("runs/universal-ir-package-expansion/dev.jsonl", 2, "interactive"),
    ],
    "interpreter": [
        ("runs/esolang-native-units/release/dev-write.jsonl", 7, "interactive"),
        ("runs/catseye-breadth/host-course/dev-write.jsonl", 2, "interactive"),
        ("runs/esolang-native-units/release/dev-apply.jsonl", 14, "single"),
        ("runs/catseye-breadth/host-course/dev-apply.jsonl", 5, "single"),
        ("runs/executor-revision-pairs/held.jsonl", 20, "single"),
    ],
    "specialize": [
        ("runs/mustache-course/f1/dev.jsonl", 5, "interactive"),
        ("runs/lm-mix-gettext/dev.jsonl", 4, "interactive"),
        ("runs/futamura-property-projections/dev.jsonl", 6, "interactive"),
        ("runs/futamura-cmix/dev.jsonl", 1, "interactive"),
        ("runs/font-specialization/dev.jsonl", 16, "interactive"),
    ],
    "stage6_unified": [
        ("runs/stage6-unified-clean/dev_interactive.jsonl", 131, "interactive"),
        ("runs/stage6-unified-clean/dev_causal_dag.jsonl", 4, "interactive"),
        ("runs/stage6-unified-clean/dev_single.jsonl", 5, "single"),
    ],
    "stage7_unified": [
        ("runs/stage7-unified-clean/dev_interactive.jsonl", 26, "interactive"),
        ("runs/stage7-unified-clean/dev_free_pseudo.jsonl", 4, "interactive"),
    ],
    "stage8a_numerical": [
        ("runs/stage8a-numerical-unified/dev.jsonl", 40, "interactive"),
    ],
    "stage8a_formal_rtl_reactive": [
        ("runs/stage8a-formal-rtl-reactive-stretch/dev.jsonl", 5, "interactive"),
    ],
    "stage8a_deep_stretch_v2": [
        ("runs/stage8a-deep-stretch-v2/dev.jsonl", 12, "interactive"),
    ],
    "stage8a_wave4_unhinted": [
        ("runs/stage8a-wave4-unhinted-stretch/dev.jsonl", 8, "auto"),
    ],
    "stage8a_wave5a_frontier": [
        ("runs/stage8a-wave5a-frontier-numerical/dev.jsonl", 8, "interactive"),
    ],
    "stage8a_wave5b_frontier": [
        ("runs/stage8a-wave5b-frontier-numerical/dev.jsonl", 12, "interactive"),
    ],
    "stage8a_wave6_extreme": [
        ("runs/stage8a-wave6-extreme-stretch/dev_interactive.jsonl", 8, "interactive"),
    ],
    "stage8a_wave7_coro_weakspots": [
        ("runs/stage8a-wave7-coro-weakspots/single_dev.jsonl", 2, "single"),
        ("runs/stage8a-wave7-coro-weakspots/bridge_dev.jsonl", 4, "bridge"),
        ("runs/stage8a-wave7-coro-weakspots/vloop_dev.jsonl", 2, "interactive"),
    ],
    "stage8b_wave8_frontier_stretch": [
        ("runs/stage8b-wave8-frontier-stretch/single_dev.jsonl", 2, "single"),
        ("runs/stage8b-wave8-frontier-stretch/bridge_dev.jsonl", 4, "bridge"),
        ("runs/stage8b-wave8-frontier-stretch/vloop_dev.jsonl", 6, "interactive"),
    ],
    "stage9_wave9_hard_frontier": [
        ("runs/stage9-wave9-hard-frontier/single_dev.jsonl", 3, "single"),
        ("runs/stage9-wave9-hard-frontier/bridge_dev.jsonl", 3, "bridge"),
        ("runs/stage9-wave9-hard-frontier/vloop_dev.jsonl", 6, "interactive"),
    ],
    "stage10_wave10_compositional_coro": [
        ("runs/stage10-wave10-compositional-coro/single_dev.jsonl", 2, "single"),
        ("runs/stage10-wave10-compositional-coro/bridge_dev.jsonl", 4, "bridge"),
        ("runs/stage10-wave10-compositional-coro/vloop_dev.jsonl", 6, "interactive"),
    ],
    "stage10_wave10b_stack_functional": [
        ("runs/stage10-wave10b-stack-functional-stretch/single_dev.jsonl", 8, "single"),
    ],
    "stage11_wave11_extreme_stretch": [
        ("runs/stage11-wave11-extreme-stretch/single_dev.jsonl", 4, "single"),
        ("runs/stage11-wave11-extreme-stretch/bridge_dev.jsonl", 4, "bridge"),
        ("runs/stage11-wave11-extreme-stretch/vloop_dev.jsonl", 4, "interactive"),
    ],
    "stage12_wave12_copyleft_giants": [
        ("runs/stage12-wave12-copyleft-giants/single_dev.jsonl", 3, "single"),
        ("runs/stage12-wave12-copyleft-giants/bridge_dev.jsonl", 3, "bridge"),
        ("runs/stage12-wave12-copyleft-giants/vloop_dev.jsonl", 6, "interactive"),
    ],
    "stage13_wave13_extreme_stretch": [
        ("runs/stage13-wave13-extreme-stretch/single_dev.jsonl", 2, "single"),
        ("runs/stage13-wave13-extreme-stretch/bridge_dev.jsonl", 2, "bridge"),
        ("runs/stage13-wave13-extreme-stretch/vloop_dev.jsonl", 4, "interactive"),
    ],
    "stage14_wave14_meta_and_resilience": [
        ("runs/stage14-wave14-meta-and-resilience/single_dev.jsonl", 4, "single"),
        ("runs/stage14-wave14-meta-and-resilience/bridge_dev.jsonl", 2, "bridge"),
        ("runs/stage14-wave14-meta-and-resilience/vloop_dev.jsonl", 4, "interactive"),
    ],
    "stage15_wave15_faster_than_classical": [
        ("runs/stage13-wave15-faster-than-classical/single_dev.jsonl", 4, "single"),
        ("runs/stage13-wave15-faster-than-classical/bridge_dev.jsonl", 2, "bridge"),
        ("runs/stage13-wave15-faster-than-classical/vloop_dev.jsonl", 4, "interactive"),
    ],
    "stage16_wave16_breakthrough_3pillar": [
        ("runs/stage12-wave16-breakthrough-3pillar/single_dev.jsonl", 4, "single"),
        ("runs/stage12-wave16-breakthrough-3pillar/bridge_dev.jsonl", 2, "bridge"),
        ("runs/stage12-wave16-breakthrough-3pillar/vloop_dev.jsonl", 6, "interactive"),
    ],
    "stage17_wave17_promptable_software": [
        ("runs/promptable-software-bench/promptable_software_bench.jsonl", 36, "auto"),
    ],
    "stage18_wave18_weakness_saturation_stretch": [
        ("runs/stage14-wave18-weakness-saturation-stretch/single_dev.jsonl", 3, "single"),
        ("runs/stage14-wave18-weakness-saturation-stretch/bridge_dev.jsonl", 4, "bridge"),
        ("runs/stage14-wave18-weakness-saturation-stretch/vloop_dev.jsonl", 5, "interactive"),
    ],
    "bug_resilience_bench": [
        ("runs/bug-resilience-bench/bug_resilience_bench.jsonl", 20, "auto"),
    ],
    "stage7_8a_canary": [
        ("runs/stage7-unified-clean/dev_interactive.jsonl", 6, "interactive"),
        ("runs/stage8a-numerical-unified/dev.jsonl", 6, "interactive"),
    ],
}


def _wilson_ci95(passed: int, total: int) -> tuple[float, float]:
    """Exact 95% Wilson score interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = passed / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _evenly_spaced(rows: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    if k <= 0 or not rows:
        return []
    if len(rows) <= k:
        return list(rows)
    idxs = [int(i * len(rows) / k) for i in range(k)]
    return [rows[i] for i in idxs]


def _row_workspace_hash(row: dict[str, Any]) -> str:
    v = row.get("verifier") or {}
    wf = v.get("workspace_files")
    if isinstance(wf, dict) and wf:
        return hashlib.sha256(json.dumps(sorted(wf.items()), sort_keys=True).encode()).hexdigest()[:16]
    tar = v.get("workspace_tar_gz") or row.get("workspace_tar_gz")
    if tar:
        return f"tar:{tar}"
    return ""


def _row_message_hash(row: dict[str, Any]) -> str:
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        return hashlib.sha256(json.dumps(msgs[:2], sort_keys=True).encode()).hexdigest()[:16]
    return ""


def _load_stage5_train_fingerprints() -> tuple[set[str], set[str], set[str]]:
    spec_path = _REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    ids: set[str] = set()
    ws_hashes: set[str] = set()
    msg_hashes: set[str] = set()
    for pools in spec.get("specialists", {}).values():
        for items in pools.values():
            for it in items:
                p = _REPO_ROOT / it["path"]
                if not p.is_file():
                    continue
                for line in p.open(encoding="utf-8"):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    for k in ("id", "task_id"):
                        if r.get(k):
                            ids.add(str(r[k]))
                    wh = _row_workspace_hash(r)
                    if wh:
                        ws_hashes.add(wh)
                    mh = _row_message_hash(r)
                    if mh:
                        msg_hashes.add(mh)
    return ids, ws_hashes, msg_hashes


def load_held_panel(operators: list[str], *, expanded: bool = False) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    train_ids, train_ws, train_msgs = _load_stage5_train_fingerprints()
    panel = STAGE5_HELD_PANEL_EXPANDED if expanded else STAGE5_HELD_PANEL
    tasks: list[dict[str, Any]] = []
    leak_count = 0
    overlap_stats: dict[str, int] = {"id_leaks": 0, "workspace_overlaps": 0, "message_overlaps": 0}
    for op in operators:
        for rel_path, take, mode in panel[op]:
            p = _REPO_ROOT / rel_path
            if not p.is_file():
                raise FileNotFoundError(f"Missing Stage 5 held-out file: {p}")
            rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
            if mode == "interactive":
                rows = [r for r in rows if classify_interactive_env(r) is not None]
            picked = _evenly_spaced(rows, take)
            for idx, r in enumerate(picked):
                rid = str(r.get("id") or r.get("task_id") or f"{op}:{p.stem}:{idx}")
                if rid in train_ids or str(r.get("task_id") or "") in train_ids:
                    leak_count += 1
                    overlap_stats["id_leaks"] += 1
                wh = _row_workspace_hash(r)
                ws_hit = bool(wh and wh in train_ws)
                if ws_hit:
                    overlap_stats["workspace_overlaps"] += 1
                mh = _row_message_hash(r)
                msg_hit = bool(mh and mh in train_msgs)
                if msg_hit:
                    overlap_stats["message_overlaps"] += 1
                entry = dict(r)
                entry["_operator"] = op
                if mode == "auto":
                    if isinstance(r.get("task"), dict) and r["task"].get("worldMode") == "reactive":
                        entry["_mode"] = "bridge"
                    elif classify_interactive_env(r) is not None:
                        entry["_mode"] = "interactive"
                    else:
                        entry["_mode"] = "single"
                else:
                    entry["_mode"] = mode
                entry["_source_file"] = rel_path
                entry["_eval_id"] = f"{op}::{rid}"
                entry["_workspace_overlap_with_train"] = ws_hit
                tasks.append(entry)
    return tasks, leak_count, overlap_stats


def _make_downstream_sampler_fn(
    checkpoint_id: str,
    sampler_client: Any,
    renderer: Any,
    stop_seqs: list[Any],
    *,
    max_tokens: int = 2048,
    max_ctx: int = 65536,
    effort: float = 0.0,
) -> tuple[str, Any]:
    """Wrap a frozen Tinker sampling client as `(identity, (text) -> ExecutorReply)` for `FreePseudoSpecEnv`."""
    from tinker import types
    from tinker_multimodal.encoder_downstream import ExecutorReply

    def _call(text: str) -> ExecutorReply:
        pmi = renderer.build_generation_prompt([{"role": "user", "content": str(text)}], effort=effort)
        prompt_tokens = int(pmi.length)
        if prompt_tokens + max_tokens > max_ctx:
            return ExecutorReply("", prompt_tokens, status="context_limit")
        try:
            out = sampler_client.sample(
                prompt=pmi,
                num_samples=1,
                sampling_params=types.SamplingParams(
                    max_tokens=max_tokens,
                    temperature=0.0,
                    stop=stop_seqs,
                ),
            ).result()
            seq = out.sequences[0]
        except Exception:
            return ExecutorReply("", prompt_tokens, status="unavailable")
        tokens = list(seq.tokens)
        if str(seq.stop_reason) in {"length", "max_tokens", "max_length"} or len(tokens) >= max_tokens:
            return ExecutorReply("", prompt_tokens, len(tokens), "truncated")
        try:
            parsed, _ok = renderer.parse_response(tokens)
            _thinking, visible = extract_tml_thinking_and_text(parsed)
        except (ValueError, KeyError, TypeError):
            return ExecutorReply("", prompt_tokens, len(tokens), "invalid_response")
        return ExecutorReply(visible, prompt_tokens, len(tokens))

    return (checkpoint_id, _call)


def _apply_bridge_step_messages(
    msgs: list[dict[str, Any]],
    step_out: dict[str, Any],
) -> list[dict[str, Any]]:
    """Advance bridge conversation messages without emitting orphaned `role: 'tool'` turns after handover."""
    obs_msgs = list(step_out.get("messages") or [])
    if step_out.get("compacted") and step_out.get("compactedMessages"):
        new_msgs = [dict(m) for m in step_out["compactedMessages"]]
        extra_obs = [
            {
                "name": str(m.get("name") or "tool"),
                "content": m.get("content"),
            }
            for m in obs_msgs
            if m.get("name") != "context.handover"
        ]
        if extra_obs and new_msgs and new_msgs[-1].get("role") == "user":
            tail = new_msgs[-1]
            extra_block = "\n\n[Parallel Tool Observations]\n" + json.dumps(extra_obs, ensure_ascii=False)
            if isinstance(tail.get("content"), str):
                tail["content"] = tail["content"] + extra_block
            elif isinstance(tail.get("content"), list):
                tail["content"] = [*tail["content"], {"type": "text", "text": extra_block}]
        return new_msgs
    return [*msgs, *obs_msgs]


def _eval_one_task(
    task: dict[str, Any],
    *,
    sampler: Any,
    renderer: Any,
    stop_seqs: list[Any],
    max_tokens: int,
    max_turns: int,
    max_ctx: int,
    effort: float,
    temperature: float,
    enhance_prompts: bool,
    artifact_root: Path,
    neural_executor: Any = None,
    neural_anchor: Any = None,
    allow_state_note: bool = True,
    state_note_max_segments: int = 6,
) -> dict[str, Any]:
    from tinker import types

    t0 = time.monotonic()
    op = task["_operator"]
    mode = task["_mode"]
    eid = task["_eval_id"]
    total_toks = 0
    any_trunc = False
    any_loop = False
    turns_used = 0
    passed = False
    score = 0.0
    reason = ""
    submitted_final = True

    try:
        if mode == "interactive":
            env_kind = classify_interactive_env(task)
            with tempfile.TemporaryDirectory(prefix="s5eval_") as td:
                env_obj = create_interactive_env(
                    task,
                    artifact_dir=Path(td),
                    max_turns=max_turns,
                    repo_store=artifact_root / "repo-artifacts",
                    obs_role="tool",
                    neural_executor=neural_executor,
                    neural_anchor=neural_anchor,
                )
                ctx = env_obj if hasattr(env_obj, "__enter__") else contextlib.nullcontext(env_obj)
                with ctx as env:
                    while not env.done:
                        base_msgs = enhance_messages_prompts(env.messages) if enhance_prompts else env.messages
                        hmsgs = hydrate_multimodal_messages(base_msgs, repo_root=_REPO_ROOT, training=False)
                        pmi = renderer.build_generation_prompt(hmsgs, effort=effort)
                        avail = max_ctx - int(pmi.length) - 16
                        if avail < min(768, max_tokens) and env_kind == "large_repo_loop" and env.compact_for_budget():
                            continue
                        if avail < 512:
                            any_trunc = True
                            break
                        step_max = min(max_tokens, avail)
                        out = sampler.sample(
                            prompt=pmi,
                            num_samples=1,
                            sampling_params=types.SamplingParams(
                                max_tokens=step_max,
                                temperature=temperature,
                                stop=stop_seqs,
                            ),
                        ).result()
                        seq = out.sequences[0]
                        toks = list(seq.tokens)
                        total_toks += len(toks)
                        turns_used += 1
                        turn_tr = len(toks) >= step_max - 2
                        if turn_tr:
                            any_trunc = True
                        parsed, _ = renderer.parse_response(toks)
                        thinking, visible = extract_tml_thinking_and_text(parsed)
                        turn_loop = detect_turn_repetition_loop(toks, thinking, visible, truncated=turn_tr)
                        if turn_loop:
                            any_loop = True
                        if classify_interactive_env(task) == "large_repo_loop":
                            step_res = env.step(visible, thinking=thinking, truncated=turn_tr, loop_detected=turn_loop)
                        else:
                            step_res = env.step(visible, thinking=thinking)
                        auto_grade_limit = bool(getattr(env, "AUTO_GRADE_ON_TURN_LIMIT", False))
                        default_submitted = (not bool(step_res.is_tool_call)) or (
                            bool(step_res.done) and auto_grade_limit and bool(getattr(env, "submitted_final", False))
                        )
                        submitted_final = bool((step_res.metrics or {}).get("submitted_final", default_submitted))
                        passed = bool(step_res.passed) and submitted_final
                        score = float(
                            (step_res.metrics or {}).get(
                                "score",
                                (step_res.tool_result or {}).get("score", step_res.reward),
                            )
                        )
                        reason = str((step_res.metrics or {}).get("reason") or (step_res.tool_result or {}).get("reason") or "")
                    if (
                        not submitted_final
                        and bool(getattr(env, "AUTO_GRADE_ON_TURN_LIMIT", False))
                        and bool(getattr(env, "_applied_valid_edit", False))
                        and callable(getattr(env, "_run_final_verification", None))
                    ):
                        verdict = env._run_final_verification("")
                        submitted_final = True
                        passed = bool(verdict.get("passed", False))
                        score = float(verdict.get("score", 1.0 if passed else 0.0))
                        reason = str(verdict.get("reason") or reason or "auto_graded_on_turn_limit")
                    if not submitted_final:
                        score = 0.0
                        passed = False
                        reason = reason or "ended_on_tool_call"
        elif mode == "bridge":
            from tinker_js.adapter import _json_value
            from tinker_multilang.reactive import ReactiveSession

            bridge_task = task.get("task") if isinstance(task.get("task"), dict) else task
            sess = ReactiveSession(bridge_task)
            try:
                msgs = list(sess.messages)
                while not sess.done and turns_used < max_turns:
                    base_msgs = enhance_messages_prompts(msgs) if enhance_prompts else msgs
                    hmsgs = hydrate_multimodal_messages(base_msgs, repo_root=_REPO_ROOT, training=False)
                    pmi = renderer.build_generation_prompt(hmsgs, effort=effort)
                    avail = max_ctx - int(pmi.length) - 16
                    if avail < 512:
                        any_trunc = True
                        break
                    step_max = min(max_tokens, avail)
                    out = sampler.sample(
                        prompt=pmi,
                        num_samples=1,
                        sampling_params=types.SamplingParams(
                            max_tokens=step_max,
                            temperature=temperature,
                            stop=stop_seqs,
                        ),
                    ).result()
                    seq = out.sequences[0]
                    toks = list(seq.tokens)
                    total_toks += len(toks)
                    turns_used += 1
                    turn_tr = len(toks) >= step_max - 2
                    if turn_tr:
                        any_trunc = True
                    parsed, _ = renderer.parse_response(toks)
                    thinking, visible = extract_tml_thinking_and_text(parsed)
                    pdict = _json_value(parsed)
                    has_tc = isinstance(pdict, dict) and bool(pdict.get("tool_calls"))
                    vis_eff = visible or ("<tool_call>{}</tool_call>" if has_tc else "")
                    if detect_turn_repetition_loop(toks, thinking, vis_eff, truncated=turn_tr):
                        any_loop = True
                    asst_msg = dict(pdict) if isinstance(pdict, dict) else {"role": "assistant", "content": visible or ""}
                    asst_msg.setdefault("role", "assistant")
                    msgs.append(asst_msg)
                    step_out = sess.step(asst_msg, total=total_toks)
                    msgs = _apply_bridge_step_messages(msgs, step_out)
                grade = sess.grade(total_toks)
                passed = bool(grade.get("success"))
                score = float(grade.get("reward", 1.0 if passed else 0.0))
                reason = str(grade.get("reason") or "")
                submitted_final = bool(sess.done and reason != "incomplete")
            finally:
                sess.close()
        else:
            msgs = list(task.get("messages") or [])
            if msgs and msgs[-1].get("role") == "assistant":
                msgs = msgs[:-1]
            if not msgs and task.get("prompt"):
                msgs = [{"role": "user", "content": str(task["prompt"])}]
            base_msgs = (
                enhance_messages_prompts(msgs, mode="core", allow_state_note=bool(allow_state_note))
                if enhance_prompts
                else msgs
            )
            hmsgs = hydrate_multimodal_messages(base_msgs, repo_root=_REPO_ROOT, training=False)
            pmi = renderer.build_generation_prompt(hmsgs, effort=effort)
            avail = max(256, max_ctx - int(pmi.length) - 16)
            step_max = min(max_tokens, avail)
            if allow_state_note:
                from tinker_js.state_note import run_state_note_rollout

                sn_res = run_state_note_rollout(
                    sampler,
                    renderer,
                    hmsgs,
                    effort=effort,
                    max_tokens=step_max,
                    temperature=temperature,
                    stop_seqs=stop_seqs,
                    max_segments=max(1, int(state_note_max_segments)),
                    max_ctx=max_ctx,
                    prompt_mode="core",
                    non_final_segment_cap=min(3072, max(2048, step_max)),
                )
                segs = sn_res.get("segments") or []
                turns_used = max(1, len(segs))
                total_toks = int(sn_res.get("total_gen_tokens") or 0)
                any_trunc = bool(sn_res.get("truncated"))
                any_loop = bool(sn_res.get("loop_detected"))
                visible = str(sn_res.get("final_visible") or "")
            else:
                out = sampler.sample(
                    prompt=pmi,
                    num_samples=1,
                    sampling_params=types.SamplingParams(
                        max_tokens=step_max,
                        temperature=temperature,
                        stop=stop_seqs,
                    ),
                ).result()
                seq = out.sequences[0]
                toks = list(seq.tokens)
                total_toks = len(toks)
                turns_used = 1
                if len(toks) >= step_max - 2:
                    any_trunc = True
                parsed, _ = renderer.parse_response(toks)
                thinking, visible = extract_tml_thinking_and_text(parsed)
                if detect_turn_repetition_loop(toks, thinking, visible, truncated=any_trunc):
                    any_loop = True
            vres = dispatch_unified_verifier(task, visible or "")
            passed = bool(vres.get("passed"))
            score = float(vres.get("score", 1.0 if passed else 0.0))
            reason = str(vres.get("reason") or "")
    except Exception as exc:
        reason = f"eval_error:{exc}"

    return {
        "eval_id": eid,
        "operator": op,
        "mode": mode,
        "source_file": task["_source_file"],
        "language": task.get("language"),
        "passed": passed,
        "score": round(float(score), 5),
        "built_or_loaded": bool(passed or score >= 0.20),
        "turns": turns_used,
        "tokens": total_toks,
        "truncated": any_trunc,
        "loop_detected": any_loop,
        "submitted_final": submitted_final,
        "reason": reason[:240],
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--operators", default="transpile,pseudo,interpreter,specialize")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--effort", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--no-enhance-prompts", action="store_true")
    ap.add_argument(
        "--no-state-note",
        action="store_true",
        help="Disable multi-segment <state_note> continuation on single-turn evals (enabled by default for RL parity).",
    )
    ap.add_argument("--state-note-max-segments", type=int, default=6)
    ap.add_argument("--expanded", action="store_true", help="Use expanded held-out panel (~162 core tasks) for tighter CIs.")
    ap.add_argument("--downstream-executor-checkpoint", default=None, help="Frozen neural Apply executor checkpoint for FreePseudoSpecEnv.")
    ap.add_argument("--downstream-anchor-checkpoint", default=None, help="Independent frozen neural Apply anchor checkpoint for FreePseudoSpecEnv.")
    ap.add_argument("--resume", action="store_true", help="Resume from existing results.jsonl in --output-dir, skipping completed eval_ids.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ops = [x.strip() for x in args.operators.split(",") if x.strip()]
    tasks, leak_count, overlap_stats = load_held_panel(ops, expanded=bool(args.expanded))
    if leak_count > 0:
        raise RuntimeError(f"Leakage detected: {leak_count} held-out tasks overlap Stage 5 train IDs!")
    if overlap_stats["workspace_overlaps"] > 0 or overlap_stats["message_overlaps"] > 0:
        print(
            f"[stage5-eval] WARNING: overlap audit vs Stage 5 train pools: {overlap_stats} "
            "(use `transpile_disjoint` for strictly repo-disjoint transpile evaluation)",
            flush=True,
        )

    if args.dry_run:
        opened = 0
        bridge_ok = 0
        single_ok = 0
        for t in tasks:
            if t["_mode"] == "interactive":
                with tempfile.TemporaryDirectory(prefix="s5dry_") as td:
                    env_obj = create_interactive_env(t, artifact_dir=Path(td), max_turns=args.max_turns, obs_role="tool")
                    ctx = env_obj if hasattr(env_obj, "__enter__") else contextlib.nullcontext(env_obj)
                    with ctx as env:
                        _ = env.messages
                opened += 1
            elif t["_mode"] == "bridge":
                from tinker_multilang.reactive import ReactiveSession

                bt = t.get("task") if isinstance(t.get("task"), dict) else t
                sess = ReactiveSession(bt)
                try:
                    _ = sess.messages
                finally:
                    sess.close()
                bridge_ok += 1
            else:
                if not isinstance(t.get("verifier"), dict) or not t["verifier"].get("kind"):
                    raise ValueError(f"Missing verifier on single-turn held task: {t['_eval_id']}")
                single_ok += 1
        by_op = {op: sum(1 for t in tasks if t["_operator"] == op) for op in ops}
        print(json.dumps({
            "mode": "dry_run",
            "total_tasks": len(tasks),
            "by_operator": by_op,
            "train_id_leaks": leak_count,
            "overlap_audit": overlap_stats,
            "interactive_workspaces_verified": opened,
            "bridge_sessions_verified": bridge_ok,
            "single_turn_verifiers_verified": single_ok,
        }, indent=2))
        return 0

    import tinker
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tok = get_tokenizer(args.model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(args.model), tok)
    stop_seqs = list(renderer.get_stop_sequences())
    client = tinker.ServiceClient()
    if args.checkpoint:
        sampler = client.create_sampling_client(model_path=args.checkpoint)
    else:
        sampler = client.create_sampling_client(base_model=args.model)

    neural_executor = None
    neural_anchor = None
    if args.downstream_executor_checkpoint:
        exec_client = client.create_sampling_client(model_path=args.downstream_executor_checkpoint)
        neural_executor = _make_downstream_sampler_fn(
            args.downstream_executor_checkpoint, exec_client, renderer, stop_seqs, max_ctx=args.max_ctx, effort=0.0
        )
    if args.downstream_anchor_checkpoint:
        anc_client = client.create_sampling_client(model_path=args.downstream_anchor_checkpoint)
        neural_anchor = _make_downstream_sampler_fn(
            args.downstream_anchor_checkpoint, anc_client, renderer, stop_seqs, max_ctx=args.max_ctx, effort=0.0
        )

    t_start = time.monotonic()
    results_path = args.output_dir / "results.jsonl"
    results: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str]] = set()
    if args.resume and results_path.is_file():
        with results_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    key = (str(rec.get("operator", "")), str(rec.get("eval_id", "")))
                    if key not in done_keys:
                        done_keys.add(key)
                        results.append(rec)
                except Exception:
                    continue
        print(f"[stage5-eval] --resume loaded {len(results)}/{len(tasks)} completed tasks from {results_path}", flush=True)

    pending_tasks = [t for t in tasks if (str(t["_operator"]), str(t["_eval_id"])) not in done_keys]
    stream_mode = "a" if (args.resume and results_path.is_file()) else "w"
    with results_path.open(stream_mode, encoding="utf-8") as stream_fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
            futs = [
                ex.submit(
                    _eval_one_task,
                    t,
                    sampler=sampler,
                    renderer=renderer,
                    stop_seqs=stop_seqs,
                    max_tokens=args.max_tokens,
                    max_turns=args.max_turns,
                    max_ctx=args.max_ctx,
                    effort=args.effort,
                    temperature=args.temperature,
                    enhance_prompts=not args.no_enhance_prompts,
                    artifact_root=args.output_dir,
                    neural_executor=neural_executor,
                    neural_anchor=neural_anchor,
                    allow_state_note=not args.no_state_note,
                    state_note_max_segments=args.state_note_max_segments,
                )
                for t in pending_tasks
            ]
            for f in concurrent.futures.as_completed(futs):
                res = f.result()
                results.append(res)
                stream_fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                stream_fh.flush()
                print(
                    f"[stage5-eval] {len(results):2d}/{len(tasks)} {res['operator']:11s} "
                    f"pass={int(res['passed'])} score={res['score']:.2f} turns={res['turns']} "
                    f"tok={res['tokens']} trunc={int(res['truncated'])} {res['eval_id']}",
                    flush=True,
                )

    results.sort(key=lambda r: (r["operator"], r["eval_id"]))
    with results_path.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_op_summary: dict[str, dict[str, Any]] = {}
    for op in ops:
        sub = [r for r in results if r["operator"] == op]
        n = max(1, len(sub))
        p_cnt = sum(1 for r in sub if r["passed"])
        ci_lo, ci_hi = _wilson_ci95(p_cnt, len(sub))
        by_op_summary[op] = {
            "total": len(sub),
            "passed": p_cnt,
            "pass_rate": round(p_cnt / n, 4),
            "ci95_low": ci_lo,
            "ci95_high": ci_hi,
            "mean_score": round(sum(r["score"] for r in sub) / n, 4),
            "built_or_loaded": sum(1 for r in sub if r["built_or_loaded"]),
            "mean_turns": round(sum(r["turns"] for r in sub) / n, 2),
            "trunc_rate": round(sum(1 for r in sub if r["truncated"]) / n, 4),
            "loop_rate": round(sum(1 for r in sub if r["loop_detected"]) / n, 4),
        }

    tot_n = max(1, len(results))
    tot_passed = sum(1 for r in results if r["passed"])
    tot_ci_lo, tot_ci_hi = _wilson_ci95(tot_passed, len(results))
    fail_reasons = Counter(
        (str(r.get("reason") or "unknown").split("\n")[0][:64])
        for r in results
        if not r["passed"]
    )
    summary = {
        "label": args.label,
        "model": args.model,
        "checkpoint": args.checkpoint,
        "expanded": bool(args.expanded),
        "total": len(results),
        "passed": tot_passed,
        "pass_rate": round(tot_passed / tot_n, 4),
        "ci95_low": tot_ci_lo,
        "ci95_high": tot_ci_hi,
        "mean_score": round(sum(r["score"] for r in results) / tot_n, 4),
        "built_or_loaded": sum(1 for r in results if r["built_or_loaded"]),
        "trunc_rate": round(sum(1 for r in results if r["truncated"]) / tot_n, 4),
        "loop_rate": round(sum(1 for r in results if r["loop_detected"]) / tot_n, 4),
        "fail_reasons_top10": fail_reasons.most_common(10),
        "overlap_audit": overlap_stats,
        "elapsed_seconds": round(time.monotonic() - t_start, 1),
        "by_operator": by_op_summary,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        f"# Stage 5 Held-Out Operator Benchmark — {args.label}",
        "",
        f"- **Checkpoint**: `{args.checkpoint or 'base'}`",
        f"- **Overall**: **{summary['passed']}/{summary['total']} ({summary['pass_rate']*100:.1f}%, 95% CI [{tot_ci_lo*100:.1f}%, {tot_ci_hi*100:.1f}%])** | mean score `{summary['mean_score']:.4f}` | built/loaded `{summary['built_or_loaded']}/{summary['total']}` | trunc `{summary['trunc_rate']*100:.1f}%` | loops `{summary['loop_rate']*100:.1f}%`",
        "",
        "| Operator | Pass | Pass Rate (95% CI) | Mean Score | Built/Loaded | Mean Turns | Trunc | Loops |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for op in ops:
        s = by_op_summary[op]
        md_lines.append(
            f"| `{op}` | {s['passed']}/{s['total']} | {s['pass_rate']*100:.1f}% [{s['ci95_low']*100:.1f}%, {s['ci95_high']*100:.1f}%] | {s['mean_score']:.4f} | "
            f"{s['built_or_loaded']}/{s['total']} | {s['mean_turns']:.2f} | {s['trunc_rate']*100:.1f}% | {s['loop_rate']*100:.1f}% |"
        )
    if fail_reasons:
        md_lines.append("")
        md_lines.append("### Top Failure Reasons")
        for rsn, cnt in fail_reasons.most_common(10):
            md_lines.append(f"- `{cnt}` × `{rsn}`")
    (args.output_dir / "scoreboard.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
