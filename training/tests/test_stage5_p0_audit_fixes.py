"""Regression tests for all P0 audit fixes across RL rewards, prompts, OPSD, SFT loader, envs, and causal grader."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tinker_js.causal_concurrency_grader import (
    _http_bodies_match,
    build_causal_concurrency_dag,
    events_semantically_match,
    extract_parallel_trace_from_messages,
    grade_messages_against_causal_dag,
    semantic_equal,
)
from tinker_js.likelihood_opsd_rl import _build_repo_transform_opsd_hint
from tinker_js.multimodal_stage17 import load_weighted_sft_pool
from tinker_js.prompt_standards import _detect_strategy_cues
from tinker_js.stage17b_unified_rl import DifficultyWeightedSampler
from tinker_multimodal.transform_env import TransformRepoEnv


def test_load_weighted_sft_pool_fails_loud_by_default(tmp_path: Path):
    missing = tmp_path / "does_not_exist.jsonl"
    with pytest.raises(FileNotFoundError):
        load_weighted_sft_pool([{"name": "typo", "path": str(missing)}])
    # Explicit optional=True still skips cleanly
    assert load_weighted_sft_pool([{"name": "opt", "path": str(missing), "optional": True}]) == []


def test_strategy_cues_ignore_tool_output():
    msgs = [
        {"role": "user", "content": "Translate src to dst.\nTarget contract {\"language\":\"python\"}\nRun repo.run_test before submitting."},
        {"role": "assistant", "content": '<tool_call>{"name":"repo.read","arguments":{"path":"src://huffman.wat"}}</tool_call>'},
        {"role": "tool", "content": "```wat\n(module (func (result i32) i32.const 1))\n```\nminimize weighted arithmetic huffman"},
    ]
    is_wasm, is_opt, is_tr, is_ir = _detect_strategy_cues(msgs)
    assert is_wasm is False
    assert is_opt is False
    assert is_tr is True


def test_failure_opsd_excludes_private_cases():
    row = {
        "id": "no-oracle-task",
        "verifier": {
            "kind": "repo_transform_cli",
            "target_contract": {"language": "python", "entry": "main.py"},
            "public_cases": [{"arguments": ["pub_in"], "expected_json": "PUB_EXPECTED"}],
            "private_cases": [{"arguments": ["secret_in"], "expected_json": "SECRET_PRIVATE_OUTPUT"}],
        },
    }
    hint = _build_repo_transform_opsd_hint(row, row["verifier"])
    assert "PUB_EXPECTED" in hint
    assert "SECRET_PRIVATE_OUTPUT" not in hint
    assert "secret_in" not in hint


def test_transform_progress_score_does_not_reward_public_hardcoding():
    # Case 0 mismatch -> 0.10 (not 0.20)
    assert TransformRepoEnv._grade_progress_score(
        {"passed": False, "reason": "semantic_mismatch", "case_index": 0},
        total_cases=6,
        applied_valid_edit=True,
        public_count=2,
    ) == 0.10
    # Passing only the 2 public cases and failing private case 0 (case_index=2) -> STILL 0.10!
    assert TransformRepoEnv._grade_progress_score(
        {"passed": False, "reason": "semantic_mismatch", "case_index": 2},
        total_cases=6,
        applied_valid_edit=True,
        public_count=2,
    ) == 0.10
    # Passing 2 of 4 private cases (case_index=4) -> 0.10 + 0.60 * 0.5 = 0.40
    assert TransformRepoEnv._grade_progress_score(
        {"passed": False, "reason": "semantic_mismatch", "case_index": 4},
        total_cases=6,
        applied_valid_edit=True,
        public_count=2,
    ) == 0.40


def test_difficulty_sampler_zero_pass_decay_has_floor():
    ds = DifficultyWeightedSampler()
    ds.task_stats["hard_task"] = {"ema_pass": 0.0, "ema_var": 0.2, "n": 100.0}
    w = ds.task_weight("hard_task", "default")
    assert w >= 0.14


def test_causal_concurrency_grader_four_fixes():
    # 1. 1 == 1.0 (JSON numeric equivalence), still distinct from True
    assert semantic_equal(1, 1.0) is True
    assert semantic_equal(1, True) is False

    # 2. Dict vs JSON string HTTP body equivalence
    assert _http_bodies_match({"a": 1, "b": [2, 3]}, '{"b":[2,3],"a":1.0}') is True
    assert _http_bodies_match('{"x": 42}', {"x": 42}) is True

    # 3. Missing actor on candidate fails when expected requires actor
    dag = build_causal_concurrency_dag([
        {"id": "e1", "operation": "kv.set", "arguments": ["k", 1], "actor": "workerA"},
    ])
    ev = dag.events["e1"]
    assert events_semantically_match({"operation": "kv.set", "arguments": ["k", 1]}, ev) is False
    assert events_semantically_match({"operation": "kv.set", "arguments": ["k", 1], "actor": "workerA"}, ev) is True

    # 4. Exploratory read tool calls + malformed tool call JSON do not crash or fail trace
    msgs = [
        {"role": "assistant", "content": '<tool_call>{malformed json</tool_call>\n<tool_call>{"name":"code.load","arguments":{"file":"a.js"}}</tool_call>'},
        {"role": "tool", "content": '{"ok": true}'},
        {"role": "assistant", "content": '<tool_call>{"name":"kv.set","arguments":["k", 1.0]}</tool_call>'},
        {"role": "tool", "content": '{"status":"fulfilled","result":true}'},
    ]
    dag_no_actor = build_causal_concurrency_dag([
        {"id": "e1", "operation": "kv.set", "arguments": ["k", 1]},
    ])
    turns = extract_parallel_trace_from_messages(msgs)
    assert len(turns) == 2  # malformed ignored, code.load + kv.set extracted
    res = grade_messages_against_causal_dag(dag_no_actor, msgs)
    assert res.passed, res.violations
