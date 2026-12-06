"""Unit & integration tests for Frontier S1/S2/S3/S5 routing in `multi_env`."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tinker_multimodal.free_pseudo_spec_env import FreePseudoSpecEnv
from tinker_multimodal.frontier_s1_env import FrontierS1Env
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env
from tinker_multimodal.no_crutch_env import NoCrutchTransformEnv
from tinker_multimodal.rtl_loop import RtlLoopEnv
from tinker_multimodal.streaming_scratch_env import StreamingScratchEnv
from tinker_multimodal.transform_env import TransformRepoEnv


def _minimal_transform_row(**verifier_extra):
    return {
        "id": "unit_route_test",
        "prompt": "Transform src to dst.",
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": {"main.py": "print(1)\n"},
            "target_contract": {
                "language": "python",
                "entry": "main.py",
                "run_interface": {"kind": "cli", "argv": ["python3", "main.py"]},
            },
            "public_cases": [{"stdin": "", "expected": {"exit": 0, "stdout": "MQo=", "stderr": ""}}],
            "private_cases": [{"stdin": "", "expected": {"exit": 0, "stdout": "MQo=", "stderr": ""}}],
            **verifier_extra,
        },
    }


def test_routing_dispatch_by_verifier_metadata(tmp_path):
    r_base = _minimal_transform_row()
    assert classify_interactive_env(r_base) == "large_repo_loop"
    env_base = create_interactive_env(r_base, repo_store=tmp_path / "store")
    assert type(env_base) is TransformRepoEnv

    r_s1 = _minimal_transform_row(frontier_s1={"mode": "compositional_speedup"})
    assert type(create_interactive_env(r_s1, repo_store=tmp_path / "store")) is FrontierS1Env

    r_s2 = _minimal_transform_row(frontier_s2_mode="pseudo_to_native_compile")
    assert type(create_interactive_env(r_s2, repo_store=tmp_path / "store")) is FreePseudoSpecEnv

    r_s5 = _minimal_transform_row(streaming_config={"max_slice_bytes": 4096})
    assert type(create_interactive_env(r_s5, repo_store=tmp_path / "store")) is StreamingScratchEnv


def test_real_frontier_datasets_route_and_reset(tmp_path):
    store = tmp_path / "store"
    checks = [
        ("runs/frontier-s1-compositional-futamura/train.jsonl", FrontierS1Env),
        ("runs/frontier-s2-executable-pseudocode/train_interactive.jsonl", FreePseudoSpecEnv),
        ("runs/frontier-s5-stretch-streaming/train.jsonl", None),
        ("runs/frontier-s3-unified-revival/train.jsonl", None),
    ]
    for rel, expected_cls in checks:
        p = Path(rel)
        if not p.is_file():
            pytest.skip(f"dataset absent: {rel}")
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert rows
        if expected_cls is not None:
            env = create_interactive_env(rows[0], repo_store=store)
            assert isinstance(env, expected_cls)
            try:
                obs = env.reset()
                assert obs
            finally:
                env.close()
        elif "frontier-s5" in rel:
            seen = set()
            for r in rows:
                env = create_interactive_env(r, repo_store=store)
                seen.add(type(env))
                if len(seen) <= 2:
                    try:
                        obs = env.reset()
                        assert obs
                    finally:
                        env.close()
                else:
                    env.close()
            assert StreamingScratchEnv in seen
            assert TransformRepoEnv in seen
        elif "frontier-s3" in rel:
            seen = set()
            for r in rows:
                env = create_interactive_env(r, repo_store=store)
                seen.add(type(env))
                if hasattr(env, "close"):
                    env.close()
            assert TransformRepoEnv in seen
            assert RtlLoopEnv in seen
    p_real = Path("runs/frontier-realism-v1/dev.jsonl")
    if p_real.is_file():
        r_rows = [json.loads(line) for line in p_real.read_text(encoding="utf-8").splitlines() if line.strip()]
        seen_r = set()
        for r in r_rows:
            if classify_interactive_env(r) is None:
                continue
            env = create_interactive_env(r, repo_store=store)
            seen_r.add(type(env))
            env.close()
        assert NoCrutchTransformEnv in seen_r
        assert StreamingScratchEnv in seen_r
