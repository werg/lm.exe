"""Targeted unit tests for Stage 29 deep audit fixes across PSB/Engine-1, Bridge SQL/FS, RL/StateNote, Gate, and Wave 28/29 Builder."""
from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.stage17b_unified_rl import DifficultyWeightedSampler
from tinker_multilang.causal_dag import effects_semantically_match
from tinker_multilang.reactive import ReactiveHost, ReactiveSession, verified_messages
from tinker_multimodal.free_pseudo_spec_env import (
    FreePseudoSpecEnv,
    audit_free_pseudo_artifact,
    compute_source_fingerprints,
)


def _load_tool(name: str, rel_path: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. FreePseudoSpecEnv.reset() persists guidance to env.messages + _initial_messages
#    and LargeRepoExecLoopEnv._required_write_targets() excludes pre-staged copies
# ---------------------------------------------------------------------------


def test_free_pseudo_reset_persists_messages_and_skips_prestaged_license(tmp_path: Path) -> None:
    row = {
        "id": "unit-psb-17a-reset",
        "frontier_s2_mode": "codebase_to_free_pseudo",
        "prompt": "Distill src:// into dst://spec.pseudo and dst://roundtrip.py.",
        "verifier": {
            "kind": "repo_transform_cli",
            "frontier_s2_mode": "codebase_to_free_pseudo",
            "workspace_files": {
                "lib.py": "def run_case(x):\n    return {'v': x + 1}\n",
                "LICENSE": "MIT License\n",
            },
            "target_starter_files": {"verifier_driver.py": "print('{}')\n"},
            "target_edit_files": ["LICENSE", "roundtrip.py", "spec.pseudo"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "verifier_driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["cli"]},
            },
            "public_cases": [
                {
                    "argv": [],
                    "stdin": "",
                    "expected": {"exit": 0, "stdout": base64.b64encode(b"{}\n").decode(), "stderr": ""},
                }
            ],
            "private_cases": [
                {
                    "argv": [],
                    "stdin": "",
                    "expected": {"exit": 0, "stdout": base64.b64encode(b"{}\n").decode(), "stderr": ""},
                }
            ],
            "neural_apply_cases": [
                {
                    "fixture": {"world": [], "calls": [{"export": "run_case", "args": [{"x": 1}]}]},
                    "observable": {"calls": [{"return": {"v": 2}}], "world": [], "root_mode": 448},
                }
            ],
        },
    }
    with FreePseudoSpecEnv(row, artifact_dir=tmp_path / "art", repo_store=tmp_path / "store", max_turns=8) as env:
        # 1) env.messages and _initial_messages BOTH have the Execution Budget Guidance & export clause
        prompt = env.messages[-1]["content"]
        init_prompt = env._initial_messages[-1]["content"]
        assert "[Execution Budget Guidance]" in prompt
        assert "PROCEDURE run_case" in prompt
        assert "NO `<tool_call>`" in prompt
        assert "call `submit`" not in prompt
        assert prompt == init_prompt

        # 2) _required_write_targets skips pre-staged LICENSE -> primary target is roundtrip.py, not LICENSE
        assert env._required_write_targets() == ["roundtrip.py", "spec.pseudo"]
        assert 'path="dst://roundtrip.py"' in prompt
        assert 'path="dst://LICENSE"' not in prompt


def test_audit_free_pseudo_accepts_colon_and_markdown_procedure_headers() -> None:
    fp = compute_source_fingerprints({"src/a.c": "int foo(int x) {\n    return x + 1;\n}\n" * 12})
    pseudo_colon = (
        "MODULE: sv_slice\n"
        "CONTRACT:\n"
        "- Input: {text: string, delim: string}.\n"
        "- Output: {tokens: list[string]}.\n"
        "## PROCEDURE: chop_by_delim(text, delim)\n"
        "  SET out = [].\n"
        "  WHILE text is nonempty:\n"
        "    IF delim found in text: SPLIT and APPEND left.\n"
        "    ELSE: APPEND remainder and RETURN out.\n"
        "EDGE_CASES:\n"
        "- Empty input returns empty list.\n"
    )
    res = audit_free_pseudo_artifact(pseudo_colon, fp, require_edge_cases=True)
    assert res["passed"] is True, res
    assert res["procedures_found"] == 1


# ---------------------------------------------------------------------------
# 2. causal_dag.py SQL formatting/JSON-param/inline matching & ReactiveHost fs.writeText data->content
# ---------------------------------------------------------------------------


def test_causal_dag_sql_semantic_matching_and_strict_rejections() -> None:
    gold = {
        "operation": "db.exec",
        "arguments": [
            {
                "sql": "INSERT INTO settings(k, v_json) VALUES (?, ?)",
                "params": ["server", '{"enabled": true, "port": 8080}'],
            }
        ],
    }
    # Equivalent syntactic variants MUST match
    assert effects_semantically_match(
        {
            "operation": "db.exec",
            "arguments": [
                {
                    "sql": "insert into settings (k, v_json) values (?, ?);",
                    "params": ["server", '{"port":8080,"enabled":true}'],
                }
            ],
        },
        gold,
    )
    assert effects_semantically_match(
        {
            "operation": "db.exec",
            "arguments": [
                {
                    "sql": "INSERT INTO settings(k, v_json) VALUES ('server', '{\"port\":8080,\"enabled\":true}')",
                }
            ],
        },
        gold,
    )

    # Semantically wrong SQL/values MUST strictly fail
    assert not effects_semantically_match(
        {
            "operation": "db.exec",
            "arguments": [
                {
                    "sql": "INSERT INTO settings(k, v_json) VALUES (?, ?)",
                    "params": ["server", '{"enabled": false, "port": 8080}'],
                }
            ],
        },
        gold,
    )
    assert not effects_semantically_match(
        {
            "operation": "db.exec",
            "arguments": [
                {
                    "sql": "INSERT INTO other_table(k, v_json) VALUES (?, ?)",
                    "params": ["server", '{"enabled": true, "port": 8080}'],
                }
            ],
        },
        gold,
    )
    # String literal case sensitivity MUST be preserved!
    assert not effects_semantically_match(
        {
            "operation": "db.exec",
            "arguments": [
                {
                    "sql": "INSERT INTO settings(k, v_json) VALUES ('SERVER', '{\"enabled\":true,\"port\":8080}')",
                }
            ],
        },
        gold,
    )


def test_reactive_host_fs_write_text_normalizes_data_key_consistently() -> None:
    init_world = {"fs": {"in.json": '{"a": 1}'}}
    host = ReactiveHost(init_world)
    try:
        host.call("fs.writeText", {"path": "out.json", "data": '{"ok": true}'})
        snap = host.snapshot()
    finally:
        host.close()

    assert base64.b64decode(snap["fs"]["out.json"]).decode("utf-8") == '{"ok": true}'

    task = {
        "id": "unit-reactive-write-data",
        "language": "lm.pseudo/free",
        "worldMode": "reactive",
        "prompt": "Read in.json and write out.json.",
        "visibleWorld": {"files": ["in.json"]},
        "files": {"spec.pseudo": "MODULE: demo\n"},
        "declaredTools": ["code.load", "fs.readText", "fs.writeText"],
        "initialWorld": init_world,
        "expectedEffects": [
            {"operation": "fs.readText", "arguments": [{"path": "in.json"}], "result": {"content": '{"a": 1}'}},
            {"operation": "fs.writeText", "arguments": [{"path": "out.json", "data": '{"ok": true}'}], "result": {"ok": True}},
        ],
        "expectedFinalWorld": snap,
        "expectedReturn": {"ok": True},
    }
    msgs = verified_messages(task, "spec.pseudo")
    assert msgs[-1]["role"] == "assistant"


# ---------------------------------------------------------------------------
# 3. RL Algorithm: state_note delta_norm scaling & DifficultyWeightedSampler.row_task_key
# ---------------------------------------------------------------------------


def test_difficulty_sampler_row_task_key_supports_task_id() -> None:
    r1 = {"task_id": "only_task_id_1", "prompt": "a"}
    r2 = {"task_id": "only_task_id_1", "prompt": "a"}
    assert DifficultyWeightedSampler.row_task_key(r1) == "only_task_id_1"
    assert DifficultyWeightedSampler.row_task_key(r1) == DifficultyWeightedSampler.row_task_key(r2)
    assert DifficultyWeightedSampler.row_task_key({"id": "id_1", "task_id": "tid_1"}) == "id_1"


def test_state_note_opsd_group_applies_delta_norm_scaling(monkeypatch: pytest.MonkeyPatch) -> None:
    import tinker_js.state_note as sn_mod
    import tinker_js.likelihood_opsd_rl as ll_mod
    import tinker_js.stage17b_unified_rl as rl_mod
    from tinker import types

    captured_calls: list[dict[str, Any]] = []

    def _fake_build_datum(
        prompt_mi,
        gen_tokens,
        gen_logprobs,
        advantage,
        *,
        max_ctx=65536,
        normalize_by_length=True,
        length_norm_power=0.5,
        token_advantage_deltas=None,
        delta_norm=None,
    ):
        captured_calls.append({
            "n_gen": len(gen_tokens),
            "advantage": advantage,
            "length_norm_power": length_norm_power,
            "delta_norm": delta_norm,
            "has_deltas": token_advantage_deltas is not None,
        })
        return SimpleNamespace(dummy=True)

    monkeypatch.setattr(rl_mod, "build_multimodal_rl_datum", _fake_build_datum)
    monkeypatch.setattr(
        ll_mod,
        "extract_turn_targets_from_row",
        lambda *_a, **_k: [
            {
                "turn_index": 0,
                "message_index": 1,
                "is_tool_call": False,
                "is_state_note": False,
                "operation": "complete",
                "target_action_tokens": [101, 102, 103, 104],
            }
        ],
    )
    monkeypatch.setattr(ll_mod, "build_privileged_hint_text", lambda *_a, **_k: "<hint>ref</hint>")

    class FakeRenderer:
        def build_generation_prompt(self, msgs, effort=0.5):
            return types.ModelInput(chunks=[types.EncodedTextChunk(tokens=[1, 2, 3, 4])])

        def get_stop_sequences(self):
            return []

        def parse_response(self, toks):
            if toks[0] == 10:
                return {"role": "assistant", "content": "<state_note>\nphase=1, x=42, next=emit\n</state_note>"}, True
            return {"role": "assistant", "content": "<state_note>\nphase=1, x=99, next=emit\n</state_note>"}, True

    class FakeSampler:
        def sample(self, prompt, num_samples, sampling_params):
            s1 = SimpleNamespace(tokens=[10] * 20, logprobs=[-0.5] * 20)
            s2 = SimpleNamespace(tokens=[20] * 20, logprobs=[-0.5] * 20)
            return SimpleNamespace(result=lambda: SimpleNamespace(sequences=[s1, s2]))

        def compute_logprobs(self, full_mi, prompt_logprobs_last_n=None):
            n = int(full_mi.length)
            return SimpleNamespace(result=lambda: [-0.2] * n)

    row = {
        "id": "sn-delta-norm-test",
        "messages": [
            {"role": "user", "content": "Solve problem."},
            {"role": "assistant", "content": '{"ans": 42}'},
        ],
    }
    res = sn_mod.run_state_note_opsd_group(
        FakeSampler(),
        FakeSampler(),
        FakeRenderer(),
        row,
        (1, 2, 3),
        group_size=2,
        length_norm_power=1.0,
        delta_norm=512.0,
        opsd_coef=0.25,
        train_continuation=False,
    )
    assert res["skipped"] is False
    assert captured_calls
    assert all(c["delta_norm"] == 512.0 for c in captured_calls)
    assert any(c["has_deltas"] for c in captured_calls)


# ---------------------------------------------------------------------------
# 4. External Promotion Gate tradeoff CLI/thresholds/markdown & Wave 28/29 Builder CLI
# ---------------------------------------------------------------------------


def test_external_promotion_gate_tradeoff_markdown_and_thresholds(tmp_path: Path) -> None:
    gate = _load_tool("eval_gate_s29", "tools/eval-external-promotion-gate.py")

    def _mk(root: Path, *, ckpt: str, br_direct: int, mf_loop: int, psb_pass: int) -> dict[str, Any]:
        root.mkdir(parents=True, exist_ok=True)
        c_p = root / "canary.json"
        e_p = root / "ext.json"
        m_p = root / "mf.json"
        b_p = root / "br.json"
        a_p = root / "al.json"
        p_p = root / "psb.json"
        c_p.write_text(json.dumps({
            "label": root.name, "checkpoint": ckpt, "phase": "rl", "passed": True,
            "metrics": {
                "polyglot_passed": 10, "polyglot_total": 16,
                "base_retention_passed": 22, "base_retention_total": 24,
                "wave31_passed": 8, "wave31_total": 12,
                "alien_oss_passed": 18, "alien_oss_total": 50,
                "num_subtracks_beat_zero": 14, "num_subtracks_total": 21,
                "stage6_canary_passed": 6, "stage6_canary_total": 12,
                "stage7_8a_canary_passed": 5, "stage7_8a_canary_total": 12,
                "cot_health": {"total_tasks": 36, "telemetry_tasks": 36, "empty_think_pct": 0.0, "cap_trunc_pct": 0.05, "loop_rep_pct": 0.05},
            },
        }), encoding="utf-8")
        suites = {
            "cruxeval_o": {"evaluated": 100, "passed": 94},
            "cruxeval_i": {"evaluated": 100, "passed": 94},
            "lcb_exec": {"evaluated": 50, "passed": 46},
            "humaneval_plus": {"evaluated": 50, "passed": 44},
            "mbpp_plus": {"evaluated": 50, "passed": 42},
            "math500": {"evaluated": 50, "passed": 49},
            "mmlu_pro": {"evaluated": 50, "passed": 40},
        }
        e_p.write_text(json.dumps({"label": root.name, "checkpoint": ckpt, "suites": suites}), encoding="utf-8")
        m_p.write_text(json.dumps({
            "label": root.name, "checkpoint": ckpt,
            "modes": {
                "direct_1shot": {"total": 58, "solved": 24},
                "formal_loop": {"total": 58, "solved": mf_loop},
                "blind_pass_k": {"total": 58, "solved": 30},
            },
        }), encoding="utf-8")
        b_p.write_text(json.dumps({
            "label": root.name, "checkpoint": ckpt,
            "modes": {
                "direct_exec": {"overall": {"count": 40, "passed": br_direct}},
                "exec_and_patch": {"overall": {"count": 40, "passed": 21, "joint_passed": 15}},
            },
        }), encoding="utf-8")
        a_p.write_text(json.dumps({"label": root.name, "checkpoint": ckpt, "overall": {"count": 50, "passed": 18}}), encoding="utf-8")
        p_p.write_text(json.dumps({"label": root.name, "checkpoint": ckpt, "total": 36, "passed": psb_pass}), encoding="utf-8")
        return gate.load_benchmark_bundle(
            label=root.name, canary_path=c_p, external450_path=e_p, minif2f_path=m_p, bugres_path=b_p, alien_path=a_p, psb_path=p_p,
        )

    champ = _mk(tmp_path / "champ", ckpt="tinker://champ", br_direct=20, mf_loop=26, psb_pass=12)
    # Candidate gains strongly on miniF2F (+10 solved = +17.24 pp) and PSB (+6 = +16.67 pp), slight -5.0 pp undulation on BugRes direct
    cand = _mk(tmp_path / "cand", ckpt="tinker://cand", br_direct=18, mf_loop=36, psb_pass=18)
    res = gate.evaluate_external_promotion_gate(cand, champ)
    assert res["verdict"] == "PROMOTE"
    assert res["thresholds"]["tradeoff_min_net_gain_pp"] == 1.5
    assert res["thresholds"]["tradeoff_max_drop_pp"] == 6.0
    assert res["summary"]["significant_advance_tier"] is True

    md = gate.render_markdown_report(res)
    assert "(5-family equal weight)" in md
    assert "(9-metric mean:" in md
    assert "**TRADEOFF**" in md


def test_wave28_builder_wave29_cli_flags_dry_run(tmp_path: Path) -> None:
    b28 = _load_tool("build_w28_s29", "tools/build_wave28_real_oss_pool.py")
    args = b28.parse_args([
        "--part", "mathlib4",
        "--dry-run",
        "--wave-tag", "w29",
        "--lean-workbook-offset", "600",
        "--lean-workbook-max-pages", "10",
        "--extra-mathlib4",
        "--output-dir", str(tmp_path / "w29"),
    ])
    assert args.wave_tag == "w29"
    assert args.lean_workbook_offset == 600
    assert args.lean_workbook_max_pages == 10
    assert args.extra_mathlib4 is True

    ctx = b28.ExclusionContext(ledger_path=tmp_path / "empty_ledger.json")
    plan = b28.build_part_mathlib4(
        ctx,
        out_dir=args.output_dir,
        work_root=tmp_path / "work",
        limit=20,
        dry_run=True,
        sources=["mathlib4", "lean-workbook"],
        local_lean_jsonl=None,
        lean_timeout_s=25.0,
        wave_tag=args.wave_tag,
        lean_workbook_offset=args.lean_workbook_offset,
        lean_workbook_max_pages=args.lean_workbook_max_pages,
        extra_mathlib4=args.extra_mathlib4,
    )
    assert plan["status"] == "DRY_RUN_OK"
    assert plan["wave_tag"] == "w29"
    assert plan["lean_workbook_offset"] == 600
    assert len(plan["mathlib4_sparse_paths"]) == len(b28.MATHLIB4_SPARSE_PATHS) + len(b28.MATHLIB4_EXTRA_SPARSE_PATHS)
    assert any("w29a_mathlib4_vloop.jsonl" in p for p in plan["outputs"])
