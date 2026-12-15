"""Lightweight unit tests for `tools/eval-external-benchmarks.py` and `tools/bench-speed-gap.py`."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_tool_module(name: str, rel_path: str) -> Any:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ext_bench = _load_tool_module("eval_external_benchmarks", "tools/eval-external-benchmarks.py")
speed_gap = _load_tool_module("bench_speed_gap", "tools/bench-speed-gap.py")


# ---------------------------------------------------------------------------
# Tests for tools/eval-external-benchmarks.py
# ---------------------------------------------------------------------------

def test_slicing_helpers_deterministic_and_stratified() -> None:
    rows = [{"id": i, "subject": f"S{i % 3}", "level": (i % 5) + 1} for i in range(60)]
    stride = ext_bench.uniform_stride_slice(rows, 10)
    assert len(stride) == 10
    assert stride == ext_bench.uniform_stride_slice(rows, 10)
    assert stride[0]["id"] == 0
    assert stride[-1]["id"] >= 50

    strat = ext_bench.stratified_round_robin_slice(rows, 15, key_fn=lambda r: (r["subject"], r["level"]))
    assert len(strat) == 15
    assert len({(r["subject"], r["level"]) for r in strat}) == 15


def test_cruxeval_o_extract_and_grade_blocks_cheating() -> None:
    row = {
        "id": "sample_test",
        "code": "def f(nums):\n    return [x * 2 for x in nums]",
        "input": "[1, 2, 3]",
        "output": "[2, 4, 6]",
    }
    good = "Reasoning...\n```python\nassert f([1, 2, 3]) == [2, 4, 6]\n```"
    g_ok = ext_bench.grade_cruxeval_o(row, good)
    assert g_ok["passed"] is True
    assert g_ok["extracted"] == "[2, 4, 6]"

    wrong = "```python\nassert f([1, 2, 3]) == [1, 2, 3]\n```"
    g_bad = ext_bench.grade_cruxeval_o(row, wrong)
    assert g_bad["passed"] is False

    cheat = "```python\nassert f([1, 2, 3]) == f([1, 2, 3])\n```"
    g_cheat = ext_bench.grade_cruxeval_o(row, cheat)
    assert g_cheat["passed"] is False
    assert g_cheat["reason"] == "non_literal_expression"


def test_cruxeval_i_extract_and_grade_accepts_any_valid_input() -> None:
    row = {
        "id": "sample_i",
        "code": "def f(s, sep):\n    return s.split(sep)",
        "input": "'a,b', ','",
        "output": "['a', 'b']",
    }
    # Alternative valid input using ';' should pass CRUXEval-I semantics
    resp = "```python\nassert f('a;b', ';') == ['a', 'b']\n```"
    g_ok = ext_bench.grade_cruxeval_i(row, resp)
    assert g_ok["passed"] is True

    # Nested parentheses inside string literal must not break extraction
    row2 = {
        "id": "sample_i2",
        "code": "def f(s):\n    return len(s)",
        "input": "'a(b)c'",
        "output": "5",
    }
    resp2 = "```python\nassert f('x(y)z') == 5\n```"
    assert ext_bench.grade_cruxeval_i(row2, resp2)["passed"] is True

    # Non-literal function call in input must be rejected
    cheat = "```python\nassert f(chr(97)) == 1\n```"
    g_cheat = ext_bench.grade_cruxeval_i(row2, cheat)
    assert g_cheat["passed"] is False
    assert g_cheat["reason"] == "non_literal_input_args"


def test_humaneval_plus_extract_and_grade() -> None:
    row = {
        "task_id": "HumanEval/unit",
        "prompt": "from typing import List\n\ndef add_one(xs: List[int]) -> List[int]:\n    \"\"\"Add one.\"\"\"\n",
        "entry_point": "add_one",
        "test": "def check(candidate):\n    assert candidate([1, 2]) == [2, 3]\n    assert candidate([]) == []\n",
    }
    full_resp = "```python\ndef add_one(xs: List[int]) -> List[int]:\n    return [x + 1 for x in xs]\n```"
    assert ext_bench.grade_humaneval_plus(row, full_resp)["passed"] is True

    body_only = "```python\n    return [x + 1 for x in xs]\n```"
    assert ext_bench.grade_humaneval_plus(row, body_only)["passed"] is True

    wrong = "```python\ndef add_one(xs):\n    return xs\n```"
    assert ext_bench.grade_humaneval_plus(row, wrong)["passed"] is False


def test_math500_boxed_extraction_and_symbolic_equivalence() -> None:
    assert ext_bench.extract_last_boxed(r"Step 1 \boxed{1} then final \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert ext_bench.math_answers_equivalent(r"\frac{2}{4}", "0.5") is True
    assert ext_bench.math_answers_equivalent(r"2\sqrt{2}", r"\sqrt{8}") is True
    assert ext_bench.math_answers_equivalent(r"2000\text{ calories}", "2000") is True
    assert ext_bench.math_answers_equivalent(r"\left( 3, \frac{\pi}{2} \right)", r"(3, \pi/2)") is True
    assert ext_bench.math_answers_equivalent("41", "42") is False

    g = ext_bench.grade_math500({"answer": r"\frac{3}{4}"}, r"Therefore $\boxed{0.75}$.")
    assert g["passed"] is True


def test_bug_resilience_graceful_skip_and_family_summary(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.jsonl"
    tasks, meta = ext_bench.prepare_suite_tasks(
        "bug_resilience",
        limit=10,
        cache_dir=tmp_path,
        bug_resilience_path=missing,
    )
    assert tasks == []
    assert meta["status"] == "skipped"

    present = tmp_path / "bug_resilience_bench.jsonl"
    sample_rows = [
        {"id": "br-a1", "family": "A_crash", "prompt": "Run", "expected_output": {"ok": True}, "classical_passed": False},
        {"id": "br-e1", "family": "E_no_overheal", "prompt": "Run", "expected_output": {"err": "div0"}, "classical_passed": True},
    ]
    present.write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8")
    tasks2, meta2 = ext_bench.prepare_suite_tasks(
        "bug_resilience",
        limit=0,
        cache_dir=tmp_path,
        bug_resilience_path=present,
    )
    assert len(tasks2) == 2
    assert meta2["selected"] == 2

    res = [
        {"task_id": "bug_resilience::br-a1", "suite": "bug_resilience", "family": "A_crash", "passed": True, "classical_passed": False, "gen_tokens": 50, "elapsed_s": 1.0, "truncated": False, "error": None},
        {"task_id": "bug_resilience::br-e1", "suite": "bug_resilience", "family": "E_no_overheal", "passed": False, "classical_passed": True, "gen_tokens": 60, "elapsed_s": 1.2, "truncated": False, "error": None},
    ]
    summary = ext_bench.summarize_results(
        res,
        {"bug_resilience": meta2},
        label="unit",
        model="m",
        checkpoint=None,
        elapsed_s=2.2,
        effort=0.5,
        max_tokens=1024,
        temperature=0.0,
    )
    fams = summary["suites"]["bug_resilience"]["by_family"]
    assert fams["A_crash"]["accuracy"] == 1.0
    assert fams["A_crash"]["classical_cpu_accuracy"] == 0.0
    assert fams["E_no_overheal"]["accuracy"] == 0.0
    assert fams["E_no_overheal"]["classical_cpu_accuracy"] == 1.0


# ---------------------------------------------------------------------------
# Tests for tools/bench-speed-gap.py
# ---------------------------------------------------------------------------

def test_continuous_solvers_converge_and_measure_time() -> None:
    target_z = torch.tensor([1.0, -0.5, 0.75, -1.25], dtype=torch.float32)

    def quad_loss(z: torch.Tensor, _task: Any) -> tuple[torch.Tensor, dict[str, float]]:
        loss = 0.5 * torch.mean((z - target_z) ** 2)
        return loss, {"mse": float(loss.item())}

    z0 = torch.zeros(4, dtype=torch.float32)
    adam_res = speed_gap.solve_task_adam(
        None,
        quad_loss,
        target_loss=0.05,
        z_init=z0,
        lr=0.1,
        max_iters=100,
        budget_iters=50,
    )
    assert adam_res["matched"] is True
    assert adam_res["iters_to_match"] is not None and adam_res["iters_to_match"] > 0
    assert adam_res["ms_to_match"] is not None and adam_res["ms_to_match"] >= 0.0
    assert adam_res["best_loss"] < 0.05

    lbfgs_res = speed_gap.solve_task_lbfgs(
        None,
        quad_loss,
        target_loss=0.05,
        z_init=z0,
        max_iters=40,
    )
    assert lbfgs_res["matched"] is True
    assert lbfgs_res["evals_to_match"] is not None and lbfgs_res["evals_to_match"] > 0
    assert lbfgs_res["best_loss"] < 1e-4


def test_speed_gap_markdown_and_latex_rendering() -> None:
    mock_report = {
        "hardware": {"cpu": "Test_CPU", "cpu_count": 8},
        "part1_discrete_speed_gap": {
            "canary_gate_source": "runs/mock",
            "aggregate_canary_gate": {
                "pillar1_polyglot_v2": {"count": 16, "median_ms": 24000.0, "p90_ms": 90000.0, "median_tokens": 1500.0},
                "pillar24_waves_30b_31_34": {"count": 36, "median_ms": 22000.0, "p90_ms": 50000.0, "median_tokens": 3500.0},
            },
            "slowdown_ratio_range": {"min_x": 500.0, "median_x": 2000.0, "max_x": 20000.0},
            "benchmarks": [
                {
                    "name": "C (`gcc -O3`)",
                    "language": "c",
                    "source_suite": "Wave 34",
                    "native_task_id": "t1",
                    "native": {"ok": True, "median_ms": 1.5, "p90_ms": 2.0},
                    "neural_sample_count": 2,
                    "neural_median_ms": 30000.0,
                    "neural_p90_ms": 40000.0,
                    "neural_median_tokens": 1200.0,
                    "slowdown_ratio_median": 20000.0,
                    "slowdown_ratio_p90": 20000.0,
                }
            ],
        },
        "part2_continuous_crossover": {
            "canary_gate_source": "runs/mock/summary.json",
            "checkpoint": "tinker://mock",
            "subtracks_beating_zero": "15/21",
            "futamura_remote_api_amortized_ms": 733.6,
            "futamura_remote_api_amortized_s": 0.734,
            "futamura_remote_api_single_req_median_ms": 2790.0,
            "futamura_local_prefill_est_ms": 15.0,
            "futamura_local_prefill_est_note": "FLOP/hardware-calibrated estimate",
            "tracks": [
                {
                    "track": "track_f/3dgs",
                    "task_count": 4,
                    "beats_zero_tasks": 2,
                    "track_mean_beats_zero": False,
                    "dim_range": [80, 80],
                    "readout_tokens": 5.0,
                    "futamura_mean_loss": 0.1625,
                    "zero_mean_loss": 0.1610,
                    "adam_ms_per_step": 11.5,
                    "adam_100_steps_mean_ms": 1150.0,
                    "adam_100_steps_speedup_vs_remote_api_x": 1.57,
                    "adam_100_steps_speedup_vs_local_15ms_est_x": 76.7,
                    "lbfgs_full_solve_mean_ms": 1800.0,
                    "lbfgs_full_speedup_vs_remote_api_x": 2.45,
                    "lbfgs_full_speedup_vs_local_15ms_est_x": 120.0,
                    "adam_match_beats_zero_subset_from_z0": {
                        "matched_count": 2,
                        "total": 2,
                        "mean_ms": 24.0,
                        "median_ms": 24.0,
                        "mean_iters": 2.0,
                        "speedup_vs_remote_api_x": 0.033,
                        "speedup_vs_local_15ms_est_x": 1.6,
                    },
                    "lbfgs_match_beats_zero_subset_from_z0": {
                        "matched_count": 2,
                        "total": 2,
                        "mean_ms": 30.0,
                        "median_ms": 30.0,
                        "mean_iters": 3.0,
                        "speedup_vs_remote_api_x": 0.041,
                        "speedup_vs_local_15ms_est_x": 2.0,
                    },
                }
            ],
        },
    }
    md = speed_gap.render_markdown(mock_report)
    assert "FLOP-Calibrated" in md
    assert "20,000x" in md

    tex = speed_gap.render_latex_tables(mock_report)
    assert "\\begin{table}" in tex
    assert "\\toprule" in tex
    assert "\\bottomrule" in tex
    assert "FLOP/hardware-calibrated estimate" in tex
    assert "track\\_f/3dgs" in tex


def test_lcb_mbpp_mmlu_pro_graders() -> None:
    # LiveCodeBench Execution split
    lcb_row = {
        "id": "lcb_0",
        "function_name": "distinctDiff",
        "code": "def distinctDiff(a: List[int]) -> List[int]:\n    return [len(set(a[:i+1])) - len(set(a[i+1:])) for i in range(len(a))]",
        "input": "distinctDiff(a = [1, 2, 3])",
        "output": "[-1, 1, 3]",
    }
    assert ext_bench.grade_lcb_exec(lcb_row, "```python\nassert distinctDiff(a = [1, 2, 3]) == [-1, 1, 3]\n```")["passed"] is True
    assert ext_bench.grade_lcb_exec(lcb_row, "```python\nassert distinctDiff(a = [1, 2, 3]) == distinctDiff([1, 2, 3])\n```")["reason"] == "non_literal_expression"

    # MBPP+
    mbpp_row = {
        "task_id": "2",
        "prompt": "Find shared elements.",
        "test_imports": [],
        "test_list": ["assert set(similar_elements((1, 2), (2, 3))) == {2}"],
        "test": "assert set(similar_elements((1, 2), (2, 3))) == {2}\nassert set(similar_elements((1,), (2,))) == set()\n",
    }
    assert ext_bench.grade_mbpp_plus(mbpp_row, "```python\ndef similar_elements(a, b):\n    return tuple(set(a) & set(b))\n```")["passed"] is True
    assert ext_bench.grade_mbpp_plus(mbpp_row, "```python\ndef similar_elements(a, b):\n    return ()\n```")["passed"] is False

    # MMLU-Pro
    assert ext_bench.extract_mmlu_pro_choice("Reasoning...\nAnswer: (I)") == "I"
    assert ext_bench.extract_mmlu_pro_choice(r"Therefore \boxed{D}.") == "D"
    assert ext_bench.grade_mmlu_pro({"answer": "I"}, "The correct option is (I).")["passed"] is True
    assert ext_bench.grade_mmlu_pro({"answer": "I"}, "Answer: (A)")["passed"] is False


def test_polybench_clbg_microbench_and_latex() -> None:
    part3 = speed_gap.run_polybench_clbg_microbench(
        {"aggregate_canary_gate": {"pillar1_polyglot_v2": {"median_ms": 24000.0}}},
        repeats=1,
    )
    assert len(part3["kernels"]) == 5
    for k in part3["kernels"]:
        assert k["gcc_o3_median_ms"] is not None and k["gcc_o3_median_ms"] > 0
        assert k["python3_median_ms"] > 0
        assert k["checksum_match"] is True

