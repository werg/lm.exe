"""Unit & live Z3/Clingo integration tests for `SolverLoopEnv`."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env
from tinker_multimodal.solver_loop import (
    SolverLoopEnv,
    evaluate_asp_encoding,
    evaluate_smt2_repair,
    format_tool_call,
    run_clingo_asp,
    run_z3_smt2,
    verify_smt2_witness_or_core,
)


class TestSolverLoop(unittest.TestCase):
    def test_z3_sat_model_and_minimal_unsat_core(self) -> None:
        sat_smt = """
        (set-logic QF_BV)
        (declare-const x (_ BitVec 8))
        (declare-const y (_ BitVec 8))
        (assert (! (bvugt x #x0a) :named a_lower))
        (assert (! (= y (bvadd x #x03)) :named a_rel))
        (check-sat)
        """
        r_sat = run_z3_smt2(sat_smt)
        self.assertTrue(r_sat["ok"])
        self.assertEqual(r_sat["status"], "sat")
        self.assertIn("x", r_sat["model"])
        self.assertIn("y", r_sat["model"])

        # Witness verifier accepts valid concrete model and rejects wrong/empty models
        ok_w = verify_smt2_witness_or_core(sat_smt, {"status": "sat", "model": r_sat["model"]})
        self.assertTrue(ok_w["passed"], ok_w)

        bad_w = verify_smt2_witness_or_core(sat_smt, {"status": "sat", "model": {"x": "#x01", "y": "#x04"}})
        self.assertFalse(bad_w["passed"])

        wrong_st = verify_smt2_witness_or_core(sat_smt, {"status": "unsat", "unsat_core": ["a_lower"]})
        self.assertFalse(wrong_st["passed"])

        empty_m = verify_smt2_witness_or_core(sat_smt, {"status": "sat", "model": {}})
        self.assertFalse(empty_m["passed"])

        # UNSAT with 1 irrelevant assertion -> exact minimal core has only the 2 conflicting assertions
        unsat_smt = """
        (set-logic QF_BV)
        (declare-const x (_ BitVec 8))
        (declare-const y (_ BitVec 8))
        (assert (! (bvugt x #x20) :named a_hi))
        (assert (! (bvult x #x10) :named a_lo))
        (assert (! (= y (bvadd x #x01)) :named a_irrel))
        (check-sat)
        """
        r_unsat = run_z3_smt2(unsat_smt)
        self.assertTrue(r_unsat["ok"])
        self.assertEqual(r_unsat["status"], "unsat")
        self.assertEqual(set(r_unsat["unsat_core"]), {"a_hi", "a_lo"})

        ok_c = verify_smt2_witness_or_core(unsat_smt, {"status": "unsat", "unsat_core": ["a_hi", "a_lo"]})
        self.assertTrue(ok_c["passed"], ok_c)

        # Non-minimal superset MUST be rejected!
        non_min = verify_smt2_witness_or_core(
            unsat_smt, {"status": "unsat", "unsat_core": ["a_hi", "a_lo", "a_irrel"]}
        )
        self.assertFalse(non_min["passed"])
        self.assertIn("not_minimal", non_min["reason"])

        # Satisfiable subset MUST be rejected!
        sat_sub = verify_smt2_witness_or_core(unsat_smt, {"status": "unsat", "unsat_core": ["a_hi"]})
        self.assertFalse(sat_sub["passed"])

    def test_clingo_asp_optimization_and_diagnostics(self) -> None:
        asp = """
        node(1..4).
        edge(1,2). edge(2,3). edge(3,4). edge(1,4).
        { sel(X) : node(X) }.
        :- edge(X,Y), not sel(X), not sel(Y).
        #minimize { 1,X : sel(X) }.
        #show sel/1.
        """
        res = run_clingo_asp(asp)
        self.assertTrue(res["ok"])
        self.assertTrue(res["satisfiable"])
        self.assertEqual(res["optimal_cost"], [2])
        self.assertTrue(res["optimality_proven"])
        self.assertGreaterEqual(res["answer_set_count"], 1)

        # Syntax error returns structured diagnostic with ok=False
        bad = run_clingo_asp("sel(X) :- node(Y).")
        self.assertFalse(bad["ok"])
        self.assertTrue(len(bad["diagnostics"]) >= 1)

    def test_solver_loop_env_smt2_multiturn_unsat_core_repair(self) -> None:
        buggy_smt = """
        (set-logic QF_LIA)
        (declare-const x Int)
        (declare-const y Int)
        (assert (! (>= x 10) :named a_xmin))
        (assert (! (= y (+ x 5)) :named a_ydef))
        (assert (! (< x 5) :named a_bug_upper))
        (check-sat)
        """
        fixed_smt = """
        (set-logic QF_LIA)
        (declare-const x Int)
        (declare-const y Int)
        (assert (! (>= x 10) :named a_xmin))
        (assert (! (= y (+ x 5)) :named a_ydef))
        (assert (! (<= x 20) :named a_upper))
        (check-sat)
        """
        row = {
            "schema": "wave28c-constraints-logic/v1",
            "id": "unit_smt2_loop",
            "language": "smt2",
            "messages": [{"role": "user", "content": "Repair the over-constrained LIA encoding so x in [10,20] and y = x + 5."}],
            "verifier": {
                "kind": "solver_loop_smt2_repair",
                "solver": "smt2",
                "expected_status": "sat",
                "required_declarations": ["x", "y"],
                "min_assertions": 3,
                "property_probes": [
                    {"name": "reject_x_gt_20", "extra_smt2": "(assert (> x 20))", "expected_status": "unsat"},
                    {"name": "allow_x_15_y_20", "extra_smt2": "(assert (and (= x 15) (= y 20)))", "expected_status": "sat"},
                ],
            },
        }

        self.assertEqual(classify_interactive_env(row), "solver_loop")
        env = create_interactive_env(row, max_turns=4)
        self.assertIsInstance(env, SolverLoopEnv)

        # Turn 1: buggy encoding -> Z3 returns unsat + minimal unsat_core=['a_xmin', 'a_bug_upper']!
        s1 = env.step(format_tool_call("check_smt2", {"smt2_code": buggy_smt}), thinking="Testing initial draft.")
        self.assertTrue(s1.is_tool_call)
        self.assertFalse(s1.done)
        self.assertFalse(s1.tool_result["passed"])
        self.assertEqual(s1.tool_result["status"], "unsat")
        self.assertEqual(set(s1.tool_result["unsat_core"]), {"a_xmin", "a_bug_upper"})

        # Turn 2: fixed encoding -> Z3 passes all checks & probes!
        s2 = env.step(format_tool_call("check_smt2", {"smt2_code": fixed_smt}), thinking="Fixing conflicting upper bound.")
        self.assertTrue(s2.is_tool_call)
        self.assertFalse(s2.done)
        self.assertTrue(s2.tool_result["passed"])
        self.assertEqual(s2.tool_result["status"], "sat")

        # Turn 3: final answer -> reward=1.0
        s3 = env.step(f"```smt2\n{fixed_smt.strip()}\n```", thinking="Verified cleanly.")
        self.assertFalse(s3.is_tool_call)
        self.assertTrue(s3.done)
        self.assertTrue(s3.passed)
        self.assertEqual(s3.reward, 1.0)

    def test_solver_loop_env_asp_multiturn_violation_repair(self) -> None:
        buggy_asp = """
        1 { color(V,C) : col(C) } 1 :- vtx(V).
        #show color/2.
        """
        fixed_asp = """
        1 { color(V,C) : col(C) } 1 :- vtx(V).
        :- edge(U,V), color(U,C), color(V,C).
        #show color/2.
        """
        row = {
            "schema": "wave28c-constraints-logic/v1",
            "id": "unit_asp_loop",
            "language": "asp",
            "messages": [{"role": "user", "content": "Repair the graph coloring ASP encoding so adjacent vertices cannot share a color."}],
            "verifier": {
                "kind": "solver_loop_asp_repair",
                "solver": "asp",
                "instances": [
                    {
                        "name": "triangle_3col",
                        "facts": "vtx(1..3). col(1..3). edge(1,2). edge(2,3). edge(1,3).",
                        "expected_sat": True,
                        "required_predicates": ["color"],
                        "check_rules": "violation(adj(U,V,C)) :- edge(U,V), color(U,C), color(V,C).",
                    },
                    {
                        "name": "triangle_2col_unsat",
                        "facts": "vtx(1..3). col(1..2). edge(1,2). edge(2,3). edge(1,3).",
                        "expected_sat": False,
                    },
                ],
            },
        }
        env = SolverLoopEnv(row, max_turns=4)
        # Turn 1: buggy ASP fails both violation check and 2-coloring UNSAT check!
        s1 = env.step(format_tool_call("check_asp", {"asp_code": buggy_asp}), thinking="Checking initial coloring rules.")
        self.assertTrue(s1.is_tool_call)
        self.assertFalse(s1.done)
        self.assertFalse(s1.tool_result["passed"])
        self.assertTrue(len(s1.tool_result["violations"]) >= 1)

        # Turn 2: add integrity constraint -> passes!
        s2 = env.step(format_tool_call("check_asp", {"asp_code": fixed_asp}), thinking="Adding adjacency integrity constraint.")
        self.assertTrue(s2.is_tool_call)
        self.assertFalse(s2.done)
        self.assertTrue(s2.tool_result["passed"])

        # Turn 3: final submission -> reward=1.0
        s3 = env.step(f"```lp\n{fixed_asp.strip()}\n```", thinking="Submitting verified encoding.")
        self.assertTrue(s3.done)
        self.assertTrue(s3.passed)
        self.assertEqual(s3.reward, 1.0)

    def test_wave28c_dataset_integration_if_present(self) -> None:
        eval_path = _REPO_ROOT / "runs" / "wave28c-constraints-logic" / "eval.jsonl"
        if not eval_path.is_file():
            self.skipTest("Wave 28C eval.jsonl not yet generated")
        rows = [json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        loop_rows = [r for r in rows if r.get("track") == "solver-loop-multiturn-repair"]
        self.assertGreaterEqual(len(loop_rows), 2)
        smt_row = next(r for r in loop_rows if r.get("language") == "smt2")
        asp_row = next(r for r in loop_rows if r.get("language") == "asp")
        for r in (smt_row, asp_row):
            env = SolverLoopEnv(r, max_turns=5)
            # Replay assistant messages from recorded trajectory!
            asst_msgs = [m for m in r["messages"] if m.get("role") == "assistant"]
            self.assertGreaterEqual(len(asst_msgs), 2)
            last_res = None
            for m in asst_msgs:
                parts = m["content"]
                text = "".join(p["text"] for p in parts if isinstance(p, dict) and p.get("type") == "text")
                think = "".join(p["thinking"] for p in parts if isinstance(p, dict) and p.get("type") == "thinking")
                last_res = env.step(text, thinking=think)
            self.assertIsNotNone(last_res)
            self.assertTrue(last_res.done)
            self.assertTrue(last_res.passed, msg=f"Trajectory replay failed for {r['id']}: {last_res.metrics}")
            self.assertEqual(last_res.reward, 1.0)


if __name__ == "__main__":
    unittest.main()
