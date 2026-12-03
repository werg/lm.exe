"""Unit & end-to-end gold-smoke tests for `tools/eval-wave26-29-suite.py`."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EVAL_PATH = _REPO_ROOT / "tools" / "eval-wave26-29-suite.py"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_wave26_29_suite", _EVAL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestEvalWave26To29Suite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_eval_module()

    def test_gold_smoke_all_15_suites_and_protocol_locked_resume(self) -> None:
        mod = self.mod
        n_default = len(mod.DEFAULT_WAVE26_29_SUITES)
        self.assertEqual(n_default, 15)
        self.assertGreaterEqual(len(mod.SUITE_SPECS), n_default)

        with tempfile.TemporaryDirectory(prefix="test_w2629_") as td:
            out_dir = Path(td) / "gold_all"
            summary = mod.evaluate_wave26_29_suite(
                suites="all",
                mode="auto",
                effort=0.5,
                temperature=0.0,
                max_tokens=8192,
                max_turns=5,
                limit_per_suite=2,
                concurrency=4,
                output_dir=out_dir,
                label="test-all",
                gold_smoke=True,
                enhance_prompts=True,
                allow_state_note=False,
            )

            self.assertEqual(summary["overall"]["count"], 2 * n_default)
            self.assertEqual(summary["overall"]["passed"], 2 * n_default)
            self.assertEqual(summary["overall"]["accuracy"], 1.0)
            self.assertEqual(summary["overall"]["errors"], 0)
            self.assertEqual(len(summary["by_suite"]), n_default)
            for sname in mod.DEFAULT_WAVE26_29_SUITES:
                self.assertEqual(summary["by_suite"][sname]["passed"], 2, f"suite {sname}")
                self.assertEqual(summary["by_suite"][sname]["count"], 2, f"suite {sname}")
                self.assertEqual(summary["by_suite"][sname]["accuracy"], 1.0, f"suite {sname}")

            # Dedicated special metrics present in summary.json & scoreboard.md
            sm = summary["special_metrics"]
            self.assertEqual(sm["wave29a_cues"]["overall"]["fell_for_shortcut_rate"], 0.0)
            self.assertEqual(sm["wave29a_triplets"]["overall"]["complete_pairs"], 1)
            self.assertEqual(sm["wave29a_triplets"]["overall"]["causal_pair_accuracy"], 1.0)
            self.assertEqual(sm["wave29b_inspect"]["overall"]["pass_rate"], 1.0)
            self.assertEqual(sm["wave29b_inspect"]["overall"]["budget_ok_rate"], 1.0)
            self.assertGreaterEqual(sm["wave29b_inspect"]["overall"]["mean_inspect_calls"], 1.0)
            self.assertEqual(sm["wave29b_boundary"]["overall"]["exact_trace_match"], 1.0)
            self.assertEqual(sm["wave29b_boundary"]["overall"]["mean_prefix_match_ratio"], 1.0)
            self.assertEqual(sm["wave29b_boundary"]["overall"]["mean_lcs_f1"], 1.0)
            self.assertEqual(sm["wave29b_boundary"]["overall"]["final_ok_rate"], 1.0)
            self.assertEqual(sm["wave28e_fwt"]["overall"]["fwt_mean_fraction"], 1.0)
            self.assertGreaterEqual(len(sm["wave29c_comp"]["by_compositional_pattern"]), 1)
            self.assertEqual(sm["interactive_loops"]["overall"]["final_pass_rate"], 1.0)

            cfg_path = out_dir / "run_config.json"
            res_path = out_dir / "results.jsonl"
            md_path = out_dir / "scoreboard.md"
            sum_path = out_dir / "summary.json"
            self.assertTrue(cfg_path.is_file())
            self.assertTrue(res_path.is_file())
            self.assertTrue(md_path.is_file())
            self.assertTrue(sum_path.is_file())

            saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            for key in (
                "model",
                "checkpoint",
                "suites",
                "suite_sha256s",
                "effort",
                "temperature",
                "max_tokens",
                "max_turns",
                "mode",
            ):
                self.assertIn(key, saved_cfg)
            self.assertEqual(len(saved_cfg["suite_sha256s"]), 15)

            md_text = md_path.read_text(encoding="utf-8")
            for heading in (
                "fell_for_shortcut",
                "causal_pair_accuracy",
                "budget_ok_rate",
                "mean_prefix_match_ratio",
                "fwt_mean_fraction",
                "Compositional Workflows",
            ):
                self.assertIn(heading, md_text)

            # 1) Protocol-locked --resume: truncate results.jsonl to 15 rows and resume
            all_lines = [ln for ln in res_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(all_lines), 30)
            res_path.write_text("\n".join(all_lines[:15]) + "\n", encoding="utf-8")

            resumed_summary = mod.evaluate_wave26_29_suite(
                suites="all",
                mode="auto",
                effort=0.5,
                temperature=0.0,
                max_tokens=8192,
                max_turns=5,
                limit_per_suite=2,
                concurrency=4,
                output_dir=out_dir,
                label="test-all15",
                resume=True,
                gold_smoke=True,
            )
            self.assertEqual(resumed_summary["overall"]["count"], 30)
            self.assertEqual(resumed_summary["overall"]["passed"], 30)

            # 2) Protocol mismatch rejections on EVERY locked field
            mismatch_cases = [
                {"model": "other/model"},
                {"checkpoint": "tinker://different-ckpt"},
                {"suites": "wave29a_cues,wave29a_triplets"},
                {"effort": 0.9},
                {"temperature": 0.7},
                {"max_tokens": 4096},
                {"max_turns": 3},
                {"mode": "single-turn"},
            ]
            for overrides in mismatch_cases:
                kwargs = dict(
                    suites="all",
                    mode="auto",
                    effort=0.5,
                    temperature=0.0,
                    max_tokens=8192,
                    max_turns=5,
                    limit_per_suite=2,
                    concurrency=2,
                    output_dir=out_dir,
                    label="test-all15",
                    resume=True,
                    gold_smoke=True,
                )
                kwargs.update(overrides)
                with self.assertRaisesRegex(ValueError, "protocol mismatch"):
                    mod.evaluate_wave26_29_suite(**kwargs)

            # 3) Tampered suite_sha256s in run_config.json must raise ValueError
            tampered = dict(saved_cfg)
            tampered["suite_sha256s"] = {**saved_cfg["suite_sha256s"], "wave26a": "0" * 64}
            cfg_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "protocol mismatch on suite_sha256s"):
                mod.evaluate_wave26_29_suite(
                    suites="all",
                    mode="auto",
                    effort=0.5,
                    temperature=0.0,
                    max_tokens=8192,
                    max_turns=5,
                    limit_per_suite=2,
                    concurrency=2,
                    output_dir=out_dir,
                    label="test-all15",
                    resume=True,
                    gold_smoke=True,
                )

            # 4) Missing run_config.json with existing results.jsonl must raise ValueError
            cfg_path.unlink()
            with self.assertRaisesRegex(ValueError, "missing run_config.json"):
                mod.evaluate_wave26_29_suite(
                    suites="all",
                    mode="auto",
                    effort=0.5,
                    temperature=0.0,
                    max_tokens=8192,
                    max_turns=5,
                    limit_per_suite=2,
                    concurrency=2,
                    output_dir=out_dir,
                    label="test-all15",
                    resume=True,
                    gold_smoke=True,
                )

    def test_interactive_hybrid_loop_envs_and_strict_submission_rule(self) -> None:
        mod = self.mod

        # Exercise live multi-turn gold replay on ALL 5 hybrid loop envs + InspectLoopEnv
        loop_samples = [
            ("wave28b", "glsl_vloop_refine"),
            ("wave28c", "solver_loop_smt2_repair"),
            ("wave28e", "rtl_loop_waveform_debug"),
            ("wave28f", "dsp_vloop_spectral"),
            ("wave29c_comp", "comp_pose_closed_loop"),
            ("wave29b_inspect", ""),
        ]
        for sname, expected_kind in loop_samples:
            rows = [
                json.loads(ln)
                for ln in mod.SUITE_BY_NAME[sname].path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if expected_kind:
                row = next(r for r in rows if (r.get("verifier") or {}).get("kind") == expected_kind)
            else:
                row = rows[0]

            self.assertTrue(mod.should_run_interactive(sname, row, "auto"))

            rec_gold = mod.evaluate_interactive_row(
                suite_name=sname,
                row=row,
                gold_smoke=True,
                max_turns=5,
            )
            self.assertEqual(rec_gold["execution_mode"], "interactive")
            self.assertTrue(rec_gold["submitted_final"])
            self.assertTrue(rec_gold["passed"], f"{sname} failed gold interactive replay: {rec_gold['reason']}")

            # Strict final submission rule: ending on `<tool_call>` at max_turns=1 MUST NEVER pass!
            gold_turns = mod.gold_assistant_turns(row)
            rec_tool_only = mod.evaluate_interactive_row(
                suite_name=sname,
                row=row,
                gold_smoke=False,
                max_turns=1,
                custom_turns=[gold_turns[0]],
            )
            self.assertFalse(rec_tool_only["submitted_final"])
            self.assertFalse(rec_tool_only["passed"])
            self.assertEqual(rec_tool_only["score"], 0.0)

        # Even if a `<tool_call>` on RtlLoopEnv contains 100% golden passing Verilog
        # (so the tool itself succeeds), ending on `<tool_call>` at max_turns=1 MUST NEVER pass!
        rtl_rows = [
            json.loads(ln)
            for ln in mod.SUITE_BY_NAME["wave28e"].path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        rtl_loop_row = next(
            r for r in rtl_rows if (r.get("verifier") or {}).get("kind") == "rtl_loop_waveform_debug"
        )
        golden_v = rtl_loop_row["verifier"]["golden_verilog"]
        passing_tool_call = (
            "<tool_call>\n"
            + json.dumps({"name": "simulate_rtl", "arguments": {"verilog": golden_v}})
            + "\n</tool_call>"
        )
        rec_strict = mod.evaluate_interactive_row(
            suite_name="wave28e",
            row=rtl_loop_row,
            gold_smoke=False,
            max_turns=1,
            custom_turns=[(None, passing_tool_call)],
        )
        self.assertFalse(rec_strict["submitted_final"])
        self.assertFalse(rec_strict["passed"])
        self.assertEqual(rec_strict["score"], 0.0)

    def test_special_metrics_aggregations_negative_cases(self) -> None:
        mod = self.mod

        # 1) wave29a_triplets: 1 of 2 partners passing -> row_acc=75%, strict causal_pair_accuracy=50%
        triplet_records = [
            {
                "suite": "wave29a_triplets",
                "id": "p1::a",
                "track": "cf-source-vs-spec-pairs",
                "passed": True,
                "score": 1.0,
                "gen_tokens": 100,
                "error": None,
                "extra": {"pair_id": "pair1", "variant": "A", "representation": "source"},
            },
            {
                "suite": "wave29a_triplets",
                "id": "p1::b",
                "track": "cf-source-vs-spec-pairs",
                "passed": False,
                "score": 0.0,
                "gen_tokens": 100,
                "error": None,
                "extra": {"pair_id": "pair1", "variant": "B", "representation": "source"},
            },
            {
                "suite": "wave29a_triplets",
                "id": "p2::a",
                "track": "cf-source-vs-spec-pairs",
                "passed": True,
                "score": 1.0,
                "gen_tokens": 100,
                "error": None,
                "extra": {"pair_id": "pair2", "variant": "A", "representation": "source"},
            },
            {
                "suite": "wave29a_triplets",
                "id": "p2::b",
                "track": "cf-source-vs-spec-pairs",
                "passed": True,
                "score": 1.0,
                "gen_tokens": 100,
                "error": None,
                "extra": {"pair_id": "pair2", "variant": "B", "representation": "source"},
            },
        ]
        trip_agg = mod._agg_wave29a_triplets(triplet_records)
        self.assertEqual(trip_agg["overall"]["accuracy"], 0.75)
        self.assertEqual(trip_agg["overall"]["complete_pairs"], 2)
        self.assertEqual(trip_agg["overall"]["causal_pairs_passed"], 1)
        self.assertEqual(trip_agg["overall"]["exactly_one_passed"], 1)
        self.assertEqual(trip_agg["overall"]["causal_pair_accuracy"], 0.5)

        # 2) wave29a_cues: shortcut rate vs other failure rate
        cue_records = [
            {
                "suite": "wave29a_cues",
                "id": "c1",
                "track": "t1",
                "passed": True,
                "score": 1.0,
                "gen_tokens": 50,
                "error": None,
                "extra": {"fell_for_shortcut": False, "cue_family": "mutated_code_stale_doc"},
            },
            {
                "suite": "wave29a_cues",
                "id": "c2",
                "track": "t1",
                "passed": False,
                "score": 0.0,
                "gen_tokens": 50,
                "error": None,
                "extra": {"fell_for_shortcut": True, "cue_family": "mutated_code_stale_doc"},
            },
        ]
        cue_agg = mod._agg_wave29a_cues(cue_records)
        self.assertEqual(cue_agg["overall"]["accuracy"], 0.5)
        self.assertEqual(cue_agg["overall"]["fell_for_shortcut_rate"], 0.5)
        self.assertEqual(cue_agg["overall"]["other_failure_rate"], 0.0)

        # 3) wave28e_fwt: mean fraction across pass (1.0) and sim-failure (0.25) -> 0.625
        fwt_records = [
            {
                "suite": "wave28e",
                "id": "r1",
                "track": "verilog-rtl-bugfix",
                "passed": True,
                "score": 1.0,
                "gen_tokens": 200,
                "error": None,
                "extra": {
                    "compile_ok": True,
                    "sim_ok": True,
                    "cycle_accuracy": 1.0,
                    "signal_accuracy": 1.0,
                    "fwt_fraction": 1.0,
                    "fwt_failure_fraction": None,
                },
            },
            {
                "suite": "wave28e",
                "id": "r2",
                "track": "verilog-rtl-bugfix",
                "passed": False,
                "score": 0.0,
                "gen_tokens": 200,
                "error": None,
                "extra": {
                    "compile_ok": True,
                    "sim_ok": True,
                    "cycle_accuracy": 0.5,
                    "signal_accuracy": 0.5,
                    "fwt_fraction": 0.25,
                    "fwt_failure_fraction": 0.25,
                },
            },
        ]
        fwt_agg = mod._agg_wave28e_fwt(fwt_records)
        self.assertEqual(fwt_agg["overall"]["fwt_mean_fraction"], 0.625)
        self.assertEqual(fwt_agg["overall"]["fwt_failure_mean_fraction"], 0.25)
        self.assertEqual(fwt_agg["overall"]["fwt_failure_count"], 1)

        # 4) CLI suite subset validation
        self.assertEqual(
            mod.parse_suites_arg("wave29a_cues,wave29a_triplets,wave29b_inspect,wave29b_boundary,wave29c_comp"),
            ["wave29a_cues", "wave29a_triplets", "wave29b_inspect", "wave29b_boundary", "wave29c_comp"],
        )
        with self.assertRaises(ValueError):
            mod.parse_suites_arg("wave29a_cues,nonexistent_suite")

    def test_wave29c_hybrid_stratification_and_full_file_max_tokens_floor(self) -> None:
        mod = self.mod

        # 1) wave29c_comp is configured as hybrid: Track 1 interactive, Tracks 2 & 3 single-turn
        self.assertEqual(mod.SUITE_BY_NAME["wave29c_comp"].kind, "hybrid")
        self.assertIn("wave29c_comp", mod.HYBRID_SUITES)
        w29c_rows = [
            json.loads(ln)
            for ln in mod.SUITE_BY_NAME["wave29c_comp"].path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        for r in w29c_rows:
            vkind = (r.get("verifier") or {}).get("kind")
            if vkind in ("comp_pose_closed_loop", "comp_shader_closed_loop", "comp_dsp_closed_loop"):
                self.assertTrue(mod.should_run_interactive("wave29c_comp", r, "auto"))
                self.assertTrue(mod.should_run_interactive("wave29c_comp", r, "interactive"))
                self.assertFalse(mod.should_run_interactive("wave29c_comp", r, "single-turn"))
            else:
                self.assertFalse(mod.should_run_interactive("wave29c_comp", r, "auto"))
                self.assertFalse(mod.should_run_interactive("wave29c_comp", r, "interactive"))

        # 2) Round-robin stratification across tracks for --limit-per-suite
        for sname in ("wave28b", "wave29c_comp"):
            rows = [
                json.loads(ln)
                for ln in mod.SUITE_BY_NAME[sname].path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            sampled = mod.select_stratified_rows(rows, 6)
            self.assertEqual(len(sampled), 6)
            from collections import Counter
            counts = Counter(r["track"] for r in sampled)
            self.assertEqual(len(counts), 3)
            self.assertEqual(set(counts.values()), {2})

        # Pair-preserving stratification on wave29a_triplets samples all 3 tracks evenly with 3 complete pairs
        trip_rows = [
            json.loads(ln)
            for ln in mod.SUITE_BY_NAME["wave29a_triplets"].path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        trip6 = mod.select_stratified_rows(trip_rows, 6, preserve_pairs=True)
        self.assertEqual(len(trip6), 6)
        from collections import Counter
        self.assertEqual(set(Counter(r["track"] for r in trip6).values()), {2})
        self.assertEqual(set(Counter(r["pairId"] for r in trip6).values()), {2})

        # 3) Per-suite max_tokens floor (16384 for wave26b & wave27d at default 8192)
        self.assertEqual(mod.effective_max_tokens_for_suite("wave26b", 8192), 16384)
        self.assertEqual(mod.effective_max_tokens_for_suite("wave27d", 8192), 16384)
        self.assertEqual(mod.effective_max_tokens_for_suite("wave26a", 8192), 8192)
        self.assertEqual(mod.effective_max_tokens_for_suite("wave29c_comp", 8192), 8192)
        # Non-default explicit --max-tokens is respected directly
        self.assertEqual(mod.effective_max_tokens_for_suite("wave26b", 4096), 4096)
        self.assertEqual(mod.effective_max_tokens_for_suite("wave27d", 24576), 24576)


if __name__ == "__main__":
    unittest.main()
