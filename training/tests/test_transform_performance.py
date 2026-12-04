"""Regression tests for the benchmark harness, separate from the OSS corpus."""
import base64
from pathlib import Path
import unittest
from unittest.mock import patch

from tinker_multimodal import transform_cli
from tinker_multimodal.transform_env import TransformRepoEnv


def output(json_bytes):
    return {"stdout": base64.b64encode(json_bytes).decode(), "exit": 0, "stderr": "",
            "world_sha256": "fixture-world"}


class TransformPerformanceTest(unittest.TestCase):
    def setUp(self):
        self.cases = [{"stdout_codec": "json", "expected": output(b'{"ready":true,"count":1}')}] * 2
        self.source = {"tree_sha256": "source"}
        self.config = {"source": self.source, "case_indices": [0, 1], "seed": 24163, "pairs": 8}

    def measure(self, candidate_output, duration):
        def observe(case, program, *, runtime, cpu):
            self.assertIsInstance(cpu, int)
            if program == b"source":
                return case["expected"], 0.02
            return candidate_output, duration

        with patch.object(transform_cli, "fingerprint_source", return_value=(self.source, b"source", None)), \
                patch.object(transform_cli, "observe", side_effect=observe):
            return transform_cli.compare_performance(self.cases, b"target", Path("/unused"), {}, self.config)

    def test_exact_native_json_and_balanced_pair_order_earn_bounded_bonus(self):
        result = self.measure(output(b'{ "count":1, "ready":true }'), 0.01)
        self.assertEqual(result["status"], "measured")
        self.assertEqual(result["bonus"], 0.5)
        for index in range(2):
            trials = [r for r in result["paired_trials"] if r["case_index"] == index]
            self.assertEqual(len(trials), 8)
            self.assertEqual(sum(r["order"] == "AB" for r in trials), 4)

    def test_semantic_type_mismatch_and_small_fluctuation_earn_no_bonus(self):
        mismatch = self.measure(output(b'{"count":true, "ready":true}'), 0.001)
        self.assertEqual(mismatch["status"], "candidate_mismatch")
        self.assertEqual(mismatch["mismatch"], ["stdout"])
        self.assertEqual(mismatch["bonus"], 0)
        noise = self.measure(self.cases[0]["expected"], 0.0195)
        self.assertEqual(noise["status"], "measured")
        self.assertEqual(noise["bonus"], 0)

    def test_reward_requires_semantic_pass_and_is_final_only(self):
        env = object.__new__(TransformRepoEnv)
        env.public_cases, env.private_cases = self.cases[:1], self.cases[1:]
        env.source_digest = "source"
        with patch.object(env, "navigation_metrics", return_value={}), patch.object(env, "_grade") as grade:
            grade.return_value = {"passed": False, "performance": {"bonus": 0.5}}
            self.assertEqual(env._run_final_verification("Submit.")["score"], 0.0)
            grade.return_value = {"passed": True, "performance": {"bonus": 0.5}}
            self.assertEqual(env._run_final_verification("Submit.")["score"], 1.5)
            grade.assert_called_with(self.cases, measure_performance=True)
