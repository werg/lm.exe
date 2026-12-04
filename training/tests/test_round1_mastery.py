import copy
import unittest

from tinker_multimodal.round1_mastery import load_panel, score, wire


class MasteryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sha, cls.panel = load_panel()
        cls.responses = {"panel_sha256": cls.sha, "checkpoint": "unit-test",
                         "predictions": {k: {"checkpoint": "unit-test", "case_id": k, "status": "ok", "text": wire(c["native"])}
                                         for k, c in cls.panel["cases"].items()}}

    def verdict(self, responses):
        return score(self.panel, self.sha, responses, "unit-test")

    def test_native_observations_and_identity(self):
        self.assertTrue(self.verdict(self.responses)["mastered"])
        for key in ("panel_sha256", "checkpoint"):
            with self.assertRaises(ValueError):
                self.verdict({**self.responses, key: "changed"})

    def test_rejects_mixed_checkpoint_or_misplaced_case(self):
        for field in ("case_id", "checkpoint"):
            answers = copy.deepcopy(self.responses)
            next(iter(answers["predictions"].values()))[field] = "different"
            with self.assertRaises(ValueError):
                self.verdict(answers)

    def test_large_cases_cannot_be_omitted_or_completed_with_truncated_text(self):
        answers = copy.deepcopy(self.responses)
        for key, case in self.panel["cases"].items():
            if case["initialized"] >= 50:
                answers["predictions"][key]["status"] = "truncated"
        self.assertFalse(self.verdict(answers)["mastered"])
        self.assertFalse(self.verdict({**answers, "predictions": {}})["mastered"])

    def test_false_observation_differs_from_zero(self):
        answers = copy.deepcopy(self.responses)
        key = next(k for k, c in self.panel["cases"].items() if c["native"]["calls"] == [{"return": False}])
        case = self.panel["cases"][key]
        answers["predictions"][key]["text"] = wire({**case["native"], "calls": [{"return": 0}]})
        self.assertEqual(self.verdict(answers)["passed"], len(self.panel["cases"]) - 1)
