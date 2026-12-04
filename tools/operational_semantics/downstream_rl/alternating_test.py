"""Offline cross-play controls with the real jsonfile package and a corrupt formatter."""

import json
import unittest

from alternating import ROOT, digest
from alternating_crossplay import ARMS, evaluate, freeze_cases, frozen_artifacts
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.pseudo_runner import run


class CrossPlayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture_root = ROOT / "tools/lm_pseudo/fixtures"
        sources = {name: (fixture_root / name).read_text() for name in
                   ("jsonfile/index.js", "universalify/index.js")}
        entry = "jsonfile/index.js"
        fixture = {"calls": [{"method": "writeFileSync", "args": ["cache.json", {"ok": True}, {"spaces": 2}]}]}
        native, _ = execute("native", sources, entry, fixture)
        cls.case = {"id": "native-jsonfile-case", "split": "heldout", "package_id": "jsonfile",
                    "entry": entry, "sources": sources, "fixture": fixture, "native": native,
                    "oss_repo": "https://github.com/jprichardson/node-jsonfile",
                    "oss_commit": "5f647af41a77b8283927bb5872ab99dbf8e35dbc", "oss_license": "MIT"}
        modules = {name: run("compile", source=body) for name, body in sources.items()}
        head, rest = sources[entry].split("function stringify (obj, options) {")
        _, tail = rest.split("function writeFileWithCallback")
        wrong = head + "function stringify (obj, options) { return JSON.stringify(obj); }\nfunction writeFileWithCallback" + tail
        cls.good = {"entry": entry, "modules": modules}
        cls.wrong = {"entry": entry, "modules": {**modules, entry: run("compile", source=wrong)}}

    def test_control_rejects_artifact_guessing_and_small_samples(self):
        cases = freeze_cases([self.case], {})
        bundle = {"encoders": {arm: f"base:encoder-fixture-{arm}" for arm in ARMS},
                  "executors": {arm: f"base:executor-fixture-{arm}" for arm in ARMS},
                  "artifacts": {"jsonfile": {arm: self.good for arm in ARMS}},
                  "wrong_artifacts": {self.case["id"]: self.wrong}}
        requests, runtime, _ = frozen_artifacts(bundle, cases)
        evidence = []
        for (case, arm, executor), request in requests.items():
            observation = runtime[case, arm][0]
            evidence.append({
                **{k: v for k, v in request.items() if k != "prompt"},
                "prediction": json.dumps(observation),
            })
        non_guessing = evaluate(cases, requests, runtime, evidence)
        self.assertTrue(non_guessing["matrix_complete"])
        self.assertTrue(non_guessing["current_wrong_artifact_gate_passed"])
        self.assertFalse(non_guessing["measurement_ready"])
        self.assertFalse(non_guessing["advance_candidate"])
        guessed = [
            {**record, "prediction": json.dumps(self.case["native"])}
            if record["encoder"] == "wrong" and record["executor"] == "current" else record
            for record in evidence
        ]
        self.assertFalse(evaluate(cases, requests, runtime, guessed)["current_wrong_artifact_gate_passed"])
        with self.assertRaisesRegex(ValueError, "receipt"):
            evaluate(cases, requests, runtime, [{**evidence[0], "artifact_sha256": digest({})}])

    def test_public_project_and_duplicate_fixtures_are_ineligible(self):
        with self.assertRaisesRegex(ValueError, "held-out"):
            freeze_cases([self.case], {}, {"jprichardson/node-jsonfile"})
        with self.assertRaisesRegex(ValueError, "held-out"):
            freeze_cases([self.case, {**self.case, "id": "different-label"}], {})


if __name__ == "__main__":
    unittest.main()
