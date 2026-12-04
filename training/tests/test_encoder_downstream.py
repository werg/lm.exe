"""Published jsonfile artifacts through the composed encoder reward gate."""

import json
from pathlib import Path
import tempfile
import unittest

from tinker_multimodal.encoder_downstream import ExecutorReply, evaluate_encoder, validate_encoder_row
from tinker_multimodal.pseudo_notation import module_document
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.pseudo_runner import ROOT, run
from tinker_multimodal.repo_artifact import publish


class EncoderDownstreamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        paths = ("jsonfile/index.js", "universalify/index.js")
        fixture_root = ROOT / "tools/lm_pseudo/fixtures"
        cls.sources = {name: (fixture_root / name).read_text() for name in paths}
        cls.entry = "jsonfile/index.js"
        cls.modules = {name: run("compile", source=source) for name, source in cls.sources.items()}
        cls.contract = {"language": "lm.pseudo/1", "entry": cls.entry + ".ir.json", "build_cmd": [],
                        "run_interface": {"kind": "pseudo_apply", "exports": ["commonjs"]}}
        fixture = {
            "id": "secret-fixture-description",
            "provider_answer": "must-not-appear-in-executor-text",
            "calls": [{"method": "writeFileSync", "args": ["cache.json", {"ok": True}, {"spaces": 2}]},
                      {"method": "readFile", "args": ["cache.json"], "callback": True}],
        }
        cls.native, _ = execute("native", cls.sources, cls.entry, fixture)
        public_fixture = {"id": "different", "calls": [{"method": "readFileSync", "args": ["missing"]}]}
        public_native, _ = execute("native", cls.sources, cls.entry, public_fixture)
        cls.case = {"fixture": fixture, "observable": cls.native}
        cls.row = {"id": "jsonfile", "split": "train", "verifier": {"kind": "repo_transform_cli",
                   "target_contract": cls.contract, "private_cases": [cls.case],
                   "public_cases": [{"fixture": public_fixture, "observable": public_native}]}}

    def published(self, modules, directory):
        store = directory / "store"
        tree = directory / "target"
        for name, module in modules.items():
            path = tree / (name + ".ir.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(module_document(module)))
        return store, publish(tree, store, **self.contract)

    def test_exact_artifact_rewards_independent_correct_calls_and_files(self):
        validate_encoder_row(self.row)
        seen = []

        def executor(prompt):
            seen.append(prompt)
            return ExecutorReply(json.dumps(self.native), 200, 80)

        with tempfile.TemporaryDirectory() as temp:
            store, handle = self.published(self.modules, Path(temp))
            score = evaluate_encoder(self.row, store, handle, executor)
            false_world = {**self.native, "world": []}
            failed = evaluate_encoder(self.row, store, handle, lambda _: ExecutorReply(json.dumps(false_world)))
            unavailable = evaluate_encoder(
                self.row, store, handle, lambda _: ExecutorReply("", status="unavailable")
            )
        self.assertEqual(score["score"], 1.0)
        self.assertEqual(len(seen), 1)
        self.assertIn("jsonfile/index.js", seen[0])
        self.assertIn("cache.json", seen[0])
        self.assertNotIn("secret-fixture-description", seen[0])
        self.assertNotIn("must-not-appear-in-executor-text", seen[0])
        self.assertNotIn(self.sources[self.entry], seen[0])
        self.assertEqual(failed["score"], 0.0)
        self.assertTrue(failed["cases"][0]["executor_calls_match"])
        self.assertFalse(failed["cases"][0]["executor_filesystem_matches"])
        self.assertEqual(unavailable["status"], "sampler_unavailable")

    def test_context_limit_falls_back_to_paged_artifact(self):
        from tinker_multimodal.large_repo_env import format_tool_call
        seen = []

        def executor(prompt):
            seen.append(prompt)
            if len(seen) == 1:
                return ExecutorReply("", status="context_limit")
            if len(seen) == 2:
                return ExecutorReply(format_tool_call("repo.search", {"query": "writeFileSync"}), 200, 15)
            return ExecutorReply(json.dumps(self.native), 240, 40)

        with tempfile.TemporaryDirectory() as temp:
            store, handle = self.published(self.modules, Path(temp))
            score = evaluate_encoder(self.row, store, handle, executor)
        self.assertEqual(score["score"], 1.0)
        case, = score["cases"]
        self.assertEqual((case["paged"], case["turns"], case["input_tokens"], case["output_tokens"]), (True, 2, 440, 55))
        self.assertIn("totalMatches", seen[-1])
        self.assertTrue(all("must-not-appear-in-executor-text" not in p for p in seen))

    def test_corrupt_valid_package_cannot_earn_reward_even_with_correct_prediction(self):
        source = self.sources[self.entry]
        prefix, rest = source.split("function stringify (obj, options) {")
        _, suffix = rest.split("function writeFileWithCallback")
        wrong = prefix + "function stringify (obj, options) { return JSON.stringify(obj); }\nfunction writeFileWithCallback" + suffix
        with tempfile.TemporaryDirectory() as temp:
            store, handle = self.published({**self.modules, self.entry: run("compile", source=wrong)}, Path(temp))
            grade = evaluate_encoder(self.row, store, handle,
                                     lambda _: self.fail("machine mismatch must gate downstream sampling"))
        self.assertEqual(grade["score"], 0.0)
        self.assertEqual(grade["status"], "machine_mismatch")
        self.assertTrue(grade["cases"][0]["machine_calls_match"])
        self.assertFalse(grade["cases"][0]["machine_filesystem_matches"])

    def test_rejects_relabelled_public_fixture_and_dev_rows(self):
        verifier = {**self.row["verifier"], "public_cases": [
            {**self.case, "fixture": {**self.case["fixture"], "id": "public-other-label"}}
        ]}
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_encoder_row({**self.row, "verifier": verifier})
        with self.assertRaisesRegex(ValueError, "train-only"):
            validate_encoder_row({**self.row, "split": "dev"})
