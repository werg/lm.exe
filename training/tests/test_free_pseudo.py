"""Model-interface unit controls on an archived, natively qualified OSS package."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from tinker_multimodal.encoder_downstream import ExecutorReply
from tinker_multimodal.free_pseudo import FreeEvaluator, package_text, prompt
from tinker_multimodal.repo_artifact import publish

EVIDENCE = Path(__file__).resolve().parents[2] / "tools/operational_semantics/downstream_rl"


class FreePseudocode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = map(json.loads, gzip.decompress((EVIDENCE / "free-train.jsonl.gz").read_bytes()).splitlines())
        cls.row = next(r for r in rows if r["id"] == "package-to-ir-is-plain-object/free")
        cls.program = json.loads((EVIDENCE / "free-pilot-observed.json").read_bytes())["candidate_text"]

    def test_both_executors_and_full_world_required_for_cost_reward(self):
        row = self.row
        v = row["verifier"]
        contract = v["target_contract"]
        public, = v["public_cases"]
        hidden, = v["private_cases"]
        cases = [public, hidden]
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "store"
            tree = Path(tmp) / "tree"
            entry = tree / contract["entry"]
            entry.parent.mkdir(parents=True)
            entry.write_text(self.program)
            handle = publish(tree, store, **contract)
            candidate = package_text({contract["entry"]: self.program}, contract["entry"])
            outcome = {prompt(candidate, c["fixture"], "lm.pseudo/free"): json.dumps(c["observable"]) for c in cases}
            calls = []
            def executor(query):
                calls.append(query)
                return ExecutorReply(outcome[query], 800, 120 if "source-language package" in query else 70)
            evaluator = FreeEvaluator(row, ("frozen-one", executor), ("frozen-two", executor), len)
            for c in cases:
                outcome[prompt(evaluator.source, c["fixture"], "source-language")] = json.dumps(c["observable"])
            positive = evaluator.grade(store, handle, cases)
            self.assertTrue(positive["passed"])
            self.assertGreater(positive["performance"]["bonus"], 0)
            self.assertEqual(len(calls), 6)
            evaluator.grade(store, handle, cases)
            self.assertEqual(len(calls), 6)
            bad = dict(hidden["observable"], root_mode=0)
            def wrong(query):
                correct = executor(query)
                return ExecutorReply(json.dumps(bad), 200, 1) if query == prompt(candidate, hidden["fixture"], "lm.pseudo/free") else correct
            grade = FreeEvaluator(row, ("one", executor), ("two", wrong), len).grade(store, handle, cases)
            self.assertFalse(grade["passed"])
            self.assertNotIn("performance", grade)
            self.assertTrue(grade["cases"][1]["anchor"]["matched_calls"])
            self.assertFalse(grade["cases"][1]["anchor"]["matched_filesystem"])
            unavailable = FreeEvaluator(row, ("one", executor), ("two", lambda _: ExecutorReply("", status="unavailable")), len)
            self.assertEqual(unavailable.grade(store, handle, cases)["reason"], "sampler_unavailable")
            with self.assertRaises(ValueError):
                FreeEvaluator(row, ("one", executor), ("one", executor), len)
            for text in outcome:
                self.assertNotIn("constructors-and-primitives", text)
                self.assertNotIn('"observable":', text)

    def test_large_package_pages_and_handover_share_runtime_cost(self):
        from tinker_multimodal.large_repo_env import format_tool_call
        row = self.row
        case = row["verifier"]["public_cases"][0]
        sources = {p: row["verifier"]["workspace_files"][p] for p in row["source_files"]}
        package = package_text(sources, row["source_entry"])
        actions = [
            format_tool_call("repo.search", {"query": "module.exports", "glob": "*index.js"}),
            format_tool_call("repo.read", {"path": "isobject/index.js", "mode": "file"}),
            format_tool_call("context.handover", {"state": "Inspected the imported predicate."}),
            json.dumps(case["observable"]),
        ]
        queries = []
        def bounded(q):
            queries.append(q)
            if "available through repo.read" not in q:
                return ExecutorReply("", 8192, 0, "context_limit")
            return ExecutorReply(actions[len(queries)-2], 100, 25)
        meter = FreeEvaluator(row, ("one", bounded), ("two", bounded), len)
        reply, metrics = meter.apply("executor", package, case["fixture"], "source-language")
        self.assertEqual(json.loads(reply.text), case["observable"])
        self.assertEqual((metrics["read_pages"], metrics["context_resets"], metrics["turns"]), (2,1,4))
        self.assertEqual((reply.input_tokens, reply.output_tokens), (400, 100))
        self.assertIn("totalMatches", queries[2])
        self.assertIn("Inspected the imported predicate", queries[-1])
