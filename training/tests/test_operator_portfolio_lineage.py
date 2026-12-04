import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class PortfolioLineages(unittest.TestCase):
    def test_independent_target_is_an_evaluation_lineage(self):
        ledger = module(ROOT / "tools/operator_portfolio/ledger.py")
        row = {"task": "translate", "split": "train", "oss_repo": "example/source",
               "oss_commit": "a" * 40, "oss_license": "MIT", "target_oss_repo": "example/target",
               "target_oss_commit": "b" * 40, "target_oss_license": "BSD-2-Clause"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "train.jsonl"
            data.write_text(json.dumps(row) + "\n")
            spec = {"path": data.name, "sha256": ledger.sha(data.read_bytes())}
            self.assertEqual(ledger.admitted_pool(spec, root, {}, verified=False)["rows"], 1)
            with self.assertRaisesRegex(ValueError, "overlapping"):
                ledger.admitted_pool(spec, root, {"target": {"repo": "example/target", "revision": "b"*40,
                                                           "partition": "sealed"}}, verified=False)
