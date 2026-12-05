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
    def test_archive_content_identity_respects_lineage_holdouts(self):
        ledger = module(ROOT / "tools/operator_portfolio/ledger.py")
        repo = "https://example.org/historical/dist/"
        revision = "sha256:" + "a" * 64
        row = {"id": "test/archive", "split": "train", "passed": True, "oss_repo": repo,
               "revision": revision, "oss_license": "LicenseRef-Archive"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "train.jsonl"

            def admit(record, frozen):
                raw = (json.dumps(record) + "\n").encode()
                data.write_bytes(raw)
                return ledger.admitted_pool({"path": data.name, "sha256": ledger.sha(raw)}, root,
                                            frozen, verified=True)

            self.assertEqual(admit(row, {})["rows"], 1)
            held = {"archive": {"repo": repo, "revision": revision, "partition": "sealed"}}
            with self.assertRaisesRegex(ValueError, "overlapping"):
                admit(row, held)
            with self.assertRaisesRegex(ValueError, "Unverified"):
                admit({**row, "revision": "2.0.12"}, {})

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

    def test_family_and_project_reservations_apply_to_pack_and_consolidation(self):
        ledger = module(ROOT / "tools/operator_portfolio/ledger.py")
        bundle = module(ROOT / "tools/operator_portfolio/data_bundle.py")
        row = {"id": "test/example", "split": "train", "oss_repo": "example/source",
               "oss_commit": "a" * 40, "oss_license": "MIT", "language": "javascript"}
        variants = [
            ({"metadata": {"source_language": " MAX/MSP "}}, "HyperPolyglot-50"),
            ({"verifier": {"target_contract": {"language_family": "Music_N"}}}, "HyperPolyglot-50"),
            ({"provenance": {"dependency": {"repo": "nimble-code/Spin", "revision": "b" * 40,
                                          "license": "BSD-3-Clause"}}}, "HyperPolyglot-50"),
            ({"target_oss_repo": "https://github.com/ramda/ramda.git"}, "whole-package development panel"),
            ({"metadata": {"source": {"repo": "regexhq/path-root-regex"}}}, "shared-vocabulary project holdout"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "train.jsonl"
            for fields, reason in variants:
                with self.subTest(fields=fields):
                    raw = (json.dumps(row | fields) + "\n").encode()
                    data.write_bytes(raw)
                    spec = {"path": data.name, "sha256": ledger.sha(raw)}
                    with self.assertRaisesRegex(ValueError, reason):
                        list(bundle.rows(raw, data.name))
                    with self.assertRaisesRegex(ValueError, reason):
                        ledger.admitted_pool(spec, root, {}, verified=False)

    def test_known_language_aliases_do_not_inflate_panel_count(self):
        module(ROOT / "tools/operator_portfolio/ledger.py")
        from hyperpolyglot.registry import panel_languages

        rows = {name: {"guest_language": alias, "language_family": "max/pd"}
                for name, alias in [("a", "Pure Data"), ("b", "pd vanilla")]}
        cases = {name: {"lineage": name} for name in rows}
        self.assertEqual(panel_languages(rows, cases, "sealed"), {"pure data"})
        with self.assertRaisesRegex(ValueError, "prospective partition"):
            panel_languages(rows, cases, "dev")
        rows["a"]["guest_language"] = "Max/MSP"
        with self.assertRaisesRegex(ValueError, "prospective partition"):
            panel_languages(rows, cases, "sealed")
