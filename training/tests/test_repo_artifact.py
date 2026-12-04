import os
from pathlib import Path
import tempfile
import unittest

from tinker_multimodal.repo_artifact import checkout, publish


class RunnableRepoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "target"
        self.root.mkdir()
        self.store = Path(tmp.name) / "store"
        self.source = self.root / "main"
        self.source.write_bytes(b"fixture\0payload")
        self.source.chmod(0o755)
        self.contract = dict(language="c", entry="main", build_cmd=[],
                             run_interface={"kind": "cli", "exports": []})

    def test_isolated_checkouts_and_contract_identity(self):
        os.link(self.source, self.root / "hardlink")
        (self.root / "link").symlink_to("main")
        handle = publish(self.root, self.store, **self.contract)
        self.assertEqual(publish(self.root, self.store, **self.contract), handle)
        other = publish(self.root, self.store, **{**self.contract, "entry": "link"})
        self.assertNotEqual(other["artifact_id"], handle["artifact_id"])
        self.assertEqual(other["tree_sha256"], handle["tree_sha256"])
        with checkout(self.store, handle["artifact_id"]) as (descriptor, first):
            self.assertEqual(descriptor, handle)
            self.assertTrue((first / "hardlink").samefile(first / "main"))
            (first / "link").write_bytes(b"changed")
            with checkout(self.store, handle["artifact_id"]) as (_, second):
                self.assertEqual((second / "link").read_bytes(), self.source.read_bytes())
                self.assertTrue(os.access(second / "main", os.X_OK))
        self.assertFalse(first.exists())

    def test_reject_invalid_tree_or_corrupt_blob(self):
        with self.assertRaises(ValueError):
            publish(self.root, self.root / "store", **self.contract)
        (self.root / "escape").symlink_to("../store")
        with self.assertRaises(ValueError):
            publish(self.root, self.store, **self.contract)
        (self.root / "escape").unlink()
        handle = publish(self.root, self.store, **self.contract)
        import hashlib
        (self.store / hashlib.sha256(self.source.read_bytes()).hexdigest()).write_bytes(b"damaged")
        with self.assertRaises(ValueError), checkout(self.store, handle["artifact_id"]):
            self.fail("corrupt checkout reached consumer")
