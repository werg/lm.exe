import base64
from pathlib import Path
import tempfile
import unittest

from tinker_multimodal.repo_artifact import publish
from tinker_multimodal.repo_snapshot import snapshot
from tinker_multimodal.semantic_json import first_public_difference, observation
from tinker_multimodal.transform_cli import verify


class ScriptBoundary(unittest.TestCase):
    def test_public_feedback_finds_a_real_semantic_difference(self):
        diff = first_public_difference(
            b'[{"b":2.0,"a":1}, {"ok":true}]', b'[{"a":1,"b":2}, {"ok":1}]', "json")
        self.assertEqual(diff["path"], [1, "ok"])
        self.assertNotEqual(diff["actual"]["type"], diff["expected"]["type"])
        diff = first_public_difference(b'[{"ok":false,"error":"A"}, {"ok":true,"value":[]}]',
                                       b'[{"ok":false}, {"ok":true,"value":[0]}]', "decoder-batch")
        self.assertEqual(diff["path"], [1, "value", 0])
        self.assertEqual(diff["actual"]["type"], "missing")

    def test_isolated_python_target_observes_and_writes_world(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target"
            target.mkdir()
            (target / "lib.py").write_text("from pathlib import Path\ndef write(): Path('out').write_bytes(b'data')\n")
            (target / "main.py").write_text(
                "import os, lib\nfrom pathlib import Path\n"
                "assert not any(Path(p).exists() for p in ['/source','/usr/bin/node','/bin/sh','/usr/bin/cc'])\n"
                "lib.write()\nprint(os.getenv('X'))\n")
            manifest = publish(target, root / "store", language="python", build_cmd=[], entry="main.py",
                               run_interface={"kind": "cli", "exports": ["program"]})
            world = root / "world"
            world.mkdir()
            (world / "out").write_bytes(b"data")
            case = {"env": {"X": "public"}, "expected": {"world_sha256": snapshot(world), "stdout": base64.b64encode(b"public\n").decode(),
                                                         "exit": 0, "stderr": ""}}
            self.assertTrue(verify(root / "store", manifest, [case])["passed"])
            case["expected"]["world_sha256"] = snapshot(target)
            self.assertEqual(verify(root / "store", manifest, [case])["mismatch"], ["world_sha256"])

    def test_error_and_toml_batch_observation(self):
        observe = lambda s: observation(s.encode(), "toml-test-batch")
        self.assertEqual(observe('[{"ok":false}]'), observe('[{"ok":false,"error":"ValueError"}]'))
        for malformed in ('[{"ok":false,"value":null}]', '[{"ok":false,"a":1}]',
                          '[{"ok":true,"value":{"type":"integer","value":2}}]',
                          '[{"ok":true,"value":{"type":"integer","value":"1e2"}}]'):
            with self.assertRaises(ValueError):
                observe(malformed)
        quoted = lambda kind, x: '[{"ok":true,"value":{"type":"' + kind + '","value":"' + x + '"}}]'
        self.assertEqual(observe(quoted("float", "1.20")), observe(quoted("float", "12e-1")))
        self.assertNotEqual(observe(quoted("integer", "1")), observe(quoted("float", "1")))
        self.assertNotEqual(observe(quoted("float", "1.12345678901234567890123456789012")),
                            observe(quoted("float", "1.12345678901234567890123456789013")))
