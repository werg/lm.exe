import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tinker_js.multimodal_stage17 import load_weighted_sft_pool


class OperatorPartitions(unittest.TestCase):
    def test_reserved_nested_partitions_and_required_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"mixed.jsonl"
            rows = [{"id":"usable","split":"train"}, {"id":"blind","split":"blind"},
                    {"id":"hidden","split":"train","task":{"partition":"sealed"}},
                    {"id":"promotion","metadata":{"split":"promotion"}}]
            file.write_text("".join(json.dumps(r)+"\n" for r in rows))
            source={"path":str(file),"required":True}
            self.assertEqual([r["id"] for r in load_weighted_sft_pool([source])],["usable"])
            file.write_text(json.dumps(rows[1]))
            with self.assertRaisesRegex(ValueError,"No eligible"):
                load_weighted_sft_pool([source])
            file.unlink()
            with self.assertRaisesRegex(ValueError,"Missing required"):
                load_weighted_sft_pool([source])

    def test_pinned_input_rejects_an_edited_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "train.jsonl"
            file.write_text('{"id":"one","split":"train"}\n')
            source = {"path":str(file),"required":True,
                      "sha256":hashlib.sha256(file.read_bytes()).hexdigest()}
            self.assertEqual(len(load_weighted_sft_pool([source])), 1)
            file.write_text('{"id":"two","split":"train"}\n')
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                load_weighted_sft_pool([source])

    def test_pinned_input_recovery_binds_weights_and_pool(self):
        from tinker_js.stage17b_unified_rl import Stage17BRLConfig, _pinned_source_digest

        source = {"path":"runs/course/train.jsonl", "sha256":"a"*64, "repeat":1}
        def signature(**kwargs):
            return _pinned_source_digest(Stage17BRLConfig(**kwargs))
        self.assertIsNone(signature())
        direct = signature(single_turn_sources=(source,))
        self.assertNotEqual(direct, signature(likelihood_rl_sources=(source,)))
        self.assertNotEqual(direct, signature(single_turn_sources=({**source, "repeat":2},)))
        self.assertEqual(direct, signature(single_turn_sources=({**source, "path":"new-location"},)))
