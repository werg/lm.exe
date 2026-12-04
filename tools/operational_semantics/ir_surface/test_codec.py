"""Exact tree compatibility checks for the shared IR text renderer."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))

from tinker_multimodal.pseudo_notation import FIELDS
from tinker_multimodal.pseudo_text import parse, render


class TextCodecTest(unittest.TestCase):
    def assert_round_trip(self, value):
        restored = parse(render(value))
        canonical = lambda obj: json.dumps(obj, sort_keys=True, allow_nan=False)
        self.assertEqual(canonical(restored), canonical(value))

    def test_all_shared_opcode_shapes(self):
        tree = {"format": "lm.pseudo/1", "body": [
            {"op": opcode, **{name: {"name": name} for name in fields}}
            for opcode, fields in FIELDS.items()
        ]}
        self.assert_round_trip(tree)

    def test_reserved_names_and_literal_containers(self):
        names = [*FIELDS, "list", "true", "false", "null", "$thing", "@", "&", "lm.pseudo/1", "", "é"]
        self.assert_round_trip([
            *names,
            *({"op": "get", "name": name} for name in names),
            *({"name": name} for name in names),
            *({"op": "literal", "value": [name, {"name": name}]} for name in names),
            {"`'\n": "😀\nline\t\\\"", "name": "\ud800", "control": "\u0000"},
            {"op": "get", "name": "binding", "extra": [False, True, None, 1, 1.0, -0.0]},
            {"op": "unknown", "value": {"op": "return", "value": {"op": "literal", "value": 2}}},
            {"format": "lm.pseudo/1", "body": [], "extension": ["function", {"op": "new_extension"}]},
        ])

    def test_bad_text_is_rejected(self):
        for text in ('$null', 'get(x,y)', 'unknown()', '[return,,@3]', '{key:foo,key:bar}', 'return(@1) junk',
                     'lm.pseudo/1 @true', '"unfinished', '@1e999'):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse(text)


if __name__ == "__main__":
    unittest.main()
