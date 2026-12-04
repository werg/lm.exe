import hashlib
import unittest

from tinker_multimodal.pseudo_notation import pack, unpack, module_document, restore_module
from tinker_js.likelihood_opsd_rl import build_privileged_hint_text


class ReferenceIR(unittest.TestCase):
    def test_roundtrip_reserved_strings_and_optional_fields(self):
        for value in (["list", "literal"], ["get", "x"], {"op":"literal", "value":["get", 2]},
                      {"op":"return", "value":None}, {"op":"return", "value":None,"extra":False}):
            self.assertEqual(value, unpack(pack(value)))

    def test_compact_module_is_distinct_from_expanded_literal_arrays(self):
        ir = {"format":"lm.pseudo/1","body":[{"op":"literal","value":["get","k"]}]}
        self.assertEqual(restore_module(ir),ir)
        self.assertEqual(restore_module(module_document(ir)),ir)
        with self.assertRaises(ValueError):
            restore_module({"format":"lm.pseudo/1","notation":"positional","body":[["member",0]]})

    def test_teacher_only_and_entire(self):
        text = '{"body":[["return",["literal",5]]],"format":"lm.pseudo/1"}'
        proof = {"format":"lm.pseudo/1-positional", "notation":text, "sha256":hashlib.sha256(text.encode()).hexdigest()}
        def hint(split, proof, budget=4000):
            return build_privileged_hint_text([], turn_msg_index=0, row={"split":split, "verified_pseudo_scaffold":proof},
                                              max_hint_chars=budget)
        self.assertIn(text, hint("train", proof))
        self.assertNotIn(text, hint("train", proof, 8))
        self.assertNotIn(text, hint("dev", proof))
        self.assertNotIn(text, hint("train", {**proof, "sha256":"changed"}))
