import unittest
from tinker_multimodal.semantic_json import observation


class SemanticJSON(unittest.TestCase):
    def test_numeric_boolean_and_object_semantics(self):
        self.assertEqual(observation(b'{"x":0,"y":1.00}'), observation(b' { "y":1e0, "x":-0 } '))
        self.assertNotEqual(observation(b'0'), observation(b'false'))
        self.assertNotEqual(observation(b'9007199254740993'), observation(b'9007199254740992'))
        self.assertNotEqual(observation(b'[0,1]'), observation(b'[1,0]'))
        for malformed in (b'{"x":1,"x":1}', b'NaN', b'Infinity', b'{}{}'):
            with self.assertRaises(ValueError):
                observation(malformed)
