import base64
import json
import unittest

from public_example import byte_preview, manifest_digest, public_example


def encoded(data):
    return base64.b64encode(data).decode("ascii")


class PublicExample(unittest.TestCase):
    def test_text_and_binary_prefixes_preserve_byte_boundaries(self):
        self.assertEqual(byte_preview(encoded("a☃b".encode()), 3),
                         {"text": "a", "shown_bytes": 1, "total_bytes": 5})
        self.assertEqual(byte_preview(encoded(b"a\x00b"), 2),
                         {"hex": "6100", "shown_bytes": 2, "total_bytes": 3})
        self.assertEqual(byte_preview(""), {"text": ""})

    def test_disclose_only_mounted_public_inputs_and_verified_manifest(self):
        manifest = [["output", 0o100755, "file", "abc"]]
        expected = {"exit": 0, "stdout": encoded(b"done\n"), "stderr": "",
                    "world_sha256": manifest_digest(manifest)}
        case = {"expected": expected, "files": {"input": encoded(b"hello")},
                "public_world_manifest": manifest}
        verifier = {"public_cases": [case], "private_cases": ["concealed-sentinel"]}
        row = {"verifier": verifier}
        self.assertEqual(public_example(row), "")
        verifier["expose_public_cli_worlds"] = True
        text = public_example(row)
        self.assertNotIn("concealed-sentinel", text)
        example = json.loads(text.split("\n", 1)[1])
        self.assertEqual(example["input_file_examples"], [{"path": "input", "text": "hello"}])
        self.assertEqual(example["stdout"], {"text": "done\n"})
        self.assertEqual(example["expected_created_files"],
                         {"count": 1, "examples": [{"path": "output", "mode": "0o755"}]})
        self.assertEqual(example["expected_removed_files"]["examples"], ["input"])
        expected["world_sha256"] = "stale"
        self.assertNotIn("expected_created_files", public_example(row))

    def test_normal_and_error_cases_both_visible_at_original_mounts(self):
        def case(stdin, code):
            return {"stdin": encoded(stdin), "expected": {"exit": code, "stdout": "", "stderr": ""}}

        verifier = {"expose_public_cli_worlds": True, "public_cases": [
            case(b"not valid", 2), case(b"?", 2), case(b"abc", 0), case(b"", 0)]}
        packets = [json.loads(line) for line in public_example({"verifier": verifier}).splitlines()
                   if line.startswith("{")]
        self.assertEqual([(p["fixture"], p["exit"], p["stdin"]["text"]) for p in packets],
                         [("/public/2", 0, "abc"), ("/public/1", 2, "?")])
