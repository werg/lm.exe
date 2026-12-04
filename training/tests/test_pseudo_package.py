import os
from pathlib import Path
import tempfile
import unittest

from tinker_multimodal.pseudo_package import snapshot


class ExternalWorld(unittest.TestCase):
    def test_bytes_modes_and_symbolic_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"work").mkdir()
            (root/"work").chmod(0o1750)
            (root/"work/value").write_bytes(b"\xff")
            (root/"work/value").chmod(0o640)
            os.symlink("work/value", root/"link")
            self.assertEqual(snapshot(root), [
                {"path":"link","type":"symlink","target":"work/value"},
                {"path":"work","mode":0o1750,"type":"dir"},
                {"path":"work/value","type":"file","mode":0o640,"base64":"/w=="}])

    def test_date_result_type_and_import_trace(self):
        from tinker_multimodal.pseudo_package import execute
        from tinker_multimodal.pseudo_runner import run

        sources = {
            "entry.js": "module.exports = { keep: require('./helper'), plain: () => ({$dateUtc: 42}) };",
            "helper.js": "module.exports = value => value;",
        }
        modules = {name: run("compile", source=body) for name, body in sources.items()}
        expected = [{"return": {"$dateUtc": milliseconds}} for milliseconds in (123456789, None)]
        fixture = {"calls": [
            {"method": "keep", "args": [item["return"]], "returnType": "date"} for item in expected
        ]}
        fixture["calls"].append({"method": "keep", "args": [[{"when": {"$dateUtc": 42}}]],
                                 "returnType": "json-with-dates"})
        fixture["calls"].append({"method": "keep", "args": [{"$dateUtc": 42}]})
        fixture["calls"].append({"method": "plain", "args": [], "returnType": "json-with-dates"})
        expected.extend([{"return": [{"when": {"$dateUtc": 42}}]}, {"return": {}},
                         {"error": {"name": "TypeError", "message": "Reserved Date observation key"}}])
        for engine, files in [("native", sources), ("pseudo", modules)]:
            init = {}
            observed, _ = execute(engine, files, "entry.js", fixture, initialization=init)
            self.assertEqual(observed["calls"], expected)
            self.assertEqual(init, {"modules": ["entry.js", "helper.js"], "exports": ["keep", "plain"]})
