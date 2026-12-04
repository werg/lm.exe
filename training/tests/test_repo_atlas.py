import json
from pathlib import Path
import tempfile
import unittest

from tinker_multimodal.repo_atlas import build
from tinker_multimodal.large_repo_env import _iter_workspace_files


class Atlas(unittest.TestCase):
    def test_components_and_signatures(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"a.py").write_text("import b\ndef start(x: int): return b.run(x)\n")
            (root/"b.py").write_text("import a\nimport leaf\ndef run(x): return x\n")
            (root/"leaf.py").write_text("def done(): pass\n")
            (root/"out.c").write_text('#include <installed.h>\nint main(void) {return 0;}\n')
            (root/"include").mkdir()
            (root/"include/installed.h").touch()
            (root/"app.js").write_text("const lib = require('./lib'); module.exports = lib;")
            (root/"lib.js").write_text("module.exports = function(x) { return x; };")
            (root/"index.ir.json").write_text(json.dumps({"format":"lm.pseudo/1","body":[
                {"op":"function","name":"read","params":[{"name":"bytes"}],"body":{"op":"block","body":[]}}]}))
            (root/"wrapped.js.ir.json").write_text(json.dumps({
                "format": "lm.pseudo/1", "notation": "positional", "body": [
                    ["expression", ["call", ["get", "require"], [["literal", "pack"]]]],
                ],
            }))
            (root/"pack").mkdir()
            (root/"pack/index.js.ir.json").write_text(json.dumps({"format": "lm.pseudo/1", "body": []}))
            data = build(_iter_workspace_files(root), ["include"])
            cards = data["cards"]
            self.assertEqual(cards["a.py"]["component"], cards["b.py"]["component"])
            self.assertLess(cards["leaf.py"]["component"], cards["a.py"]["component"])
            self.assertIn("include/installed.h", cards["out.c"]["imports"])
            self.assertEqual(cards["app.js"]["imports"], ["lib.js"])
            self.assertIn("read(bytes)", cards["index.ir.json"]["signatures"])
            self.assertEqual(cards["wrapped.js.ir.json"]["imports"], ["pack/index.js.ir.json"])
            self.assertLess(cards["pack/index.js.ir.json"]["component"],
                            cards["wrapped.js.ir.json"]["component"])
