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
