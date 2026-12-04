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
            (root/"work/value").write_bytes(b"\xff")
            (root/"work/value").chmod(0o640)
            os.symlink("work/value", root/"link")
            self.assertEqual(snapshot(root), [
                {"path":"link","type":"symlink","target":"work/value"},
                {"path":"work","mode":(root/"work").stat().st_mode & 0o777,"type":"dir"},
                {"path":"work/value","type":"file","mode":0o640,"base64":"/w=="}])
