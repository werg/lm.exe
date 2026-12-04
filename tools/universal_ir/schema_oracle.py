"""Run inside the isolated upstream Kaitai Python parser checkout."""
import enum
import importlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
spec = json.load(sys.stdin)
module = importlib.import_module(spec["module"])
parser = getattr(module, spec["class"])
value = parser.from_file("/input")
result = {}
for path in spec["fields"]:
    node = value
    for name in path.split("."):
        node = getattr(node, name)
    if isinstance(node, enum.Enum):
        node = node.value
    if isinstance(node, bytes):
        node = node.hex()
    result[path] = node
print(json.dumps(result, ensure_ascii=True))
