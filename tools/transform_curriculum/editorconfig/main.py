"""Resolve properties for a batch of editor filenames in the current project."""
import json
from pathlib import Path
import sys

from editorconfig import get_properties

print(json.dumps([get_properties(str(Path(name).resolve())) for name in json.load(sys.stdin)]))
