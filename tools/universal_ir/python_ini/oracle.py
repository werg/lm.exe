"""Run unmodified iniconfig inside the native filesystem sandbox."""

import json
import sys

sys.path.insert(0, "/source/src")
import iniconfig
from iniconfig._parse import parse_lines


def load(path, data=None):
    config = iniconfig.IniConfig(path, data)
    return [{"name": section.name, "line": config.lineof(section.name),
             "items": [{"name": name, "value": value, "line": section.lineof(name)}
                       for name, value in section.items()]} for section in config]


def lookup(path, data, section, name, fallback=None):
    return iniconfig.IniConfig(path, data).get(section, name, default=fallback)


operations = {"load": load, "lookup": lookup, "tokenize": lambda path, text: parse_lines(path, text.splitlines(True)),
              "iscommentline": iniconfig.iscommentline}
outcomes = []
for step in json.load(sys.stdin)["calls"]:
    try:
        outcomes.append({"return": operations[step["method"]](*step["args"])})
    except (iniconfig.ParseError, OSError) as exc:
        outcomes.append({"error": {"name": type(exc).__name__, "message": str(exc)}})
print(json.dumps(outcomes, allow_nan=False))
