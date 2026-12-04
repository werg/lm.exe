"""Record exact input calls from upstream Tomli-W tests and replay in a fresh world."""

import json
import os
from pathlib import Path
import runpy
import sys
import tomllib

sys.path.insert(0, "/source")
import tomli_w

dump = tomli_w.dump
dumps = tomli_w.dumps


def to_file(path, data, multiline=False):
    with open(path, "wb") as stream:
        return dump(data, stream, multiline_strings=multiline)


def encode(value):
    if isinstance(value, dict):
        return {"$table": [[key, encode(item)] for key, item in value.items()]}
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    return value


def decode(value):
    if isinstance(value, dict):
        return {key: decode(item) for key, item in value["$table"]}
    if isinstance(value, list):
        return [decode(item) for item in value]
    return value


def harvest():
    sys.modules["tomli"] = tomllib
    results = []
    for filename in ("test_write_file.py", "test_style.py", "test_types.py"):
        tests = runpy.run_path(f"/source/tests/{filename}")
        for name, test in tests.items():
            if not name.startswith("test_") or name == "test_decimal":
                continue
            calls = []
            expected = []

            def record_dumps(obj, *, multiline_strings=False):
                calls.append({"method": "dumps", "args": [encode(obj), multiline_strings]})
                result = dumps(obj, multiline_strings=multiline_strings)
                expected.append({"return": result})
                return result

            def record_dump(obj, fp, *, multiline_strings=False):
                calls.append({"method": "dump", "args": [Path(fp.name).name, encode(obj), multiline_strings]})
                result = dump(obj, fp, multiline_strings=multiline_strings)
                expected.append({"return": result})
                return result

            tomli_w.dumps = record_dumps
            tomli_w.dump = record_dump
            file_bytes = None
            try:
                if filename == "test_write_file.py":
                    test(Path.cwd())
                    file_bytes = Path("test.toml").read_text()
                else:
                    test()
                results.append({"test": name, "file": filename, "calls": calls, "expected": expected,
                                "written_file": file_bytes})
            except (AssertionError, ValueError, TypeError, OSError) as exc:
                results.append({"test": name, "file": filename, "failure": str(exc) or type(exc).__name__})
    return results


os.umask(0o022)
request = json.load(sys.stdin)["calls"]
if request == [{"method": "harvest", "args": []}]:
    values = harvest()
else:
    values = []
    for call in request:
        try:
            if call["method"] == "dump":
                path, data, multiline = call["args"]
                result = to_file(path, decode(data), multiline)
            else:
                data, multiline = call["args"]
                result = dumps(decode(data), multiline_strings=multiline)
            values.append({"return": result})
        except (ValueError, TypeError, OSError) as exc:
            values.append({"error": {"name": type(exc).__name__, "message": str(exc)}})
print(json.dumps(values, ensure_ascii=False, allow_nan=False))
