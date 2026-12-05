"""Small adapters for upstream CEL-Python and the Rust Starlark evaluator."""

from hashlib import sha256
from importlib.metadata import distribution
import json
import sys

from celpy import Environment, celtypes
import starlark


def observe(language, programs):
    results = []
    cel = Environment()
    for program in programs:
        try:
            if language == "cel":
                value = cel.program(cel.compile(program)).evaluate({})
                if isinstance(value, celtypes.BoolType):
                    value = bool(value)
            else:
                value = starlark.eval(
                    starlark.Module(), starlark.parse("query.star", program), starlark.Globals.standard()
                )
            results.append({"value": value})
        except Exception as error:
            results.append({"error": type(error).__name__})
    return results


if __name__ == "__main__":
    if sys.argv[1] == "--fingerprint":
        fingerprints = {}
        for package in ("cel-python", "starlark-pyo3", "lark"):
            installed = distribution(package)
            parts = {
                str(f): sha256(installed.locate_file(f).read_bytes()).hexdigest()
                for f in installed.files
                if f.suffix in (".py", ".so", ".lark")
            }
            fingerprints[package] = {
                "version": installed.version,
                "contents_sha256": sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest(),
            }
        print(json.dumps(fingerprints))
    else:
        print(json.dumps(observe(sys.argv[1], json.load(sys.stdin)), allow_nan=False))
