"""Qualify the pinned two-module Tomli-W writer and its real output file."""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python_ini"))

from course import BASE, native, verify
from toml_lower import EXPECTED, MODULES, lower
from tinker_multimodal.pseudo_runner import run


def harvest(source, _authored):
    probe = native(source, {"calls": [{"method": "harvest", "args": []}]}, HERE / "toml_oracle.py")
    for test in probe["calls"]:
        ident = test["test"]
        provenance = {"tests/" + test["file"]: ident}
        if "failure" in test:
            yield {"id": ident, "calls": []}, provenance, lambda _obs: False
            continue
        def authored(obs, record=test):
            if obs["calls"] != record["expected"]:
                return False
            if record["written_file"] is None:
                return not obs["world"]
            return obs["world"] == [{"path": "test.toml", "type": "file", "mode": 0o644,
                                     "text": record["written_file"]}]
        yield {"id": ident, "calls": test["calls"]}, provenance, authored


def no_write(modules):
    source = MODULES["_writer.py"]
    start = source.index("function dump(path")
    stop = source.index("module.exports", start)
    writer = run("compile", source=source[:start] + "function dump() { return null; }\n" + source[stop:],
                 compactData=True)
    return {**modules, "tomli_w/_writer.py": writer}


TOML = {
    "name": "tomli-w", "revision": "19099125f32e7c491603e393263754262b356956", "repo": "hukkin/tomli-w",
    "directory": "tomli_w", "modules": EXPECTED,
    "oracle": HERE / "toml_oracle.py",
    "fixtures": ("tests/test_write_file.py", "tests/test_style.py", "tests/test_types.py"),
    "lower": lower, "harvest": harvest, "no_write_candidate": no_write,
    "public": {"test_dump", "test_newline_before_table", "test_tricky_keys", "test_multiline_in_aot",
               "test_array_of_short_tables", "test_tuple"},
    "effect": "toml_serialization_and_native_disk_writes",
    "prompt": (
        "Translate the Tomli-W runtime package into executable lm.pseudo/1, using the supplied CommonJS ABI. "
        "Keep original file paths as logical module IDs and append .ir.json for target files. Preserve the license. "
        "For this JSON boundary, support string-key mappings, strings, booleans, exactly representable integers, "
        "and arrays representing both lists and tuples. Encode ordered mappings with a $table property whose value is a list of [key, value] pairs. Preserve that order and the emitted TOML text. "
        "dumps(value, multiline=false) returns the encoded TOML. dump(path, value, multiline=false) writes the "
        "encoded UTF-8 bytes to the named working-directory file via fs and returns null."
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "tomli-w")
    parser.add_argument("--upstream", type=Path, default=BASE / "upstream/tomli-w")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    return verify(args.upstream, args.out, TOML)


if __name__ == "__main__":
    raise SystemExit(main())
