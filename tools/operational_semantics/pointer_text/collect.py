"""Harvest local pointer reads with upstream assertions from the JSON Patch conformance suite."""

import argparse
import ctypes
import ctypes.util
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess

import jsonpointer

ROOT = Path(__file__).resolve().parents[3]
PIN = "2a928f9044aad35c74e2788d498bcf2c6b91adea"
REPO = "json-patch/json-patch-tests"


class JsonC:
    def __init__(self):
        self.lib = ctypes.CDLL(ctypes.util.find_library("json-c"))
        addr, string, integer = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
        for name, result, arguments in [
            ("json_tokener_parse", addr, [string]),
            ("json_pointer_get", integer, [addr, string, ctypes.POINTER(addr)]),
            ("json_object_to_json_string_ext", string, [addr, integer]),
            ("json_object_put", integer, [addr]),
            ("json_c_version", string, []),
        ]:
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = arguments, result

    def resolve(self, document, path):
        root = self.lib.json_tokener_parse(
            json.dumps(document, allow_nan=False).encode()
        )
        value = ctypes.c_void_p()
        try:
            if self.lib.json_pointer_get(root, path.encode(), ctypes.byref(value)):
                raise ValueError(f"unresolved native pointer {path!r}")
            return json.loads(self.lib.json_object_to_json_string_ext(value, 0))
        finally:
            self.lib.json_object_put(root)


def canonical(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=ROOT / "runs/transform-sources/json-patch-tests"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "runs/json-patch-pointer-panel"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lib = JsonC()
    pins, unique, errors = {}, {}, []
    for path in ["README.md", "package.json", "spec_tests.json", "tests.json"]:
        data = subprocess.check_output(
            ["git", "-C", args.repo, "show", f"{PIN}:{path}"]
        )
        pins[path] = hashlib.sha256(data).hexdigest()
        if path == "README.md":
            (args.out / "upstream-notice.md").write_bytes(data)
        if path not in {"spec_tests.json", "tests.json"}:
            continue
        for index, fixture in enumerate(json.loads(data)):
            if (
                fixture.get("disabled")
                or "error" in fixture
                or "expected" not in fixture
            ):
                continue
            doc = fixture["doc"]
            for op_index, op in enumerate(fixture["patch"]):
                if op["op"] != "test":
                    break  # Only unchanged initial documents can support this read.
                pointer = op["path"]
                if not pointer.startswith("/") or "%" in pointer:
                    continue
                try:
                    native = lib.resolve(doc, pointer)
                    peer = jsonpointer.resolve_pointer(doc, pointer)
                    if len({canonical(v) for v in (native, peer, op["value"])}) != 1:
                        raise ValueError(
                            "two native runtimes and upstream assertion disagree"
                        )
                    args_tuple = ["#" + pointer, doc]
                    unique.setdefault(
                        canonical(args_tuple),
                        {
                            "id": f"{path}/{index}/{op_index}",
                            "split": "dev",
                            "args": args_tuple,
                            "expected": native,
                            "oss_repo": REPO,
                            "oss_commit": PIN,
                            "oss_license": "Apache-2.0",
                            "fixture_sha256": pins[path],
                        },
                    )
                except (ValueError, jsonpointer.JsonPointerException) as exc:
                    errors.append(
                        {
                            "fixture": path,
                            "index": index,
                            "op": op_index,
                            "error": str(exc),
                        }
                    )
    panel = list(unique.values())
    text = "".join(canonical(r) + "\n" for r in panel)
    (args.out / "dev.private.jsonl").write_text(text)
    report = {
        "repo": REPO,
        "revision": PIN,
        "license": "Apache-2.0",
        "files": pins,
        "native": {
            "json-c": lib.lib.json_c_version().decode(),
            "jsonpointer": importlib.metadata.version("jsonpointer"),
        },
        "distinct_inputs": len(panel),
        "errors": errors,
        "panel_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "paths": [r["args"][0] for r in panel],
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(panel), "upstream test operands;", len(errors), "errors")
    if errors or not panel:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
