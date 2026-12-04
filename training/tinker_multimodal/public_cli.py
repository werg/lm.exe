"""Materialize only the declared public native CLI inputs and observables."""
import base64
import json

from .transform_cli import guest_path


def materialize(root, cases):
    for index, case in enumerate(cases):
        folder = root / str(index)
        world = folder / "world"
        world.mkdir(parents=True)
        for directory in case.get("directories", []):
            (world / guest_path(directory)).mkdir(parents=True, exist_ok=True)
        for name, body in case.get("files", {}).items():
            dest = world / guest_path(name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(base64.b64decode(body, validate=True))
        (folder / "stdin").write_bytes(base64.b64decode(case.get("stdin", ""), validate=True))
        for stream in ("stdout", "stderr"):
            (folder / stream).write_bytes(base64.b64decode(case["expected"][stream], validate=True))
        metadata = {k: case.get(k, default) for k, default in (("argv", []), ("env", {}))}
        metadata["exit"] = case["expected"]["exit"]
        (folder / "case.json").write_text(json.dumps(metadata, ensure_ascii=True) + "\n")
