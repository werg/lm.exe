"""Replay a previously frozen encoded interpreter and test the escape-order distinction."""

import copy
import hashlib
import json
from pathlib import Path

from encode import ROOT, correct
from tinker_multimodal.pseudo_notation import restore_module
from tinker_multimodal.pseudo_runner import apply_arguments

HERE = Path(__file__).parent
ARTIFACT = "8bf70f4fbd5e087c5ba50d29e05f675726e347e8b707f5f22755adc20c3ef134"


def main():
    report = json.loads((HERE / "native.json").read_bytes())
    raw = (HERE / "dev/queries.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != report["panel_sha256"]:
        raise ValueError("native panel changed")
    panel = [json.loads(line) for line in raw.splitlines()]
    saved = (HERE / "dev/interpreter.ir.json").read_bytes()
    if hashlib.sha256(saved).hexdigest() != ARTIFACT:
        raise ValueError("encoded module changed")
    ir = restore_module(json.loads(saved))
    mutation = copy.deepcopy(ir)
    decode = next(
        b["value"]
        for decl in mutation["body"]
        if decl["op"] == "declare"
        for b in decl["bindings"]
        if b["binding"] == {"name": "decode"}
    )
    outer = decode["body"]["body"][0]["value"]
    inner = outer["callee"]["object"]
    if [node["args"][0]["pattern"] for node in (inner, outer)] != ["~1", "~0"]:
        raise ValueError("escape decoding instructions changed")
    inner["args"], outer["args"] = outer["args"], inner["args"]
    results = {}
    for version, module in (("encoded", ir), ("reversed_escape_order", mutation)):
        outcomes = apply_arguments(module, [r["args"] for r in panel])
        mismatches = [
            r["id"]
            for r, v in zip(panel, outcomes, strict=True)
            if not correct(v, json.dumps(r["expected"]))
        ]
        results[version] = {
            "passed": len(panel) - len(mismatches),
            "total": len(panel),
            "mismatches": mismatches,
        }
    result = {
        "native_panel_sha256": report["panel_sha256"],
        "artifact": ARTIFACT,
        "results": results,
    }
    print(json.dumps(result, indent=2))
    if (
        results["encoded"]["mismatches"]
        or not results["reversed_escape_order"]["mismatches"]
    ):
        raise ValueError("native or discrimination control failed")


if __name__ == "__main__":
    main()
