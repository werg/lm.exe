#!/usr/bin/env python3
"""Measure reversible text and existing JSON for actual sampled shared IR."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))

from tinker_multimodal.pseudo_notation import module_document, module_reference, restore_module
from tinker_multimodal.pseudo_text import parse, reference, render

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def serialize(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def stable_tree(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def sampled_artifacts(runs):
    shared = runs / "neural-interpreter-apply"
    frozen = json.loads((shared / "frozen-encoders.json").read_text())
    for name in ("jq/qualified", "jq/alternative", "pointer/qualified"):
        entry = frozen[name]
        path = shared / "ir" / (entry["sha256"] + ".json")
        if sha(path.read_bytes()) != entry["sha256"]:
            raise ValueError(f"{name} failed its frozen artifact content check")
        yield name, path, entry["encoder"]
    gettext = runs / "interpreter-encoder-neural-ir"
    entry = json.loads((gettext / "encoder-identity.json").read_text())
    path = gettext / "frozen-interpreter.json"
    if sha(serialize(json.loads(path.read_text())).encode()) != entry["artifact_sha256"]:
        raise ValueError("gettext failed its frozen artifact content check")
    yield "gettext/semantics", path, entry


def measurements(runs, out):
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(MODEL)
    token_count = lambda value: len(tokenizer.encode(value, add_special_tokens=False))
    overhead = {"positional_json": token_count(module_reference()), "shared_text": token_count(reference())}
    results = {}
    out.mkdir(parents=True, exist_ok=True)
    for name, path, encoder in sampled_artifacts(runs):
        original = restore_module(json.loads(path.read_text()))
        data = {"expanded_json": serialize(original), "positional_json": serialize(module_document(original)),
                "shared_text": render(original)}
        if stable_tree(parse(data["shared_text"])) != stable_tree(original):
            raise ValueError(f"{name} failed exact tree equality")
        if stable_tree(restore_module(json.loads(data["positional_json"]))) != stable_tree(original):
            raise ValueError(f"{name} failed positional JSON equality")
        handle = name.replace("/", "-") + ".ir.txt"
        (out / handle).write_text(data["shared_text"])
        results[name] = {
            "source": str(path), "source_sha256": sha(path.read_bytes()), "encoder": encoder,
            "expanded_tree_sha256": sha(stable_tree(original).encode()), "surface_path": handle,
            "surface_sha256": sha(data["shared_text"].encode()), "exact_roundtrip": True,
            "measurements": {key: {"bytes": len(text.encode()), "tokens": token_count(text),
                                   "tokens_with_reference": token_count(text) + overhead.get(key, 0)}
                             for key, text in data.items()},
        }
    report = {"tokenizer_model": MODEL, "reference_tokens": overhead, "artifacts": results}
    (out / "measurements.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, evidence in results.items():
        print(name, {key: row["tokens"] for key, row in evidence["measurements"].items()})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/ir-surface")
    args = parser.parse_args()
    measurements(args.runs, args.output)


if __name__ == "__main__":
    main()
