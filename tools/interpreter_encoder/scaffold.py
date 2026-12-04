#!/usr/bin/env python3
"""Measure a separate scaffolded pseudo-encoder protocol on the same panel."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from corpus import ROOT, encode_prompt, load_jsonl
from evaluate import apply, sample_jobs, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    gate = json.loads(args.gate.read_text())
    if gate.get("passed") is not True:
        raise ValueError("expected a passing checkpoint gate")
    public = load_jsonl(args.data / "public.jsonl")
    blind = load_jsonl(args.data / "blind.jsonl")
    skeleton = (ROOT / "pseudocode.js").read_text()
    for name in ("operands", "conditional"):
        skeleton, matches = re.subn(
            rf"(?<=const {name} = )function .*?\n  }};", f"REPLACE_{name.upper()};",
            skeleton, count=1, flags=re.DOTALL,
        )
        if matches != 1:
            raise ValueError(f"template missing {name}")
    prompt = encode_prompt("lm.pseudo/1", public).replace(
        "Return only source.", "Complete the interpreter skeleton below. "
        "Replace the two placeholders with function expressions and return the entire source module. "
        "The operands function constructs a closure over the left and right operand functions. "
        "The conditional function parses precedence level zero followed by an optional ternary. "
        "Keep reasoning brief and return only source.",
    ) + "\n\n" + skeleton
    path = args.data / "scaffold-sample.private.jsonl"
    if args.replay:
        sample = load_jsonl(path)[0]
        if (sample["prompt_sha256"] != hashlib.sha256(prompt.encode()).hexdigest()
                or sample["max_tokens"] != 6144):
            raise ValueError("recorded scaffold sample protocol mismatch")
    else:
        sample = sample_jobs(gate, [("encode/scaffolded-lm.pseudo/1", prompt, 6144)], path, 0.05)[
            "encode/scaffolded-lm.pseudo/1"
        ]
    source = sample.get("text", "")
    if source:
        values, digest, error = apply("lm.pseudo/1", source, blind)
    else:
        values, digest, error = [None] * len(blind), None, "no visible artifact"
    report = {
        "sampler": {key: gate[key] for key in ("model", "checkpoint")},
        "prompt_sha256": sample["prompt_sha256"],
        "tokens": sample.get("tokens"), "stop_reason": sample.get("stop_reason"),
        "artifact_digest": digest, "error": sample.get("error", error),
        **scores(blind, values),
    }
    (args.data / "scaffold-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))


if __name__ == "__main__":
    main()
