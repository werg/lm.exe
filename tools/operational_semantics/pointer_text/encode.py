"""Generate a whole JSON Pointer interpreter directly in the shared IR text notation."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural_interpreter import (
    ROOT,
    canonical,
    cases,
    install,
    key,
    load,
    save,
    sample_jobs,
)
from tinker_multimodal.pseudo_runner import apply_arguments
from tinker_multimodal.pseudo_text import parse, reference, render
from tinker_multimodal.semantic_json import observation

OUT = ROOT / "runs/pointer-text-encode"


def correct(value, expected):
    return "value" in value and observation(
        canonical(value["value"]).encode()
    ) == observation(expected.encode())


def collect(gate, jobs, folder):
    folder.mkdir(parents=True, exist_ok=True)
    identity = key([gate["model"], gate["checkpoint"], jobs, 0.0, True])
    marker = folder / "protocol"
    if marker.exists() and marker.read_text() != identity:
        raise ValueError("sampling protocol changed")
    save(marker, identity)
    path = folder / "samples.private.jsonl"
    samples = {}
    for file in (folder / "partial.private.jsonl", path):
        if file.is_file():
            samples.update({s["job"]: s for s in load(file) if "text" in s})
    missing = [j for j in jobs if j[0] not in samples]
    if missing:
        samples.update(
            sample_jobs(
                gate,
                missing,
                folder / "partial.private.jsonl",
                0.0,
                visible_channel=True,
            )
        )
    save(path, "".join(json.dumps(s) + "\n" for s in samples.values()))
    for name, q, _ in jobs:
        if samples[name]["prompt_sha256"] != hashlib.sha256(q.encode()).hexdigest():
            raise ValueError("recovered a sample from a different prompt")
    return samples


def sample_module(out, gate):
    public = [r for r in cases(ROOT / "runs", "train") if r["language"] == "pointer"]
    witnesses = sorted(public, key=lambda r: len(canonical(r["args"])))[:3]
    task = (
        "Encode the resolving, percent-free local JSON Pointer language as an entire interpreter. "
        "Return a complete executable module written directly in the lm.pseudo/1 text syntax below. "
        "Its caller will pass (reference,document); it needs your actual reusable instructions. "
        "Remove the initial '#/', split on '/', unescape ~1 to slash and then ~0 to tilde in every token, "
        "and read the corresponding array index or object property, preserving the value type.\n"
        + reference()
        + "\nThe module body is a list of statements. An export statement has form "
        'expression(assign("=",member($module,@exports),function(null,false,[&reference,&document],block(STATEMENTS)),false)). '
        "Method invocation is call(member(RECEIVER,@method),[ARGS]). declare(let,[{binding:&x,value:EXPR}]) "
        "binds a variable. An ordinary assignment expression needs an expression(...) statement. "
        "forOf(const,&token,ITERABLE,block(STATEMENTS)) binds each element in order. "
        "The public programs, inputs and outputs below come from a pinned OpenAPI repository.\n"
        + canonical(
            [
                {"arguments": c["args"], "output": json.loads(c["gold"])}
                for c in witnesses
            ]
        )
    )
    q = task
    report = []
    for attempt in range(3):
        name = f"encode-{attempt}"
        sampled = collect(gate, [(name, q, 1536)], out / name)[name]
        entry = {
            k: sampled.get(k)
            for k in ("prompt_sha256", "prompt_tokens", "tokens", "stop_reason")
        }
        if "error" in sampled:
            raise RuntimeError(sampled["error"])
        try:
            if sampled["stop_reason"] != "stop":
                raise ValueError("incomplete response")
            ir = parse(sampled["text"])
            if (
                not isinstance(ir, dict)
                or ir.get("format") != "lm.pseudo/1"
                or not ir.get("body")
            ):
                raise ValueError("expected complete module")
            values = apply_arguments(ir, [r["args"] for r in public])
            first = None
            scores = []
            for r, value in zip(public, values, strict=True):
                scores.append(correct(value, r["gold"]))
                if not scores[-1] and first is None:
                    first = {
                        "arguments": r["args"],
                        "expected": json.loads(r["gold"]),
                        "observed": value,
                    }
            entry.update(passed=sum(scores), total=len(public))
            if all(scores):
                handle = install(
                    out,
                    "whole-pointer-text",
                    ir,
                    {
                        "checkpoint": gate["checkpoint"],
                        "attempt": attempt,
                        "prompt_sha256": sampled["prompt_sha256"],
                        "public_passed": len(public),
                    },
                )
                save(out / "qualified.json", json.dumps(handle, indent=2))
                save(out / "qualified.ir.txt", render(ir))
                report.append(entry)
                save(out / "encoding.json", json.dumps(report, indent=2))
                return
            feedback = canonical(first)
        except (ValueError, TypeError, KeyError, RecursionError) as error:
            feedback = str(error)
        entry["public_feedback"] = feedback[:1600]
        report.append(entry)
        save(out / "encoding.json", json.dumps(report, indent=2))
        q = (
            task
            + "\nPrevious response:\n"
            + sampled["text"][:5000]
            + "\nPublic feedback:\n"
            + feedback[:1600]
            + "\nReturn a corrected complete module."
        )
    print("No public-qualified module", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    gate = json.loads(
        (ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes()
    )
    if not gate["passed"]:
        raise ValueError("checkpoint failed canary")
    sample_module(args.out, gate)


if __name__ == "__main__":
    main()
