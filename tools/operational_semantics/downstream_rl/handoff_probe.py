#!/usr/bin/env python3
"""Replay one held path-root case with an actual producer and two frozen executors."""

import argparse
from collections import Counter
import json
from pathlib import Path

from alternating import MODEL, ROOT, digest, file_digest, rows, write
from alternating_crossplay import capture_predictions, evaluate, freeze_cases, frozen_sampler, observation_verdict
from handoff import HELD, held_rows
from handoff import decode_sample, frozen_write, producer_prompt
from tinker_multimodal.encoder_downstream import executor_prompt
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.pseudo_runner import run
from tinker_multimodal.round1_mastery import wire


CASE = "bulk-package/path-root/0c1d4b8db4d7f0b352fc"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--sample-limit", type=int, default=0)
    parser.add_argument("--sample-executor", choices=("current", "anchor"))
    args = parser.parse_args()
    if not 0 <= args.sample_limit <= 4:
        parser.error("the focused diagnostic allows zero through four new requests")
    args.out.mkdir(exist_ok=True, parents=True)
    anchor, = [case for case in held_rows(HELD) if case["id"] == CASE]
    cases = freeze_cases([anchor], {})
    case = cases[CASE]
    sources, entry = case["sources"], case["entry"]
    captured = json.loads(args.capture.read_bytes())
    request, response = captured["request"], captured["capture"]
    form = request["form"]
    if (request["source_sha256"] != digest(sources) or request["held_sha256"] != file_digest(HELD)
            or request["split"] != "heldout" or request["package_id"] != case["package_id"]
            or request["prompt"] != producer_prompt(sources, entry, form)
            or request["prompt_sha256"] != digest(request["prompt"]) or captured["entry"] != entry
            or response["request_sha256"] != digest(request) or response["response_sha256"] != digest(response["reply"])):
        raise ValueError("the held package capture does not bind this native source")
    producer = frozen_sampler(request["checkpoint"])
    modules = decode_sample(response, sources, form)
    if modules != captured["modules"]:
        raise ValueError("the held artifact differs from its sampled producer output")

    # Real upstream path matching and type checks stay in place. Only the
    # successful-match return is rerouted from the captured root to its input.
    binding = "return match[0];"
    if sources[entry].count(binding) != 1:
        raise ValueError("held path-root source binding changed")
    modified = {**sources, entry: sources[entry].replace(binding, "return filepath;")}
    control = {name: run("compile", source=text, compactData=True) for name, text in modified.items()}
    altered, _ = execute("native", modified, entry, case["fixture"])
    repeated, _ = execute("native", modified, entry, case["fixture"])
    if (not observation_verdict(altered, wire(repeated))["passed"]
            or observation_verdict(case["native"], wire(altered))["passed"]):
        raise ValueError("the path-root return control does not distinguish the native worlds")

    executors = {"current": frozen_sampler(args.current), "anchor": "base:" + args.model}
    if executors["current"] == executors["anchor"]:
        raise ValueError("held pilot needs distinct frozen executors")
    pending, runtime = {}, {}
    for arm, ir in (("current", modules), ("wrong", control)):
        machine, _ = execute("pseudo", ir, entry, case["fixture"])
        if arm == "wrong" and not observation_verdict(altered, wire(machine))["passed"]:
            raise ValueError("the changed artifact disagrees with the changed native oracle")
        runtime[CASE, arm] = (machine, observation_verdict(case["native"], wire(machine)))
        prompt = executor_prompt(ir, entry, case["fixture"])
        for role, checkpoint in executors.items():
            pending[CASE, arm, role] = {
                "case_id": CASE, "native_sha256": case["native_sha256"], "encoder": arm, "executor": role,
                "executor_checkpoint": checkpoint, "encoder_checkpoint": producer if arm == "current" else None,
                "artifact_sha256": digest({"entry": entry, "modules": ir}), "prompt_sha256": digest(prompt),
                "prompt": prompt,
            }
    frozen_write(args.out / "requests.private.json", list(pending.values()))
    evidence_path = args.out / "replies.private.jsonl"
    evidence = rows(evidence_path) if evidence_path.is_file() else []
    evaluate(cases, pending, runtime, evidence)
    if args.sample_limit:
        selected = {handle for handle in pending if not args.sample_executor or handle[2] == args.sample_executor}
        evidence = capture_predictions(pending, evidence_path, evidence, model=args.model, limit=args.sample_limit,
                                       cap=192, protocol_path=args.out / "sampling-protocol.json", selected=selected)
    result = evaluate(cases, pending, runtime, evidence)
    receipt = {"producer_checkpoint": producer, "producer_capture_sha256": file_digest(args.capture),
               "executors": executors, "held_sha256": file_digest(HELD), "request_sha256": digest(list(pending.values())),
               "reference_native_sha256": digest(case["native"]), "altered_native_sha256": digest(altered),
               "sampled_predictions": len(evidence), "statuses": dict(Counter(r["status"] for r in evidence)), **result}
    write(args.out / "report.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
