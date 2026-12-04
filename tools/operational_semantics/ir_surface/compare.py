#!/usr/bin/env python3
"""Compare model Apply from equivalent positional JSON and text IR payloads."""

import argparse
import fcntl
import json
from pathlib import Path
import sys

from measure import MODEL, ROOT, sampled_artifacts, serialize, sha, stable_tree

CURRICULUM = ROOT / "tools/interpreter_encoder/curriculum_gettext"
sys.path.insert(0, str(CURRICULUM))
from instructions import retain
from run import verify_split, write
from corpus import apply_prompt, load_jsonl
from evaluate import SYSTEM, scores
from tinker_js.canary_gate import require_passing_canary
from tinker_multimodal.pseudo_notation import module_document, module_reference, restore_module
from tinker_multimodal.pseudo_runner import run as run_pseudo
from tinker_multimodal.pseudo_text import parse, reference, render


def freeze(args):
    name, path, provenance = next(item for item in sampled_artifacts(args.runs) if item[0].startswith("gettext/"))
    ir = restore_module(json.loads(path.read_text()))
    payloads = {"positional_json": serialize(module_document(ir)), "shared_text": render(ir)}
    decoded = {"positional_json": restore_module(json.loads(payloads["positional_json"])),
               "shared_text": parse(payloads["shared_text"])}
    if any(stable_tree(value) != stable_tree(ir) for value in decoded.values()):
        raise ValueError("The matched Apply payloads differ in their shared tree")
    manifest = {
        "name": name, "source": str(path), "source_sha256": sha(path.read_bytes()), "encoder": provenance,
        "tree_sha256": sha(stable_tree(ir).encode()),
        "payload_sha256": {arm: sha(payload.encode()) for arm, payload in payloads.items()},
    }
    receipt = args.output / "frozen.json"
    if receipt.exists() and json.loads(receipt.read_text()) != manifest:
        raise ValueError("The frozen Apply comparison already uses another artifact")
    write(receipt, manifest)
    return payloads, decoded, manifest


def jobs_for(gate, payloads, blind, budget, effort):
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    model = gate["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model),
                                      tokenizer_utils.get_tokenizer(model))
    references = {"positional_json": module_reference(), "shared_text": reference()}
    jobs = []
    for program in blind:
        base_prompt = apply_prompt(program)
        for arm, payload in payloads.items():
            prompt = (
                base_prompt + "\n\nUse the frozen shared interpreter below as instructions. "
                "Read the representation and apply its exported function to the expression, counts and nplurals. "
                "Produce the resulting JSON array yourself.\n\n" + references[arm]
                + "\n\nFrozen interpreter\n" + payload
            )
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
            cap = budget - renderer.build_generation_prompt(messages, effort=effort).length
            if cap <= 0:
                raise ValueError(f"{arm} cannot fit the shared total token cap")
            jobs.append((f"{arm}/{program['id']}", prompt, cap))
    return jobs


def assess(records, blind, arms, budget):
    results = {}
    for arm in arms:
        predictions, observations = [], []
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "failures": 0}
        for program in blind:
            record = records[f"{arm}/{program['id']}"]
            if record["prompt_tokens"] + record["max_tokens"] != budget:
                raise ValueError("Actual sampler did not use the matched total cap")
            usage["prompt_tokens"] += record["prompt_tokens"]
            usage["completion_tokens"] += record.get("tokens", 0)
            usage["failures"] += int("text" not in record)
            try:
                predictions.append(json.loads(record.get("text", "")))
            except ValueError:
                predictions.append(None)
            observations.append({key: record[key] for key in ("job", "prompt_sha256", "prompt_tokens",
                                                                "tokens", "stop_reason", "error") if key in record})
        results[arm] = {**scores(blind, predictions), "usage": usage, "evidence": observations}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/ir-surface/gettext-apply")
    parser.add_argument("--gate", type=Path, default=ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--effort", type=float, default=0.05)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    gate = json.loads(args.gate.read_text())
    require_passing_canary(args.gate, model=MODEL, initial_checkpoint=None)
    with (args.output / "pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        payloads, decoded, artifact = freeze(args)
        upstream = args.runs / "interpreter-encoder"
        public = load_jsonl(upstream / "public.jsonl")
        blind = load_jsonl(upstream / "blind.jsonl")
        verify_split(public, blind)
        machine = {}
        for arm, ir in decoded.items():
            observations = [run_pseudo("apply-one", ir=ir, args=[row["expression"], row["counts"], row["nplurals"]])
                            for row in blind]
            machine[arm] = scores(blind, observations)
            if machine[arm]["passed_programs"] != len(blind):
                raise ValueError(f"{arm} machine control disagrees with native observations")
        controls = {"artifact": artifact, "separate_machine_execution": machine,
                    "blind_manifest_sha256": sha((upstream / "blind.jsonl").read_bytes())}
        write(args.output / "controls.json", controls)
        if args.check:
            return

        jobs = jobs_for(gate, payloads, blind, args.budget, args.effort)
        records = retain(gate, jobs, args.output / "samples.private.jsonl", args.effort, False)
        output = assess(records, blind, payloads, args.budget)
        report = {"checkpoint": gate["checkpoint"], "model": gate["model"], "effort": args.effort,
                  "total_token_cap_per_job": args.budget, **controls, "neural_apply": output}
        write(args.output / "report.json", report)
        print(serialize({arm: {"programs_passed": value["passed_programs"], "matched_counts": value["matched_counts"],
                               "usage": value["usage"]} for arm, value in output.items()}))


if __name__ == "__main__":
    main()
