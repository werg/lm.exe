#!/usr/bin/env python3
"""Feed a frozen shared lm.pseudo/1 interpreter to downstream model Apply."""

import argparse
import fcntl
import json
from pathlib import Path

from run import ENCODER, ROOT, RUNGS, grade, sha, verify_split, write
from corpus import apply_prompt, load_jsonl, write_jsonl
from evaluate import SYSTEM, sample_jobs, scores
from tinker_js.canary_gate import require_passing_canary
from tinker_multimodal.pseudo_notation import module_document, module_reference, restore_module
from tinker_multimodal.pseudo_runner import run as run_pseudo


def compact_json(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def freeze(curriculum, public, public_sha, gate, output):
    report = json.loads((curriculum / "public-selection.json").read_text())
    if report["sampling"]["checkpoint"] != gate["checkpoint"] or report["public_rows_sha256"] != public_sha:
        raise ValueError("Public selection evidence does not match the checkpoint and source catalogs")
    source = (ENCODER / "pseudocode.js").read_text()
    origin = "deterministic_reference"
    chosen = None
    # Prefer the least assisted artifact that passes the public programs.
    # No blind score participates in selection.
    for rung in reversed(RUNGS):
        candidate = curriculum / f"{rung}.candidate.private.js"
        scored = report["rungs"].get(rung, {})
        if not candidate.is_file() or scored.get("public", {}).get("passed_programs") != len(public):
            continue
        proposed = candidate.read_text()
        if sha(proposed) == scored["candidate_source_sha256"] and grade(proposed, public)["passed_programs"] == len(public):
            source, origin, chosen = proposed, "sampled_reconstruction", rung
            break
    ir = run_pseudo("compile", source=source)
    document = module_document(ir)
    if restore_module(document) != ir:
        raise ValueError("Shared positional notation changed the encoded program")
    for row in public:
        result = run_pseudo("apply-one", ir=ir, args=[row["expression"], row["counts"], row["nplurals"]])
        if not isinstance(result, list) or not all(type(value) is int for value in result) or result != row["expected"]:
            raise ValueError("Frozen shared IR failed a public native-oracle case")
    payload = compact_json(document)
    manifest = {
        "origin": origin, "rung": chosen, "artifact_sha256": sha(payload), "encoder_source_sha256": sha(source),
        "model": gate["model"], "encoder_checkpoint": gate["checkpoint"],
        "encoder_prompt_tokens": report["rungs"][chosen]["prompt_tokens"] if chosen else None,
        "encoder_completion_tokens": report["rungs"][chosen]["completion_tokens"] if chosen else None,
        "public_verified_catalogs": len(public), "bytes": len(payload.encode()),
    }
    frozen_path = output / "frozen-interpreter.json"
    if frozen_path.exists() and json.loads(frozen_path.read_text()) != document:
        raise ValueError("Output directory already contains a different immutable interpreter")
    write(frozen_path, document)
    write(output / "encoder-identity.json", manifest)
    return ir, payload, manifest


def jobs_for(gate, blind, payload, effort, budget, visible):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.visible_channel import visible_prefix

    model = gate["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model),
                                      tokenizer_utils.get_tokenizer(model))
    prefix_len = len(visible_prefix(renderer, effort)) if visible else 0
    jobs = []
    for program in blind:
        id = program["id"]
        direct = apply_prompt(program)
        encoded = (
            direct + "\n\nUse this frozen shared interpreter as instructions. Read its positional "
            "instructions and interpret the query source and each input count yourself. "
            "Return only the JSON result array.\n\n" + module_reference()
            + "\n\nFrozen positional module\n" + payload
        )
        for arm, prompt in (("direct_no_ir", direct), ("frozen_shared_ir", encoded)):
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
            cap = budget - renderer.build_generation_prompt(messages, effort=effort).length - prefix_len
            if cap <= 0:
                raise ValueError(f"{arm} prefill exceeds the Apply budget")
            jobs.append((f"{arm}/{id}", prompt, cap))
    return jobs


def retain(gate, jobs, path, effort, visible):
    cached = {row["job"]: row for row in load_jsonl(path)} if path.exists() else {}
    records = {}
    for job, prompt, cap in jobs:
        old = cached.get(job, {})
        if (old.get("checkpoint") == gate["checkpoint"] and old.get("prompt_sha256") == sha(prompt)
                and old.get("effort") == effort and old.get("max_tokens") == cap
                and old.get("visible_mode") is visible and "text" in old):
            records[job] = old

    for attempt in range(2):
        missing = [job for job in jobs if job[0] not in records or "text" not in records[job[0]]]
        if not missing:
            break
        attempt_file = path.with_name(f"{path.stem}.attempt-{attempt + 1}.jsonl")
        fresh = sample_jobs(gate, missing, attempt_file, effort, visible_channel=visible)
        for job, record in fresh.items():
            previous = records.get(job, {})
            records[job] = {
                **record, "checkpoint": gate["checkpoint"], "effort": effort, "visible_mode": visible,
                "failed_attempts": int(previous.get("failed_attempts", 0)) + int(bool(record.get("error"))),
            }
        write_jsonl(path, [records[key] for key in sorted(records)])
    return records


def assess(records, blind):
    results = {}
    for arm in ("direct_no_ir", "frozen_shared_ir"):
        predictions = []
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "sampler_failures": 0}
        evidence = []
        for program in blind:
            record = records[f"{arm}/{program['id']}"]
            usage["prompt_tokens"] += record["prompt_tokens"]
            usage["completion_tokens"] += record.get("tokens", 0)
            usage["sampler_failures"] += int("text" not in record)
            try:
                predictions.append(json.loads(record.get("text", "")))
            except ValueError:
                predictions.append(None)
            evidence.append({"id": program["id"], "tokens": record.get("tokens"), "stop_reason": record.get("stop_reason"),
                             "error": record.get("error"), "prompt_sha256": record["prompt_sha256"]})
        results[arm] = {**scores(blind, predictions), "usage": usage, "evidence": evidence}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "runs/interpreter-encoder")
    parser.add_argument("--curriculum", type=Path, default=ROOT / "runs/interpreter-encoder-progressive-v2")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/interpreter-encoder-neural-ir")
    parser.add_argument("--gate", type=Path, default=ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")
    parser.add_argument("--effort", type=float, default=0.05)
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--visible-apply", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    gate = json.loads(args.gate.read_text())
    require_passing_canary(args.gate, model=gate["model"], initial_checkpoint=None)
    with (args.output / "pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        public_path = args.data / "public.jsonl"
        public = load_jsonl(public_path)
        ir, payload, encoder = freeze(args.curriculum, public, sha(public_path.read_text()), gate, args.output)
        blind = load_jsonl(args.data / "blind.jsonl")
        verify_split(public, blind)
        machine_results = []
        machine_failures = {}
        for row in blind:
            try:
                machine_results.append(run_pseudo("apply-one", ir=ir, args=[
                    row["expression"], row["counts"], row["nplurals"],
                ]))
            except Exception as error:
                machine_results.append(None)
                machine_failures[row["id"]] = type(error).__name__
        jobs = jobs_for(gate, blind, payload, args.effort, args.budget, args.visible_apply)
        records = retain(gate, jobs, args.output / "apply.private.jsonl", args.effort, args.visible_apply)
        if encoder["artifact_sha256"] != sha(payload):
            raise ValueError("Frozen interpreter changed between encoding and downstream Apply")
        results = assess(records, blind)
        write(args.output / "report.json", {
            "scope": "downstream model Apply using shared lm.pseudo/1 positional instructions",
            "checkpoint": gate["checkpoint"], "public_catalogs": len(public), "blind_catalogs": len(blind),
            "apply_token_budget_per_job": args.budget, "encoder": encoder,
            "apply_visible_channel": args.visible_apply,
            "separate_machine_execution_control": {**scores(blind, machine_results), "errors": machine_failures},
            "neural_apply": results,
        })
        print(json.dumps({arm: {"passed": value["passed_programs"], "matched_counts": value["matched_counts"], "usage": value["usage"]}
                          for arm, value in results.items()}), flush=True)


if __name__ == "__main__":
    main()
