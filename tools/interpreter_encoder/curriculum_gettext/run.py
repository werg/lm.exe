#!/usr/bin/env python3
"""Withdraw a verified gettext interpreter in stages and score Apply on unseen catalogs."""

import argparse
import fcntl
import gettext
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ENCODER = Path(__file__).resolve().parents[1]
ROOT = ENCODER.parents[1]
sys.path.insert(0, str(ENCODER))
sys.path.insert(0, str(ROOT / "training"))

from corpus import PROBE, encode_prompt, load_jsonl, write_jsonl
from evaluate import SYSTEM, apply, sample_jobs, scores
from tinker_js.canary_gate import require_passing_canary

FORMAT = "lm.pseudo/1"
SLOTS = {
    "conditional": (0, "Parse a conditional expression with lazy, right-associative branching."),
    "operands": (3, "Combine two evaluator functions under a binary operator."),
    "atom": (0, "Parse an operand or a unary expression."),
    "chain": (2, "Accumulate a binary-operator precedence level from a left evaluator."),
    "expression": (1, "Enter a binary precedence level or parse an atomic operand."),
}
RUNGS = {
    "conditional": ("conditional",),
    "semantics": ("conditional", "operands"),
    "parser": tuple(SLOTS),
    "full": (),
}
NEGATIVES = {
    "conditional": "function () { return expression(0); }",
    "semantics": "function (op, left, right) { return left; }",
    "parser": "function () { take(); return function () { return 0; }; }",
}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def mask(source, names):
    fragments = {}
    for name in names:
        pattern = re.compile(rf"^(  const {name} = )(function[^\n]*\n.*?^  \}})(;)$", re.M | re.S)
        found, = pattern.findall(source)
        fragments[name] = found[1]
        source, count = pattern.subn(rf"\1MISSING_{name}\3", source)
        if count != 1:
            raise ValueError(f"{name} must identify exactly one immutable scaffold slot")
    return source, fragments


def reconstruct(skeleton, names, fragments):
    if not isinstance(fragments, dict) or set(fragments) != set(names):
        raise ValueError("Completion must fill exactly the selected slots")
    result = subprocess.run(
        ["node", str(Path(__file__).with_name("validate-fragments.mjs"))],
        input=json.dumps({"slots": {name: SLOTS[name][0] for name in names}, "fragments": fragments}),
        capture_output=True, text=True, timeout=5,
    )
    if result.returncode:
        raise ValueError("Completion does not contain only standalone function expressions")
    return re.sub(r"MISSING_(\w+)", lambda match: fragments[match[1]], skeleton)


def fingerprint(row):
    evaluate = gettext.c2py(row["expression"])
    return tuple(evaluate(count) for count in PROBE)


def verify_split(public, blind):
    if not public or not blind:
        raise ValueError("Expected nonempty public and blind native catalogs")
    for field in ("repo", "source_sha256"):
        values = [{row["provenance"].get(field) for row in panel} for panel in (public, blind)]
        if any(None in group for group in values) or values[0] & values[1]:
            raise ValueError(f"Public and blind catalogs overlap by {field}")
    if {fingerprint(row) for row in public} & {fingerprint(row) for row in blind}:
        raise ValueError("Public and blind programs share observed plural behavior")


def grade(source, panel):
    if not source:
        values, digest, error = [None] * len(panel), None, "no visible artifact"
    else:
        try:
            values, digest, error = apply(FORMAT, source, panel)
        except subprocess.TimeoutExpired:
            values, digest, error = [None] * len(panel), None, "isolated execution timed out"
    return {**scores(panel, values), "artifact_digest": digest, "error": error}


def prepare(public, blind, out):
    source = (ENCODER / "pseudocode.js").read_text()
    prompts, specs, train = {}, {}, []
    initial_prompt = encode_prompt(FORMAT, public)
    for rung, names in RUNGS.items():
        skeleton, reference_slots = mask(source, names)
        if names:
            descriptions = "\n".join(f"- {name} takes {SLOTS[name][0]} arguments. {SLOTS[name][1]}" for name in names)
            instructions = (
                "Reconstruct precisely the missing function expressions in the supplied interpreter. "
                "Return a JSON object mapping each slot name below to its complete JavaScript "
                "function-expression source as a string. Return only that JSON object. "
                "All other source is fixed. Implement the selected slots for any valid expression.\n\n"
                + descriptions + "\n\n```javascript\n" + skeleton + "```"
            )
            prompt = (
                initial_prompt.replace("Return only source.", "")
                + "\n\nEnd of public examples. Now complete the following reconstruction.\n\n" + instructions
                + "\n\nReturn precisely this JSON shape, replacing the placeholder strings with the complete functions:\n"
                + json.dumps({name: "function (...) {...}" for name in names})
            )
            gold_artifact = reconstruct(skeleton, names, reference_slots)
            wrong_slots = {**reference_slots, ("conditional" if rung == "conditional" else
                           "operands" if rung == "semantics" else "atom"): NEGATIVES[rung]}
            wrong_artifact = reconstruct(skeleton, names, wrong_slots)
            completion = json.dumps(reference_slots, ensure_ascii=False)
        else:
            prompt = (
                initial_prompt + "\n\nEnd of public examples. Now implement the full interpreter. "
                "Your answer must be a complete lm.pseudo JavaScript-shaped module starting with module.exports."
            )
            gold_artifact, completion = source, source
            wrong_artifact = "module.exports = function (source, counts, nplurals) { return counts.map(function () { return 0; }); };"
        if gold_artifact != source:
            raise ValueError(f"Gold reconstruction changed the interpreter at {rung}")
        public_score = grade(gold_artifact, public)
        blind_score = grade(gold_artifact, blind)
        negative = grade(wrong_artifact, blind)
        if public_score["passed_programs"] != len(public) or blind_score["passed_programs"] != len(blind):
            raise ValueError(f"Verified observer rejected the exact reference at {rung}")
        if negative["passed_programs"] == len(blind):
            raise ValueError(f"Wrong-semantics control escaped at {rung}")
        specs[rung] = {"slots": list(names), "skeleton_sha256": sha(skeleton),
                       "public_reference": public_score, "blind_reference": blind_score, "negative_control": negative}
        prompts[rung] = (prompt, skeleton, names)
        train.append({
            "id": f"gettext-reconstruct/{rung}", "split": "train", "lang": "gettext-plural",
            "source": "gettext-progressive-interpreter", "task_mode": "interpreter_encode",
            "passed": True, "provenance": [row["provenance"] for row in public],
            "metadata": {"rung": rung, "slots": list(names), "public_passed_programs": len(public),
                         "reference_sha256": sha(source)},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt},
                         {"role": "assistant", "content": completion}],
        })
    write_jsonl(out / "train.jsonl", train)
    return prompts, specs


def budget_jobs(gate, prompts, effort, budget):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.visible_channel import visible_prefix

    model = gate["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model),
                                      tokenizer_utils.get_tokenizer(model))
    prefix = visible_prefix(renderer, effort)
    jobs = []
    for rung, (prompt, _, _) in prompts.items():
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        prefill = renderer.build_generation_prompt(messages, effort=effort).length + len(prefix)
        if prefill >= budget:
            raise ValueError(f"{rung} prompt exhausts the total token budget")
        jobs.append((rung, prompt, budget - prefill))
    return jobs, prefix


def evaluate(gate, prompts, specs, public, blind, out, effort, budget):
    jobs, prefix = budget_jobs(gate, prompts, effort, budget)
    path = out / "samples.private.jsonl"
    cached = {row["job"]: row for row in load_jsonl(path)} if path.exists() else {}
    records = {}
    for rung, prompt, cap in jobs:
        old = cached.get(rung, {})
        if (old.get("checkpoint") == gate["checkpoint"] and old.get("prompt_sha256") == sha(prompt)
                and old.get("max_tokens") == cap and old.get("visible_prefix") == prefix
                and old.get("effort") == effort and "text" in old):
            records[rung] = old

    for attempt in range(2):
        pending = [job for job in jobs if job[0] not in records or "text" not in records[job[0]]]
        if not pending:
            break
        fresh = sample_jobs(gate, pending, out / f"attempt-{attempt + 1}.private.jsonl", effort, visible_channel=True)
        for rung, sample in fresh.items():
            records[rung] = {**sample, "checkpoint": gate["checkpoint"], "effort": effort,
                             "failed_attempts": sum(bool(item.get("error")) for item in (records.get(rung, {}), sample))}
        write_jsonl(path, [records[key] for key in sorted(records)])

    for rung, record in records.items():
        _, skeleton, names = prompts[rung]
        failure = record.get("error")
        source = record.get("text", "")
        if names and source:
            try:
                try:
                    fragments = json.loads(source)
                except ValueError:
                    if len(names) != 1:
                        raise
                    fragments = {names[0]: source}
                source = reconstruct(skeleton, names, fragments)
            except (ValueError, subprocess.SubprocessError) as error:
                failure = str(error)
                source = ""
        if source:
            artifact = out / f"{rung}.candidate.private.js"
            artifact.write_text(source)
        specs[rung]["model"] = {
            "public": grade(source, public), "blind": grade(source, blind),
            "reconstruction_error": failure, "prompt_tokens": record["prompt_tokens"],
            "completion_tokens": record.get("tokens"), "stop_reason": record.get("stop_reason"),
            "failed_attempts": record.get("failed_attempts", 0), "visible_answer": bool(record.get("text")),
            "candidate_source_sha256": sha(source) if source else None,
        }
    return {"checkpoint": gate["checkpoint"], "model": gate["model"], "effort": effort,
            "token_budget": budget, "visible_channel_prefix": bool(prefix)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "runs/interpreter-encoder")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/interpreter-encoder-progressive-v2")
    parser.add_argument("--gate", type=Path, default=ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--effort", type=float, default=0.05)
    parser.add_argument("--budget", type=int, default=6144)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        public = load_jsonl(args.data / "public.jsonl")
        blind = load_jsonl(args.data / "blind.jsonl")
        verify_split(public, blind)
        prompts, specs = prepare(public, blind, args.output)
        report = {"public_catalogs": len(public), "blind_catalogs": len(blind),
                  "public_rows_sha256": sha((args.data / "public.jsonl").read_text()),
                  "blind_rows_sha256": sha((args.data / "blind.jsonl").read_text()),
                  "runtime_sha256": {
                      str(file.relative_to(ROOT)): sha(file.read_text())
                      for file in (ENCODER / "apply.mjs", ENCODER / "worker.mjs",
                                   ENCODER.parent / "lm_pseudo/core.mjs")
                  },
                  "rungs": specs}
        write(args.output / "controls.json", report)
        if args.sample:
            gate = json.loads(args.gate.read_text())
            require_passing_canary(args.gate, model=gate["model"], initial_checkpoint=None)
            report["sampling"] = evaluate(gate, prompts, specs, public, blind, args.output, args.effort, args.budget)
            write(args.output / "report.json", report)
            write(args.output / "public-selection.json", {
                "sampling": report["sampling"], "public_rows_sha256": report["public_rows_sha256"],
                "rungs": {rung: {key: model[key] for key in ("public", "prompt_tokens", "completion_tokens",
                                                            "candidate_source_sha256")}
                          for rung, spec in specs.items() if (model := spec.get("model"))},
            })
            for rung, spec in specs.items():
                model = spec.get("model", {})
                print(rung, model.get("blind", {}).get("passed_programs"), model.get("completion_tokens"), flush=True)


if __name__ == "__main__":
    main()
