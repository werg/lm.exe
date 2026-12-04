"""Induce executable projection semantics and measure downstream syntax-provided Apply."""
import argparse
import json
from pathlib import Path
import re
import sys

from build import HERE, ROOT, OUTPUT, dump, rows, same, sha, store_rows, types, write
from tinker_multimodal.pseudo_runner import apply_arguments, run
from tinker_multimodal.pseudo_text import parse, reference, render
from tinker_multimodal.semantic_json import observation

sys.path.insert(0, str(ROOT / "tools/interpreter_encoder"))
from evaluate import sample_jobs

CONTRACT = (
    "Implement only the JMESPath collection operation in executable lm.pseudo/1, the JavaScript-shaped shared subset. "
    "Declare function operation(kind, base, project, predicate) and append module.exports = operation;. "
    "The parser and other evaluator semantics are supplied. base is the evaluated left side or object values. "
    "kind is flatten, project, or filter. project(item) evaluates the right side against one item. "
    "predicate(item) already returns the JMESPath Boolean filter decision. "
    "Use ordinary function declarations, Array.isArray, arrays, loops, and push. No imports. "
    "Return only the executable source for the function. Public witnesses below show syntax, input, and native result."
)


def sample(gate, jobs, path):
    partial = path.with_suffix(".partial.jsonl")
    records = {record["job"]: record for file in (path, partial) if file.exists()
               for record in rows(file) if "text" in record}
    missing = [job for job in jobs if job[0] not in records]
    if missing:
        store_rows(path, records.values())
        records.update(sample_jobs(gate, missing, partial, 0.1, visible_channel=True))
    for job, prompt, cap in jobs:
        record = records[job]
        if record["prompt_sha256"] != sha(prompt) or record["max_tokens"] != cap:
            raise ValueError(f"{job}: cached protocol changed")
    store_rows(path, records.values())
    partial.unlink(missing_ok=True)
    return records


def frozen_panel(data, file):
    manifest = json.loads((data / "native.json").read_text())
    path = data / file
    if manifest["panel_sha256"][file] != sha(path.read_bytes()):
        raise ValueError(f"{file}: public or blind panel changed after native qualification")
    return rows(path)


def choose(public):
    witnesses = []
    for node in ("projection", "value_projection", "filter_projection", "flatten"):
        cases = [r for r in public if node in types(r["syntax"])]
        # Select a compact witness for each output shape without exposing consumer rows.
        for shape in (None, [], "nonempty"):
            suitable = [r for r in cases if (r["expected"] is None if shape is None else
                        r["expected"] == [] if shape == [] else isinstance(r["expected"], list) and r["expected"])]
            if suitable:
                witness = min(suitable, key=lambda row: (len(dump(row["data"])), row["id"]))
                if witness not in witnesses:
                    witnesses.append(witness)
    return witnesses


def assemble(source):
    source = source.strip()
    fence = re.fullmatch(r"```[^\n]*\n(.*?)\n```", source, re.S)
    if fence:
        source = fence[1]
    match = re.fullmatch(r"(function\s+operation\s*\(.*)\bmodule\s*\.\s*exports\s*=\s*operation\s*;?", source, re.S)
    if not match:
        raise ValueError("the module must declare and export operation")
    full = match[1] + "\n" + (HERE / "scaffold.js").read_text()
    ir = run("compile", source=full)
    surface = render(ir)
    if sha(dump(parse(surface))) != sha(dump(ir)):
        raise ValueError("shared text codec changed the artifact")
    return ir, surface


def evaluate(ir, panel):
    from concurrent.futures import ThreadPoolExecutor

    def batch(group):
        results = apply_arguments(ir, [[r["syntax"], r["data"]] for r in group])
        return [("value" in observed and same(observed["value"], row["expected"]))
                for row, observed in zip(group, results, strict=True)]

    if len(panel) <= 32:
        return batch(panel)
    with ThreadPoolExecutor(max_workers=4) as executor:
        blocks = [panel[start:start + 32] for start in range(0, len(panel), 32)]
        return [flag for flags in executor.map(batch, blocks) for flag in flags]


def encode(args, gate):
    public = frozen_panel(args.data, "public.jsonl")
    witnesses = choose(public)
    prompt = CONTRACT + "\n" + dump([[r["syntax"], r["data"], r["expected"]] for r in witnesses])
    known, _ = assemble((HERE / "component.js").read_text())
    reference_marker = args.data / "public-reference.json"
    reference_key = sha(dump([known, public]))
    if reference_marker.exists():
        if json.loads(reference_marker.read_text())["identity"] != reference_key:
            raise ValueError("the public reference changed")
    else:
        known_passes = evaluate(known, public)
        if not all(known_passes):
            raise ValueError(("reference public failed", [r["id"] for r, f in zip(public, known_passes) if not f]))
        write(reference_marker, {"identity": reference_key, "passed": len(public)})
    sample_name = "projection-component"
    records = sample(gate, [(sample_name, prompt, 4096)], args.data / "encode.private.jsonl")
    candidate = records[sample_name]["text"]
    ir, surface = assemble(candidate)
    initial_marker = args.data / "initial-public.json"
    initial_key = sha(dump([ir, public]))
    if initial_marker.is_file():
        saved = json.loads(initial_marker.read_text())
        if saved["identity"] != initial_key:
            raise ValueError("the first sampled artifact only has stale public evidence")
        initial = saved["result"]
    else:
        flags = evaluate(ir, public)
        initial = {"public_passed": sum(flags), "public_total": len(flags), "artifact_sha256": sha(dump(ir))}
        write(initial_marker, {"identity": initial_key, "result": initial})
    if initial["public_passed"] != len(public):
        prompt += (
            "\nYour first executable candidate passed " + str(initial["public_passed"]) + "/" + str(len(public)) +
            " public cases. Your source follows:\n" + candidate +
            "\nThe dispatcher calls flatten without callbacks; inspect that branch. "
            "Return null for a nonarray base. A projection maps each item and omits null results, preserving order. "
            "Filter performs the same mapping after predicate selection. Flatten expands nested arrays by exactly one level "
            "and retains scalar and null entries at that step. Produce the corrected operation alone."
        )
        sample_name = "projection-component/public-repair"
        records = sample(gate, [(sample_name, prompt, 4096)], args.data / "repair.private.jsonl")
        candidate = records[sample_name]["text"]
        ir, surface = assemble(candidate)
    retry_results = []
    previous_path = args.data / "identity.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    stored = {r["artifact_sha256"]: r for r in [previous, *previous.get("intermediate_public_results", [])]
              if "artifact_sha256" in r and r.get("public_total") == len(public)}

    def public_check(tree):
        artifact_hash = sha(dump(tree))
        if artifact_hash in stored:
            return stored[artifact_hash]["public_passed"]
        marker = args.data / f"{artifact_hash}-public.json"
        identity = sha(dump([tree, public]))
        if marker.is_file():
            record = json.loads(marker.read_text())
            if record["identity"] != identity:
                raise ValueError("the public artifact qualification crossed panels")
            return record["passed"]
        result = sum(evaluate(tree, public))
        write(marker, {"identity": identity, "passed": result})
        return result

    public_passed = public_check(ir)
    if sample_name.endswith("/public-repair"):
        retry_results.append({"public_passed": public_passed, "public_total": len(public), "artifact_sha256": sha(dump(ir))})
    if public_passed != len(public) and retry_results:
        prompt += (
            "\nYour updated candidate passed " + str(public_passed) + "/" + str(len(public)) + " public cases. "
            "Its flatten branch still calls project and discards null. In the flatten branch use the original item "
            "directly: when Array.isArray(item) push its child items, otherwise push item without an extra check. "
            "This branch must never call project or predicate; the host supplies those only for project and filter. "
            "Preserve your project and filter branches. Return only the full executable operation."
        )
        sample_name = "projection-component/flatten-repair"
        records = sample(gate, [(sample_name, prompt, 4096)], args.data / "flatten-repair.private.jsonl")
        candidate = records[sample_name]["text"]
        ir, surface = assemble(candidate)
        public_passed = public_check(ir)
        retry_results.append({"public_passed": public_passed, "public_total": len(public), "artifact_sha256": sha(dump(ir))})
    if public_passed != len(public) and sample_name.endswith("/flatten-repair"):
        prompt += (
            "\nYour most recent executable passed " + str(public_passed) + "/" + str(len(public)) +
            " public cases. Here is that candidate:\n" + candidate +
            "\nOnly the flatten branch currently returns null on a nonarray base. Lift the existing "
            "if (!Array.isArray(base)) return null; line to the very first statement of operation, "
            "before the kind dispatch, so it applies to every branch. Keep the rest of the operation."
        )
        sample_name = "projection-component/array-guard-repair"
        records = sample(gate, [(sample_name, prompt, 4096)], args.data / "guard-repair.private.jsonl")
        candidate = records[sample_name]["text"]
        ir, surface = assemble(candidate)
        public_passed = public_check(ir)
    evidence = {
        "train_examples": len(witnesses), "public_passed": public_passed, "public_total": len(public),
        "initial_public_result": initial, "intermediate_public_results": retry_results,
        "artifact_sha256": sha(dump(ir)), "compact_sha256": sha(surface),
        "prompt_sha256": records[sample_name]["prompt_sha256"], "generated_tokens": records[sample_name]["tokens"],
        "checkpoint": gate["checkpoint"], "model": gate["model"],
    }
    write(args.data / "identity.json", evidence)
    (args.data / "artifact.lm.pseudo.json").write_text(dump(ir))
    (args.data / "artifact.lm.pseudo.txt").write_text(surface)
    if public_passed == len(public):
        store_rows(args.data / "train.jsonl", [{
            "id": "jmespath/syntax-provided-collection-encode", "task_mode": "interpreter_encode",
            "source": "public-verified sampled lm.pseudo/1 component", "split": "train", "lang": "jmespath",
            "artifact_sha256": evidence["artifact_sha256"],
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": candidate}],
            "source_receipts": [r["source"] for r in witnesses],
        }])
    print("sampled component public", public_passed, len(public), flush=True)


def panels(data):
    grouped = {}
    for row in frozen_panel(data, "blind-inputs.jsonl"):
        key = row["query"]
        grouped.setdefault(key, []).append(row)
    return list(grouped.values())


def apply_neural(args, gate):
    surface = (args.data / "artifact.lm.pseudo.txt").read_text()
    metadata = json.loads((args.data / "identity.json").read_text())
    if metadata["public_passed"] != metadata["public_total"]:
        raise ValueError("the sampled interpreter did not qualify on the public panel")
    if sha(surface) != metadata["compact_sha256"] or metadata["checkpoint"] != gate["checkpoint"]:
        raise ValueError("frozen artifact identity changed")
    jobs = []
    for i, group in enumerate(panels(args.data)):
        task = ("Use the parsed JMESPath syntax below on each input document. "
                "Return a JSON array with one result per input document in order. "
                "The task is syntax-provided. No external tools.\nSyntax: "
                + dump(group[0]["syntax"]) + "\nInputs: " + dump([r["data"] for r in group]))
        jobs.extend([
            (f"direct/{i}", task, 2048),
            (f"shared-ir/{i}", task + "\nExecute this frozen compact lm.pseudo/1 module mentally. "
             "Call the exported function with the syntax and each input document.\n" + reference() + "\n" + surface, 2048),
        ])
    sample(gate, jobs, args.data / "neural.private.jsonl")


def grade(args, gate):
    metadata = json.loads((args.data / "identity.json").read_text())
    blind = frozen_panel(args.data, "blind.private.jsonl")
    by_id = {r["id"]: r for r in blind}
    expected = [by_id[r["id"]] for panel in panels(args.data) for r in panel]
    ir = json.loads((args.data / "artifact.lm.pseudo.json").read_text())
    if metadata["artifact_sha256"] != sha(dump(ir)):
        raise ValueError("compiled repository changed")
    ref, _ = assemble((HERE / "component.js").read_text())
    reference_passes, candidate_passes = evaluate(ref, expected), evaluate(ir, expected)
    matrix, answers = {}, {}
    for mode in ("direct", "shared-ir"):
        records = {r["job"]: r for r in rows(args.data / "neural.private.jsonl")}
        correct = valid = prompts = generated = 0
        answers[mode] = {}
        for i, panel in enumerate(panels(args.data)):
            rec = records[f"{mode}/{i}"]
            try:
                result = observation(rec.get("text", "").encode()) if rec.get("stop_reason") == "stop" else None
            except ValueError:
                result = None
            prompts += rec["prompt_tokens"]
            generated += rec.get("tokens", 0)
            if result and result[0] == "array" and len(result[1]) == len(panel):
                valid += len(result[1])
                for value, row in zip(result[1], panel, strict=True):
                    passed = value == observation(dump(by_id[row["id"]]["expected"]).encode())
                    answers[mode][row["id"]] = passed
                    correct += passed
        matrix[mode] = {"passed": correct, "valid": valid, "total": len(blind),
                        "prompt_tokens": prompts, "generated_tokens": generated}
    shared = set(answers["direct"]) & set(answers["shared-ir"])
    report = {
        "artifact": metadata, "reference_machine_blind": [sum(reference_passes), len(blind)],
        "sample_machine_blind": [sum(candidate_passes), len(blind)],
        "matrix": matrix, "matched_batches": len(panels(args.data)),
        "native_receipt_sha256": sha((args.data / "native.json").read_bytes()),
        "common_valid": {"rows": len(shared), **{mode: sum(answers[mode][key] for key in shared) for mode in answers}},
    }
    (args.data / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("encode", "apply", "grade"))
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument("--gate", type=Path, default=ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")
    args = parser.parse_args()
    gate = json.loads(args.gate.read_text())
    if gate["passed"] is not True:
        raise ValueError("expected gated sampler")
    {"encode": encode, "apply": apply_neural, "grade": grade}[args.phase](args, gate)


if __name__ == "__main__":
    main()
