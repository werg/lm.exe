"""Evaluate artifact induction and a shared pseudo instruction artifact under held-out Apply."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
from build import OUTPUT, dump, digest, native, substituted, write_jsonl

sys.path.insert(0, str(ROOT / "tools/interpreter_encoder"))
from evaluate import sample_jobs

APPLY = ROOT / "tools/interpreter_encoder/languages/apply.mjs"
TASK = (
    "Infer validity for the bounded JSON Schema fragment exercised by these native witnesses. "
    "Drafts are draft7, 2019-09, and 2020-12. Inputs are well-formed JSON. "
    "The scope is boolean schemas, const with scalar values, type:null, minimum, multipleOf, "
    "items, contains/minContains/maxContains, required, if/else, and array-valued legacy "
    "dependencies and dependentRequired. The result is a strict JSON Boolean. "
)
CONTRACTS = {
    "component": (
        "Write an lm.pseudo/1 function declaration function operation(draft, keyword, state). End with module.exports = operation; "
        "For contains, state has present (keyword exists), array (instance is array) and matches "
        "(the recursive child Boolean results in array order), plus minContains/maxContains if supplied. "
        "For dependentRequired, state has keys (own object property names or null for a nonobject), "
        "and dependencies or dependentRequired when supplied. Return the keyword contribution only. "
        "The host handles all recursion, data access, and unrelated constraints."
    ),
    "full": (
        "Write an lm.pseudo/1 function with module.exports = function(draft, schema, data). "
        "Implement the whole stated fragment from raw schemas and data, recursively. "
        "The full API supplies no child validation results."
    ),
}


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def inputs(row, mode):
    if mode == "component":
        return row["operation"]
    return [row["draft"], row["schema"], row["data"]]


def witnesses(public, mode):
    groups = defaultdict(list)
    for row in public:
        label = (row["lab"], row["draft"], row["provenance"]["group"])
        if mode == "component" and row["lab"] == "contains":
            state = row["operation"][2]
            label = (*label, state["array"], state["present"], sum(state["matches"]))
        target = row["component_valid"] if mode == "component" else row["valid"]
        if not any(item[-1] is target for item in groups[label]):
            groups[label].append([*inputs(row, mode), target])
    unique = {dump(item): item for group in groups.values() for item in group}
    return list(unique.values())


def execute(source, mode, rows):
    if not source.strip():
        return None, [None] * len(rows), "no visible source"
    payload = {"format": "lm.pseudo/1", "source": source, "programs": [inputs(r, mode) for r in rows]}
    try:
        run = subprocess.run(["node", str(APPLY)], input=dump(payload), text=True, capture_output=True, timeout=180)
        if run.returncode:
            error = next((line[:200] for line in run.stderr.splitlines() if line.startswith(("Error:", "SyntaxError:"))),
                         "isolated Apply rejected the artifact")
            return None, [None] * len(rows), error
        data = json.loads(run.stdout)
        values = [r.get("value") for r in data["results"]]
        if len(values) != len(rows):
            raise ValueError("isolated Apply returned the wrong number of results")
        return data["artifact_digest"], values, None
    except (ValueError, subprocess.SubprocessError) as error:
        return None, [None] * len(rows), str(error)


def scored(mode, rows, values):
    consumer_checks, consumer_expected = [], []
    scopes, component = {}, {}
    for row, value in zip(rows, values, strict=True):
        key = row["id"]
        component[key] = value is row["component_valid"]
        combined = value if not isinstance(value, bool) or mode == "full" else value and row["sibling_valid"]
        scopes[key] = combined is row["valid"]
        if isinstance(value, bool) and "consumer" in row:
            consumer_checks.append(substituted(row, value))
            consumer_expected.append(row["consumer_valid"])
    composed = []
    if consumer_checks:
        _, composed = native(consumer_checks)

    def totals(lookup, chosen):
        return [sum(lookup[row["id"]] for row in chosen), len(chosen)]
    result = {
        "scoped": totals(scopes, rows),
        "valid_boolean_outputs": sum(isinstance(value, bool) for value in values),
        "by_draft": {draft: totals(scopes, [r for r in rows if r["draft"] == draft])
                     for draft in sorted({r["draft"] for r in rows})},
        "by_lab": {lab: totals(scopes, [r for r in rows if r["lab"] == lab])
                   for lab in sorted({r["lab"] for r in rows})},
        "whole_consumer": [sum(a is e for a, e in zip(composed, consumer_expected, strict=True)),
                           sum("consumer" in row for row in rows)],
        "consumer_scoped": totals(scopes, [r for r in rows if "consumer" in r]),
    }
    if mode == "component":
        result["keyword"] = totals(component, rows)
    return result


def collect(gate, jobs, out, replay):
    partial = out.with_suffix(".partial.jsonl")
    records = {row["job"]: row for path in (out, partial) if path.exists() for row in load(path)}
    missing = []
    for job, prompt, limit in jobs:
        record = records.get(job)
        if record is None or "error" in record:
            missing.append((job, prompt, limit))
        elif record["prompt_sha256"] != digest(prompt.encode()) or record["max_tokens"] != limit:
            raise ValueError(f"sampling protocol changed for {job}")
    if replay and missing:
        raise ValueError("recorded model samples are incomplete")
    if missing:
        write_jsonl(out, records.values())
        records.update(sample_jobs(gate, missing, partial, 0.1, visible_channel=True))
        write_jsonl(out, records.values())
        partial.unlink(missing_ok=True)
    return records


def strip_candidate(source):
    source = source.strip()
    code = re.fullmatch(r"(?:source only\s+)?```[^\n]*\n(.*?)\n```\s*", source, re.I | re.S)
    return code[1] if code else source


def encode(args, gate):
    public = load(args.data / "train.private.jsonl")
    prompts = {}
    replay = []
    for mode, contract in CONTRACTS.items():
        prompt = TASK + contract + " Use ordinary declarations, loops, and methods. Avoid destructuring arrays, imports, and optional chaining. Return source only. Public execution witnesses (arguments followed by validity):\n"
        if mode == "component":
            prompt += (
                "Public execution feedback: a candidate that returned true after checking only explicitly supplied "
                "bounds failed. Infer the effective lower and upper bounds when omitted. Preserve an explicit zero. "
                "When iterating object keys, use Object.keys and numeric indices. The compiler does not support for-in. "
                "Use these witnesses to infer both operations before implementing them.\n"
            )
        prompts[mode] = prompt + dump(witnesses(public, mode))
        source = (HERE / f"{mode}.js").read_text()
        artifact, values, error = execute(source, mode, public)
        score = scored(mode, public, values)
        if error or score["scoped"] != [len(public)] * 2:
            raise ValueError((mode, error, score))
        replay.append({
            "id": f"json-schema/{mode}", "split": "train", "lang": "json-schema",
            "task_mode": "interpreter_encode", "artifact_digest": artifact,
            "source_receipts": [digest(row) for row in public],
            "messages": [{"role": "user", "content": prompts[mode]}, {"role": "assistant", "content": source}],
        })
    write_jsonl(args.data / "train.jsonl", replay)
    coverage = args.data / "encode-coverage.private.jsonl"
    baseline = collect(gate, [("full", prompts["full"], 8192)], coverage, args.replay)
    component = collect(gate, [("component", prompts["component"], 8192)],
                        args.data / "encode-component-feedback.private.jsonl", args.replay)
    records = {"component": component["component"], "full": baseline["full"]}
    write_jsonl(args.data / "selected-encode.private.jsonl", records.values())
    operation = strip_candidate(records["component"].get("text", ""))
    if not re.search(r"module\.exports\s*=\s*operation\s*;?\s*$", operation):
        raise ValueError("the sampled component must export the named operation")
    operation = re.sub(r"module\.exports\s*=\s*operation\s*;?\s*$", "", operation)
    source = operation + "\n" + (HERE / "compose.js").read_text()
    artifact, values, error = execute(source, "full", public)
    if error:
        raise ValueError(f"sampled component composition could not execute: {error}")
    print("sampled composition public validity", scored("full", public, values)["scoped"], flush=True)
    (args.data / "instructions.lm.pseudo.js").write_text(source)
    (args.data / "instructions-artifact.txt").write_text(artifact + "\n")


def freeze_instruction(data, source):
    compiled = subprocess.run(
        ["node", "--input-type=module", "-e",
         "import {readFileSync} from 'node:fs'; import {encode, digest} from './tools/interpreter_encoder/apply.mjs'; "
         "const artifact = encode('lm.pseudo/1', readFileSync(0, 'utf8')); "
         "process.stdout.write(JSON.stringify({artifact, digest:digest(artifact)}));"],
        cwd=ROOT, input=source, capture_output=True, text=True, timeout=30, check=True,
    )
    frozen = json.loads(compiled.stdout)
    if frozen["digest"] != (data / "instructions-artifact.txt").read_text().strip():
        raise ValueError("the compiled instruction artifact differs from public Apply")
    (data / "instructions.lm.pseudo.json").write_text(compiled.stdout + "\n")



def apply_pseudo(args, gate):
    rows = load(args.data / "blind-inputs.jsonl")
    modes = ("direct", "pseudo") if args.condition == "both" else (args.condition,)
    instructions = None
    if "pseudo" in modes:
        instructions = (args.data / "instructions.lm.pseudo.js").read_text()
        freeze_instruction(args.data, instructions)
    groups = defaultdict(list)
    for row in rows:
        # Keep each batch short and compare the same exact batch in both arms.
        groups[(row["draft"], row["lab"])].append(row)
    for mode in modes:
        panels = {}
        jobs = []
        for (draft, lab), cases in groups.items():
            for offset in range(0, len(cases), 10):
                panel = cases[offset:offset + 10]
                evidence = dump([[r["schema"], r["data"]] for r in panel])
                task = (f"Validate each [schema,instance] pair under JSON Schema {draft}. "
                        "Return only a JSON array of booleans in input order.\n" + evidence)
                if mode == "pseudo":
                    task += ("\n\nUse this lm.pseudo/1 program as execution instructions. "
                             "Interpret it yourself, with no tool calls:\n" + instructions)
                job = f"{mode}/{draft}/{lab}/{offset}"
                jobs.append((job, task, 4096))
                panels[job] = panel
        records = collect(gate, jobs, args.data / f"{mode}-apply.private.jsonl", args.replay)
        predictions = []
        for job, panel in panels.items():
            try:
                values = json.loads(records[job].get("text", ""))
            except ValueError:
                values = None
            if not isinstance(values, list) or len(values) != len(panel):
                values = [None] * len(panel)
            predictions.extend({"id": row["id"], "value": value}
                               for row, value in zip(panel, values, strict=True))
        write_jsonl(args.data / f"{mode}-predictions.private.jsonl", predictions)


def grade(args, gate):
    public = load(args.data / "train.private.jsonl")
    blind = load(args.data / "blind.private.jsonl")
    cross = load(args.data / "cross-draft.private.jsonl")
    matrix = {}
    samples = {r["job"]: r for r in load(args.data / "selected-encode.private.jsonl")}

    def qualify(spec):
        kind, mode = spec
        if kind == "reference":
            source = (HERE / f"{mode}.js").read_text()
        elif kind == "composition":
            source = (args.data / "instructions.lm.pseudo.js").read_text()
        else:
            source = strip_candidate(samples[mode].get("text", ""))
        artifact, values, error = execute(source, mode, public + blind + cross)
        return f"{kind}/{mode}", {
            "artifact": artifact, "error": error,
            "metadata": {k: samples[mode].get(k) for k in ("tokens", "stop_reason", "prompt_sha256")}
                        if kind == "sample" else {},
            "public": scored(mode, public, values[:len(public)]),
            "blind": scored(mode, blind, values[len(public):len(public) + len(blind)]),
            "cross_draft": scored(mode, cross, values[len(public) + len(blind):]),
        }

    artifact_report = args.data / "artifacts.json"
    frozen_inputs = digest([
        *[digest((HERE / f"{mode}.js").read_bytes()) for mode in CONTRACTS],
        digest((args.data / "instructions.lm.pseudo.js").read_bytes()),
        digest(samples), digest(public), digest(blind), digest(cross),
    ])
    if args.replay and artifact_report.exists():
        saved = json.loads(artifact_report.read_text())
        if saved["inputs"] != frozen_inputs:
            raise ValueError("the sampled artifacts or grading inputs changed")
        matrix.update(saved["matrix"])
    else:
        specs = [(kind, mode) for kind in ("reference", "sample") for mode in CONTRACTS] + [("composition", "full")]
        with ThreadPoolExecutor(max_workers=4) as executor:
            matrix.update(executor.map(qualify, specs))
        artifact_report.write_text(json.dumps({"inputs": frozen_inputs, "matrix": matrix}, indent=2) + "\n")
    if args.phase == "grade-artifacts":
        for kind, score in matrix.items():
            print(kind, score["blind"], flush=True)
        return
    for mode in CONTRACTS:
        ref = matrix[f"reference/{mode}"]["blind"]
        if ref["scoped"][0] != len(blind) or ref["whole_consumer"][0] != ref["whole_consumer"][1]:
            raise ValueError(("reference failed", mode, ref))
    _, wrong = native([substituted(row, False) for row in blind if "consumer" in row])
    wrong_correct = sum(a is r["consumer_valid"] for a, r in zip(wrong, [r for r in blind if "consumer" in r], strict=True))
    if wrong_correct == len(wrong):
        raise ValueError("constant false escaped the complete consumer control")
    matrix["constant_false_control"] = {
        "component_correct": sum(row["component_valid"] is False for row in blind),
        "whole_consumer_correct": wrong_correct,
    }
    matched = {}
    for mode in ("direct", "pseudo"):
        values = {row["id"]: row["value"] for row in load(args.data / f"{mode}-predictions.private.jsonl")}
        matrix[f"neural/{mode}"] = scored("full", blind, [values[row["id"]] for row in blind])
        matched[mode] = [values[row["id"]] is row["valid"] for row in blind]
    matrix["paired_neural"] = {
        "both": sum(a and b for a, b in zip(matched["direct"], matched["pseudo"], strict=True)),
        "direct_only": sum(a and not b for a, b in zip(matched["direct"], matched["pseudo"], strict=True)),
        "pseudo_only": sum(b and not a for a, b in zip(matched["direct"], matched["pseudo"], strict=True)),
    }
    instructions = (args.data / "instructions.lm.pseudo.js").read_bytes()
    report = {
        "checkpoint": gate["checkpoint"], "model": gate["model"], "effort": 0.1,
        "public": len(public), "blind": len(blind), "instruction_source_sha256": hashlib.sha256(instructions).hexdigest(),
        "instruction_artifact_digest": (args.data / "instructions-artifact.txt").read_text().strip(),
        "native_receipt_sha256": hashlib.sha256((args.data / "native.json").read_bytes()).hexdigest(),
        "matrix": matrix,
    }
    (args.data / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for kind, score in matrix.items():
        print(kind, score.get("blind", score))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("encode", "apply-pseudo", "grade-artifacts", "grade"))
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument("--gate", type=Path, default=ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--condition", choices=("both", "direct", "pseudo"), default="both")
    args = parser.parse_args()
    gate = json.loads(args.gate.read_text())
    if gate["passed"] is not True:
        raise ValueError("expected a passing checkpoint gate")
    {"encode": encode, "apply-pseudo": apply_pseudo, "grade-artifacts": grade, "grade": grade}[args.phase](args, gate)


if __name__ == "__main__":
    main()
