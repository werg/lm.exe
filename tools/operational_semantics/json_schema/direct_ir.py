"""Produce a JSON Schema dialect guard directly in native shared IR text."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

from build import OUTPUT, ROOT, SOURCES, check, digest, dump, native, read, write_jsonl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "training"))
from tinker_multimodal.pseudo_text import parse, reference, render

APPLY = ROOT / "tools/interpreter_encoder/apply.mjs"
BASE = HERE / "observed-instructor.lm.pseudo.js"
PUBLIC_GROUPS = (11, 15)
DRAFTS = ("draft7", "2019-09", "2020-12")
CODEC = (
    "Use binary(operator,left,right) for a strict equality comparison, "
    "logical(operator,left,right) for && or ||, $draft for the runtime dialect variable, "
    "and @\"a string\" for a string literal. Quote operators as JSON strings."
)


def compiled_source(path):
    result = subprocess.run(
        ["node", "--input-type=module", "-e",
         "import {encode} from './tools/interpreter_encoder/apply.mjs'; import {readFileSync} from 'node:fs'; "
         "process.stdout.write(JSON.stringify(encode('lm.pseudo/1', readFileSync(0, 'utf8'))));"],
        cwd=ROOT, input=path.read_text(), capture_output=True, text=True, timeout=30, check=True,
    )
    return json.loads(result.stdout)


def get(name):
    return {"op": "get", "name": name}


def literal(value):
    return {"op": "literal", "value": value}


def relation(op, left, right, kind="binary"):
    return {"op": kind, "operator": op, "left": left, "right": right}


def operation_nodes(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from operation_nodes(child)
    elif isinstance(value, list):
        for child in value:
            yield from operation_nodes(child)


def locations(artifact):
    found = []
    for field in ("minContains", "maxContains"):
        member = {"op": "member", "object": get("state"), "property": literal(field)}
        old_test = relation("!==", member, get("undefined"))
        nodes = [node for node in operation_nodes(artifact["ir"])
                 if node.get("op") == "if" and node["test"] == old_test]
        if len(nodes) != 1:
            raise ValueError(f"expected exactly one original test for {field}")
        found.append(nodes[0])
    return found


def validate_guard(node, depth=0):
    if depth > 3 or not isinstance(node, dict):
        raise ValueError("unapproved dialect guard")
    if set(node) == {"op", "value"} and node["op"] == "literal" and type(node["value"]) is bool:
        return
    if set(node) != {"op", "operator", "left", "right"}:
        raise ValueError("guard can only use Boolean literals and comparisons of draft")
    if node["op"] == "logical" and node["operator"] in ("&&", "||"):
        for side in ("left", "right"):
            validate_guard(node[side], depth + 1)
        return
    if (node["op"] == "binary" and node["operator"] in ("===", "!==")
            and any(node[a] == get("draft") and any(node[b] == literal(draft) for draft in DRAFTS)
                    for a, b in (("left", "right"), ("right", "left")))):
        return
    raise ValueError("guard accesses a value outside the dialect interface")


def install(base, guard):
    validate_guard(guard)
    artifact = deepcopy(base)
    for node in locations(artifact):
        node["test"] = relation("&&", guard, node["test"], "logical")
    encoded = render(artifact["ir"])
    if dump(parse(encoded)) != dump(artifact["ir"]):
        raise ValueError("tree did not survive the compact text codec round trip")
    return artifact


def apply(artifact, rows):
    request = {"artifact": artifact, "programs": [
        {"mode": "semantic-json", "args": [r["draft"], r["schema"], r["data"]]} for r in rows
    ]}
    process = subprocess.run(
        ["node", str(APPLY)], input=dump(request), text=True, capture_output=True, timeout=150, check=True,
    )
    result = json.loads(process.stdout)
    return result["artifact_digest"], [r.get("value") for r in result["results"]]


def public_cross_draft(sources):
    source = "validation/tests/contains.json"
    blob = read(sources, "json-schema-suite", source)
    groups = json.loads(blob)["tests"]
    rows = []
    for group in PUBLIC_GROUPS:
        case = groups[group]
        if case["compatibility"] != "2019":
            raise ValueError("unexpected upstream applicability")
        for number, item in enumerate(case["tests"]):
            for draft in DRAFTS:
                rows.append({
                    **check(draft, case["schema"], item["data"]),
                    "id": f"public/{group}/{number}/{draft}", "group": group,
                    "upstream": item["valid"] if draft != "draft7" else None,
                    "provenance": {"path": source, "sha256": digest(blob), "case": number, "group": group},
                })
    _, values = native([check(row["draft"], row["schema"], row["data"]) for row in rows])
    for row, value in zip(rows, values, strict=True):
        if row["upstream"] is not None and row["upstream"] is not value:
            raise ValueError("upstream and both validators disagree")
        row["valid"] = value
    return rows


def make_prompt(base, public):
    tests = [render(node["test"]) for node in locations(base)]
    return (
        "Replace the missing dialect guard in the actual lm.pseudo/1 interpreter. It is inserted as "
        "logical(\"&&\",GUARD,EXISTING_TEST) in both bound assignments. Existing tests: " + dump(tests) +
        ". Before these assignments min is 1 and max is unbounded. The existing logic already passes "
        "non-arrays and schemas lacking contains. Older draft-07 uses its default contains cardinality. "
        "2019-09 and 2020-12 recognize the explicit bound keywords. Infer when the assignments should "
        "execute using the public validation observations below.\n" + CODEC +
        "\nOutput one compact lm.pseudo/1 expression with no prose or Markdown.\n"
        + dump([[r["draft"], r["schema"], r["data"], r["valid"]] for r in public])
    )


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "public.jsonl", public_cross_draft(args.sources))


def stage(args):
    from induce import collect, load

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    public = load(out / "public.jsonl")
    base = compiled_source(BASE)
    prompt = make_prompt(base, public)
    gate = json.loads(args.gate.read_text())
    if gate["passed"] is not True:
        raise ValueError("expected a passing checkpoint gate")
    job = "json-schema/draft-guard"
    records = collect(gate, [(job, prompt, 1024)], out / "encode.private.jsonl", args.replay)
    record = records[job]

    def qualify(sample):
        if sample.get("stop_reason") != "stop" or len(sample.get("text", "")) > 1024:
            raise ValueError("missing bounded visible IR instruction")
        guard = parse(sample["text"])
        artifact = install(base, guard)
        name, observed = apply(artifact, public)
        if not all(a is r["valid"] for a, r in zip(observed, public, strict=True)):
            raise ValueError("sampled guard failed public qualification")
        return guard, artifact, name

    initial_error = None
    try:
        guard, artifact, name = qualify(record)
    except ValueError as error:
        initial_error = str(error)
        job += "/public-repair"
        prompt += ("\nPrior public checker rejection: " + initial_error +
                   ". The hole decides only whether this dialect supports explicit bounds. "
                   "Both keyword-presence tests already exist outside the hole. "
                   "Your expression may mention exactly one variable, $draft. "
                   "Do not use $state, $undefined, or member(). Return the compact expression alone.")
        record = collect(gate, [(job, prompt, 1024)], out / "encode-repair.private.jsonl", args.replay)[job]
        guard, artifact, name = qualify(record)
    write_jsonl(out / "train.jsonl", [{
        "id": job, "split": "train", "lang": "json-schema", "task_mode": "encode_shared_ir",
        "verified_artifact_sha256": name, "public_source_receipts": [digest(row) for row in public],
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": render(guard)}],
    }])
    (out / "artifact.json").write_text(dump(artifact) + "\n")
    (out / "artifact.txt").write_text(render(artifact["ir"]) + "\n")
    (out / "identity.json").write_text(dump({
        "guard": render(guard), "artifact": name, "artifact_sha256": digest(artifact),
        "prompt": record["prompt_sha256"], "tokens": record["tokens"], "prompt_tokens": record["prompt_tokens"],
        "checkpoint": gate["checkpoint"], "model": gate["model"], "public": len(public),
        "public_witness_sha256": digest(public), "mode": "validated shared IR text edit",
        "initial_public_rejection": initial_error,
    }) + "\n")
    print(render(guard), name, flush=True)


def neural_apply(args):
    from collections import defaultdict
    from induce import collect, load

    out = args.out
    rows = load(args.data / "blind-inputs.jsonl")
    artifact = (out / "artifact.txt").read_text().strip()
    identity = json.loads((out / "identity.json").read_text())
    if digest({"format": "lm.pseudo/1", "ir": parse(artifact)}) != identity["artifact_sha256"]:
        raise ValueError("compact artifact no longer matches the qualified tree")
    gate = json.loads(args.gate.read_text())
    if gate["passed"] is not True or gate["checkpoint"] != identity["checkpoint"]:
        raise ValueError("expected the gated encoder checkpoint")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["draft"], row["lab"])].append(row)
    baseline = {r["job"]: r for r in load(args.data / "direct-apply.private.jsonl")}
    panels, jobs = {}, []
    for (draft, lab), cases in groups.items():
        for offset in range(0, len(cases), 10):
            panel = cases[offset:offset + 10]
            evidence = dump([[r["schema"], r["data"]] for r in panel])
            task = (f"Validate each [schema,instance] pair under JSON Schema {draft}. "
                    "Return only a JSON array of booleans in input order.\n" + evidence)
            key = f"{draft}/{lab}/{offset}"
            original = baseline[f"direct/{key}"]
            if original["prompt_sha256"] != digest(task.encode()) or original["max_tokens"] != 4096:
                raise ValueError("unaided control no longer matches the target panel")
            jobs.append((key, task + "\nRead this exact shared lm.pseudo/1 artifact as execution instructions. "
                         "Interpret it yourself, without tools. Instruction text reference:\n"
                         + reference() + "\n" + artifact, 4096))
            panels[key] = panel
    samples = collect(gate, jobs, out / "neural.private.jsonl", args.replay)
    for mode, records in (("direct", {job.removeprefix("direct/"): row for job, row in baseline.items()}),
                          ("compact_ir", samples)):
        predictions = []
        for key, panel in panels.items():
            try:
                values = json.loads(records[key].get("text", ""))
            except ValueError:
                values = None
            if not isinstance(values, list) or len(values) != len(panel):
                values = [None] * len(panel)
            predictions.extend({"id": row["id"], "value": value}
                               for row, value in zip(panel, values, strict=True))
        write_jsonl(out / f"{mode}-predictions.private.jsonl", predictions)


def grade(args):
    from induce import load, scored

    out = args.out
    public = [{**row, "component_valid": row["valid"]} for row in load(out / "public.jsonl")]
    blind = load(args.data / "blind.private.jsonl")
    prior = load(args.data / "cross-draft.private.jsonl")
    known_ids = {row["provenance"]["group"] for row in blind if row["provenance"].get("path") == "validation/tests/contains.json"}
    if set(PUBLIC_GROUPS) & known_ids:
        raise ValueError("public derivation reuses previous blind upstream groups")
    normalized = lambda row: dump([row["draft"], row["schema"]])
    if {normalized(r) for r in public} & {normalized(r) for r in blind + prior}:
        raise ValueError("public repair schema reused in blind panels")
    base = compiled_source(BASE)
    candidate = json.loads((out / "artifact.json").read_text())
    identity = json.loads((out / "identity.json").read_text())
    if digest(candidate) != identity["artifact_sha256"] or digest(load(out / "public.jsonl")) != identity["public_witness_sha256"]:
        raise ValueError("artifact or public receipts changed after selection")
    reference = install(base, relation("!==", get("draft"), literal("draft7")))
    sets = {"public_differential": public,
            "original_blind_reused": blind, "original_cross_draft_reused": prior}

    def run(pair):
        name, artifact = pair
        rows = [r for panel in sets.values() for r in panel]
        receipt = out / f"{name}.machine.private.json"
        identity = digest([artifact, rows])
        if receipt.exists():
            record = json.loads(receipt.read_text())
            if record["inputs"] != identity:
                raise ValueError(f"{name} machine input identity changed")
            ids, flags = record["artifact"], record["values"]
        else:
            ids, flags = apply(artifact, rows)
            receipt.write_text(dump({"inputs": identity, "artifact": ids, "values": flags}) + "\n")
        remaining = iter(flags)
        results = {
            label: scored("full", [{"lab": "contains", **row} for row in rows],
                          [next(remaining) for _ in rows])
            for label, rows in sets.items()
        }
        return name, {"artifact": ids, "scores": results}

    artifacts = {"old_instructor": base, "hand_guard": reference, "sampled_ir_guard": candidate}
    machine_key = digest([artifacts, sets])
    machine_report = out / "machine.json"
    if machine_report.exists():
        machine = json.loads(machine_report.read_text())
        if machine["inputs"] != machine_key:
            raise ValueError("the artifacts or machine-graded panels changed")
        matrix = machine["matrix"]
    else:
        with ThreadPoolExecutor(max_workers=3) as executor:
            matrix = dict(executor.map(run, artifacts.items()))
        machine_report.write_text(json.dumps({"inputs": machine_key, "matrix": matrix}) + "\n")
    if matrix["sampled_ir_guard"]["artifact"] != identity["artifact"]:
        raise ValueError("sampled artifact identity changed")
    result = {"identity": identity, "public_upstream_groups": list(PUBLIC_GROUPS), "matrix": matrix,
              "contamination": "Prior blind aggregates informed the repair topic. The previous 86-case and 17-case panels are reused regression checks. Their individual programs, inputs, and outcomes were withheld during encoding."}
    if (out / "compact_ir-predictions.private.jsonl").exists():
        matched, correct = {}, {}
        sample_paths = {"direct": args.data / "direct-apply.private.jsonl", "compact_ir": out / "neural.private.jsonl"}
        for mode, samples_path in sample_paths.items():
            values = {row["id"]: row["value"] for row in load(out / f"{mode}-predictions.private.jsonl")}
            score = scored("full", blind, [values[row["id"]] for row in blind])
            records = load(samples_path)
            score["prompt_tokens"] = sum(row["prompt_tokens"] for row in records)
            score["generated_tokens"] = sum(row.get("tokens", 0) for row in records)
            matched[mode] = score
            correct[mode] = {row["id"] for row in blind if values[row["id"]] is row["valid"]}
        result["neural_apply"] = matched
        result["paired_neural"] = {
            "both": len(correct["direct"] & correct["compact_ir"]),
            "direct_only": len(correct["direct"] - correct["compact_ir"]),
            "compact_ir_only": len(correct["compact_ir"] - correct["direct"]),
        }
        result["neural_baseline_reused"] = True
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    for mode, value in matrix.items():
        print(mode, {k: v["scoped"] for k, v in value["scores"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "encode", "apply", "grade"))
    parser.add_argument("--out", type=Path, default=OUTPUT / "direct-ir")
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--gate", type=Path, default=ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    {"prepare": prepare, "encode": stage, "apply": neural_apply, "grade": grade}[args.phase](args)


if __name__ == "__main__":
    main()
