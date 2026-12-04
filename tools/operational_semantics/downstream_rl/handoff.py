#!/usr/bin/env python3
"""Bind a sampled producer artifact to concealed native verification and executor replay."""

import argparse
import json
from pathlib import Path
import tempfile

from alternating import MODEL, ROOT, digest, file_digest, row_lineages, rows, validate_public, write
from alternating_crossplay import frozen_sampler, observation_verdict
from tinker_multimodal.encoder_downstream import package_inputs, validate_encoder_row
from tinker_multimodal.pseudo_notation import module_document, module_reference, named_control_reference, restore_module
from tinker_multimodal.pseudo_package import execute, verify_package
from tinker_multimodal.pseudo_runner import run
from tinker_multimodal.pseudo_text import render
from tinker_multimodal.repo_artifact import checkout, publish
from tinker_multimodal.round1_mastery import wire


HERE = Path(__file__).resolve().parent
HELD = ROOT / "runs/shared-vocabulary-holdout/cases.private.jsonl"


def frozen_write(path, data):
    if path.exists():
        if json.loads(path.read_bytes()) != data:
            raise ValueError(f"{path}: existing frozen material differs")
    else:
        write(path, data)


def held_rows(holdout):
    declared = json.loads((HERE / "held-projects-observed.json").read_bytes())["held_manifest_sha256"]
    if file_digest(holdout) != declared:
        raise ValueError("the reserved held manifest changed")
    return rows(holdout)


def load_task(path, task, holdout):
    row, = [r for r in rows(path) if r["id"] == task]
    validate_encoder_row(row)
    restricted = set().union(*(row_lineages(r) for r in held_rows(holdout))) | {
        "sindresorhus/camelcase", "akiran/string-convert", "icholy/durationpy", "jonschlinkert/pretty-time",
    }
    if row_lineages(row) & restricted:
        raise ValueError("a reserved project or dependency reached the handoff training set")
    files = row["verifier"]["workspace_files"]
    names = row["source_files"]
    source = {path: files[path] for path in names}
    return row, source


def producer_prompt(source, entry, form="positional"):
    bundle = "\n".join(f"{name}\n{text}" for name, text in sorted(source.items()))
    if form in ("commonjs", "commonjs-guards"):
        guidance = (
            "Rewrite conjunctions of boolean checks into explicit sequential early-return guards "
            "while preserving short-circuit order.\n"
            if form == "commonjs-guards" else "A straightforward rewrite preserving behavior is enough.\n"
        )
        return (
            "Rewrite this whole real package in the executable CommonJS subset of a shared IR frontend. "
            "Return only a JSON object mapping every original module path to its entire rewritten JavaScript source string. "
            "Keep module boundaries, paths, dependencies, use strict directives, exports, return values, "
            "prototype checks and error semantics. No dynamic code generation or additional libraries. "
            + guidance + "Entry: " + entry + "\n" + bundle
        )
    return (
        "Translate every supplied CommonJS module into executable lm.pseudo/1. "
        "Return a single JSON object keyed by original module path, with each value a complete module document. "
        "Use the specified positional instruction format. Keep each module separate. Preserve every export, "
        "relative or bare require, exception, return value and effect.\n"
        + module_reference(compact_data=True) + "\nEntry: " + entry + "\n" + bundle
    )


def capture_sample(request, cache, *, sample):
    frozen_write(cache / "request.json", request)
    result = cache / "sample.private.json"
    if result.exists():
        envelope = json.loads(result.read_bytes())
        if envelope["request_sha256"] != digest(request) or envelope["response_sha256"] != digest(envelope["reply"]):
            raise ValueError("saved sampler response differs from the frozen request or response digest")
        return envelope
    if not sample:
        raise ValueError("no response for the frozen request; explicit sampling was not enabled")
    from round1.evaluate import sampler

    reply = sampler(request["model"], request["checkpoint"], request["max_context"], request["max_output"])(request["prompt"])
    content = {"text": reply.text, "status": reply.status, "prompt_tokens": reply.input_tokens,
               "output_tokens": reply.output_tokens}
    envelope = {"request_sha256": digest(request), "response_sha256": digest(content), "reply": content}
    frozen_write(result, envelope)
    return envelope


def unique_fields(items):
    pairs = dict(items)
    if len(pairs) != len(items):
        raise ValueError("the sampled artifact contains a repeated JSON field")
    return pairs


def decode_sample(envelope, paths, form="positional"):
    reply = envelope["reply"]
    if reply["status"] != "ok" or len(reply["text"].encode()) > 256 * 1024:
        raise ValueError(f"sampling did not return a bounded complete artifact ({reply['status']})")
    doc = json.loads(reply["text"], object_pairs_hook=unique_fields)
    if not isinstance(doc, dict) or set(doc) != set(paths):
        raise ValueError("the model response must supply every source module exactly once")
    if form in ("commonjs", "commonjs-guards"):
        if not all(isinstance(value, str) and value.strip() for value in doc.values()):
            raise ValueError("the CommonJS frontend needs a source string for each file")
        return {path: run("compile", source=value, compactData=True) for path, value in doc.items()}
    if form != "positional":
        raise ValueError("unsupported sampled artifact representation")
    return {path: restore_module(value) for path, value in doc.items()}


def load_component(folder, row, source):
    """Import the recorded JSONFile component sample without substituting a reference artifact."""
    from paired import ENTRY, FIRST, NEXT, encode

    files = ["protocol.json", "producer.json", "frozen-ir.json", "report.json"]
    protocol, sample, stored, report = (json.loads((folder / name).read_bytes()) for name in files)
    if (row["id"] != "package-to-ir-jsonfile" or protocol["row_sha256"] != digest(row)
            or report["source_sha256"] != digest(source) or not sample["parsed"]
            or sample["stop_reason"] != "stop" or report["candidate_sha256"] != digest(stored)):
        raise ValueError("recorded component sample does not bind this frozen task and source")
    body = json.loads(sample["visible"])["body"]
    modules = encode(source, body)
    if digest(modules) != digest(stored):
        raise ValueError("reconstructing the model's exact statements changed the frozen artifact")
    original = source[ENTRY].split(FIRST, 1)[1].split(NEXT, 1)[0].rsplit("}", 1)[0].strip()
    return modules, {
        "scope": "sampled_component_in_upstream_package",
        "checkpoint": "base:" + protocol["producer_model"], "model": protocol["producer_model"],
        "component": report["producer_component"], "component_equals_original": body.strip() == original,
        "sample_sha256": file_digest(folder / "producer.json"), "prompt_tokens_sha256": sample["prompt_sha256"],
        "input_sha256": {name: file_digest(folder / name) for name in files},
    }


def qualify(row, source, modules, store):
    verifier = row["verifier"]
    contract = verifier["target_contract"]
    entry = row["source_entry"]
    workspace = verifier["workspace_files"]
    if set(modules) != set(source) or contract["entry"] != entry + ".ir.json":
        raise ValueError("sampled artifact violates the original complete package contract")
    cases = verifier["public_cases"] + verifier["private_cases"]
    evidence, public_traces, initialized = [], {}, set()
    for case in cases:
        fixture = case["fixture"]
        native, _ = execute("native", source, entry, fixture)
        repeat, _ = execute("native", source, entry, fixture)
        trace = []
        machine, _ = execute("pseudo", modules, entry, fixture, trace=trace)
        if not (observation_verdict(case["observable"], wire(native))["passed"]
                and observation_verdict(native, wire(repeat))["passed"]
                and observation_verdict(native, wire(machine))["passed"]):
            raise ValueError(f"{fixture['id']}: candidate failed complete native public/concealed replay")
        initialized.update(path for step in trace for path in step["modules"])
        evidence.append({"input_sha256": digest(package_inputs(fixture)), "native_sha256": digest(native),
                         "vm_sha256": digest(machine)})
        if case in verifier["public_cases"]:
            public_traces[fixture["id"]] = trace
    if initialized != set(modules):
        raise ValueError("the sampled public and concealed paths do not initialize the complete package")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for name, content in {**{f"{path}.ir.json": wire(module_document(ir)) for path, ir in modules.items()},
                              **{path: text for path, text in workspace.items() if path not in source}}.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        artifact = publish(root, store, **contract)
    with checkout(store, artifact["artifact_id"]) as (metadata, root):
        if metadata != artifact or not verify_package(metadata, root, cases, public_feedback=False)["passed"]:
            raise ValueError("published compact artifact failed the ordinary verifier")
    return artifact, evidence, public_traces


def paired_rows(row, source, modules, artifact, provenance, traces):
    roles = {"encoder": [], "executor": []}
    entry = row["source_entry"]
    addition = named_control_reference(modules)
    encoder_prompt = producer_prompt(source, entry)
    encoded = wire({path: module_document(ir) for path, ir in modules.items()})
    module_text = "\n".join(path + "\n" + render(ir) for path, ir in sorted(modules.items()))
    for case in row["verifier"]["public_cases"]:
        fixture = case["fixture"]
        corpus = row["id"] + "/" + fixture["id"]
        trace = "Shared IR counters after every public call (cumulative).\n"
        trace += "\n".join(f"{i}. loaded={','.join(step['modules'])}; called={','.join(step['calledModules'])}; "
                            f"functions={step['calls']}; branches taken={step['taken']} skipped={step['skipped']}; catches={step['caught']}"
                            for i, step in enumerate(traces[fixture["id"]], 1))
        expected = case["observable"]
        apply = (
            "Execute this complete lm.pseudo/1 CommonJS package in the supplied filesystem. "
            "Await callbacks and promises. Return one JSON object with ordered calls, world and root_mode. "
            'Use {"$undefined":true} for undefined. Preserve all final files and permissions.'
            + addition + "\nEntry: " + fixture.get("entry", entry) + "\n" + module_text +
            "\nInitial world and calls: " + wire(package_inputs(fixture))
        )
        common = {**{key: row[key] for key in ("oss_repo", "oss_commit", "oss_license", "provenance", "split", "language")},
                  "passed": True, "parent_task_id": row["id"], "native_corpus_id": corpus,
                  "native_output_sha256": digest(expected), "artifact_sha256": digest(modules),
                  "artifact_id": artifact["artifact_id"], "producer": provenance, "mechanistic_trace": trace}
        for role, prompt, answer in (("encoder", encoder_prompt, encoded), ("executor", apply, wire(expected))):
            record = {**common, "id": f"model-handoff/{role}/{corpus}/{digest(modules)[:16]}",
                      "track": role + "_sft_opsd", "messages": [{"role": "user", "content": prompt},
                      {"role": "assistant", "content": answer, "train": True}]}
            if role == "executor":
                record["verifier"] = {"kind": "neural_package_apply", "expected_json": answer}
            roles[role].append(record)
    if validate_public(roles["encoder"], "encoder") != validate_public(roles["executor"], "executor"):
        raise ValueError("handoff roles lost their common candidate or native case")
    return roles


def save_rows(path, data, *, replace=False):
    raw = "".join(wire(row) + "\n" for row in data)
    if path.exists() and not replace:
        if path.read_text() != raw:
            raise ValueError(f"{path}: successfully frozen rows differ")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as pending:
            pending.write(raw)
        Path(pending.name).replace(path)


def make_request(args, binding, source, entry):
    model, checkpoint = args.model, frozen_sampler(args.checkpoint)
    if checkpoint.startswith("base:") and checkpoint != "base:" + model:
        raise ValueError("base sampler and renderer model differ")
    prompt = producer_prompt(source, entry, args.sample_form)
    return {**binding, "checkpoint": checkpoint, "model": model, "seed": 19,
            "max_output": args.max_output, "max_context": 65536, "prompt_sha256": digest(prompt),
            "prompt": prompt, "form": args.sample_form}


def capture_held(args):
    cases = held_rows(args.holdout)
    anchor, = [case for case in cases if case["id"] == args.held_case and case["split"] == "heldout"]
    source, entry = anchor["sources"], anchor["entry"]
    binding = {"split": "heldout", "package_id": anchor["package_id"], "source_sha256": digest(source),
               "held_sha256": file_digest(args.holdout)}
    request = make_request(args, binding, source, entry)
    capture = capture_sample(request, args.out, sample=args.sample)
    modules = decode_sample(capture, source, args.sample_form)
    result = {"request": request, "capture": capture, "entry": entry, "modules": modules}
    frozen_write(args.out / "held-artifact.private.json", result)
    checks = []
    for case in cases:
        if case["package_id"] != anchor["package_id"]:
            continue
        if case["sources"] != source or case["entry"] != entry:
            raise ValueError("the held package ID has multiple incompatible sources")
        fixture = case["fixture"]
        native, _ = execute("native", source, entry, fixture)
        repeat, _ = execute("native", source, entry, fixture)
        if not (observation_verdict(case["native"], wire(native))["passed"]
                and observation_verdict(native, wire(repeat))["passed"]):
            raise ValueError("original held native observation did not reproduce")
        machine, _ = execute("pseudo", modules, entry, fixture)
        checks.append({"case_id": case["id"], "native_sha256": digest(native), "vm_sha256": digest(machine),
                       "matches_native": observation_verdict(native, wire(machine))["passed"]})
    summary = {"package_id": anchor["package_id"], "checkpoint": request["checkpoint"], "form": request["form"],
               "artifact_sha256": digest({"entry": entry, "modules": modules}), "checks": checks,
               "request_sha256": capture["request_sha256"], "response_sha256": capture["response_sha256"]}
    frozen_write(args.out / "held-report.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path)
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--task")
    kind.add_argument("--held-case", help="capture held package IR separately from training")
    parser.add_argument("--holdout", type=Path, default=HELD)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--checkpoint", default="base:" + MODEL)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--legacy-component", type=Path)
    parser.add_argument("--max-output", type=int, default=1800)
    parser.add_argument("--sample-form", choices=("positional", "commonjs", "commonjs-guards"), default="positional")
    args = parser.parse_args()
    if not 1 <= args.max_output <= 4096 or (args.legacy_component and args.sample):
        parser.error("expected a bounded sample or a recorded component, rather than both")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.held_case:
        if args.legacy_component or args.tasks:
            parser.error("held capture accepts only its frozen held source")
        capture_held(args)
        return
    if not args.tasks:
        parser.error("--task requires its frozen --tasks manifest")
    row, source = load_task(args.tasks, args.task, args.holdout)
    binding = {"task_sha256": digest(row), "source_sha256": digest(source), "held_sha256": file_digest(args.holdout),
               "task_file_sha256": file_digest(args.tasks), "producer_mode": "component" if args.legacy_component else "full"}
    frozen_write(args.out / "binding.json", binding)
    try:
        if args.legacy_component:
            modules, provenance = load_component(args.legacy_component, row, source)
        else:
            request = make_request(args, binding, source, row["source_entry"])
            capture = capture_sample(request, args.out, sample=args.sample)
            modules = decode_sample(capture, source, args.sample_form)
            reference = {path: run("compile", source=text, compactData=True) for path, text in source.items()}
            provenance = {"scope": "full_package_sample", "checkpoint": request["checkpoint"], "model": request["model"],
                          "form": args.sample_form, "reference_ir_equal": digest(reference) == digest(modules),
                          "request_sha256": capture["request_sha256"], "response_sha256": capture["response_sha256"]}
        artifact, evidence, traces = qualify(row, source, modules, args.out / "artifacts")
        roles = paired_rows(row, source, modules, artifact, provenance, traces)
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
        write(args.out / "rejected.json", {"binding": binding, "reason": str(exc)[:350]})
        raise
    public = len(row["verifier"]["public_cases"])
    frozen_write(args.out / "evidence.private.json", {"public": evidence[:public], "concealed": evidence[public:]})
    exports = {}
    for role, data in roles.items():
        path = args.out / f"{role}.jsonl"
        save_rows(path, data)
        exports[role] = file_digest(path)
    report = {"binding": binding, "producer": provenance, "artifact": artifact, "artifact_sha256": digest(modules),
              "exports": exports, "public_rows_per_role": public, "concealed_cases_verified": len(evidence) - public,
              "native_repeat_and_vm_verified": True}
    frozen_write(args.out / "report.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
