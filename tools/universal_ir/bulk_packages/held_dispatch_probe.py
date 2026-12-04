#!/usr/bin/env python3
"""Sample a frozen executor on one held input under two verified export bindings."""

import argparse
import json
from pathlib import Path
import sys

from tinker_multimodal.downstream_package import verify_downstream
from tinker_multimodal.encoder_downstream import package_inputs
from tinker_multimodal.free_pseudo import PagedPackageExecutor, package_text
from tinker_multimodal.pseudo_notation import restore_module
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.pseudo_runner import ROOT, run
from tinker_multimodal.pseudo_text import reference, render
from tinker_multimodal.repo_artifact import checkout
from tinker_multimodal.round1_mastery import digest, wire

sys.path.insert(0, str(ROOT / "tools/operational_semantics/downstream_rl/round1"))
from evaluate import sampler


def agrees(expected, text):
    return verify_downstream({"verifier": {"expected_json": wire(expected)}}, text)["passed"]


def run_arm(sources, ir, entry, fixture):
    native, _ = execute("native", sources, entry, fixture)
    repeat, _ = execute("native", sources, entry, fixture)
    trace = []
    machine, _ = execute("pseudo", ir, entry, fixture, trace=trace)
    if not all(agrees(native, wire(value)) for value in (repeat, machine)):
        raise ValueError("the altered source or published package failed the native/IR check")
    return {"native": native, "called_files": trace[0]["calledModules"], "loaded_files": trace[0]["modules"],
            "ir_sha256": digest(wire(ir).encode()), "native_sha256": digest(wire(native).encode())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/ir-npm-example-expansion/deep-frozen-final")
    parser.add_argument("--canary", type=Path, default=ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    folder = args.source
    raw = (folder / "dev.jsonl").read_bytes()
    report = json.loads((folder / "report.json").read_bytes())
    if digest(raw) != report["exports"]["dev.jsonl"]:
        raise ValueError("held source export differs from the frozen digest")
    row, = [row for row in map(json.loads, raw.splitlines())
            if row["id"] == "bulk-package/string-convert" and row["split"] == "dev"]
    case, = row["verifier"]["private_cases"]
    entry = row["source_entry"]
    fixture = package_inputs(case["fixture"])
    sources = {name: row["verifier"]["workspace_files"][name] for name in row["source_files"]}
    artifact = report["qualified"][row["id"]]["artifact"]["artifact_id"]
    with checkout(folder / "dev-artifacts", artifact) as (_, tree):
        published = {p.relative_to(tree).as_posix().removesuffix(".ir.json"): restore_module(json.loads(p.read_bytes()))
                     for p in tree.rglob("*.ir.json")}
    binding = "camel2hyphen : require('./camel2hyphen')"
    rebound = "camel2hyphen : require('./hyphen2camel')"
    if sources[entry].count(binding) != 1 or published[entry] != run("compile", source=sources[entry], compactData=True):
        raise ValueError("expected exact original source binding")
    changed_sources = {**sources, entry: sources[entry].replace(binding, rebound)}
    changed = {**published, entry: run("compile", source=changed_sources[entry], compactData=True)}
    ir_by_arm = {"published": published, "redirected_export": changed}
    verified = {
        "published": run_arm(sources, published, entry, fixture),
        "redirected_export": run_arm(changed_sources, changed, entry, fixture),
    }
    original = verified["published"]
    control = verified["redirected_export"]
    if (not agrees(case["observable"], wire(original["native"]))
            or agrees(original["native"], wire(control["native"]))
            or set(original["called_files"]) & set(control["called_files"])):
        raise ValueError("the held query does not discriminate the two export bindings")
    gate = json.loads(args.canary.read_bytes())
    if gate["passed"] is not True:
        raise ValueError("expected a qualified frozen sampler")
    model, checkpoint = gate["model"], gate["checkpoint"]
    budget = 224
    meta = {"model": model, "checkpoint": checkpoint, "seed": 19, "temperature": 0.0, "max_output_per_arm": budget,
            "repo": row["oss_repo"], "revision": row["oss_commit"], "published_artifact": artifact,
            "held_fixture_sha256": digest(wire(fixture).encode()), "baseline_snapshot_sha256": report["exports"]["dev.jsonl"],
            "control": "Rebind the public camel2hyphen export to the held package's unchanged sibling hyphen2camel implementation."}
    frozen_executor = PagedPackageExecutor({"frozen": (checkpoint, sampler(model, checkpoint, 65536, budget))})
    for label, ir in ir_by_arm.items():
        package = package_text({name: render(module) for name, module in ir.items()}, entry)
        reply, meter = frozen_executor.apply("frozen", package, fixture, "lm.pseudo/1",
                                             guide=reference(compact_data=True), max_turns=1)
        result = verified[label]
        result.update(status=reply.status, prediction=reply.text, metrics=meter,
                      agrees_with_own_native=reply.status == "ok" and agrees(result["native"], reply.text),
                      agrees_with_published_native=reply.status == "ok" and agrees(original["native"], reply.text))
        (args.out / "result.private.json").write_text(json.dumps({**meta, "arms": verified}, indent=2) + "\n")
    public = {label: {k: v for k, v in arm.items() if k not in ("native", "prediction")} for label, arm in verified.items()}
    (args.out / "report.json").write_text(json.dumps({**meta, "arms": public}, indent=2) + "\n")


if __name__ == "__main__":
    main()
