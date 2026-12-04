"""Replay held candidate substitutions through the ordinary OpenAPI chain grader."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile

from qualify import HERE, sha


def run(out, *args, expected=0):
    result = subprocess.run(
        [sys.executable, str(HERE / "qualify.py"), "--out", str(out), *map(str, args)],
        check=False, capture_output=True, text=True, timeout=160,
    )
    if result.returncode != expected:
        raise ValueError(f"{out.name}: expected exit {expected}, got {result.returncode}\n{result.stderr}")
    return json.loads((out / ("grade.json" if "--grade" in args else "report.json")).read_bytes())


def extract(out, name, archive, receipt, location):
    evidence = HERE.parent / "evidence"
    with tarfile.open(evidence / archive) as source:
        with source.extractfile(name + ".ir.json") as stage:
            raw = stage.read()
    expected = json.loads((evidence / receipt).read_bytes())[location][name]["sha256"]
    if sha(raw.strip()) != expected:
        raise ValueError(f"{name}: published artifact changed")
    path = out / (name + ".ir.json")
    path.write_bytes(raw)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/operator-graduated/held-controls"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reference = args.out / "reference"
    original = run(reference, "--restore")
    generator = extract(args.out, "f3-generator", "artifacts.tar.xz", "observed.json", "stages")
    mixwell = ("mixwell-artifacts.tar.xz", "mixwell-observed.json", "stages")
    wrong_compiler = extract(args.out, "mixwell-f3-compiler", *mixwell)
    wrong_interpreter = extract(args.out, "mixwell-interpreter", *mixwell)
    compiler = reference / "f3-compiler.ir.json"
    interpreter = HERE / "evidence/encoded-interpreter.cjs"
    target = reference / "root-f3.ir.json"
    other_target = reference / "rate-limit-f3.ir.json"
    scenarios = [
        ("captured-interpreter", "interpreter", interpreter, "root", 0, None),
        ("frozen-generator", "generator", generator, "root", 0, None),
        ("frozen-compiler", "compiler", compiler, "root", 0, None),
        ("frozen-target", "target", target, "root", 0, None),
        ("different-interpreter", "interpreter", wrong_interpreter, "root", 1, "unexpected sampled function binder"),
        ("compiler-for-generator", "generator", compiler, "root", 1, "unexpected static binding"),
        ("different-compiler", "compiler", wrong_compiler, "root", 1, "unexpected static binding"),
        ("rate-limit-for-root", "target", other_target, "root", 1, None),
        ("root-for-rate-limit", "target", target, "rate-limit", 1, None),
    ]
    controls = {}
    for name, stage, artifact, program, status, error in scenarios:
        report = run(args.out / name, "--grade", stage, artifact, "--reference", program, expected=status)
        if error is not None:
            if report["scored_worlds"] != 0 or error not in report.get("stage_error", ""):
                raise ValueError(f"{name}: rejected at the wrong stage")
            report["stage_error"] = error
        else:
            if report["scored_worlds"] != len(original["documents"]):
                raise ValueError(f"{name}: candidate did not reach all held consumers")
            if status and any(not item["interpreter_matches"] or item["target_matches"] or item["consumer_matches"]
                              for item in report["worlds"]):
                raise ValueError(f"{name}: swap did not isolate the residual and final consumer")
        controls[name] = {key: value for key, value in report.items() if key != "artifacts"}
    result = {"split": "dev", "observed_worlds": original["case_count"],
              "reference_distinct_static_references": original["distinct_static_references"],
              "reference_case_bank_sha256": original["case_bank_sha256"],
              "scope": "Repeated artifact substitutions on the existing held development panel.",
              "controls": controls}
    raw = json.dumps(result, indent=2) + "\n"
    (args.out / "report.json").write_text(raw)
    print(raw, end="")


if __name__ == "__main__":
    main()
