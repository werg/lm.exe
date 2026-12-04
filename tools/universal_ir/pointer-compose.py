#!/usr/bin/env python3
"""Verify sampled JSON Pointer interpreter to standalone specialized JS."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import jsonpointer

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_JOB = "pointer/encode/lm.pseudo/1"
SOURCE = "https://github.com/twilio/twilio-oai"
CURRENT = "67eef840d6932e4cb5f6f43db59cda2bbfcd82bf"
PRIOR = "1e8e397de6ca2e7ac3a8340a28bf66e80283c603"
SCHEMA_PATH = "spec/json/twilio_api_v2010.json"
DOCUMENTS = {
    "pinned-v2010": (CURRENT, SCHEMA_PATH, "8f8e40c6f0e3c9bda98cacb0610316ac2f86ceb5ef4cb68486bb2f6c99e37f3b"),
    "prior-v2010": (PRIOR, SCHEMA_PATH, "2e781b68befdf4b01986dd6ba73243dfcbe017919d7ad0a1e2134b29047e42e0"),
    "pinned-video": (CURRENT, "spec/json/twilio_video_v1.json", "93c3ab1fe4fe3dbdb5152207b0b62be2a0f3163e61378bbd0e303e1de1217fd4"),
}
LICENSE_SHA256 = "282418d5a4ca0a6cd3476637c41bb229e592fc289156d22fbfa188cec1169ff3"
PROGRAMS = {
    "recording": "#/components/schemas/recording_enum_source",
    "message": "#/components/schemas/message_enum_direction",
}
NODE = Path("/usr/bin/node").resolve()
APP = "tools/universal_ir/pointer-compose.mjs"
NATIVE_RUNNER = """'use strict';
const fs = require('node:fs');
const run = require('./interpreter.cjs');
const args = JSON.parse(fs.readFileSync(0, 'utf8'));
console.log(JSON.stringify(args.map(input => {
  try {
    const value = run(...input);
    return value === undefined ? {missing: true} : {value};
  } catch (error) {
    return {error: {name: error.name, message: error.message}};
  }
})));
"""


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(contents):
    return hashlib.sha256(contents).hexdigest()


def write_json(path, value):
    path.write_bytes(json_bytes(value) + b"\n")


def sandbox(entry, mounts, raw):
    cmd = ["prlimit", "--cpu=8", "--as=1879048192", "--fsize=16777216", "--nofile=64", "--",
           "bwrap", "--unshare-all", "--die-with-parent", "--cap-drop", "ALL", "--clearenv",
           "--ro-bind", str(NODE), "/bin/node", "--dev", "/dev", "--size", "16777216", "--tmpfs", "/tmp"]
    for directory in ("/lib", "/lib64", "/usr/share/nodejs"):
        if Path(directory).exists():
            cmd.extend(["--ro-bind", directory, directory])
    for host, guest in mounts:
        cmd.extend(["--ro-bind", str(host.resolve(strict=True)), guest])
    cmd += ["--chdir", "/tmp", "--", "/bin/node", "--jitless", "--no-global-search-paths",
            "--max-old-space-size=96", entry]
    result = subprocess.run(cmd, input=raw, capture_output=True, timeout=12, cwd="/")
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1400:])
    if len(result.stdout) > 1024 * 1024:
        raise RuntimeError("Stage exceeded stdout limit")
    return result.stdout


def stage(action, **args):
    mounts = [(ROOT / file, "/app/" + file) for file in (
        APP, "tools/lm_pseudo/core.mjs", "node_modules/acorn",
    )]
    return json.loads(sandbox("/app/" + APP, mounts, json_bytes({"action": action, **args})))


def native_interpreter(source, args):
    with TemporaryDirectory(prefix="pointer-encoder-native-") as directory:
        root = Path(directory)
        (root / "interpreter.cjs").write_text(source)
        (root / "runner.cjs").write_text(NATIVE_RUNNER)
        return json.loads(sandbox("/sample/runner.cjs", [(root, "/sample")], json_bytes(args)))


def standalone(path, documents):
    # No original source, compiler, static-reference argument, or VM is mounted.
    output = sandbox("/target.cjs", [(path, "/target.cjs")],
                     b"".join(json_bytes(document) + b"\n" for document in documents))
    return [json.loads(line) for line in output.splitlines()]


def read_pinned(cache, revision, path, sha256):
    key = cache / f"{revision}-{Path(path).name}"
    if not key.is_file():
        location = f"https://raw.githubusercontent.com/twilio/twilio-oai/{revision}/{path}"
        with urlopen(location, timeout=45) as response:
            contents = response.read(10 * 1024 * 1024 + 1)
        if len(contents) > 10 * 1024 * 1024 or digest(contents) != sha256:
            raise ValueError(f"Unexpected pinned download: {revision}/{path}")
        key.write_bytes(contents)
    contents = key.read_bytes()
    if digest(contents) != sha256:
        raise ValueError(f"Invalid cached document: {key}")
    return contents


def oracle(document, raw, reference):
    tokens = jsonpointer.JsonPointer(reference[1:]).parts
    try:
        # The selected program paths use named object keys.
        expected = {"value": jsonpointer.resolve_pointer(document, reference[1:])}
    except jsonpointer.JsonPointerException:
        expected = {"missing": True}
    query = """
      reduce $at[] as $key ({value:.};
        if has("value") and (.value | type) == "object" and (.value | has($key))
        then {value:.value[$key]}
        else {missing:true}
        end)
    """
    observed = json.loads(subprocess.run(
        ["jq", "-c", "--argjson", "at", json.dumps(tokens), query],
        input=raw, capture_output=True, check=True, timeout=15,
    ).stdout)
    equal(observed, expected, "native jq/jsonpointer")
    return expected


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def equal(a, b, where):
    if canonical(a) != canonical(b):
        raise ValueError(f"Different flat semantics at {where}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-run", type=Path, default=ROOT / "runs/interpreter-encoder-languages")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/grand-pointer-composition")
    parser.add_argument("--cache", type=Path, default=ROOT / "tmp/grand-pointer")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    def jsonl(name):
        return [json.loads(line) for line in (args.encoder_run / name).read_text().splitlines() if line]

    saved, = [record for record in jsonl("encoded.private.jsonl") if record["job"] == SAMPLE_JOB]
    host_sample, = [record for record in jsonl("encoded.private.jsonl") if record["job"] == "pointer/encode/host-js"]
    sampler = json.loads((args.encoder_run / "sample-protocol.json").read_text())
    programs = {
        tag: next(row for row in jsonl("blind.jsonl") if row["args"][0] == reference and row["provenance"]["path"] == SCHEMA_PATH)
        for tag, reference in PROGRAMS.items()
    }

    raw = {name: read_pinned(args.cache, revision, path, sha256)
           for name, (revision, path, sha256) in DOCUMENTS.items()}
    notices = [read_pinned(args.cache, revision, "LICENSE", LICENSE_SHA256) for revision in (CURRENT, PRIOR)]
    (args.output / "TWILIO-LICENSE").write_bytes(notices[0])
    docs = {name: json.loads(contents) for name, contents in raw.items()}
    documents = list(docs.values())
    for tag, row in programs.items():
        data = docs["pinned-v2010"]
        for key in row["provenance"]["reference_location"]:
            data = data[key]
        equal(data, PROGRAMS[tag], f"{tag} actual upstream reference location")
        equal(digest(raw["pinned-v2010"]), row["provenance"]["source_sha256"], f"{tag} upstream source digest")
    expected = {tag: [oracle(doc, raw[name], reference) for name, doc in docs.items()] for tag, reference in PROGRAMS.items()}
    for tag, (pinned, prior, absent) in expected.items():
        equal(pinned, {"value": programs[tag]["expected"]}, f"{tag} harvested oracle")
        if "value" not in prior or canonical(prior) == canonical(pinned) or not absent.get("missing"):
            raise ValueError(f"{tag} needs two changed natural values and a natural miss")
    if canonical(expected["recording"]) == canonical(expected["message"]):
        raise ValueError("Program substitution did not change results")

    artifacts = {}
    all_observations = {}
    for label, source in (
        ("sampled", saved["text"]),
        ("control", (ROOT / "tools/interpreter_encoder/languages/pointer.pseudo.js").read_text()),
    ):
        lowered = stage("lower", source=source)
        lowered_file = args.output / f"{label}-interpreter.json"
        write_json(lowered_file, lowered)
        artifacts[label] = {"source_sha256": digest(source.encode()), "shared_ir_sha256": digest(lowered_file.read_bytes()),
                            "shared_ir_bytes": len(json_bytes(lowered)), "programs": {}}
        all_observations[label] = {}
        for tag, reference in PROGRAMS.items():
            call_args = [[reference, doc] for doc in documents]
            native = native_interpreter(source, call_args)
            interpreted = stage("apply", ir=json.loads(lowered_file.read_bytes()), args=call_args)
            equal(interpreted, native, f"{label}/{tag} shared IR frontend")
            # This reads the saved shared IR on every specialization. It never
            # receives the original program source or any dynamic document.
            residual = stage("specialize", ir=json.loads(lowered_file.read_bytes()), reference=reference)
            residual_file = args.output / f"{label}-{tag}.pseudo.json"
            write_json(residual_file, residual["ir"])
            specialized = stage("apply", ir=json.loads(residual_file.read_bytes()), args=[[doc] for doc in documents])
            equal(specialized, native, f"{label}/{tag} specialized shared IR")
            target = args.output / f"{label}-{tag}.cjs"
            target.write_text(stage("emit", ir=json.loads(residual_file.read_bytes())))
            executable = standalone(target, documents)
            equal(executable, native, f"{label}/{tag} standalone target")
            normalized = [{"missing": True} if item == {"error": {"name": "Error", "message": "Unresolved pointer"}}
                          and label == "control" else item for item in executable]
            equal(normalized, expected[tag], f"{label}/{tag} independent native oracles")
            all_observations[label][tag] = executable
            artifacts[label]["programs"][tag] = {
                "residual_ir_sha256": digest(residual_file.read_bytes()), "residual_ir_bytes": len(json_bytes(residual["ir"])),
                "target_sha256": digest(target.read_bytes()), "target_bytes": target.stat().st_size,
                "verified_documents": len(documents), "specializer_profile": residual["stats"],
            }

    for tag in PROGRAMS:
        if all_observations["control"][tag][-1] == all_observations["sampled"][tag][-1]:
            raise ValueError("Interpreter substitution did not change the natural miss")
    if artifacts["sampled"]["programs"]["recording"]["target_sha256"] == artifacts["sampled"]["programs"]["message"]["target_sha256"]:
        raise ValueError("Program substitution failed to change the emitted artifact")
    if artifacts["sampled"]["programs"]["recording"]["target_sha256"] == artifacts["control"]["programs"]["recording"]["target_sha256"]:
        raise ValueError("Interpreter substitution failed to change the emitted artifact")

    def rejected(action, **payload):
        try:
            stage(action, **payload)
        except RuntimeError as error:
            return str(error).split("Error: ", 1)[-1].splitlines()[0]
        raise ValueError("Unsupported input unexpectedly accepted")

    unsupported_reference = rejected("specialize", ir=json.loads((args.output / "sampled-interpreter.json").read_bytes()),
                                     reference="#/components/%73chemas")
    try:
        iterative = stage("lower", source=host_sample["text"])
    except RuntimeError as error:
        unsupported_sample = {"stage": "lower", "reason": str(error).split("Error: ", 1)[-1].splitlines()[0]}
        if "ForOfStatement" not in unsupported_sample["reason"]:
            raise
    else:
        reason = rejected("specialize", ir=iterative, reference=PROGRAMS["recording"])
        if "Unsupported specialization: mutable local declaration" not in reason:
            raise ValueError("Unexpected unsupported iterative interpreter profile")
        unsupported_sample = {"stage": "specialize", "reason": reason}
    if "local #/ fragment" not in unsupported_reference:
        raise ValueError("Unexpected reason for intentionally out-of-scope reference")

    report = {
        "sample": {"job": SAMPLE_JOB, "checkpoint": sampler["checkpoint"], "model": sampler["model"],
                   "prompt_sha256": saved["prompt_sha256"], "completion_tokens": saved["tokens"],
                   "stop_reason": saved["stop_reason"]},
        "documents": {name: {"source": SOURCE, "revision": revision, "path": path, "sha256": sha256,
                             "license": "MIT", "license_sha256": LICENSE_SHA256}
                      for name, (revision, path, sha256) in DOCUMENTS.items()},
        "programs": {tag: {"reference": PROGRAMS[tag], "upstream_provenance": row["provenance"]}
                     for tag, row in programs.items()},
        "artifacts": artifacts, "observations": all_observations, "native_oracles": expected,
        "oracle_versions": {"jq": subprocess.check_output(["jq", "--version"], text=True).strip(),
                            "jsonpointer": jsonpointer.__version__},
        "unsupported": {"percent_encoded_reference": unsupported_reference, "sampled_host_interpreter": unsupported_sample},
        "verified_executions_per_stage": 12,
    }
    write_json(args.output / "report.json", report)
    print(json.dumps({"verified": 12, "report": str(args.output / "report.json")}, indent=2))


if __name__ == "__main__":
    main()
