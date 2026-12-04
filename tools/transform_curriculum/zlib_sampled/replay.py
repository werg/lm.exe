"""Replay the captured pufftest port with explicit levels of offline assistance."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zlib

from tinker_multimodal.repo_artifact import publish
from tinker_multimodal.transform_cli import VerificationError, build_native, mismatches, observe, verify


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SESSION = ROOT / "runs/shell-teacher-campaign-final/sessions/ed620880cedb68ff57c2"
DEST = ROOT / "runs/sampled-zlib-repair"
MANIFEST = b"module pufftest\n\ngo 1.20\n"
ZLIB_PIN = "a28e8d5acad59823917e4e556a87584a803ac15e"
CAPTURE_PINS = {
    "main.go": "091a689b9c858bb3da303e28775ef09243298aa5fe40d5e0b78319da6467e516",
    "puff.go": "e7187cf3cbc506692bc7eae03ddd6e6770db1eb89d8299d57f2e7f88dbc8e1ec",
}
INPUT_PINS = {
    "huffman-text.in": "5afd884f77e6e00c51272c57c4824d6963ae87f7adbf751603f20debfe3b48df",
    "huffman-pi.in": "04967bf7efd15d1df511c76e443704e270fd6e90784e05ea3454092abbf9bda8",
    "huffman-rand-1k.in": "31436069fe33b36d43dc217bc009c1915af437bf1587ca1f4fe7d332041b20eb",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def evaluate(files, contract, cases, destination, *, public):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for name, body in files.items():
            (root / name).write_bytes(body)
        try:
            artifact = publish(root, destination / "artifacts", **contract)
            verdict = verify(destination / "artifacts", artifact, cases, public_feedback=public)
        except (OSError, RuntimeError, ValueError) as error:
            verdict = {"passed": False, "reason": str(error)}
    verdict["files"] = {name: digest(body) for name, body in files.items()}
    return verdict


def compile_tree(files, contract, patch=None):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for name, body in files.items():
            (root / name).write_bytes(body)
        if patch is not None:
            subprocess.run(["patch", "--batch", "--fuzz=0", "-p1"], input=patch, cwd=root,
                           capture_output=True, check=True, timeout=5)
        program = build_native(root, contract)
        return program, {path.name: path.read_bytes() for path in sorted(root.iterdir())}


def independent_cases():
    def encoded(data):
        return base64.b64encode(data).decode()

    def raw(text, level, strategy=zlib.Z_DEFAULT_STRATEGY):
        encoder = zlib.compressobj(level, wbits=-15, strategy=strategy)
        return encoder.compress(text) + encoder.flush()

    goroot = Path(subprocess.check_output(["go", "env", "GOROOT"], text=True).strip())
    inputs = {name: (goroot / "src/compress/flate/testdata" / name).read_bytes() for name in INPUT_PINS}
    if {name: digest(raw) for name, raw in inputs.items()} != INPUT_PINS:
        raise ValueError("the independently pinned Go standard-library inputs changed")
    text, pi, rand = (inputs[name] for name in INPUT_PINS)
    streams = raw(rand, 0), raw(text, 9, zlib.Z_FIXED), raw(pi, 9)
    if tuple((stream[0] >> 1) & 3 for stream in streams) != (0, 1, 2):
        raise ValueError("stored, fixed and dynamic independent inputs are required")
    stored, fixed, dynamic = streams
    portable = {"fixtures/reference.txt": encoded(text), "fixtures/stream.raw": encoded(dynamic)}
    return {
        "stored_stdin": {"argv": ["-w"], "stdin": encoded(stored)},
        "fixed_stdin": {"argv": ["-w"], "stdin": encoded(fixed)},
        "dynamic_file": {"argv": ["-w", "fixtures/stream.raw"], "files": portable},
        "wrapped_offset": {"argv": ["-2", "-w"], "stdin": encoded(zlib.compress(pi))},
        "truncated_input": {"argv": [], "stdin": encoded(dynamic[:-1])},
        "empty_stdin": {"argv": []},
        "missing_file": {"argv": ["fixtures/missing.raw"], "files": portable},
        "invalid_option": {"argv": ["-"], "files": portable},
        "extra_filename": {"argv": ["fixtures/stream.raw", "fixtures/reference.txt"], "files": portable},
        "skip_past_stream": {"argv": [f"-{len(dynamic)}"], "stdin": encoded(dynamic)},
    }


def qualify(session, source_row, files, destination, attempts):
    contract = source_row["verifier"]["target_contract"]
    patch = gzip.decompress((HERE / "repair.patch.gz").read_bytes())
    candidate, repaired = compile_tree(files, contract, patch)
    upstream = ROOT / "runs/transform-sources/zlib"
    pin = source_row["oss_commit"]
    if pin != ZLIB_PIN:
        raise ValueError("the original task uses an unexpected zlib pin")
    directory = "contrib/puff/"
    paths = ["puff.c", "puff.h", "pufftest.c"]
    native = {name: subprocess.check_output(["git", "-C", str(upstream), "show", f"{pin}:{directory}{name}"],
                                             timeout=15) for name in paths}
    if any((session / "src" / directory / name).read_bytes() != body for name, body in native.items()):
        raise ValueError("the original task source differs from the pinned upstream tree")
    reference, _ = compile_tree(native, {
        "build_cmd": ["/usr/bin/cc", "-static", "-O1", "pufftest.c", "puff.c", "-o", "/out/program"],
    })
    panels = {}
    for split in ("public", "private"):
        cases = source_row["verifier"][split + "_cases"]
        controls = [mismatches(case, observe(case, reference)[0]) for case in cases]
        if any(controls):
            raise ValueError(f"{split} fixture receipt differs from the native source: {controls}")
        panels[split] = [mismatches(case, observe(case, candidate)[0]) for case in cases]

    independently = {}
    for name, case in independent_cases().items():
        expected, _ = observe(case, reference)
        actual, _ = observe(case, candidate)
        independently[name] = {
            "fixture_sha256": digest(json.dumps(case, sort_keys=True).encode()),
            "mismatch": mismatches({**case, "expected": expected}, actual),
            "exit": expected["exit"], "stdout_sha256": digest(base64.b64decode(expected["stdout"])),
            "stderr": base64.b64decode(expected["stderr"]).decode(),
            "world_sha256": expected["world_sha256"],
            "unchanged_world": expected["world_sha256"] == case["initial_world_sha256"],
        }

    removal = {}
    for omitted in sorted(repaired):
        try:
            compile_tree({name: body for name, body in repaired.items() if name != omitted}, contract)
        except VerificationError as error:
            removal[omitted] = str(error)
    passed = (not any(diff for cases in panels.values() for diff in cases)
              and not any(item["mismatch"] for item in independently.values())
              and removal.keys() == repaired.keys()
              and all(message.startswith("build_failed:") for message in removal.values()))
    original = json.loads((session / "teacher-result.json").read_bytes())
    report = {
        "source": {"repo": source_row["oss_repo"], "revision": pin, "license": source_row["oss_license"],
                   "files": {directory + name: digest(body) for name, body in native.items()}},
        "original": {field: original[field] for field in ("task", "checkpoint", "submitted", "passed", "tokens_used", "turns")},
        "public_attempts": attempts, "patch_sha256": digest(patch),
        "repaired_files": {name: digest(body) for name, body in repaired.items()},
        "native_binary_sha256": digest(reference), "repaired_binary_sha256": digest(candidate),
        "sample_session": session.name, "assistance": "offline source-based edits; no build manifest",
        "case_mismatches": panels, "independent_cases": independently, "removal_controls": removal,
        "independent_input_pins": INPUT_PINS, "zlib_encoder_version": zlib.ZLIB_RUNTIME_VERSION,
        "go_toolchain": subprocess.check_output(["go", "version"], text=True).strip(), "passed": passed,
    }
    (destination / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if not passed:
        raise ValueError("the assisted port failed native qualification")
    print("qualified", {name: len(cases) for name, cases in panels.items()}, len(independently), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, default=SESSION)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source_row = json.loads((args.session / "row.private.json").read_bytes())
    row = source_row["verifier"]
    capture = args.session / "work"
    if capture.is_dir():
        files = {path.name: path.read_bytes() for path in sorted(capture.iterdir())}
    else:
        files = {name: base64.b64decode(value, validate=True) for name, value in
                 json.loads(gzip.decompress((HERE / "capture.json.gz").read_bytes())).items()}
    if {name: digest(body) for name, body in files.items()} != CAPTURE_PINS:
        raise ValueError("the captured source tree changed")
    if args.repair:
        attempts = json.loads((args.out / "public.json").read_bytes())
        if any(digest(body) != attempts["captured"]["files"][name] for name, body in files.items()):
            raise ValueError("captured source differs from public-first verification")
        qualify(args.session, source_row, files, args.out, attempts)
        return
    evidence = {}
    for rung, tree in (("captured", files), ("manifest_only", {**files, "go.mod": MANIFEST})):
        evidence[rung] = evaluate(tree, row["target_contract"], row["public_cases"], args.out, public=True)
        (args.out / "public.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        print(rung, evidence[rung]["reason"], flush=True)


if __name__ == "__main__":
    main()
