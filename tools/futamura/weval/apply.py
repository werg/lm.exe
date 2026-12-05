"""Export and grade scalar Apply rows by running the exact verified weval Lua targets."""
import argparse
import io
import json
from pathlib import Path
import re
import sys
import tarfile
import tempfile

from replay import GUESTS, HELD_GUESTS, HERE, REVISIONS, digest, observe_wasm, oracle, panel

EVIDENCE = HERE / "evidence"
REFERENCE = EVIDENCE / "observed.json"
DECIMAL = re.compile(r"(?:0|-?[1-9][0-9]{0,18})")
SELECTED = (27, 54, 74, 115)
LICENSE = "Apache-2.0 WITH LLVM-exception"


def read_reference(path=REFERENCE):
    reference = json.loads(path.read_bytes())
    if reference["source_revisions"] != REVISIONS:
        raise ValueError("the reference uses a different interpreter or specializer")
    return reference


def run_guest(path, guest, inputs, reference):
    expected_sha = reference["subjects"][guest]["artifacts"]["target"]["wasm_sha256"]
    if digest(path.read_bytes()) != expected_sha:
        raise ValueError(f"{guest}: standalone module digest changed")
    for args in inputs:
        if (not isinstance(args, list) or len(args) != 2 or
                any(not isinstance(value, str) or not DECIMAL.fullmatch(value) or
                    not -(1 << 63) <= int(value) < (1 << 63) for value in args)):
            raise ValueError("two signed 64-bit decimal strings required")
    request = json.dumps({"inputs": inputs}).encode()
    [observed] = observe_wasm([path], request)
    if int(observed["specialized_calls"]) != len(inputs):
        raise ValueError(f"{guest}: compiled target was not called for every input")
    return [int(value) for value in observed["values"]]


def training_row(guest, ix, source, args, value, subject, reference):
    prompt = (
        "Run the returned Lua closure on the two signed 64-bit inputs, supplied as decimal strings. "
        "Interpret them as Lua integers. Return only the resulting JSON integer.\n\n"
        "Lua source:\n" + source.decode() + "\nArguments: " + json.dumps(args)
    )
    return {
        "id": f"weval-lua-apply/{guest}/{ix}", "split": "train", "passed": True,
        "language": "lua", "task_mode": "interpreter_apply",
        "oss_repo": "https://github.com/lua/lua", "oss_commit": REVISIONS["lua/lua"],
        "oss_license": "MIT", "source": reference["source"], "workload": guest,
        "specializer_repo": "https://github.com/bytecodealliance/weval",
        "specializer_commit": REVISIONS["bytecodealliance/weval"], "specializer_license": LICENSE,
        "source_sha256": subject["guest_sha256"],
        "artifact_sha256": subject["artifacts"]["target"]["wasm_sha256"],
        "verifier": {"kind": "neural_interpreter_apply", "expected_json": str(value)},
        "messages": [{"role": "user", "content": prompt},
                     {"role": "assistant", "content": str(value), "train": True}],
    }


def export(bundle, output):
    reference = read_reference()
    if digest((bundle / "report.json").read_bytes()) != digest(REFERENCE.read_bytes()):
        raise ValueError("export requires the exact recorded native verification bundle")
    output.mkdir(parents=True, exist_ok=True)
    data = []
    cost = {}
    modules = {}
    for guest in GUESTS:
        subject = reference["subjects"][guest]
        if subject["status"] != "verified":
            raise ValueError(f"{guest}: native reference did not verify")
        folder = bundle / guest
        source = (folder / "guest.lua").read_bytes()
        if digest(source) != subject["guest_sha256"]:
            raise ValueError(f"{guest}: readable static guest digest changed")
        cases = panel()
        inputs = [list(map(str, cases[ix])) for ix in SELECTED]
        target = folder / "target.wasm"
        observed = run_guest(target, guest, inputs, reference)
        if observed != [oracle(guest, *cases[ix]) for ix in SELECTED]:
            raise ValueError(f"{guest}: Apply observations disagree with native-verified results")
        data.extend(training_row(guest, ix, source, args, value, subject, reference)
                    for ix, args, value in zip(SELECTED, inputs, observed, strict=True))
        generic, residual = (subject["artifacts"][role] for role in ("generic", "target"))
        cost[guest] = {
            "emitted_vm_function_operation_count": {"generic": generic["instructions"],
                                                     "specialized": residual["instructions"]},
            "complete_module_bytes": {"generic": generic["wasm_bytes"], "specialized": residual["wasm_bytes"]},
        }
        modules[guest] = target.read_bytes()
    archive = output / "targets.tar.xz"
    with tarfile.open(archive, "w:xz") as pack:
        for guest, raw in modules.items():
            entry = tarfile.TarInfo(f"{guest}.wasm")
            entry.size = len(raw)
            pack.addfile(entry, io.BytesIO(raw))
    raw = "".join(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n" for row in data).encode()
    (output / "apply-train.jsonl").write_bytes(raw)
    report = {"rows": len(data), "split": "train", "source_lineage": "lua/lua",
              "native_receipt_sha256": digest(REFERENCE.read_bytes()), "train_sha256": digest(raw),
              "targets_archive_sha256": digest(archive.read_bytes()),
              "subjects": {guest: len(SELECTED) for guest in GUESTS}, "separate_static_cost": cost}
    (output / "apply-observed.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


def apply(archive, request, receipt=REFERENCE):
    reference = read_reference(receipt)
    guest = request["guest"]
    if guest not in (GUESTS | HELD_GUESTS) or guest not in reference["subjects"]:
        raise ValueError("unknown guest")
    member = f"{guest}.wasm"
    with tarfile.open(archive, "r:xz") as bundle, tempfile.TemporaryDirectory() as work:
        entry = bundle.getmember(member)
        if not entry.isfile() or not 0 < entry.size <= 1024**2:
            raise ValueError("invalid WASM archive entry")
        artifact = Path(work) / member
        with bundle.extractfile(entry) as source:
            artifact.write_bytes(source.read())
        [observed] = run_guest(artifact, guest, [request["args"]], reference)
    result = {"return": observed}
    if "answer" in request:
        submitted = request["answer"]
        result["matches"] = type(submitted) is int and submitted == observed
    print(json.dumps(result))
    return not result.get("matches", True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("export")
    train.add_argument("bundle", type=Path)
    train.add_argument("--out", type=Path, default=EVIDENCE)
    grade = modes.add_parser("apply")
    grade.add_argument("--archive", type=Path, default=EVIDENCE / "targets.tar.xz")
    grade.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    if args.mode == "export":
        export(args.bundle, args.out)
        return 0
    return apply(args.archive, json.load(sys.stdin), args.reference)


if __name__ == "__main__":
    raise SystemExit(main())
