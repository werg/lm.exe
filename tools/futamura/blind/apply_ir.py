"""Restore native-verified targets as shared IR and replay the private native observations."""
import argparse
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cross_ir"))
from lower import compile_file, dumps, parse, read, render, replay, run, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--racket", default=shutil.which("racket"))
    parser.add_argument("--max-calls", type=int, default=640)
    parser.add_argument("--memoize", action="store_true", help="memoize pure local recursive residual procedures")
    args = parser.parse_args()
    if not 1 <= args.max_calls <= 65_536:
        parser.error("--max-calls must be between 1 and 65536")
    args.output.mkdir(parents=True, exist_ok=True)
    reference = args.reference / "report.json"
    native = json.loads(reference.read_bytes())
    source = (HERE.parent / "cross_ir/runtime.js").read_text()
    if source.count("fuel = 640;") != 1:
        raise ValueError("unexpected shared Scheme runtime budget declaration")
    runtime = run("compile", source=source.replace("fuel = 640;", f"fuel = {args.max_calls};"))
    matrix = {}
    for family, subject in native["subjects"].items():
        if subject["status"] != "verified":
            raise ValueError(f"{family}: expected verified native target")
        folder = args.reference / family
        inputs = folder / "private/inputs.scm"
        values = folder / "private/native.scm"
        if sha(inputs.read_bytes()) != subject["input_sha256"] or sha(values.read_bytes()) != subject["native_sha256"]:
            raise ValueError(f"{family}: private inputs or native outputs differ from the frozen receipt")
        [arguments] = read(inputs, args.racket)
        [expected] = read(values, args.racket)
        cases = [{"args": a, "expected": b} for a, b in zip(arguments, expected, strict=True)]
        if len(cases) != subject["cases"]:
            raise ValueError(f"{family}: invalid native count")
        for stage, record in subject["stages"].items():
            route = {"direct-target": "f1", "compile-f2": "f2", "compile-f3": "f3"}.get(stage)
            if route is None:
                continue
            target = folder / f"{route}.sim"
            if sha(target.read_bytes()) != record["sha256"]:
                raise ValueError(f"{family}/{route}: target bytes differ from the frozen receipt")
            ir = compile_file(target, args.racket, len(arguments[0]), runtime, memoize=args.memoize)
            compact = render(ir)
            restored = parse(compact)
            if dumps(restored) != dumps(ir):
                raise ValueError(f"{family}/{route}: shared IR serialization changed execution instructions")
            (args.output / f"{family}-{route}.ir.txt").write_text(compact + "\n")
            result = replay(restored, cases)
            matrix[f"{family}/{route}"] = {**result, "residual_sha256": record["sha256"],
                                            "ir_sha256": sha(dumps(ir).encode()), "ir_bytes": len(compact.encode())}
    if not matrix:
        raise ValueError("the bundle has no verified generated targets")
    receipt = {"reference_sha256": sha(reference.read_bytes()), "max_calls": args.max_calls, "memoize": args.memoize, "matrix": matrix}
    (args.output / "report.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({key: record["passed"] for key, record in matrix.items()}))
    return any(record["passed"] != record["total"] for record in matrix.values())


if __name__ == "__main__":
    raise SystemExit(main())
