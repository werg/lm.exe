"""Verify acceptance and semantic rejection for substituted G, C and T artifacts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
VALID = {"generator": "cogen-derived.sim", "compiler": "f3-compiler.sim", "target": "takl/f3.sim"}
WRONG_TARGET = b"(define (compiled-entry args) (car args))\n"
WRONG_COMPILER = b"(define (generated-compiler pattern entry) (list (list 'define (list entry 'args) '(car args))))\n"
WRONG_GENERATOR = b"(define (generated-cogen pattern entry) (list '" + WRONG_COMPILER.strip() + b"))\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reference = json.loads((args.reference / "report.json").read_bytes())
    if reference["route"] != "reference" or any(row["status"] != "verified" for row in reference["subjects"].values()):
        raise ValueError("the reference run must pass before testing artifact substitution")

    def check(job):
        role, accepted, contents = job
        outcome = "positive" if accepted else "negative"
        directory = args.output / f"{role}-{outcome}"
        directory.mkdir(exist_ok=True)
        candidate = directory / "candidate.sim"
        # Bytes differ from the reference even for a semantically equivalent submission.
        candidate.write_bytes(b"; independent artifact submission\n" + contents)
        command = [sys.executable, str(HERE / "verify.py"), "--out", str(directory), f"--{role}", str(candidate)]
        if role == "target" or not accepted:
            command.extend(["--guest", "takl"])
        process = subprocess.run(command, capture_output=True, timeout=240, check=False)
        (directory / "stdout.log").write_bytes(process.stdout)
        (directory / "stderr.log").write_bytes(process.stderr)
        report = json.loads((directory / "report.json").read_bytes())
        subjects = report["subjects"]
        if accepted:
            passed = process.returncode == 0 and all(row["status"] == "verified" for row in subjects.values())
        else:
            passed = process.returncode == 1 and subjects["takl"]["error"].endswith("disagrees with direct Scheme")
        return {"role": role, "expected": outcome, "passed": passed,
                "cases": sum(row["cases"] for row in subjects.values()),
                "sha256": report["submitted_sha256"]}

    jobs = [(role, True, (args.reference / filename).read_bytes()) for role, filename in VALID.items()]
    jobs.extend((role, False, contents) for role, contents in
                zip(VALID, (WRONG_GENERATOR, WRONG_COMPILER, WRONG_TARGET), strict=True))
    with ThreadPoolExecutor(max_workers=3) as workers:
        controls = list(workers.map(check, jobs))
    (args.output / "report.json").write_text(json.dumps(controls, indent=2) + "\n")
    print(json.dumps(controls))
    return any(not row["passed"] for row in controls)


if __name__ == "__main__":
    raise SystemExit(main())
