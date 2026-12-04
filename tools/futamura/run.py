"""Generate and execute the three Futamura projections with pinned Similix."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

UPSTREAM = "https://github.com/shih-liang/Similix"
COMMIT = "44ac2d70fbb1367bb6029d1267a7adc282b5415a"
LICENSE = "GPL-2.0-or-later"
HERE = Path(__file__).resolve().parent
SUBJECTS = {
    "mixwell": ("mw-int.sim", "mw-int.adt", "app.mw"),
    "combinators": ("com-int.sim", "com-int.adt", "thunk.adt",
                    "com-defs.sim", "com-defs.adt", "evens.com"),
    "mp": ("MP-int.sim", "MP-int.adt", "power.MP"),
}
STAGES = {
    "interpret": "interpreted.scm",
    "direct-target": "f1-target.sim",
    "direct-compiler": "f2-compiler.sim",
    "derived-compiler": "f3-compiler.sim",
    "compile-f2": "f2-target.sim",
    "compile-f3": "f3-target.sim",
    "run-f1": "run-f1-results.scm",
    "run-f2": "run-f2-results.scm",
    "run-f3": "run-f3-results.scm",
}
TARGET_ADTS = {"mixwell": ("mw-int.adt",), "combinators": ("com-int.adt", "thunk.adt"),
               "mp": ("MP-int.adt",)}
DIRECT_SPECIALIZATION = {"generate-cogen", "direct-target", "direct-compiler"}
TIMEOUT = 60


def fetch(root):
    upstream = root / "upstream"
    subprocess.run(["git", "init", "-q", upstream], check=True, timeout=TIMEOUT)
    subprocess.run(
        ["git", "-C", upstream, "fetch", "-q", "--depth=1", UPSTREAM, COMMIT],
        check=True, timeout=TIMEOUT,
    )
    subprocess.run(
        ["git", "-C", upstream, "checkout", "-q", "--detach", "FETCH_HEAD"],
        check=True, timeout=TIMEOUT,
    )
    checked_out = subprocess.check_output(
        ["git", "-C", upstream, "rev-parse", "HEAD"], text=True, timeout=TIMEOUT,
    ).strip()
    if checked_out != COMMIT:
        raise RuntimeError(f"Expected Similix {COMMIT}, got {checked_out}")


def run_stage(root, stage, subject=None):
    workspace = root / subject if subject else root
    filename = STAGES[stage] if subject else "cogen-derived.sim"
    artifact = workspace / filename
    artifact.unlink(missing_ok=True)
    command = [
        "racket", "-I", "r5rs", "-f", root / "similix.scm", "--",
        str(root / "upstream" / "system") + "/", stage,
    ]
    if subject:
        command += [root / "witness.scm", subject]
    log = workspace / f"{stage}.log"
    with log.open("w") as stream:
        subprocess.run(
            command, cwd=workspace, stdout=stream, stderr=subprocess.STDOUT,
            check=True, timeout=TIMEOUT,
        )
    contents = artifact.read_bytes()
    if not contents:
        raise RuntimeError(f"{stage} emitted an empty artifact. See {log}")
    return {"path": str(artifact.relative_to(root)), "bytes": len(contents),
            "sha256": hashlib.sha256(contents).hexdigest()}


def run_subject(root, subject):
    workspace = root / subject
    workspace.mkdir()
    for source in SUBJECTS[subject]:
        shutil.copy2(root / "upstream" / "examples" / source, workspace)
    stages = {}
    for stage in STAGES:
        try:
            stages[stage] = run_stage(root, stage, subject)
        except (OSError, RuntimeError, subprocess.SubprocessError) as failure:
            log = workspace / f"{stage}.log"
            return {"status": "failed", "stages": stages,
                    "failure": f"{stage}: {failure}. See {log}"}
    return {
        "status": "passed",
        "stages": stages,
        "compilers_byte_identical": (
            stages["direct-compiler"]["sha256"] == stages["derived-compiler"]["sha256"]
        ),
        "targets_byte_identical": len({
            stages[stage]["sha256"] for stage in ("direct-target", "compile-f2", "compile-f3")
        }) == 1,
    }


def verify(root):
    runner = subprocess.check_output(["racket", "--version"], text=True,
                                     timeout=TIMEOUT).strip()
    root.mkdir(parents=True)
    for filename in ("similix.scm", "witness.scm", "run.py"):
        shutil.copy2(HERE / filename, root)
    fetch(root)
    cogen = run_stage(root, "generate-cogen")
    with ThreadPoolExecutor(max_workers=len(SUBJECTS)) as executor:
        futures = {subject: executor.submit(run_subject, root, subject)
                   for subject in SUBJECTS}
        results = {subject: future.result() for subject, future in futures.items()}
    manifest = {"upstream": UPSTREAM, "commit": COMMIT, "license": LICENSE,
                "runtime": runner, "generator": cogen, "subjects": results}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for subject, result in results.items():
        print(f"{subject}: {result.get('failure', result['status'])}")
    print(root / "manifest.json")
    return 0 if all(result["status"] == "passed" for result in results.values()) else 1


def replay(bundle, output, stage, subject):
    output.mkdir(parents=True)
    for filename in ("similix.scm", "witness.scm"):
        shutil.copy2(bundle / filename, output)
    excluded = ["cogen.sim"]
    if stage not in DIRECT_SPECIALIZATION:
        excluded.append("spec.sim")
    upstream = output / "upstream"
    shutil.copytree(bundle / "upstream" / "system", upstream / "system",
                    ignore=shutil.ignore_patterns(*excluded))
    for filename in ("README", "COPYING"):
        shutil.copy2(bundle / "upstream" / filename, upstream)
    if subject:
        destination = output / subject
        destination.mkdir()
        source = bundle / subject
        if stage.startswith("run-"):
            inputs = (*TARGET_ADTS[subject], "interpreted.scm", f"{stage[4:]}-target.sim")
        else:
            inputs = SUBJECTS[subject]
            if stage == "derived-compiler":
                shutil.copy2(bundle / "cogen-derived.sim", output)
            elif stage.startswith("compile-"):
                interpreter = SUBJECTS[subject][0]
                inputs = tuple(filename for filename in inputs if filename != interpreter)
                inputs += (f"{stage[8:]}-compiler.sim",)
        for filename in inputs:
            shutil.copy2(source / filename, destination)
    return run_stage(output, stage, subject)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    verify_parser = subparsers.add_parser("verify", help="generate a fresh evidence bundle")
    verify_parser.add_argument("output", type=Path)
    replay_parser = subparsers.add_parser("replay", help="run an existing stage from a bundle")
    replay_parser.add_argument("bundle", type=Path)
    replay_parser.add_argument("stage", choices=("generate-cogen", *STAGES))
    replay_parser.add_argument("--subject", choices=SUBJECTS)
    replay_parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        return verify(args.output.resolve())
    if (args.stage == "generate-cogen") == bool(args.subject):
        replay_parser.error("--subject is required for interpreter stages only")
    artifact = replay(args.bundle.resolve(), args.output.resolve(), args.stage, args.subject)
    print(json.dumps(artifact, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
