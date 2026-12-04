"""Compare a sampled MP residual with the executed Similix F1 baseline."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile

from run import HERE

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "training"))


def execute(candidate, bundle, racket, addon):
    from tinker_multimodal.transform_cli import OUTPUT_LIMIT, invoke

    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        harness = root / "harness"
        harness.mkdir()
        for filename in ("similix.scm", "witness.scm"):
            shutil.copy2(HERE / filename, harness)
        shutil.copytree(bundle / "upstream" / "system", harness / "system",
                        ignore=shutil.ignore_patterns("spec.sim", "cogen.sim"))
        trial = root / "trial"
        trial.mkdir()
        shutil.copy2(bundle / "mp" / "MP-int.adt", trial)
        (trial / "f1-target.sim").write_text(candidate)
        mounts = ["--ro-bind", "/usr", "/usr", "--dev", "/dev", "--tmpfs", "/tmp",
                  "--ro-bind", str(racket.parent.parent), str(racket.parent.parent),
                  "--ro-bind", str(addon), str(addon),
                  "--ro-bind", str(harness), "/harness", "--bind", str(trial), "/trial"]
        for name in ("/bin", "/lib", "/lib64"):
            path = Path(name)
            if path.is_symlink():
                mounts.extend(("--symlink", os.readlink(path), name))
            elif path.exists():
                mounts.extend(("--ro-bind", name, name))
        status, _, stderr, _ = invoke(
            mounts, [str(racket), "-I", "r5rs", "-f", "/harness/similix.scm", "--",
                     "/harness/system/", "observe-f1", "/harness/witness.scm", "mp"],
            cwd="/trial", env={"PLTADDONDIR": str(addon)}, seconds=30,
        )
        if status:
            return None, stderr.decode(errors="replace")[-2000:]
        observations = trial / "observe-f1-results.scm"
        try:
            info = observations.lstat()
        except FileNotFoundError:
            return None, "missing observations artifact"
        if not stat.S_ISREG(info.st_mode) or info.st_size > OUTPUT_LIMIT:
            return None, "invalid observations artifact"
        return observations.read_bytes(), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("sample", type=Path, help="directory produced by sample_mp.py")
    args = parser.parse_args()
    racket_executable = shutil.which("racket")
    if racket_executable is None:
        parser.error("Racket must be on PATH")
    racket = Path(racket_executable).resolve()
    addon = Path(subprocess.check_output(
        [racket, "-e", "(display (find-system-path 'addon-dir))"], text=True
    )).resolve()
    reference = (args.bundle / "mp" / "f1-target.sim").read_text()
    expected = (args.bundle / "mp" / "interpreted.scm").read_bytes()
    baseline, error = execute(reference, args.bundle, racket, addon)
    if baseline != expected:
        raise RuntimeError(f"Exact Similix baseline failed under the scoring protocol: {error}")
    candidate = (args.sample / "candidate.sim").read_text()
    from tinker_multimodal.transform_cli import VerificationError

    observed, failure = None, "empty_completion"
    if candidate.strip():
        try:
            observed, failure = execute(candidate, args.bundle, racket, addon)
        except VerificationError as error:
            failure = str(error)
    if observed is not None:
        (args.sample / "candidate-observations.scm").write_bytes(observed)
    evidence = {
        "subject": "mp",
        "projection": "F1",
        "similix_baseline": "passed",
        "sample": "passed" if observed == expected else "failed",
        "reason": failure or ("observational_match" if observed == expected
                              else "return_or_final_store_mismatch"),
        "expected_observations_sha256": hashlib.sha256(expected).hexdigest(),
        "candidate_sha256": hashlib.sha256(candidate.encode()).hexdigest(),
    }
    (args.sample / "comparison.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
