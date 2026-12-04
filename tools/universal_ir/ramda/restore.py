"""Restore the frozen Ramda development package and run its native fixture batches."""
import argparse
import json
from pathlib import Path
import tarfile

from tinker_multimodal.pseudo_package import verify_package
from tinker_multimodal.repo_artifact import checkout

from qualify import HERE, sha

ARCHIVE = HERE / "evidence/ramda-0.28.0.tar.xz"
ARCHIVE_SHA256 = "7c1c081ea0be48396766e626fb49c9d43541b4183e58018108df570d2cdcd755"


def restore(out):
    if sha(ARCHIVE.read_bytes()) != ARCHIVE_SHA256:
        raise ValueError("portable Ramda archive digest changed")
    out.mkdir(parents=True)
    with tarfile.open(ARCHIVE) as package:
        package.extractall(out, filter="data")
    report = json.loads((out / "report.json").read_bytes())
    for name, key in (("native-fixtures.jsonl", "native_fixtures_sha256"), ("ir.json", "shared_ir_sha256"),
                      ("native-sources.json", "native_sources_sha256")):
        if sha((out / name).read_bytes()) != report[key]:
            raise ValueError(f"{name}: portable file digest changed")
    descriptor = json.loads((out / "artifact.json").read_bytes())
    [row] = map(json.loads, (out / "development.jsonl").read_text().splitlines())
    verifier = row["verifier"]
    if row["split"] != "dev" or descriptor != report["artifact"]:
        raise ValueError("portable task lost its development status or artifact")
    cases = verifier["public_cases"] + verifier["private_cases"]
    with checkout(out / "artifacts", descriptor["artifact_id"]) as (actual, root):
        if actual != descriptor:
            raise ValueError("restored artifact contract differs from receipt")
        result = verify_package(descriptor, root, cases, public_feedback=False)
    if not result["passed"] or result["module_count"] != report["compiled_modules"]:
        raise ValueError("restored artifact failed the native development fixture batches")
    print(json.dumps({"modules": result["module_count"],
                      "verified_assertions": sum(len(case["fixture"]["calls"]) for case in cases),
                      "artifact_id": descriptor["artifact_id"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    restore(parser.parse_args().out)
