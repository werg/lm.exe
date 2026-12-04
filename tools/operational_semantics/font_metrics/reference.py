"""Reproduce a reference IR using only a restored training source archive and its row."""
import argparse
import json
from pathlib import Path
import subprocess
import tarfile

from fetch import ROOT, sha

HERE = Path(__file__).resolve().parent


def rebuild(row):
    archive = ROOT / row["verifier"]["workspace_tar_gz"]
    if sha(archive.read_bytes()) != archive.name.split(".")[0]:
        raise ValueError("source archive digest mismatch")
    with tarfile.open(archive, "r:gz") as src:
        if src.extractfile("metrics.js").read() != (HERE / "kernel.js").read_bytes():
            raise ValueError("unknown source program")
        program = json.load(src.extractfile("data.json"))
    result = subprocess.run(["node", str(HERE / "reference.mjs")],
                            input=json.dumps({"coordinates":row["static_normalized_coordinates"],
                                              "program":program}).encode(), capture_output=True,
                            timeout=30, check=True).stdout
    if sha(result) != row["expected_artifact_sha256"]:
        raise ValueError("reconstructed IR differs from the native-qualified artifact")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("id")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    with args.rows.open() as records:
        row = next(row for line in records if (row := json.loads(line))["id"] == args.id)
    args.destination.write_bytes(rebuild(row))
