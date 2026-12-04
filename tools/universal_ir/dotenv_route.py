"""Publish the full dotenv module graph through the existing package route."""
import argparse
import json
from pathlib import Path
import subprocess

from build import ROOT, save, lines
from package_routes import package
from receipts import REPO_PROTOCOL, key, protocol, read, validate_handles, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/lm-pseudo-parsers-routes")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    package_data = json.loads(subprocess.check_output([
        "node", ROOT / "tools/lm_pseudo/dotenv/corpus.mjs", "package",
    ]))
    identity = key([protocol((*REPO_PROTOCOL, "tools/universal_ir/package_routes.py",
                              "tools/universal_ir/dotenv_route.py", "tools/lm_pseudo/dotenv/corpus.mjs"),
                             (("node", "--version"), ("bwrap", "--version"))), package_data])
    receipt = args.out / "receipts/whole-package.json"
    previous = read(receipt, identity, lambda result: validate_handles(args.out / "artifacts", [result[1]]))
    if previous is None:
        previous = package(package_data, args.out / "artifacts")
        write(receipt, identity, previous)
    row, handle, messages = previous
    public = row["verifier"]["public_cases"]
    private = row["verifier"]["private_cases"]
    save(args.out / "train.jsonl", lines([row]))
    save(args.out / "reference-train.jsonl", lines([messages]))
    audit = {
        "id": row["id"], "source_files": row["source_files"], "artifact": handle,
        "public_cases": [case["fixture"]["id"] for case in public],
        "private_cases": [case["fixture"]["id"] for case in private],
        "final_verified": messages["passed"], "public_replay_rows": 1,
    }
    save(args.out / "audit.json", json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
