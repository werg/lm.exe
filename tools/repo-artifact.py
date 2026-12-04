"""Publish a target repository or verify an existing handle in a fresh checkout."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from tinker_multimodal.repo_artifact import checkout, publish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    pack = sub.add_parser("publish")
    pack.add_argument("tree", type=Path)
    pack.add_argument("contract", type=Path, help="JSON with language, entry, build_cmd, run_interface")
    verify = sub.add_parser("verify")
    verify.add_argument("artifact_id")
    args = parser.parse_args()
    if args.action == "publish":
        handle = publish(args.tree, args.store, **json.loads(args.contract.read_text()))
    else:
        with checkout(args.store, args.artifact_id) as (handle, _):
            pass
    print(json.dumps(handle, sort_keys=True))


if __name__ == "__main__":
    main()
