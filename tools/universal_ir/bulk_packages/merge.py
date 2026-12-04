#!/usr/bin/env python3
"""Merge completed bulk snapshots without counting packages or imports twice."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from collect import export, key
from receipts import validate_handles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/ir-bulk-packages"))
    parser.add_argument("--snapshot", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.out = args.out or args.root / "merged"
    picked, failures, screening = {}, {}, {}
    manifests = {}
    frozen_splits = {}
    for folder in args.snapshot:
        report = json.loads((folder / "report.json").read_text())
        manifests[str(folder)] = {
            "rows": report["rows"],
            "qualified_upstream_assertions": report["qualified_upstream_assertions"],
        }
        screening.update({str(folder) + "/" + key: value for key, value in report["static_screen"].items()})
        failures.update({str(folder) + "/" + key: value for key, value in report["rejections"].items()})
        for split in ("train", "dev"):
            for line in (folder / f"{split}.jsonl").read_text().splitlines():
                row = json.loads(line)
                previous = report["qualified"][row["id"]]
                if (row["split"] != split or previous["oss_repo"] != row["oss_repo"]
                        or previous["oss_commit"] != row["oss_commit"]
                        or previous.get("row_sha256", key(row)) != key(row)):
                    raise ValueError(f"{row['id']} differs from its frozen snapshot certificate")
                validate_handles(args.root / "artifacts", [previous["artifact"]])
                candidate = {**previous, "row": row}
                project = row["oss_repo"].lower().removesuffix(".git")
                repos = {pin["repository"].lower().removesuffix(".git") for pin in row["provenance"].values()}
                locked = {frozen_splits[repo] for repo in repos if repo in frozen_splits}
                if len(locked) > 1:
                    failures[f"{folder}/{row['id']}"] = "dependency closure crosses a frozen split"
                    continue
                chosen_split = next(iter(locked)) if locked else split
                old = picked.get(project)
                if old is None or (
                    candidate["band"] == "multimodule", candidate["cases"]
                ) > (old["band"] == "multimodule", old["cases"]):
                    picked[project] = candidate
                    frozen_splits.update({repo: chosen_split for repo in repos})
    export(SimpleNamespace(out=args.out), picked, failures, screening, set(), frozen_splits=frozen_splits)
    (args.out / "snapshots.json").write_text(json.dumps(manifests, indent=2) + "\n")


if __name__ == "__main__":
    main()
