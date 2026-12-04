#!/usr/bin/env python3
"""Seal a project-disjoint native package panel from existing dev verifier rows."""

import argparse
from pathlib import Path

from alternating import row_lineages, rows, validate_public, write
from alternating_crossplay import freeze_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--dev", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = rows(args.public / "encoder.jsonl")
    public = validate_public(raw, "encoder")
    roots = {repo for row in raw for repo in row_lineages(row)}
    cases = []
    for path in args.dev:
        for row in rows(path):
            if row["split"] != "dev":
                raise ValueError("Only withheld development source rows may enter the matrix panel")
            if row_lineages(row) & roots:
                continue
            verifier = row["verifier"]
            if verifier["target_contract"]["run_interface"] != {"kind": "pseudo_apply", "exports": ["commonjs"]}:
                raise ValueError("Held panel requires the real package Apply ABI")
            for case in verifier["private_cases"]:
                cases.append({
                    "id": f"{row['id']}/{case['fixture']['id']}", "package_id": row["id"], "split": "heldout",
                    **{key: row[key] for key in ("oss_repo", "oss_commit", "oss_license")},
                    "provenance": row.get("provenance", {}),
                    "entry": row["source_entry"], "fixture": case["fixture"], "native": case["observable"],
                    "sources": {name: verifier["workspace_files"][name] for name in row["source_files"]},
                })
    checked = freeze_cases(cases, public, roots)
    write(args.out, {"cases": cases, "native_case_count": len(checked),
                     "native_projects": sorted({case["project"] for case in checked.values()})})


if __name__ == "__main__":
    main()
