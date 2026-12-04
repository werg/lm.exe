#!/usr/bin/env python3
"""Grade JSON responses against the observed operational semantics panel."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))

from tinker_multimodal.semantic_json import observation


def canonical(value):
    return observation(json.dumps(value, ensure_ascii=False, allow_nan=False).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "runs/operational-semantics-farm")
    parser.add_argument("--predictions", type=Path, required=True, help="JSONL records with id and result")
    parser.add_argument("--split", choices=("train", "blind"), default="blind")
    args = parser.parse_args()
    audit = json.loads((args.data / "audit.json").read_text())
    rows = (json.loads((args.data / "rows" / (key.replace("/", "__") + ".json")).read_text())
            for key in audit["native_cases"])
    expected = {row["id"]: row for row in rows if row["split"] == args.split}
    if not expected:
        raise ValueError(f"No native observations in {args.split}")
    predictions = {}
    for line in args.predictions.read_text().splitlines():
        row = json.loads(line)
        key = row["id"]
        if key not in expected or key in predictions:
            raise ValueError(f"Unknown or duplicate prediction id {key}")
        predictions[key] = canonical(row["result"])

    scores = Counter()
    totals = Counter()
    misses = {}
    for key, row in expected.items():
        language = row["language"]
        totals[language] += 1
        if key not in predictions:
            misses[key] = "missing"
        elif predictions[key] != canonical(row["observed"]):
            misses[key] = "mismatch"
        else:
            scores[language] += 1
    print(json.dumps({"grades": {language: {"passed": scores[language], "cases": total}
                                for language, total in sorted(totals.items())}, "misses": misses}, indent=2))
    return int(bool(misses))


if __name__ == "__main__":
    raise SystemExit(main())
