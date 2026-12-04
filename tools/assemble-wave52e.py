#!/usr/bin/env python3
"""Stage disjoint Wave 52E additions while preserving the published Wave 52D pool."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from tinker_multilang.interaction_surface import frozen_paths, index_lineage, lineage

SOURCES = ("wave52e-browser-rich", "wave52e-native-reactive", "wave52e-ui")


def prepare(runs, out):
    out.mkdir(parents=True, exist_ok=True)
    frozen = index_lineage(frozen_paths(runs))
    prior_train = index_lineage(
        runs / "curriculum-v17" / f"wave52_balanced_{kind}_train.jsonl"
        for kind in ("bridge", "vloop")
    )
    prior_eval = index_lineage([runs / "wave52d-assembled/eval.jsonl"])
    blocked = {"train": frozen | prior_eval, "eval": frozen | prior_train}
    previous_ids = {value for kind, value in prior_train | prior_eval if kind == "id"}
    selected = {"train": Counter(), "eval": Counter()}
    rejected = []
    with tempfile.TemporaryDirectory(dir=out) as temp:
        staging = Path(temp)
        for split, name in (("eval", "eval.jsonl"), ("train", "train.jsonl")):
            other = "train" if split == "eval" else "eval"
            with (staging / name).open("wb") as target:
                for source in SOURCES:
                    path = runs / source / f"{split}.jsonl"
                    if not path.exists():
                        continue
                    with path.open("rb") as stream:
                        for line in stream:
                            row = json.loads(line)
                            uid = row["id"]
                            keys = lineage(row)
                            if row.get("split") != split:
                                raise ValueError(f"{path}: incorrect split for {uid}")
                            collisions = keys & blocked[split]
                            if collisions or uid in previous_ids:
                                rejected.append(
                                    {
                                        "id": uid,
                                        "source": source,
                                        "split": split,
                                        "reason": (
                                            "opposite or frozen lineage"
                                            if collisions
                                            else "duplicate ID"
                                        ),
                                    }
                                )
                                continue
                            previous_ids.add(uid)
                            blocked[other].update(keys)
                            selected[split][source] += 1
                            target.write(line)
        if not selected["train"] or not selected["eval"]:
            raise ValueError(
                "the wave requires both fresh training and held-out examples"
            )
        report = {"retained_by_source": selected, "rejected": rejected}
        (staging / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
        for path in staging.iterdir():
            path.replace(out / path.name)
    return report


def split_qualified(out):
    lengths = {
        row["sha256"]: row["tokens"]
        for row in map(json.loads, (out / "rendered-lengths.jsonl").open())
    }
    report = {}
    with (
        (out / "sft.jsonl").open("rb") as rows,
        tempfile.TemporaryDirectory(dir=out) as temp,
    ):
        staging = Path(temp)
        counts = Counter()
        maxima = Counter()
        with (
            (staging / "bridge_train.jsonl").open("wb") as bridge,
            (staging / "vloop_train.jsonl").open("wb") as visual,
        ):
            for line in rows:
                row = json.loads(line)
                bucket = (
                    "bridge"
                    if (row.get("task") or {}).get("worldMode") == "reactive"
                    else "vloop"
                )
                tokens = lengths[sha256(line).hexdigest()]
                if not 0 < tokens <= 65536:
                    raise ValueError(f"{row['id']} exceeds the Inkling context budget")
                counts[bucket] += 1
                maxima[bucket] = max(maxima[bucket], tokens)
                (bridge if bucket == "bridge" else visual).write(line)
        for bucket in ("bridge", "vloop"):
            report[bucket] = {"rows": counts[bucket], "max_tokens": maxima[bucket]}
        for path in staging.iterdir():
            path.replace(out / path.name)
    (out / "renderer_qualification.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/wave52e-assembled"))
    parser.add_argument("--split-qualified", action="store_true")
    args = parser.parse_args()
    report = (
        split_qualified(args.out)
        if args.split_qualified
        else prepare(args.runs, args.out)
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
