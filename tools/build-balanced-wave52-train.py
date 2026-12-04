#!/usr/bin/env python3
"""Select distinct Wave 52 trajectories by settled coverage, family and repository."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from tinker_multilang.interaction_surface import (
    browser_surfaces,
    exchanges,
    frozen_paths,
    index_lineage,
    lineage,
)

LEGACY = (
    "wave52a-reactive",
    "wave52b-reactive",
    "wave52c-browser-assembled",
    "wave52c-control",
    "wave52c-ui",
)
NEW = ("wave52d-browser-rich", "wave52d-native-reactive", "wave52d-ui-control")
PROTECTED = {"protobuf", "kconfig", "calculator", "tic_tac_toe", "scpi"}


def rows(path):
    if path.exists():
        with path.open("rb") as stream:
            while line := stream.readline():
                yield stream.tell() - len(line), json.loads(line)


def family(row, repo, specs):
    uid = re.sub(r"-(?:drive|debug)$", "", row["id"])
    spec = specs.get(uid, {})
    track = row.get("track", "")
    if track in ("protobuf_descriptor", "kconfig_oldconfig", "scpi"):
        return track.split("_")[0]
    if track in ("mujoco", "sqlite_migration"):
        return track
    pair = str(spec.get("pair_id", "")).lower()
    slug = repo.rsplit("/", 1)[-1]
    if "expectedDisplay" in spec or "calculator" in pair or "calculator" in slug:
        return "calculator"
    if "moves" in spec or "tic-tac-toe" in pair or "tictactoe" in slug.replace("-", ""):
        return "tic_tac_toe"
    if "expectedText" in spec or "todo" in pair or "todo" in slug:
        return "todo"
    return repo


@dataclass(frozen=True)
class Candidate:
    uid: str
    path: Path
    offset: int
    repo: str
    family: str
    signatures: frozenset[str]
    rank: bytes

    def write(self, dest):
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            dest.write(stream.readline())


def choose(candidates):
    counts = Counter(key for item in candidates for key in item.signatures)
    selected = defaultdict(list)
    protected = defaultdict(list)
    for item in candidates:
        if item.family in PROTECTED:
            score = sum(1 / counts[key] for key in item.signatures)
            protected[item.family].append((-score, item.rank, item))
        else:
            selected[item.family].append(item)

    # Keep the qualified long tail. Add a share of the repetitive legacy groups
    # that grows with it, so they cannot occupy a majority of the pool.
    remaining = sum(map(len, selected.values()))
    ranked = {group: iter(sorted(items)) for group, items in protected.items()}
    while ranked and remaining:
        for group in sorted(ranked):
            if not remaining:
                break
            item = next(ranked[group], None)
            if item is None:
                del ranked[group]
                continue
            selected[group].append(item[2])
            remaining -= 1

    # Apply the brief's per-family limit after selection, even on a small input.
    total = sum(map(len, selected.values()))
    while total:
        group = max(PROTECTED, key=lambda group: (len(selected[group]), group))
        if len(selected[group]) * 100 <= total * 15:
            break
        selected[group].pop()
        total -= 1
    return [item for group in sorted(selected) for item in selected[group]]


def build(runs, out):
    out.mkdir(exist_ok=True, parents=True)
    specs = {}
    for folder in ("wave52c-browser-assembled", "wave52d-browser-rich"):
        for _, spec in rows(runs / folder / "catalog.jsonl"):
            specs[spec["id"]] = {
                k: spec[k]
                for k in ("pair_id", "expectedDisplay", "expectedText", "moves")
                if k in spec
            }
    frozen = index_lineage(frozen_paths(runs))
    reserved = set(frozen)
    seen_eval = set()
    seen_train = set()
    candidates = defaultdict(list)
    errors = []
    rejected = Counter()
    before = Counter()
    held_out = Counter()
    with TemporaryDirectory(dir=out) as temp:
        staging = Path(temp)
        with (staging / "eval.jsonl").open("wb") as evaluation:
            for folder in (*LEGACY, *NEW):
                path = runs / folder / "eval.jsonl"
                for offset, row in rows(path):
                    keys = lineage(row)
                    uid = row["id"]
                    if row.get("split") != "eval" or uid in seen_eval or keys & frozen:
                        if folder in LEGACY:
                            raise ValueError(f"{path}: invalid held-out episode {uid}")
                        rejected["invalid new held-out lineage"] += 1
                        continue
                    seen_eval.add(uid)
                    held_out[folder] += 1
                    reserved.update(keys)
                    Candidate(uid, path, offset, "", "", frozenset(), b"").write(
                        evaluation
                    )
        for folder in (*NEW, *LEGACY):
            path = (
                runs
                / folder
                / (
                    "sft.jsonl"
                    if folder == "wave52c-browser-assembled"
                    else "train.jsonl"
                )
            )
            for offset, row in rows(path):
                try:
                    uid = row["id"]
                    keys = lineage(row)
                    repo = next(value for label, value in keys if label == "repo")
                    if row.get("split") != "train":
                        raise ValueError("training input has non-train split")
                    if uid in seen_train or keys & reserved:
                        rejected["duplicate or reserved lineage"] += 1
                        continue
                    seen_train.add(uid)
                    group = family(row, repo, specs)
                    is_bridge = (row.get("task") or {}).get("worldMode") == "reactive"
                    target = "bridge" if is_bridge else "vloop"
                    before[target, group] += 1
                    calls = list(exchanges(row["messages"]))
                    if not calls:
                        raise ValueError("zero settled operations")
                    signatures = {op for op, _, _ in calls}
                    if is_bridge:
                        signatures.update(browser_surfaces(calls))
                    elif group in PROTECTED:
                        rejected["repetitive UI family"] += 1
                        continue
                    rank = sha256(f"wave52d:{uid}".encode()).digest()
                    candidates[target].append(
                        Candidate(
                            uid, path, offset, repo, group, frozenset(signatures), rank
                        )
                    )
                except (KeyError, StopIteration, TypeError, ValueError) as exc:
                    errors.append(
                        {"file": str(path), "offset": offset, "error": str(exc)}
                    )
        report = {
            "held_out_rows": len(seen_eval),
            "held_out_by_source": dict(held_out),
            "rejected": dict(rejected),
            "invalid": errors,
        }
        for target in ("bridge", "vloop"):
            selected = choose(candidates[target])
            if not selected:
                raise ValueError(f"empty {target} training mix")
            with (staging / f"{target}_train.jsonl").open("wb") as dest:
                for item in selected:
                    item.write(dest)
            family_counts = Counter(item.family for item in selected)
            report[target] = {
                "input_rows": sum(
                    count for (name, _), count in before.items() if target == name
                ),
                "rows": len(selected),
                "repos": len({item.repo for item in selected}),
                "family_counts": dict(sorted(family_counts.items())),
                "input_family_counts": {
                    group: count
                    for (name, group), count in sorted(before.items())
                    if name == target
                },
                "retained_by_source": dict(
                    Counter(item.path.parent.name for item in selected)
                ),
            }
        with (staging / "train.jsonl").open("wb") as training:
            for target in ("bridge", "vloop"):
                with (staging / f"{target}_train.jsonl").open("rb") as source:
                    shutil.copyfileobj(source, training)
        (staging / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
        for path in staging.iterdir():
            path.replace(out / path.name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/wave52d-assembled"))
    args = parser.parse_args()
    report = build(args.runs, args.out)
    for target in ("bridge", "vloop"):
        summary = report[target]
        print(
            f"{target}: {summary['rows']}/{summary['input_rows']} rows from {summary['repos']} repositories"
        )
    return bool(report["invalid"])


if __name__ == "__main__":
    sys.exit(main())
