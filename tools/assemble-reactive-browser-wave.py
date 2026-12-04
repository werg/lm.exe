#!/usr/bin/env python3
"""Replay and assemble qualified browser shards against the frozen and native splits."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multilang.interaction_surface import frozen_paths, index_lineage, lineage
from tinker_multilang.browser_world import playwright_event
from tinker_multilang.reactive import verified_messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--seed-catalog",
        type=Path,
        default=ROOT / "catalog/browser-exec-journeys.jsonl",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    catalogs = [args.seed_catalog, *(root / "catalog.jsonl" for root in args.shards)]
    specs = {
        s["id"]: s
        for path in catalogs
        if path.exists()
        for s in map(json.loads, path.open())
    }
    frozen = index_lineage(frozen_paths(args.runs))
    by_split = {
        split: index_lineage(
            path
            for group in (
                "wave52a-reactive",
                "wave52b-reactive",
                "wave52c-control",
                "wave52c-ui",
            )
            if (path := args.runs / group / (split + ".jsonl")).exists()
        )
        for split in ("train", "eval")
    }
    seen = set()
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        base = Path(tmp)
        for name in ("eval", "train", "catalog", "rejected"):
            (base / (name + ".jsonl")).touch()
        # Reserve held-out provenance before admitting training rows.
        for split, other in (("eval", "train"), ("train", "eval")):
            for shard in args.shards:
                path = shard / (split + ".jsonl")
                if not path.exists():
                    continue
                with path.open() as rows, (base / path.name).open("a") as out, (
                    base / "catalog.jsonl"
                ).open("a") as catalog, (base / "rejected.jsonl").open("a") as rejected:
                    for number, line in enumerate(rows, 1):
                        try:
                            row = json.loads(line)
                            if row["id"] in seen:
                                continue
                            spec = specs[row["id"]]
                            keys = lineage(row)
                            if keys & frozen or keys & by_split[other]:
                                raise ValueError(
                                    "lineage overlaps opposite split or frozen input"
                                )
                            if (
                                row["split"] != split
                                or not row["metadata"]["deterministic_2x"]
                            ):
                                raise ValueError("unverified split or recording")
                            task = row["task"]
                            events = task["initialWorld"]["events"]
                            for i, event in enumerate(events):
                                if event.get("kind") == "playwright_action":
                                    events[i] = playwright_event(event)
                            for effect in task["expectedEffects"]:
                                result = effect.get("result")
                                if (
                                    effect["operation"] == "event.recv"
                                    and result.get("kind") == "playwright_action"
                                ):
                                    effect["result"] = playwright_event(result)
                            row["messages"] = verified_messages(
                                row["task"], spec["entry"]
                            )
                            print(json.dumps(row, separators=(",", ":")), file=out)
                            print(json.dumps(spec, separators=(",", ":")), file=catalog)
                            by_split[split].update(keys)
                            seen.add(row["id"])
                        except Exception as exc:
                            print(
                                json.dumps(
                                    {
                                        "input": str(path),
                                        "line": number,
                                        "error": str(exc),
                                    }
                                ),
                                file=rejected,
                            )
        for path in base.iterdir():
            path.replace(args.out / path.name)


if __name__ == "__main__":
    main()
