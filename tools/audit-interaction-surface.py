#!/usr/bin/env python3
"""Audit settled tool calls in JSONL files or recursively in dataset directories."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from tinker_multilang.interaction_surface import (
    compact,
    summarize,
    frozen_paths,
    index_lineage,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path, default=[Path("runs")])
    parser.add_argument("--out", type=Path, default=Path("runs/interaction-surface"))
    parser.add_argument("--update-stage-audits", action="store_true")
    parser.add_argument("--require-disjoint", action="store_true")
    parser.add_argument(
        "--frozen-runs",
        type=Path,
        help="Compare candidate rows with all frozen suites under this runs directory",
    )
    args = parser.parse_args()
    paths = sorted(
        {
            p
            for item in args.inputs
            for p in (item.rglob("*.jsonl") if item.is_dir() else [item])
        }
    )
    ledger = summarize(paths)
    if args.frozen_runs:
        frozen = frozen_paths(args.frozen_runs)
        ledger["frozen_inputs"] = list(map(str, frozen))
        ledger["frozen_overlap"] = sorted(index_lineage(paths) & index_lineage(frozen))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "interaction_surface_ledger.json").write_text(
        json.dumps(ledger, indent=2) + "\n"
    )
    lines = [
        "# Settled tool exchanges",
        "",
        "| Surface | Calls | Distinct rows | Repositories |",
        "|---|---:|---:|---:|",
    ]
    for k, v in ledger["classes"].items():
        lines.append(
            f"| {k} | {v['total_calls']} | {v['distinct_rows']} | {v['distinct_oss_repos']} |"
        )
    for title, key in (
        ("Settled operations", "operations"),
        ("Browser surfaces", "browser_surfaces"),
        ("Recorded interaction modes", "interaction_modes"),
    ):
        lines.extend(["", "## " + title, "", "| Name | Count |", "|---|---:|"])
        for name, value in sorted(ledger[key].items()):
            lines.append(
                f"| {name} | {value['total_calls'] if isinstance(value,dict) else value} |"
            )
    lines.extend(
        ["", f"Train/eval lineage collisions: {len(ledger['lineage_overlap'])}."]
    )
    if "frozen_overlap" in ledger:
        lines.append(
            f"Frozen lineage collisions: {len(ledger['frozen_overlap'])} across {len(ledger['frozen_inputs'])} inputs."
        )
    (args.out / "interaction_surface_scoreboard.md").write_text("\n".join(lines) + "\n")
    if args.update_stage_audits:
        for directory in sorted({p.parent for p in paths}):
            target = directory / "audit.json"
            if (
                any(
                    p.parent == directory
                    and p.name in ("train.jsonl", "eval.jsonl", "metrics.jsonl")
                    for p in paths
                )
                or target.is_file()
            ):
                audit = json.loads(target.read_text()) if target.is_file() else {}
                audit["interaction_surface"] = compact(
                    summarize(p for p in paths if p.parent == directory)
                )
                target.write_text(json.dumps(audit, indent=2) + "\n")
    return int(
        bool(
            ledger["errors"]
            or (
                args.require_disjoint
                and (ledger["lineage_overlap"] or ledger.get("frozen_overlap"))
            )
        )
    )


if __name__ == "__main__":
    sys.exit(main())
