#!/usr/bin/env python3
"""Measure gated direct Apply and Encode→isolated Apply on a frozen program panel."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from build import (
    FORMATS, MISSING, SPECS, application_prompt, execute, prompt, scores,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import sample_jobs


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_json(text):
    try:
        return json.loads(text)
    except ValueError:
        return MISSING


def phase(gate, jobs, path, effort, replay):
    existing = {row["job"]: row for row in read_rows(path)} if path.exists() else {}
    for job, text, max_tokens in jobs:
        record = existing.get(job)
        if record and (record["prompt_sha256"] != hashlib.sha256(text.encode()).hexdigest()
                       or record["max_tokens"] != max_tokens):
            raise ValueError(f'Mismatched cached sampling protocol for {job}')
    missing = [item for item in jobs if item[0] not in existing]
    if replay and missing:
        raise ValueError(f'Missing recorded examples in {path.name}')
    if missing:
        # Keep previous receipts even when adding unfinished tasks to a replay.
        partial = path.with_suffix('.partial.jsonl')
        existing.update(sample_jobs(gate, missing, partial, effort))
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in existing.values()))
        partial.unlink(missing_ok=True)
    return existing


def artifacts(format_name, source, public, blind):
    try:
        result = execute(format_name, source, public + blind)
        observed = [row.get("value", MISSING) for row in result["results"]]
        return {"artifact_digest": result["artifact_digest"],
                "public": scores(public, observed[:len(public)]), "blind": scores(blind, observed[len(public):])}
    except (subprocess.SubprocessError, ValueError):
        return {"artifact_digest": None, "public": scores(public, [MISSING] * len(public)),
                "blind": scores(blind, [MISSING] * len(blind)), "error": "candidate rejected by the bounded Apply runner"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--panel-per-family", type=int, default=8)
    parser.add_argument("--effort", type=float, default=0.1)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    gate = json.loads(args.gate.read_text())
    if gate.get("passed") is not True:
        raise ValueError("A passed checkpoint gate is required")
    if args.panel_per_family < 1:
        parser.error("--panel-per-family must be positive")
    public_rows, blind_rows = (read_rows(args.data / f"{name}.jsonl") for name in ("public", "blind"))
    # Select a frozen subset by stable hash without reading the expected outcomes.
    panels = {family: sorted(
        (row for row in blind_rows if row["family"] == family),
        key=lambda row: hashlib.sha256(row["id"].encode()).hexdigest(),
    )[:args.panel_per_family] for family in SPECS}
    examples = {family: [row for row in public_rows if row["family"] == family] for family in SPECS}
    protocol = args.data / "sample-protocol.json"
    contract = {"model": gate["model"], "checkpoint": gate["checkpoint"], "effort": args.effort,
                "panels": {family: [row["id"] for row in panel] for family, panel in panels.items()}}
    if protocol.exists() and json.loads(protocol.read_text()) != contract:
        raise ValueError("Existing sampling files use a different checkpoint or panel")
    protocol.write_text(json.dumps(contract, indent=2) + "\n")
    direct_jobs = [(f"{family}/direct/{row['id']}", application_prompt(row), 4096)
                   for family, panel in panels.items() for row in panel]
    direct = phase(gate, direct_jobs, args.data / "direct.private.jsonl", args.effort, args.replay)
    report = {**contract, "direct": {}, "encoded": {}}
    for family, panel in panels.items():
        report["direct"][family] = scores(
            panel, [read_json(direct[f"{family}/direct/{row['id']}"].get("text", "")) for row in panel])
    report_path = args.data / "model-report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"direct": report["direct"]}), flush=True)

    encode_jobs = [(f"{family}/encode/{format_name}", prompt(family, format_name, examples[family][:3]), 4096)
                   for family in SPECS for format_name in FORMATS]
    encoded = phase(gate, encode_jobs, args.data / "encoded.private.jsonl", args.effort, args.replay)
    for family, panel in panels.items():
        report["encoded"][family] = {}
        for format_name in FORMATS:
            sample = encoded[f"{family}/encode/{format_name}"]
            source = sample.get("text", "")
            outcome = artifacts(format_name, source, examples[family], panel)
            report["encoded"][family][format_name] = {
                **outcome, "prompt_sha256": sample["prompt_sha256"],
                "tokens": sample.get("tokens"), "stop_reason": sample.get("stop_reason"),
            }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"encoded": report["encoded"]}), flush=True)


if __name__ == "__main__":
    main()
