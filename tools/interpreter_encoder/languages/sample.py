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


def save_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def read_json(text):
    try:
        return json.loads(text)
    except ValueError:
        return MISSING


def phase(gate, jobs, path, effort, replay):
    partial = path.with_suffix('.partial.jsonl')
    existing = {}
    for previous in (path, partial):
        if previous.exists():
            existing.update((row["job"], row) for row in read_rows(previous))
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
        # Save recovered samples before the upstream sampler opens the partial file.
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in existing.values()))
        existing.update(sample_jobs(gate, missing, partial, effort))
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in existing.values()))
    partial.unlink(missing_ok=True)
    return existing


def artifacts(format_name, source, public, blind, full_blind=None):
    cases = public + (blind if full_blind is None else full_blind)
    digest = None
    error = None
    observed = [MISSING] * len(cases)
    if source.strip():
        try:
            result = execute(format_name, source, cases)
            observed = [row.get("value", MISSING) for row in result["results"]]
            digest = result["artifact_digest"]
        except subprocess.CalledProcessError as exc:
            error = next((line[:200] for line in (exc.stderr or "").splitlines()
                          if line.startswith(("SyntaxError:", "Error:"))),
                         "candidate rejected by the bounded Apply runner")
        except (subprocess.SubprocessError, ValueError):
            error = "candidate rejected by the bounded Apply runner"
    else:
        error = "no visible source"
    by_id = {row["id"]: value for row, value in zip(cases, observed, strict=True)}
    def grade(rows):
        return scores(rows, [by_id[row["id"]] for row in rows])
    report = {"artifact_digest": digest, "public": grade(public), "blind": grade(blind)}
    if full_blind is not None:
        report["full_blind"] = grade(full_blind)
    if error is not None:
        report["error"] = error
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--panel-per-family", type=int, default=8)
    parser.add_argument("--effort", type=float, default=0.1)
    parser.add_argument("--retry-attributes", action="store_true", help="run a separate compact Git attributes protocol")
    parser.add_argument("--retry-attributes-recursive", action="store_true", help="run a separate recursion-only pseudo protocol")
    parser.add_argument("--full-blind", action="store_true", help="execute candidates on the entire blind set as well as the direct-comparison panel")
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
    full = {family: [row for row in blind_rows if row["family"] == family] if args.full_blind else None
            for family in SPECS}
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
    save_report(report_path, report)
    print(json.dumps({"direct": report["direct"]}), flush=True)

    encode_jobs = [(f"{family}/encode/{format_name}", prompt(family, format_name, examples[family][:3]), 4096)
                   for family in SPECS for format_name in FORMATS]
    encoded = phase(gate, encode_jobs, args.data / "encoded.private.jsonl", args.effort, args.replay)
    for family, panel in panels.items():
        report["encoded"][family] = {}
        for format_name in FORMATS:
            sample = encoded[f"{family}/encode/{format_name}"]
            source = sample.get("text", "")
            outcome = artifacts(format_name, source, examples[family], panel, full[family])
            report["encoded"][family][format_name] = {
                **outcome, "prompt_sha256": sample["prompt_sha256"],
                "tokens": sample.get("tokens"), "stop_reason": sample.get("stop_reason"),
            }
    save_report(report_path, report)
    if args.retry_attributes:
        public = examples["attributes"]
        focused = [next(row for row in public if token in row["args"][0]) for token in ("[", "**/", "?")]
        jobs = [(f"attributes/compact/{format_name}", prompt("attributes", format_name, focused) +
                 "\n\nKeep reasoning brief. Translate the glob to one anchored pattern; "
                 "use one character loop or one recursive scan. Return only source.", 8192)
                for format_name in FORMATS]
        retries = phase(gate, jobs, args.data / "attributes-compact.private.jsonl", args.effort, args.replay)
        report["attributes_compact"] = {}
        for format_name in FORMATS:
            sample = retries[f"attributes/compact/{format_name}"]
            report["attributes_compact"][format_name] = {
                **artifacts(format_name, sample.get("text", ""), public, panels["attributes"], full["attributes"]),
                "prompt_sha256": sample["prompt_sha256"], "tokens": sample.get("tokens"),
                "stop_reason": sample.get("stop_reason"), "max_tokens": 8192,
            }
    if args.retry_attributes_recursive:
        save_report(report_path, report)
        public = examples["attributes"]
        focused = [next(row for row in public if token in row["args"][0]) for token in ("[", "**/", "?")]
        job = "attributes/recursive/lm.pseudo/1"
        text = (prompt("attributes", "lm.pseudo/1", focused) +
                "\n\nKeep reasoning brief. Use recursive function expressions and const bindings. "
                "Do not use loop statements or reassign a local variable. Recursive scans carry the "
                "index in a parameter. A leading '/' anchors a path even when the remaining pattern "
                "has no slash. Return only source.")
        sample = phase(gate, [(job, text, 8192)], args.data / "attributes-recursive.private.jsonl",
                       args.effort, args.replay)[job]
        report["attributes_recursive"] = {"lm.pseudo/1": {
            **artifacts("lm.pseudo/1", sample.get("text", ""), public, panels["attributes"], full["attributes"]),
            "prompt_sha256": sample["prompt_sha256"], "tokens": sample.get("tokens"),
            "stop_reason": sample.get("stop_reason"), "max_tokens": 8192,
        }}
    save_report(report_path, report)
    print(json.dumps({key: report[key] for key in ("encoded", "attributes_compact", "attributes_recursive")
                      if key in report}), flush=True)


if __name__ == "__main__":
    main()
