#!/usr/bin/env python3
"""Compare already captured live answers to the held-out native observations."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from grade import canonical
from probe import support


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=support.ROOT / "runs/operational-semantics-farm")
    parser.add_argument("--samples", type=Path, default=support.ROOT / "runs/operational-semantics-live")
    args = parser.parse_args()
    protocol = json.loads((args.samples / "protocol.json").read_text())
    if hashlib.sha256((args.data / "blind.jsonl").read_bytes()).hexdigest() != protocol["prompts_sha256"]:
        raise ValueError("the live sampler used a different blind panel")
    audit = json.loads((args.data / "audit.json").read_text())
    gold = {}
    for case in audit["native_cases"]:
        row = json.loads((args.data / "rows" / (case.replace("/", "__") + ".json")).read_text())
        if row["split"] == "blind":
            gold[case] = row
    if not gold:
        raise ValueError("no blind native cases")
    report = {"protocol": protocol, "observed_cases": len(gold), "conditions": {}}
    for mode in protocol["conditions"]:
        cases = []
        language_counts = {}
        for case, row in gold.items():
            receipt = args.samples / mode / (case.replace("/", "__") + ".json")
            record = json.loads(receipt.read_text()) if receipt.is_file() else {}
            if record and (record["id"] != case or record["condition"] != mode):
                raise ValueError("mismatched sampled receipt")
            prediction = canonical(record["answer"]) if record.get("has_answer") else None
            expected = canonical(row["observed"])
            allowed = mode != "active" or record.get("successful_probes", 0) > 0
            passed = allowed and prediction == expected
            language = row["language"]
            counts = language_counts.setdefault(language, {"passed": 0, "total": 0})
            counts["total"] += 1
            counts["passed"] += int(passed)
            journal = record.get("journal", [])
            cases.append({"id": case, "language": language, "passed": passed,
                          "has_answer": record.get("has_answer", False),
                          "successful_probes": record.get("successful_probes", 0),
                          "probe_names": [event["probe"]["probe"] for event in journal if "probe" in event],
                          "probe_arguments": [event["probe"]["args"] for event in journal if "probe" in event],
                          "public_observation_sha256": [event["observed_sha256"] for event in journal if "probe" in event],
                          "output_tokens": sum(event.get("tokens", 0) for event in journal),
                          "prompt_tokens": sum(event["prompt_tokens"] for event in journal),
                          "stop_reasons": [event.get("stop_reason", event.get("exception")) for event in journal],
                          "error": record.get("error", None if record else "missing_receipt")})
        dose = Counter(
            protocol["fixed_examples"] if mode == "fixed" else case["successful_probes"] for case in cases
        )
        report["conditions"][mode] = {"passed": sum(case["passed"] for case in cases),
                                      "valid_answers": sum(case["has_answer"] for case in cases),
                                      "cases": len(cases), "native_examples_received": dict(sorted(dose.items())),
                                      "languages": language_counts, "results": cases}
    support.atomic(args.samples / "report.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps({mode: {k: v for k, v in condition.items() if k != "results"}
                      for mode, condition in report["conditions"].items()}, indent=2))


if __name__ == "__main__":
    main()
