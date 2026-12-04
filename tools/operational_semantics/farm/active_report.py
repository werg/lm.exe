#!/usr/bin/env python3
"""Compare already captured live answers to the held-out native observations."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from grade import canonical
from probe import FIXED, run, support
from live import decoded, serialize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=support.ROOT / "runs/operational-semantics-farm")
    parser.add_argument("--samples", type=Path, default=support.ROOT / "runs/operational-semantics-live")
    parser.add_argument("--replay-public", action="store_true", help="repeat and verify all native observations shown to the model")
    parser.add_argument("--cache", type=Path, default=support.ROOT / "runs/operational-semantics-public-cache")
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
    confirmed = 0
    if args.replay_public:
        receipts = json.loads((args.samples / "fixed-native-observations.json").read_text())
        fixed = [(family, request) for family, requests in FIXED.items() for request in requests[:protocol["fixed_examples"]]]
        for (family, request), shown in zip(fixed, receipts, strict=True):
            if run(args.cache, family, request) != shown:
                raise ValueError(f"fixed probe did not reproduce: {request}")
            confirmed += 1
    for mode in protocol["conditions"]:
        cases = []
        language_counts = {}
        for case, row in gold.items():
            receipt = args.samples / mode / (case.replace("/", "__") + ".json")
            record = json.loads(receipt.read_text())
            if record["id"] != case or record["condition"] != mode:
                raise ValueError("mismatched sampled receipt")
            prediction = None
            error = record.get("error")
            if record.get("has_answer"):
                try:
                    final = decoded(record["messages"][-1]["content"])
                    if set(final) != {"answer"} or canonical(final["answer"]) != canonical(record["answer"]):
                        raise ValueError("answer receipt disagrees with visible text")
                    prediction = canonical(final["answer"])
                except (TypeError, ValueError):
                    error = "invalid_final_json"
            expected = canonical(row["observed"])
            allowed = mode != "active" or record.get("successful_probes", 0) > 0
            passed = allowed and prediction == expected
            language = row["language"]
            counts = language_counts.setdefault(language, {"passed": 0, "total": 0})
            counts["total"] += 1
            counts["passed"] += int(passed)
            journal = record.get("journal", [])
            requests = [event for event in journal if "probe" in event]
            if len(requests) != record.get("successful_probes", 0):
                raise ValueError("probe count differs from the native observation journal")
            if args.replay_public:
                for event in requests:
                    outcome = run(args.cache, language, event["probe"])
                    if hashlib.sha256(serialize(outcome).encode()).hexdigest() != event["observed_sha256"]:
                        raise ValueError(f"active probe did not reproduce: {event['probe']}")
                    confirmed += 1
            cases.append({"id": case, "language": language, "passed": passed,
                          "has_answer": prediction is not None,
                          "successful_probes": record.get("successful_probes", 0),
                          "probe_names": [event["probe"]["probe"] for event in journal if "probe" in event],
                          "probe_arguments": [event["probe"]["args"] for event in journal if "probe" in event],
                          "public_observation_sha256": [event["observed_sha256"] for event in journal if "probe" in event],
                          "output_tokens": sum(event.get("tokens", 0) for event in journal),
                          "prompt_tokens": sum(event["prompt_tokens"] for event in journal),
                          "stop_reasons": [event.get("stop_reason", event.get("exception")) for event in journal],
                          "error": error})
        dose = Counter(
            protocol["fixed_examples"] if mode == "fixed" else case["successful_probes"] for case in cases
        )
        report["conditions"][mode] = {"passed": sum(case["passed"] for case in cases),
                                      "valid_answers": sum(case["has_answer"] for case in cases),
                                      "cases": len(cases), "native_examples_received": dict(sorted(dose.items())),
                                      "languages": language_counts, "results": cases}
    if args.replay_public:
        report["independently_replayed_public_observations"] = confirmed
    support.atomic(args.samples / "report.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps({mode: {k: v for k, v in condition.items() if k != "results"}
                      for mode, condition in report["conditions"].items()}, indent=2))


if __name__ == "__main__":
    main()
