"""Rescore or sample the four matched Wren overwrite conditions."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from collect import ROOT, digest, dump, wire, write

sys.path.insert(0, str(ROOT / "tools/interpreter_encoder"))
from evaluate import SYSTEM, sample_jobs
from tinker_multimodal.semantic_json import verify_neural_apply


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/polyglot-breadth/native-suites")
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    out = args.out
    gate_file = ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json"
    gate_bytes = gate_file.read_bytes()
    gate = json.loads(gate_bytes)
    if not gate["passed"] or "/sampler_weights/" not in gate["checkpoint"]:
        raise ValueError("the sampling gate does not identify a passed frozen checkpoint")
    panel = (out / "transfer.dev.jsonl").read_bytes()
    transfer = json.loads((out / "transfer.json").read_bytes())
    if digest(panel) != transfer["sha256"]:
        raise ValueError("transfer panel hash mismatch")
    rows = {r["condition"]: r for line in panel.splitlines()
            if "write_bytes_from_offset" in (r := json.loads(line))["source_path"]}
    expected_conditions = {"direct", "examples", "rules_examples", "incorrect_offset_rule"}
    if rows.keys() != expected_conditions or len({r["source_sha256"] for r in rows.values()}) != 1:
        raise ValueError("the overwrite panel does not contain one matched upstream query")
    native_answers = {row["verifier"]["expected_json"] for row in rows.values()}
    if len(native_answers) != 1:
        raise ValueError("native target changed between prompt conditions")
    native = json.loads(native_answers.pop())
    counterfactual = {**native, "stdout": transfer["offset_control"]["incorrect_rule_stdout"]}
    if not verify_neural_apply(rows["direct"], wire(native))["passed"] or verify_neural_apply(
        rows["direct"], wire(counterfactual)
    )["passed"]:
        raise ValueError("the complete grader did not discriminate the altered rule result")

    jobs = [(name, rows[name]["messages"][0]["content"], 192) for name in sorted(rows)]
    protocol = {"checkpoint": gate["checkpoint"], "model": gate["model"], "gate_sha256": digest(gate_bytes),
                "panel_sha256": digest(panel), "system_sha256": digest(SYSTEM.encode()), "effort": 0.0,
                "temperature": 0.0, "max_tokens_per_answer": 192, "samples_per_condition": 1,
                "query_sha256": rows["direct"]["source_sha256"],
                "prompt_sha256": {name: digest(prompt.encode()) for name, prompt, _ in jobs}}
    binding = out / "overwrite-sampling-protocol.json"
    if binding.exists() and json.loads(binding.read_bytes()) != protocol:
        raise ValueError("existing sampling receipts belong to a different protocol")
    private = out / "overwrite-samples.private.jsonl"
    if args.sample:
        import os
        from tinker_js.spec_to_exec import _read_tinker_api_key

        key = _read_tinker_api_key()
        if not key:
            raise ValueError("sampling credential required")
        os.environ["TINKER_API_KEY"] = key
        write(binding, protocol)
        partial = out / "overwrite-sampling-partial.jsonl"
        saved = {r["job"]: r for path in (partial, private) if path.exists()
                 for line in path.read_bytes().splitlines() if "text" in (r := json.loads(line))}
        if any(protocol["prompt_sha256"].get(name) != item["prompt_sha256"] for name, item in saved.items()):
            raise ValueError("saved partial sample has a different user prompt")
        missing = [job for job in jobs if job[0] not in saved]
        if missing:
            dump(private, [saved[name] for name in sorted(saved)])
            saved.update(sample_jobs(gate, missing, partial, 0.0, visible_channel=True))
        dump(private, [saved[name] for name in sorted(saved)])
    if not binding.exists():
        raise ValueError("sampling receipts need an existing frozen protocol binding")
    raw = private.read_bytes()
    predictions = {r["job"]: r for line in raw.splitlines() if (r := json.loads(line))}
    scored = {}
    for name, prompt, _ in jobs:
        attempt = predictions.get(name)
        if not attempt or attempt["prompt_sha256"] != digest(prompt.encode()):
            raise ValueError(f"missing or mismatched {name} sample")
        result = verify_neural_apply(rows[name], attempt.get("text", ""))
        complete = attempt.get("stop_reason") == "stop"
        swapped = {**rows[name], "verifier": {"expected_json": wire(counterfactual)}}
        scored[name] = {**attempt, "native_match": complete and result["passed"],
                        "verifier_reason": result["reason"],
                        "insertion_match": complete and verify_neural_apply(swapped, attempt.get("text", ""))["passed"]}
    report = {"protocol": protocol, "samples_sha256": digest(raw), "native": native,
              "counterfactual": counterfactual, "predictions": scored}
    write(out / "overwrite-observed.json", report)
    print(json.dumps({arm: row["native_match"] for arm, row in scored.items()}, indent=2))


if __name__ == "__main__":
    main()
