"""Measure the frozen neural executor on a paired, held Lox guest."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

from collect import ROOT, digest, dump, write
from lox_pair import HOST_RULE, HOSTS
from tinker_js.multimodal_stage17 import dispatch_unified_verifier
from tinker_js.spec_to_exec import _read_tinker_api_key

sys.path.insert(0, str(ROOT / "tools/interpreter_encoder"))
from evaluate import SYSTEM, sample_jobs


def read_rows(raw):
    return [json.loads(line) for line in raw.splitlines()]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/lox-expression-interpreter")
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    out = args.out
    report = json.loads((out / "report.json").read_bytes())
    gate_raw = (ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes()
    gate = json.loads(gate_raw)
    if not gate["passed"] or "/sampler_weights/" not in gate["checkpoint"]:
        raise ValueError("the freeze gate does not identify a passed checkpoint")
    panel_raw = (out / "dev.jsonl").read_bytes()
    if digest(panel_raw) != report["exports"]["dev"]:
        raise ValueError("held prompts differ from the qualified panel")
    arms = {}
    subjects = [row for row in read_rows(panel_raw) if "0/0 == 0/0" in row["guest_execution"]["guest"]["program"]]
    if len(subjects) != 2 or len({r["source_sha256"] for r in subjects}) != 1:
        raise ValueError("expected one fixed program under two artifacts")
    contract = ("Return one JSON object with integer process exit status, exact stdout and world_delta. "
                "Normal termination is status 0. A runtime error is status 70. world_delta is empty.\n\n")
    for row in subjects:
        host = row["family"]
        direct = ("Interpret the following Lox program.\n" + HOST_RULE[host] + "\n\n"
                  + row["guest_execution"]["guest"]["program"])
        arms[f"direct/{host}"] = (row["id"], contract + direct)
        arms[f"artifact/{host}"] = (row["id"], contract + row["messages"][0]["content"])
    jobs = [(name, prompt, 192) for name, (_, prompt) in sorted(arms.items())]
    protocol = {
        "checkpoint": gate["checkpoint"], "model": gate["model"], "gate_sha256": digest(gate_raw),
        "panel_sha256": digest(panel_raw), "train_sha256": report["exports"]["train"],
        "system_sha256": digest(SYSTEM.encode()), "source_sha256": subjects[0]["source_sha256"],
        "prompt_sha256": {name: digest(prompt.encode()) for name, prompt, _ in jobs},
        "temperature": 0.0, "effort": 0.0, "completion_tokens": 192,
        "artifacts": report["encoded_artifacts"],
    }
    binding = out / "sampling-protocol.json"
    private, partial = out / "samples.private.jsonl", out / "samples-partial.jsonl"
    if binding.exists() and json.loads(binding.read_bytes()) != protocol:
        raise ValueError("saved samples belong to a different checkpoint or prompt protocol")
    saved = {r["job"]: r for path in (partial, private) if path.exists()
             for r in read_rows(path.read_bytes()) if "text" in r}
    if any(protocol["prompt_sha256"].get(name) != item["prompt_sha256"] for name, item in saved.items()):
        raise ValueError("saved samples use different prompts")
    if args.sample:
        key = _read_tinker_api_key()
        if not key:
            raise ValueError("sampling credential required")
        os.environ["TINKER_API_KEY"] = key
        write(binding, protocol)
        missing = [job for job in jobs if job[0] not in saved]
        if missing:
            dump(private, [saved[name] for name in sorted(saved)])
            saved.update(sample_jobs(gate, missing, partial, 0.0, visible_channel=True))
        dump(private, [saved[name] for name in sorted(saved)])
    if not binding.exists() or any(name not in saved for name in arms):
        raise ValueError("the matched comparison needs frozen samples")

    # Open the separately materialized oracle only after sampling.
    oracle_raw = (out / "dev.private.jsonl").read_bytes()
    if digest(oracle_raw) != report["exports"]["dev_private"]:
        raise ValueError("held oracles differ from the qualified panel")
    expected = {r["id"]: r["expected_json"] for r in read_rows(oracle_raw)}
    scoring = {row["id"]: {**row, "verifier": {"kind": "neural_guest_apply",
                                               "expected_json": expected[row["id"]]}} for row in subjects}
    predicted = {}
    for name in sorted(arms):
        attempt = saved[name]
        result = dispatch_unified_verifier(scoring[arms[name][0]], attempt.get("text", ""))
        predicted[name] = {**attempt, "native_match": attempt.get("stop_reason") == "stop" and result["passed"],
                           "reason": result["reason"]}
    scores = {
        group: sum(predicted[f"{group}/{host}"]["native_match"] for host in HOSTS)
        for group in ("artifact", "direct")
    }
    write(out / "comparison.json", {"protocol": protocol, "samples_sha256": digest(private.read_bytes()),
                                    "native": {row["family"]: json.loads(expected[row["id"]]) for row in subjects},
                                    "scores_out_of_two": scores, "predictions": predicted})
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
