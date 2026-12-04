#!/usr/bin/env python3
"""Replay train-only reference ports through normal workspace tools and real effect verifiers."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import tempfile

spec = importlib.util.spec_from_file_location("effectful_builder", Path(__file__).with_name("build.py"))
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.transform_effects import build_artifact, compare, observe


def exercise(case, binary):
    controls = {}
    family = case["effect_family"]
    expected = case["expected"]

    def trial(name, change, accepted):
        altered = copy.deepcopy(case)
        change(altered["input"]["steps"])
        actual, _ = observe(altered, binary)
        differences, trace = compare(actual, expected)
        passed = not differences
        if passed != accepted or (not accepted and "effects" not in differences):
            raise ValueError(f"{family}/{name} expected accepted={accepted}: {differences}, {trace}")
        controls[name] = {"accepted": passed, "components": differences, "effect_violation": trace["first_violation"]}

    def swap(steps, left, right):
        steps[left], steps[right] = steps[right], steps[left]

    if family == "http":
        trial("independent_reads_reversed", lambda steps: swap(steps, 0, 1), True)
        trial("independent_writes_reversed", lambda steps: swap(steps, 2, 3), True)
        trial("missing_request", lambda steps: steps.pop(0), False)
        trial("duplicated_request", lambda steps: steps.insert(2, steps[2]), False)
        trial("same_resource_write_before_read", lambda steps: swap(steps, 0, 2), False)
    else:
        query = next(i for i, step in enumerate(case["input"]["steps"]) if step["op"] == "get")
        trial("independent_reads_reversed", lambda steps: swap(steps, query, query + 1), True)
        trial("missing_write", lambda steps: steps.pop(0), False)
        trial("duplicated_write", lambda steps: steps.insert(0, steps[0]), False)
        trial("same_resource_writes_reversed", lambda steps: swap(steps, 0, 1), False)
        trial("commit_instead_of_rollback", lambda steps: steps.append({"op": "commit"}), False)
        order_control = controls["same_resource_writes_reversed"]
        if order_control["components"] != ["effects"] or order_control["effect_violation"]["kind"] != "causal_order_violation":
            raise ValueError("the SQLite order control must change only the causal trace")
        if "state" not in controls["commit_instead_of_rollback"]["components"]:
            raise ValueError("the rollback control must alter committed rows")
    return controls


def capture(row, solution, store):
    name = row["id"].removeprefix("repo-effect-")
    pin = builder.PINS.get(name)
    if not pin or (row["split"], row["oss_repo"], row["oss_commit"]) != ("train", pin["repo"], pin["commit"]) or pin["split"] != "train":
        raise ValueError("verified reference trajectories require a matching train pin")
    with tempfile.TemporaryDirectory() as tmp, create_interactive_env(row, artifact_dir=Path(tmp),
                                                                     repo_store=store, max_turns=12) as env:
        def tool(name, args):
            reply = env.step(format_tool_call(name, args)).tool_result
            if not reply["ok"]:
                raise RuntimeError(str(reply))
            return reply

        tool("repo.read", {"path": "src://" + row["source_entry"], "mode": "file", "maxBytes": 16000})
        tool("repo.read", {"path": "src://" + pin["family"] + "_source.py", "mode": "file"})
        license_file = pin["license_file"]
        tool("repo.edit", {"edits": [{"file": "dst://main.go", "content": solution},
                                     {"file": "dst://" + license_file, "copy_from": "src://" + license_file}]})
        public = tool("repo.run_test", {})
        if not public["passed"]:
            raise ValueError(str(public))
        final = env.step("Submit the target repository.")
        if not final.passed:
            raise ValueError(str(final.metrics))
        artifact = final.metrics["artifact"]
        binary = build_artifact(store, artifact, env._native_build)
        controls = exercise(row["verifier"]["public_cases"][0], binary)
        return {"id": row["id"] + "-reference", "task_id": row["id"], "source": "effectful_reference_port",
                "oss_repo": pin["repo"], "oss_license": pin["license"], "oss_commit": pin["commit"], "split": "train",
                "passed": True, "submitted_final": True, "artifact": artifact,
                "verified_cases": final.metrics.get("verified_cases"), "controls": controls, "messages": env.messages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=builder.ROOT / "runs/repo-transform-effects/train.jsonl")
    parser.add_argument("--out", type=Path, default=builder.ROOT / "runs/repo-transform-effects-replay")
    args = parser.parse_args()
    outputs, failures = [], {}
    solution = (builder.HERE / "reference/main.go").read_text()
    for line in args.rows.read_text().splitlines():
        row = json.loads(line)
        try:
            result = capture(row, solution, args.out / "artifacts")
            builder.atomic(args.out / "rows" / (result["task_id"] + ".json"), json.dumps(result) + "\n")
            outputs.append(result)
            print(result["task_id"], result["verified_cases"], flush=True)
        except (OSError, ValueError, RuntimeError) as error:
            failures[row["id"]] = str(error)[:2500]
    builder.atomic(args.out / "train.jsonl", "".join(json.dumps(row) + "\n" for row in outputs))
    report = {"verified": [{k: row[k] for k in ("task_id", "oss_repo", "verified_cases", "artifact", "controls")}
                           for row in outputs], "failures": failures}
    builder.atomic(args.out / "audit.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps({"verified": len(outputs), "failures": failures}), flush=True)
    return int(bool(failures) or not outputs)


if __name__ == "__main__":
    raise SystemExit(main())
