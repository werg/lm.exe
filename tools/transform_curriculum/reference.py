"""Export train-only, native-verified reference translations as tool trajectories."""
import argparse
import json
from pathlib import Path
import tempfile

from build import ROOT, atomic
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env


def capture(row, solution, store):
    if row["split"] != "train":
        raise ValueError("references are restricted to training lineages")
    pin = json.loads(Path(__file__).with_name("sources.json").read_text())
    upstream = next(p for p in pin.values() if p["repo"] == row["oss_repo"])
    if (row["oss_commit"], row["split"]) != (upstream["commit"], upstream["split"]):
        raise ValueError("unrecognized pin or split")
    license_file = upstream["license_file"]
    with tempfile.TemporaryDirectory() as tmp, create_interactive_env(
        row, artifact_dir=Path(tmp), repo_store=store, max_turns=12
    ) as env:
        def tool(name, args):
            reply = env.step(format_tool_call(name, args)).tool_result
            if not reply["ok"]:
                raise ValueError(reply["error"])
            return reply

        for path in [row["source_entry"]]:
            tool("repo.read", {"path": "src://" + path, "mode": "file", "maxBytes": 32000})
        target = row["verifier"]["target_contract"]["entry"]
        tool("repo.edit", {"edits": [{"file": "dst://"+target, "content": solution},
                                     {"file": "dst://"+license_file, "copy_from": "src://"+license_file}]})
        public = tool("repo.run_test", {})
        if not public["passed"]:
            raise ValueError(str(public))
        final = env.step("Submit the target repository.")
        if not final.passed:
            raise ValueError(final.metrics.get("reason"))
        return {"id": row["id"]+"-reference", "task_id": row["id"], "source": "verified_reference_port",
                "oss_repo": row["oss_repo"], "oss_license": row["oss_license"], "oss_commit": row["oss_commit"],
                "split": "train", "passed": True, "submitted_final": True, "artifact": final.metrics["artifact"],
                "messages": env.messages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=ROOT/"runs/wave53-repo-transform/train.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT/"runs/transform-reference")
    args = parser.parse_args()
    outputs, failures = [], {}
    for line in args.rows.read_text().splitlines():
        row = json.loads(line)
        entry = Path(row["source_entry"])
        candidate = Path(__file__).with_name("reference") / entry.stem / row["verifier"]["target_contract"]["entry"]
        if not candidate.is_file():
            continue
        try:
            verified = capture(row, candidate.read_text(), args.out/"artifacts")
            atomic(args.out/"rows"/(row["id"]+".json"), json.dumps(verified))
            outputs.append(verified)
        except (OSError, RuntimeError, ValueError) as error:
            failures[row["id"]] = str(error)
    atomic(args.out/"train.jsonl", "".join(json.dumps(r)+"\n" for r in outputs))
    atomic(args.out/"audit.json", json.dumps({"verified": [r["task_id"] for r in outputs], "failures": failures}, indent=2))
    print(len(outputs), "verified", failures, flush=True)
    return int(bool(failures) or not outputs)


if __name__ == "__main__":
    raise SystemExit(main())
