"""Measure four frozen model applications across two independent releases and two artifact formats."""
import argparse
import json
import os
import sys

from replay import ROOT, grade, records, sha, wire, write
from tinker_js.spec_to_exec import _read_tinker_api_key
from tinker_multimodal.pseudo_text import reference

sys.path.insert(0, str(ROOT / "tools/interpreter_encoder"))
from evaluate import sample_jobs

# Literal upstream calls selected to exercise ordinary ASCII and two different scripts.
ARGUMENTS = [["foo-bar"], ["розовый_пушистый-единороги"], ["桑德_在这里。"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    out = ROOT / "runs/release-change-panel"
    tasks = records(out / "tasks.jsonl")
    gate = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes())
    if not gate["passed"] or not gate["checkpoint"]:
        raise ValueError("missing frozen gated sampler")
    jobs, task_ids = {}, {}
    for version, arm in sorted({(t["version"], t["arm"]) for t in tasks}):
        rows = [t for t in tasks if (t["version"], t["arm"]) == (version, arm)]
        subset = [next(t for t in rows if t["args"] == vec) for vec in ARGUMENTS]
        text = (out / "artifacts" / subset[0]["artifact_sha256"]).read_text()
        if sha(text) != subset[0]["artifact_sha256"]:
            raise ValueError("artifact hash mismatch")
        context = reference() + "\n" if arm == "pseudo" else ""
        prompt = ("Execute the module's default CommonJS export on the three argument vectors in order. "
                  "Each call starts with an empty private filesystem, root mode 448. Return a JSON array with "
                  "one observation per vector. Each observation has calls (one object with return or error), "
                  "world (an array of final filesystem entries), and root_mode (an integer). "
                  "Only user-created files belong in world.\n" + context + text + "\nArguments:\n" + wire(ARGUMENTS))
        key = sha(wire([sha(prompt), gate["model"], gate["checkpoint"], 384]))
        jobs[key] = (key, prompt, 384)
        task_ids[key] = [t["id"] for t in subset]
    protocol = {"checkpoint": gate["checkpoint"], "model": gate["model"], "job_tasks": task_ids,
                "temperature": 0.0, "effort": 0.0, "max_tokens_per_job": 384}
    study = out / ("pilot-" + sha(wire(protocol))[:12])
    write(study / "protocol.json", json.dumps(protocol, indent=2) + "\n")
    responses, metadata = [], {}
    for key, job in jobs.items():
        path = out / (key + ".private.jsonl")
        if not path.exists():
            if not args.sample:
                raise ValueError("use --sample for first measurement")
            credential = _read_tinker_api_key()
            if not credential:
                raise ValueError("no sampling credential")
            os.environ["TINKER_API_KEY"] = credential
            sample_jobs(gate, [job], path, 0.0, visible_channel=True)
        [reply] = records(path)
        if reply["job"] != key or reply["prompt_sha256"] != sha(job[1]):
            raise ValueError("response protocol mismatch")
        metadata[key] = {k: v for k, v in reply.items() if k != "text"}
        if "text" in reply:
            metadata[key]["response_sha256"] = sha(reply["text"])
        if reply.get("stop_reason") != "stop":
            continue
        try:
            values = json.loads(reply["text"])
            if isinstance(values, list) and len(values) == len(ARGUMENTS):
                responses.extend({"id": ident, "observation": value}
                                 for ident, value in zip(task_ids[key], values, strict=True))
        except ValueError:
            pass
    ids = {i for group in task_ids.values() for i in group}
    targets = [row for row in records(out / "native.private.jsonl") if row["id"] in ids]
    if len(targets) != len(jobs) * len(ARGUMENTS):
        raise ValueError("native oracle coverage changed")
    result = {**protocol, "metadata": metadata, "scores": grade(targets, responses)}
    write(study / "receipt.json", json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["scores"]))


if __name__ == "__main__":
    main()
