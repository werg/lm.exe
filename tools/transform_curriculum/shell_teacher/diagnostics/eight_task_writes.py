"""Measure when historical teachers obtained runnable feedback or lost a write."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from record import ROOT
from sample_shell import shell_action
from sampled_results import digest, read, sampled_session


def measure(session, job):
    observed = sampled_session(session, job)
    state = read(session / "state.json")
    counts = Counter()
    spent = 0
    first_write = None
    for i, step in enumerate(read(session / "teacher-result.json")["actions"]):
        sample = read(session / f"model-{i:02d}.private.json")
        path = session / f"action-{i:02d}.json"
        action = read(path) if path.exists() else {}
        kind = action.get("kind")
        feedback = action.get("feedback", {})
        invalid = kind == "invalid"
        literal = (kind == "shell" and feedback.get("exit") == 127
                   and sample["visible"].lstrip().startswith('{"raw"'))
        if invalid or literal:
            counts["rejected" if invalid else "literal_envelope"] += 1
            current = shell_action(sample["visible"])
            if current and "shell" in current and not current["shell"].lstrip().startswith('{"raw"'):
                counts["parsed_by_current_decoder"] += 1
        if kind == "shell":
            before = read(session / f"before-{i:02d}.json")["events"]
            event = state["events"][before]
            if event["kind"] != "shell":
                raise ValueError(f"{job['task']} turn {i + 1} has no matching shell event")
            if not first_write and event["before"] != event["after"]:
                first_write = {"turn": i + 1, "tokens_before": spent}
        spent += step["tokens"]
    return {
        "task": job["task"], "calls": observed["calls"], "generated": spent,
        "current_decoder": dict(counts), "first_write": first_write,
        "public_requests": observed["actions"].get("public", 0),
        "submit_requests": observed["actions"].get("submit", 0),
        "final_stop": step["stop"], "final_response_tokens": step["tokens"],
        "final_action_recorded": bool(action),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=ROOT / "runs/shell-teacher-campaign-final")
    args = parser.parse_args()
    reference = read(HERE.parent / "eight-task-observed.json")
    manifest = args.campaign / "manifest.json"
    if digest(manifest) != reference["campaign_manifest_sha256"]:
        raise ValueError("the archived campaign manifest changed")
    jobs = {j["task"]: j for j in read(manifest)["selection"]}
    results = []
    for previous in reference["tasks_observed"]:
        job = jobs[previous["task"]]
        session = args.campaign / "sessions" / job["key"]
        if digest(session / "teacher-result.json") != previous["result_sha256"]:
            raise ValueError(f"{job['task']} has a different teacher result")
        results.append(measure(session, job))
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
