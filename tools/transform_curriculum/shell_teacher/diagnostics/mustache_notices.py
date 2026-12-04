"""Replay the three historical Mustache notice failures with the public verifier."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from record import ROOT, episode, repo_snapshot, save
from project import grade
from sampled_results import digest, read


def diagnose(session, observed):
    result_digest = digest(session / "teacher-result.json")
    if result_digest != observed["result_sha256"]:
        raise ValueError(f"{session}: archived teacher result did not match the recorded digest")
    row = read(session / "row.private.json")
    state = read(session / "state.json")
    if row["id"] != state["task"] or row["id"].removesuffix("/public-fixtures") != observed["task"]:
        raise ValueError(f"{session}: archived task identity changed")
    original = state["events"][-1]["after"]
    ver = row["verifier"]
    files = [path for path, _, kind, _ in repo_snapshot.load_json(session / "trees", original)
             if kind == "file"]
    with tempfile.TemporaryDirectory() as work:
        staging = Path(work)
        save(staging / "row.private.json", row)
        repo_snapshot.restore(staging / "work", session / "trees", original)
        with episode(row, staging) as env:
            (env._require_ws() / "src").rename(staging / "src")
        if repo_snapshot.snapshot(staging / "src") != state["source"]:
            raise ValueError(f"{session}: protected source digest changed")

        baseline = grade(staging, state, "public", original)
        if baseline != {"passed": False, "reason": observed["public_failure"]}:
            raise ValueError(f"{session}: archived public failure did not reproduce")
        notices = {}
        for target, source in ver["required_source_copies"].items():
            dst = staging / "work" / target
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.parent.chmod(0o755)
            shutil.copyfile(staging / "src" / source, dst)
            dst.chmod(0o644)
            notices[target] = digest(dst)
        amended = repo_snapshot.snapshot(staging / "work")
        verdict = grade(staging, state, "public", amended)

    return {
        "task": row["id"],
        "teacher_result_sha256": result_digest,
        "protected_source_snapshot": state["source"],
        "original_target_snapshot": original,
        "notice_only_target_snapshot": amended,
        "original_files": files,
        "required_entry": ver["target_contract"]["entry"],
        "notice_sha256": notices,
        "public_batches": len(ver["public_cases"]),
        "public_original": baseline,
        "public_notice_only": verdict,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=ROOT / "runs/shell-teacher-campaign-final")
    args = parser.parse_args()
    historical = read(HERE.parent / "eight-task-observed.json")
    if digest(args.campaign / "manifest.json") != historical["campaign_manifest_sha256"]:
        raise ValueError("archived campaign manifest changed")
    selected = {job["task"]: job["key"] for job in read(args.campaign / "manifest.json")["selection"]}
    tasks = [diagnose(args.campaign / "sessions" / selected[item["task"]], item)
             for item in historical["tasks_observed"] if item["task"].startswith("mustache/")]
    print(json.dumps({"campaign_manifest_sha256": historical["campaign_manifest_sha256"],
                      "public_passes_after_notice_only": sum(item["public_notice_only"]["passed"] for item in tasks),
                      "tasks": tasks}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
