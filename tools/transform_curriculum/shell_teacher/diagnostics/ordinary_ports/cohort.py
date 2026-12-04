"""Freeze fresh ordinary-shell ports and replay their one-shot and incremental teaching views."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from campaign import with_public, write_rows
from evidence import pack, restore_members
from project import qualification
from record import ROOT, episode, repo_snapshot
from sampled_results import digest, read

CAMPAIGN = ROOT / "runs/shell-write-feedback-check"
RECEIPT = HERE / "observed.json"
OUT = CAMPAIGN / "qualified-sol"
TEACHER = "gpt-6.2-sol"
PILOT = read(HERE.parent / "json-patch-pilot.json")


def capture():
    manifest = read(CAMPAIGN / "automatic/manifest.json")
    jobs = [job for job in manifest["selection"] if job["route"] == "ordinary_shell"]
    tasks = []
    for job in jobs:
        if job["task"] == PILOT["task"].removesuffix("/public-fixtures"):
            continue
        session = CAMPAIGN / "sol" / job["key"]
        result = read(session / "result.json")
        row = read(session / "row.private.json")
        if row["parent_task_id"] != job["task"] or not row["verifier"]["expose_public_cli_worlds"]:
            raise ValueError(f"{session}: different authoring packet")
        state = read(session / "state.json")
        if not state["public_after_write"] or not state["sealed"]:
            raise ValueError(f"{session}: open or unrecorded attempt")
        item = {"task": job["task"], "source": job["source"].removeprefix("runs/"),
                "target_tree": state["sealed"], "passed": result["passed"],
                "shell_commands": sum(e["kind"] == "shell" for e in state["events"]),
                "public_after_writes": [e["public"]["passed"] for e in state["events"]
                                        if e.get("public_trigger") == "after_write"]}
        if result["passed"]:
            archive = HERE / (job["key"] + ".json.gz")
            pack(session, archive)
            item.update(archive=archive.name, history_sha256=digest(archive), artifact=result["artifact"]["artifact_id"],
                        source_revision=row["oss_commit"], teacher_views_sha256=result["train_sha256"],
                        public_batches=result["public_batches"], concealed_batches=result["private_batches"])
            for group in ("public", "private"):
                cases = row["verifier"][group + "_cases"]
                if all("authored_queries" in case for case in cases):
                    item[group + "_authored_queries"] = sum(len(case["authored_queries"]) for case in cases)
        else:
            item["reason"] = result["reason"]
        tasks.append(item)
    return tasks


def task_row(item, runs):
    source_path = runs / item["source"]
    if source_path.is_file():
        with source_path.open() as stream:
            parents = [json.load(stream)] if source_path.suffix == ".json" else map(json.loads, stream)
            parent, = [r for r in parents if r["id"] == item["task"] and r["split"] == "train"]
    elif item["task"] == "upstream-toml-python-to-go":
        # A portable restore carries the whole Tomli task in its graduated edition.
        with (runs / "translation-toml-ladder/train.jsonl").open() as stream:
            parent, = [r for r in map(json.loads, stream)
                       if r["id"] == item["task"] + "/whole" and r["split"] == "train"]
        if parent.pop("rung") != "whole" or parent["verifier"].pop("target_starter_files"):
            raise ValueError("the portable Tomli task has a different starting workspace")
        del parent["verifier"]["target_edit_files"]
        parent.update(id=item["task"], track="whole_workload_translation")
    else:
        raise FileNotFoundError(source_path)
    row = with_public(parent)
    row.update(parent_task_id=parent["id"], id=parent["id"] + "/public-fixtures")
    # Recorder qualification reads the sorted JSON saved by record.initialize.
    return json.loads(json.dumps(row, sort_keys=True))


def replay(item, runs):
    archive = HERE / item["archive"]
    if digest(archive) != item["history_sha256"]:
        raise ValueError(f"{archive}: changed archive")
    bundle = json.loads(gzip.decompress(archive.read_bytes()))
    state = bundle["state"]
    row = task_row(item, runs)
    if row["oss_commit"] != item["source_revision"] or state["task"] != row["id"]:
        raise ValueError("the archive belongs to another task or source revision")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        restore_members(root, bundle)
        with episode(row, root) as env:
            (env._require_ws() / "src").rename(root / "src")
        if repo_snapshot.snapshot(root / "src") != state["source"]:
            raise ValueError("protected source digest changed")
        result, views = qualification(root, row, state)
        if (not result["passed"] or result["artifact"]["artifact_id"] != item["artifact"]
                or result["tree_sha256"] != item["target_tree"]
                or [v["view"] for v in views] != ["incremental", "one_shot"]):
            raise ValueError(f"{item['task']}: native qualification or projection diverged")
        write_rows(root / "views.jsonl", views)
        if digest(root / "views.jsonl") != item["teacher_views_sha256"]:
            raise ValueError("projected student views changed")
        for view in views:
            view.update(teacher_model=TEACHER, teacher_history_sha256=item["history_sha256"])
    return views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true", help="Freeze completed sessions before replay.")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = capture() if args.capture else read(RECEIPT)["tasks"]
    views, failures = [], []
    for item in tasks:
        if item["passed"]:
            try:
                views.extend(replay(item, args.runs))
            except Exception as exc:
                failures.append((item["task"], str(exc)))
    if failures:
        raise SystemExit(f"Independent replay failed: {failures}")
    path = args.out / "train.jsonl"
    write_rows(path, views)
    report = {"teacher": TEACHER, "tasks": tasks, "additional_attempts": len(tasks),
              "accepted": sum(item["passed"] for item in tasks), "views": len(views),
              "prior_pilot_task": PILOT["task"], "exports": {"teacher": digest(path)}}
    if args.capture:
        RECEIPT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    elif report != read(RECEIPT):
        raise SystemExit("released cohort differs from independent replay")
    print(json.dumps({k: v for k, v in report.items() if k != "tasks"}))


if __name__ == "__main__":
    main()
