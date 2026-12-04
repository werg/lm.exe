#!/usr/bin/env python3
"""Verify a two-record SQLite workflow and its repair in the upstream Tk application."""

import argparse
import base64
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "tools")]
from tinker_multilang.interaction_surface import frozen_paths, index_lineage, lineage
from tinker_multimodal.ui_capture import (
    record_desktop_ui_episode,
    build_ui_debug_counterfactual,
)
from wave42_browser_desktop_ui import _desktop_specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "runs/wave42-browser-desktop-ui/train.jsonl",
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with args.source.open() as stream:
        source = next(
            r for r in map(json.loads, stream) if r["id"].endswith("add_student_sqlite")
        )
    spec = next(
        s for s in _desktop_specs() if s["repo"] == source["metadata"]["oss_repo"]
    )
    v = dict(source["verifier"])
    files = json.loads(
        gzip.decompress(base64.b64decode(v.pop("workspace_files_gz_b64")))
    )
    v.pop("max_turns", None)
    records = [["S401", "Evelyn", "Boyd"], ["S402", "Mary", "Jackson"]]
    v["sqlite_checks"][0]["expected"] = records
    v["file_checks"][0]["name"] = "both_students_displayed"
    v["file_checks"][0]["text_contains"] = [w for parts in records for w in parts]
    actions = []
    for i, parts in enumerate(records):
        if i:
            actions.append({"name": "ui.click", "arguments": {"x": 461, "y": 576}})
        for y, word in zip((227, 265, 303), parts, strict=True):
            actions.extend(
                [
                    {"name": "ui.click", "arguments": {"x": 509, "y": y}},
                    {"name": "ui.type", "arguments": {"text": word}},
                ]
            )
        actions.append({"name": "ui.click", "arguments": {"x": 109, "y": 576}})
    actions.append({"name": "ui.click", "arguments": {"x": 285, "y": 576}})
    goal = "Add S401 Evelyn Boyd, clear the form, and add S402 Mary Jackson. Verify both records in the database and list."
    target = args.out / "train.jsonl"
    seen = (
        {r["id"] for r in map(json.loads, target.open())} if target.exists() else set()
    )
    frozen = index_lineage(frozen_paths(ROOT / "runs"))
    for mode in ("drive", "debug"):
        uid = "w52c-desktop-two-records-" + mode
        if uid in seen:
            continue
        kwargs = dict(
            episode_id=uid,
            goal=goal,
            metadata=source["metadata"],
            verifier=v,
            screenshots_dir=args.out / "screenshots",
            final_answer="Verified both student records.",
        )
        try:
            if mode == "drive":
                row = record_desktop_ui_episode(
                    actions=actions, workspace_files=files, **kwargs
                )
            else:
                kwargs["goal"] = "Repair the incorrect student ID binding. " + goal
                row = build_ui_debug_counterfactual(
                    mode="desktop",
                    gold_workspace_files=files,
                    bug_mutations=spec["debug_task"]["bug_mutations"],
                    drive_actions=actions,
                    **kwargs
                )
            if lineage(row) & frozen:
                raise ValueError("frozen lineage collision")
            with target.open("a") as out:
                print(json.dumps(row, separators=(",", ":")), file=out)
        except Exception as exc:
            with (args.out / "errors.jsonl").open("a") as out:
                print(json.dumps({"id": uid, "error": str(exc)}), file=out)


if __name__ == "__main__":
    main()
