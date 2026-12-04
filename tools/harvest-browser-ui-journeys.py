#!/usr/bin/env python3
"""Drive and repair the actual OSS workspaces qualified by the inverted recorder."""

import argparse
from contextlib import nullcontext
from itertools import islice
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multimodal.ui_capture import (
    record_browser_ui_episode,
    build_ui_debug_counterfactual,
)


def record(job):
    spec, source, mode, outdir = job
    eid = spec["id"] + "-" + mode
    try:
        if "expectedDisplay" in spec:
            label = spec["expectedDisplay"]
            check = (
                "Array.from(document.querySelectorAll('input,output,textarea,div,span,td,p')).some(e=>e.getBoundingClientRect().width&&!e.closest('button')&&(e.value??e.innerText??'').trim()==="
                + json.dumps(label)
                + ")"
            )
            goal = (
                "Use the calculator to evaluate "
                + source["expression"]
                + " and verify the displayed result."
            )
        else:
            label = ", ".join(spec["expectedText"])
            check = (
                json.dumps(spec["expectedText"])
                + ".every(t=>document.body.innerText.includes(t))"
            )
            goal = "Add these tasks and verify that the list contains both: " + label
        verifier = dict(
            entry_path=spec["entry"],
            dom_checks=[{"name": "visible_result", "js": check}],
        )
        actions = [
            {
                "name": "ui."
                + {"click": "click", "fill": "type", "press": "press"}[a["name"]],
                "arguments": a["arguments"],
            }
            for a in spec["actions"]
        ]
        kwargs = dict(
            episode_id=eid,
            goal=goal,
            verifier=verifier,
            metadata=source["metadata"],
            split=spec["split"],
            final_answer="Verified " + label + " in the running application.",
            screenshots_dir=outdir / "screenshots",
            verify_replay=True,
        )
        if mode == "drive":
            return record_browser_ui_episode(
                workspace_files=source["files"], actions=actions, **kwargs
            )
        # A broken pointer handler is exercised by the same native click sequence.
        files = source["files"]
        broken = next(
            a["arguments"]["selector"] for a in spec["actions"] if a["name"] == "click"
        )
        anchor = re.search(r"</body\s*>", files[spec["entry"]], re.I)
        if not anchor:
            raise ValueError("no HTML body insertion point")
        blocker = (
            "<script>document.addEventListener('click',e=>{if(e.target.closest("
            + json.dumps(broken)
            + "))e.stopImmediatePropagation()},true)</script>"
        )
        mutation = {
            "path": spec["entry"],
            "old_str": anchor[0],
            "new_str": blocker + anchor[0],
            "description": "A capture-phase click listener prevents the control's handler from running.",
        }
        kwargs["goal"] = "Diagnose and repair the unresponsive control. " + goal
        return build_ui_debug_counterfactual(
            mode="browser",
            gold_workspace_files=files,
            bug_mutations=[mutation],
            drive_actions=actions,
            **kwargs
        )
    except Exception as exc:
        return {"error": str(exc)[:600], "id": eid}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--drive", type=int, default=155)
    parser.add_argument("--debug", type=int, default=105)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    specs = {
        s["id"]: s
        for s in map(
            json.loads, (args.browser / "catalog.jsonl").read_text().splitlines()
        )
    }
    done = set()
    for path in (args.out / "train.jsonl", args.out / "eval.jsonl"):
        if not path.exists():
            continue
        done.update(json.loads(s)["id"] for s in path.open())

    def jobs():
        for split in ("train", "eval"):
            path = args.browser / (split + ".jsonl")
            if not path.exists():
                continue
            for line in path.open():
                row = json.loads(line)
                spec = specs.get(row["id"])
                if not spec or not (
                    "expectedDisplay" in spec or "expectedText" in spec
                ):
                    continue
                # Use the visible button labels from the initial native DOM for a human-readable goal.
                selectors = [a["arguments"].get("selector") for a in spec["actions"]]
                expression = "the requested expression"
                if "expectedDisplay" in spec:
                    from bs4 import BeautifulSoup

                    soup = BeautifulSoup(
                        row["task"]["files"][spec["entry"]], "html.parser"
                    )
                    labels = []
                    for selector in selectors:
                        elem = soup.select_one(selector)
                        if elem is None:
                            break
                        labels.append(elem.get("value") or elem.get_text(strip=True))
                    if len(labels) != len(selectors) or not all(labels):
                        continue
                    expression = " ".join(labels)
                for mode in ("drive", "debug"):
                    if row["id"] + "-" + mode not in done:
                        yield (
                            spec,
                            dict(
                                files=row["task"]["files"],
                                metadata=row["metadata"],
                                expression=expression,
                            ),
                            mode,
                            args.out,
                        )

    counts = {
        "drive": sum(x.endswith("-drive") for x in done),
        "debug": sum(x.endswith("-debug") for x in done),
    }
    with (
        ProcessPoolExecutor(args.workers) if args.workers > 1 else nullcontext()
    ) as pool:
        pending = jobs()
        while any(counts[k] < getattr(args, k) for k in counts):
            batch = list(
                islice(
                    (j for j in pending if counts[j[2]] < getattr(args, j[2])),
                    args.workers,
                )
            )
            if not batch:
                break
            results = pool.map(record, batch) if pool else map(record, batch)
            for row, job in zip(results, batch):
                file = "errors" if "error" in row else row["split"]
                with (args.out / (file + ".jsonl")).open("a") as out:
                    print(json.dumps(row, separators=(",", ":")), file=out)
                if "error" not in row:
                    counts[job[2]] += 1


if __name__ == "__main__":
    main()
