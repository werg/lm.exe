#!/usr/bin/env python3
"""Drive and repair the actual OSS workspaces qualified by the inverted recorder."""

import argparse
from collections import Counter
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

ACTIONS = {
    "click": "click",
    "fill": "type",
    "press": "press",
    "select": "select",
    "scroll": "scroll",
}


def record(job):
    spec, source, mode, outdir = job
    eid = spec["id"] + "-" + mode
    try:
        if "ui" in spec:
            check, goal = spec["ui"]["check"], spec["ui"]["goal"]
            label = spec["ui"].get("label", "the requested result")
        elif "markdownTitle" in spec:
            label = spec["markdownTitle"]
            goal = f"Write Markdown with the heading {label!r}, a Changes subheading, and the Review and Publish list items. Verify the preview."
            check = (
                f"Array.from(document.querySelectorAll('h1')).some(e=>e.innerText==={json.dumps(label)})"
                " && Array.from(document.querySelectorAll('li')).some(e=>e.innerText==='Publish')"
            )
        elif "formattedJson" in spec:
            label = json.dumps(spec["formattedJson"], separators=(",", ":"))
            goal = f"Format this JSON and verify that it is indented: {label}"
            check = (
                f"Array.from(document.querySelectorAll('textarea,pre,code')).some(e=>"
                f"{{const t=e.value??e.innerText;return t.includes('\\n') && t.replace(/\\s+/g,'')==={json.dumps(label)}}})"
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
                "name": "ui." + ACTIONS[a["name"]],
                "arguments": {
                    **a["arguments"],
                    **({"clear": True} if a["name"] == "fill" else {}),
                },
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
        files = dict(source["files"])
        for url, path in spec.get("assetAliases", {}).items():
            if url.startswith("/") and not url.startswith("//") and path in files:
                alias = url.removeprefix("/")
                if (
                    not alias
                    or ".." in Path(alias).parts
                    or "?" in alias
                    or "#" in alias
                ):
                    continue
                files.setdefault(alias, files[path])
        if mode == "drive":
            return record_browser_ui_episode(
                workspace_files=files, actions=actions, **kwargs
            )
        action = spec.get("ui", {}).get("brokenAction")
        if action is None:
            action_names = (
                ("press", "click")
                if "expectedText" in spec
                else ("fill", "click", "press")
            )
            action = next(a for a in spec["actions"] if a["name"] in action_names)
        blocked = {
            "fill": ["input"],
            "press": ["keydown", "keypress", "keyup", "change", "submit"],
            "click": ["pointerup", "mouseup", "click", "submit"],
        }[action["name"]]
        selector = action["arguments"]["selector"]
        html = files[spec["entry"]]
        anchor = re.search(r"</body\s*>|</html\s*>", html, re.I)
        old = anchor[0] if anchor else html[-120:]
        blocker = (
            "<script>for(const kind of "
            + json.dumps(blocked)
            + ")document.addEventListener(kind,e=>{const sel="
            + json.dumps(selector)
            + ";const control=document.querySelector(sel);"
            + "if(e.target.closest?.(sel)||e.target===control?.form)"
            + "{e.preventDefault();e.stopImmediatePropagation()}},true)</script>"
        )
        mutation = {
            "path": spec["entry"],
            "old_str": old,
            "new_str": blocker + old if anchor else old + blocker,
            "description": "A capture listener prevents the control's event handlers from running.",
        }
        kwargs["goal"] = "Diagnose and repair the unresponsive control. " + goal
        return build_ui_debug_counterfactual(
            mode="browser",
            gold_workspace_files=files,
            bug_mutations=[mutation],
            drive_actions=actions,
            **kwargs,
        )
    except Exception as exc:
        return {"error": str(exc)[:600], "id": eid}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--train-per-mode", type=int, default=25)
    parser.add_argument("--eval-per-mode", type=int, default=12)
    parser.add_argument("--per-repo-per-mode", type=int, default=2)
    args = parser.parse_args()
    if args.workers != 1:
        parser.error("browser capture requires one worker")
    args.out.mkdir(parents=True, exist_ok=True)
    seen = set()
    counts = Counter()
    repos = Counter()
    for split in ("train", "eval"):
        path = args.out / (split + ".jsonl")
        if path.exists():
            for row in map(json.loads, path.open()):
                if row.get("track") not in {
                    "wave42-browser-ui-drive",
                    "wave42-browser-ui-debug",
                }:
                    continue
                uid = row["id"]
                mode = uid.rsplit("-", 1)[-1]
                seen.add(uid)
                counts[split, mode] += 1
                repos[split, row["metadata"]["oss_repo"], mode] += 1

    def jobs(split):
        for root in args.browser:
            source = root / (split + ".jsonl")
            if not source.exists():
                continue
            specs = {
                s["id"]: s for s in map(json.loads, (root / "catalog.jsonl").open())
            }
            for row in map(json.loads, source.open()):
                spec = specs.get(row["id"])
                if not spec or not {
                    "ui",
                    "expectedText",
                    "markdownTitle",
                    "formattedJson",
                }.intersection(spec):
                    continue
                ui_actions = spec.get("ui", {}).get("actions", spec["actions"])
                spec = {**spec, "actions": ui_actions}
                if any(a["name"] not in ACTIONS for a in ui_actions):
                    continue
                for mode in ("drive", "debug"):
                    if spec["id"] + "-" + mode not in seen:
                        yield spec, {
                            "files": row["task"]["files"],
                            "metadata": row["metadata"],
                        }, mode, args.out

    for split, limit in (("train", args.train_per_mode), ("eval", args.eval_per_mode)):
        for job in jobs(split):
            spec, _, mode, _ = job
            if all(counts[split, kind] >= limit for kind in ("drive", "debug")):
                break
            if (
                counts[split, mode] >= limit
                or repos[split, spec["repo"], mode] >= args.per_repo_per_mode
            ):
                continue
            row = record(job)
            file = "errors" if "error" in row else split
            with (args.out / (file + ".jsonl")).open("a") as out:
                print(json.dumps(row, separators=(",", ":")), file=out)
            if "error" not in row:
                counts[split, mode] += 1
                repos[split, spec["repo"], mode] += 1


if __name__ == "__main__":
    main()
