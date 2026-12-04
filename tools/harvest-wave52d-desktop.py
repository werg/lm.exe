#!/usr/bin/env python3
"""Replay text editing and repair journeys in pinned OSS Tk workspaces."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from tinker_multilang.interaction_surface import frozen_paths, index_lineage, lineage
from tinker_multimodal.ui_capture import (
    build_ui_debug_counterfactual,
    encode_workspace_files_gz_b64,
    record_desktop_ui_episode,
)
from tinker_multimodal.ui_interaction_env import DesktopUiLoopEnv
from wave42_browser_desktop_ui import (
    _tk_cmd,
    ensure_repo_cloned,
    load_workspace_files,
)

ROOT = Path(__file__).resolve().parents[1]


def act(name, **arguments):
    return {"name": "ui." + name, "arguments": arguments}


def editing_journeys(click):
    def key(key_name):
        return act("key", key=key_name)

    def text(content):
        return act("type", text=content)

    return (
        (
            "draft",
            "Type two lines of a handoff note",
            "Inventory review\nCount spare cables",
            [
                click,
                text("Inventory review"),
                key("Return"),
                text("Count spare cables"),
            ],
        ),
        (
            "correct",
            "Replace the estimated count with the corrected count",
            "Supplies: 16",
            [click, text("Supplies: 12"), key("BackSpace"), text("6")],
        ),
        (
            "prepend",
            "Add a heading above the existing planning note",
            "Friday agenda\nConfirm venue",
            [
                click,
                text("Confirm venue"),
                key("Home"),
                text("Friday agenda"),
                key("Return"),
            ],
        ),
        (
            "delete",
            "Remove the draft footer, leaving the first two lines",
            "Customer reply\nConfirm delivery",
            [
                click,
                text("Customer reply"),
                key("Return"),
                text("Confirm delivery"),
                key("Return"),
                text("Internal draft"),
                key("Shift+Home"),
                key("BackSpace"),
                key("BackSpace"),
            ],
        ),
    )


def editor_click(files, verifier):
    row = {
        "id": "discover-editor",
        "goal": "Locate the visible editor",
        "verifier": {
            **verifier,
            "workspace_files_gz_b64": encode_workspace_files_gz_b64(files),
        },
    }
    with DesktopUiLoopEnv(row, max_turns=4, obs_role="tool") as env:
        state = env.workspace_dir / ".tk_a11y.json"
        for _ in range(20):
            if state.exists():
                break
            time.sleep(0.1)
        widgets = json.loads(state.read_text())["widgets"]
        editor = max(
            (w for w in widgets if w["class"] == "Text"),
            key=lambda w: w["bbox"][2] * w["bbox"][3],
        )
        x, y = editor["center"]
        return act("click", x=x, y=y)


def collect(spec, args, seen, rejected):
    repo, commit = ensure_repo_cloned(spec["repo"], args.sources)
    if commit != spec["commit"] or subprocess.check_output(
        ["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"]
    ):
        raise ValueError("desktop checkout differs from the pinned source")
    subdir = spec.get("subdir", ".")
    entry = spec["entry"]
    workspace = repo / subdir
    images = tuple(
        p.relative_to(workspace).as_posix()
        for p in workspace.rglob("*")
        if p.suffix.lower() in (".png", ".gif", ".ico", ".xbm")
        and p.is_file()
        and p.stat().st_size <= 96 * 1024
    )
    files = load_workspace_files(repo, subdir=subdir, include_binary_b64=images)
    files = {path: content for path, content in files.items() if content}
    verifier = {
        "cmd": _tk_cmd("file", entry),
        "width": 1080,
        "height": 720,
        "require_visual_change": True,
    }
    click = editor_click(files, verifier)
    if (
        spec["editable"].count("(") != 1
        or files[spec.get("repair_file", entry)].count(spec["editable"]) != 1
    ):
        raise ValueError("could not identify the text editor constructor")
    enabled = spec["editable"]
    if "state='normal'" in enabled:
        disabled = enabled.replace("state='normal'", "state='disabled'")
    elif enabled.endswith(")"):
        disabled = enabled[:-1] + ", state='disabled')"
    elif enabled.endswith(","):
        disabled = enabled + " state='disabled',"
    else:
        raise ValueError(
            "editor constructor anchor must end with a comma or closing parenthesis"
        )
    repair_file = spec.get("repair_file", entry)
    compile(files[repair_file].replace(enabled, disabled, 1), repair_file, "exec")
    for name, description, expected, actions in editing_journeys(click):
        for mode in ("drive", "debug"):
            uid = f"w52d-desktop-{sha256(spec['repo'].encode()).hexdigest()[:10]}-{name}-{mode}"
            if uid in seen:
                continue
            kwargs = {
                "episode_id": uid,
                "split": spec["split"],
                "goal": f"{description}. Leave exactly {expected!r} in the editor.",
                "final_answer": "Verified the edited text in the application.",
                "screenshots_dir": args.out / "screenshots",
                "verifier": {
                    **verifier,
                    "file_checks": [
                        {
                            "name": "editor_value",
                            "path": ".tk_a11y.json",
                            "text_contains": '"value": ' + json.dumps(expected),
                        }
                    ],
                },
                "metadata": {
                    "oss_repo": spec["repo"],
                    "oss_commit": commit,
                    "oss_license": spec["license"],
                },
            }
            try:
                if mode == "drive":
                    row = record_desktop_ui_episode(
                        workspace_files=files, actions=actions, **kwargs
                    )
                else:
                    kwargs["goal"] = (
                        "Fix typing in the unresponsive editor. " + kwargs["goal"]
                    )
                    row = build_ui_debug_counterfactual(
                        mode="desktop",
                        gold_workspace_files=files,
                        drive_actions=actions,
                        bug_mutations=[
                            {
                                "path": spec.get("repair_file", entry),
                                "old_str": enabled,
                                "new_str": disabled,
                                "description": "The editor starts in a disabled state.",
                            }
                        ],
                        **kwargs,
                    )
                if lineage(row) & rejected[spec["split"]]:
                    raise ValueError("desktop episode overlaps reserved lineage")
                with (args.out / (spec["split"] + ".jsonl")).open("a") as out:
                    print(json.dumps(row, separators=(",", ":")), file=out)
            except Exception as exc:
                with (args.out / "desktop-errors.jsonl").open("a") as out:
                    print(
                        json.dumps(
                            {"id": uid, "repo": spec["repo"], "error": str(exc)[:700]}
                        ),
                        file=out,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument(
        "--sources", type=Path, default=Path("runs/wave52d-sources/discovered")
    )
    parser.add_argument("--out", type=Path, default=Path("runs/wave52d-ui-control"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frozen = index_lineage(frozen_paths(ROOT / "runs"))
    reserved_dirs = (
        "wave52a-reactive",
        "wave52b-reactive",
        "wave52c-browser-assembled",
        "wave52c-control",
        "wave52c-ui",
        "wave52d-browser-rich",
        "wave52d-native-reactive",
    )

    def prior(split):
        paths = [ROOT / "runs" / name / (split + ".jsonl") for name in reserved_dirs]
        paths.append(args.out / (split + ".jsonl"))
        return [p for p in paths if p.is_file()]

    rejected = {
        key: frozen | index_lineage(prior(other))
        for key, other in (("train", "eval"), ("eval", "train"))
    }
    seen = {
        r["id"]
        for split in ("train", "eval")
        for path in prior(split)
        if path.parent == args.out
        for r in map(json.loads, path.open())
    }
    with args.catalog.open() as catalog:
        for spec in map(json.loads, catalog):
            try:
                if ("repo", spec["repo"].lower()) in rejected[spec["split"]]:
                    raise ValueError("repository overlaps reserved lineage")
                collect(spec, args, seen, rejected)
            except (
                OSError,
                RuntimeError,
                ValueError,
                subprocess.SubprocessError,
            ) as exc:
                with (args.out / "desktop-errors.jsonl").open("a") as out:
                    print(
                        json.dumps({"repo": spec["repo"], "error": str(exc)[:700]}),
                        file=out,
                    )


if __name__ == "__main__":
    main()
