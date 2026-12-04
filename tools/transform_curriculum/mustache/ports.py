"""Build source-faithful ports and native-certified matched port directions on real template workspaces."""

import base64
import json

from suite import (
    HERE,
    OUT,
    ROOT,
    PINS,
    ENGINES,
    blob,
    case_for,
    contract,
    dump,
    encode,
    files,
    ref,
    save,
    sha,
)


def partition(rows, split, outputs, source, target=None):
    rows = [
        r
        for r in rows
        if (r["project"] == "spec") == (split == "train") and r["id"] in outputs[source]
    ]
    if target is not None:
        rows = [
            r for r in rows if outputs[target].get(r["id"]) == outputs[source][r["id"]]
        ]
    groups = {}
    for r in rows:
        result = dict(r)
        result["expected"] = base64.b64decode(outputs[source][r["id"]]).decode()
        groups.setdefault(r["group"], []).append(result)
    public = []
    private = []
    if target is not None:
        first = [items[0] for items in groups.values()]
        rest = [r for items in groups.values() for r in items[1:]]
        return [case_for(first, "public", public_manifest=True)], [
            case_for(rest[i : i + 32], f"concealed/{i}")
            for i in range(0, len(rest), 32)
        ]
    for group, items in groups.items():
        # One small, genuine example per fixture category for inspection/feedback.
        first, *rest = items
        public.append(case_for([first], group + "/public"))
        for i in range(0, len(rest), 10):
            private.append(case_for(rest[i : i + 10], group + "/" + str(i)))
    return public, private


def row(rows, split, outputs, source, target, faithful=False):
    a = ref(source)
    entry = (
        {"javascript": "main.mjs", "python": "main.py", "ruby": "main.rb"}[target]
        if faithful
        else contract(target)["entry"]
    )
    dest = target if faithful else PINS[target]["language"]
    public, private = partition(
        rows, split, outputs, source, None if faithful else target
    )
    if not public or not private:
        raise ValueError(f"{source}/{target}: insufficient workloads")
    src = files(source)
    task = (
        f"mustache/{source}-to-{target}/"
        + ("source-faithful" if faithful else "shared")
        + "/"
        + split
    )
    refs = [a, ref("spec" if split == "train" else "mustache.js")]
    if not faithful:
        refs.append(ref(target))
    prompt = (
        f"Translate this {source} template-rendering application from {PINS[source]['language']} to {dest}. "
        f"The entry point is {entry}. A batch on stdin is a JSON array with template, context, partials and output paths. "
        "For every job read the named UTF-8 template, JSON context and partial files, render with the supplied source engine's "
        "semantics and write the exact UTF-8 output, creating parent directories. Leave input files intact. "
        "Copy src://LICENSE to dst://source-notices/LICENSE. Put the rendering engine in modules imported by the entry point."
    )
    if not faithful:
        prompt += f" The compatibility profile is the shared behavior of this source and the pinned {target} engine."
    v = {
        "kind": "repo_transform_cli",
        "workspace_files": src,
        "target_contract": {
            "language": dest,
            "entry": entry,
            "build_cmd": [],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        },
        "required_source_copies": {"source-notices/LICENSE": "LICENSE"},
        "public_cases": public,
        "private_cases": private,
    }
    return {
        "id": task,
        "task_id": task,
        "track": "whole_workload_translation",
        "domain": "mustache",
        "split": split,
        "language": dest,
        "source_language": PINS[source]["language"],
        "source_entry": contract(source)["entry"],
        "source_files": sorted(src),
        "oss_repo": a["repo"],
        "oss_commit": a["revision"],
        "oss_license": a["license"],
        "provenance": refs,
        "prompt": prompt,
        "verifier": v,
    }


def faithful():
    from suite import samples

    results = json.loads((OUT / "checks/chevron.json").read_bytes())["outputs"]
    r = row(samples(), "train", {"chevron": results}, "chevron", "javascript", True)
    save(OUT / "source-faithful-train.jsonl", dump(r) + b"\n")
    return r


if __name__ == "__main__":
    print(faithful()["id"])
