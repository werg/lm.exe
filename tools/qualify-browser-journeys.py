#!/usr/bin/env python3
"""Qualify arithmetic and task-list journeys against pinned, permissively licensed static apps."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import argparse
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from playwright.sync_api import sync_playwright

MODULE = importlib.util.spec_from_file_location(
    "browser_harvest", Path(__file__).with_name("harvest-playwright-browser-exec.py")
)
recorder = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(recorder)
from tinker_multilang.interaction_surface import frozen_paths, index_lineage, lineage

CONTROLS = """() => {
function selector(e) {
  if(e.id && document.querySelectorAll('#'+CSS.escape(e.id)).length===1) return '#'+CSS.escape(e.id);
  const steps=[];
  while(e && e.tagName!=='HTML') {
    steps.unshift(e.tagName.toLowerCase()+':nth-child('+([...e.parentElement.children].indexOf(e)+1)+')');
    e=e.parentElement;
  }
  return steps.join(' > ');
}
return [...document.querySelectorAll('body *')].filter(e => e.getBoundingClientRect().width && e.getBoundingClientRect().height)
 .filter(e=>['BUTTON','INPUT','A','TD','LI'].includes(e.tagName) || e.childElementCount===0)
 .map(e=>({label:(e.value || e.innerText || e.getAttribute('aria-label') || '').trim(), selector:selector(e),
  tag:e.tagName,type:e.type, classes:[...e.classList].join(" "), placeholder:e.placeholder||''}));
}"""


def actions_for(kind, controls):
    if kind.startswith("calculator"):
        keys = {}
        for element in controls:
            keys.setdefault(element["label"], element["selector"])
        for operator, labels, pairs in (
            ("+", ["+", "＋"], [(7, 6), (8, 9), (3, 9)]),
            ("-", ["-", "−", "–"], [(8, 5), (3, 9), (7, 2)]),
            ("*", ["×", "*", "x", "X"], [(6, 7), (8, 4), (5, 9)]),
            ("/", ["÷", "/"], [(8, 4), (9, 3), (6, 2)]),
        ):
            op = next((keys[k] for k in labels if k in keys), None)
            for x, y in pairs:
                if not op or not {str(x), str(y), "="} <= keys.keys():
                    continue
                value = {"+": x + y, "-": x - y, "*": x * y, "/": x / y}[operator]
                yield (
                    f"{x}{operator}{y}",
                    [
                        {"name": "click", "arguments": {"selector": s}}
                        for s in [keys[str(x)], op, keys[str(y)], keys["="]]
                    ],
                    {"expectedDisplay": format(value, "g")},
                )
    elif kind.startswith("tic-tac-toe"):
        groups = {}
        for element in controls:
            if element["label"] or element["tag"] == "INPUT":
                continue
            groups.setdefault((element["tag"], element["classes"]), []).append(
                element["selector"]
            )
        board = next(
            (
                items
                for (tag, cls), items in groups.items()
                if len(items) == 9
                and (
                    tag in ("BUTTON", "TD")
                    or re.search("cell|square|box|tile|field", cls, re.I)
                )
            ),
            None,
        )
        if board:
            for name, moves in [
                ("top", [0, 3, 1, 4, 2]),
                ("left", [0, 1, 3, 2, 6]),
                ("diagonal", [0, 1, 4, 2, 8]),
                ("bottom", [6, 0, 7, 1, 8]),
                ("counter-diagonal", [2, 0, 4, 1, 6]),
                ("second-row", [0, 3, 2, 4, 6, 5]),
                ("draw", [0, 1, 2, 4, 3, 5, 7, 6, 8]),
            ]:
                yield name, [
                    {"name": "click", "arguments": {"selector": board[i]}}
                    for i in moves
                ], {"board": board, "moves": moves}
    elif kind.startswith("markdown-editor"):
        target = next((c["selector"] for c in controls if c["tag"] == "TEXTAREA"), None)
        if target:
            for name, title in [
                ("release", "Release notes"),
                ("meeting", "Meeting notes"),
            ]:
                body = "# " + title + "\n"
                texts = [
                    body,
                    body + "\n## Changes",
                    body + "\n## Changes\n\n- Review",
                    body + "\n## Changes\n\n- Review\n- Publish",
                ]
                yield name, [
                    {"name": "fill", "arguments": {"selector": target, "text": t}}
                    for t in texts
                ], {"markdownTitle": title}
    elif kind.startswith(("drawing-app", "paint-app")):
        target = next((c["selector"] for c in controls if c["tag"] == "CANVAS"), None)
        if target:
            for name, points in [
                (
                    "rectangle",
                    [(0.2, 0.2), (0.8, 0.2), (0.8, 0.7), (0.2, 0.7), (0.2, 0.2)],
                ),
                (
                    "diamond",
                    [(0.5, 0.1), (0.85, 0.5), (0.5, 0.85), (0.15, 0.5), (0.5, 0.1)],
                ),
                (
                    "staircase",
                    [(0.1, 0.2), (0.35, 0.2), (0.35, 0.45), (0.65, 0.45), (0.65, 0.7)],
                ),
                (
                    "letter-m",
                    [(0.1, 0.8), (0.1, 0.2), (0.45, 0.6), (0.8, 0.2), (0.8, 0.8)],
                ),
            ]:
                yield name, [
                    {
                        "name": "draw",
                        "arguments": {"selector": target, "from": a, "to": b},
                    }
                    for a, b in zip(points, points[1:])
                ], {"verifyCanvas": True}
    elif kind.startswith("json-formatter"):
        target = next((c["selector"] for c in controls if c["tag"] == "TEXTAREA"), None)
        button = next(
            (
                c["selector"]
                for c in controls
                if re.search(r"^(format|beautify|pretty)", c["label"], re.I)
            ),
            None,
        )
        if target and button:
            for name, data in [
                ("catalog", {"units": ["kg", "m"], "enabled": False}),
                ("routes", {"paths": ["/api", "/status"], "next": None}),
            ]:
                base = {"items": []}
                ops = [
                    {
                        "name": "fill",
                        "arguments": {
                            "selector": target,
                            "text": json.dumps(d, separators=(",", ":")),
                        },
                    }
                    for d in (base, data)
                ]
                click = {"name": "click", "arguments": {"selector": button}}
                yield name, [ops[0], click, ops[1], click], {"formattedJson": data}
    elif kind.startswith(("todo-list", "pwa-todo")):
        inputs = [
            c
            for c in controls
            if c["tag"] == "INPUT"
            and c["type"] in ("text", "search")
            and not re.search("search|filter", c["placeholder"], re.I)
        ]
        if len(inputs) != 1:
            return
        target = inputs[0]["selector"]
        submits = [
            c
            for c in controls
            if re.fullmatch(r"add( task| todo| item)?|\+|submit", c["label"], re.I)
        ]
        for label, items in [
            ("release", ["Review release notes", "Publish changelog"]),
            ("inventory", ["Count spare cables", "Order replacement labels"]),
        ]:
            ops = []
            for text in items:
                ops.append(
                    {"name": "fill", "arguments": {"selector": target, "text": text}}
                )
                ops.append(
                    {"name": "click", "arguments": {"selector": submits[0]["selector"]}}
                    if submits
                    else {
                        "name": "press",
                        "arguments": {"selector": target, "key": "Enter"},
                    }
                )
            yield label, ops, {"expectedText": items}


def qualify(job):
    slug, kind, output, split, frozen = job
    root = Path(output)
    uid = slug.replace("/", "__")
    source = root / "repos" / uid
    records = []
    try:
        if not source.exists():
            subprocess.run(
                [
                    "git",
                    "clone",
                    "-q",
                    "--depth=1",
                    "--",
                    "https://github.com/" + slug + ".git",
                    source,
                ],
                timeout=40,
                check=True,
                capture_output=True,
            )
        commit = subprocess.check_output(
            ["git", "-C", source, "rev-parse", "HEAD"], text=True
        ).strip()
        if ("commit", commit) in frozen:
            raise ValueError("commit in frozen suite")
        license_file = next(
            (
                p
                for p in source.iterdir()
                if p.name.lower().startswith(("license", "copying"))
                and p.is_file()
                and not p.is_symlink()
                and "permission is hereby granted, free of charge"
                in re.sub(r"\s+", " ", p.read_text(errors="replace").lower())
            ),
            None,
        )
        if not license_file:
            raise ValueError("no MIT grant found")
        entries = sorted(
            source.rglob("index.html"), key=lambda p: (len(p.parts), str(p))
        )
        entries = [
            p
            for p in entries
            if not set(("node_modules", ".git", "test", "tests", "examples", "vendor"))
            & set(p.parts)
        ]
        if not entries or any(p.is_symlink() for p in source.rglob("*")):
            raise ValueError("no standalone static checkout")
        entry = entries[0]
        with sync_playwright() as pw, pw.chromium.launch(
            executable_path="/usr/bin/google-chrome"
        ) as chrome:
            with recorder.serve(
                entry.parent
            ) as origin, chrome.new_context() as context:
                context.route(
                    "**/*",
                    lambda r: (
                        r.continue_()
                        if r.request.url.startswith(origin + "/")
                        else r.abort()
                    ),
                )
                page = context.new_page()
                page.goto(origin + "/index.html", wait_until="load", timeout=6000)
                controls = page.evaluate(CONTROLS)
            for expression, actions, checks in actions_for(kind, controls):
                identity = sha256((slug + commit + expression).encode()).hexdigest()[
                    :16
                ]
                spec = dict(
                    id="w52c-" + identity,
                    repo=slug,
                    commit=commit,
                    license="MIT",
                    split=split,
                    subdir=entry.parent.relative_to(source).as_posix(),
                    entry=entry.name,
                    actions=actions,
                    **checks,
                )
                spec["pair_id"] = uid + "-" + kind
                spec["track"] = (
                    "browser_counterfactual_pair"
                    if records
                    else "browser_exec_reactive"
                )
                try:
                    row = recorder.checked_row(chrome, entry.parent.resolve(), spec)
                    if lineage(row) & frozen:
                        continue
                    records.append((spec, row))
                except Exception as exc:
                    records.append((spec, {"error": str(exc)[:300]}))
    except Exception as exc:
        records.append(({"repo": slug}, {"error": str(exc)[:300]}))
    return slug, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources",
        nargs="+",
        type=Path,
        help="TSV files from a GitHub MIT-licensed repository search",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--retry-empty",
        action="store_true",
        help="Requalify journeys previously skipped by the recorder",
    )
    parser.add_argument(
        "--max-new-train",
        type=int,
        help="Stop after completing the repository that reaches this many new training rows",
    )
    opts = parser.parse_args()
    accepted_train = 0
    opts.out.mkdir(parents=True, exist_ok=True)
    (opts.out / "repos").mkdir(exist_ok=True)
    frozen = index_lineage(frozen_paths(recorder.ROOT / "runs"))
    done = opts.out / "qualified.jsonl"
    seen = (
        {
            r["repo"]
            for r in map(json.loads, done.open())
            if r["accepted"] or not opts.retry_empty
        }
        if done.exists()
        else set()
    )
    jobs = []
    indexes = {}
    ids = set()
    for split in ("train", "eval"):
        target = opts.out / (split + ".jsonl")
        indexes[split] = index_lineage([target]) if target.exists() else set()
        if target.exists():
            ids.update(json.loads(s)["id"] for s in target.open())
    for source in opts.sources:
        for line in source.read_text().splitlines():
            slug = line.split("\t")[0]
            if (
                slug in seen
                or ("repo", slug.lower()) in frozen
                or not re.fullmatch(r"[\w.-]+/[\w.-]+", slug)
            ):
                continue
            seen.add(slug)
            split = (
                "eval"
                if int(sha256(slug.lower().encode()).hexdigest()[:8], 16) % 6 == 0
                else "train"
            )
            other = "train" if split == "eval" else "eval"
            if ("repo", slug.lower()) in indexes[other]:
                continue
            jobs.append((slug, source.stem, str(opts.out), split, frozen))
    with (
        ProcessPoolExecutor(opts.workers) if opts.workers > 1 else nullcontext()
    ) as executor:
        results = (
            (
                result
                for i in range(0, len(jobs), opts.workers)
                for result in executor.map(qualify, jobs[i : i + opts.workers])
            )
            if executor
            else map(qualify, jobs)
        )
        for slug, records in results:
            accepted = 0
            for spec, row in records:
                if "error" in row:
                    with (opts.out / "errors.jsonl").open("a") as out:
                        print(
                            json.dumps(
                                {"repo": slug, "journey": spec.get("id"), **row}
                            ),
                            file=out,
                        )
                    continue
                split = row["split"]
                keys = lineage(row)
                if (
                    row["id"] in ids
                    or keys & indexes["eval" if split == "train" else "train"]
                ):
                    continue
                with (opts.out / (split + ".jsonl")).open("a") as out:
                    print(json.dumps(row, separators=(",", ":")), file=out)
                with (opts.out / "catalog.jsonl").open("a") as out:
                    print(json.dumps(spec), file=out)
                ids.add(row["id"])
                indexes[split].update(keys)
                accepted += 1
                accepted_train += int(split == "train")
            with done.open("a") as out:
                print(json.dumps({"repo": slug, "accepted": accepted}), file=out)
            if opts.max_new_train is not None and accepted_train >= opts.max_new_train:
                break


if __name__ == "__main__":
    main()
