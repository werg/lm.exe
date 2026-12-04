"""Replay the GNU cp and mv same-basename tests in fresh native CLI worlds."""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import re
import shlex

from git_apply import (HERE, MODEL, ROOT, VIEWS, canonical, full_relation, jsonl, observe, read_pin,
                       runtime, sha, validate_pair, with_view, world_delta, write)

BASE = "partial-native-coreutils"
REPO = "https://github.com/coreutils/coreutils"
LICENSE = "GPL-3.0-or-later"
TEST = "tests/mv/childproof.sh"
ARCHIVE_PIN = "c16998c5def008371ee1a79f94799f80174b4134b9e9cc72b36f6d71884c5385"
RUNTIMES = {
    "current": {
        "bin": "/nix/store/g57zg1bh6jvpzvzdpn0x6dlkcdfh55wm-coreutils-9.12/bin", "version": "9.12",
        "sha256": "88dbc37da09913523598d490c18fd58bdceea0e70e8bd922f6131b64e6fedbfa",
        "revision": "c0f8514d989184921d9b12a4d103a7b23abc5af8",
    },
    "historical": {
        "bin": "/nix/store/imad8dvhp77h0pjbckp6wvmnyhp8dpgg-coreutils-9.8/bin", "version": "9.8",
        "sha256": "bc8074484da609f40497d0ff1d438cc1ba12e738dffe4489c11e0200b5dc4d72",
        "revision": "76e161dc2d70f2d3e0b908e756d62be91bb72c41",
    },
}


def extract_fixture(source):
    setup = source.split("returns_ 1 cp ", 1)[0]
    dirs = shlex.split(re.search(r"^mkdir (.+?) \|\| framework_failure_$", setup, re.MULTILINE)[1])
    files = {path: body + "\n" for body, path in re.findall(
        r"^echo (\w+) > (\S+) \|\| framework_failure_$", setup, re.MULTILINE,
    )}
    commands = {
        "plain_copy": re.search(r"^returns_ 1 cp (.+?) 2>", source, re.MULTILINE)[1],
        "numbered_copy": re.search(r"^cp (--backup=numbered .+?) \|\| fail=1$", source, re.MULTILINE)[1],
        "move": re.search(r"^returns_ 1 mv (.+?) 2>", source, re.MULTILINE)[1],
    }
    opts = {name: shlex.split(cmd) for name, cmd in commands.items()}
    operands = opts["plain_copy"]
    if opts["numbered_copy"][1:] != operands or opts["move"] != operands or set(files) != set(operands[:2]):
        raise ValueError("the upstream source and destination operands no longer match")
    return {"argv": operands, "stdin": "", "env_overrides": {}, "directories": dirs, "files": files}, opts


def check_upstream(command, initial, target):
    expected = dict(initial)
    if command == "numbered_copy":
        expected.update({"c/f": initial["b/f"], "c/f.~1~": initial["a/f"]})
    else:
        expected["c/f"] = initial["a/f"]
        if command == "move":
            del expected["a/f"]
    if target["exit"] != (0 if command == "numbered_copy" else 1) or target["stdout"] or target["world"] != expected:
        raise ValueError(f"{command}: native result differs from the upstream test assertions")


def source_context(sources, tool):
    src = sources["src/copy.c"].splitlines()
    branch = next(i for i, line in enumerate(src) if "will not overwrite just-created" in line)
    code = "\n".join(src[branch - 12:branch + 8])
    if tool == "cp":
        behavior = (
            "cp copies each source into the destination directory under its basename. "
            "With numbered backups, an overwritten destination is saved under a suffix such as .~1~. "
            "The original source files are preserved."
        )
    else:
        behavior = (
            "mv moves each source into the directory under its basename. A successful move removes the source "
            "path. A rejected overwrite preserves the source and the destination."
        )
    return behavior + "\n\nSelected shared src/copy.c branch\n" + code


def export(out):
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    archive = json.loads(gzip.decompress(read_pin(HERE / "coreutils-upstream.json.gz", ARCHIVE_PIN)))
    sources = archive["current"]
    current = RUNTIMES["current"]
    fixture, opts = extract_fixture(sources[TEST])
    tokenizer = tokenizer_utils.get_tokenizer(MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL), tokenizer)
    native, failures = {}, {}
    notices = []
    for version, spec in RUNTIMES.items():
        name = f"Coreutils-{spec['version']}-COPYING"
        notice = archive[version]["COPYING"].encode()
        write(out / name, notice)
        notices.append({"repo": REPO, "license": LICENSE, "revision": spec["revision"], "path": "COPYING",
                        "sha256": sha(notice), "runs_copy": f"{BASE}/{name}"})
        native[version] = {}
        for command in opts:
            try:
                tool = "mv" if command == "move" else "cp"
                config = {**spec, "path": f"{spec['bin']}/{tool}",
                          "banner": f"{tool} (GNU coreutils) {spec['version']}"}
                flags = opts[command][:-len(fixture["argv"])]
                initial, answer = observe(config, runtime(config), fixture, flags)
                check_upstream(command, initial, answer)
                native[version][command] = answer
            except (OSError, RuntimeError, ValueError) as error:
                failures[f"{version}/{command}"] = str(error)
    if failures:
        write(out / "failures.json", (canonical(failures) + "\n").encode())
        raise ValueError(f"published coreutils cases failed: {failures}")
    if native["historical"] != native["current"]:
        raise ValueError("historical coreutils observations differ")

    rows, controls, pairs = [], {}, {}
    plans = {
        "copy": (("current", "plain_copy"), ("current", "numbered_copy")),
        "move": (("current", "move"), ("historical", "move")),
    }
    for key, plan in plans.items():
        targets = [native[version][command] for version, command in plan]
        relation = full_relation(*targets)
        if relation != ("status_divergence" if key == "copy" else "agreement"):
            raise ValueError(f"{key}: native observations changed relation")
        paired = []
        for (version, command), answer in zip(plan, targets, strict=True):
            role = command if key == "copy" else version
            spec = RUNTIMES[version]
            tool = "cp" if key == "copy" else "mv"
            argv = [tool, *opts[command]]
            runtime_source = {"repo": REPO, "revision": spec["revision"], "license": LICENSE}
            fixture_source = {"repo": REPO, "revision": current["revision"], "license": LICENSE}
            context = source_context(sources, tool)
            before = (
                f"Predict GNU coreutils {spec['version']} behavior for `{' '.join(argv)}`. "
                "The command starts in /world with LANG=C, TZ=UTC and umask 0002. "
                "Every supplied initial file has mode 0664 and each initial directory has mode 0775. "
            )
            after = "\n\n" + context + "\n\nFixture\n" + json.dumps(fixture, indent=2)
            parent = {
                "pair_id": f"{BASE}/{key}", "artifact_role": role, "split": "train", "passed": True,
                "outcome_relation": relation, "language": "c", "track": "operational_observation",
                "task_mode": "neural_interpreter_apply", "oss_repo": REPO, "oss_commit": spec["revision"],
                "oss_license": LICENSE, "provenance": [runtime_source] if version == "current" else [runtime_source, fixture_source],
                "initial_world": initial,
                "fixture": {"input_sha256": sha(canonical(fixture).encode()), "test_case": command,
                            "public_test": f"{REPO}/blob/{current['revision']}/{TEST}",
                            "public_test_sha256": sha(sources[TEST].encode())},
                "artifact": {"origin": "pinned native GNU coreutils CLI", "binary_sha256": spec["sha256"],
                             "argv": argv},
            }
            members = []
            for view in VIEWS:
                row = with_view(parent, before, after, answer, view)
                row["id"] = row["task_id"] = f"{BASE}/{key}/{role}/{view}"
                members.append(row)
            paired.append(members)
        controls.update(validate_pair(paired, renderer))
        rows.extend(row for member in paired for row in member)
        pairs[key] = relation

    raw = jsonl(rows)
    report = {
        "exports": {"train": sha(raw)}, "rows": len(rows), "pairs": pairs, "upstream_projects": 1,
        "scope": "Native GNU cp and mv behavior on an upstream same-basename regression, including committed partial results.",
        "source_archive_sha256": ARCHIVE_PIN, "tested_runtimes": RUNTIMES, "historic_comparator_agrees": True,
        "initial_sha256": sha(canonical(initial).encode()), "runs_per_command": 2, "controls": controls,
        "cases": {
            name: {"exit": answer["exit"], "changes": sorted(world_delta(initial, answer["world"])),
                   "world_sha256": sha(canonical(answer["world"]).encode()),
                   "complete_sha256": sha(canonical(answer).encode())}
            for name, answer in native["current"].items()
        },
        "max_context_tokens": max(row["context_tokens"] for row in controls.values()),
    }
    path = f"{BASE}/train.jsonl"
    registry = {
        "inventory_entry": {
            "id": BASE, "operator": "semantic_apply", "evidence": "native_reference",
            "path": f"{BASE}/report.json", "rows": [path], "row_sha256": {path: ["exports", "train"]},
            "select": [name for name in report if name != "controls"], "supporting_notices": notices,
        },
        "sources": [{"path": path, "inventory": BASE, "pool": "single_turn_sources"}],
    }
    return raw, report, registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / BASE)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    old_umask = os.umask(0o002)
    try:
        raw, report, registry = export(args.out)
    finally:
        os.umask(old_umask)
    receipt = HERE / "coreutils-observed.json"
    if args.record:
        write(receipt, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    elif report != json.loads(receipt.read_bytes()):
        raise ValueError("partial coreutils Apply differs from the published receipt")
    write(args.out / "train.jsonl", raw)
    for name, value in (("report.json", report), ("registry.json", registry)):
        write(args.out / name, (canonical(value) + "\n").encode())


if __name__ == "__main__":
    main()
