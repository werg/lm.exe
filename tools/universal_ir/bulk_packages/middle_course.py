#!/usr/bin/env python3
"""Pair source encoding and Apply on split-isolated, cross-file OSS workloads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from collect import ROOT, digest, equivalent, key, save
from merge import snapshot
from tinker_multimodal.pseudo_notation import restore_module
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.repo_artifact import checkout

sys.path.insert(0, str(ROOT / "tools/operational_semantics/downstream_rl"))
from alternating import validate_public
from shared_vocabulary import expansion_inputs, fixture_inputs, package_rows, prepare, sha, wire


def replay(item, store, receipt, *, include_reexports=False):
    row, sources, _, entry, public = item
    artifact = receipt["artifact"]["artifact_id"]
    with checkout(store, artifact) as (_, tree):
        modules = {path.relative_to(tree).as_posix().removesuffix(".ir.json"): restore_module(json.loads(path.read_bytes()))
                   for path in tree.rglob("*.ir.json")}
    if set(modules) != set(sources) or len(modules) < 2:
        raise ValueError("published artifact does not contain a whole multi-file source closure")
    cases = [public, *row["verifier"]["private_cases"]]
    inputs = {key(fixture_inputs(case["fixture"])) for case in cases}
    if len(inputs) != len(cases) or len(inputs) < 2:
        raise ValueError("public and private fixtures must exercise distinct inputs")
    results = []
    initialized = set()
    for case in cases:
        fixture = case["fixture"]
        native, _ = execute("native", sources, entry, fixture)
        repeat, _ = execute("native", sources, entry, fixture)
        trace = []
        prediction, _ = execute("pseudo", modules, entry, fixture, trace=trace)
        if not all(equivalent(native, other) for other in (repeat, prediction, case["observable"])):
            raise ValueError("published artifact or fresh native replay disagrees")
        invoked = sorted({module for step in trace for module in step["calledModules"]})
        initialized.update(module for step in trace for module in step["modules"])
        results.append({"input_sha256": key(fixture_inputs(fixture)), "output_sha256": key(native), "invoked_files": invoked})
    invoked = {module for result in results for module in result["invoked_files"]}
    dispatches_to_separate_modules = (
        include_reexports and entry in initialized and entry not in invoked
        and bool(results[0]["invoked_files"]) and len(invoked) >= 2 and invoked <= initialized
    )
    if not dispatches_to_separate_modules and not any(len(result["invoked_files"]) >= 2 for result in results):
        raise ValueError("fixture calls do not traverse implementation files")
    if len({result["output_sha256"] for result in results}) < 2:
        raise ValueError("constant public output would pass the private fixtures")
    record = {"oss_repo": row["oss_repo"], "oss_commit": row["oss_commit"], "split": row["split"],
              "artifact_id": artifact, "modules": sorted(modules), "public": results[0], "private": results[1:]}
    if row["split"] == "dev":
        return record, {}
    if dispatches_to_separate_modules:
        record["entry_dispatch"] = {"entry": entry, "initialized_modules": sorted(initialized),
                                    "invoked_implementations": sorted(invoked)}
    if len(results[0]["invoked_files"]) < 2 and not dispatches_to_separate_modules:
        raise ValueError("the public training call does not cross implementation files")
    views = prepare(item, qualify_hidden=True)
    for view in views:
        if view["artifact_sha256"] != sha(modules):
            raise ValueError("paired target differs from the published artifact")
        view["artifact_id"] = artifact
        view["id"] = view["id"].replace("shared-vocabulary/", "shared-ir-cross-file/", 1)
    return record, dict(zip(("encoder", "executor"), views, strict=True))


def supporting_notices(items, outcomes, pairs):
    notices = {}
    for row, *_ in items:
        if row["id"] not in outcomes or row["split"] != "train":
            continue
        store, _ = pairs[("train", row["id"])]
        folder = store.parent
        records = json.loads((folder / "notices.json").read_bytes())["train"]
        pins = {(pin["repository"], pin["revision"], pin["notice_sha256"])
                for pin in row["provenance"].values()}
        for record in records:
            identity = record["repo"], record["revision"], record["sha256"]
            if identity not in pins:
                continue
            path = folder / record["portable_notice_path"]
            if digest(path.read_bytes()) != record["sha256"]:
                raise ValueError(f"{path}: portable license notice changed")
            notices[identity] = {"repo": record["repo"].removeprefix("https://github.com/"),
                                 "revision": record["revision"], "license": record["license"],
                                 "path": record["upstream_notice_path"], "sha256": record["sha256"],
                                 "runs_copy": str(path.resolve().relative_to(ROOT / "runs"))}
        if not pins <= notices.keys():
            raise ValueError(f"{row['id']}: missing portable notices")
    return [notices[name] for name in sorted(notices)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, default=ROOT / "runs/shared-vocabulary-holdout/cases.private.jsonl")
    parser.add_argument("--minimum-train-modules", type=int, default=2)
    parser.add_argument("--include-reexports", action="store_true")
    args = parser.parse_args()
    pairs = {}
    families = {"train": set(), "dev": set()}
    source_digests = {}
    for folder in args.source:
        report, partitions = snapshot(folder)
        ancestry = json.loads((folder / "snapshots.json").read_bytes())["repository_families"]
        for split, rows in partitions.items():
            path = folder / f"{split}.jsonl"
            fingerprint = digest(path.read_bytes())
            if fingerprint != report["exports"][path.name]:
                raise ValueError(f"{path}: frozen export changed")
            source_digests[str(path.resolve().relative_to(ROOT))] = fingerprint
            for row in rows:
                receipt = report["qualified"][row["id"]]
                if receipt["row_sha256"] != key(row):
                    raise ValueError(f"{row['id']}: frozen row changed")
                for pin in row["provenance"].values():
                    repo = pin["repository"].lower().removesuffix(".git")
                    family = ancestry[repo]
                    if "unresolved" in family:
                        raise ValueError(f"{repo}: unresolved GitHub lineage")
                    families[split].add(family["family"])
                minimum = args.minimum_train_modules if split == "train" else 2
                if receipt["band"] != "multimodule" or len(receipt["modules"]) < minimum:
                    continue
                work_key = split, row["id"]
                if work_key in pairs:
                    raise ValueError(f"{row['id']}: repeated package")
                pairs[work_key] = folder / f"{split}-artifacts", receipt
    if families["train"] & families["dev"]:
        raise ValueError("a runtime dependency or fork family crosses train and development")
    expansion_inputs([folder / "train.jsonl" for folder in args.source], args.holdout)
    items = [item for folder in args.source for split in families
             for item in package_rows([folder / f"{split}.jsonl"]) if (split, item[0]["id"]) in pairs]

    def attempt(item):
        row = item[0]
        try:
            result = replay(item, *pairs[(row["split"], row["id"])], include_reexports=args.include_reexports)
            return row["id"], result, None
        except (ValueError, KeyError, TypeError, RuntimeError, OSError, subprocess.SubprocessError) as error:
            return row["id"], None, str(error)[:350]

    args.out.mkdir(parents=True, exist_ok=True)
    outcomes, omitted = {}, {}
    actions = {"encoder": [], "executor": []}
    with ThreadPoolExecutor(max_workers=4) as executor:
        for ident, result, error in executor.map(attempt, items):
            if error is not None:
                omitted[ident] = error
                continue
            record, views = result
            outcomes[ident] = record
            for role, view in views.items():
                actions[role].append(view)
    held = sum(r["split"] == "dev" for r in outcomes.values())
    if not actions["encoder"] or not held:
        raise ValueError(f"need both paired training and independent held workloads: {omitted}")
    if validate_public(actions["encoder"], "encoder") != validate_public(actions["executor"], "executor"):
        raise ValueError("the exported encoder and Apply rows describe different observations")
    artifacts = {}
    for role, rows in actions.items():
        raw = "".join(wire(row) + "\n" for row in rows)
        save(args.out / f"{role}.jsonl", raw)
        artifacts[role] = digest(raw.encode())
    report = {"exports": artifacts, "sources": source_digests, "train_pairs": len(actions["encoder"]),
              "dev_packages": held, "private_worlds": sum(len(r["private"]) for r in outcomes.values()),
              "packages": outcomes, "omitted": omitted, "supporting_notices": supporting_notices(items, outcomes, pairs)}
    save(args.out / "report.json", json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("exports", "train_pairs", "dev_packages", "private_worlds", "omitted")}))


if __name__ == "__main__":
    main()
