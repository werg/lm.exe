"""Re-observe actual native dependency calls from verified training consumers."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from collect import HERE, REPO_PROTOCOL, digest, equivalent, export, key, node, protocol, qualify, save
from consumers import BASE, DISTRO
from merge import snapshot
from tinker_multimodal.pseudo_package import execute


def capture(row, dependency, allowed_cases):
    verifier = row["verifier"]
    root = row["id"].removeprefix("bulk-package/")
    sources = {f: verifier["workspace_files"][f] for f in row["source_files"]}
    signatures = set()
    observed = []
    for case in allowed_cases:
        traces = []
        native, _ = execute("native", sources, row["source_entry"], case["fixture"],
                            dependency_probe=(dependency, traces))
        if not equivalent(native, case["observable"]):
            raise ValueError(f"{row['id']}: instrumentation changed the consumer's native result")
        confirm = []
        repeated, _ = execute("native", sources, row["source_entry"], case["fixture"],
                              dependency_probe=(dependency, confirm))
        if not equivalent(repeated, native) or not equivalent(traces, confirm):
            raise ValueError(f"{row['id']}: nondeterministic instrumented dependency calls")
        for record in traces:
            caller = record["consumerModule"]
            if not caller.startswith(root + "/") or caller not in sources:
                continue
            args = record["args"]
            signature = key(args)
            if signature in signatures:
                continue
            signatures.add(signature)
            original = case["upstream_fixture"]
            pin = row["provenance"][root]
            observed.append((
                {"id": signature[:20], "calls": [{"method": None, "args": args}]},
                {**{k: original[k] for k in ("file", "offset", "origin_sha256", "fixture_sha256",
                                            "companion_fixture_sha256", "suite_probe")},
                 "origin": "native-downstream-dependency",
                 "expected": {"equal": record["value"]},
                 "consumer": {**pin, "consumer_module": caller,
                              "consumer_module_sha256": digest(sources[caller].encode()),
                              "input_fixture_id": case["fixture"]["id"]}},
            ))
            if len(observed) >= 24:
                return observed
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BASE / "consumer-expansion-frozen")
    parser.add_argument("--out", type=Path, default=BASE / "consumer-dynamic")
    parser.add_argument("--distribution", type=Path, default=DISTRO / "sources")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "downloads").mkdir(exist_ok=True)
    report, splits = snapshot(args.source)
    # A translated dependency stays in the split of every consumer which supplied its calls.
    train_repos = {pin["repository"] for row in splits["train"] for pin in row["provenance"].values()}
    dev_repos = {pin["repository"] for row in splits["dev"] for pin in row["provenance"].values()}
    if train_repos & dev_repos:
        raise ValueError("Source snapshot leaked a repository lineage across splits")
    results = defaultdict(list)
    parents = defaultdict(set)
    notices = args.out / "train-notices"
    notices.mkdir(exist_ok=True)
    failures = {}
    for row in splits["train"]:
        root = row["id"].removeprefix("bulk-package/")
        for name, pin in sorted(row["provenance"].items()):
            if name == root or name.startswith("consumer:") or "distribution_source" not in pin:
                continue
            cases = [*row["verifier"]["public_cases"], *row["verifier"]["private_cases"]]
            try:
                observations = capture(row, name, cases)
                if observations:
                    notice = row["verifier"]["workspace_files"][root + "/LICENSE"]
                    signature = digest(notice.encode())
                    if signature != row["provenance"][root]["notice_sha256"]:
                        raise ValueError(f"{row['id']}: source consumer notice bytes changed")
                    save(notices / signature, notice)
                    parents[name].add(row["id"])
                    results[name].extend(observations)
            except (OSError, ValueError, RuntimeError) as exc:
                failures[f'{row["id"]}/{name}'] = str(exc)[:350]
    catalog = {p.name: str(p) for p in args.distribution.iterdir() if (p / "package.json").is_file()}
    candidates = node({"mode": "screen", "catalog": catalog, "names": sorted(results.keys())})
    downloads = args.out / "downloads"
    # Preserve the cache from the archive and upstream Git batch without recopying all tarballs.
    for entry in (DISTRO / "downloads").iterdir():
        if entry.is_file() and not (downloads / entry.name).exists():
            (downloads / entry.name).symlink_to(entry.resolve())
    identity = protocol((*REPO_PROTOCOL, str((HERE / "dynamic_consumers.py").relative_to(HERE.parents[2]))),
                        (("node", "--version"), ("bwrap", "--version")))
    args.excluded = dev_repos
    accepted = {}
    for result in candidates:
        name = result["name"]
        cases = results[name]
        if "value" not in result or len(cases) < 2:
            failures[name] = result.get("error", "fewer than two actual native dependency arguments")
            continue
        try:
            verified = qualify(args, result["value"], key([identity, result["value"], cases]),
                               external_fixtures=cases)
            original = verified["row"]
            verified["row"] = {
                **original, "id": f"consumer-dynamic/{name}",
                "parent_task_ids": [original["id"], *sorted(parents[name])],
            }
            accepted[name] = verified
        except (OSError, ValueError, RuntimeError) as exc:
            failures[name] = str(exc)[:350]
    export(args, accepted, failures, {"seed_train_packages": len(splits["train"])}, dev_repos,
           frozen_splits={repo.lower().removesuffix(".git"): "train" for repo in train_repos})
    save(args.out / "seed-evidence.json", json.dumps({
        "source_snapshot": str(args.source), "source_exports": report["exports"],
        "observed_invocations": {name: len(fixtures) for name, fixtures in results.items()},
        "eligible_dependency_count": len(candidates),
    }, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
