"""Freeze and deduplicate consumer cohorts against historical course projects."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

from collect import export, key, validate_handles
from consumers import BASE, DISTRO, historical_lineages
from merge import family_pins, snapshot
from tinker_multimodal.repo_snapshot import load_json


def freeze(source, out, priors, reserved=()):
    report, partitions = snapshot(source)
    old = {path: snapshot(path) for path in priors}
    historical = historical_lineages() | set(reserved)
    historical.update(
        pin["repository"].lower().removesuffix(".git")
        for _, slices in old.values() for rows in slices.values() for row in rows
        for pin in row["provenance"].values()
    )
    prior_stub = {
        "train": [{"provenance": {"archive": {"repository": repo}}} for repo in historical],
        "dev": [],
    }
    ancestry = family_pins({source: (report, partitions), "prior-lineages": ({}, prior_stub)}, BASE / "downloads")
    families = {repo: info["family"] for repo, info in ancestry.items()}
    historical_families = {families.get(repo, repo) for repo in historical}
    accepted = {}
    failures = dict(report["rejections"])
    for rows in partitions.values():
        for row in rows:
            name = row["id"].removeprefix("bulk-package/")
            receipt = report["qualified"][row["id"]]
            validate_handles(source / "artifacts", [receipt["artifact"]])
            if key(row) != receipt["row_sha256"]:
                raise ValueError(f"{row['id']}: snapshot changed")
            repos = {pin["repository"].lower().removesuffix(".git") for pin in row["provenance"].values()}
            if {families[repo] for repo in repos} & historical_families:
                failures[name] = "overlaps a prior root, dependency or consumer project family"
                continue
            # The early streaming checkpoint did not yet summarize origins.
            cases = [*row["verifier"]["public_cases"], *row["verifier"]["private_cases"]]
            for case in cases:
                origin = case["upstream_fixture"]
                if origin["origin"] == "signed-upstream-documentation" and not origin["file"].endswith(".md"):
                    origin["origin"] = "signed-upstream-executable-site"
            accepted[name] = {
                **receipt, "row": row,
                "evidence_origins": dict(Counter(c["upstream_fixture"]["origin"] for c in cases)),
                "execution_calls": sum(len(c["fixture"]["calls"]) for c in cases),
                "stateful_fixtures": sum(len(c["fixture"]["calls"]) > 1 for c in cases),
            }
    out.mkdir(exist_ok=True, parents=True)
    export(SimpleNamespace(out=out), accepted, failures, report["static_screen"], historical_families, families=families)
    frozen = json.loads((out / "report.json").read_text())
    source_store = source / "artifacts"
    for split in ("train", "dev"):
        artifact_store = out / (split + "-artifacts")
        notice_store = out / (split + "-notices")
        artifact_store.mkdir(exist_ok=True)
        notice_store.mkdir(exist_ok=True)
        for text in (out / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(text)
            handle = frozen["qualified"][row["id"]]["artifact"]
            tree = handle["tree_sha256"]
            descriptor = handle["artifact_id"].removeprefix("sha256:")
            blobs = {value for _, _, kind, value in load_json(source_store, tree) if kind == "file"}
            for blob in sorted({tree, descriptor, *blobs}):
                shutil.copyfile(source_store / blob, artifact_store / blob)
            cases = [*row["verifier"]["public_cases"], *row["verifier"]["private_cases"]]
            notices = {
                consumer["notice_sha256"] for c in cases
                if (consumer := c["upstream_fixture"].get("consumer")) is not None
            }
            for notice in notices:
                shutil.copyfile(source / "notices" / notice, notice_store / notice)
            validate_handles(artifact_store, [handle])
    (out / "snapshots.json").write_text(json.dumps({
        "source": str(source), "source_exports": report["exports"],
        "external_exclusion_manifests": [str(path) for path in priors],
        "archived_historical_projects": sorted(historical),
        "repository_families": ancestry,
    }, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=BASE / "consumer-expansion-v2")
    cli.add_argument("--out", type=Path, default=BASE / "consumer-expansion-frozen")
    cli.add_argument("--exclude", type=Path, action="append", default=[BASE / "merged", DISTRO / "merged"])
    cli.add_argument("--reserve", action="append", default=[])
    args = cli.parse_args()
    freeze(args.source, args.out, args.exclude, args.reserve)
