#!/usr/bin/env python3
"""Merge completed bulk snapshots without counting packages or imports twice."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
import re
from types import SimpleNamespace

from collect import export, key
from receipts import validate_handles
from registry import cached, digest


def snapshot(folder):
    for _ in range(3):
        evidence = (folder / "report.json").read_bytes()
        rows = {split: [json.loads(line) for line in (folder / f"{split}.jsonl").read_text().splitlines()]
                for split in ("train", "dev")}
        if evidence != (folder / "report.json").read_bytes():
            continue
        report = json.loads(evidence)
        ids = {row["id"] for entries in rows.values() for row in entries}
        if report["qualified"].keys() == ids and all(report["rows"][split] == len(data) for split, data in rows.items()):
            return report, rows
    raise ValueError(f"{folder} has no consistent snapshot; retry after the current checkpoint write")


class RepositoryMetadata(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        if tag != "meta":
            return
        attrs = dict(attrs)
        prefix = "octolytics-dimension-repository_"
        name = attrs.get("name", "")
        if name.startswith(prefix) and "content" in attrs:
            self.fields[name.removeprefix(prefix)] = attrs["content"]


def html_family(cache, slug):
    raw = cached(cache, f"https://github.com/{slug}", max_bytes=2 * 1024 * 1024)
    parser = RepositoryMetadata()
    parser.feed(raw.decode("utf8"))
    project = parser.fields.get("nwo", "")
    family = parser.fields.get("network_root_nwo", "")
    fork = parser.fields.get("is_fork")
    if (not all(re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", candidate)
                for candidate in (project, family))
            or fork not in ("true", "false") or (project.lower() == family.lower()) != (fork == "false")):
        raise ValueError("repository page lacks a consistent network root")
    return {"family": "https://github.com/" + family.lower(), "metadata_sha256": digest(raw),
            "metadata_source": "github-repository-page", "canonical_repository": project.lower()}


def family_pins(snapshots, cache):
    all_repos = {pin["repository"].lower().removesuffix(".git")
                 for _, partitions in snapshots.values() for rows in partitions.values() for row in rows
                 for pin in row["provenance"].values()}

    def upstream(repo):
        slug = repo.removeprefix("https://github.com/")
        try:
            raw = cached(cache, f"https://api.github.com/repos/{slug}", max_bytes=1024 * 1024)
            response = json.loads(raw)
            family = (response.get("source") or response).get("full_name")
            if not isinstance(family, str) or "/" not in family:
                raise ValueError("repository response does not name its fork family")
            return repo, {"family": "https://github.com/" + family.lower(), "metadata_sha256": digest(raw)}
        except (OSError, ValueError) as err:
            try:
                return repo, html_family(cache, slug)
            except (OSError, ValueError) as page_error:
                return repo, {"family": repo, "unresolved": f"{err}; {page_error}"[:220]}

    with ThreadPoolExecutor(max_workers=4) as executor:
        return dict(executor.map(upstream, sorted(all_repos)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/ir-bulk-packages"))
    parser.add_argument("--snapshot", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--exclude-snapshot", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.out = args.out or args.root / "merged"
    picked, failures, screening = {}, {}, {}
    manifests = {}
    frozen_splits = {}
    snapshots = {folder: snapshot(folder) for folder in args.snapshot}
    exclusions = {folder: snapshot(folder) for folder in args.exclude_snapshot}
    ancestry = family_pins({**snapshots, **exclusions}, args.root / "downloads")
    families = {repo: info["family"] for repo, info in ancestry.items()}
    excluded_families = {
        families[pin["repository"].lower().removesuffix(".git")]
        for _, entries in exclusions.values() for rows in entries.values() for row in rows
        for pin in row["provenance"].values()
    }
    for folder, (report, rows) in snapshots.items():
        manifests[str(folder)] = {
            "rows": report["rows"],
            "qualified_upstream_assertions": report["qualified_upstream_assertions"],
        }
        screening.update({str(folder) + "/" + key: value for key, value in report["static_screen"].items()})
        failures.update({str(folder) + "/" + key: value for key, value in report["rejections"].items()})
        for split in ("train", "dev"):
            for row in rows[split]:
                previous = report["qualified"][row["id"]]
                if (row["split"] != split or previous["oss_repo"] != row["oss_repo"]
                        or previous["oss_commit"] != row["oss_commit"]
                        or previous.get("row_sha256", key(row)) != key(row)):
                    raise ValueError(f"{row['id']} differs from its frozen snapshot certificate")
                validate_handles(args.root / "artifacts", [previous["artifact"]])
                candidate = {**previous, "row": row}
                project = families[row["oss_repo"].lower().removesuffix(".git")]
                repos = {families[pin["repository"].lower().removesuffix(".git")] for pin in row["provenance"].values()}
                if repos & excluded_families:
                    failures[f"{folder}/{row['id']}"] = "dependency closure shares a frozen external project family"
                    continue
                locked = {frozen_splits[repo] for repo in repos if repo in frozen_splits}
                if len(locked) > 1:
                    failures[f"{folder}/{row['id']}"] = "dependency closure crosses a frozen split"
                    continue
                chosen_split = next(iter(locked)) if locked else split
                old = picked.get(project)
                if old is None or (
                    candidate["band"] == "multimodule", candidate["cases"]
                ) > (old["band"] == "multimodule", old["cases"]):
                    picked[project] = candidate
                    frozen_splits.update({repo: chosen_split for repo in repos})
    export(SimpleNamespace(out=args.out), picked, failures, screening, set(),
           frozen_splits=frozen_splits, families=families)
    (args.out / "snapshots.json").write_text(json.dumps({
        "snapshots": manifests, "repository_families": ancestry,
        "external_exclusion_manifests": [str(path) for path in args.exclude_snapshot],
        "distinct_repository_families": len(picked),
        "nested_forks": {repo: info["family"] for repo, info in ancestry.items() if repo != info["family"]},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
