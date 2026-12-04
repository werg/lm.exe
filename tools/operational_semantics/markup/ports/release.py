"""Fingerprint native Markdown case, task and grader artifacts into an immutable local release."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import shutil
import tempfile

from verify_pairs import DEPS, PINS, ROOT, REPOS, SOURCES, commands, git, sha, wire


def release(root, target):
    if target.exists():
        raise ValueError(f"release already exists: {target}")
    cases = [json.loads(line) for line in (root / "observations.jsonl").read_text().splitlines()]
    summary = json.loads((root / "report.json").read_text())
    grading = json.loads((root / "grader.json").read_text())
    if summary["fixture_rows"] != len(cases):
        raise ValueError("case receipt is incomplete")
    revisions, fixture_ids = {}, {}
    for split in ("train", "dev"):
        tasks = [json.loads(line) for line in (root / (split + ".jsonl")).read_text().splitlines()]
        fixture_ids[split] = set()
        for row in tasks:
            name = row["id"].split("/")[-1]
            proof = grading["audit"][name]
            if (row["split"] != split or not proof["positive"]["private_passed"] or
                    not proof["negative"]["public_passed"] or proof["negative"]["private_passed"]):
                raise ValueError("unverified task or split mismatch")
            sets = ("public_cases", "private_cases") if split == "train" else ("private_cases",)
            for key in sets:
                fixture_ids[split].update(case["lineage"]["input_id"] for case in row["verifier"][key])
        if len(tasks) != grading["task_counts"][split]:
            raise ValueError("task receipt is incomplete")
        revisions[split] = {row["oss_repo"] for row in tasks}
    if revisions["train"] & revisions["dev"] or fixture_ids["train"] & fixture_ids["dev"]:
        raise ValueError("source repository or private fixture appears in both task splits")
    pairs, exact = {}, {}
    observations = set()
    exclusions = Counter()
    for row in cases:
        admitted = []
        for name, result in row["checks"].items():
            if "observed" in result:
                admitted.append(name)
            else:
                exclusions[name + ": " + result["error"].splitlines()[0][:130]] += 1
        for a, b in combinations(sorted(admitted), 2):
            if row["repo"] in {PINS[a][0], PINS[b][0]}:
                continue
            pair = a + " / " + b
            pairs.setdefault(pair, set()).add(row["input_id"])
            observations.add(sha(wire(row["upstream_dom"]).encode()))
            if row["checks"][a]["observed"] == row["checks"][b]["observed"]:
                exact.setdefault(pair, set()).add(row["input_id"])
    names = [name + "-NOTICE.txt" for name in PINS]
    names += ["observations.jsonl", "report.json", "train.jsonl", "dev.jsonl", "grader.json"]
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staging = Path(temp) / "release"
        staging.mkdir()
        for name in names:
            shutil.copyfile(root / name, staging / name)
        for repo, (pin, path, _) in SOURCES.items():
            dest = staging / ("fixtures-" + repo.replace("/", "_") + "-NOTICE.txt")
            dest.write_bytes(git(DEPS / repo.split("/")[-1], "show", f"{pin}:{path}"))
        artifacts = ("cmark-build/src/cmark", "pulldown-release/target/release/pulldown-cmark",
                     "markdown-it/dist/browser/markdown-it.esm.min.mjs", "marked-native.mjs")
        manifest = {"schema": "markdown-native-ports/v1", "fixture_pins": SOURCES, "implementation_pins": PINS,
                    "implementation_projects": len(REPOS), "source_languages": sorted({PINS[name][3] for name in REPOS}),
                    "fixture_record_count": len(cases), "distinct_document_count": summary["unique_inputs"],
                    "fixture_project_counts": summary["fixture_projects"], "native_agreement_counts": summary["native_matches"],
                    "distinct_independent_pair_documents": {name: len(items) for name, items in pairs.items()},
                    "distinct_independent_pair_byte_documents": {name: len(items) for name, items in exact.items()},
                    "independent_pair_distinct_documents": len(set().union(*pairs.values())),
                    "independent_pair_distinct_doms": len(observations), "runtime_exclusions": dict(exclusions),
                    "task_counts": grading["task_counts"], "distinct_training_or_private_dev_inputs": {s: len(r) for s, r in fixture_ids.items()},
                    "source_repositories_by_split": {s: sorted(r) for s, r in revisions.items()},
                    "commands": commands(), "native_artifacts": {path: sha((DEPS / path).read_bytes()) for path in artifacts},
                    "release_sha256": {file.name: sha(file.read_bytes()) for file in sorted(staging.iterdir())}}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        staging.replace(target)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/markup-ports")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/markup-ports-release-1")
    args = parser.parse_args()
    summary = release(args.source, args.out)
    print(summary["task_counts"], summary["distinct_document_count"], summary["distinct_independent_pair_documents"])


if __name__ == "__main__":
    main()
