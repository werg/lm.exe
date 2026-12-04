#!/usr/bin/env python3
"""Qualify pinned runnable package closures through native and shared-IR replay."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "training")]

from package_routes import package
from receipts import REPO_PROTOCOL, key, protocol, read, validate_handles, write
from build import lines, save
from wave51 import git_blob
from packages import PINS, WORKLOADS

MAX_SOURCE_BYTES = 65536
MAX_FIXTURE_BYTES = 32768
MAX_CALLS = 24


def sha(data):
    return hashlib.sha256(data).hexdigest()


def node(script, value):
    return json.loads(subprocess.check_output(
        ["node", str(HERE / script)], input=json.dumps(value).encode(), timeout=120
    ))


def closure(cache, dependencies):
    sources, notices, provenance = {}, {}, {}
    for name in dependencies:
        repository, revision, license_id, notice, files = PINS[name]
        url = f"https://github.com/{repository}.git"

        def blob(path):
            return git_blob(cache / name, url, revision, path)

        notice_raw = blob(notice)
        metadata = json.loads(blob("package.json"))
        if metadata["name"] != name:
            raise ValueError(f"{name}: mismatched package metadata")
        licenses = metadata.get("license")
        if isinstance(licenses, dict):
            licenses = licenses["type"]
        elif not licenses:
            licenses = next((notice["type"] for notice in metadata.get("licenses", []) if notice["type"] == license_id), None)
        if licenses != license_id:
            raise ValueError(f"{name}: mismatched package license {licenses}")
        stored = {}
        for file, upstream_path in files.items():
            if file != upstream_path and not (
                file == "index.js" and metadata.get("main", "").removeprefix("./").removesuffix(".js")
                == upstream_path.removesuffix(".js")
            ):
                raise ValueError(f"{name}: unsupported CommonJS main alias")
            raw = blob(upstream_path)
            sources[f"{name}/{file}"] = raw.decode()
            stored[file] = {"upstream_path": upstream_path, "sha256": sha(raw)}
        notices[f"{name}/LICENSE"] = notice_raw.decode()
        provenance[name] = {"repository": url, "revision": revision, "license": license_id,
                            "version": metadata["version"], "license_path": notice,
                            "notice_sha256": sha(notice_raw), "files": stored}
    return sources, notices, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/universal-ir-package-expansion")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/universal-ir-package-expansion-cache")
    args = parser.parse_args()
    fingerprints = protocol((*REPO_PROTOCOL, *(
        str((HERE / file).relative_to(ROOT)) for file in ("build_course.py", "packages.py", "compile.mjs", "audit.mjs")
    ), "tools/lm_pseudo/worker.mjs", "tools/lm_pseudo/core.mjs", "tools/lm_pseudo/isolated.mjs",
        "tools/universal_ir/package_routes.py"), (("node", "--version"), ("bwrap", "--version")))
    rows, reference, qualified, failures = {"train": [], "dev": []}, [], {}, {}
    repositories = {"train": set(), "dev": set()}
    for name, (split, entry, dependencies, fixtures) in WORKLOADS.items():
        repositories[split].update(PINS[dep][0].lower() for dep in dependencies)
    if repositories["train"] & repositories["dev"]:
        raise ValueError("Train and development package closures are not project-disjoint")
    prior = json.loads((ROOT / "tools/lm_pseudo/provenance.json").read_text())
    known = {value["repository"].lower().split("github.com/")[-1].removesuffix(".git") for value in prior.values()}
    if known & repositories["dev"]:
        raise ValueError("Development packages overlap an existing package lineage")
    for name, (split, entry, dependencies, fixtures) in WORKLOADS.items():
        try:
            checksizes = [len(json.dumps(case).encode()) for case in fixtures]
            if max(checksizes) > MAX_FIXTURE_BYTES or any(len(case["calls"]) > MAX_CALLS for case in fixtures):
                raise ValueError("Scenario exceeds the input cap")
            sources, notices, provenance = closure(args.cache, dependencies)
            source_bytes = sum(len(source.encode()) for source in sources.values())
            if source_bytes > MAX_SOURCE_BYTES:
                raise ValueError("Source closure exceeds the input cap")
            modules = node("compile.mjs", sources)
            value = {"id": "expansion-" + name, "entry": entry, "split": split, "sources": sources,
                     "modules": modules, "notices": notices, "provenance": provenance, "cases": fixtures}
            receipt = args.out / "receipts" / f"{name}.json"
            identity = key([fingerprints, value])
            result = read(receipt, identity, lambda record: validate_handles(args.out / "artifacts", [record[1]]))
            if result is None:
                audit = node("audit.mjs", value)
                if audit["controls"].get("wrong_receiver_rejected") is False:
                    raise ValueError("Stateful fixture could not discriminate distinct receivers")
                row, handle, replay = package(value, args.out / "artifacts")
                result = [row, handle, replay, audit]
                write(receipt, identity, result)
            row, handle, replay, audit = result
            rows[split].append(row)
            if split == "train":
                reference.append({**replay, "provenance": provenance})
            qualified[name] = {"split": split, "task_id": row["id"], "artifact": handle,
                               "sources": provenance, "source_bytes": source_bytes,
                               "max_fixture_bytes": max(checksizes),
                               "max_calls": max(len(case["calls"]) for case in fixtures), **audit}
            print(f"{split} {name} verified: {len(fixtures)} cases", flush=True)
        except (ValueError, TypeError, KeyError, RuntimeError, OSError, subprocess.SubprocessError) as err:
            failures[name] = str(err)[:900]
            print(f"{name}: {failures[name]}", flush=True)
    releases = {}
    for split, data in (*rows.items(), ("reference-train", reference)):
        filename = f"{split}.jsonl"
        payload = lines(data)
        save(args.out / filename, payload)
        releases[filename] = {"rows": len(data), "sha256": sha(payload.encode())}
    save(args.out / "report.json", json.dumps({
        "qualified": qualified, "rows": {split: len(data) for split, data in rows.items()},
        "failures": failures, "exports": releases, "disjoint_lineages": {split: sorted(names) for split, names in repositories.items()},
        "limits": {"source_bytes": MAX_SOURCE_BYTES, "fixture_bytes": MAX_FIXTURE_BYTES, "calls": MAX_CALLS},
        "protocol": fingerprints,
    }, indent=2))
    return int(bool(failures) or not all(rows.values()))


if __name__ == "__main__":
    raise SystemExit(main())
