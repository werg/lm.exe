"""Publish full, unmodified addDays dependency closures from two real releases."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

from alternating import row_lineages, validate_public
from multifile_pairs import encoded
from shared_vocabulary import HERE, ROOT, file_sha, frozen_write, prepare, read_rows, sha, wire
from tinker_multimodal.downstream_package import verify_downstream
from tinker_multimodal.pseudo_package import execute

CACHE = ROOT / "runs/large-ir-train"
OUT = ROOT / "runs/shared-vocabulary-date-release"
REPO = "https://github.com/date-fns/date-fns"
PINS = (
    ("1.30.1", "67a0329d663f82393261f38c4c47ad65c038bd35", "add_days/index.js"),
    ("2.29.3", "867360540c66f8fcf004f8aebc8522f7561f0bf2", "addDays/index.js"),
)
DOCS = (
    ("1.30.1", "upstream/src/add_days/test.js", "88812516ba9fda9c6a6dddce7c6490e37e19f90a3b7b636c4f4ded650fa2c62d"),
    ("2.29.3", f"date-fns-{PINS[1][1]}/docs/upgradeGuide.md", "c6f428d75f954207a3c1b094e39bf9d3abaa8e1e3889bf8985f0e228fa3cddb1"),
    ("2.29.3", f"date-fns-{PINS[1][1]}/src/addDays/index.ts", "253679e65deae6657133a52cc3f446f6e1a7d4de573f39c4699b2ab2d37f1193"),
)
ROOT_EPOCH = 1409529600000  # 1 September 2014, the date used in the authored addDays test.


def release(version, revision, entry, parent):
    directory = CACHE / f"date-fns-{version}"
    info = json.loads((directory / "receipt.json").read_bytes())
    package = json.loads((directory / "closure.json").read_bytes())
    if info["version"] != version or package["version"] != version or package["package"] != "date-fns":
        raise ValueError(f"date-fns {version}: mismatched package metadata")
    archive_path = CACHE / "downloads" / hashlib.sha256(info["dist"]["tarball"].encode()).hexdigest()
    archive_digest = "sha512-" + base64.b64encode(hashlib.sha512(archive_path.read_bytes()).digest()).decode()
    if archive_digest != info["dist"]["integrity"]:
        raise ValueError(f"date-fns {version}: release archive integrity changed")
    paths, pending = set(), [entry]
    while pending:
        path = pending.pop()
        if path not in paths:
            paths.add(path)
            pending.extend(package["edges"][path])
    with tarfile.open(archive_path, "r:gz") as archive:
        sources = {path: archive.extractfile(f"package/{path}").read().decode() for path in sorted(paths)}
        license_raw = archive.extractfile("package/LICENSE.md").read()
    if len(sources) < 2 or any(text != package["sources"][path] for path, text in sources.items()):
        raise ValueError(f"date-fns {version}: incomplete transitive published closure")
    if version == PINS[0][0]:
        checkout = directory / "upstream"
        head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
        if head != revision or any((checkout / "src" / path).read_text() != text for path, text in sources.items()):
            raise ValueError("first release bytes differ from the pinned upstream tag")
    elif parent["oss_commit"] != revision or any(
        parent["verifier"]["workspace_files"][path] != text for path, text in sources.items()
    ):
        raise ValueError("second release bytes differ from the verified full-package source")
    provenance = {"repository": REPO, "revision": revision, "license": "MIT", "version": version,
                  "registry_integrity": archive_digest, "registry_tarball": info["dist"]["tarball"]}
    return sources, license_raw, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    base = out.relative_to(ROOT / "runs").as_posix()
    out.mkdir(parents=True, exist_ok=True)
    held = ROOT / "runs/shared-vocabulary-holdout/cases.private.jsonl"
    expected_held = json.loads((HERE / "held-projects-observed.json").read_bytes())["held_manifest_sha256"]
    if file_sha(held) != expected_held or "date-fns/date-fns" in set().union(*(row_lineages(r) for r in read_rows(held))):
        raise ValueError("date-fns conflicts with the frozen held set")
    parent_path = CACHE / "release-typed/train.jsonl"
    parent_report = json.loads((parent_path.parent / "report.json").read_bytes())
    if file_sha(parent_path) != parent_report["exports"]["train"]:
        raise ValueError("verified full-package release changed")
    parent, = [r for r in read_rows(parent_path) if r["oss_repo"] == REPO]
    for version, path, digest in DOCS:
        if file_sha(CACHE / f"date-fns-{version}" / path) != digest:
            raise ValueError("authored date example or release rules changed")
    # Combine the authored calendar input with the two versions' documented amount conversions.
    calls = [{"method": None, "args": [{"$dateUtc": ROOT_EPOCH}, amount], "returnType": "date"}
             for amount in (True, None, -0.5, 10)]
    fixture = {"id": "addDays-amount-coercion", "env": {"TZ": "UTC"}, "calls": calls}
    expected = ((1409616000000, ROOT_EPOCH, 1409443200000, 1410393600000),
                (None, None, ROOT_EPOCH, 1410393600000))
    results, notices, checked = {"encoder": [], "executor": []}, [], {}
    inventory = "shared-vocabulary-date-fns-release-contrast"
    for (version, revision, entry), want in zip(PINS, expected, strict=True):
        sources, license_raw, provenance = release(version, revision, entry, parent)
        native, _ = execute("native", sources, entry, fixture)
        if native["calls"] != [{"return": {"$dateUtc": value}} for value in want]:
            raise ValueError(f"date-fns {version}: native amount rules changed")
        row = {"id": f"date-fns-addDays-{version}", "oss_repo": REPO, "oss_commit": revision,
               "oss_license": "MIT", "provenance": {"date-fns": provenance}, "split": "train", "language": "javascript"}
        enc, app = prepare((row, sources, sources, entry, {"fixture": fixture, "observable": native}),
                           compiled=encoded(sources))
        results["encoder"].append(enc)
        results["executor"].append(app)
        checked[version] = {"revision": revision, "modules": len(sources), "entry": entry,
                            "artifact_sha256": enc["artifact_sha256"], "output_sha256": enc["native_output_sha256"]}
        notice_sha = hashlib.sha256(license_raw).hexdigest()
        path = out / "notices" / notice_sha
        path.parent.mkdir(exist_ok=True)
        frozen_write(path, license_raw)
        notices.append({"repo": REPO, "revision": revision, "license": "MIT", "path": "LICENSE.md",
                        "runs_copy": path.relative_to(ROOT / "runs").as_posix(), "sha256": notice_sha})
    if validate_public(results["encoder"], "encoder") != validate_public(results["executor"], "executor"):
        raise ValueError("paired date-fns artifact identity changed")
    for row, opposite in (results["executor"], results["executor"][::-1]):
        if verify_downstream(row, opposite["messages"][-1]["content"])["passed"]:
            raise ValueError("other release's date observation passed")
    exports = {}
    for role, records in results.items():
        path = out / f"{role}.jsonl"
        frozen_write(path, "".join(wire(row) + "\n" for row in records).encode())
        exports[role] = file_sha(path)
    report = {"exports": exports, "rows": {role: len(rows) for role, rows in results.items()},
              "primary_source": REPO, "versions": checked, "changed_native_calls": 3, "preserved_native_calls": 1,
              "input_sha256": sha(fixture), "wrong_release_rejected_both_directions": True,
              "held_manifest_sha256": expected_held}
    frozen_write(out / "report.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    paths = {f"{base}/{role}.jsonl": ["exports", role] for role in exports}
    registry = {
        "inventory_entry": {"id": inventory, "operator": "pseudo", "evidence": "native_reference",
                            "path": f"{base}/report.json", "rows": list(paths), "select": list(report),
                            "row_sha256": paths, "supporting_notices": notices},
        "sources": [{"path": path, "inventory": inventory, "pool": "likelihood_rl_sources", "privileged_trace": True}
                    for path in paths],
    }
    frozen_write(out / "registry.json", (json.dumps(registry, indent=2, sort_keys=True) + "\n").encode())
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
