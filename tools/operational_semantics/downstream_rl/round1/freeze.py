"""Re-freeze the deterministic IR executor panel from project-disjoint native OSS assertions."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import argparse
import gzip
import json
import posixpath
from pathlib import Path
import sys

from tinker_multimodal.downstream_package import verify_downstream
from tinker_multimodal.encoder_downstream import package_inputs
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.pseudo_runner import ROOT, run
from tinker_multimodal.pseudo_text import render
from tinker_multimodal.round1_mastery import digest, wire, size_band

sys.path.insert(0, str(ROOT / "tools/operator_portfolio"))
from ledger import lineages, repo_slug

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def ramda_subtree(modules, entry):
    """Follow all statically named CommonJS imports in the published Ramda subpath."""
    seen = set()

    def visit(path):
        if path in seen:
            return
        seen.add(path)

        def walk(node):
            if isinstance(node, dict):
                if node.get("op") == "call" and node["callee"] == {"op": "get", "name": "require"}:
                    args = node["args"]
                    if (len(args) != 1 or args[0].get("op") != "literal"
                            or not str(args[0]["value"]).startswith(".")):
                        raise ValueError(f"{path}: non-static Ramda require")
                    target = posixpath.normpath(posixpath.join(posixpath.dirname(path), args[0]["value"]))
                    if target not in modules:
                        raise ValueError(f"{path}: unresolved Ramda import {target}")
                    visit(target)
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)
        walk(modules[path])

    visit(entry)
    return seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--ramda", type=Path, default=ROOT / "runs/large-ir-ramda/qualification")
    opts = parser.parse_args()
    opts.out.mkdir(exist_ok=True, parents=True)
    course = read(ROOT / "tools/operator_portfolio/data/manifest.json")
    train = {repo_slug(n["repo"]) for n in course["notices"]}
    projects, cases, skipped = {}, {}, {}
    manifests = {}
    packages = {}
    small = gzip.decompress((HERE / "small-sources.private.jsonl.gz").read_bytes())
    manifests["small"] = digest(small)
    for item in map(json.loads, small.splitlines()):
        if item["split"] != "heldout":
            raise ValueError("unexpected small package split")
        repo = repo_slug(item["oss_repo"])
        roots = {r for r, _, _ in lineages(item)}
        if not roots or repo not in roots or roots & train:
            skipped[item["id"]] = "training lineage overlap or missing pin"
            continue
        key = digest(wire([repo, item["oss_commit"], item["entry"], item["sources"]]).encode())
        if key not in packages:
            modules = {name: run("compile", source=code, compactData=True) for name, code in item["sources"].items()}
            packages[key] = (repo, item["oss_commit"], item["entry"], item["sources"], modules)
        cases[item["id"]] = (key, item["fixture"], item["native"], sorted(roots))
    large = opts.ramda
    manifests["ramda"] = digest((large / "native-fixtures.jsonl").read_bytes())
    report = read(large / "report.json")
    repo = repo_slug(report["source"])
    if repo in train:
        raise ValueError("large package entered training")
    sources, modules = read(large / "native-sources.json"), read(large / "ir.json")
    key = digest(wire([repo, report["revision"], "src/index.js", sources]).encode())
    packages[key] = (repo, report["revision"], "src/index.js", sources, modules)
    methods = set()
    for item in sorted(rows(large / "native-fixtures.jsonl"), key=lambda r: digest(wire(r["fixture"]).encode())):
        method = item["fixture"]["calls"][0]["method"]
        if item["split"] != "dev" or item["provenance"]["revision"] != report["revision"]:
            raise ValueError("unexpected large-package source or partition")
        if method not in methods:
            cases[item["id"]] = (key, item["fixture"], item["observable"], [repo])
            methods.add(method)
            entry = "src/" + method + ".js"
            names = ramda_subtree(modules, entry)
            if 10 <= len(names) < 50:
                sources_sub = {path: sources[path] for path in names}
                modules_sub = {path: modules[path] for path in names}
                subkey = digest(wire([repo, report["revision"], entry, sources_sub]).encode())
                packages[subkey] = (repo, report["revision"], entry, sources_sub, modules_sub)
                call, = item["fixture"]["calls"]
                direct = {"calls": [{**call, "method": None}]}
                cases[item["id"] + "/published-subpath"] = (subkey, direct, item["observable"], [repo])

    def verify(job):
        upstream, (key, fixture, expected, roots) = job
        repo, revision, entry, sources, modules = packages[key]
        entry = fixture.get("entry", entry)
        query = package_inputs(fixture)
        trace = []
        try:
            native, _ = execute("native", sources, entry, query)
            machine, _ = execute("pseudo", modules, entry, query, trace=trace)
            target = {"verifier": {"expected_json": wire(expected)}}
            if not all(verify_downstream(target, wire(v))["passed"] for v in (native, machine)):
                raise ValueError("native, authored reference, or IR disagree")
            initialized = {m for call in trace for m in call["modules"]}
            if not initialized or initialized - modules.keys():
                raise ValueError("IR module load trace is incomplete")
            case_id = digest(wire([key, entry, query]).encode())
            case = {"package": key, "entry": entry, "fixture": query, "native": native,
                    "initialized": len(initialized), "lineages": roots, "upstream_case": upstream}
            return upstream, case_id, case, None
        except (RuntimeError, ValueError, OSError) as exc:
            return upstream, None, None, str(exc)[:300]

    accepted = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for upstream, case_id, case, err in pool.map(verify, cases.items()):
            if err:
                skipped[upstream] = err
            elif case_id not in accepted:
                accepted[case_id] = case
    for key in sorted({c["package"] for c in accepted.values()}):
        repo, revision, _, _, modules = packages[key]
        projects[key] = {"repo": repo, "revision": revision, "files": {p: render(ir) for p, ir in modules.items()}}
    bands = Counter(size_band(c["initialized"]) for c in accepted.values())
    if not {"1", "10-49", "50+"} <= bands.keys():
        raise ValueError("freeze did not qualify single, intermediate and large executable packages")
    raw = wire({"packages": projects, "cases": accepted}).encode()
    receipt = {"panel_sha256": digest(raw), "upstream_manifests": manifests,
               "registered_train_repositories_checked": len(train), "cases": len(accepted),
               "root_projects": len({p["repo"] for p in projects.values()}), "initialized_module_bands": bands,
               "max_initialized_modules": max(c["initialized"] for c in accepted.values()), "excluded": skipped,
               "scope": "Development. Native and VM qualification; one fixture per Ramda export plus qualifying published subpath imports. No neural scores."}
    (opts.out / "panel.private.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    (opts.out / "observed.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "excluded"}), flush=True)


if __name__ == "__main__":
    main()
