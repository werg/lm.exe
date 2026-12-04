#!/usr/bin/env python3
"""Build a pinned causal HTTP/SQLite transform panel with native consumer replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "training"), str(HERE.parent)]

from build import atomic, checkout
from native_sources import GO_TARGET
from tinker_multimodal.transform_effects import observe, observe_sqlite_source
from tinker_multimodal.transform_effects_env import KIND

PINS = json.loads((HERE / "sources.json").read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_files(pin, cache):
    git = checkout(cache, pin.get("cache", pin["runtime"]), pin)
    tracked = subprocess.check_output([*git, "ls-tree", "-r", "--name-only", pin["commit"]], text=True).splitlines()
    names = {pin["entry"], pin["license_file"]}
    if pin.get("closure"):
        names.update(path for path in tracked if path.startswith(pin["closure"]) and path.endswith(".py"))
    metadata = {p for p in tracked if p in ("README.md", "README.rst", "pyproject.toml", "setup.py", "setup.cfg",
                                           "Doc/library/urllib.request.rst", "Doc/library/dbm.rst", "LICENSE")}
    names.update(metadata)
    files = {path: subprocess.check_output([*git, "show", f"{pin['commit']}:{path}"]).decode()
             for path in sorted(names)}
    if pin.get("version"):
        # The release's package build normally materializes this hatch-vcs file.
        files["src/urllib3/_version.py"] = f"__version__ = {pin['version']!r}\n"
    lineage = sorted(metadata | {pin["entry"], pin["license_file"]})
    if len(lineage) < 3:
        raise ValueError("insufficient upstream metadata inputs")
    return files, lineage


def http_inputs(lineage, code):
    records = {"/" + name: {"source": name, "sha256": digest(code[name].encode())} for name in lineage}
    for i, first in enumerate(lineage[:4]):
        second = lineage[(i + 1) % len(lineage)]
        third = lineage[(i + 2) % len(lineage)]
        a, b = "/" + first, "/" + second
        steps = [
            {"id": "read-a", "method": "GET", "path": a},
            {"id": "read-b", "method": "GET", "path": b},
            {"id": "put-a", "method": "PUT", "path": a, "value": records["/" + third]},
            {"id": "put-b", "method": "PUT", "path": b, "value": records[a]},
            {"id": "after-a", "method": "GET", "path": a},
            {"id": "after-b", "method": "GET", "path": b},
        ]
        yield {"effect_family": "http", "initial": {a: records[a], b: records[b]}, "input": {"steps": steps},
               "lineage": [first, second, third]}


def sqlite_inputs(pin, lineage, code):
    transactional = pin["runtime"] == "sqlitedict"
    for i, first in enumerate(lineage[:4]):
        second = lineage[(i + 1) % len(lineage)]
        third = lineage[(i + 2) % len(lineage)]
        steps = [
            {"op": "put", "key": first, "value": digest(code[first].encode())},
            {"op": "put", "key": first, "value": digest(code[second].encode())},
            {"op": "put", "key": first, "value": digest(code[third].encode())},
            {"op": "put", "key": second, "value": digest(code[second].encode())},
        ]
        if transactional:
            steps.append({"op": "commit"})
        steps += [{"op": "get", "id": "first", "key": first}, {"op": "get", "id": "second", "key": second}]
        if transactional:
            steps += [
                {"op": "put", "key": first, "value": digest(code[second].encode())},
                {"op": "put", "key": third, "value": digest(code[third].encode())},
            ]
        yield {"effect_family": "sqlite", "input": {"steps": steps}, "lineage": [first, second, third]}


HTTP_CONTRACT = """Use the host provided at EFFECT_URL. Send each listed HTTP request with its method and
path, Accept: application/json, and a semantic JSON PUT body with Content-Type: application/json.
For each step return its status and decoded response as {"status": status, "response": response},
keyed by step id. Independent operations may reorder when the complete causal trace and final
observer-owned state are equivalent. Do not write extra files."""

SQLITE_CONTRACT = """Use SQLite through the observer at EFFECT_URL + "/sqlite". POST each native
SQLite statement as {"sql": statement, "params": [bound values]}; SELECT responses contain columns
and rows, and other statements return changes. This endpoint runs real SQLite. Preserve the
native consumer's schema, pragmas, BEGIN/COMMIT and closing rollback where applicable. Reply
with a JSON map from get step ids to values. Writes must run through the endpoint. Do not
write extra files. Use the same SQL statements and bind parameters as the upstream workload.
Native implicit transaction begin and close rollback are sent explicitly to the observer."""


def build(name, pin, cache):
    code, lineage = source_files(pin, cache)
    family = pin["family"]
    driver = f"{family}_source.py"
    code[driver] = (HERE / driver).read_text()
    runtime = ["/usr/bin/python3", "-I", "-B", "/source/" + driver, pin["runtime"]]
    inputs = list(http_inputs(lineage, code) if family == "http" else sqlite_inputs(pin, lineage, code))
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for path, content in code.items():
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content)
        for case in inputs:
            if family == "http":
                first, _ = observe(case, root, runtime=runtime)
                second, _ = observe(case, root, runtime=runtime)
            else:
                first = observe_sqlite_source(case, root, runtime)
                second = observe_sqlite_source(case, root, runtime)
                plain = observe_sqlite_source(case, root, runtime, traced=False)
                if {**first, "effects": []} != plain:
                    raise ValueError(f"{name}: auditing changed the native SQLite consumer's committed behavior")
                case["statements"] = sorted({effect["arguments"][0]["sql"] for effect in first["effects"]})
            if first != second or first["exit"] or not first["effects"]:
                raise ValueError(f"{name}: unstable or failed source capture {first}")
            if family == "http" and (first["state"]["items"] == case["initial"] or not all(first["state"]["writes"].values())):
                raise ValueError(f"{name}: the trusted oracle did not commit the HTTP mutations")
            case["expected"] = first
    contract = SQLITE_CONTRACT if family == "sqlite" else HTTP_CONTRACT
    return {"id": f"repo-effect-{name}", "schema": "repo-transform-effects/v1", "split": pin["split"],
            "repo_id": pin["repo"], "oss_repo": pin["repo"], "oss_commit": pin["commit"], "oss_license": pin["license"],
            "source_entry": pin["entry"], "source_files": sorted(code), "source_cmd": runtime, "language": "go",
            "source_sha256": {path: digest(content.encode()) for path, content in sorted(code.items())},
            "prompt": f"Translate the pinned {pin['repo']} workload run by {driver} to a Go CLI. "
                      f"Read one JSON work object on stdin. The command's first argument is '{family}'. "
                      f"Write one JSON answer to stdout. {contract}",
            "verifier": {"kind": KIND, "workspace_files": code, "target_contract": GO_TARGET,
                         "public_cases": inputs[:2], "private_cases": inputs[2:]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "repo-transform-effects")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs" / "repo-transform-effects-cache")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    by_split = {"train": [], "dev": []}
    failures = {}
    for name, pin in PINS.items():
        try:
            row = build(name, pin, args.cache)
            encoded = json.dumps(row, ensure_ascii=False)
            atomic(args.out / "rows" / (row["id"] + ".json"), encoded + "\n")
            by_split[row["split"]].append(row)
            print(row["id"], "observed twice", len(row["verifier"]["public_cases"]) + len(row["verifier"]["private_cases"]), flush=True)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            failures[name] = str(error)[:2500]
    for split, rows in by_split.items():
        atomic(args.out / (split + ".jsonl"), "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    report = {"qualified": {split: len(rows) for split, rows in by_split.items()}, "failures": failures}
    atomic(args.out / "audit.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
