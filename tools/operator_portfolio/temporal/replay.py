"""Reproduce the two-release semantic panel and score predictions against its pinned targets."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.pseudo_runner import run
from tinker_multimodal.pseudo_text import parse, render


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, text):
    if path.exists() and path.read_text() != text:
        raise ValueError(f"{path} differs from the frozen panel")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def grade(oracle, responses):
    expected = {item["id"]: item for item in oracle}
    if len(expected) != len(oracle):
        raise ValueError("duplicate expected job")
    received = {}
    for answer in responses:
        job = answer["id"]
        if job not in expected or job in received:
            raise ValueError(f"unknown or duplicate prediction: {job}")
        received[job] = answer["observation"]
    scores = {}
    for job, item in expected.items():
        key = "/".join([item["version"], item["arm"], "changed" if item["changed"] else "stable"])
        counts = scores.setdefault(key, Counter())
        counts["cases"] += 1
        counts["submitted"] += job in received
        counts["correct"] += job in received and wire(received[job]) == wire(item["observation"])
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/release-change-panel")
    parser.add_argument("--grade", type=Path, help="JSONL model outputs with id and complete observation")
    args = parser.parse_args()
    out = args.out
    pins = json.loads((HERE / "pins.json").read_bytes())
    archive = json.loads(gzip.decompress((HERE / "upstream.json.gz").read_bytes()))
    saved, seen, by_version = {}, {}, {}
    for v, pin in pins["releases"].items():
        files = archive[v]
        if {f: sha(text) for f, text in files.items()} != pin["files"]:
            raise ValueError(f"{v}: upstream bytes differ")
        source = files[pins["entry"]]
        text = render(run("compile", source=source))
        ir = parse(text)
        if render(ir) != text:
            raise ValueError("lossy artifact restoration")
        saved[v] = {"direct": source, "pseudo": text}
        assertions = json.loads(subprocess.check_output(
            ["node", str(HERE / "fixtures.mjs")], input=files[pins["test"]].encode()))
        if not assertions:
            raise ValueError(f"{v}: no upstream assertions")
        for a in assertions:
            vector = wire(a["args"])
            origin = seen.setdefault(vector, {})
            if v in origin and origin[v]["expected"] != a["expected"]:
                raise ValueError("conflicting upstream assertions")
            origin[v] = a
        by_version[v] = {"authored_literal_assertions": len(assertions)}

    # Blind inputs and artifact identities are frozen before either execution arm.
    vectors = sorted(seen, key=sha)
    jobs = []
    for version, artifacts in saved.items():
        for arm, text in artifacts.items():
            artifact = sha(text)
            write(out / "artifacts" / artifact, text)
            for vec in vectors:
                job = sha(wire([artifact, json.loads(vec)]))
                jobs.append({"id": job, "arm": arm, "version": version, "artifact_sha256": artifact,
                             "args": json.loads(vec)})
    taskfile = "".join(wire(row) + "\n" for row in jobs)
    write(out / "tasks.jsonl", taskfile)
    observations = {}
    for version, artifacts in saved.items():
        entry = "camelcase/index.js"
        modules = {"native": {entry: artifacts["direct"]}, "pseudo": {entry: parse(artifacts["pseudo"])}}
        by_version[version]["artifacts"] = {key: sha(text) for key, text in artifacts.items()}
        for start in range(0, len(vectors), 12):
            batch = vectors[start:start + 12]
            fixture = {"calls": [{"method": None, "args": json.loads(vec)} for vec in batch]}
            native, _ = execute("native", modules["native"], entry, fixture)
            repeated, _ = execute("native", modules["native"], entry, fixture)
            pivot, _ = execute("pseudo", modules["pseudo"], entry, fixture)
            if wire(native) != wire(repeated) or wire(native) != wire(pivot):
                raise ValueError(f"{version} batch {start}: native repeat or IR differs")
            if native["world"] or native["root_mode"] != 0o700:
                raise ValueError("expected the unmodified private workspace for these pure calls")
            for vec, result in zip(batch, native["calls"], strict=True):
                own = seen[vec].get(version)
                if own and wire(result) != wire({"return": own["expected"]}):
                    raise ValueError(f"{version}, test.js line {own['line']}: native disagrees with author")
                observations[version, vec] = {**native, "calls": [result]}

    old, new = saved
    changes = {vec for vec in vectors if wire(observations[old, vec]) != wire(observations[new, vec])}
    if not changes:
        raise ValueError("wrong release has identical behavior across all inputs")
    oracle, swapped = [], []
    for job in jobs:
        version = job["version"]
        vec = wire(job["args"])
        oracle.append({**job, "changed": vec in changes, "observation": observations[version, vec]})
        swapped.append({"id": job["id"], "observation": observations[new if version == old else old, vec]})
    private = "".join(wire(row) + "\n" for row in oracle)
    write(out / "native.private.jsonl", private)
    report = {"repo": pins["repository"], "releases": by_version, "distinct_inputs": len(vectors),
              "version_sensitive": len(changes), "matched_native_ir": len(vectors) * len(saved),
              "tasks_sha256": sha(taskfile), "oracle_sha256": sha(private),
              "wrong_release": grade(oracle, swapped)}
    write(out / "receipt.json", json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(grade(oracle, records(args.grade)) if args.grade else report, indent=2))


if __name__ == "__main__":
    main()
