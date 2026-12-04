"""Verify every cross-language library port in the normal repo episode and package the course."""

import base64
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

from ports import row
from suite import (
    ENGINES,
    HERE,
    OUT,
    PINS,
    ROOT,
    blob,
    contract,
    dump,
    files,
    ref,
    save,
    sha,
)

sys.path.insert(0, str(HERE.parent / "shell_teacher"))
from record import episode
from tinker_multimodal import transform_script
from tinker_multimodal.transform_cli import verify_cases

RELEASE = OUT / "release"


def lines(items):
    return b"".join(dump(item) + b"\n" for item in items)


def verify_route(task, target_files):
    with tempfile.TemporaryDirectory() as work, episode(task, Path(work)) as env:
        edits = [
            {"file": "dst://" + path, "content": body}
            for path, body in sorted(target_files.items())
        ]
        result = env.step(json.dumps({"edits": edits}))
        if not result.passed:
            raise ValueError(f"{task['id']}: {result.metrics}")
        return result.metrics["artifact"]


def route(samples, outputs, source, target, split):
    task = row(samples, split, outputs, source, target)
    target_files = dict(files(target))
    target_files["source-notices/LICENSE"] = task["verifier"]["workspace_files"][
        "LICENSE"
    ]
    task.update(
        target_oss_repo=PINS[target]["repo"],
        target_oss_commit=PINS[target]["revision"],
        target_oss_license=PINS[target]["license"],
    )
    ver = task["verifier"]
    cases = ver["public_cases"] + ver["private_cases"]
    evidence = OUT / "route-checks" / source / target / (split + ".json")
    # Include the runner in cache identity so changes to grading require re-execution.
    grader = ROOT / "training/tinker_multimodal"
    runner = {
        p.name: sha(p.read_bytes())
        for p in (
            grader / name
            for name in (
                "transform_cli.py",
                "transform_env.py",
                "transform_script.py",
                "repo_snapshot.py",
                "repo_artifact.py",
            )
        )
    }
    key = sha(dump([task, target_files, runner, sha(Path(__file__).read_bytes())]))
    cached = json.loads(evidence.read_bytes()) if evidence.exists() else {}
    if cached.get("key") != key:
        with tempfile.TemporaryDirectory() as work:
            checkout = Path(work)
            for path, body in ver["workspace_files"].items():
                dest = checkout / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(body, encoding="utf-8")
            native = transform_script.prepare(checkout, contract(source))
            observed = verify_cases(native, cases, False, None, {})
            if not observed["passed"]:
                raise ValueError(
                    f"{task['id']}: source final filesystem mismatch: {observed}"
                )
        handle = verify_route(task, target_files)
        cached = {
            "key": key,
            "artifact": handle,
            "queries": sum(len(c["authored_queries"]) for c in cases),
            "native_source_worlds": observed["verified_cases"],
            "worlds": len(cases),
            "target_files": len(target_files),
        }
        save(evidence, dump(cached))
    return task, cached


def program(case):
    return {k: case[k] for k in ("template", "data", "partials")}


def semantic_queries(samples, outputs, split):
    # For divergent programs retain one representative per DISTINCT native output.
    # An additional dialect that emits identical bytes gets no extra training row.
    group = "spec" if split == "train" else "mustache.js"
    queries = []
    for case in (c for c in samples if c["project"] == group):
        variants = {}
        for engine in ENGINES:
            encoded = outputs[engine].get(case["id"])
            if encoded is not None:
                variants.setdefault(encoded, engine)
        if len(variants) < 2:
            continue
        for encoded, engine in variants.items():
            support = [
                c
                for c in samples
                if c["project"] == "spec"
                and c["id"] != case["id"]
                and c["template"] != case["template"]
                and c["id"] in outputs[engine]
            ]
            support.sort(key=lambda c: (c["group"] != case["group"], c["id"]))
            demonstrations = [
                {
                    "program": program(c),
                    "rendered": base64.b64decode(outputs[engine][c["id"]]).decode(),
                }
                for c in support[:2]
            ]
            answer = dump({"rendered": base64.b64decode(encoded).decode()}).decode()
            task = f"mustache/semantics/{engine}/{case['id']}"
            provenance = [ref(engine), ref(group)]
            query = {
                "id": task,
                "task_id": task,
                "language": "mustache",
                "source_language": "mustache",
                "track": "native_guest_apply",
                "domain": "template_rendering",
                "split": split,
                "oss_repo": PINS[group]["repo"],
                "oss_commit": PINS[group]["revision"],
                "oss_license": PINS[group]["license"],
                "provenance": provenance,
                "guest_program_sha256": sha(dump(program(case))),
                "engine": engine,
                "messages": [
                    {
                        "role": "user",
                        "content": f"Execute this template with the pinned {engine} "
                        f"filesystem renderer ({PINS[engine]['revision']}). Return JSON with the exact rendered string. "
                        "The input files contain the template, JSON data and named partials. "
                        + (
                            "Python reads template and partial files in universal-newline text mode. "
                            if PINS[engine]["language"] == "python"
                            else ""
                        )
                        + "Separate native examples:\n"
                        + dump(demonstrations).decode()
                        + "\nQuery:\n"
                        + dump(program(case)).decode(),
                    }
                ],
                "verifier": {
                    "kind": "neural_interpreter_apply",
                    "expected_json": answer,
                },
            }
            if split == "train":
                query["messages"].append(
                    {"role": "assistant", "content": answer, "train": True}
                )
            queries.append(query)
    return queries


def main():
    data = json.loads((OUT / "native.json").read_bytes())
    samples, outputs = data["samples"], data["outputs"]
    assert set(outputs) == set(ENGINES)
    reports, failures, shards = {}, {}, {}
    for split in ("train", "dev"):
        tasks = []
        for source in ENGINES:
            for target in ENGINES:
                if PINS[source]["language"] == PINS[target]["language"]:
                    continue
                ident = f"{source}/{target}/{split}"
                try:
                    task, reports[ident] = route(
                        samples, outputs, source, target, split
                    )
                    tasks.append(task)
                    print(ident, reports[ident]["queries"], flush=True)
                except (ValueError, OSError, RuntimeError) as exc:
                    failures[ident] = str(exc)
                    print(ident, str(exc)[:700], flush=True)
        shards[split] = {
            "ports": tasks,
            "dialects": semantic_queries(samples, outputs, split),
        }
    save(OUT / "route-failures.json", dump(failures))
    if failures:
        raise RuntimeError(
            f"{len(failures)} routes require attention, see {OUT}/route-failures.json"
        )
    notices = []
    for engine in PINS:
        notice = blob(engine, "LICENSE")
        destination = RELEASE / "train-notices" / sha(notice)
        save(destination, notice)
        notices.append(
            {
                **ref(engine),
                "sha256": sha(notice),
                "path": "LICENSE",
                "runs_copy": destination.relative_to(ROOT / "runs").as_posix(),
            }
        )
    exports, counts = {}, {}
    prefix = RELEASE.relative_to(ROOT / "runs").as_posix()
    for split, groups in shards.items():
        counts[split] = {}
        for name, items in groups.items():
            body = lines(items)
            dest = RELEASE / f"{split}-{name}.jsonl"
            save(dest, body)
            counts[split][name] = len(items)
            if split == "train":
                exports[name] = sha(body)
    inventory_id = "mustache-native-cross-language-renderers"
    paths = {f"{prefix}/train-{key}.jsonl": key for key in exports}
    registry = {
        "inventory": [
            {
                "id": inventory_id,
                "operator": "transpile",
                "evidence": "native_reference",
                "path": f"{prefix}/report.json",
                "rows": list(paths),
                "row_sha256": {p: ["exports", n] for p, n in paths.items()},
                "select": ["exports", "training", "pins"],
                "supporting_notices": notices,
            }
        ],
        "auxiliary_sources": [
            {
                "path": path,
                "inventory": inventory_id,
                "pool": (
                    "visual_loop_sources" if k == "ports" else "single_turn_sources"
                ),
            }
            for path, k in paths.items()
        ],
    }
    report = {
        "exports": exports,
        "training": counts["train"],
        "held": counts["dev"],
        "pins": PINS,
        "native_programs": dict(Counter(c["project"] for c in samples)),
        "routes": reports,
        "native_stable": {e: len(o) for e, o in outputs.items()},
        "authored_output_matches": {
            e: sum(
                encoded == outputs[e].get(c["id"])
                for c in samples
                for encoded in [base64.b64encode(c["expected"].encode()).decode()]
            )
            for e in ENGINES
        },
    }
    for path in (RELEASE / "report.json", HERE / "observed.json"):
        save(path, json.dumps(report, indent=2, sort_keys=True).encode() + b"\n")
    save(RELEASE / "registry-entries.json", dump(registry))
    print(counts)


if __name__ == "__main__":
    main()
