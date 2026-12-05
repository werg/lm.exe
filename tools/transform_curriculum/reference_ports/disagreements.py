"""Publish native disagreement prediction tasks without drawing from the port lessons' concealed cases."""

import json
from pathlib import Path
import tempfile

import collect as c
from tinker_multimodal.semantic_json import verify_neural_apply

FIRST_RELEASE = c.ROOT / "runs/reference-oss-ports"
OUTPUT = c.ROOT / "runs/reference-oss-disagreements"
DIRECTIONS = {
    "mime-accept": {
        "indices": [0, 2, 4, 5, 8, 9],
        "sources": {
            "falcon-mimeparse": ["mimeparse/__init__.py"],
            "negotiator": ["index.js", "lib/mediaType.js"],
        },
    },
    "pep440": {
        "indices": [0, 1],
        "sources": {
            "packaging-py": ["src/packaging/version.py"],
            "pep440": ["lib/version.js"],
        },
    },
}


def rows(family, saved, homes):
    pair = c.FAMILIES[family]
    spec = DIRECTIONS[family]
    discrepancies = json.loads((saved / "native-differences.private.json").read_bytes())
    discrepancies = [row for row in discrepancies if row["reason"] == "native_difference"]
    candidate = [discrepancies[index] for index in spec["indices"]]
    accepted = {c.encode(row["request"]) for row in json.loads((saved / "native-panel.private.json").read_bytes())}
    if accepted & {c.encode(row["request"]) for row in candidate}:
        raise ValueError(f"{family}: a disagreement overlaps an admitted public or concealed port case")

    engines, observed, native_reports = {}, {}, {}
    with tempfile.TemporaryDirectory() as work:
        for name in pair:
            files, engines[name] = c.closure(homes[name], name)
            observed[name], native = c.native(name, Path(work) / name, files, candidate)
            native_reports[name] = {"stdout_sha256": c.sha(c.base64.b64decode(native["stdout"])),
                                    "final_world_sha256": native["world_sha256"], "executed": len(candidate)}

    invocation = {
        "mime-accept": "Pass the available types and Accept field to Python best_match and to "
                       "JavaScript Negotiator.mediaType. Represent no match as null.",
        "pep440": "Pass the version string to str(Version(input)) and to clean(input). "
                  "Represent an invalid version as null.",
    }[family]
    closure = {name: {path: c.at(homes[name], name, path).decode()
                      for path in spec["sources"][name]} for name in pair}
    for index, fixture in enumerate(candidate):
        left, right = pair
        results = {left: observed[left][index], right: observed[right][index]}
        if results != {left: fixture["source_observation"], right: fixture["target_observation"]}:
            raise ValueError(f"{family}: fresh native outcomes differ from the original observations")
        origin = fixture["origin"]
        source = c.pin(origin)
        ident = f"reference-oss-native-disagreement/{family}/{origin}/{fixture['index']}"
        expected = c.encode(results).decode()
        evidence = {
            "fixture": {"repo": source["repo"], "commit": source["revision"], "path": fixture["path"],
                        "ordinal": fixture["index"], "sha256": fixture["fixture_sha256"]},
            "source_paths": spec["sources"], "native": native_reports,
        }
        prompt = (
            "Predict the exact native results for both pinned OSS packages on this upstream fixture. "
            + invocation + " Return one JSON object with the two package names as keys. "
            "Each result is wrapped as {\"value\": result} or {\"error\":true}. "
            "The same input is passed to both implementations, and their outputs may differ.\n\n"
            f"Request: {c.encode(fixture['request']).decode()}\n\n"
            + "\n".join(f"{name} @ {c.pin(name)['revision']}\n"
                        + "\n".join(f"{path}\n{body}" for path, body in closure[name].items()) for name in pair)
        )
        row = {
            "id": ident, "task_id": ident, "split": "train", "domain": family,
            "track": "paired_native_disagreement_prediction", "language": c.PINS[origin][3],
            "oss_repo": source["repo"], "oss_commit": source["revision"], "oss_license": source["license"],
            "provenance": [c.pin(name) for name in sorted(set(pair) | {origin})],
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": expected, "train": True}],
            "verifier": {"kind": "neural_interpreter_apply", "expected_json": expected},
        }
        if not verify_neural_apply(row, expected)["passed"]:
            raise ValueError(f"{family}: semantic verifier rejected captured outcome")
        yield row, evidence


def main():
    source_cache = c.ROOT / "tmp/reference-oss-ports"
    examples, evidence, notices, failures = [], [], {}, []
    for family in DIRECTIONS:
        try:
            pair = c.FAMILIES[family]
            homes = {name: c.checkout(source_cache, name) for name in pair}
            for row, receipt in rows(family, FIRST_RELEASE / family, homes):
                c.require_train_language(row)
                c.require_training_lineages(c.lineages(row), row)
                examples.append(row)
                evidence.append({"id": row["id"], "family": family, **receipt})
            for name in pair:
                pin = c.pin(name)
                for path, raw in c.ns_notices(homes[name], name).items():
                    group = notices.setdefault(name, {**pin, "checkout_copies": []})
                    copy = OUTPUT / "notices" / name / path
                    c.save(copy, raw)
                    group["checkout_copies"].append({"path": path, "sha256": c.sha(raw),
                                                     "runs_copy": copy.relative_to(c.ROOT / "runs").as_posix()})
        except (ValueError, OSError, c.subprocess.SubprocessError) as err:
            failures.append({"family": family, "error": str(err)[:1000]})
    prefix = OUTPUT.relative_to(c.ROOT / "runs").as_posix()
    raw = b"".join(c.encode(row) + b"\n" for row in examples)
    output = f"{prefix}/train.jsonl"
    digest = c.sha(raw)
    c.save(OUTPUT / "train.jsonl", raw)
    report = {"exports": {"train": digest}, "training": {"single_turn": len(examples)},
              "native_disagreements": evidence, "failures": failures}
    c.save(OUTPUT / "report.json", c.encode(report) + b"\n")
    ident = "public-native-oss-disagreement-prediction"
    registry = {
        "inventory_entry": {
            "id": ident, "operator": "transpile", "evidence": "native_reference",
            "path": f"{prefix}/report.json", "rows": [output],
            "select": ["exports", "training", "native_disagreements"],
            "row_sha256": {output: ["exports", "train"]}, "supporting_notices": list(notices.values()),
        },
        "sources": [{"path": output, "inventory": ident, "pool": "single_turn_sources"}],
    }
    if examples:
        c.save(OUTPUT / "registry.json", c.encode(registry) + b"\n")
    print(f"Verified {len(examples)} public disagreement tasks, {len(failures)} failed families.")
    for failure in failures:
        print(failure)
    return 0 if examples else 1


if __name__ == "__main__":
    raise SystemExit(main())
