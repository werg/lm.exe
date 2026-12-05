"""Publish paired-native interpreter construction tasks to the existing end-to-end reward."""

from collections import defaultdict
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    course = load("native_encoder_worlds", HERE.parent / "guest_encoder_worlds/course.py")
    pairs = load("paired_lineages", HERE / "build.py")
    out = pairs.OUT / "worlds"
    out.mkdir(exist_ok=True)
    records = defaultdict(list)
    for row in map(json.loads, (pairs.OUT / "evidence/receipts.jsonl").open()):
        records[row["language"]].append(row)
    train, teachers, evidence, errors = [], [], {}, {}
    for language, cases in records.items():
        try:
            src = (
                HERE / ("expression.js" if language in ("cel", "starlark") else language + ".js")
            ).read_text()
            src = src.replace(
                "const language = 'CEL';", "const language = '" + pairs.NAMES[language] + "';"
            )
            old, new = pairs.MUTATE[language]
            groups = {
                part: [c for c in cases if c["partition"] == part] for part in ("support", "encoder_query")
            }
            fixtures = {
                part: [
                    course.fixture(c["key"], c["program"], c["input"], c["first"]["value"]) for c in group
                ]
                for part, group in groups.items()
            }
            projects = {c["project"] for group in groups.values() for c in group}
            projects.update(p for p in pairs.ENGINES[language] if p in pairs.PROJECTS)
            if language == "starlark":
                projects.add("starlark-pyo3")
            spec = {
                "name": pairs.NAMES[language],
                "src": pairs.pin(groups["support"][0]["project"]),
                "related": [pairs.pin(p) for p in sorted(projects)],
                "workspace": {
                    "semantics.txt": pairs.RULES[language],
                    "native-examples.json": pairs.wire(fixtures["support"]),
                },
                "public": fixtures["support"],
                "private": fixtures["encoder_query"],
                "ref": pairs.campaign.run("compile", source=src),
                "wrong": pairs.campaign.run("compile", source=src.replace(old, new)),
            }
            row, teacher, report = course.check_and_publish(spec, out)
            train.append(row)
            teachers.append(teacher)
            evidence[language] = report
            print(language, report, flush=True)
        except Exception as error:
            import traceback

            traceback.print_exc()
            errors[language] = str(error)
    pairs.write(out / "attempts.json", {"evidence": evidence, "errors": errors})
    if errors or len(train) != 4:
        raise ValueError("incomplete encoder construction replay; inspect attempts.json")
    paths = {"train": train, "teacher": teachers}
    exports = {k: pairs.rows(out / (k + ".jsonl"), v) for k, v in paths.items()}
    pairs.write(out / "report.json", dict(exports=exports, languages=evidence))
    name = "independent-native-encoder-submitted-worlds"
    files = {k: f"lineage-coverage/worlds/{k}.jsonl" for k in paths}
    pairs.write(
        out / "registry.json",
        {
            "inventory_entry": dict(
                id=name,
                operator="interpreter",
                evidence="native_reference",
                workload="paired-native-query-encoder-world",
                path="lineage-coverage/worlds/report.json",
                select=["exports", "languages"],
                rows=list(files.values()),
                row_sha256={v: ["exports", k] for k, v in files.items()},
                supporting_notices=pairs.notices(),
            ),
            "sources": [
                dict(
                    inventory=name,
                    path=v,
                    pool="visual_loop_sources" if k == "train" else "likelihood_rl_sources",
                )
                for k, v in files.items()
            ],
        },
    )


if __name__ == "__main__":
    main()
