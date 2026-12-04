"""Write a deterministic portable archive of the qualified training exports."""
import argparse
import gzip
import io
import json
from pathlib import Path
import tarfile

from collect import DEFAULT, FAMILIES, PINS, dump, sha


def archive(root, destination):
    report = json.loads((root / "curriculum/report.json").read_text())
    if report["train_rows"] != report["reference_verified"] or report["reference_failures"]:
        raise ValueError("all exported tasks must have a successful upstream reference replay")
    records = {}
    paths = ["report.json", "curriculum/report.json", "curriculum/train.jsonl", "curriculum/reference-train.jsonl"]
    for family in FAMILIES:
        paths.append(f"{family}/report.json")
        native = json.loads((root / paths[-1]).read_text())
        paths.extend(f"{family}/{engine}/native.json" for engine in native["engines"])
    paths += [f"notices/{name}" for name in PINS]
    paths += ["notices/yaml-go.NOTICE", "notices/ruby-csv.COPYING", "notices/tomli.LICENSE-HEADER"]
    for path in sorted(paths):
        records[path] = (root / path).read_bytes()
    tasks = [json.loads(line) for line in records["curriculum/train.jsonl"].splitlines()]
    references = [json.loads(line) for line in records["curriculum/reference-train.jsonl"].splitlines()]
    if any(row["split"] != "train" for row in tasks + references):
        raise ValueError("the archive contains a non-training row")
    if len(tasks) != report["train_rows"] or len(references) != len(tasks):
        raise ValueError("the task and reference counts differ from the curriculum report")
    references_by_task = {row["task_id"]: row for row in references if row["passed"]}
    if len(references_by_task) != len(tasks):
        raise ValueError("the archive contains a missing or duplicated passing reference")
    for task in tasks:
        family = task["id"].split("/")[1]
        evidence = sha(records[f"{family}/report.json"])
        if any(row["oracle_evidence_sha256"] != evidence for row in (task, references_by_task[task["id"]])):
            raise ValueError(f"{task['id']}: native evidence differs from the training export")
    records["manifest.json"] = dump({path: sha(data) for path, data in records.items()}).encode()
    temporary = destination.with_suffix(".tmp")
    with temporary.open("wb") as target, gzip.GzipFile(filename="", fileobj=target, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as bundle:
            for path, data in sorted(records.items()):
                member = tarfile.TarInfo(path)
                member.size = len(data)
                member.mode = 0o644
                bundle.addfile(member, io.BytesIO(data))
    temporary.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    archive(args.out, args.destination)
