"""Publish an immutable Wave55 bulk increment from completed native receipts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile

from phpt import ROOT, file_sha, write


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def file_record(root, name):
    path = root / name
    return {"path": name, "bytes": path.stat().st_size, "sha256": file_sha(path)}


def snapshot(run, destination, breadth=None):
    if destination.exists():
        raise ValueError(f"Release already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    windows = {
        "php": ("report.json", "train.jsonl", "verified.jsonl", "PHP-LICENSE.txt"),
        "ple": ("report.json", "programs.jsonl", "PLE-LICENSE.txt"),
        "pear": ("report.json", "dev.jsonl", "Console_Getopt-LICENSE.txt", "Archive_Tar-LICENSE.txt"),
        "sql": ("report.json", "programs.jsonl", "contexts.jsonl", "CC0-NOTICE.md"),
    }
    if breadth:
        windows["ple"] = ("release.json", "programs.jsonl", "train.jsonl", "report.json", "squirrel-report.json",
                          "PLE-LICENSE.txt", "Squirrel-MIT.txt")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        cache = Path(temp) / "pending"
        cache.mkdir()
        artifacts = []
        reports = {}
        for lane, names in windows.items():
            source = breadth if lane == "ple" and breadth else run / lane
            if lane != "php" and not all((source / file).is_file() for file in names):
                continue
            folder = cache / lane
            folder.mkdir()
            for file in names:
                shutil.copyfile(source / file, folder / file)
                artifacts.append(file_record(cache, f"{lane}/{file}"))
            report_file = "release.json" if lane == "ple" and breadth else "report.json"
            reports[lane] = json.loads((folder / report_file).read_text())

        php_report = reports["php"]
        path = cache / "php/train.jsonl"
        php_rows = records(path)
        native = records(cache / "php/verified.jsonl")
        if (php_report["train_sha256"] != file_sha(path) or len(php_rows) != php_report["verified"]
                or len(native) != len(php_rows)
                or {item["source"] for item in php_rows} != {item["path"] for item in native}):
            raise ValueError("PHPT checkpoint was updating during snapshot. Re-read completed files.")
        if len({item["program_input_sha256"] for item in native}) != len(php_rows):
            raise ValueError("PHPT source and input identities are not unique")
        php_source = {sha256(json.loads(row["messages"][0]["content"].split("\n\n", 1)[1])["FILE"].encode()).hexdigest()
                      for row in php_rows}
        ple_rows = records(cache / "ple/programs.jsonl") if "ple" in reports else []
        pear_rows = records(cache / "pear/dev.jsonl") if "pear" in reports else []
        if len(ple_rows) != reports.get("ple", {}).get("verified", 0) or len(pear_rows) != reports.get("pear", {}).get("verified", 0):
            raise ValueError("Breadth or held-out shard mismatches its native receipt")
        sql = reports.get("sql", {})
        if sql and (file_sha(cache / "sql/programs.jsonl") != sql["program_sha256"]
                    or file_sha(cache / "sql/contexts.jsonl") != sql["contexts_sha256"]):
            raise ValueError("SQL context or program file mismatches its verified receipt")
        if breadth and file_sha(cache / "ple/train.jsonl") != reports["ple"]["sha256"]:
            raise ValueError("Portable PLE train file mismatches its verified receipt")
        all_names = sorted({"PHP", *(item["guest"] for item in ple_rows), *([sql["runtime"]] if sql else [])})
        summary = {
            "verified_native_release": len(php_rows) + len(ple_rows) + len(pear_rows) + sql.get("verified", 0),
            "guests": all_names,
            "php": {"attempted": php_report["attempted"], "eligible": php_report["eligible"],
                    "verified": php_report["verified"], "distinct_php_bodies": len(php_source),
                    "distinct_upstream_files": len(native), "distinct_program_input_pairs": len(native),
                    "distinct_observations": php_report["distinct_observations"],
                    "full_collection_complete": php_report["attempted"] == php_report["eligible"]},
            "ple": {"verified": len(ple_rows), "distinct_source_files": len({row["path"] for row in ple_rows}),
                    "distinct_guest_names": len({row["guest"] for row in ple_rows}),
                    "distinct_observations": len({item["input_output"]["exact_stdout"] for item in ple_rows})},
            "sql": {key: sql[key] for key in ("verified", "distinct_source_files", "contexts", "distinct_outcomes")} if sql else {},
            "held": {"verified": len(pear_rows), "projects": sorted({row["oss_repo"] for row in pear_rows})},
            "artifacts": artifacts,
            "source": "completed native observations only",
        }
        write(cache / "release.json", summary)
        cache.replace(destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/polyglot-bulk")
    parser.add_argument("--breadth", type=Path, help="Override with independently verified portable PLE release")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(snapshot(args.run, args.destination, args.breadth), indent=2))


if __name__ == "__main__":
    main()
