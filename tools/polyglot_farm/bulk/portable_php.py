"""Recheck train rows with no upstream companion files available."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import tempfile

from phpt import ROOT, canonical, extract, file_sha, harness, jsonl, sha, tool_path, write
from ple import CPU
from snapshot import records

# The self-contained lane excludes ambient dependencies in addition to requiring
# the exact original assertions to pass with no source checkout mounted.
AMBIENT = re.compile(
    r"\b(?:require(?:_once)?|include(?:_once)?|__DIR__|__FILE__|chdir|realpath|"
    r"readfile|glob|opendir|scandir|file_get_contents|fopen|curl_exec|exec|system|"
    r"proc_open|shell_exec|passthru|php_uname|gethostname)\b", re.I)


def portable_rows(release):
    considered = Counter()
    retained = []
    for row in records(release / "php/train.jsonl"):
        message = row["messages"][0]["content"].split("\n\n", 1)[1]
        source = json.loads(message)
        if AMBIENT.search(source["FILE"]) or chr(96) in source["FILE"]:
            considered["ambient dependency guard"] += 1
        elif any(token in row["messages"][1]["content"] for token in ("Fatal error:", "Warning:", "/work/", "Stack trace:")):
            considered["harness-dependent diagnostic"] += 1
        elif any("{" in source.get(section, "") for section in ("INI", "ENV")):
            considered["harness-expanded input"] += 1
        else:
            retained.append(row)
    return retained, considered


def recheck(batch, repo, fingerprints, tool, seconds):
    with tempfile.TemporaryDirectory(prefix="native-portable-phpt-") as directory:
        root = Path(directory)
        shutil.copyfile(repo / "run-tests.php", root / "run-tests.php")
        for row in batch:
            path = row["source"]
            original = repo / path
            payload = original.read_bytes()
            if sha(payload) != fingerprints[path]:
                raise ValueError(f"{path} differs from the native release")
            destination = root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
        return harness(root, tool, [{"path": row["source"]} for row in batch], CPU, seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=ROOT / "runs/polyglot-bulk/releases/wave55-first")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/polyglot-bulk/portable-php")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/polyglot-bulk/cache")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch", type=int, default=192)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    inputs, excluded = portable_rows(args.release)
    eligible = len(inputs)
    inputs = inputs[:args.limit] if args.limit else inputs
    (args.out / "batch-status").mkdir(exist_ok=True)
    repo = extract(args.cache)
    tool = tool_path()
    original_sha = file_sha(args.release / "php/train.jsonl")
    fingerprints = {row["path"]: row["source_sha256"] for row in records(args.release / "php/verified.jsonl")}
    portable = []
    status = Counter()
    native = []
    for start in range(0, len(inputs), args.batch):
        batch = inputs[start:start+args.batch]
        subjects = [row["source"] for row in batch]
        marker = args.out / "batch-status" / (sha(canonical([file_sha(tool), file_sha(repo / "run-tests.php"),
            [fingerprints[path] for path in subjects]]).encode()) + ".json")
        if marker.is_file():
            pair = json.loads(marker.read_text())
        else:
            pair = [recheck(batch, repo, fingerprints, tool, 120) for _ in range(2)]
            write(marker, pair)
        for row in batch:
            path = row["source"]
            outcomes = [run["statuses"].get(path, "MISSING") for run in pair]
            status["/".join(outcomes)] += 1
            if outcomes == ["PASSED", "PASSED"]:
                contents = row["messages"][0]["content"].split("\n\n", 1)[1]
                row["messages"][0]["content"] = (
                    "Run this self-contained program on PHP 8.5.13 CLI with the declared test inputs. "
                    "Return the exact merged output as a JSON string after trimming ASCII whitespace at the ends. "
                    "Preserve internal line breaks.\n\n" + contents)
                row["execution_context"] = "isolated native CLI, no upstream companion files"
                row["task_mode"] = "neural_interpreter_apply"
                portable.append(row)
                native.append({"id": row["id"], "source_sha256": fingerprints[path],
                               "expected_sha256": sha(row["verifier"]["expected_json"].encode())})
        jsonl(args.out / "train.jsonl", portable)
        jsonl(args.out / "verified.jsonl", native)
        report = {"upstream_train_sha256": original_sha, "attempted": min(start+len(batch), len(inputs)),
                  "eligible": eligible, "selected": len(inputs), "verified": len(portable), "preflight_exclusions": excluded,
                  "native_pair_statuses": status, "train_sha256": file_sha(args.out / "train.jsonl")}
        write(args.out / "report.json", report)
        print(canonical(report), flush=True)


if __name__ == "__main__":
    main()
