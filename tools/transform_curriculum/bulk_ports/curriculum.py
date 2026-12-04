"""Export qualified whole-program Wave53 tasks and replay upstream Go targets."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import tempfile

from collect import DEFAULT, FAMILIES, LANGUAGES, PINS, CONTRACTS, TARGET, dump, save, sha, store_rows
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.repo_snapshot import snapshot

TARGETS = {"patch": "go-json-patch", "csv": "go", "yaml": "yaml-go"}
ENTRY = {"python": "main.py", "ruby": "main.rb", "typescript": "main.cjs", "javascript": "main.cjs"}


def load(path):
    return json.loads(path.read_text())


def envelope(document):
    return base64.b64encode(dump(document).encode()).decode()


def tasks(root):
    compiled = []
    for family, target in TARGETS.items():
        path = root / family
        if not (path / "report.json").is_file() or not (path / target / "source-files.json").is_file():
            continue
        report = load(path / "report.json")
        panel = {r["id"]: r for r in map(json.loads, (path / "panel.jsonl").read_text().splitlines())}
        target_files = load(path / target / "source-files.json")
        for source in FAMILIES[family][1]:
            if source == target or source not in report["engines"]:
                continue
            pair = report["pairs"]["/".join(sorted((source, target)))]
            positive = [panel[ident] for ident in pair["case_ids"] if panel[ident]["expected"]["ok"]]
            positive.sort(key=lambda item: item["input_sha256"])
            if len(positive) < 6:
                continue
            selected = positive[:40]
            front = min(4, len(selected) // 3)
            groups = [[row] for row in selected[:front]]
            groups += [selected[start:start + 5] for start in range(front, len(selected), 5)]
            with tempfile.TemporaryDirectory() as tmp:
                empty = snapshot(Path(tmp))
            cases = [
                {"argv": [], "stdin": envelope([r["input"] for r in group]), "stdout_codec": "json",
                 "expected": {"exit": 0, "stdout": envelope([r["expected"] for r in group]), "stderr": "",
                              "world_sha256": empty},
                 "lineage": [r["upstream"] for r in group]}
                for group in groups
            ]
            files = load(path / source / "source-files.json")
            origin, destination = PINS[source], PINS[target]
            row = {
                "id": f"bulk-ports/{family}/{source}-to-{target}", "schema": "repo-transform-cli/v1",
                "split": "train", "lang": "go", "language": "go", "source_language": LANGUAGES[source],
                "source_entry": ENTRY[LANGUAGES[source]], "source_files": sorted(files), "repo_id": origin["repository"],
                "oss_repo": origin["repository"], "oss_commit": origin["revision"], "oss_license": origin["license"],
                "target_oss_repo": destination["repository"], "target_oss_commit": destination["revision"],
                "target_oss_license": destination["license"], "track": "whole_workload_translation",
                "oracle_evidence_sha256": sha((path / "report.json").read_bytes()),
                "prompt": ("Translate the complete pinned decoder workload into an offline Go executable. "
                           "Read a JSON array of requests from stdin. " + CONTRACTS[family] +
                           ' Write a JSON array with {"ok":true,"value":...} for each valid request in order. '
                           "Public and private verification cover valid shared boundary cases. "
                           "Exit zero with empty stderr and no filesystem changes. The executable runs isolated."),
                "verifier": {"kind": "repo_transform_cli", "workspace_files": files, "target_contract": TARGET,
                             "public_cases": cases[:front], "private_cases": cases[front:]},
            }
            if source == "python-json-patch":
                companion = PINS["python-json-pointer"]
                row["provenance"] = {"dependency": {"repo": companion["repository"], "revision": companion["revision"],
                                                     "license": companion["license"]}}
            copy = dict(target_files)
            for name in sorted(files):
                if Path(name).name.startswith("LICENSE"):
                    copy["SOURCE-" + Path(name).name] = files[name]
            compiled.append((row, copy, family, len(selected)))
    return compiled


def reference(row, solution, root):
    digest = sha(dump([row, solution]))
    receipts = root / "receipts"
    receipts.mkdir(exist_ok=True)
    receipt = receipts / (digest + ".json")
    if receipt.is_file():
        saved = load(receipt)
        if saved["task_id"] != row["id"]:
            raise ValueError("the cached teacher task identity changed")
        return saved
    with tempfile.TemporaryDirectory() as tmp, create_interactive_env(
        row, artifact_dir=Path(tmp), repo_store=root / "artifacts", max_turns=len(solution) + 10
    ) as env:
        def tool(name, args):
            reply = env.step(format_tool_call(name, args)).tool_result
            if not reply["ok"]:
                raise ValueError(reply["error"])
            return reply

        tool("repo.atlas", {"tree": "src"})
        tool("repo.read", {"path": "src://" + row["source_entry"], "mode": "file"})
        for name, content in sorted(solution.items()):
            tool("repo.edit", {"edits": [{"file": "dst://" + name, "content": content}]})
        public = tool("repo.run_test", {})
        if not public["passed"]:
            raise ValueError(public["reason"])
        final = env.step("Publish the complete target implementation.")
        if not final.passed:
            raise ValueError(final.metrics.get("reason"))
        result = {
            "id": row["id"] + "/upstream-reference", "task_id": row["id"], "split": "train", "passed": True,
            "source": "qualified_upstream_go_port_reference",
            **{k: row[k] for k in ("oss_repo", "oss_commit", "oss_license", "target_oss_repo", "target_oss_commit",
                                    "target_oss_license", "oracle_evidence_sha256")},
            "artifact": final.metrics["artifact"], "public_invocations": public["verified_cases"],
            "total_invocations": final.metrics["verified_cases"], "messages": env.messages,
        }
        save(receipt, result)
        return result


def export(args):
    root = args.out / "curriculum"
    root.mkdir(exist_ok=True, parents=True)
    records = tasks(args.out)
    if not records:
        raise ValueError("no qualified source–Go stages")
    store_rows(root / "train.jsonl", [record[0] for record in records])
    successes, failures = [], {}
    defaults = {"patch": "python-json-patch", "yaml": "yaml-python", "csv": "ruby-csv"}
    checks = [
        (row, solution) for row, solution, family, _ in records
        if args.replay_all or row["id"].split("/")[2].split("-to-")[0] == defaults[family]
    ]
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(reference, row, solution, root): row for row, solution in checks}
        for future in as_completed(futures):
            row = futures[future]
            try:
                result = future.result()
                successes.append(result)
                print(row["id"], result["total_invocations"], flush=True)
            except Exception as error:
                failures[row["id"]] = f"{type(error).__name__}: {str(error)[-800:]}"
    store_rows(root / "reference-train.jsonl", sorted(successes, key=lambda row: row["id"]))
    save(root / "report.json", {
        "train_rows": len(records), "qualified_input_instances": sum(count for _, _, _, count in records),
        "task_families": sorted({family for _, _, family, _ in records}),
        "reference_attempted": len(checks), "reference_verified": len(successes), "reference_failures": failures,
        "teacher_artifacts": [{k: row[k] for k in ("id", "artifact", "public_invocations", "total_invocations")}
                              for row in sorted(successes, key=lambda row: row["id"])],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--replay-all", action="store_true")
    export(parser.parse_args())


if __name__ == "__main__":
    main()
