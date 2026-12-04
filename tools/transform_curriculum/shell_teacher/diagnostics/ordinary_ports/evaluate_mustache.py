"""Score frozen port artifacts against the separate Mustache development panel."""
import gzip
import json
from pathlib import Path
import tempfile

from cohort import HERE, RECEIPT, ROOT, task_row
from evidence import restore_members
from record import repo_snapshot
from sampled_results import digest, read
from tinker_multimodal.repo_artifact import publish
from tinker_multimodal.transform_cli import verify


def main():
    panel = ROOT / "runs/mustache-course/release/dev-ports.jsonl"
    with panel.open() as stream:
        rows = {r["id"]: r for r in map(json.loads, stream) if r["split"] == "dev"}
    results = []
    queries = set()
    for item in sorted(read(RECEIPT)["tasks"], key=lambda item: item.get("archive", "")):
        if not item["passed"] or not item["task"].startswith("mustache/"):
            continue
        training = task_row(item, ROOT / "runs")["verifier"]
        task = item["task"].removesuffix("/train") + "/dev"
        dev = rows[task]["verifier"]
        assert dev["target_contract"] == training["target_contract"]
        train_queries = {q for c in training["public_cases"] + training["private_cases"] for q in c["authored_queries"]}
        outcomes = []
        archive = HERE / item["archive"]
        if digest(archive) != item["history_sha256"]:
            raise ValueError(f"{task}: changed archive")
        bundle = json.loads(gzip.decompress(archive.read_bytes()))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            restore_members(root, bundle)
            repo_snapshot.restore(root / "target", root / "trees", bundle["state"]["sealed"])
            artifact = publish(root / "target", root / "store", **dev["target_contract"])
            if artifact["artifact_id"] != item["artifact"]:
                raise ValueError(f"{task}: frozen artifact differs")
            for case in dev["public_cases"] + dev["private_cases"]:
                assert train_queries.isdisjoint(case["authored_queries"])
                queries.update(case["authored_queries"])
                verdict = verify(root / "store", artifact, [case])
                outcomes.append({"batch": case["id"], "queries": len(case["authored_queries"]), "passed": verdict["passed"]})
        results.append({"task": task, "artifact": artifact["artifact_id"], "batches": outcomes})
    if len(results) != 3:
        raise ValueError("the panel requires all three sealed Mustache ports")
    print(json.dumps({"held_panel_sha256": digest(panel), "distinct_queries": len(queries), "ports": results},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
