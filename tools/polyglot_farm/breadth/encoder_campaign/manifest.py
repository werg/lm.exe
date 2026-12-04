"""Bind a qualified guest interpreter shard to portfolio source metadata."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def release(root, relative):
    report_path = root / "report.json"
    report = json.loads(report_path.read_bytes())
    for key, name in {"train": "train.jsonl", "dev": "dev.jsonl", "dev_private": "dev.private.jsonl",
                      "artifacts": "artifacts.json"}.items():
        if sha(root / name) != report["exports"][key]:
            raise ValueError(f"{name} no longer matches the qualification")
    rows = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
    queries = [json.loads(line) for line in (root / "dev.jsonl").read_text().splitlines()]
    oracles = [json.loads(line) for line in (root / "dev.private.jsonl").read_text().splitlines()]
    if ({r["source_sha256"] for r in rows if "source_sha256" in r}
            & {r["source_sha256"] for r in queries}):
        raise ValueError("published train and held material overlaps")
    if len(rows) != report["trainer"]["datums"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("trainer cardinality differs from the unique published training rows")
    if {r["id"] for r in queries} != {r["id"] for r in oracles} or any(
        len(r["messages"]) != 1 or "verifier" in r for r in queries
    ):
        raise ValueError("published evaluation includes answers or incomplete oracle bindings")

    notices = []
    for name, info in report["pins"].items():
        notice = root / "notices" / name
        if sha(notice) != info["sha256"]:
            raise ValueError(f"{name} notice changed")
        notices.append({**info, "path": "LICENSE", "runs_copy": f"{relative}/notices/{name}"})
    key = "native-paired-guest-encoder-" + Path(relative).name.removeprefix("guest-encoder-campaign-")
    train = f"{relative}/train.jsonl"
    return {
        "source": {"path": train, "inventory": key, "pool": "single_turn_sources",
                   "balance_by": ["family", "task_mode", "form"]},
        "train_sha256": report["exports"]["train"],
        "train_counts": report["rows_per_language"],
        "held_development": {"path": f"{relative}/dev.jsonl", "sha256": report["exports"]["dev"],
                             "rows": report["dev_prompts"], "answer_free": True},
        "inventory_entry": {"id": key, "operator": "semantic_apply", "evidence": "native_reference",
                            "path": f"{relative}/report.json", "rows": [train],
                            "row_sha256": {train: ["exports", "train"]},
                            "select": ["exports", "train_rows", "dev_prompts", "rows_per_language",
                                       "rows_per_mode", "rows_per_form", "families", "trainer"],
                            "workload": "paired_native_guest_encoding_and_application",
                            "supporting_notices": notices},
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("relative")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(release(args.root, args.relative), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
