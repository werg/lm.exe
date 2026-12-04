"""Route exact paired guest Encode and Apply rows to their Stage17 pools."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MANIFEST = HERE / "source-manifest.json"


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    pinned = json.loads(args.manifest.read_bytes())
    original = pinned["source"]["path"]
    raw = (args.runs / original).read_bytes()
    if sha256(raw).hexdigest() != pinned["train_sha256"]:
        raise ValueError("the combined native-verified shard changed")
    lines_by_phase = {"encode": [], "apply": []}
    for line in raw.splitlines(keepends=True):
        row = json.loads(line)
        if row.get("split") != "train":
            raise ValueError("non-train row in the combined shard")
        if row["task_mode"] == "interpreter_encode" and not row.get("verifier"):
            lines_by_phase["encode"].append(line)
        elif row["task_mode"] in {"neural_guest_apply", "neural_interpreter_apply"} and "expected_json" in row["verifier"]:
            lines_by_phase["apply"].append(line)
        else:
            raise ValueError(f"{row['id']}: cannot route row to a supported trainer pool")
    if not all(lines_by_phase.values()):
        raise ValueError("both Encode and Apply must have verified rows")
    relative = Path(original).parent / "course-views"
    output = args.runs / relative
    output.mkdir(parents=True, exist_ok=True)
    views, digests = {}, {}
    for phase, lines in lines_by_phase.items():
        name = f"{phase}.jsonl"
        view = b"".join(lines)
        (output / name).write_bytes(view)
        views[phase] = (relative / name).as_posix()
        digests[phase] = sha256(view).hexdigest()
    receipt = json.loads((args.runs / pinned["inventory_entry"]["path"]).read_bytes())
    if receipt["exports"]["train"] != pinned["train_sha256"]:
        raise ValueError("combined shard digest differs from its producer receipt")
    report = {
        "parent_train_sha256": pinned["train_sha256"], "exports": digests,
        "rows_per_phase": {phase: len(lines) for phase, lines in lines_by_phase.items()},
        "rows_per_language": receipt["rows_per_language"], "trainer": receipt["trainer"],
    }
    dump(output / "report.json", report)
    inventory = {**pinned["inventory_entry"], "path": (relative / "report.json").as_posix(),
                 "rows": list(views.values()), "parent_rows": [original],
                 "select": list(report), "row_sha256": {path: ["exports", phase] for phase, path in views.items()}}
    sources = [{"path": views[phase], "inventory": inventory["id"], "pool": pool, "balance_by": ["family", "track"]}
               for phase, pool in (("encode", "likelihood_rl_sources"), ("apply", "single_turn_sources"))]
    dump(output / "registry-entries.json", {"inventory": [inventory], "auxiliary_sources": sources})
    print(report["rows_per_phase"])


if __name__ == "__main__":
    main()
