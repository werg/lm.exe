"""Rebuild all held port trees from visible responses and grade them without a model client."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile

from panel import HERE, ROOT, PIN, digest, dump, import_grade, make_rows
from compare import attempt
from collect import write

ARMS = ("gated", "original", "bounded")
FIELDS = ("visible", "stop_reason", "cap", "tokens", "prompt_sha256", "prompt_tokens")
ARCHIVE = HERE / "visible-responses.json.gz"


def capture(base):
    data = {}
    for arm in ARMS:
        run = base / arm
        observed = json.loads((run / "observed.json").read_bytes())
        if observed["errors"] or len(observed["runs"]) != 2:
            raise ValueError(f"{arm}: incomplete measured pilot")
        proto = json.loads((run / "protocol.json").read_bytes())
        responses = {}
        for case in observed["runs"]:
            folder = run / (case["task"].replace("/", "_") + "-incremental")
            turns = []
            for n, action in enumerate(case["actions"]):
                sample = json.loads((folder / f"{n:02d}.private.json").read_bytes())
                if digest(sample["visible"].encode()) != action["output_sha256"]:
                    raise ValueError("Saved action digest changed")
                turns.append({k: sample[k] for k in FIELDS})
            responses[case["task"]] = turns
        fit = json.loads((run / "fit-result.json").read_bytes()) if arm != "gated" else None
        data[arm] = {"protocol": proto, "fit": fit, "responses": responses}
    write(ARCHIVE, gzip.compress(dump(data).encode(), mtime=0))


def replay():
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    data = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    gate = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes())
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(gate["model"]),
                                      tokenizer_utils.get_tokenizer(gate["model"]))
    rows = make_rows()
    report = {"scope": "Development pilot on one repository and two overlapping rungs.",
              "archive_sha256": digest(ARCHIVE.read_bytes()), "source": PIN, "arms": {}}
    expected = {r["id"]: digest(dump(r).encode()) for r in rows}
    for arm in ARMS:
        details = data[arm]
        protocol = details["protocol"].copy()
        if protocol.pop("rows") != expected:
            raise ValueError("Panel inputs or native outputs changed")
        fit = details["fit"]
        if not fit:
            if protocol["checkpoint"] != gate["checkpoint"]:
                raise ValueError("Unbound starting checkpoint")
        elif (fit["checkpoint"] != protocol["checkpoint"] or fit["steps"] != 1
              or fit["parent"].replace("/weights/", "/sampler_weights/") != gate["checkpoint"]):
            raise ValueError("Unbound pilot checkpoint")
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for row in rows:
                sub = out / (row["id"].replace("/", "_") + "-incremental")
                sub.mkdir()
                for n, sample in enumerate(details["responses"][row["id"]]):
                    write(sub / f"{n:02d}.private.json", dump(sample).encode())
                r = attempt(row, "incremental", protocol, None, renderer, out, consumer_check=import_grade)
                results.append({k: r[k] for k in ("task", "row_sha256", "source_packet_sha256", "actions",
                                "spent_tokens", "submitted", "passed", "final_tree_sha256", "final_tree_passed",
                                "final_reason", "concealed_semantics_only", "library_consumer")} |
                               {"qualified": r["final_tree_passed"] and r["library_consumer"]["passed"]})
        report["arms"][arm] = {"protocol": protocol, "fit": fit, "rungs": results}
    a, b = (data[key]["fit"] for key in ("original", "bounded"))
    for key in ("parent", "model", "steps", "lr", "tasks", "artifacts"):
        if a[key] != b[key]:
            raise ValueError("Training arms changed their matched condition: " + key)
    common = [{k: v for k, v in data[key]["protocol"].items() if k != "checkpoint"} for key in ARMS]
    if common[1:] != common[:1] * 2:
        raise ValueError("Evaluation protocols differ between arms")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--capture", type=Path, help="Build the visible-only archive from original sampler outputs")
    args = cli.parse_args()
    if args.capture:
        capture(args.capture)
    result = replay()
    receipt = HERE / "observed.json"
    if args.capture:
        write(receipt, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    elif result != json.loads(receipt.read_bytes()):
        raise ValueError("Held writing pilot replay differs from the published receipt")
    print({a: sum(r["qualified"] for r in s["rungs"]) for a, s in result["arms"].items()})
