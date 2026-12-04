#!/usr/bin/env python3
"""Qualify and replay opt-in CLI performance rows against certified reference ports."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))

from tinker_multimodal.transform_cli import fingerprint_source, guest_path, verify


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def cases_for(verifier):
    return verifier["public_cases"] + verifier["private_cases"]


def select_indices(verifier):
    cases = cases_for(verifier)
    public = len(verifier["public_cases"])
    # Preserve public/private coverage and cover success/error when available.
    groups = {}
    for index, case in enumerate(cases):
        groups.setdefault((index < public, case["expected"]["exit"] == 0), []).append(index)
    chosen = []
    for group in groups.values():
        group.sort(key=lambda i: hashlib.sha256(json.dumps(cases[i], sort_keys=True).encode()).hexdigest())
    while len(chosen) < min(5, len(cases)):
        for group in groups.values():
            if group and len(chosen) < 5:
                chosen.append(group.pop(0))
    return sorted(chosen)


def catalog(base):
    for name in ("mawk-snapshots-0", "zlib-0"):
        task = f"w53-{name}"
        rows = "wave53-repo-transform" if name.startswith("mawk") else "wave53-native-closures"
        refs = base / "transform-reference-closures"
        yield base / rows / "rows" / f"{task}.json", refs / "rows" / f"{task}.json", refs / "artifacts"
    toml = base / "transform-upstream-ports"
    yield toml / "row.json", toml / "full-reference.json", toml / "artifacts"


def qualify(row, source):
    verifier = row["verifier"]
    return {**row, "verifier": {**verifier, "performance": {
        "source": source, "case_indices": select_indices(verifier), "pairs": 8, "seed": 24163,
    }}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("qualify", "replay"))
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/transform-performance")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    successes, failures, rows = {}, {}, []
    for input_path, reference_path, store in catalog(args.runs):
        try:
            row = read(input_path)
            reference = read(reference_path)
            if (not reference.get("passed") or reference.get("task_id") != row["id"]
                    or reference.get("split") != row["split"]):
                raise ValueError("Did not find a certified reference from the same task and split")
            handle = reference["artifact"]
            output_row = args.out / (row["id"] + ".json")
            pins = {"original_row_sha256": digest(input_path), "reference_record_sha256": digest(reference_path),
                    "artifact": handle["artifact_id"], "repo": row["oss_repo"], "commit": row["oss_commit"]}
            with tempfile.TemporaryDirectory() as tmp:
                source_root = Path(tmp)
                for name, body in row["verifier"]["workspace_files"].items():
                    path = source_root / guest_path(name)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(body)
                previous = read(output_row) if args.action == "replay" else None
                if previous is None:
                    source, _, _ = fingerprint_source(source_root, row["source_cmd"])
                    selected = qualify(row, source)
                else:
                    if previous["pins"] != pins:
                        raise ValueError("Replay input fingerprints changed")
                    selected = previous["row"]
                    if selected != qualify(row, selected["verifier"]["performance"]["source"]):
                        raise ValueError("Replay cohort differs from the frozen source policy")
                verifier = selected["verifier"]
                report = verify(store, handle, cases_for(verifier),
                                performance=(source_root, row["source_cmd"], verifier["performance"]))
            if not report["passed"] or report.get("performance", {}).get("status") != "measured":
                raise ValueError(f"Native or repeated verification failed: {report}")
            if args.action == "qualify":
                write(output_row, {"pins": pins, "row": selected})
            rows.append(selected)
            successes[row["id"]] = {"pins": pins, "source": verifier["performance"]["source"], "result": report}
            print(row["id"], report["verified_cases"], report["performance"]["bonus"], flush=True)
        except (OSError, ValueError, RuntimeError) as exc:
            failures[input_path.name] = str(exc)[:1000]
            print(input_path, failures[input_path.name], flush=True)
    if args.action == "qualify":
        for split in {row["split"] for row in rows}:
            pending = args.out / f"{split}.tmp"
            pending.write_text("".join(json.dumps(row) + "\n" for row in rows if row["split"] == split))
            pending.replace(args.out / f"{split}.jsonl")
    write(args.out / f"{args.action}-report.json", {"qualified": successes, "failures": failures})
    return int(bool(failures) or not successes)


if __name__ == "__main__":
    raise SystemExit(main())
