"""Export observable stages of native-checked shared IR and M4sh Apply tasks."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
M4 = ROOT / "tools/futamura/m4_frozen"
PSEUDO = ROOT / "tools/operational_semantics/downstream_rl"
sys.path.insert(0, str(M4))

from course import semantic
from replay import PIN, REPO, shell
from stage5 import score
from tinker_js.multimodal_stage17 import dispatch_unified_verifier
from tinker_multimodal.apply_world import world_delta

BASE = "operator-graduated"
SHARED = "shared-vocabulary-control"
M4_PARENT = "inkling-v17-stage5-m4-filesystem"
M4_REFERENCE = RUNS / M4_PARENT
SHARED_IDS = (
    "package-to-ir-jsonfile/pretty-crlf",
    "jsonfile-sync-5.0.0/upstream-finalEOL-false",
    "jsonfile-sync-6.1.0/upstream-finalEOL-false",
)
DELTA_CONTRACT = (
    "Report changes as a JSON object mapping changed relative paths to their final nodes or null for deletion. "
    'Use {"kind":"file","mode":"0644","content":"text"} for a file and '
    '{"kind":"directory","mode":"0755"} for a directory, with four-digit octal permission modes. '
    "Exclude unchanged paths."
)


def wire(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, data):
    path.write_text(wire(data) + "\n")


def file_world(entries):
    return {
        path: {"kind": "file", "mode": f"{mode:04o}", "content": text} if kind == "file"
        else {"kind": "directory", "mode": f"{mode:04o}"}
        for path, kind, mode, text in entries
    }


def shell_world(tree):
    return file_world((path, node["kind"], node["mode"], node.get("text")) for path, node in tree.items())


def make_row(parent, rung, prompt, observation, tree=None):
    base = {key: parent[key] for key in ("oss_repo", "oss_commit", "oss_license", "language", "split", "passed")}
    base.update({key: parent[key] for key in ("provenance", "artifact_sha256", "mechanistic_trace") if key in parent})
    if tree is None:
        answer = observation
        verifier = {"kind": "neural_interpreter_apply", "expected_json": wire(answer)}
    else:
        initial, final = tree
        answer = {"changes": world_delta(initial, final), **observation}
        verifier = {"kind": "neural_filesystem_delta", "initial_tree": initial, "final_tree": final,
                    "response_fields": sorted(answer), "expected_fields": wire(observation)}
    row = {
        **base, "id": f"{BASE}/{rung}/{parent['id']}", "track": "operational_observation",
        "parent_task_id": parent["id"], "task_mode": rung,
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": wire(answer)}],
        "verifier": verifier,
    }
    if not passed(row, answer) or dispatch_unified_verifier(row, "{")["passed"]:
        raise ValueError(f"{row['id']}: ordinary trainer verifier did not reproduce the target")
    return row


def passed(row, answer):
    return dispatch_unified_verifier(row, wire(answer))["passed"]


def answer(row):
    return json.loads(row["messages"][-1]["content"])


def shared_rows():
    filename = RUNS / SHARED / "executor.jsonl"
    raw = filename.read_bytes()
    receipt = json.loads((PSEUDO / "shared-vocabulary-control-observed.json").read_bytes())
    if sha(raw) != receipt["exports"]["executor"]:
        raise ValueError("the frozen package Apply export changed")
    by_id = {row["id"]: row for line in raw.splitlines() if (row := json.loads(line))}
    results = []
    for key in SHARED_IDS:
        parent = by_id[f"shared-vocabulary/executor/{key}"]
        original = answer(parent)
        prompt = parent["messages"][0]["content"]
        head, body = prompt.split(". Report JSON with ordered calls ", 1)
        _, details = body.split('Use {"$undefined":true} for undefined.', 1)
        initial = json.loads(prompt.rsplit("\nInitial world and calls: ", 1)[-1])
        if initial.keys() != {"calls"}:
            raise ValueError(f"{key}: expected an empty initial tree")
        if not dispatch_unified_verifier(parent, wire(original))["passed"] or any(
            entry["type"] not in {"file", "directory"} or (entry["type"] == "file" and "text" not in entry)
            for entry in original["world"]
        ):
            raise ValueError(f"{key}: invalid native snapshot for text-delta exercise")
        world = file_world((entry["path"], entry["type"], entry["mode"], entry.get("text"))
                           for entry in original["world"])
        common = head + ". "
        results.append(make_row(
            parent, "calls", common + 'Report JSON with only the ordered calls array as the "calls" field. '
            'Use {"return":value} or {"error":details} and {"$undefined":true} for undefined.' + details,
            {"calls": original["calls"]},
        ))
        results.append(make_row(
            parent, "effects", common + DELTA_CONTRACT + " Return only changes and the integer root_mode." + details,
            {"root_mode": original["root_mode"]}, ({}, world),
        ))
    older, newer = results[2:4], results[4:6]
    contrast = {
        "calls_unchanged": passed(older[0], answer(newer[0])) and passed(newer[0], answer(older[0])),
        "swapped_changes_rejected": not (passed(older[1], answer(newer[1])) or passed(newer[1], answer(older[1]))),
    }
    if not all(contrast.values()):
        raise ValueError("the two real jsonfile releases must agree on calls but differ on effects")
    return results, {
        "parent_train_sha256": sha(raw), "artifact_swap": contrast,
        "same_input_full_targets_in_parent": len(SHARED_IDS),
    }


def m4_rows():
    receipt_raw = (M4_REFERENCE / "receipt.json").read_bytes()
    receipt = json.loads(receipt_raw)
    if receipt["oss_commit"] != PIN or receipt["failures"]:
        raise ValueError("the pinned M4sh receipt has unqualified fixtures")
    raw_train = (M4_REFERENCE / "train.jsonl").read_bytes()
    if sha(raw_train) != receipt["exports"]["train"]:
        raise ValueError("the frozen M4sh training export changed")
    parent_rows = {row["id"]: row for line in raw_train.splitlines() if (row := json.loads(line))}
    results = []
    scripts = {}
    for key in ("generated-child", "clean-directory", "executable-p"):
        case = receipt["cases"][key]
        raw_script = (M4_REFERENCE / "artifacts" / f"{key}.sh").read_bytes()
        if sha(raw_script) != case["emitted_sha256"]:
            raise ValueError(f"{key}: shell residual digest changed")
        scripts[key] = raw_script.decode()

    for key in ("generated-child", "clean-directory"):
        if receipt["cases"][key]["split"] != "train":
            raise ValueError(f"{key}: expected a public exercise")
        source = parent_rows[f"m4-frozen/{key}/apply"]
        parent = {**source, "oss_repo": REPO, "oss_commit": PIN, "oss_license": "GPL-3.0-or-later",
                  "artifact_sha256": source["metadata"]["artifact_sha256"]}
        world = receipt["cases"][key]["worlds"][1]
        seed, expected = world["input"], semantic(world["observation"])
        actual = semantic(shell(seed, scripts[key]))
        if actual != expected:
            raise ValueError(f"{key}: residual no longer reproduces the pinned native observation")
        initial = file_world((path, "directory" if text is None else "file",
                              0o775 if text is None else 0o664, text) for path, text in seed.items())
        prompt = (
            "Run the supplied POSIX shell script under /bin/sh from /work, C locale, and umask 022. "
            "In the initial tree a string is file text with mode 0664 and null is a directory with mode 0775. "
            "Omit the input script from the filesystem observation. "
        )
        body = "\n\nInitial tree:\n" + wire(seed) + "\n\nScript:\n" + scripts[key]
        streams = {field: expected[field] for field in ("status", "stdout", "stderr")}
        results.append(make_row(
            parent, "streams", prompt + "Return JSON with status, stdout, and stderr, preserving newlines." + body,
            streams,
        ))
        results.append(make_row(
            parent, "effects", prompt + DELTA_CONTRACT + " Return JSON with only the changes field." + body,
            {}, (initial, shell_world(expected["tree"])),
        ))

        results.append(make_row(
            parent, "full", prompt + "Return JSON with status, stdout, stderr, and tree. "
            "Map final paths to nodes with kind, integer mode, and text for a file." + body,
            expected,
        ))

    # Exercise the unchanged standalone candidate verifier on the held Autoconf
    # program and on another runnable upstream fixture's residual.
    held = receipt["cases"]["executable-p"]
    if held["split"] != "eval":
        raise ValueError("the held M4sh Compile workload must stay outside the training export")
    reference = score(scripts["executable-p"], held["worlds"])
    swapped = score(scripts["clean-directory"], held["worlds"])
    if not all(item["passed"] for item in reference) or any(
        item["passed"] or item["matched"]["tree"] for item in swapped
    ):
        raise ValueError("held M4sh artifact control did not distinguish native filesystem effects")
    return results, {
        "parent_receipt_sha256": sha(receipt_raw), "parent_train_sha256": sha(raw_train),
        "same_input_full_targets": 2,
        "held_worlds": len(reference), "held_reference_passed": sum(item["passed"] for item in reference),
        "held_swapped_matches": [item["matched"] for item in swapped],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUNS / BASE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for lane, build, operator, parent in (
        ("pseudo", shared_rows, "pseudo", SHARED + "/executor.jsonl"),
        ("m4", m4_rows, "specialize", M4_PARENT + "/train.jsonl"),
    ):
        rows, proof = build()
        filename = f"{lane}.jsonl"
        raw = "".join(wire(row) + "\n" for row in rows).encode()
        (args.out / filename).write_bytes(raw)
        write(args.out / f"{lane}-report.json", {
            **proof, "parent_source": parent, "exports": {"train": sha(raw)}, "rows": len(rows),
            "scope": "Graduated targets from existing native artifacts and worlds.",
        })
        prefix = args.out.resolve().relative_to(RUNS).as_posix()
        path = f"{prefix}/{filename}"
        identifier = f"graduated-{lane}-native-apply"
        write(args.out / f"{lane}-registry.json", {
            "inventory_entry": {
                "id": identifier, "operator": operator, "evidence": "native_reference",
                "path": f"{prefix}/{lane}-report.json", "rows": [path],
                "row_sha256": {path: ["exports", "train"]},
                "select": list(proof) + ["exports", "rows", "scope", "parent_source"],
            },
            "source": {"path": path, "inventory": identifier, "pool": "likelihood_rl_sources"},
        })
        print(f"{lane} {len(rows)} rows")


if __name__ == "__main__":
    main()
