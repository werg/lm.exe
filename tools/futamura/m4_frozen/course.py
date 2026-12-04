"""Export and grade Stage17 examples from verified M4 expansion artifacts."""

import argparse
import json
from pathlib import Path
import sys

from replay import MODEL, PIN, REPO, digest, json_bytes, shell, write

BASE = "futamura-m4-course"


def row(renderer, key, task, split, language, prompt, answer, provenance):
    from tinker_cookbook.renderers import TrainOnWhat

    messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    encoded = renderer.build_supervised_examples(
        [{**message, "trainable": message["role"] == "assistant"} for message in messages],
        train_on_what=TrainOnWhat.CUSTOMIZED, effort=0.0,
    )
    tokens = max(int(model_input.length) for model_input, _ in encoded)
    if tokens > 24576:
        raise ValueError(f"{key}: exceeds the Stage17 prompt budget")
    return {"id": f"m4-frozen/{key}/{task}", "track": "futamura", "split": split, "passed": True,
            "language": language, "messages": messages if split == "train" else messages[:1],
            "metadata": {**provenance, "task": task, "projection": "F1",
                         "context_tokens": tokens, "supervised_tokens": sum(sum(bool(w) for w in weights)
                                                                           for _, weights in encoded)}}


def semantic(observation):
    """Use actual text and mode bits as labels. Keep digests in the receipt."""
    return {**observation, "tree": {
        path: {key: value for key, value in entry.items() if key != "sha256"}
        for path, entry in observation["tree"].items()
    }}


def export(bundle, out):
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    renderer = get_renderer(model_info.get_recommended_renderer_name(MODEL), get_tokenizer(MODEL))
    proof = (bundle / "observed.json").read_bytes()
    receipt = json.loads(proof)
    if receipt["failures"] or receipt["oss_commit"] != PIN:
        raise ValueError("the bundle has unqualified or incorrectly pinned cases")
    for notice, expected in receipt["notice_sha256"].items():
        body = (bundle / "notices" / notice).read_bytes()
        if digest(body) != expected:
            raise ValueError("notice digest mismatch")
        write(out, "notices/" + notice, body)
    rows = {"train": [], "dev": []}
    for key, case in receipt["cases"].items():
        split = case["split"]
        guest = (bundle / key / "input").read_bytes()
        emitted = (bundle / key / "emitted").read_bytes()
        if digest(guest) != case["guest_sha256"] or digest(emitted) != case["emitted_sha256"]:
            raise ValueError(f"{key}: source or emitted artifact digest mismatch")
        provenance = {
            "oss_url": REPO, "oss_commit": PIN, "oss_license": "GPL-3.0-or-later",
            "oss_files": [case["upstream_guest_path"]], "source_sha256": digest(guest),
            "upstream_source_sha256": case["upstream_guest_sha256"],
            "artifact_sha256": digest(emitted), "native_receipt_sha256": digest(proof),
            "notice_sha256": receipt["notice_sha256"]["COPYINGv3"],
            "snapshot_sha256": receipt["snapshots"][case["family"]]["sha256"],
        }
        if case["family"] == "sugar":
            prompt = ("Expand the following Autoconf 2.72 M4sugar source against its standard M4sugar library. "
                      "Return a JSON object with status, stdout and stderr. Preserve newlines in both streams.\n\n"
                      + guest.decode())
            rows[split].append(row(renderer, key, "apply", split, "m4", prompt,
                                   json.dumps(case["expansion"], sort_keys=True, ensure_ascii=False), provenance))
            continue
        prompt = (
            "Compile this Autoconf 2.72 M4sh program to an equivalent standalone POSIX shell script. "
            "Return the script source as plain text with no Markdown. The script runs under /bin/sh "
            "and must preserve the program's stdout, stderr, exit status, and final filesystem changes. "
            "Expansion happens once, before the runtime filesystem exists. AS_INIT initializes the shell, "
            "AS_EXIT exits with the supplied status, and AS_MKDIR_P creates the directory and its parents. "
            "AS_ERROR emits an error and exits. AS_SET_CATFILE sets a variable to a combined path, "
            "leaving an absolute filename unprefixed.\n\n" + guest.decode()
        )
        rows[split].append(row(renderer, key, "compile", split, "m4", prompt, emitted.decode(), provenance))
        visible = case["worlds"][:1]
        for index, world in enumerate(visible):
            prompt = (
                "Run this POSIX shell script from /work as /bin/sh ./script with a C locale and umask 022. "
                "The only initial files and directories besides the script are in the initial tree. "
                "The value null denotes a directory, and a string is the text of a regular file. "
                "Return a JSON object with status, stdout, stderr, and tree. The final tree maps paths "
                "relative to /work to objects with kind, integer mode, and text for a file. Omit the script "
                "file.\n\nInitial tree:\n" + json.dumps(world["input"], sort_keys=True)
                + "\n\nScript:\n" + emitted.decode()
            )
            answer = json.dumps(semantic(world["observation"]), sort_keys=True, ensure_ascii=False)
            rows[split].append(row(renderer, key, f"apply-{index}", split, "sh", prompt, answer, provenance))

    counts = {}
    exports = {}
    for split, records in rows.items():
        raw = b"".join(json_bytes(record) for record in records)
        write(out, f"{split}.jsonl", raw)
        exports[split] = digest(raw)
        counts[split] = len(records)
    write(out, "report.json", json_bytes({
        "rows": counts, "exports": exports, "native_receipt_sha256": digest(proof),
        "snapshot_bytes": {family: data["residual_bytes"] for family, data in receipt["snapshots"].items()},
        "shell_worlds": sum(len(case["worlds"]) for case in receipt["cases"].values()),
        "native_macros": len(receipt["cases"]), "wrong_snapshot_rejections": len(receipt["cases"]),
        "wrong_guest_control": receipt["wrong_guest_control"],
        "notice_sha256": receipt["notice_sha256"],
    }))
    inventory = {
        "id": "native-m4-frozen-specialization", "operator": "specialize", "evidence": "native_reference",
        "path": BASE + "/report.json", "rows": [BASE + "/train.jsonl"],
        "row_sha256": {BASE + "/train.jsonl": ["exports", "train"]},
        "select": ["rows", "exports", "native_receipt_sha256", "snapshot_bytes", "shell_worlds",
                   "native_macros", "wrong_snapshot_rejections", "wrong_guest_control", "notice_sha256"],
        "workload": "frozen_macro_library_and_shell_compilation",
        "effect": "deferred_native_shell_filesystem",
        "supporting_notices": [{
            "repo": REPO, "revision": PIN, "license": "GPL-3.0-or-later", "path": "COPYINGv3",
            "checkout_copies": [
                {"path": name, "runs_copy": BASE + "/notices/" + name, "sha256": value}
                for name, value in receipt["notice_sha256"].items()
            ],
        }],
    }
    write(out, "registry-entries.json", json_bytes({
        "inventory_entry": inventory,
        "source": {"path": BASE + "/train.jsonl", "inventory": inventory["id"], "pool": "likelihood_rl_sources"},
    }))
    print(counts)


def grade(bundle, task, candidate):
    proof = json.loads((bundle / "observed.json").read_bytes())["cases"][task]
    if proof["family"] != "shell":
        raise ValueError("only shell compile targets accept candidate artifacts")
    source = candidate.read_text()
    cases = []
    for world in proof["worlds"]:
        answer = shell(world["input"], source)
        expected = world["observation"]
        cases.append({
            "passed": answer == expected,
            "status_matches": answer["status"] == expected["status"],
            "tree_matches": answer["tree"] == expected["tree"],
        })
    output = {"candidate_sha256": digest(candidate.read_bytes()), "passed": all(item["passed"] for item in cases),
              "cases": cases}
    print(json.dumps(output, indent=2))
    return 0 if output["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("runs/futamura-m4"))
    parser.add_argument("--out", type=Path, default=Path("runs") / BASE)
    sub = parser.add_subparsers(dest="command")
    grader = sub.add_parser("grade")
    grader.add_argument("task")
    grader.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.command == "grade":
        return grade(args.bundle, args.task, args.candidate)
    export(args.bundle, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
