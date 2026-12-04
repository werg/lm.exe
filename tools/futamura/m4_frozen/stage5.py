"""Export additional stateful native Autoconf programs for Stage 5."""
import argparse
import json
import lzma
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from course import row, semantic
from replay import (
    FOREACH, MODEL, PIN, REPO, checkout, command, compare, digest, fixture, freeze,
    json_bytes, prepare, shell, write,
)

ROOT = Path(__file__).resolve().parents[3]
BASE = "inkling-v17-stage5-m4-filesystem"
SOURCE = "tests/m4sh.at"
SEEDED = {"retained": "keep existing contents\n"}
CASES = {
    "generated-child": ("AS@&t@_INIT_GENERATED", "train", [{}, {**SEEDED, "child": "old text\n"}]),
    "clean-directory": ("_AS@&t@_CLEAN_DIR", "train", [{}, SEEDED]),
    "executable-p": ("AS@&t@_EXECUTABLE_P", "eval", [{}, {**SEEDED, "foo.sh": "replaced\n"}]),
}


def validate_authored_behavior(key, observed, seed):
    if observed["stderr"] or observed["status"]:
        raise ValueError(f"{key}: upstream shell fixture did not complete successfully")
    tree = observed["tree"]
    if "retained" in seed and tree["retained"]["text"] != seed["retained"]:
        raise ValueError(f"{key}: unrelated initial file was modified")
    if key == "clean-directory":
        if observed["stdout"] != "" or set(tree) != set(seed):
            raise ValueError("Autotest cleanup fixture left artifacts or printed unexpected text")
    elif key == "generated-child":
        child = tree["child"]
        if not observed["stdout"].startswith("hello from parent\nSHELL=/") or not child["mode"] & 0o111:
            raise ValueError("Autotest generated child did not produce the expected output and executable")
        if "echo hello from child" not in child["text"] or "old text" in child["text"]:
            raise ValueError("Generated shell did not replace the child program")
    elif key == "executable-p":
        if observed["stdout"] != "1\n2\n3\n":
            raise ValueError("Autotest AS_EXECUTABLE_P expected stdout '1\\n2\\n3\\n'")
        if tree["foo.sh"]["text"] != "#!/bin/sh\nexit 0\n" or not tree["foo.sh"]["mode"] & 0o111:
            raise ValueError("AS_EXECUTABLE_P did not create an executable")
        if tree["two  spaces"]["kind"] != "directory":
            raise ValueError("AS_EXECUTABLE_P did not preserve the path containing spaces")


def score(candidate, cases):
    results = []
    for case in cases:
        actual = semantic(shell(case["input"], candidate))
        expected = semantic(case["observation"])
        result = {field: actual[field] == expected[field] for field in ("status", "stdout", "stderr", "tree")}
        results.append({"expected": expected, "actual": actual, "matched": result, "passed": all(result.values())})
    return results


def export(out, source):
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    renderer = get_renderer(model_info.get_recommended_renderer_name(MODEL), get_tokenizer(MODEL))
    pinned = checkout(source)
    raw = pinned(SOURCE)
    notices = {name: pinned(name) for name in ("COPYINGv3", "COPYING.EXCEPTION")}
    for name, body in notices.items():
        write(out, f"notices/{name}", body)
    receipt = {
        "m4": command(["m4", "--version"]).stdout.decode().splitlines()[0],
        "autom4te": command(["autom4te", "--version"]).stdout.decode().splitlines()[0],
        "cases": {}, "failures": {},
    }
    exports = {"train": [], "eval": []}
    with TemporaryDirectory() as temporary:
        work = Path(temporary)
        files = prepare(pinned, work / "source")
        write(work / "runtime", FOREACH, pinned("lib/" + FOREACH))
        snapshots = freeze(work / "source", work)
        write(out, "runtime/" + FOREACH, (work / "runtime" / FOREACH).read_bytes())
        receipt.update(snapshots=snapshots, source_files_sha256=files, upstream_file_sha256=digest(raw))
        for key, (title, split, seeds) in CASES.items():
            try:
                guest, _ = fixture(raw.decode(), title, "AT_DATA_M4SH", filename=True)
                evidence, emitted = compare(
                    "shell", key, guest, seeds, None, work / "source", work / "runtime", work, snapshots, 5,
                )
                for world in evidence["worlds"]:
                    validate_authored_behavior(key, world["observation"], world["input"])
                provenance = {
                    "oss_url": REPO, "oss_commit": PIN, "oss_license": "GPL-3.0-or-later",
                    "oss_files": [SOURCE], "upstream_fixture": title,
                    "source_sha256": digest(guest), "artifact_sha256": digest(emitted.encode()),
                    "snapshot_sha256": snapshots["shell"]["sha256"],
                    "notice_sha256": digest(notices["COPYINGv3"]),
                }
                compile_prompt = (
                    "Expand the supplied Autoconf 2.72 M4sh program to a complete standalone POSIX shell script. "
                    "Return only the shell script as plain text. The script runs under /bin/sh and must perform "
                    "its filesystem effects at runtime, preserving stdout, stderr, status, and final state.\n\n"
                    + guest.decode()
                )
                examples = [row(renderer, key, "compile", split, "m4", compile_prompt, emitted, provenance)]
                if split == "train":
                    first_world = evidence["worlds"][0]
                    apply_prompt = (
                        "Run this POSIX shell script from /work as /bin/sh ./script with a C locale and umask 022. "
                        "The JSON initial tree lists any paths besides the script. Strings are regular files initially "
                        "mode 0664. Null denotes a directory initially mode 0775. Return JSON with keys status, stdout, "
                        "stderr and tree. The final tree maps paths relative to /work to objects with kind, integer "
                        "mode and, for files, text. Omit the input script.\n\n"
                        + json.dumps(first_world["input"], sort_keys=True) + "\n\n" + emitted
                    )
                    examples.append(row(renderer, key, "apply", split, "sh", apply_prompt,
                                        json.dumps(semantic(first_world["observation"]), sort_keys=True), provenance))
                if key == "executable-p":
                    wrong = emitted + "\nchmod a-x foo.sh\n"
                    paired = score(emitted, evidence["worlds"])
                    wrong_paired = score(wrong, evidence["worlds"])
                    stream_fields = ("status", "stdout", "stderr")
                    if not all(item["passed"] for item in paired) or any(
                        item["matched"]["tree"] or not all(item["matched"][field] for field in stream_fields)
                        for item in wrong_paired
                    ):
                        raise ValueError("Wrong-mode artifact did not isolate the final effects")
                    evidence["controls"] = {
                        "reference": paired,
                        "wrong_mode": {"sha256": digest(wrong.encode()), "worlds": wrong_paired},
                    }
                receipt["cases"][key] = {
                    **evidence, "split": split, "fixture": title,
                    "native_over_frozen_median_ratio": evidence["native_median_ns"] / evidence["target_median_ns"],
                }
                write(out, f"artifacts/{key}.sh", emitted.encode())
                exports[split].extend(examples)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                receipt["failures"][key] = str(error)

        for snapshot in snapshots.values():
            path = snapshot["file"]
            packed = lzma.compress((work / path).read_bytes())
            snapshot.update(archive=path + ".xz", archive_sha256=digest(packed))
            write(out, snapshot["archive"], packed)

    receipt["exports"] = {}
    receipt["rows"] = {}
    for split, records in exports.items():
        artifact = b"".join(json_bytes(record) for record in records)
        write(out, f"{split}.jsonl", artifact)
        receipt["exports"][split] = digest(artifact)
        receipt["rows"][split] = len(records)
    notice_entries = [{
        "repo": REPO, "revision": PIN, "license": "GPL-3.0-or-later", "path": "COPYINGv3",
        "checkout_copies": [
            {"path": name, "runs_copy": f"{out.name}/notices/{name}", "sha256": digest(raw)}
            for name, raw in notices.items()
        ],
    }]
    receipt.update(oss_repo=REPO, oss_commit=PIN, supporting_notices=notice_entries)
    write(out, "receipt.json", json_bytes(receipt))
    if receipt["failures"]:
        raise ValueError(f"Unverified fixture(s): {receipt['failures']}")
    train = f"{out.name}/train.jsonl"
    identifier = "native-m4-frozen-filesystem-specialization"
    write(out, "registry-entries.json", json_bytes({
        "inventory_entry": {
            "id": identifier, "operator": "specialize", "evidence": "native_reference",
            "path": f"{out.name}/receipt.json", "rows": [train], "row_sha256": {train: ["exports", "train"]},
            "select": ["exports", "rows", "cases", "snapshots", "oss_repo", "oss_commit"],
            "workload": "frozen_m4sh_specialization_to_posix_shell", "effect": "deferred_native_shell_filesystem",
            "supporting_notices": notice_entries,
        },
        "source": {"path": train, "inventory": identifier, "pool": "likelihood_rl_sources"},
    }))
    write(out, "fragment.json", json_bytes({
        "lane": "autoconf-m4-frozen-filesystem", "train": "train.jsonl", "eval": "eval.jsonl",
        "receipt": "receipt.json", "train_rows": len(exports["train"]), "eval_rows": len(exports["eval"]),
        "eval_scope": "AS_EXECUTABLE_P workload held out within the shared M4sh lineage",
        "projection_routes": ["F1"], "supervised_projections": ["F1"],
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / BASE)
    parser.add_argument("--checkout", type=Path, default=ROOT / "runs/futamura-m4-source/autoconf")
    parser.add_argument("--grade", type=Path, help="Compare a candidate shell script on the held native cases")
    args = parser.parse_args()
    if args.grade:
        receipt = json.loads((args.out / "receipt.json").read_bytes())
        results = score(args.grade.read_text(), receipt["cases"]["executable-p"]["worlds"])
        print(json_bytes(results).decode(), end="")
        return int(not all(item["passed"] for item in results))
    export(args.out, args.checkout.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
