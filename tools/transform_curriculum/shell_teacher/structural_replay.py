"""Verify structural projection on pinned Kaitai assets and the native CSV port."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from project import checked_call, edits, qualification
from record import ROOT, episode, save
from tinker_multimodal import repo_snapshot
from tinker_multimodal.repo_artifact import checkout
from tinker_multimodal.transform_cli import compiler_mounts, invoke

CSV = ROOT / "runs/shell-teacher-csv"
KAITAI = ROOT / "runs/transform-sources/kaitai_struct_tests"
REVISION = "8c9dc3dca19b865ab2be69e26decebd7cb693be1"
COPY_ASSET = "src/buffered_struct.bin"
INLINE_ASSET = "src/enum_long_range_u.bin"


def sha(value):
    return hashlib.sha256(value).hexdigest()


def member(path):
    return subprocess.check_output(["git", "-C", str(KAITAI), "show", f"{REVISION}:{path}"])


def shell(src, dst, release, secondary, script):
    mounts = [*compiler_mounts(), "--ro-bind", str(src), "/source", "--ro-bind", str(release), "/reference",
              "--ro-bind", str(secondary), "/secondary.bin", "--bind", str(dst), "/work"]
    status, stdout, stderr, _ = invoke(mounts, ["/bin/sh", "-ec", script], cwd="/work")
    if status or stdout or stderr:
        raise ValueError(f"Native shell fixture failed: {status} {stderr!r}")


def csv_historical():
    row = json.loads((CSV / "row.private.json").read_text())
    state = json.loads((CSV / "state.json").read_text())
    report, examples = qualification(CSV, row, state)
    original = (CSV / "train.jsonl").read_bytes()
    frozen = [json.loads(line) for line in original.splitlines()]
    if examples[1] != frozen[1]:
        raise ValueError("Released one-shot CSV example changed")

    def strip_timings(row):
        for message in row["messages"]:
            if message.get("name") == "repo.run_test":
                payload = json.loads(message["content"])
                payload.pop("run_seconds", None)
                message["content"] = json.dumps(payload, sort_keys=True)
        return row

    if not report["passed"] or strip_timings(examples[0]) != strip_timings(frozen[0]):
        raise ValueError("Released incremental CSV example changed beyond native run timings")
    return sha(original)



def main():
    historical = csv_historical()
    raw = json.loads((CSV / "row.private.json").read_text())
    certificate = json.loads((CSV / "result.json").read_text())["artifact"]
    binary, secondary, notice = member(COPY_ASSET), member(INLINE_ASSET), member("LICENSE")
    # Keep a pinned program, fixture input and license. No generated training views
    # from this infrastructure probe are exported into a learning split.
    row = {**raw, "id": raw["id"] + "/structural-regression", "verifier": {
        **raw["verifier"], "workspace_files": {
            **raw["verifier"]["workspace_files"], "kaitai/buffered_struct.bin": binary, "kaitai/LICENSE": notice,
        },
        "target_starter_files": {"obsolete": raw["verifier"]["workspace_files"]["LICENSE"]},
        "structural_edits": True,
    }}
    with tempfile.TemporaryDirectory() as tmp, checkout(CSV / "artifacts", certificate["artifact_id"]) as (_, release):
        work = Path(tmp)
        stage = work / "native"
        store = work / "trees"
        asset = work / "secondary.bin"
        asset.write_bytes(secondary)
        with episode(row, work) as first:
            workspace = first._require_ws()
            src = workspace / "src"
            shutil.copytree(workspace / "dst", stage)
            inputs = {digest: path for path, _, kind, digest in
                      repo_snapshot.load_json(store, repo_snapshot.snapshot(src, store)) if kind == "file"}
            initial = repo_snapshot.snapshot(stage, store)
            shell(src, stage, release, asset,
                  "mkdir empty assets; cp /source/kaitai/buffered_struct.bin assets/copied.bin; "
                  "cp /secondary.bin assets/inline.bin; cp /source/kaitai/LICENSE assets/LICENSE")
            midpoint = repo_snapshot.snapshot(stage, store)
            first_edits = edits(work, inputs, initial, midpoint)
            checked_call(first, "repo.edit", {"edits": first_edits})
            if repo_snapshot.snapshot(workspace / "dst") != midpoint:
                raise ValueError("First structural turn did not reproduce the shell tree")
            handover = checked_call(first, "context.handover", {"state": "Binary assets written; clean and link them next."})
            shell(src, stage, release, asset,
                  "rmdir empty; rm obsolete; cp -p /reference/* .; "
                  "ln assets/copied.bin assets/repeated.bin; ln -s copied.bin assets/current.bin; "
                  "mkdir assets/cache; chmod 750 assets/cache; "
                  "cmp assets/current.bin /source/kaitai/buffered_struct.bin; cmp assets/inline.bin /secondary.bin")
            expected = repo_snapshot.snapshot(stage, store)
            second_edits = edits(work, inputs, midpoint, expected)
            with episode(row, work) as resumed:
                resumed.restore_checkpoint(handover["checkpoint"])
                if repo_snapshot.snapshot(resumed._require_ws() / "dst") != midpoint:
                    raise ValueError("Restored checkpoint lost regular or directory effects")
                final = resumed.step(json.dumps({"edits": second_edits}))
                if not final.passed or final.metrics["artifact"]["tree_sha256"] != expected:
                    raise ValueError(f"Final structural edits did not publish the exact native artifact: {final.metrics}")
            with episode(row, work) as single:
                combined = single.step(json.dumps({"edits": edits(work, inputs, initial, expected)}))
                if not combined.passed or combined.metrics["artifact"] != final.metrics["artifact"]:
                    raise ValueError("Single final structural patch differs from checkpoint replay")
            with checkout(work / "artifacts", final.metrics["artifact"]["artifact_id"]) as (_, restored):
                if ((restored / "assets/repeated.bin").stat().st_ino != (restored / "assets/copied.bin").stat().st_ino
                        or not (restored / "assets/current.bin").is_symlink()
                        or (restored / "assets/cache").stat().st_mode & 0o777 != 0o750):
                    raise ValueError("Published artifact checkout changed structural effects")
            report = {
                "task": row["id"], "target_reference": certificate, "published": final.metrics["artifact"],
                "source": {"repo": "https://github.com/kaitai-io/kaitai_struct_tests", "revision": REVISION,
                           "license_sha256": sha(notice), "assets": {COPY_ASSET: sha(binary), INLINE_ASSET: sha(secondary)}},
                "midpoint_tree_sha256": midpoint, "shell_tree_sha256": expected,
                "checkpoint_restored": True, "one_shot_artifact_matches": True,
                "native_cases": final.metrics["verified_cases"], "release_csv_train_sha256": historical,
                "released_one_shot_example_identical": True,
                "released_incremental_same_except_elapsed_times": True,
                "effects": sorted({key for op in first_edits + second_edits for key in op
                                   if key in {"copy_from", "content_base64", "symlink", "hardlink",
                                              "directory", "remove"}}),
            }
    out = ROOT / "runs/shell-structural-replay"
    out.mkdir(exist_ok=True)
    save(out / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
