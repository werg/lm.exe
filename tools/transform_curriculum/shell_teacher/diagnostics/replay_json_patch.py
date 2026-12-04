"""Rebuild the blinded Go port from the frozen public shell transitions."""
import gzip
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from campaign import with_public, write_rows
from evidence import restore_members
from project import qualification
from record import ROOT, episode, repo_snapshot
from sampled_results import digest, read
from tinker_multimodal.transform_cli import build_native, VerificationError


def main():
    receipt = read(HERE / "json-patch-pilot.json")
    archive = HERE / "json-patch-shell.json.gz"
    if digest(archive) != receipt["history_sha256"]:
        raise ValueError("the teacher archive differs from the qualification receipt")
    bundle = json.loads(gzip.decompress(archive.read_bytes()))
    state = bundle["state"]
    source_id = receipt["task"].removesuffix("/public-fixtures")
    with (ROOT / "runs/bulk-ports/curriculum/train.jsonl").open() as stream:
        row, = [with_public(r) for r in map(json.loads, stream) if r["id"] == source_id]
    row.update(parent_task_id=source_id, id=receipt["task"])
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        restore_members(root, bundle)
        with episode(row, root) as env:
            (env._require_ws() / "src").rename(root / "src")
        if repo_snapshot.snapshot(root / "src") != state["source"]:
            raise ValueError("the pinned source workspace changed")
        result, views = qualification(root, row, state)
        for key in ("passed", "artifact", "tree_sha256", "private_fixture_count", "public_fixture_count",
                    "views", "changed_shell_steps", "shell_steps"):
            if result.get(key) != receipt[key]:
                raise ValueError(f"{key} did not reproduce")
        write_rows(root / "views.jsonl", views)
        if digest(root / "views.jsonl") != receipt["exports"]["train"]:
            raise ValueError("the projected authoring views changed")

        target = root / "target"
        repo_snapshot.restore(target, root / "trees", state["sealed"])
        if (root / "src/LICENSE").read_bytes() != (target / "LICENSE").read_bytes():
            raise ValueError("the upstream source notice changed")
        omitted = []
        for module in sorted(target.glob("*.go")):
            saved = root / module.name
            module.rename(saved)
            try:
                build_native(target, row["verifier"]["target_contract"])
            except VerificationError as exc:
                if not str(exc).startswith("build_failed:"):
                    raise
                omitted.append(module.name)
            finally:
                saved.rename(module)
        if omitted != ["main.go", "patch.go"]:
            raise ValueError("both Go modules must be required by the native build")
    print(json.dumps({"artifact": result["artifact"]["artifact_id"], "views": result["views"],
                      "required_modules": omitted, "public": result["public_fixture_count"],
                      "concealed": result["private_fixture_count"]}, sort_keys=True))


if __name__ == "__main__":
    main()
