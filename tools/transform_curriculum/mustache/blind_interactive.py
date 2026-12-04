"""Publish source-faithful whole-project and renderer reconstruction tasks."""
import copy
import gzip
import json
from pathlib import Path
import tempfile

from blind_release import ARCHIVE, HERE, OUT, RELEASE, dump, save, sha
from evidence import restore_members
from project import checked_call, edits
from record import episode
from suite import contract, files, ref
from tinker_multimodal import repo_snapshot
from tinker_multimodal.repo_artifact import publish
from tinker_multimodal.transform_cli import verify

DEST = OUT / "blind-interactive"
MODULE = "engine/renderer.mjs"


def submit(row, directory, operations, artifact):
    with episode(row, directory) as env:
        checked_call(env, "repo.edit", {"edits": operations})
        if not checked_call(env, "repo.run_test", {})["passed"]:
            raise ValueError(f"{row['id']}: native public comparison failed")
        result = env.step("Submit the verified target workspace.")
        if not result.passed or result.metrics.get("artifact") != artifact:
            raise ValueError(f"{row['id']}: concealed comparison or artifact identity failed")


def main():
    raw = ARCHIVE.read_bytes()
    receipt = json.loads((HERE / "blind-observed.json").read_bytes())
    if receipt["archive_sha256"] != sha(raw):
        raise ValueError("the archived teacher differs from the qualified release")
    bundle = json.loads(gzip.decompress(raw))
    state, whole = bundle["state"], bundle["row"]
    if whole["split"] != "train":
        raise ValueError("expected the archived training task")
    ver = whole["verifier"]
    cases = ver["public_cases"] + ver["private_cases"]
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        restore_members(root, bundle)
        target = root / "target"
        repo_snapshot.restore(target, root / "trees", state["sealed"])
        artifact = publish(target, root / "artifacts", **ver["target_contract"])
        if artifact != receipt["replay"]["artifact"]:
            raise ValueError("the reconstructed teacher has a different artifact")
        with episode(whole, root) as env:
            tree = repo_snapshot.snapshot(env._require_ws() / "src", root / "trees")
        if tree != state["source"]:
            raise ValueError("the archived task has a different source tree")
        sources = {digest: path for path, _, kind, digest in
                   repo_snapshot.load_json(root / "trees", tree) if kind == "file"}
        operations = edits(root, sources, state["initial"], state["sealed"])
        submit(whole, root, operations, artifact)

        rung = copy.deepcopy(whole)
        rung["id"] = rung["task_id"] = "mustache/chevron-to-javascript/source-faithful/renderer-module/train"
        rung["parent_task_id"] = whole["id"]
        rung["prompt"] += (
            "\nRestore the missing engine/renderer.mjs in the supplied target starter. "
            "Keep the CLI adapter, tokenizer, data helpers, and source notice from the starter."
        )
        starter = {
            path.relative_to(target).as_posix(): path.read_text(encoding="utf-8")
            for path in target.rglob("*")
            if path.is_file() and path.relative_to(target).as_posix() != MODULE
        }
        rung["verifier"].update(target_starter_files=starter, target_edit_files=[MODULE])
        module_edits = [op for op in operations if op["file"] == "dst://" + MODULE]
        if len(module_edits) != 1:
            raise ValueError("expected one recorded renderer edit")
        submit(rung, root, module_edits, artifact)

        studies = json.loads((OUT / "native.json").read_bytes())["outputs"]
        source, alternate = studies["chevron"], studies["mustache.js"]
        divergence = {}
        alternative = root / "alternative"
        for name, body in files("mustache.js").items():
            path = alternative / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8")
        wrong = publish(alternative, root / "artifacts", **contract("mustache.js"))
        for case in cases:
            queries = [q for q in case["authored_queries"] if source[q] != alternate[q]]
            if queries:
                result = verify(root / "artifacts", wrong, [case])
                if result.get("mismatch") != ["world_sha256"] or result["passed"]:
                    raise ValueError(f"{case['id']}: independent Mustache.js did not reproduce the world contrast")
                divergence[case["id"]] = {"queries": queries, "reason": result["reason"],
                                          "mismatch": result["mismatch"]}
        if not divergence:
            raise ValueError("expected a native engine-specific contrast")

    data = b"".join(dump(row) + b"\n" for row in (whole, rung))
    path = "mustache-course/blind-interactive/train.jsonl"
    inventory = "native-multifile-chevron-interactive"
    teacher_registry = json.loads((RELEASE / "registry.json").read_bytes())
    report = {
        "training": {"interactive": 2},
        "exports": {"interactive": sha(data)},
        "archive_sha256": sha(raw),
        "artifact": artifact,
        "verified_tasks": [row["id"] for row in (whole, rung)],
        "train_queries_per_task": receipt["train_queries"],
        "world_divergence_control": {"engine": ref("mustache.js"), "rejected_batches": divergence},
    }
    registry = {
        "inventory_entry": {
            "id": inventory, "operator": "transpile", "evidence": "native_reference",
            "path": "mustache-course/blind-interactive/report.json",
            "select": ["training", "exports", "artifact", "train_queries_per_task"],
            "row_sha256": {path: ["exports", "interactive"]}, "rows": [path],
            "supporting_notices": teacher_registry["inventory_entry"]["supporting_notices"],
        },
        "sources": [{"path": path, "inventory": inventory, "pool": "visual_loop_sources"}],
    }
    save(DEST / "train.jsonl", data)
    save(DEST / "registry.json", dump(registry) + b"\n")
    for path in (DEST / "report.json", HERE / "blind-interactive-observed.json"):
        save(path, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    print(json.dumps({"interactive_sha256": sha(data), "native_contrast_batches": len(divergence)}))


if __name__ == "__main__":
    main()
