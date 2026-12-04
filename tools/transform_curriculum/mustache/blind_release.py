"""Reproduce the ordinary-shell Chevron repair and publish its verified writing views."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import tempfile

from ports import row as port_row
from suite import HERE, OUT, ROOT, blob, dump, ref, samples, save, sha

sys.path.insert(0, str(HERE.parent / "shell_teacher"))
from evidence import pack, restore_members
from project import qualification
from record import episode
from tinker_multimodal import repo_snapshot
from tinker_multimodal.repo_artifact import publish
from tinker_multimodal.transform_cli import verify

RELEASE = OUT / "blind-release"
ARCHIVE = HERE / "blind-teacher.json.gz"
TASK = "mustache/chevron-to-javascript/source-faithful/train/public-repair/public-fixtures"


def archive_session(session):
    train = json.loads((session / "row.private.json").read_bytes())
    if train["id"] != TASK or train["split"] != "train":
        raise ValueError("unexpected repair task")
    with tempfile.TemporaryDirectory() as directory:
        packed = Path(directory) / "teacher.json.gz"
        pack(session, packed)
        bundle = json.loads(gzip.decompress(packed.read_bytes()))
    bundle["row"] = train
    bundle["training_sha256"] = json.loads((session / "result.json").read_bytes())["train_sha256"]
    save(ARCHIVE, gzip.compress(dump(bundle), mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-session", type=Path)
    args = parser.parse_args()
    if args.archive_session:
        archive_session(args.archive_session)
    raw = ARCHIVE.read_bytes()
    bundle = json.loads(gzip.decompress(raw))
    state, train = bundle["state"], bundle["row"]
    native = json.loads((OUT / "checks/chevron.json").read_bytes())["outputs"]
    held = port_row(samples(), "dev", {"chevron": native}, "chevron", "javascript", True)
    held_verifier = held["verifier"]
    held_cases = held_verifier["public_cases"] + held_verifier["private_cases"]
    panel_sha = sha(dump(held_cases))
    observed = HERE / "blind-observed.json"
    if observed.is_file() and json.loads(observed.read_bytes())["held_panel_sha256"] != panel_sha:
        raise ValueError("the frozen held panel has drifted")
    train_cases = train["verifier"]["public_cases"] + train["verifier"]["private_cases"]
    if {q for c in held_cases for q in c["authored_queries"]} & {
        q for c in train_cases for q in c["authored_queries"]
    }:
        raise ValueError("a held query overlaps the repair task")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        restore_members(root, bundle)
        work = root / "work"
        repo_snapshot.restore(work, root / "trees", state["sealed"])
        with episode(train, root) as env:
            (env._require_ws() / "src").rename(root / "src")
        if repo_snapshot.snapshot(root / "src") != state["source"]:
            raise ValueError("source tree drift")
        replay, views = qualification(root, train, state)
        if not replay["passed"] or {v["view"] for v in views} != {"incremental", "one_shot"}:
            raise ValueError(replay)
        store = root / "artifacts"
        artifact = publish(work, store, **held_verifier["target_contract"])
        if artifact != replay["artifact"]:
            raise ValueError("the held submission differs from the training artifact")
        held_report = {}
        for case in held_cases:
            verdict = verify(store, artifact, [case])
            held_report[case["id"]] = {
                "queries": len(case["authored_queries"]),
                **{k: verdict[k] for k in ("passed", "reason", "mismatch") if k in verdict},
            }
        modules = ["engine/tokenizer.mjs", "engine/renderer.mjs", "engine/data.mjs"]
        controls = {}
        for name in modules:
            path = work / name
            moved = root / path.name
            path.rename(moved)
            try:
                broken = publish(work, store, **held_verifier["target_contract"])
                verdict = verify(store, broken, train["verifier"]["public_cases"][:1])
                controls[name] = {k: verdict[k] for k in ("passed", "reason", "mismatch") if k in verdict}
            finally:
                moved.rename(path)
        if any(c["passed"] for c in controls.values()):
            raise ValueError("a required-module control unexpectedly passed")
        if (work / "source-notices/LICENSE").read_bytes() != blob("chevron", "LICENSE"):
            raise ValueError("the target source notice differs from the pinned upstream license")

    data = "".join(json.dumps(view, sort_keys=True, ensure_ascii=True) + "\n" for view in views).encode()
    if sha(data) != bundle["training_sha256"]:
        raise ValueError("the reproduced training rows differ from the sealed recorder export")
    name = "mustache-course/blind-release/teacher.jsonl"
    inventory = "native-multifile-chevron-shell-teacher"
    notices = []
    for project in ("chevron", "spec"):
        notice = blob(project, "LICENSE")
        path = RELEASE / "train-notices" / sha(notice)
        save(path, notice)
        notices.append({**ref(project), "path": "LICENSE", "sha256": sha(notice),
                        "runs_copy": path.relative_to(ROOT / "runs").as_posix()})
    report = {
        "training": {"teacher": len(views)},
        "exports": {"teacher": sha(data)},
        "archive_sha256": sha(raw),
        "replay": replay,
        "public_feedback": [e["public"] for e in state["events"] if e["kind"] == "public"],
        "train_queries": {key: sum(len(case["authored_queries"]) for case in train["verifier"][key])
                          for key in ("public_cases", "private_cases")},
        "held_panel_sha256": panel_sha,
        "held": held_report,
        "removed_module_controls": controls,
    }
    registry = {
        "inventory_entry": {
            "id": inventory, "operator": "transpile", "evidence": "native_reference",
            "path": "mustache-course/blind-release/report.json",
            "select": ["training", "exports", "replay", "train_queries"],
            "row_sha256": {name: ["exports", "teacher"]}, "rows": [name],
            "supporting_notices": notices,
        },
        "sources": [{"path": name, "inventory": inventory, "pool": "likelihood_rl_sources",
                     "privileged_trace": True}],
    }
    save(RELEASE / "teacher.jsonl", data)
    save(RELEASE / "registry.json", dump(registry) + b"\n")
    for path in (RELEASE / "report.json", HERE / "blind-observed.json"):
        save(path, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    print(json.dumps({"teacher_sha256": sha(data), "held": held_report, "controls": controls}, sort_keys=True))


if __name__ == "__main__":
    main()
