"""Replay a recorded Sol repair of the failed Inkling mawk port."""
import argparse
import base64
import difflib
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

from replay import (ACTION_LIMIT, HERE, RECEIPT, ROOT, Renderer, checkout, checked_call, digest,
                    edits, episode, install_prompt, public_view, read, repo_snapshot, restore_members,
                    save, task_row, validate_public_history, write_rows)
from evidence import pack, read_checked
from sample_shell import shell_action, shell_feedback

CAMPAIGN = ROOT / "runs/shell-write-feedback-check"
BASE = "shell-write-feedback-check/inkling-mawk-repair"
INVENTORY = "inkling-mawk-shell-repair"
TASK = "w53-mawk-snapshots-0"
STUDENT = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
TEACHER = "gpt-6.2-sol"
PREFIX = "5cfda1a43f32feef4c93172fca36d5d1f9a5e33c27db846d549a1a1293147150"
STUDENT_FILES = {
    "state.json": "6b28f7d98b0d96d5e195f57763b0497d74f1c5c458e090ab836f4020f71f329e",
    "teacher-protocol.json": "952c64940f08b5d31068a0352b119a400a8da566326f656a1e40d61213cbfdf3",
    "teacher-result.json": "2a4341b65bf035f587294b7251b32a06937b3e1027a2f5b06982052bfb2ccdee",
}
ROW_SHA256 = "651ab7f33661a3fd0d4e23f72bb98c8a6b788ad196fe8bcde54ef4174ec7ed30"


def capture(archive):
    student = CAMPAIGN / "manual/sessions/753add47c6343963b779"
    teacher = CAMPAIGN / "sol/inkling-mawk-repair"
    if digest(student / "row.private.json") != ROW_SHA256:
        raise ValueError("the sampled row differs from the released faulty mawk artifact")
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "raw.json.gz"
        pack(teacher, path)
        bundle = json.loads(gzip.decompress(path.read_bytes()))
    bundle["student_files"] = {name: (student / name).read_text() for name in STUDENT_FILES}
    state = json.loads(bundle["student_files"]["state.json"])
    actions = {}
    for before in sorted(student.glob("before-*.json")):
        turn = before.stem.split("-")[1]
        index = read(before)["events"]
        if index >= len(state["events"]):
            continue
        receipt = read(student / f"action-{turn}.json")
        if receipt["kind"] == "shell":
            path = student / f"model-{turn}.private.json"
            if str(index) in actions:
                raise ValueError("multiple sampled turns map to the same student event")
            actions[str(index)] = {"turn": int(turn), "visible": read(path)["visible"],
                                   "sample_sha256": digest(path), "receipt": receipt}
    bundle["student_actions"] = actions
    bundle["original_qualification"] = read(teacher / "result.json")
    archive.write_bytes(gzip.compress(json.dumps(bundle, sort_keys=True).encode(), mtime=0))


def boundary(bundle, root):
    files = bundle["student_files"]
    if {name: hashlib.sha256(raw.encode()).hexdigest() for name, raw in files.items()} != STUDENT_FILES:
        raise ValueError("the original student custody record differs")
    state, protocol, result = (json.loads(files[name]) for name in STUDENT_FILES)
    events = state["events"]
    combined = bundle["state"]["events"]
    split = len(events)
    if (combined[:split] != events or events[-1]["after"] != PREFIX or result["submitted"]
            or result["passed"] or protocol["model"] != STUDENT or protocol["task"] != TASK):
        raise ValueError("repair does not continue the recorded Inkling workspace")
    if set(bundle["student_actions"]) != {str(index) for index in range(split)}:
        raise ValueError("the record omits original student commands")
    for index, event in enumerate(events):
        action = bundle["student_actions"][str(index)]
        transcript = json.loads(read_checked(root / "logs", event["transcript"]))
        command = base64.b64decode(transcript["script"], validate=True).decode()
        if (shell_action(action["visible"]) != {"shell": command}
                or shell_feedback(transcript, event) != action["receipt"]["feedback"]):
            raise ValueError(f"the projected student action {index} differs from its original sample")
    recovery = combined[split:]
    if ([e["kind"] for e in recovery] != ["public", "shell", "shell", "public"]
            or recovery[0]["before"] != PREFIX or recovery[0]["public"].get("passed") is not False
            or recovery[1]["before"] != recovery[1]["after"]
            or recovery[2]["before"] == recovery[2]["after"]
            or recovery[3]["public"].get("passed") is not True):
        raise ValueError("expected recorded native rejection, inspection, changing write and public pass")
    return split


def localized_replacement(root, event, operations):
    if len(operations) != 1 or operations[0]["file"] != "dst://main.c":
        raise ValueError("the recorded repair must change only main.c")
    _, _, _, sha = next(record for record in repo_snapshot.load_json(root / "trees", event["before"])
                        if record[0] == "main.c")
    before = read_checked(root / "trees", sha).decode().splitlines(keepends=True)
    after = operations[0]["content"].splitlines(keepends=True)
    (change,) = [(i, j, k, end) for tag, i, j, k, end
                 in difflib.SequenceMatcher(a=before, b=after, autojunk=False).get_opcodes() if tag != "equal"]
    i, j, k, end = change
    old = "".join(before[i:j])
    if not old or "".join(before).count(old) != 1:
        raise ValueError("recorded replacement is ambiguous")
    return {"file": "dst://main.c", "old": old, "new": "".join(after[k:end])}


def replay(bundle, runs, history, renderer):
    item, = [item for item in read(RECEIPT)["tasks"] if item["task"] == TASK]
    row = task_row(item, runs)
    state = bundle["state"]
    validate_public_history(state)
    if row["id"] != state["task"] or row["oss_commit"] != item["source_revision"]:
        raise ValueError("student task or source revision changed")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        restore_members(root, bundle)
        split = boundary(bundle, root)
        with episode(row, root) as env:
            workspace = env._require_ws()
            src = repo_snapshot.snapshot(workspace / "src", root / "trees")
            if src != state["source"]:
                raise ValueError("protected source changed")
            notice = (workspace / "src/COPYING").read_bytes()
            sources = {sha: path for path, _, kind, sha in repo_snapshot.load_json(root / "trees", src)
                       if kind == "file"}
            install_prompt(env, row, "incremental")
            env.messages[0]["content"] += "\n" + state["instruction"]
            bindings = []
            for index, event in enumerate(state["events"]):
                if repo_snapshot.snapshot(workspace / "dst") != event["before"]:
                    raise ValueError(f"repair replay diverged before shell event {index}")
                is_student = index < split
                message_index = len(env.messages)
                if event["before"] != event["after"]:
                    tool = "repo.edit"
                    operations = edits(root, sources, event["before"], event["after"])
                    if not is_student:
                        operations = [localized_replacement(root, event, operations)]
                    checked_call(env, tool, {"edits": operations})
                elif "public" in event:
                    tool = "repo.run_test"
                    observation = checked_call(env, tool, {})
                    if event["public"] != public_view(observation):
                        raise ValueError("native public observation changed")
                    env.messages[-1]["content"] = json.dumps(
                        {k: v for k, v in observation.items() if k != "run_seconds"}, sort_keys=True,
                    )
                else:
                    continue
                if repo_snapshot.snapshot(workspace / "dst") != event["after"]:
                    raise ValueError(f"repair replay diverged after shell event {index}")
                env.messages[message_index]["trainable"] = not is_student
                binding = {"message_index": message_index, "event_index": index, "tool": tool,
                           "actor": "student" if is_student else "teacher"}
                if is_student:
                    binding["sample_turn"] = bundle["student_actions"][str(index)]["turn"]
                if "transcript" in event:
                    binding["transcript_sha256"] = event["transcript"]
                bindings.append(binding)
            messages = list(env.messages)
            verdict = env.step("Submit the verified target workspace.")
            artifact = verdict.metrics.get("artifact", {})
            if (not verdict.passed or not verdict.metrics.get("submitted_final")
                    or artifact != bundle["original_qualification"]["artifact"]
                    or artifact["artifact_id"] == item["artifact"]):
                raise ValueError("concealed verification or independent repair artifact diverged")
            with checkout(env.store, artifact["artifact_id"]) as (_, restored):
                if repo_snapshot.snapshot(restored) != state["sealed"]:
                    raise ValueError("published tree differs from the recorded repaired target")

    prefix = {"model": STUDENT, "events": split, "tree_sha256": PREFIX,
              "state_sha256": STUDENT_FILES["state.json"], "submitted": False, "passed": False,
              "result_sha256": STUDENT_FILES["teacher-result.json"], "protocol_sha256": STUDENT_FILES["teacher-protocol.json"],
              "row_sha256": ROW_SHA256}
    output = {key: row[key] for key in ("split", "language", "oss_repo", "oss_commit", "oss_license",
                                       "source_language", "provenance") if key in row}
    output.update(
        id=row["id"] + "/inkling-mawk-shell-repair", task_id=row["id"], artifact=artifact,
        artifact_id=artifact["artifact_id"], view="student_suffix", passed=True, student_prefix=prefix,
        source="verified_ordinary_shell_repair_projection", teacher_model=TEACHER, teacher_history_sha256=history,
        mechanistic_trace=(
            "Native public verification of the recorded Inkling target first disagreed on stdout. "
            "The teacher inspected the pinned AWK workload and the student's C. The AWK branch prints "
            "literal ($0) and continues processing the suffix. A recorded localized edit makes the "
            "student loop follow that behavior. The same public panel then passed."
        ), messages=messages,
    )
    metrics = renderer.verify(output)
    metrics["opsd_action_tokens"] = list(metrics["opsd_action_tokens"].values())
    return output, notice, {
        "history_sha256": history, "student_prefix": prefix, "teacher_model": TEACHER,
        "public_feedback": [e["public"] for e in state["events"][split:] if "public" in e],
        "native_batches": {"public": len(row["verifier"]["public_cases"]),
                           "concealed": len(row["verifier"]["private_cases"])},
        "training": {"rows": 1, "masked_student_actions": sum(b["actor"] == "student" for b in bindings),
                     "supervised_teacher_actions": sum(b["actor"] == "teacher" for b in bindings)},
        "bindings": bindings, "loaders": metrics, "artifact": artifact, "action_limit": ACTION_LIMIT,
        "scope": "Native verified recorded ordinary-shell correction from the failed Inkling mawk artifact.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true", help="Freeze the original local repair session.")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / BASE)
    args = parser.parse_args()
    archive, receipt = HERE / "mawk-history.json.gz", HERE / "mawk-observed.json"
    if args.capture:
        capture(archive)
    history = digest(archive)
    if not args.capture and history != read(receipt)["history_sha256"]:
        raise ValueError("repair archive digest differs")
    bundle = json.loads(gzip.decompress(archive.read_bytes()))
    row, notice, report = replay(bundle, args.runs, history, Renderer())
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        shard = Path(work) / "train.jsonl"
        write_rows(shard, [row])
        report["exports"] = {"teacher": digest(shard)}
        if args.capture:
            save(receipt, report)
        elif report != read(receipt):
            raise ValueError("independent repair replay differs from the published receipt")
        write_rows(args.out / shard.name, [row])
    (args.out / "LICENSE").write_bytes(notice)
    save(args.out / "report.json", report)
    name = f"{BASE}/train.jsonl"
    save(args.out / "registry.json", {
        "inventory_entry": {
            "id": INVENTORY, "operator": "transpile", "evidence": "development_model",
            "path": f"{BASE}/report.json", "rows": [name], "row_sha256": {name: ["exports", "teacher"]},
            "select": ["exports", "training", "student_prefix", "artifact", "loaders", "scope"],
            "supporting_notices": [{"repo": row["oss_repo"], "revision": row["oss_commit"],
                                    "license": row["oss_license"], "path": "COPYING",
                                    "sha256": digest(args.out / "LICENSE"), "runs_copy": f"{BASE}/LICENSE"}],
        },
        "sources": [{"path": name, "inventory": INVENTORY, "pool": "likelihood_rl_sources", "privileged_trace": True}],
    })


if __name__ == "__main__":
    main()
