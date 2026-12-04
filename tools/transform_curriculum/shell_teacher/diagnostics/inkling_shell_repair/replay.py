"""Reproduce the verified suffix of a blind ordinary-shell repair on a sampled Inkling target."""
import argparse
import base64
import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from campaign import with_public, write_rows
from evidence import pack, read_checked, restore_members
from project import qualification
from record import ROOT, episode, repo_snapshot, save
from sample_shell import shell_action, shell_feedback

CAMPAIGN = ROOT / "runs/shell-write-feedback-check"
OUT = CAMPAIGN / "inkling-shell-repair"
TASK = "bulk-ports/patch/js-json-patch-to-go-json-patch"
STUDENT = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
TEACHER = "gpt-6.2-sol"
STUDENT_FILES = {
    "state.json": "6ec1adb8d5297665f61bace57629d0512948c8841c434560f7639a0e7d8f6940",
    "teacher-result.json": "13766a571eaa37dfa559e8117c3b851248e46d33d5ee010c5b11a34746b656f0",
    "teacher-protocol.json": "651fd08b2ef033e029ec23e273ffe49610d7ab7025fffa8dc156f94079b92502",
}
TAKEOVER = "aabd49f33ba5169a08412a33f432af97f1fc34bbb3d0ac45bf6149ae658f80cd"
TEACHER_INSTRUCTION = (
    "Blind ordinary-agent continuation of real failed student work on a JSON patch JS→Go workload. "
    "Only read/work through `.venv-tinker/bin/python runs/shell-write-feedback-check/sol/bash.py "
    "inkling-patch-repair packet` for the public task or same command WITHOUT packet, complete Bash on stdin. "
    "CWD /home/werg/lm.exe. /src source and /public fixtures, /work is student's genuine partial Go implementation, "
    "/tmp resets each turn. No other host files, prior solutions or hidden cases. Preserve correct student work, "
    "inspect and repair from this exact state, use small complete changes and public build/verification feedback. "
    "No extra software downloads. Report when native after-write public check passes and then stop editing. "
    "We will handle concealed verification separately."
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def capture(archive):
    student = CAMPAIGN / "automatic/sessions/5753c30438ba8380320f"
    repair = CAMPAIGN / "sol/inkling-patch-repair"
    with tempfile.TemporaryDirectory() as work:
        raw = Path(work) / "repair.json.gz"
        pack(repair, raw)
        bundle = json.loads(gzip.decompress(raw.read_bytes()))
    bundle["student_files"] = {name: (student / name).read_text() for name in STUDENT_FILES}
    bundle["student_actions"] = {}
    for before in sorted(student.glob("before-*.json")):
        turn = before.stem.split("-")[1]
        sample_path = student / f"model-{turn}.private.json"
        sample = read(sample_path)
        bundle["student_actions"][turn] = {
            "before": read(before)["events"],
            "visible": sample["visible"],
            "sample_sha256": sha(sample_path.read_bytes()),
            "prompt_sha256": sample["prompt_sha256"],
            "receipt": read(student / f"action-{turn}.json"),
        }
    bundle["teacher"] = {"model": TEACHER, "instruction": TEACHER_INSTRUCTION}
    bundle["original_qualification"] = read(repair / "result.json")
    archive.write_bytes(gzip.compress(json.dumps(bundle, sort_keys=True).encode(), mtime=0))


def boundary(bundle, root):
    files = bundle["student_files"]
    if {name: sha(raw.encode()) for name, raw in files.items()} != STUDENT_FILES:
        raise ValueError("the frozen student custody record differs")
    state, result, protocol = (json.loads(files[name]) for name in STUDENT_FILES)
    prefix = state["events"]
    repaired = bundle["state"]["events"]
    if (len(prefix) != 15 or prefix != repaired[:len(prefix)] or len(repaired) != 19
            or prefix[-1]["after"] != TAKEOVER or repaired[len(prefix)]["before"] != TAKEOVER
            or result["passed"] or result["submitted"] or protocol["model"] != STUDENT
            or protocol["task"] != TASK or bundle["teacher"] != {"model": TEACHER, "instruction": TEACHER_INSTRUCTION}):
        raise ValueError("the repair does not continue the genuine stalled student")
    matched = {}
    for turn, action in bundle["student_actions"].items():
        receipt = action["receipt"]
        if receipt["kind"] != "shell":
            continue
        index = action["before"]
        if index in matched or not 0 <= index < len(prefix):
            raise ValueError("duplicate or out-of-range student event")
        event = prefix[index]
        transcript = json.loads(read_checked(root / "logs", event["transcript"]))
        command = base64.b64decode(transcript["script"], validate=True).decode()
        if (shell_action(action["visible"]) != {"shell": command}
                or shell_feedback(transcript, event) != receipt["feedback"]
                or json.loads(receipt["visible_feedback"]) != receipt["feedback"]
                or action["prompt_sha256"] != result["actions"][int(turn)]["prompt_sha256"]
                or result["actions"][int(turn)]["action"] != "shell"):
            raise ValueError(f"the projected student event does not match sampled turn {turn}")
        matched[index] = int(turn)
    if sorted(matched) != list(range(len(prefix))):
        raise ValueError("some recorded student events have no sampled action")
    for event in repaired[len(prefix):]:
        read_checked(root / "logs", event["transcript"])
    return matched


def replay(bundle, rows, archive_sha):
    state = bundle["state"]
    with rows.open() as stream:
        source, = [r for r in map(json.loads, stream) if r["id"] == TASK and r["split"] == "train"]
    protocol = json.loads(bundle["student_files"]["teacher-protocol.json"])
    if sha(json.dumps(source, ensure_ascii=False, sort_keys=True).encode()) != protocol["row_sha256"]:
        raise ValueError("the verifier row differs from the original sampled task")
    row = with_public(source)
    row.update(parent_task_id=TASK, id=TASK + "/public-fixtures")
    row = json.loads(json.dumps(row, sort_keys=True))
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        restore_members(root, bundle)
        student_turns = boundary(bundle, root)
        with episode(row, root) as env:
            (env._require_ws() / "src").rename(root / "src")
        if repo_snapshot.snapshot(root / "src") != state["source"]:
            raise ValueError("pinned source tree differs")
        notice = (root / "src/LICENSE").read_bytes()
        result, views = qualification(root, row, state)
        for key in ("passed", "artifact", "tree_sha256", "private_fixture_count", "public_fixture_count",
                    "shell_steps", "changed_shell_steps"):
            if result.get(key) != bundle["original_qualification"].get(key):
                raise ValueError(f"native qualification diverged at {key}")
        if not result["passed"]:
            raise ValueError("concealed qualification failed")
        before_mask = root / "projection.jsonl"
        write_rows(before_mask, views)
        if sha(before_mask.read_bytes()) != bundle["original_qualification"]["train_sha256"]:
            raise ValueError("the canonical projection differs from the originally qualified output")
        view, _ = views

    # The canonical replay emits one edit per changed shell tree and one test per
    # public observation. The final assistant text is a harness seal. Omit it.
    messages = view["messages"]
    if messages.pop() != {"role": "assistant", "content": "Submit the verified target workspace."}:
        raise ValueError("the projection has an unexpected synthetic seal")
    index = 1
    bindings = []
    for event_index, event in enumerate(state["events"]):
        tools = []
        if event["before"] != event["after"]:
            tools.append("repo.edit")
        if "public" in event:
            tools.append("repo.run_test")
        actor = "student" if event_index in student_turns else "teacher"
        for tool in tools:
            action, observation = messages[index:index + 2]
            payload = action["content"].removeprefix("<tool_call>\n").removesuffix("\n</tool_call>")
            if action["role"] != "assistant" or observation["role"] != "tool" or json.loads(payload)["name"] != tool:
                raise ValueError("message projection differs from the event binding")
            if actor == "student":
                action["trainable"] = False
            bindings.append({"message_index": index, "event_index": event_index,
                             "actor": actor, "tool": tool, "transcript_sha256": event["transcript"],
                             **({"sample_turn": student_turns[event_index]} if actor == "student" else {})})
            index += 2
    if index != len(messages):
        raise ValueError("there are unbound projection messages")
    view.update(id=row["id"] + "/inkling-shell-repair", view="student_suffix",
                source="verified_blind_ordinary_shell_repair_projection", teacher_model=TEACHER,
                teacher_history_sha256=archive_sha, student_prefix={
                    "model": STUDENT, "events": len(student_turns), "tree_sha256": TAKEOVER,
                    "state_sha256": STUDENT_FILES["state.json"], "submitted": False,
                    "passed": False, "result_sha256": STUDENT_FILES["teacher-result.json"],
                    "protocol_sha256": STUDENT_FILES["teacher-protocol.json"],
                }, mechanistic_trace=(
                    "The student wrote two partial Go revisions and each automatic public build failed. "
                    "The teacher continued from the second revision, completed validation and the CLI entry "
                    "point in a recorded write, and the automatic public check passed."
                ))
    return view, bindings, result, notice


def loader_check(path, bindings):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_js.likelihood_opsd_rl import extract_turn_targets_from_row, resolve_thinking_token_ids
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, load_weighted_sft_pool

    row, = load_weighted_sft_pool([{"path": str(path), "sha256": sha(path.read_bytes()), "required": True}])
    tokenizer = tokenizer_utils.get_tokenizer(STUDENT)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(STUDENT), tokenizer)
    teacher = {b["message_index"] for b in bindings if b["actor"] == "teacher"}
    student = {b["message_index"] for b in bindings if b["actor"] == "student"}
    turns = extract_turn_targets_from_row(renderer, row, resolve_thinking_token_ids(renderer, tokenizer))
    if {t["message_index"] for t in turns} != teacher or any(t["teacher_thinking_prompt_mi"] is None for t in turns):
        raise ValueError("production OPSD action positions differ from the teacher suffix")

    def render(example):
        (datum,), length = build_multimodal_sft_datums(renderer, TrainOnWhat.CUSTOMIZED, example, repo_root=ROOT)
        return datum.loss_fn_inputs["weights"].data, length

    weights, length = render(row)
    positive = {i for i, weight in enumerate(weights) if weight > 0}
    expected = set()
    for message_index in sorted(student | teacher):
        probe = copy.deepcopy(row)
        for i in student | teacher:
            probe["messages"][i]["trainable"] = i == message_index
        individual, individual_length = render(probe)
        span = {i for i, weight in enumerate(individual) if weight > 0}
        # The renderer truncates after its last weighted message. Coordinates
        # before this cut stay aligned with the full example.
        if not span or individual_length > length:
            raise ValueError(f"could not locate assistant action {message_index} in production SFT")
        if message_index in student and positive & span:
            raise ValueError("student action carries loss in production SFT")
        if message_index in teacher:
            expected.update(span)
    if positive != expected:
        raise ValueError("production SFT loss positions differ from the teacher suffix")
    return {"model": STUDENT, "sft_tokens": length, "sft_loss_tokens": len(positive),
            "opsd_actions": len(turns), "opsd_action_tokens": [len(t["target_action_tokens"]) for t in turns]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--rows", type=Path, default=ROOT / "runs/bulk-ports/curriculum/train.jsonl")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    archive, receipt = HERE / "history.json.gz", HERE / "observed.json"
    if args.capture:
        capture(archive)
    history_sha = sha(archive.read_bytes())
    if not args.capture and history_sha != read(receipt)["history_sha256"]:
        raise ValueError("repair archive digest differs")
    bundle = json.loads(gzip.decompress(archive.read_bytes()))
    row, bindings, result, notice = replay(bundle, args.rows, history_sha)
    with tempfile.TemporaryDirectory() as work:
        shard = Path(work) / "train.jsonl"
        write_rows(shard, [row])
        loaders = loader_check(shard, bindings)
        report = {"history_sha256": history_sha, "exports": {"teacher": sha(shard.read_bytes())},
                  "training": {"verified_views": 1, "masked_student_actions": sum(b["actor"] == "student" for b in bindings),
                               "supervised_suffix_actions": sum(b["actor"] == "teacher" for b in bindings)},
                  "student_prefix": row["student_prefix"], "teacher_model": TEACHER,
                  "scope": "Native replay of projected shell edits and public observations with a student/teacher loss boundary.",
                  "artifact": result["artifact"], "public_fixture_count": result["public_fixture_count"],
                  "concealed_fixture_count": result["private_fixture_count"], "bindings": bindings,
                  "loaders": loaders, "task": row["task_id"]}
        if args.capture:
            save(receipt, report)
        elif report != read(receipt):
            raise ValueError("repair receipt differs from independent replay")
        args.out.mkdir(parents=True, exist_ok=True)
        write_rows(args.out / "train.jsonl", [row])
    (args.out / "LICENSE").write_bytes(notice)
    save(args.out / "report.json", report)
    prefix = args.out.resolve().relative_to(ROOT / "runs").as_posix()
    name = f"{prefix}/train.jsonl"
    save(args.out / "registry.json", {
        "inventory_entry": {
            "id": "inkling-shell-repair", "operator": "transpile", "evidence": "development_model",
            "path": f"{prefix}/report.json", "rows": [name],
            "select": ["exports", "training", "student_prefix", "artifact", "loaders", "scope"],
            "row_sha256": {name: ["exports", "teacher"]},
            "supporting_notices": [{
                "repo": row["oss_repo"], "revision": row["oss_commit"], "license": row["oss_license"],
                "path": "LICENSE", "sha256": sha(notice), "runs_copy": f"{prefix}/LICENSE",
            }],
        },
        "sources": [{"path": name, "inventory": "inkling-shell-repair",
                     "pool": "likelihood_rl_sources", "privileged_trace": True}],
    })
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
