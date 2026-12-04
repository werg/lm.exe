"""Reproject the seven sealed Sol targets as bounded edits and regrade them natively."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ordinary_ports"))
from cohort import HERE as ORDINARY
from cohort import RECEIPT, ROOT, digest, read, task_row, write_rows
from evidence import restore_members
from project import checked_call, edits, public_view, validate_public_history
from record import episode, save
from tinker_multimodal import repo_snapshot
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.repo_artifact import checkout
from tinker_multimodal.transform_env import STRUCTURAL_FIELDS, STRUCTURAL_GUIDE
from tinker_multimodal.writing_packet import install_prompt

BASE = "shell-write-feedback-check/bounded-sol"
INVENTORY = "verified-sol-bounded-shell-ports"
ACTION_LIMIT = 1750
CONTEXT_LIMIT = 65536
GUIDE = (
    "Keep each repository action within 1750 rendered tokens. Build large text files in line ranges. "
    "End an incomplete file with a unique temporary marker line, replace that marker with the next "
    "range and a marker if needed, and remove the marker in the final replacement. "
    "Complete all target files before running the native public verifier."
)


class Renderer:
    def __init__(self):
        from tinker_cookbook import model_info, renderers, tokenizer_utils
        from tinker_js.likelihood_opsd_rl import resolve_thinking_token_ids

        config = read(ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json")
        self.model, self.effort = config["model"], config["effort"]
        tokenizer = tokenizer_utils.get_tokenizer(self.model)
        self.renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(self.model), tokenizer)
        self.mode = renderers.TrainOnWhat.CUSTOMIZED
        self.thinking = resolve_thinking_token_ids(self.renderer, tokenizer)

    def action_size(self, action):
        _, weights = self.renderer.build_supervised_example([
            {"role": "user", "content": "Edit the target."},
            {"role": "assistant", "content": action},
        ], effort=0.0)
        return int((weights > 0).sum())

    def verify(self, row, *, action_limit=ACTION_LIMIT):
        from tinker_js.likelihood_opsd_rl import extract_turn_targets_from_row
        from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

        turns = extract_turn_targets_from_row(
            self.renderer, row, self.thinking, max_ctx=CONTEXT_LIMIT, effort=self.effort,
        )
        messages = row["messages"]
        supervised = {i for i, msg in enumerate(messages)
                      if msg["role"] == "assistant" and msg.get("trainable") is not False}
        if not supervised or {turn["message_index"] for turn in turns} != supervised:
            raise ValueError(f"{row['id']}: OPSD action positions diverged")
        sizes = {turn["message_index"]: len(turn["target_action_tokens"]) for turn in turns}
        if action_limit is not None and max(sizes.values()) > action_limit:
            raise ValueError(f"{row['id']}: rendered action exceeds {action_limit} tokens: {sizes}")
        if any(turn["teacher_thinking_prompt_mi"] is None for turn in turns):
            raise ValueError(f"{row['id']}: an action lost its privileged context")

        def render(example):
            (datum,), length = build_multimodal_sft_datums(
                self.renderer, self.mode, example, max_ctx=CONTEXT_LIMIT, effort=self.effort, repo_root=ROOT,
            )
            return {i for i, value in enumerate(datum.loss_fn_inputs["weights"].data) if value > 0}, length

        positive, length = render(row)
        expected = set()
        for index in sorted(supervised):
            probe = {**row, "messages": [
                {**msg, "trainable": i == index} if msg["role"] == "assistant" else msg
                for i, msg in enumerate(messages)
            ]}
            span, _ = render(probe)
            if not span or expected & span:
                raise ValueError(f"{row['id']}: invalid SFT span at message {index}")
            expected.update(span)
        if positive != expected:
            raise ValueError(f"{row['id']}: SFT loss positions diverged")
        return {"sft_context_tokens": length, "sft_loss_tokens": len(positive), "opsd_action_tokens": sizes,
                "opsd_max_context_tokens": max(turn["teacher_thinking_prompt_mi"].length
                                               + len(turn["target_action_tokens"]) + 128 for turn in turns)}


def edit_call(operations):
    return format_tool_call("repo.edit", {"edits": operations})


def split_write(edit, fits):
    """Replace a unique temporary marker with consecutive line ranges."""
    text = edit.get("content")
    if text is None:
        raise ValueError(f"{edit['file']}: oversized non-text operation")
    marker = "\n__temporary_append__\n"
    if marker in text or "\r" in text:
        raise ValueError(f"{edit['file']}: text is unsuitable for exact marker replacement")
    lines = text.splitlines(keepends=True)
    offset = 0
    while offset < len(lines):
        def operation(end):
            chunk = "".join(lines[offset:end]) + (marker if end < len(lines) else "")
            if offset == 0:
                return {**edit, "content": chunk}
            return {"file": edit["file"], "old": marker, "new": chunk}

        low, high = offset + 1, len(lines)
        best = offset
        while low <= high:
            middle = (low + high) // 2
            if fits([operation(middle)]):
                best = middle
                low = middle + 1
            else:
                high = middle - 1
        if best == offset:
            raise ValueError(f"{edit['file']}: line {offset + 1} exceeds the action limit")
        yield operation(best)
        offset = best


def batches(operations, fits):
    batch = []
    for edit in operations:
        pieces = [edit] if fits([edit]) else split_write(edit, fits)
        for piece in pieces:
            if batch and not fits([*batch, piece]):
                yield batch
                batch = []
            batch.append(piece)
    if batch:
        yield batch


def replay(item, runs, renderer, teacher):
    archive = ORDINARY / item["archive"]
    if digest(archive) != item["history_sha256"]:
        raise ValueError(f"{archive}: changed archive")
    bundle = json.loads(gzip.decompress(archive.read_bytes()))
    state = bundle["state"]
    row = task_row(item, runs)
    if (row["oss_commit"] != item["source_revision"] or state["task"] != row["id"]
            or state["sealed"] != item["target_tree"]):
        raise ValueError("the archive belongs to another task, revision or artifact")
    validate_public_history(state)
    writes = [event for event in state["events"] if event["before"] != event["after"]]
    if (len(writes) != 1 or writes[0]["before"] != state["initial"] or writes[0]["after"] != state["sealed"]
            or [event.get("public", {}).get("passed") for event in writes] != [True]
            or item["public_after_writes"] != [True]):
        raise ValueError("this projection expects one recorded first-pass write")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        restore_members(root, bundle)
        with episode(row, root) as env:
            workspace = env._require_ws()
            src = repo_snapshot.snapshot(workspace / "src", root / "trees")
            if src != state["source"] or repo_snapshot.snapshot(workspace / "dst") != state["initial"]:
                raise ValueError("protected source or initial target changed")
            sources = {sha: path for path, _, kind, sha in repo_snapshot.load_json(root / "trees", src)
                       if kind == "file"}
            operations = edits(root, sources, state["initial"], state["sealed"])
            if not state["complete_writing_context"]:
                raise ValueError("the archive has a different student source context")
            install_prompt(env, row, "incremental")
            if any(STRUCTURAL_FIELDS & edit.keys() for edit in operations):
                env.messages[0]["content"] += STRUCTURAL_GUIDE
            env.messages[0]["content"] += "\n" + state["instruction"] + "\n" + GUIDE
            old_tokens = renderer.action_size(edit_call(operations))
            edit_count = 0
            for batch in batches(operations, lambda group: renderer.action_size(edit_call(group)) <= ACTION_LIMIT):
                checked_call(env, "repo.edit", {"edits": batch})
                edit_count += 1
            if repo_snapshot.snapshot(workspace / "dst") != state["sealed"]:
                raise ValueError("bounded edits changed the sealed tree")
            public = checked_call(env, "repo.run_test", {})
            if public_view(public) != writes[0]["public"]:
                raise ValueError("native public feedback differs from recorded verification")
            env.messages[-1]["content"] = json.dumps({k: v for k, v in public.items() if k != "run_seconds"}, sort_keys=True)
            verdict = env.step("Submit the verified target workspace.")
            artifact = verdict.metrics.get("artifact", {})
            if (not verdict.passed or not verdict.metrics.get("submitted_final")
                    or artifact.get("artifact_id") != item["artifact"]):
                raise ValueError("concealed grading or final artifact differs")
            with checkout(env.store, artifact["artifact_id"]) as (_, restored):
                if repo_snapshot.snapshot(restored) != state["sealed"]:
                    raise ValueError("published tree differs from the original sealed tree")
            if repo_snapshot.snapshot(workspace / "src") != src:
                raise ValueError("protected source changed during replay")
            messages = [{**msg, "trainable": True} if msg["role"] == "assistant" else msg for msg in env.messages]

    example = {key: row[key] for key in ("split", "language", "oss_repo", "oss_commit", "oss_license",
                                        "source_language", "target_oss_repo", "target_oss_commit",
                                        "target_oss_license", "provenance") if key in row}
    example.update(
        id=row["id"] + "/shell-bounded-incremental", task_id=row["id"], artifact=artifact,
        artifact_id=item["artifact"], view="bounded_incremental", passed=True,
        source="native_verified_shell_effect_reconstruction", parent_view_id=row["id"] + "/shell-incremental",
        artifact_teacher_model=teacher, teacher_history_sha256=item["history_sha256"],
        mechanistic_trace=(
            "A Sol teacher's single shell write passed the native public verifier. "
            f"This offline reconstruction projects its sealed target into {edit_count} bounded repository edits. "
            "The public observations and artifact identity are verified after the last edit."
        ), messages=messages,
    )
    metrics = renderer.verify(example)
    sizes = metrics.pop("opsd_action_tokens")
    return example, {**metrics, "task": row["id"], "history_sha256": item["history_sha256"],
                     "artifact_id": item["artifact"], "tree_sha256": state["sealed"],
                     "original_edit_tokens": old_tokens, "edit_actions": edit_count,
                     "action_tokens": list(sizes.values()),
                     "public_batches": item["public_batches"], "concealed_batches": item["concealed_batches"],
                     "observed_failed_public_checks": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / BASE)
    parser.add_argument("--record", action="store_true", help="Update the checked-in reproducibility receipt.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    renderer = Renderer()
    archive_index = read(RECEIPT)
    rows, tasks, failures = [], [], {}
    for item in archive_index["tasks"]:
        try:
            view, report = replay(item, args.runs, renderer, archive_index["teacher"])
            rows.append(view)
            tasks.append(report)
            print(item["task"], report["edit_actions"], max(report["action_tokens"]), flush=True)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            failures[item["task"]] = str(error)
            print(item["task"], error, flush=True)
    if failures:
        write_rows(args.out / "partial.jsonl", rows)
        save(args.out / "failures.json", failures)
        raise SystemExit("bounded replay did not qualify every task")

    with tempfile.TemporaryDirectory() as work:
        shard = Path(work) / "train.jsonl"
        write_rows(shard, rows)
        report = {"exports": {"teacher": digest(shard)}, "original_cohort_receipt_sha256": digest(RECEIPT),
                  "rows": len(rows), "qualified_artifacts": len(tasks), "model": renderer.model,
                  "action_limit": ACTION_LIMIT, "context_limit": CONTEXT_LIMIT,
                  "max_action_tokens": max(max(task["action_tokens"]) for task in tasks),
                  "max_sft_context_tokens": max(task["sft_context_tokens"] for task in tasks),
                  "max_opsd_context_tokens": max(task["opsd_max_context_tokens"] for task in tasks),
                  "observed_recoveries": 0, "tasks": tasks,
                  "scope": "Native verified offline reconstruction of Sol-authored final artifacts."}
        receipt = HERE / "observed.json"
        if args.record:
            save(receipt, report)
        elif report != read(receipt):
            raise ValueError("independent bounded replay differs from the published receipt")
        write_rows(args.out / shard.name, rows)
    save(args.out / "report.json", report)
    name = f"{BASE}/train.jsonl"
    save(args.out / "registry.json", {
        "inventory_entry": {
            "id": INVENTORY, "operator": "transpile", "evidence": "native_reference",
            "path": f"{BASE}/report.json", "rows": [name], "row_sha256": {name: ["exports", "teacher"]},
            "select": [key for key in report if key != "tasks"],
        },
        "sources": [{"path": name, "inventory": INVENTORY, "pool": "likelihood_rl_sources",
                     "privileged_trace": True, "dedup_group": "shell-writing-view",
                     "dedup_fields": ["task_id", "artifact_id"]}],
    })


if __name__ == "__main__":
    main()
