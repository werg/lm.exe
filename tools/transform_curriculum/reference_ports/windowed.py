"""Reconstruct the two oversized reference teachers with real bounded edit windows."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

import collect as c
from tools.transform_curriculum.window_teacher.replay_windows import (
    episode, qualify, require_byte_exact, stable_observations, tool,
)
from tinker_multimodal import repo_snapshot
from tinker_multimodal.repo_artifact import checkout
from tinker_multimodal.transform_cli import verify

OUTPUT = c.ROOT / "runs/reference-port-windows"
RELEASES = ("reference-oss-ports", "reference-reciprocal-ports")
BUDGET = 24000
MARKER = "\n/* Reference replay continues in the next window. */\n"


def staged_edit(edit):
    body = edit.get("content")
    if body is None or len(c.encode(edit)) <= BUDGET:
        yield edit
        return
    if MARKER in body:
        raise ValueError(f"{edit['file']}: continuation marker collides with target")
    # Keep one unique anchor until the final ordinary replace removes it.
    chunks = [body[start:start + 8000] for start in range(0, len(body), 8000)]
    yield {**edit, "content": chunks[0] + MARKER}
    for index, chunk in enumerate(chunks[1:], 1):
        yield {"file": edit["file"], "old": MARKER,
               "new": chunk + (MARKER if index < len(chunks) - 1 else "")}


def groups(edits):
    group, size = [], 0
    for edit in edits:
        for action in staged_edit(edit):
            payload = len(c.encode(action))
            if group and (size + payload > BUDGET or any(prior["file"] == action["file"] for prior in group)):
                yield group
                group, size = [], 0
            group.append(action)
            size += payload
    if group:
        yield group


def reconstruct(task, original, release, artifacts):
    reads, edits = [], []
    for msg in original["messages"]:
        content = msg.get("content")
        if msg["role"] != "assistant" or not isinstance(content, str) or not content.startswith("<tool_call>"):
            continue
        call = json.loads(content.split("\n", 1)[1].rsplit("\n", 1)[0])
        if call["name"] == "repo.read":
            reads.append(call["arguments"])
        elif call["name"] == "repo.edit":
            edits.extend(call["arguments"]["edits"])
    verifier = task["verifier"]
    solution = {
        edit["file"].removeprefix("dst://"): (edit["content"] if "content" in edit else
                                             verifier["workspace_files"][edit["copy_from"].removeprefix("src://")])
        for edit in edits
    }
    plans = list(groups(edits))
    if not reads or len(solution) != len(edits) or len(plans) < 2:
        raise ValueError(f"{task['id']}: missing authentic pages or edit windows")
    with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
        work = Path(temporary)
        expected = work / "expected"
        c.materialize(expected, {path: body.encode() for path, body in solution.items()})
        env = stack.enter_context(episode(task, work / "episode", artifacts))
        guidance = "\nStage the complete target through bounded edit calls and use context.handover to continue."
        env.messages[0]["content"] += guidance
        env._initial_messages[0]["content"] += guidance
        pages = [{"request": request, "sha256": c.sha(c.encode(tool(env, "repo.read", request)))} for request in reads]
        checkpoint = None
        for offset, edits_in_window in enumerate(plans):
            tool(env, "repo.edit", {"edits": edits_in_window})
            if offset == len(plans) - 1:
                break
            next_files = sorted({item["file"] for item in plans[offset + 1]})
            result = tool(env, "context.handover", {"state":
                "The target files and any continuation markers are persisted. Continue staging "
                + ", ".join(next_files) + " before running verification."})
            if not result.get("checkpoint"):
                raise ValueError("Missing live handover checkpoint")
            if offset == (len(plans) - 2) // 2:
                digest = env._workspace_digest()
                resumed = stack.enter_context(episode(task, work / "episode", artifacts))
                resumed._initial_messages[0]["content"] += guidance
                resumed.restore_checkpoint(result["checkpoint"])
                if resumed._workspace_digest() != digest:
                    raise ValueError("Fresh checkpoint restore changed the working tree")
                checkpoint = {"window": offset + 1, "digest": digest}
                env = resumed
        require_byte_exact(env._require_ws() / "dst", solution)
        public = tool(env, "repo.run_test", {})
        final = env.step("Publish the complete independently implemented reference workspace.")
        if not checkpoint or not public["passed"] or not final.passed or not final.metrics.get("submitted_final"):
            raise ValueError(f"{task['id']}: checkpoint/public/concealed replay failed")
        handle = final.metrics["artifact"]
        if handle != original["artifact"]:
            raise ValueError(f"{task['id']}: the runnable artifact identity changed")
        with checkout(artifacts, handle["artifact_id"]) as (_, restored):
            require_byte_exact(restored, solution)
            if repo_snapshot.snapshot(restored) != repo_snapshot.snapshot(expected):
                raise ValueError("Published paths or modes changed")
        caller = release / task["domain"] / "native-caller.private.json"
        if caller.is_file() and not verify(artifacts, handle, [c.batch("caller", json.loads(caller.read_bytes()))])["passed"]:
            raise ValueError(f"{task['id']}: disjoint caller replay failed")
        segments = [event["pre_handover_messages"] for event in env.handover_events] + [env.messages]
        if len(segments) != len(plans):
            raise ValueError(f"{task['id']}: missing real handover segments")
        fields = ("language", "source_language", "oss_repo", "oss_commit", "oss_license", "target_oss_repo",
                  "target_oss_commit", "target_oss_license", "provenance", "track")
        lineage = {key: task[key] for key in fields}
        windows = [{**lineage, "id": f"{task['id']}/bounded-native-window-{i:02}", "task_id": task["id"],
                    "split": "train", "passed": True, "window": i, "artifact": handle,
                    "source": "qualified_upstream_reference_window",
                    "messages": stable_observations(messages)} for i, messages in enumerate(segments, 1)]
        return windows, {"task": task["id"], "artifact": handle, "files": len(solution),
                         "windows": len(windows), "source_pages": pages, "restored_checkpoint": checkpoint,
                         "native_public": True, "native_concealed": True, "native_caller": caller.is_file()}


def main():
    rows, receipts, notices = [], [], {}
    for name in RELEASES:
        release = c.ROOT / "runs" / name
        tasks = {row["id"]: row for line in (release / "interactive.jsonl").read_bytes().splitlines()
                 if (row := json.loads(line))}
        replay = json.loads((release / "oversized-teacher.private.jsonl").read_bytes())
        windows, receipt = reconstruct(tasks[replay["task_id"]], replay, release, OUTPUT / "artifacts")
        rows.extend(windows)
        receipts.append(receipt)
        registry = json.loads((release / "registry.json").read_bytes())
        pins = set().union(*(c.lineages(row) for row in windows))
        for notice in registry["inventory_entry"]["supporting_notices"]:
            key = (notice["repo"].removeprefix("https://github.com/").lower(), notice["revision"], notice["license"])
            if key in pins:
                notices[key] = notice
    for row in rows:
        c.require_train_language(row)
        c.require_training_lineages(c.lineages(row), row)
    model = json.loads((c.ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json").read_bytes())["model"]
    trainer = qualify(rows, model=model, max_context=65536, root=c.ROOT)
    raw = b"".join(c.encode(row) + b"\n" for row in rows)
    digest = c.sha(raw)
    c.save(OUTPUT / "train.jsonl", raw)
    report = {"exports": {"train": digest}, "routes": receipts, "trainer": trainer, "training": {"windows": len(rows)}}
    c.save(OUTPUT / "report.json", c.encode(report) + b"\n")
    ident = "bounded-reference-oss-package-port-windows"
    prefix = OUTPUT.relative_to(c.ROOT / "runs").as_posix()
    path = f"{prefix}/train.jsonl"
    registry = {
        "inventory_entry": {"id": ident, "operator": "transpile", "evidence": "native_reference",
                            "path": f"{prefix}/report.json", "rows": [path],
                            "row_sha256": {path: ["exports", "train"]},
                            "select": ["exports", "routes", "trainer", "training"],
                            "supporting_notices": list(notices.values())},
        "sources": [{"path": path, "inventory": ident, "pool": "likelihood_rl_sources"}],
    }
    c.save(OUTPUT / "registry.json", c.encode(registry) + b"\n")
    print(len(rows), digest, max(row["tokens"] for row in trainer["windows"]))


if __name__ == "__main__":
    main()
