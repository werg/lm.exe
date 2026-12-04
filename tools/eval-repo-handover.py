"""Replay coordinated Wave 41 repairs across independently opened workspaces."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys
import tempfile

from wave41_large_repos import EVAL_PATH, TRAIN_PATH, REPO_ROOT, build_multiturn_gold_trajectory
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv, format_tool_call, repository_toolchain_digests


def checked_step(env, turn):
    result = env.step(turn)
    if not result.tool_result.get("ok"):
        raise ValueError(f"{result.tool_name}: {result.tool_result.get('error')}")
    return result.tool_result


def read_edit_sites(env, row):
    """The deterministic teacher locates upstream reference hunks, then requests their public source."""
    views = []
    for edit in row["verifier"]["gold_edits"]:
        path = edit["file"]
        source = (env.workspace_dir / path).read_text()
        line = source.count("\n", 0, source.index(edit["old"])) + 1
        views.append({"path": path, "mode": "range", "startLine": max(1, line - 2),
                      "endLine": line + edit["old"].count("\n") + 2})
    while views:
        batch = checked_step(env, format_tool_call("repo.read", {"requests": views}))
        if not batch["results"] or any(not item.get("ok") for item in batch["results"]):
            raise ValueError("could not read repair spans")
        pending = []
        for view, item in zip(views, batch["results"]):
            if item.get("nextCursor"):
                pending.append({**view, "cursor": item["nextCursor"]})
        views = pending + views[len(batch["results"]):]


def replay(row, training=False):
    turns = build_multiturn_gold_trajectory(row)
    profile = "expanded" if training else "stored"
    with tempfile.TemporaryDirectory() as tmp:
        settings = {"artifact_dir": Path(tmp), "max_turns": 10, "repo_context": profile}
        with LargeRepoExecLoopEnv(row, **settings) as first:
            if training:
                checked_step(first, turns[0])
                read_edit_sites(first, row)
                checked_step(first, turns[-3])
            else:
                for turn in turns[:-2]:
                    checked_step(first, turn)
            paths = ", ".join(row["verifier"]["target_files"])
            note = f"Updated {paths}. Run the public tests on the edited tree, then submit if they pass."
            handover = checked_step(first, format_tool_call("context.handover", {"state": note}))
            key = handover["checkpoint"]
        with LargeRepoExecLoopEnv(row, **settings) as second:
            second.restore_checkpoint(key)
            public = checked_step(second, turns[-2])
            final = second.step(turns[-1])
            result = {"id": row["id"], "passed": bool(public["passed"] and final.passed),
                      "checkpoint": key, "candidate": final.metrics.get("candidate_sha256"),
                      "restored_edits": final.metrics.get("edited_files"), "turns": final.turn}
            if training and result["passed"]:
                result.update({k: row[k] for k in ("split", "language", "oss_repo", "oss_commit", "oss_license")})
                result.update(task_id=row["id"], env_kind="large_repo_loop", source="wave41_reference_replay",
                              messages=second.messages, handover_events=second.handover_events)
            return result


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Append-only per-attempt journal")
    parser.add_argument("--training-output", type=Path,
                        help="Use the original TRAIN split and atomically export only verified training windows")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    training = bool(args.training_output)
    rows = read_rows(TRAIN_PATH if training else EVAL_PATH)
    if training:
        if args.output.resolve() == args.training_output.resolve():
            parser.error("--training-output and the attempt journal require different paths")
        eval_repos = {row["oss_repo"] for row in read_rows(EVAL_PATH)}
        if any(row["split"] != "train" or row["oss_repo"] in eval_repos for row in rows):
            raise ValueError("training split overlaps the evaluation panel")
    sources = [Path(__file__), Path(__file__).with_name("wave41_large_repos.py"),
               Path(LargeRepoExecLoopEnv.__init__.__code__.co_filename)]
    sources += [sources[-1].with_name("repo_snapshot.py"), REPO_ROOT / "training/tinker_py/repo_pages.py",
                REPO_ROOT / "training/tinker_py/codebase.py", REPO_ROOT / "training/tinker_multilang/codebase.py",
                REPO_ROOT / "src/training/tinker-codebase.js", REPO_ROOT / "tools/read-repo-js-view.mjs"]
    runner = hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in sources)).hexdigest()
    runtime = [sys.version, platform.system(), platform.release(), platform.machine(), repository_toolchain_digests()]
    cached = {}
    verified = []
    count = 0
    with args.output.open("a+b") as fh:
        fh.seek(0)
        while line := fh.readline():
            if not line.endswith(b"\n"):
                fh.truncate(fh.tell() - len(line))
                break
            rec = json.loads(line)
            if rec["passed"]:
                cached[rec["evidence"]] = rec

        for row in rows:
            if len(row["verifier"]["target_files"]) != 2:
                continue
            count += 1
            evidence = None
            try:
                archive = REPO_ROOT / row["verifier"]["repo_archive_path"]
                archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
                evidence = hashlib.sha256(json.dumps([runner, runtime, row, archive_sha, training],
                                                     sort_keys=True).encode()).hexdigest()
                if evidence in cached:
                    verified.append(cached[evidence])
                    continue
                result = replay(row, training)
            except Exception as exc:
                result = {"id": row["id"], "passed": False, "error": str(exc)}
            result["evidence"] = evidence
            fh.write((json.dumps(result) + "\n").encode())
            fh.flush()
            if result["passed"]:
                verified.append(result)

    if training:
        args.training_output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=args.training_output.parent, delete=False) as out:
            tmp_path = Path(out.name)
            try:
                for record in verified:
                    base = {k: v for k, v in record.items() if k not in ("messages", "handover_events")}
                    windows = [e["pre_handover_messages"] for e in record["handover_events"]] + [record["messages"]]
                    for i, window in enumerate(windows):
                        out.write(json.dumps({**base, "id": f"{record['id']}::window{i}", "messages": window}) + "\n")
                out.flush()
                tmp_path.replace(args.training_output)
            finally:
                tmp_path.unlink(missing_ok=True)
    print(f"{len(verified)}/{count} coordinated repairs passed after workspace restoration")
    return int(len(verified) != count or not count)


if __name__ == "__main__":
    raise SystemExit(main())
