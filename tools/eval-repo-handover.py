"""Replay held-out Wave 41 repairs across a process-independent workspace checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from wave41_large_repos import EVAL_PATH, build_multiturn_gold_trajectory
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv, format_tool_call


def replay(row):
    turns = build_multiturn_gold_trajectory(row)
    # Both files have now been found and read. Commit the coordinated edit, end
    # the session, then run the public and hidden suites from the restored tree.
    with tempfile.TemporaryDirectory() as tmp:
        with LargeRepoExecLoopEnv(row, artifact_dir=Path(tmp), max_turns=10) as first:
            for turn in turns[:-2]:
                result = first.step(turn)
                if not result.tool_result.get("ok"):
                    raise ValueError(f"{result.tool_name}: {result.tool_result.get('error')}")
            handover = first.step(format_tool_call("context.handover", {"state": "Edits applied. Run the public tests and submit."}))
            key = handover.tool_result["checkpoint"]
        with LargeRepoExecLoopEnv(row, artifact_dir=Path(tmp), max_turns=10) as second:
            second.restore_checkpoint(key)
            public = second.step(turns[-2])
            final = second.step(turns[-1])
            return {"id": row["id"], "passed": bool(public.tool_result["passed"] and final.passed),
                    "checkpoint": key, "candidate": final.metrics.get("candidate_sha256"),
                    "restored_edits": final.metrics.get("edited_files"), "turns": final.turn}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = (json.loads(line) for line in EVAL_PATH.read_text().splitlines() if line.strip())
    failures = 0
    count = 0
    sources = [Path(__file__), Path(__file__).with_name("wave41_large_repos.py"),
               Path(LargeRepoExecLoopEnv.__init__.__code__.co_filename)]
    sources.append(sources[-1].with_name("repo_snapshot.py"))
    runner = hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in sources)).hexdigest()
    cached = set()
    with args.output.open("a+b") as fh:
        fh.seek(0)
        while line := fh.readline():
            if not line.endswith(b"\n"):
                fh.truncate(fh.tell() - len(line))
                break
            rec = json.loads(line)
            if rec["passed"]:
                cached.add(rec.get("evidence"))

        for row in rows:
            if len(row["verifier"]["target_files"]) != 2:
                continue
            archive = EVAL_PATH.parents[2] / row["verifier"]["repo_archive_path"]
            evidence = hashlib.sha256(json.dumps([runner, row, hashlib.sha256(archive.read_bytes()).hexdigest()],
                                                  sort_keys=True).encode()).hexdigest() if archive.is_file() else None
            if evidence and evidence in cached:
                count += 1
                continue
            try:
                result = replay(row)
            except Exception as exc:
                result = {"id": row["id"], "passed": False, "error": str(exc)}
            count += 1
            failures += not result["passed"]
            result["evidence"] = evidence
            fh.write((json.dumps(result) + "\n").encode())
            fh.flush()
    print(f"{count-failures}/{count} coordinated repairs passed after workspace restoration")
    return int(bool(failures) or not count)


if __name__ == "__main__":
    raise SystemExit(main())
