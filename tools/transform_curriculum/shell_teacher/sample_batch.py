"""Run a frozen train-only shell-teacher batch serially with an aggregate generated-token allocation."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from record import save
from sampled_results import digest, read


def plan(args):
    manifest = read(args.campaign / "manifest.json")
    rows = (args.campaign / "candidates.jsonl").resolve()
    if digest(rows) != manifest["candidate_rows_sha256"]:
        raise ValueError("the candidate row digest changed")
    selection = [j for j in manifest["selection"] if args.include_paged or j["route"] == "ordinary_shell"][:args.tasks]
    if not selection or args.tasks <= 0 or args.generated_tokens < len(selection) or args.turns <= 0:
        raise ValueError("expected at least one task, one turn and one token per selected task")
    total = min(args.generated_tokens, manifest["generated_tokens"] * len(selection))
    per_task, remainder = divmod(total, len(selection))
    jobs = []
    for i, job in enumerate(selection):
        budget = per_task + int(i < remainder)
        cmd = [sys.executable, str(Path(__file__).with_name("sample_shell.py").resolve()),
               "--rows", str(rows), "--task", job["task"], "--session", str((args.campaign / "sessions" / job["key"]).resolve()),
               "--instruction", manifest["instruction"], "--turns", str(args.turns), "--tokens", str(budget),
               "--checkpoint", args.checkpoint, "--expose-public-worlds"]
        cmd.append("--public-after-write" if manifest.get("public_after_write", False) else "--no-public-after-write")
        if args.step_tokens:
            cmd.extend(["--step-tokens", str(min(budget, args.step_tokens))])
        if job["route"] == "paged":
            cmd.append("--paged-writing-context")
        jobs.append({"key": job["key"], "task": job["task"], "cap": budget, "command": cmd})
    if len({j["task"] for j in jobs}) != len(jobs):
        raise ValueError("campaign repeats a sampled task")
    return {"manifest_sha256": digest(args.campaign / "manifest.json"), "generated_cap": total, "jobs": jobs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "sample"))
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--tasks", type=int, required=True)
    parser.add_argument("--generated-tokens", type=int, required=True)
    parser.add_argument("--turns", type=int, default=30)
    parser.add_argument("--step-tokens", type=int, default=1800)
    parser.add_argument("--checkpoint", default="base")
    parser.add_argument("--include-paged", action="store_true")
    parser.add_argument("--memory-floor-mib", type=int, default=3500)
    args = parser.parse_args()
    if args.step_tokens < 0 or args.memory_floor_mib < 0:
        parser.error("limits must be nonnegative")
    batch = plan(args)
    if args.action == "plan":
        print(json.dumps(batch, indent=2))
        return
    directory = args.campaign / "sample-batch"
    directory.mkdir(exist_ok=True)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = directory / "plan.json"
        if binding.exists() and read(binding) != batch:
            raise ValueError("the batch plan differs from its original allocation")
        save(binding, batch)
        for job in batch["jobs"]:
            result_file = directory / (job["key"] + ".json")
            if result_file.exists() and read(result_file)["returncode"] == 0:
                continue
            while args.memory_floor_mib:
                free = next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
                if int(free.split()[1]) >= args.memory_floor_mib * 1024:
                    break
                time.sleep(20)
            with (directory / (job["key"] + ".log")).open("a") as log:
                process = subprocess.run(job["command"], stdout=log, stderr=subprocess.STDOUT)
            save(result_file, {"task": job["task"], "cap": job["cap"], "returncode": process.returncode})


if __name__ == "__main__":
    main()
