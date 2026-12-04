"""Record a normal-shell teacher in an isolated transformation episode."""
from __future__ import annotations

import argparse
from base64 import b64encode
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multimodal import repo_snapshot
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.transform_cli import invoke


def save(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        json.dump(value, out, sort_keys=True, ensure_ascii=True)
        out.write("\n")
    Path(out.name).replace(path)


def episode(row, session):
    return create_interactive_env(row, artifact_dir=session / "episode", repo_store=session / "artifacts",
                                  max_turns=256, repo_context="stored", obs_role="tool")


def initialize(args, s):
    if (s / "state.json").exists():
        raise ValueError("session already initialized")
    with args.rows.open() as fp:
        row = next(r for r in map(json.loads, fp) if r["id"] == args.task)
    if row["split"] != "train" or row["verifier"]["kind"] != "repo_transform_cli":
        raise ValueError("expected native CLI training task")
    save(s / "row.private.json", row)
    with episode(row, s) as env:
        root = env._require_ws()
        for src, dst in (("src", "src"), ("dst", "work")):
            shutil.copytree(root / src, s / dst, symlinks=True, dirs_exist_ok=True)
        public_task = env.messages[0]["content"].split("\nUse <tool_call>", 1)[0]
    (s / "task.txt").write_text(public_task + "\n" + args.instruction + "\n")
    initial = repo_snapshot.snapshot(s / "work", s / "trees")
    save(s / "state.json", {"initial": initial, "events": [], "instruction": args.instruction,
                             "source": repo_snapshot.snapshot(s / "src"), "task": row["id"]})


def recover_shell(s, state):
    journal = s / "pending.json"
    if not journal.exists():
        return
    pending = json.loads(journal.read_text())
    if pending["event"] == len(state["events"]):
        # The command never committed. Preserve partial output for inspection and resume
        # at its input snapshot. Another crash during recovery can safely replay this.
        recovery = s / "interrupted" / pending["id"]
        recovery.mkdir(parents=True, exist_ok=True)
        if (s / "work").exists() and not (recovery / "partial-work").exists():
            (s / "work").rename(recovery / "partial-work")
        with tempfile.TemporaryDirectory(dir=s) as tmp:
            restored = Path(tmp) / "work"
            repo_snapshot.restore(restored, s / "trees", pending["before"])
            if not (s / "work").exists():
                restored.rename(s / "work")
        save(recovery / "command.json", pending)
    elif pending["event"] + 1 != len(state["events"]):
        raise ValueError("shell journal diverged from committed history")
    journal.unlink()


def shell(s, state, before):
    command = sys.stdin.buffer.read(1_048_577)
    if len(command) > 1_048_576:
        raise ValueError("shell script exceeds input limit")
    mounts = ["--ro-bind", "/usr", "/usr", "--tmpfs", "/tmp", "--dev", "/dev", "--proc", "/proc"]
    for entry in ("bin", "lib", "lib64"):
        p = Path("/") / entry
        if p.is_symlink():
            mounts += ["--symlink", os.readlink(p), str(p)]
        elif p.exists():
            mounts += ["--ro-bind", str(p), str(p)]
    mounts += ["--ro-bind", str(s / "src"), "/src", "--ro-bind", str(s / "task.txt"), "/task.txt",
               "--bind", str(s / "work"), "/work"]
    env = {"HOME": "/tmp", "GOMAXPROCS": "2", "CGO_ENABLED": "0", "GOPROXY": "off",
           "GO111MODULE": "off", "GOSUMDB": "off", "GOTOOLCHAIN": "local", "GOCACHE": "/tmp/gocache"}
    if go := shutil.which("go"):
        go_root = subprocess.check_output([go, "env", "GOROOT"], text=True).strip()
        mounts += ["--ro-bind", go_root, "/tool/go"]
        env.update(PATH="/tool/go/bin:/usr/bin:/bin", GOROOT="/tool/go")
    from uuid import uuid4
    pending = {"id": uuid4().hex, "event": len(state["events"]), "before": before,
               "script": b64encode(command).decode("ascii")}
    save(s / "pending.json", pending)
    try:
        code, stdout, stderr, _ = invoke(mounts, ["/bin/bash", "-s"], cwd="/work", stdin=command,
                                         env=env, seconds=100, memory_mb=3072)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        code, stdout, stderr = 125, b"", str(exc).encode()
    log = {k: b64encode(v).decode("ascii") for k, v in
           (("script", command), ("stdout", stdout), ("stderr", stderr))}
    after = repo_snapshot.snapshot(s / "work", s / "trees")
    state["events"].append({"kind": "shell", "before": before, "after": after, "exit": code,
                            "transcript": repo_snapshot.store_json(s / "logs", log)})
    save(s / "state.json", state)
    (s / "pending.json").unlink()
    sys.stdout.buffer.write(stdout)
    sys.stderr.buffer.write(stderr)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "exec", "public", "finish"])
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--instruction", default="")
    args = parser.parse_args()
    s = args.session.resolve()
    s.mkdir(parents=True, exist_ok=True)
    with (s / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == "init":
            initialize(args, s)
            return
        state = json.loads((s / "state.json").read_text())
        recover_shell(s, state)
        if state.get("sealed") and args.action != "finish":
            raise ValueError("frozen submission")
        before = state["events"][-1]["after"] if state["events"] else state["initial"]
        if before != repo_snapshot.snapshot(s / "work") or state["source"] != repo_snapshot.snapshot(s / "src"):
            raise ValueError("workspace changed outside recorded history")
        if args.action == "exec":
            return shell(s, state, before)
        from project import grade
        print(json.dumps(grade(s, state, args.action, before), sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
