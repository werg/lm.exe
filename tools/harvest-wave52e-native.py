#!/usr/bin/env python3
"""Verify pinned native pipe, entropy and filesystem watcher workloads."""

from __future__ import annotations

import argparse
import base64
from functools import partial
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import subprocess
import sys
import tempfile

NATIVE = runpy.run_path(str(Path(__file__).with_name("harvest-reactive-native.py")))
from tinker_multilang.interaction_surface import frozen_paths, index_lineage, lineage

git, call, make_row = (NATIVE[key] for key in ("git", "call", "make_row"))
EMPTY = {"browser": {}, "stdout": "", "stderr": ""}


def run(argv, folder, *, env=None):
    with subprocess.Popen(
        argv,
        cwd=folder,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=14)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            raise
        if proc.returncode:
            raise ValueError(stderr.decode(errors="replace")[-650:])
        return json.loads(stdout)


def source_files(repo, spec, entry, license_file):
    return {
        name: git(repo, "show", spec["commit"] + ":" + name).decode()
        for name in (entry, license_file)
    }


def invoke_pipes(repo, spec, plan, *, build):
    entry = "invoke/runners.py"
    files = source_files(repo, spec, entry, "LICENSE")
    if (build / entry).read_text() != files[entry]:
        raise ValueError("the installed Invoke source differs from the pin")
    driver = r"""
from invoke import Context
from invoke.runners import Local
import json, shlex, sys

argv, inputs = json.loads(sys.argv[1])
runner = Local(Context())
runner.encoding = 'utf-8'
runner.using_pty = False
runner.threads = {}
runner.start('exec ' + shlex.join(argv), '/bin/sh', {'PATH': '/usr/bin:/bin', 'LC_ALL':'C'})
lines = []
try:
    for text in inputs:
        runner.write_proc_stdin(text + '\n')
        line = bytearray()
        while not line.endswith(b'\n'):
            chunk = runner.read_proc_stdout(1)
            if not chunk:
                raise ValueError('child closed before its reply')
            line.extend(chunk)
        lines.append(line.decode())
    runner.process.stdin.close()
    runner.wait()
    if runner.read_proc_stderr(4096):
        raise ValueError('unexpected child stderr')
    print(json.dumps([lines, runner.returncode()]))
finally:
    if runner.process.poll() is None:
        runner.kill()
        runner.process.wait(timeout=3)
    runner.stop()
"""
    executable = shutil.which(plan["cmd"][0])
    if not executable:
        raise ValueError("required native utility is missing")
    argv = [executable, *plan["cmd"][1:]]
    lines = plan["lines"]
    replies, status = run(
        [sys.executable, "-c", driver, json.dumps([argv, lines])],
        build,
    )
    if status != 0 or replies != [value + "\n" for value in plan["expected"]]:
        raise ValueError("Invoke's native child returned different lines")
    params = {"cmd": argv, "env": {"LC_ALL": "C"}}
    process = {"pid": 1}
    trace = [call("proc.spawn", params, process)]
    for index, (text, reply) in enumerate(zip(lines, replies, strict=True)):
        data = text + "\n"
        trace += [
            call(
                "proc.write",
                {**process, "data": data, "closeStdin": index == len(lines) - 1},
                {"bytes": len(data.encode())},
            ),
            call(
                "proc.read",
                {**process, "stream": "stdout", "maxBytes": len(reply.encode())},
                {"data": reply, "eof": False},
            ),
        ]
    trace.append(call("proc.wait", process, {"exitCode": status}))
    return make_row(
        spec,
        entry,
        files,
        trace,
        {"allowedProcesses": [params]},
        EMPTY,
        "Use Invoke's Local runner to process each input line. Read each reply before the next write, close stdin, and wait for the child's exit. Return the native replies.",
        {"argv": argv, "lines": lines},
        replies,
        stable_key=plan,
    )


def native_entropy(repo, spec, plan):
    entry = "src/node.js"
    files = source_files(repo, spec, entry, "license")
    driver = r"""
import crypto from 'node:crypto';
import {syncBuiltinESMExports} from 'node:module';
import {pathToFileURL} from 'node:url';
const observed = [];
const randomBytes = crypto.randomBytes;
crypto.randomBytes = length => {
    const bytes = randomBytes(length);
    observed.push([length, bytes.toString('hex')]);
    return bytes;
};
syncBuiltinESMExports();
const {random} = await import(pathToFileURL(process.argv[1]));
const result = JSON.parse(process.argv[2]).map(length => random(length).toString('base64url'));
console.log(JSON.stringify({observed, result}));
"""
    lengths = plan["lengths"]
    captured = run(
        [
            "node",
            "--disable-warning=MODULE_TYPELESS_PACKAGE_JSON",
            "--input-type=module",
            "-e",
            driver,
            str(repo / entry),
            json.dumps(lengths),
        ],
        repo,
    )
    raw = [bytes.fromhex(value) for _, value in captured["observed"]]
    result = [base64.urlsafe_b64encode(value).decode().rstrip("=") for value in raw]
    if [len(value) for value in raw] != lengths or result != captured["result"]:
        raise ValueError("native entropy source disagrees with consumer encoding")
    trace = [
        call("rand.bytes", {"n": len(value), "encoding": "hex"}, {"data": value.hex()})
        for value in raw
    ]
    return make_row(
        spec,
        entry,
        files,
        trace,
        {"clock": {"recorded_entropy_hex": b"".join(raw).hex()}},
        EMPTY,
        "Draw each requested length through the pinned random function and return the resulting buffers encoded as unpadded base64url.",
        {"lengths": lengths},
        result,
        stable_key=plan,
    )


def watch_atomic_replace(repo, spec, plan):
    entry = "src/watchdog/observers/inotify.py"
    files = source_files(repo, spec, entry, "LICENSE")
    driver = r"""
from pathlib import Path
from queue import Queue
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer
import json, subprocess, sys

filename, old, updated = json.loads(sys.argv[1])
target = Path(filename)
target.write_text(old)
events = Queue()
class Handle(FileSystemEventHandler):
    def on_moved(self, event):
        if not event.is_directory and Path(event.dest_path).name == filename:
            events.put({"kind": event.event_type, "src": Path(event.src_path).name,
                        "dest": Path(event.dest_path).name})

observer = Observer()
observer.schedule(Handle(), ".")
observer.start()
try:
    subprocess.run(
        [sys.executable, "-c",
         "from pathlib import Path; import os, sys; Path(sys.argv[1]).write_text(sys.argv[3]); os.replace(sys.argv[1], sys.argv[2])",
         filename + ".new", filename, updated],
        check=True, timeout=5,
    )
    event = events.get(timeout=5)
    print(json.dumps([event, target.read_text(), Path(filename + ".new").exists()]))
finally:
    observer.stop()
    observer.join(timeout=3)
"""
    name, old, updated = (plan[key] for key in ("name", "old", "new"))
    with tempfile.TemporaryDirectory() as work:
        native, value, temporary_left = run(
            [sys.executable, "-c", driver, json.dumps([name, old, updated])],
            work,
            env={**os.environ, "PYTHONPATH": str(repo / "src")},
        )
    temporary = name + ".new"
    if (
        native != {"kind": "moved", "src": temporary, "dest": name}
        or value != updated
        or temporary_left
    ):
        raise ValueError("inotify event or file bytes differ after native replace")
    ready = {"eventId": "watch", "kind": "rpc_req", "method": "watch", "path": "."}
    moved = {
        "eventId": "moved",
        "kind": "fs_change",
        "change": "moved",
        "src": temporary,
        "dest": name,
    }
    done = {"eventId": "done", "kind": "eof"}
    hooks = [
        {"afterCall": "event.reply", "mutation": mutation}
        for mutation in (
            {"operation": "fs.writeText", "path": temporary, "data": updated},
            {"operation": "fs.rename", "src": temporary, "dst": name},
        )
    ]
    trace = [
        call("event.recv", {"timeoutMs": 5000}, ready),
        call("event.reply", {"eventId": "watch", "ready": True}, {"ack": True}),
        call("event.recv", {"timeoutMs": 5000}, moved),
        call("fs.readText", {"path": name}, {"content": value}),
        call("event.reply", {"eventId": "moved", **native}, {"ack": True}),
        call("event.recv", {"timeoutMs": 5000}, done),
    ]
    return make_row(
        spec,
        entry,
        files,
        trace,
        {"events": [ready, moved, done], "fs": {name: old}, "peerMutations": hooks},
        {
            **EMPTY,
            "fs": {name: base64.b64encode(value.encode()).decode()},
            "peerMutations": hooks,
        },
        "Arm the upstream inotify observer and acknowledge readiness. On atomic replacement, read the new destination and reply with the callback fields. At EOF return the new contents.",
        {"target": name},
        value,
        stable_key=plan,
    )


def build_flock(repo, target):
    driver = r"""
package main

import (
    "encoding/json"
    "os"
    "github.com/gofrs/flock"
)

func main() {
    lock := flock.New(os.Args[1])
    held, err := lock.TryLock()
    if err != nil {
        panic(err)
    }
    if held {
        if err := lock.Unlock(); err != nil {
            panic(err)
        }
    }
    if err := json.NewEncoder(os.Stdout).Encode(held); err != nil {
        panic(err)
    }
}
"""
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "main.go"
        source.write_text(driver)
        subprocess.run(
            ["go", "build", "-mod=readonly", "-p=1", "-o", target, source],
            cwd=repo,
            env={**os.environ, "GOMAXPROCS": "1", "GOGC": "40", "CGO_ENABLED": "0"},
            timeout=90,
            check=True,
        )


def flock_contention(repo, spec, plan, *, build):
    import fcntl

    entry = "flock_unix.go"
    files = source_files(repo, spec, entry, "LICENSE")
    files["flock.go"] = git(repo, "show", spec["commit"] + ":flock.go").decode()
    name, initial, held = (plan[key] for key in ("name", "initial", "held"))
    trace, hooks, actual = [], [], []
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / name
        path.write_text(initial)
        acquired_count = 0
        with path.open("r+") as writer:
            for index, occupied in enumerate(held):
                if index and occupied != held[index - 1]:
                    hooks.append(
                        {
                            "afterCall": "fs.unlock" if actual[-1] else "fs.lock",
                            "occurrence": acquired_count if actual[-1] else index,
                            "mutation": (
                                {
                                    "operation": "fs.lock",
                                    "path": name,
                                    "lockId": "writer",
                                }
                                if occupied
                                else {"operation": "fs.unlock", "lockId": "writer"}
                            ),
                        }
                    )
                fcntl.flock(writer, fcntl.LOCK_EX if occupied else fcntl.LOCK_UN)
                acquired = run([str(build), str(path)], Path(temp))
                acquired_count += int(acquired)
                handle = f"lock_{acquired_count}" if acquired else None
                trace.append(
                    call(
                        "fs.lock",
                        {"path": name, "mode": "exclusive", "nonBlocking": True},
                        {"acquired": acquired, "handleId": handle},
                    )
                )
                if acquired:
                    trace.append(call("fs.unlock", {"handleId": handle}, {"ok": True}))
                actual.append(acquired)
        final = path.read_bytes()
    if actual != [not occupied for occupied in held] or final.decode() != initial:
        raise ValueError("the Go lock result or final file bytes differ")
    return make_row(
        spec,
        entry,
        files,
        trace,
        {"fs": {name: initial}, "peerMutations": hooks},
        {
            **EMPTY,
            "fs": {name: base64.b64encode(final).decode()},
            "peerMutations": hooks,
        },
        "Use the upstream Go TryLock for each attempt and unlock immediately on success. Return the acquisition booleans. A peer can acquire or release between attempts.",
        {"path": name, "attempts": len(actual)},
        actual,
        stable_key=plan,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--sources", type=Path, default=Path("runs/wave52e-sources"))
    parser.add_argument(
        "--out", type=Path, default=Path("runs/wave52e-native-reactive")
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = args.out.parent
    frozen = index_lineage(frozen_paths(runs))
    earlier = (
        runs / "curriculum-v17/wave52_balanced_bridge_train.jsonl",
        runs / "curriculum-v17/wave52_balanced_vloop_train.jsonl",
        runs / "wave52d-assembled/eval.jsonl",
    )
    reserved = frozen | index_lineage(p for p in earlier if p.is_file())
    outputs = {split: args.out / (split + ".jsonl") for split in ("train", "eval")}
    saved = {
        row["id"]
        for path in outputs.values()
        if path.exists()
        for row in map(json.loads, path.open())
    }
    collectors = {
        "invoke_pipes": partial(
            invoke_pipes, build=(args.sources / "invoke-build").resolve()
        ),
        "native_entropy": native_entropy,
        "atomic_replace_watch": watch_atomic_replace,
    }
    for spec in map(json.loads, args.catalog.open()):
        repo = (args.sources / spec["repo"].replace("/", "__")).resolve()
        try:
            if spec["track"] == "go_flock":
                build = (args.out / "gofrs-flock").resolve()
                if git(repo, "rev-parse", "HEAD").decode().strip() != spec["commit"]:
                    raise ValueError("the Go build checkout differs from the pin")
                build_flock(repo, build)
                collectors["go_flock"] = partial(flock_contention, build=build)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            with (args.out / "errors.jsonl").open("a") as out:
                print(
                    json.dumps({"repo": spec["repo"], "error": str(exc)[:700]}),
                    file=out,
                )
            continue
        for plan in spec["inputs"]:
            try:
                if ("repo", spec["repo"].lower()) in reserved:
                    raise ValueError(
                        "repository overlaps an earlier split or frozen input"
                    )
                if git(repo, "rev-parse", "HEAD").decode().strip() != spec["commit"]:
                    raise ValueError("repository HEAD differs from its pin")
                row = collectors[spec["track"]](repo, spec, plan)
                if lineage(row) & reserved:
                    raise ValueError("row overlaps an earlier split or frozen input")
                if row["id"] in saved:
                    continue
                with outputs[spec["split"]].open("a") as out:
                    print(json.dumps(row, separators=(",", ":")), file=out)
                saved.add(row["id"])
            except (
                OSError,
                RuntimeError,
                ValueError,
                subprocess.SubprocessError,
            ) as exc:
                with (args.out / "errors.jsonl").open("a") as out:
                    print(
                        json.dumps(
                            {
                                "repo": spec["repo"],
                                "input": plan,
                                "error": str(exc)[:700],
                            }
                        ),
                        file=out,
                    )


if __name__ == "__main__":
    main()
