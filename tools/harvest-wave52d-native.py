#!/usr/bin/env python3
"""Collect pinned native cache exchanges and child pipe dialogues for Wave 52D."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

FILE = Path(__file__).with_name("harvest-reactive-native.py")
MODULE = importlib.util.spec_from_file_location("reactive_native", FILE)
native = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(native)
from tinker_multilang.interaction_surface import frozen_paths, index_lineage, lineage

call = native.call
git = native.git
make_row = native.make_row
EMPTY = {"browser": {}, "stdout": "", "stderr": ""}


def cache_client(repo, spec):
    entry = "memcache.py"
    source = git(repo, "show", spec["commit"] + ":" + entry).decode()
    for inputs in spec["inputs"]:
        # Drive the actual upstream client across a native socket. The peer serves a fixed Memcached dataset.
        values, groups = inputs["values"], inputs["groups"]

        def reply(request, _):
            verb, *keys = request.decode().split()
            if verb != "get":
                raise ValueError(f"unexpected cache command {verb}")
            found = ((key, values[key]) for key in keys if key in values)
            return (
                "".join(
                    f"VALUE {key} 0 {len(value.encode())}\r\n{value}\r\n"
                    for key, value in found
                )
                + "END\r\n"
            ).encode()

        driver = """
import json, memcache, sys
c = memcache.Client(['127.0.0.1:'+sys.argv[1]], socket_timeout=2)
try:
    print(json.dumps([{k:v.decode() for k,v in c.get_multi(keys).items()} for keys in json.loads(sys.argv[2])]))
finally:
    c.disconnect_all()
"""
        with native.LoopbackTcpProxy(protocol="line", handler=reply) as peer:
            actual = json.loads(
                subprocess.check_output(
                    [sys.executable, "-c", driver, str(peer.port), json.dumps(groups)],
                    cwd=repo,
                    timeout=8,
                )
            )
        expected = [
            {key: values[key] for key in keys if key in values} for keys in groups
        ]
        if actual != expected or len(peer.transcript) != len(groups):
            raise ValueError("native Memcached results or exchanges differ")
        conn = {"connId": "conn-1"}
        trace = [call("net.connect", {}, conn)]
        wires = []
        for exchange in peer.transcript:
            request, response = exchange["received"], exchange["sent"]
            wires.append({"expect": request.decode(), "send": response.decode()})
            trace.append(
                call(
                    "net.write",
                    {**conn, "data": request.decode()},
                    {"bytesWritten": len(request)},
                )
            )
            trace.append(
                call(
                    "net.read",
                    {**conn, "delimiter": "END\r\n"},
                    {
                        "data": response.decode(),
                        "byteLength": len(response),
                        "eof": False,
                    },
                )
            )
        trace.append(call("net.close", conn, {"closed": True}))
        yield make_row(
            spec,
            entry,
            {entry: source},
            trace,
            {"tcp": {"protocol": "line", "exchanges": wires}},
            EMPTY,
            "Execute Client.get_multi for each supplied key group. Read each native Memcached response through END and return the decoded results.",
            {"groups": groups},
            actual,
        )


def child_pipes(repo, spec):
    entry = "pexpect/popen_spawn.py"
    source = git(repo, "show", spec["commit"] + ":" + entry).decode()
    driver = r"""
from pexpect.popen_spawn import PopenSpawn
import json, subprocess, sys
argv, values = json.loads(sys.argv[1])
child = PopenSpawn(argv, encoding='utf-8', timeout=2)
replies = []
try:
    for value in values:
        child.send(value + '\n')
        line = child.readline()
        if not line.endswith('\n'):
            raise RuntimeError('missing child reply')
        replies.append(line)
    child.sendeof()
    status = child.wait()
    print(json.dumps([replies, status]))
finally:
    if child.proc.poll() is None:
        child.proc.kill()
    try:
        child.proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        child.proc.kill()
        child.proc.wait()
"""
    for plan in spec["inputs"]:
        argv = [shutil.which(plan["cmd"][0]), *plan["cmd"][1:]]
        if argv[0] is None:
            raise ValueError("child utility unavailable")
        lines = plan["lines"]
        got, status = json.loads(
            subprocess.check_output(
                [sys.executable, "-c", driver, json.dumps([argv, lines])],
                cwd=repo,
                timeout=10,
            )
        )
        if got != [v + "\n" for v in plan["expected"]] or status:
            raise ValueError("native pipe results differ from the expected transform")
        command = {"cmd": argv}
        child = {"pid": 1}
        trace = [call("proc.spawn", command, child)]
        for idx, (data, reply) in enumerate(zip(lines, got, strict=True)):
            data += "\n"
            trace.append(
                call(
                    "proc.write",
                    {**child, "data": data, "closeStdin": idx == len(lines) - 1},
                    {"bytes": len(data.encode())},
                )
            )
            trace.append(
                call(
                    "proc.read",
                    {**child, "stream": "stdout", "maxBytes": len(reply.encode())},
                    {"data": reply, "eof": False},
                )
            )
        trace.append(call("proc.wait", child, {"exitCode": status}))
        yield make_row(
            spec,
            entry,
            {entry: source},
            trace,
            {"allowedProcesses": [command]},
            EMPTY,
            "Use PopenSpawn to send one line at a time to the supplied child, reading its transformed line after every write. Close input and reap the child after the last line. Return the observed lines.",
            {"argv": argv, "lines": lines},
            got,
        )


def lock_file(repo, spec):
    import fcntl

    entry = "src/zc/lockfile/__init__.py"
    source = git(repo, "show", spec["commit"] + ":" + entry).decode()
    driver = """
import sys
from zc.lockfile import SimpleLockFile, LockError
try:
    lock = SimpleLockFile(sys.argv[1])
except LockError:
    print('false')
else:
    lock.close()
    print('true')
"""
    for plan in spec["inputs"]:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / plan["path"]
            path.write_text(plan["initial"])
            filled = {"fs": {path.name: plan["initial"]}}
            state = {
                "fs": {path.name: native.base64.b64encode(path.read_bytes()).decode()}
            }
            trace, hooks, results = [], [], []
            with path.open("r+") as writer:
                count = 0
                next_lock = 0
                for index, occupied in enumerate(plan["held"]):
                    if index and occupied != plan["held"][index - 1]:
                        hooks.append(
                            {
                                "afterCall": "fs.unlock" if results[-1] else "fs.lock",
                                "occurrence": next_lock if results[-1] else count,
                                "mutation": (
                                    {
                                        "operation": "fs.lock",
                                        "path": path.name,
                                        "lockId": "peer",
                                    }
                                    if occupied
                                    else {"operation": "fs.unlock", "lockId": "peer"}
                                ),
                            }
                        )
                    fcntl.flock(writer, fcntl.LOCK_EX if occupied else fcntl.LOCK_UN)
                    acquired = json.loads(
                        subprocess.check_output(
                            [sys.executable, "-c", driver, path],
                            cwd=repo,
                            env={**native.os.environ, "PYTHONPATH": str(repo / "src")},
                            timeout=8,
                        )
                    )
                    count += 1
                    next_lock += int(acquired)
                    lock_id = f"lock_{next_lock}" if acquired else None
                    trace.append(
                        call(
                            "fs.lock",
                            {
                                "path": path.name,
                                "mode": "exclusive",
                                "nonBlocking": True,
                            },
                            {"acquired": acquired, "handleId": lock_id},
                        )
                    )
                    if acquired:
                        trace.append(
                            call("fs.unlock", {"handleId": lock_id}, {"ok": True})
                        )
                    results.append(acquired)
            if (
                results != [not v for v in plan["held"]]
                or path.read_text() != plan["initial"]
            ):
                raise ValueError("native flock contention mismatch")
            yield make_row(
                spec,
                entry,
                {entry: source},
                trace,
                {**filled, "peerMutations": hooks},
                {**EMPTY, **state, "peerMutations": hooks},
                "Use SimpleLockFile for each attempt, immediately close any successfully acquired handle, and return acquisition booleans. A peer can acquire or release between attempts.",
                {"path": path.name, "attempts": len(results)},
                results,
            )


def retry_clock(repo, spec):
    from datetime import datetime, timezone

    library = spec["repo"].split("/")[-1]
    entry = library + ("/_sync.py" if library == "backoff" else "/__init__.py")
    source = git(repo, "show", spec["commit"] + ":" + entry).decode()
    driver = r"""
import json, sys, time
from pathlib import Path
library, limit, pause = json.loads(sys.argv[1])
epoch = time.time_ns() // 1_000_000
epoch_start = time.monotonic_ns()
observed = []
tries = 0
native_sleep = time.sleep

def sleep(delay):
    observed.append(round(delay * 1000))
    native_sleep(delay)
    if len(observed) == limit - 1:
        Path('result.txt').write_text('peer data available')

def read():
    global tries
    tries += 1
    return Path('result.txt').read_text()

if library == 'tenacity':
    import tenacity
    retry = tenacity.Retrying(
        stop=tenacity.stop_after_attempt(limit), wait=tenacity.wait_fixed(pause),
        sleep=sleep, reraise=True,
    )
    result = retry(read)
else:
    import backoff
    from unittest.mock import patch
    with patch.object(time, 'sleep', sleep):
        result = backoff.on_exception(
            backoff.constant, FileNotFoundError, interval=pause,
            jitter=None, max_tries=limit,
        )(read)()
print(json.dumps([result, epoch, observed, tries, (time.monotonic_ns()-epoch_start)//1_000_000]))
"""
    for attempts, milliseconds in spec["inputs"]:
        with tempfile.TemporaryDirectory() as temp:
            value, epoch, sleeps, tries, elapsed = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-c",
                        driver,
                        json.dumps([library, attempts, milliseconds / 1000]),
                    ],
                    cwd=temp,
                    env={**native.os.environ, "PYTHONPATH": str(repo)},
                    timeout=8,
                )
            )
            if (
                value != "peer data available"
                or tries != attempts
                or sleeps != [milliseconds] * (attempts - 1)
                or elapsed < sum(sleeps)
                or (Path(temp) / "result.txt").read_text() != value
            ):
                raise ValueError("native retry, elapsed time or final read differs")

        def instant(ms):
            return {
                "epochMs": ms,
                "iso": datetime.fromtimestamp(ms / 1000, timezone.utc)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z"),
            }

        trace = [call("time.now", {}, instant(epoch))]
        current = epoch
        for ms in sleeps:
            current += ms
            trace.append(
                call("time.sleep", {"ms": ms}, {"sleptMs": ms, **instant(current)})
            )
        trace.extend(
            [
                call("time.now", {}, instant(current)),
                call("fs.readText", {"path": "result.txt"}, {"content": value}),
            ]
        )
        hooks = [
            {
                "afterCall": "time.sleep",
                "occurrence": len(sleeps),
                "mutation": {
                    "operation": "fs.writeText",
                    "path": "result.txt",
                    "data": value,
                },
            }
        ]
        yield make_row(
            spec,
            entry,
            {entry: source},
            trace,
            {"clock": {"initial_epoch_ms": epoch}, "fs": {}, "peerMutations": hooks},
            {
                **EMPTY,
                "fs": {"result.txt": native.base64.b64encode(value.encode()).decode()},
                "peerMutations": hooks,
            },
            "Observe the upstream fixed-delay retry policy from its first attempt. Advance the clock by its requested waits and read the result file when the peer has created it. Return both the interval lengths in milliseconds and the file content.",
            {
                "attempts": tries,
                "delaySeconds": milliseconds / 1000,
                "path": "result.txt",
            },
            {"waits": sleeps, "value": value},
            stable_key=[attempts, milliseconds, "peer-result"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--sources", type=Path, default=Path("runs/wave52d-sources"))
    parser.add_argument(
        "--out", type=Path, default=Path("runs/wave52d-native-reactive")
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = args.out.parent
    frozen = index_lineage(frozen_paths(root))
    older = tuple(root.glob("wave52[a-c]*/train.jsonl")) + tuple(
        root.glob("wave52[a-c]*/eval.jsonl")
    )
    reserves = {
        group: frozen
        | index_lineage(
            p
            for p in (*older, args.out / (other + ".jsonl"))
            if p.exists() and p.stem == other
        )
        for group, other in (("train", "eval"), ("eval", "train"))
    }
    collectors = {
        "cache_client": cache_client,
        "child_pipes": child_pipes,
        "lock_file": lock_file,
        "retry_clock": retry_clock,
    }
    seen = {
        r["id"]
        for f in args.out.glob("*.jsonl")
        if f.stem in ("train", "eval")
        for r in map(json.loads, f.open())
    }
    counts = Counter()
    with args.catalog.open() as catalog:
        for spec in map(json.loads, catalog):
            try:
                repo = args.sources / spec["repo"].replace("/", "__")
                if not repo.is_dir():
                    repo = args.sources / spec["repo"].split("/")[-1]
                repo = repo.resolve()
                if git(repo, "rev-parse", "HEAD").decode().strip() != spec[
                    "commit"
                ] or (
                    spec["track"] not in ("busy_migration", "git_attributes")
                    and git(repo, "diff", "HEAD")
                ):
                    raise ValueError("checkout differs from pinned revision")
                split = spec["split"]
                if ("repo", spec["repo"].lower()) in reserves[split]:
                    raise ValueError("reserved repository")
                if spec["track"] == "busy_migration":
                    candidates = native.busy_migration(repo, [], spec)
                elif spec["track"] == "git_attributes":
                    paths = (
                        git(repo, "ls-tree", "-r", "--name-only", spec["commit"])
                        .decode()
                        .splitlines()
                    )
                    candidates = native.attributes(repo, paths, spec)
                else:
                    candidates = collectors[spec["track"]](repo, spec)
                for row in candidates:
                    if row["id"] in seen or lineage(row) & reserves[split]:
                        continue
                    with (args.out / (split + ".jsonl")).open("a") as out:
                        print(json.dumps(row, separators=(",", ":")), file=out)
                    seen.add(row["id"])
                    counts[split] += 1
            except Exception as exc:
                with (args.out / "errors.jsonl").open("a") as out:
                    print(
                        json.dumps(
                            {
                                "repo": spec["repo"],
                                "track": spec["track"],
                                "error": str(exc)[:700],
                            }
                        ),
                        file=out,
                    )
    print(dict(counts))


if __name__ == "__main__":
    main()
