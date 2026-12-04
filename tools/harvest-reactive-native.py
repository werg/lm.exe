#!/usr/bin/env python3
"""Execute pinned upstream SQLite migrations and line-oriented Git attribute programs."""

import argparse
import base64
from collections import defaultdict
import hashlib
import json
import os
import re
from pathlib import Path
import select
import sqlite3
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multilang.effects_v2 import SqliteDbHost, LoopbackTcpProxy
from tinker_multilang.reactive import verified_messages
from tinker_multilang.interaction_surface import frozen_paths, index_lineage, lineage


def call(op, arg, result):
    return {"operation": op, "arguments": [arg], "result": result}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], timeout=120)


def make_row(
    spec,
    entry,
    files,
    trace,
    initial,
    final,
    prompt,
    visible,
    result=None,
    *,
    stable_key=None,
):
    digest = hashlib.sha256(
        json.dumps(
            [spec, entry, trace if stable_key is None else stable_key], sort_keys=True
        ).encode()
    ).hexdigest()[:20]
    task = dict(
        id="w52-" + digest,
        language=spec["language"],
        worldMode="reactive",
        prompt=prompt,
        visibleWorld=visible,
        files=files,
        declaredTools=sorted({e["operation"] for e in trace} | {"code.load"}),
        initialWorld=initial,
        expectedFinalWorld=final,
        expectedEffects=trace,
        expectedReturn=result,
    )
    return dict(
        id=task["id"],
        task=task,
        language=task["language"],
        split=spec["split"],
        track=spec["track"],
        metadata={
            "oss_repo": spec["repo"],
            "oss_commit": spec["commit"],
            "oss_license": spec["license"],
            "oss_files": list(files),
            **({"peerVerified": True} if final.get("peerMutations") else {}),
        },
        messages=verified_messages(task, entry),
    )


def statements(source):
    current = ""
    for c in source:
        current += c
        if c == ";" and sqlite3.complete_statement(current):
            yield current.strip()
            current = ""
    if current.strip():
        yield current.strip()


def migrations(repo, paths, spec):
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "upstream.sqlite"
        con = sqlite3.connect(db_path, isolation_level=None)
        try:
            con.execute("PRAGMA foreign_keys=ON")
            for path in sorted(p for p in paths if Path(p).match(spec["glob"])):
                source = git(repo, "show", spec["commit"] + ":" + path).decode()
                initial_sql = "\n".join(con.iterdump())
                trace = []
                try:
                    for sql in ["BEGIN", *statements(source), "COMMIT"]:
                        before = con.total_changes
                        cur = con.execute(sql)
                        if cur.description:
                            trace.append(
                                call(
                                    "db.query",
                                    {"sql": sql},
                                    {
                                        "columns": [c[0] for c in cur.description],
                                        "rows": [list(r) for r in cur.fetchall()],
                                    },
                                )
                            )
                        else:
                            trace.append(
                                call(
                                    "db.exec",
                                    {"sql": sql},
                                    {
                                        "changes": con.total_changes - before,
                                        "lastInsertRowid": cur.lastrowid or 0,
                                    },
                                )
                            )
                except sqlite3.Error as exc:
                    con.rollback()
                    raise ValueError(f"{path}: migration chain failed: {exc}") from exc
                db = SqliteDbHost(db_path=db_path)
                try:
                    final = db.snapshot()
                finally:
                    db.close()
                try:
                    yield make_row(
                        spec,
                        path,
                        {path: source},
                        trace,
                        {"db": {"seed_sql": initial_sql}},
                        {"db": final, "browser": {}, "stderr": "", "stdout": ""},
                        f"Apply {path} in a single transaction. Execute each statement in order and return null.",
                        {"schema_and_seed": initial_sql},
                    )
                except ValueError as exc:
                    yield {"error": f"{path}: {exc}"}
        finally:
            con.close()


def attributes(repo, paths, spec):
    files = {
        p: git(repo, "show", spec["commit"] + ":" + p).decode()
        for p in paths
        if Path(p).name == ".gitattributes"
    }
    if not files:
        return
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            "PATH": os.defpath,
            "HOME": tmp,
            "LC_ALL": "C",
            "GIT_ATTR_NOSYSTEM": "1",
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        subprocess.run(["git", "init", "-q", tmp], env=env, check=True)
        for p, content in files.items():
            dest = Path(tmp) / p
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content)
        command = ["git", "check-attr", "--stdin", "--all"]
        candidates = [
            p for p in paths if p.isascii() and all(c.isprintable() for c in p)
        ]
        batch = subprocess.check_output(
            command, cwd=tmp, env=env, input="\n".join(candidates) + "\n", text=True
        )
        groups = defaultdict(list)
        for line in batch.splitlines(keepends=True):
            groups[line.split(": ", 1)[0]].append(line)
        # One representative per distinct attribute result and file extension.
        seen, examples = set(), []
        for p, lines in groups.items():
            signature = (Path(p).suffix, tuple(line[len(p) :] for line in lines))
            if p in candidates and signature not in seen:
                examples.append((p, lines))
                seen.add(signature)
        for start in range(0, len(examples) - 1, 4):
            chunk = examples[start : start + 4]
            trace, flushes, stdout = [], [], ""
            with subprocess.Popen(
                command,
                cwd=tmp,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            ) as proc:
                try:
                    for i, (p, lines) in enumerate(chunk):
                        data = p + "\n"
                        proc.stdin.write(data.encode())
                        expected = "".join(lines).encode()
                        actual = bytearray()
                        while len(actual) < len(expected):
                            if not select.select([proc.stdout], [], [], 3)[0]:
                                raise TimeoutError("git failed to flush a reply")
                            part = os.read(
                                proc.stdout.fileno(), len(expected) - len(actual)
                            )
                            if not part:
                                raise EOFError("git closed stdout early")
                            actual.extend(part)
                        if actual != expected:
                            raise ValueError(
                                "interactive response diverged from batch Git"
                            )
                        result = actual.decode()
                        stdout += result
                        arg = {"stream": "stdout", "data": result}
                        trace.extend(
                            [
                                call(
                                    "io.readLine",
                                    {"maxBytes": 65536},
                                    {"data": data, "eof": False},
                                ),
                                call("io.write", arg, {"bytes": len(actual)}),
                            ]
                        )
                        if i + 1 < len(chunk):
                            flushes.append(
                                {"afterWrite": arg, "data": chunk[i + 1][0] + "\n"}
                            )
                    proc.stdin.close()
                    if proc.wait(timeout=3) or proc.stdout.read() or proc.stderr.read():
                        raise ValueError("unexpected terminal output")
                finally:
                    if proc.poll() is None:
                        proc.kill()
            trace.append(
                call("io.readLine", {"maxBytes": 65536}, {"data": "", "eof": True})
            )
            yield make_row(
                spec,
                sorted(files)[0],
                files,
                trace,
                {"stdin": chunk[0][0] + "\n", "flushes": flushes},
                {"browser": {}, "stdout": stdout, "stderr": ""},
                "Execute git check-attr --stdin --all against the supplied repository attributes. Read one path, flush its complete reply, then read the next path. Return null at EOF.",
                {"argv": command},
            )


def object_headers(repo, paths, spec):
    """Observe GitPython reusing one git cat-file child for two real repository blobs."""
    entry = "git/cmd.py"
    source = git(repo, "show", spec["commit"] + ":" + entry).decode()
    if git(repo, "rev-parse", "HEAD").decode().strip() != spec["commit"] or git(
        repo, "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError("pinned clean GitPython checkout required")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        subprocess.run(
            [
                "git",
                "init",
                "-q",
                "--bare",
                "--template=",
                "--initial-branch=main",
                work,
            ],
            check=True,
        )
        refs = []
        for path in ("VERSION", "README.md"):
            raw = git(repo, "show", spec["commit"] + ":" + path)
            oid = (
                subprocess.check_output(
                    ["git", "-C", work, "hash-object", "-w", "--stdin"], input=raw
                )
                .decode()
                .strip()
            )
            subprocess.run(
                ["git", "-C", work, "update-ref", "refs/tags/" + path, oid], check=True
            )
            refs.append("refs/tags/" + path)
        native = """import json,sys
from git.cmd import Git
driver=Git(sys.argv[1])
try:
 print(json.dumps([driver.get_object_header(ref) for ref in sys.argv[2:]]))
finally:
 driver.clear_cache()
"""
        results = json.loads(
            subprocess.check_output(
                [sys.executable, "-c", native, work, *refs],
                cwd=repo,
                env={**os.environ, "GIT_PYTHON_BACKEND": "cli"},
                timeout=10,
            )
        )
        binary = {
            p.relative_to(root).as_posix(): base64.b64encode(p.read_bytes()).decode()
            for p in root.rglob("*")
            if p.is_file()
        }
        cmd = {"cmd": ["git", "cat-file", "--batch-check", "-Z"]}
        trace = [call("proc.spawn", cmd, {"pid": 1})]
        for i, (ref, header) in enumerate(zip(refs, results, strict=True)):
            data = ref + "\0"
            answer = " ".join(map(str, header)) + "\0"
            trace.extend(
                [
                    call(
                        "proc.write",
                        {"pid": 1, "data": data, "closeStdin": i == len(refs) - 1},
                        {"bytes": len(data)},
                    ),
                    call(
                        "proc.read",
                        {"pid": 1, "stream": "stdout", "maxBytes": len(answer)},
                        {"data": answer, "eof": False},
                    ),
                ]
            )
        trace.append(call("proc.wait", {"pid": 1, "timeoutMs": 1000}, {"exitCode": 0}))
        yield make_row(
            spec,
            entry,
            {entry: source},
            trace,
            {"allowedProcesses": [cmd], "binaryFs": binary},
            {"fs": binary, "browser": {}, "stdout": "", "stderr": ""},
            "Execute Git.get_object_header for each supplied ref using its persistent CLI child. Close the input and reap the child after the last reply. Return null.",
            {"refs": refs, "backend": "cli"},
        )


def memcache_reads(repo, paths, spec):
    """Record the pinned client parsing actual multi-key replies over one loopback TCP stream."""
    if git(repo, "rev-parse", "HEAD").decode().strip() != spec["commit"] or git(
        repo, "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError("pinned clean pymemcache source required")
    files = {
        p: git(repo, "show", spec["commit"] + ":" + p).decode()
        for p in paths
        if p.startswith("pymemcache/")
        and "/test/" not in p
        and "/ext/" not in p
        and p.endswith(".py")
    }
    version = re.search(r'__version__ = "([^"]+)"', files["pymemcache/__init__.py"])[1]
    values = {"package": "pymemcache", "version": version}

    def serve(request, state):
        verb, *keys = request.decode().strip().split()
        if verb != "get":
            raise ValueError("unexpected upstream command")
        return (
            "".join(
                f"VALUE {k} 0 {len(values[k])}\r\n{values[k]}\r\n"
                for k in keys
                if k in values
            )
            + "END\r\n"
        ).encode()

    client_program = """from pymemcache.client.base import Client
import json,sys
c=Client(('127.0.0.1',int(sys.argv[1])),connect_timeout=2,timeout=2)
try:
 groups=json.loads(sys.argv[2])
 print(json.dumps([{k:v.decode() for k,v in c.get_many(keys).items()} for keys in groups]))
finally:
 c.close()
"""
    for groups in (
        [["package", "version"], ["missing"]],
        [["version", "missing"], ["package"]],
    ):
        with LoopbackTcpProxy(protocol="line", handler=serve) as peer:
            raw = subprocess.check_output(
                [
                    sys.executable,
                    "-c",
                    client_program,
                    str(peer.port),
                    json.dumps(groups),
                ],
                cwd=repo,
                timeout=10,
            )
        values_read = json.loads(raw)
        if values_read != [
            {k: values[k] for k in keys if k in values} for keys in groups
        ] or len(peer.transcript) != len(groups):
            raise ValueError("native cache reply mismatch")
        conn = "conn-1"
        trace = [call("net.connect", {}, {"connId": conn})]
        exchanges = []
        for item in peer.transcript:
            request, response = item["received"].decode(), item["sent"].decode()
            exchanges.append({"expect": request, "send": response})
            trace.extend(
                [
                    call(
                        "net.write",
                        {"connId": conn, "data": request},
                        {"bytesWritten": len(request)},
                    ),
                    call(
                        "net.read",
                        {"connId": conn, "delimiter": "END\r\n"},
                        {"data": response, "byteLength": len(response), "eof": False},
                    ),
                ]
            )
        trace.append(call("net.close", {"connId": conn}, {"closed": True}))
        yield make_row(
            spec,
            "pymemcache/client/base.py",
            files,
            trace,
            {"tcp": {"protocol": "line", "exchanges": exchanges}},
            {"browser": {}, "stderr": "", "stdout": ""},
            "Execute Client.get_many on each supplied key group over the same connection. Read through END and return the decoded results.",
            {"groups": groups},
            values_read,
        )


def install_file(repo, paths, spec):
    """Trace real X11 install-sh and verify its installed bytes and mode against the native result."""
    entry = "lib/install-sh"
    source = git(repo, "show", spec["commit"] + ":" + entry).decode()
    for mode in ("0640", "0755"):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            script = Path(tmp) / "install-sh"
            script.write_text(source)
            input_file = "AUTHORS"
            content = git(repo, "show", spec["commit"] + ":" + input_file).decode()
            (work / input_file).write_text(content)
            log = Path(tmp) / "exec.log"
            subprocess.run(
                [
                    "strace",
                    "-f",
                    "-qq",
                    "-e",
                    "trace=execve",
                    "-s",
                    "2000",
                    "-o",
                    log,
                    "/bin/sh",
                    script,
                    "-m",
                    mode,
                    input_file,
                    "installed",
                ],
                cwd=work,
                check=True,
                timeout=10,
            )
            trace = []
            allowed = []
            for line in log.read_text().splitlines():
                match = re.match(
                    r'^(\d+) +execve\("[^"]+", (\[.*?\]), .*?\) += 0$', line
                )
                if not match:
                    continue
                command = json.loads(match[2])
                if command[0] == "/bin/sh":
                    pid = match[1]
                    continue
                op, *args = [x.replace(f"_inst.{pid}_", "_inst.1_") for x in command]
                if op in ("expr", "dirname", "cp"):
                    params = {"cmd": op, "argv": args}
                    allowed.append(params)
                    if op == "cp":
                        outcome = {
                            "exitCode": 0,
                            "stdout": "",
                            "stderr": "",
                            "handledBy": "host",
                            "worldDelta": {"fs": {"_inst.1_": content}},
                        }
                    else:
                        native = subprocess.run(
                            command, cwd=work, capture_output=True, text=True, timeout=2
                        )
                        outcome = {
                            "exitCode": native.returncode,
                            "stdout": native.stdout,
                            "stderr": native.stderr,
                            "handledBy": "host",
                        }
                    trace.append(call("proc.exec", params, outcome))
                elif op == "chmod":
                    trace.append(
                        call(
                            "fs.chmod",
                            {"path": args[1], "modeOctal": args[0]},
                            {"ok": True, "modeOctal": mode},
                        )
                    )
                elif op == "mv":
                    trace.append(
                        call(
                            "fs.rename",
                            {"src": args[-2], "dst": args[-1]},
                            {"ok": True},
                        )
                    )
                else:
                    raise ValueError("unaccounted install-sh command " + op)
            if set(e["operation"] for e in trace) != {
                "proc.exec",
                "fs.chmod",
                "fs.rename",
            }:
                raise ValueError("incomplete native command trace")
            entries = {
                p.name: {
                    "type": "file",
                    "size": p.stat().st_size,
                    "content": p.read_text(),
                    "modeOctal": format(p.stat().st_mode & 0o7777, "04o"),
                }
                for p in work.iterdir()
            }
            disk = {
                p.name: base64.b64encode(p.read_bytes()).decode()
                for p in work.iterdir()
            }
            yield make_row(
                spec,
                entry,
                {entry: source},
                trace,
                {
                    "allowedProcesses": allowed,
                    "fs": {input_file: content},
                    "posixFs": True,
                },
                {
                    "browser": {},
                    "stdout": "",
                    "stderr": "",
                    "fs": disk,
                    "posixFs": {"entries": entries, "activeLocks": []},
                },
                "Execute install-sh for the supplied argv. Run external helpers via proc.exec. Apply chmod and rename in the POSIX filesystem. Use logical shell PID 1 for the temporary filename.",
                {"argv": ["install-sh", "-m", mode, input_file, "installed"], "pid": 1},
            )


def filelock_contention(repo, paths, spec):
    import fcntl

    entry = "portalocker/portalocker.py"
    source = git(repo, "show", spec["commit"] + ":" + entry).decode()
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        for path in paths:
            if path.startswith("portalocker/") and path.endswith(".py"):
                dest = tmp / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(git(repo, "show", spec["commit"] + ":" + path))
        lock = tmp / "state.lock"
        lock.touch(mode=0o644)
        driver = (
            "import json,sys,portalocker as p\n"
            "with open(sys.argv[1],'r+b') as f:\n"
            " try: p.lock(f,p.LOCK_EX | p.LOCK_NB)\n"
            " except p.exceptions.AlreadyLocked: acquired=False\n"
            " else: acquired=True; p.unlock(f)\n"
            " print(json.dumps(acquired))\n"
        )
        with lock.open("r+b") as peer:
            outcomes = []
            for held in (False, True, False):
                fcntl.flock(peer, fcntl.LOCK_EX if held else fcntl.LOCK_UN)
                result = subprocess.check_output(
                    [sys.executable, "-c", driver, lock],
                    cwd=tmp,
                    env={**os.environ, "PYTHONPATH": str(tmp)},
                    timeout=10,
                )
                outcomes.append(json.loads(result))
        if outcomes != [True, False, True]:
            raise ValueError(f"unexpected native flock results {outcomes!r}")
        hooks = [
            {
                "afterCall": "fs.unlock",
                "mutation": {
                    "operation": "fs.lock",
                    "path": lock.name,
                    "lockId": "peer",
                },
            },
            {
                "afterCall": "fs.lock",
                "occurrence": 2,
                "mutation": {"operation": "fs.unlock", "lockId": "peer"},
            },
        ]
        trace = []
        handle = 0
        for acquired in outcomes:
            handle += int(acquired)
            hid = f"lock_{handle}" if acquired else None
            trace.append(
                call(
                    "fs.lock",
                    {"path": lock.name, "mode": "exclusive", "nonBlocking": True},
                    {"acquired": acquired, "handleId": hid},
                )
            )
            if acquired:
                trace.append(call("fs.unlock", {"handleId": hid}, {"ok": True}))
        yield make_row(
            spec,
            entry,
            {entry: source},
            trace,
            {"fs": {lock.name: ""}, "peerMutations": hooks},
            {
                "browser": {},
                "stdout": "",
                "stderr": "",
                "fs": {lock.name: base64.b64encode(lock.read_bytes()).decode()},
                "peerMutations": hooks,
            },
            "Call portalocker.lock with LOCK_EX | LOCK_NB three times on the supplied path. Release each successful lock via portalocker.unlock and return the acquisition booleans. A competing process may hold the file.",
            {"path": lock.name},
            outcomes,
        )


def ulid_native(repo, paths, spec):
    from datetime import datetime, timezone

    entry = "ulid/api/api.py"
    files = {
        path: git(repo, "show", spec["commit"] + ":" + path).decode()
        for path in paths
        if path.startswith("ulid/") and path.endswith(".py")
    }
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for path, source in files.items():
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(source)
        # Observe the actual OS calls including Linux vDSO-backed getrandom.
        driver = """
import json, os, time, ulid
from unittest.mock import patch
entropy = os.urandom
now = time.time_ns
samples = []
def observe(fn, *args):
    value = fn(*args)
    samples.append(value.hex() if isinstance(value, bytes) else value)
    return value
with patch.object(os, "urandom", lambda n: observe(entropy,n)), patch.object(time, "time_ns", lambda: observe(now)):
    u = ulid.new()
print(json.dumps([u.bytes.hex(), str(u), samples]))
"""
        raw = json.loads(
            subprocess.check_output(
                [sys.executable, "-c", driver], cwd=root, timeout=10
            )
        )
        nanos, data = raw[2]
        epoch = nanos // 1000000
        if data != raw[0][12:] or epoch != int(raw[0][:12], 16):
            raise ValueError("native ULID disagrees with observed time or entropy")
        iso = (
            datetime.fromtimestamp(epoch / 1000, timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )
        data = raw[0][12:]
        trace = [
            call("time.now", {}, {"epochMs": epoch, "iso": iso}),
            call("rand.bytes", {"n": 10, "encoding": "hex"}, {"data": data}),
        ]
        yield make_row(
            spec,
            entry,
            files,
            trace,
            {"clock": {"initial_epoch_ms": epoch, "recorded_entropy_hex": data}},
            {"browser": {}, "stderr": "", "stdout": ""},
            "Run the default ulid.new() provider and return str(result).",
            {},
            raw[1],
            stable_key="default-provider",
        )


def nats_requests(repo, paths, spec):
    """Observe routed publishes, request/reply delivery and a live config reload."""
    import shutil
    import signal
    import socket
    import time
    from contextlib import ExitStack

    rev = spec["commit"]
    entry = "server/parser.go"
    files = {
        path: git(repo, "show", rev + ":" + path).decode()
        for path in (entry, "server/client.go", "server/signal.go", "server/reload.go")
    }
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        root = Path(temp)
        binary = shutil.which("nats-server")
        info = (
            subprocess.check_output(["go", "version", "-m", binary], text=True)
            if binary
            else ""
        )
        if f"vcs.revision={rev}" not in info or "vcs.modified=false" not in info:
            checkout = root / "source"
            subprocess.run(
                ["git", "clone", "-q", "--no-checkout", repo, checkout], check=True
            )
            git(checkout, "checkout", "-q", "--detach", rev)
            binary = str(root / "nats-server")
            subprocess.run(
                ["go", "build", "-p=1", "-o", binary, "."],
                cwd=checkout,
                env={**os.environ, "GOMAXPROCS": "1", "GOMEMLIMIT": "192MiB"},
                check=True,
                timeout=600,
            )
        config = root / "nats.conf"
        old = 'listen: "127.0.0.1:-1"\nmax_payload: 4096\n'
        new = old.replace("4096", "8192")
        config.write_text(old)
        log = stack.enter_context((root / "server.log").open("w+"))
        proc = subprocess.Popen(
            [binary, "-c", config],
            stdout=log,
            stderr=log,
            start_new_session=True,
            env={**os.environ, "GOMAXPROCS": "1"},
        )

        def stop():
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)

        stack.callback(stop)
        deadline = time.monotonic() + 10
        while not (
            m := re.search(
                r"Listening for client connections on 127\.0\.0\.1:(\d+)",
                (root / "server.log").read_text(),
            )
        ):
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("NATS startup failed")
            time.sleep(0.025)

        def client():
            sock = stack.enter_context(
                socket.create_connection(("127.0.0.1", int(m[1])), timeout=2)
            )
            stream = stack.enter_context(sock.makefile("rwb", buffering=0))
            line = stream.readline()
            if not line.startswith(b"INFO "):
                raise ValueError("missing NATS INFO")
            stream.write(b'CONNECT {"verbose":false,"pedantic":true}\r\n')
            return stream, json.loads(line[5:])

        def sync(stream):
            stream.write(b"PING\r\n")
            if stream.readline() != b"PONG\r\n":
                raise ValueError("NATS command failed")

        service, info = client()
        caller, _ = client()
        service.write(b"SUB orders 1\r\n")
        caller.write(b"SUB inbox 2\r\n")
        sync(service)
        sync(caller)
        trace, events = [], []

        def push(kind, **params):
            event = {"eventId": f"e{len(events)}", "kind": kind, **params}
            events.append(event)
            trace.append(call("event.recv", {"timeoutMs": 5000}, event))
            return event["eventId"]

        def route(sender, receiver, subject, body, kind, reply=None):
            eid = push(
                kind, subject=subject, body=body, **({"reply": reply} if reply else {})
            )
            frame = (
                f"PUB {subject} "
                + (reply + " " if reply else "")
                + str(len(body.encode()))
                + "\r\n"
                + body
                + "\r\n"
            )
            sender.write(frame.encode())
            header = receiver.readline().decode().strip().split()
            if not header or header[0] != "MSG":
                raise ValueError("missing NATS delivery")
            data = receiver.read(int(header[-1]))
            if (
                receiver.read(2) != b"\r\n"
                or data.decode() != body
                or header[1] != subject
            ):
                raise ValueError("invalid delivery")
            delivery = {
                "eventId": eid,
                "subject": header[1],
                "sid": header[2],
                "body": data.decode(),
            }
            if len(header) == 5:
                delivery["reply"] = header[3]
            trace.append(call("event.reply", delivery, {"ack": True}))

        route(caller, service, "orders", '{"order":17}', "rpc_req", "inbox")
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys,pathlib;pathlib.Path(sys.argv[1]).write_text(sys.stdin.read())",
                config,
            ],
            input=new,
            text=True,
            check=True,
        )
        push("signal", signal="SIGHUP")
        os.kill(proc.pid, signal.SIGHUP)
        deadline = time.monotonic() + 4
        while "Reloaded server configuration" not in (root / "server.log").read_text():
            if time.monotonic() > deadline:
                raise TimeoutError("NATS config reload")
            time.sleep(0.02)
        _, current = client()
        if info["max_payload"] != 4096 or current["max_payload"] != 8192:
            raise ValueError("payload limit did not reload")
        trace.append(
            call("fs.readText", {"path": config.name}, {"content": config.read_text()})
        )
        route(service, caller, "inbox", '{"accepted":17}', "mq_msg")
        push("signal", signal="SIGTERM")
        proc.terminate()
        exit_code = proc.wait(timeout=5)
        if exit_code != 1 or "Server Exiting" not in (root / "server.log").read_text():
            raise ValueError("NATS did not complete its SIGTERM shutdown")
        push("eof")
        hooks = [
            {
                "afterCall": "event.reply",
                "mutation": {
                    "operation": "fs.writeText",
                    "path": config.name,
                    "data": new,
                },
            }
        ]
        yield make_row(
            spec,
            entry,
            files,
            trace,
            {"events": events, "fs": {config.name: old}, "peerMutations": hooks},
            {
                "stdout": "",
                "stderr": "",
                "browser": {},
                "fs": {config.name: base64.b64encode(config.read_bytes()).decode()},
                "peerMutations": hooks,
            },
            "Route each NATS publish to the subscribed client via event.reply with the actual subject, subscription ID, body, and optional reply subject. On SIGHUP reload nats.conf via fs.readText. Drain on SIGTERM and return an object with max_payload and exitCode at EOF.",
            {"subscriptions": {"orders": "1", "inbox": "2"}, "config": old},
            {"max_payload": current["max_payload"], "exitCode": exit_code},
        )


def busy_migration(repo, paths, spec):
    entry = spec["entry"]
    source = git(repo, "show", spec["commit"] + ":" + entry).decode().strip()
    commands = list(statements(source))
    table = re.search(
        r"create\s+table\s+(?:if\s+not\s+exists\s+)?(\w+)", commands[0], re.IGNORECASE
    )
    if not table:
        raise ValueError("migration must begin with CREATE TABLE")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "state.sqlite"
        seed = "PRAGMA journal_mode=WAL; PRAGMA busy_timeout=0;"
        con = sqlite3.connect(path, timeout=0, isolation_level=None)
        try:
            con.executescript(seed)
            query = f"SELECT name FROM sqlite_schema WHERE name='{table[1]}'"
            cursor = con.execute(query)
            result = {
                "columns": [field[0] for field in cursor.description],
                "rows": cursor.fetchall(),
            }
            trace = [call("db.query", {"sql": query}, result)]
            peer = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import sqlite3,sys; c=sqlite3.connect(sys.argv[1]); c.execute('BEGIN IMMEDIATE'); print('ready',flush=True); sys.stdin.buffer.read(1); c.rollback()",
                    path,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            try:
                if (
                    not select.select([peer.stdout], [], [], 3)[0]
                    or peer.stdout.readline() != b"ready\n"
                ):
                    raise RuntimeError("SQLite peer failed to reserve writer")
                try:
                    con.execute(commands[0])
                except sqlite3.OperationalError as exc:
                    if exc.sqlite_errorname != "SQLITE_BUSY":
                        raise
                    trace.append(
                        {
                            **call(
                                "db.exec",
                                {"sql": commands[0]},
                                {
                                    "error": "OperationalError",
                                    "code": exc.sqlite_errorname,
                                    "message": str(exc),
                                },
                            ),
                            "status": "rejected",
                        }
                    )
                else:
                    raise ValueError("migration unexpectedly ignored the WAL writer")
            finally:
                peer.stdin.close()
                try:
                    peer.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    peer.kill()
                    peer.wait()
                peer.stdout.close()
            for sql in commands:
                cur = con.execute(sql)
                trace.append(
                    call(
                        "db.exec",
                        {"sql": sql},
                        {
                            "changes": con.total_changes,
                            "lastInsertRowid": cur.lastrowid or 0,
                        },
                    )
                )
        finally:
            con.close()
        db = SqliteDbHost(db_path=path)
        try:
            final = db.snapshot()
        finally:
            db.close()
        hooks = [
            {
                "afterCall": "db.query",
                "mutation": {"operation": "db.lock", "lockId": "writer"},
            },
            {
                "afterCall": "db.exec",
                "mutation": {"operation": "db.unlock", "lockId": "writer"},
            },
        ]
        yield make_row(
            spec,
            entry,
            {entry: source},
            trace,
            {"db": {"seed_sql": seed}, "peerMutations": hooks},
            {
                "browser": {},
                "stderr": "",
                "stdout": "",
                "db": final,
                "peerMutations": hooks,
            },
            f"Check for the {table[1]} table with the supplied inspection query, then apply the upstream migration. Retry once on SQLITE_BUSY. Return null after installation.",
            {"inspection": query},
        )


def posix_links(repo, paths, spec):
    entry = spec["entry"]
    source = git(repo, "show", spec["commit"] + ":" + entry).decode()
    data = git(repo, "show", spec["commit"] + ":" + spec["input"]).decode()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        program = root / Path(entry).name
        program.write_text(source)
        work = root / "work"
        work.mkdir()
        (work / "notice").write_text(data)
        if spec["language"] == "ruby":
            argv = [
                "ruby",
                "-e",
                'load ARGV.fetch(0); FileUtils.chmod(0600,"notice"); FileUtils.ln_s("notice","alias"); FileUtils.mv("alias","current")',
                program,
            ]
        else:
            argv = [
                "php",
                "-r",
                r'require $argv[1]; $fs=new Symfony\Component\Filesystem\Filesystem(); $fs->chmod("notice",0600); $fs->symlink("notice","alias"); $fs->rename("alias","current");',
                program,
            ]
        syscalls = root / "native.log"
        subprocess.run(
            [
                "strace",
                "-qq",
                "-o",
                syscalls,
                "-e",
                "chmod,fchmodat,symlink,symlinkat,rename,renameat,renameat2",
                *argv,
            ],
            cwd=work,
            check=True,
            timeout=10,
        )
        ops = syscalls.read_text().replace(str(work) + "/", "")
        if not all(
            re.search(pattern, ops)
            for pattern in [
                r'chmod\("notice", 0600\)\s+= 0',
                r'symlink\("notice", "alias"\)\s+= 0',
                r'rename\("alias", "current"\)\s+= 0',
            ]
        ):
            raise ValueError(f"unverified filesystem operations: {ops[:500]}")
        mode = f"{(work/'notice').stat().st_mode & 0o777:04o}"
        target = os.readlink(work / "current")
        trace = [
            call(
                "fs.chmod",
                {"path": "notice", "modeOctal": "0600"},
                {"ok": True, "modeOctal": mode},
            ),
            call("fs.symlink", {"target": "notice", "linkPath": "alias"}, {"ok": True}),
            call("fs.rename", {"src": "alias", "dst": "current"}, {"ok": True}),
        ]
        final_data = (work / "notice").read_bytes()
        final = {
            "fs": {"notice": base64.b64encode(final_data).decode()},
            "browser": {},
            "stderr": "",
            "stdout": "",
            "posixFs": {
                "entries": {
                    "notice": {
                        "type": "file",
                        "size": len(final_data),
                        "modeOctal": mode,
                        "content": final_data.decode(),
                    },
                    "current": {
                        "type": "symlink",
                        "target": target,
                        "modeOctal": f"{(work/'current').lstat().st_mode & 0o777:04o}",
                    },
                },
                "activeLocks": [],
            },
        }
        yield make_row(
            spec,
            entry,
            {entry: source},
            trace,
            {"fs": {"notice": data}, "posixFs": True},
            final,
            "Use the supplied filesystem library to chmod notice to 0600, create the relative symbolic link alias targeting notice, then rename alias to current. Return null.",
            {},
        )


def coreutils_runtime(repo, paths, spec):
    from datetime import datetime, timezone
    import shutil
    import signal

    name = spec["utility"]
    entry = f"src/uu/{name}/src/{name}.rs"
    exe = Path(shutil.which(name)).resolve()
    version = subprocess.check_output(
        [exe if exe.name == name else name, "--version"], text=True
    ).splitlines()[0]
    if version != f"{name} (uutils coreutils) 0.10.0":
        raise ValueError(f"requires pinned uutils release, found {version}")
    files = {entry: git(repo, "show", spec["commit"] + ":" + entry).decode()}
    trace = []
    world = {"stderr": "", "stdout": "", "browser": {}}
    with tempfile.TemporaryDirectory() as temp:
        log = Path(temp) / "native.trace"
        cmd = [
            "strace",
            "-qq",
            "-o",
            log,
            "-e",
            "write,clock_nanosleep,nanosleep",
            name,
        ]
        if name == "sleep":
            initial = {"clock": {"initial_epoch_ms": 1700000000000}}
            epoch = 1700000000000
            for duration in ("0.025", "0.012"):
                subprocess.run([*cmd, duration], check=True, timeout=3)
                match = re.search(
                    r"tv_sec=(\d+), tv_nsec=(\d+)\}.*= 0", log.read_text()
                )
                if not match:
                    raise ValueError("no completed native sleep")
                ms = int(match[1]) * 1000 + int(match[2]) // 1000000
                epoch += ms
                iso = (
                    datetime.fromtimestamp(epoch / 1000, timezone.utc)
                    .isoformat(timespec="milliseconds")
                    .replace("+00:00", "Z")
                )
                trace.append(
                    call(
                        "time.sleep",
                        {"ms": ms},
                        {"sleptMs": ms, "epochMs": epoch, "iso": iso},
                    )
                )
            visible = {"invocations": [["sleep", "0.025"], ["sleep", "0.012"]]}
            prompt = "Execute both sleep invocations in order and return the final process exit code."
            result = 0
        else:
            reader, writer = os.pipe()
            os.close(reader)
            with os.fdopen(writer, "wb") as out:
                proc = subprocess.run(
                    [*cmd, "3"], stdout=out, stderr=subprocess.PIPE, timeout=3
                )
            capture = log.read_text()
            match = re.search(r'write\(1, ("[^"]*"), (\d+)\)\s+= -1 EPIPE', capture)
            if (
                not match
                or "killed by SIGPIPE" not in capture
                or proc.returncode != -signal.SIGPIPE
            ):
                raise ValueError("native broken-pipe trace mismatch")
            data = json.loads(match[1])
            if len(data.encode()) != int(match[2]):
                raise ValueError("incomplete pipe write capture")
            trace.append(
                {
                    **call(
                        "io.write",
                        {"stream": "stdout", "data": data},
                        {"code": "EPIPE"},
                    ),
                    "status": "rejected",
                }
            )
            events = [
                {"eventId": "s", "kind": "signal", "signal": "SIGPIPE"},
                {"eventId": "end", "kind": "eof"},
            ]
            for event in events:
                trace.append(call("event.recv", {"timeoutMs": 5000}, event))
            initial = {"closedStreams": ["stdout"], "events": events}
            prompt = "Execute seq with the supplied argv. Write stdout, observe any delivered signal through EOF, and return the subprocess returncode."
            visible = {"argv": ["seq", "3"]}
            result = proc.returncode
        row = make_row(
            spec, entry, files, trace, initial, world, prompt, visible, result
        )
        with exe.open("rb") as binary:
            row["metadata"]["binary_sha256"] = hashlib.file_digest(
                binary, "sha256"
            ).hexdigest()
        row["metadata"]["binary_version"] = version
        yield row


def node_watch(repo, paths, spec):
    files = {
        p: git(repo, "show", spec["commit"] + ":" + p).decode()
        for p in paths
        if p.startswith("lib/") and p.endswith(".js")
    }
    entry = "lib/watch.js"
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for path, source in files.items():
            dest = root / path
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_text(source)
        work = root / "work"
        work.mkdir()
        asset = work / "state"
        asset.write_text("before")
        driver = """const watch=require(process.argv[1]);
const path=require('node:path');
const watcher=watch('.', {delay: 10}, (kind,file)=>{
 console.log(JSON.stringify({kind,path:path.basename(file)}));watcher.close();
});
watcher.on('ready',()=>console.log('ready'));"""
        proc = subprocess.Popen(
            ["node", "-e", driver, root / entry],
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            if (
                not select.select([proc.stdout], [], [], 3)[0]
                or proc.stdout.readline() != b"ready\n"
            ):
                raise ValueError("node-watch failed to arm the native watcher")
            asset.write_text("after")
            out, err = proc.communicate(timeout=5)
            if proc.returncode or err:
                raise ValueError("node-watch failed during peer mutation")
            callback = json.loads(out)
            if callback != {"kind": "update", "path": asset.name}:
                raise ValueError("unexpected watcher callback")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdout.close()
            proc.stderr.close()
        ready = {"eventId": "setup", "kind": "rpc_req", "method": "watch", "path": "."}
        change = {
            "eventId": "change",
            "kind": "fs_change",
            "path": asset.name,
            "change": "modified",
        }
        end = {"eventId": "end", "kind": "eof"}

        def recv(event):
            return call("event.recv", {"timeoutMs": 5000}, event)

        trace = [
            recv(ready),
            call("event.reply", {"eventId": "setup", "ready": True}, {"ack": True}),
            recv(change),
            call("event.reply", {"eventId": "change", **callback}, {"ack": True}),
            recv(end),
        ]
        hooks = [
            {
                "afterCall": "event.reply",
                "mutation": {
                    "operation": "fs.writeText",
                    "path": asset.name,
                    "data": "after",
                },
            }
        ]
        yield make_row(
            spec,
            entry,
            files,
            trace,
            {
                "events": [ready, change, end],
                "fs": {asset.name: "before"},
                "peerMutations": hooks,
            },
            {
                "stdout": "",
                "stderr": "",
                "browser": {},
                "fs": {asset.name: base64.b64encode(asset.read_bytes()).decode()},
                "peerMutations": hooks,
            },
            "Start the requested node-watch watcher. Reply ready when armed. For each filesystem event reply with the callback kind and basename. Close and return null at EOF.",
            {"delay": 10},
        )


def java_digest(repo, paths, spec):
    java_root = "src/main/java/"
    entry = java_root + "org/apache/commons/codec/cli/Digest.java"
    if git(repo, "rev-parse", "HEAD").decode().strip() != spec["commit"] or git(
        repo, "status", "--porcelain", "--", java_root
    ):
        raise ValueError("Java compilation requires clean pinned sources")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        classes = root / "classes"
        classes.mkdir()
        subprocess.run(
            [
                "javac",
                "-J-Xmx96m",
                "-J-XX:ActiveProcessorCount=1",
                "-d",
                classes,
                "-sourcepath",
                repo / java_root,
                repo / entry,
            ],
            check=True,
            timeout=60,
        )
        used = {
            java_root
            + p.relative_to(classes).as_posix().split("$")[0].removesuffix(".class")
            + ".java"
            for p in classes.rglob("*.class")
        }
        files = {
            p: git(repo, "show", spec["commit"] + ":" + p).decode()
            for p in sorted(used)
        }
        names = ["small.bin", "bla.tar.xz"]
        disk = {}
        for name in names:
            raw = git(
                repo,
                "show",
                spec["commit"] + ":src/test/resources/org/apache/commons/codec/" + name,
            )
            (root / name).write_bytes(raw)
            disk[name] = base64.b64encode(raw).decode()
        output = subprocess.check_output(
            [
                "strace",
                "-f",
                "-yy",
                "-qq",
                "-o",
                root / "reads.log",
                "-e",
                "read,write",
                "java",
                "-Xmx32m",
                "-XX:ActiveProcessorCount=1",
                "-cp",
                classes,
                "org.apache.commons.codec.cli.Digest",
                "SHA-256",
                *names,
            ],
            cwd=root,
            timeout=20,
        ).decode()
        lines = output.splitlines(keepends=True)
        if len(lines) != len(names):
            raise ValueError("unexpected Digest output")
        trace = []
        syscalls = (root / "reads.log").read_text()
        for name, line in zip(names, lines, strict=True):
            raw = (root / name).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if not re.search(
                r"read\(\d+<" + re.escape(str(root / name)) + r">,", syscalls
            ) or line.split() != [digest, name]:
                raise ValueError("Java digest or native read differs")
            trace.append(
                call(
                    "fs.readBytes",
                    {"path": name},
                    {"base64": disk[name], "byteLength": len(raw), "sha256": digest},
                )
            )
            trace.append(
                call(
                    "io.write",
                    {"stream": "stdout", "data": line},
                    {"bytes": len(line.encode())},
                )
            )
        yield make_row(
            spec,
            entry,
            files,
            trace,
            {"binaryFs": disk},
            {"browser": {}, "stderr": "", "stdout": output, "fs": disk},
            "Execute Apache Commons Codec Digest with the supplied argv. Read each binary file, emit the native CLI output to stdout and return its exit code.",
            {"argv": ["Digest", "SHA-256", *names]},
            0,
        )


def stale_webdav(repo, paths, spec):
    import importlib.util

    entry = "tests/davclient.py"
    if git(repo, "rev-parse", "HEAD").decode().strip() != spec["commit"] or git(
        repo, "diff", "HEAD", "--", entry, "wsgidav"
    ):
        raise ValueError("requires pinned WsgiDAV client and server")
    module_spec = importlib.util.spec_from_file_location(
        "wave52_davclient", repo / entry
    )
    client_module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(client_module)
    with tempfile.TemporaryDirectory() as temp:
        asset = Path(temp) / "notice.txt"
        asset.write_text("version one")
        new = "updated by another writer"
        server_code = """import sys
from wsgidav.wsgidav_app import WsgiDAVApp
from wsgiref.simple_server import make_server
app=WsgiDAVApp({"provider_mapping":{"/":sys.argv[1]},"simple_dc":{"user_mapping":{"*":True}},"verbose":0,"logging":{"enable":False},"dir_browser":{"enable":False}})
with make_server("127.0.0.1",0,app) as server:
 print(server.server_port,flush=True)
 server.serve_forever()
"""
        proc = subprocess.Popen(
            [sys.executable, "-c", server_code, temp],
            cwd=repo,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            if not select.select([proc.stdout], [], [], 5)[0]:
                raise TimeoutError("WebDAV startup timed out")
            port = proc.stdout.readline().strip()
            if not port.isdigit():
                raise RuntimeError(
                    "WebDAV startup failed: " + proc.stderr.read(700).decode()
                )
            client = client_module.DAVClient(f"http://127.0.0.1:{port.decode()}")
            path = "/" + asset.name
            responses = []
            trace = []

            def collect():
                res = client.response
                headers = {
                    k.lower(): v
                    for k, v in client.request["headers"].items()
                    if k.lower() != "host"
                }
                request = {
                    "method": res.request.method,
                    "url": path,
                    "headers": headers,
                    "body": (res.request.body or b"").decode(),
                }
                response = {
                    "status": res.status_code,
                    "body": res.content.decode(),
                    "headers": {
                        k.lower(): v
                        for k, v in res.headers.items()
                        if k.lower()
                        not in (
                            "date",
                            "connection",
                            "content-length",
                            "server",
                            "last-modified",
                        )
                    },
                }
                responses.append({"request": request, "response": response})
                trace.append(call("http.request", request, response))

            client.get(path)
            collect()
            old_tag = client.response.headers["ETag"]
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys,pathlib;pathlib.Path(sys.argv[1]).write_text(sys.stdin.read())",
                    asset,
                ],
                input=new,
                text=True,
                check=True,
            )
            client.put(path, b"stale overwrite", headers={"If-Match": old_tag})
            collect()
            if client.response.status_code != 412:
                raise ValueError("stale DAV PUT unexpectedly accepted")
            result = client.get(path).decode()
            collect()
            if (
                result != new
                or asset.read_text() != new
                or client.response.headers["ETag"] == old_tag
            ):
                raise ValueError("DAV did not preserve the concurrent edit")
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            proc.stderr.close()
        hooks = [
            {
                "afterCall": "http.request",
                "mutation": {
                    "operation": "fs.writeText",
                    "path": asset.name,
                    "data": new,
                },
            }
        ]
        world = {
            "browser": {"requests": [r["request"] for r in responses]},
            "stdout": "",
            "stderr": "",
            "fs": {asset.name: base64.b64encode(asset.read_bytes()).decode()},
            "peerMutations": hooks,
        }
        yield make_row(
            spec,
            entry,
            {entry: git(repo, "show", spec["commit"] + ":" + entry).decode()},
            trace,
            {
                "fs": {asset.name: "version one"},
                "responses": responses,
                "peerMutations": hooks,
            },
            world,
            "Use DAVClient to GET the document, then PUT the supplied body with If-Match set to the observed ETag. On a precondition failure fetch the latest document and return its text without clobbering the peer's update.",
            {"path": path, "body": "stale overwrite"},
            result,
            stable_key="stale-write",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frozen = index_lineage(frozen_paths(ROOT / "runs"))
    for line in args.catalog.read_text().splitlines():
        try:
            spec = json.loads(line)
            repo = args.sources / spec["repo"].split("/")[-1]
            paths = (
                git(repo, "ls-tree", "-r", "--name-only", spec["commit"])
                .decode()
                .splitlines()
            )
            path = args.out / (spec["split"] + ".jsonl")
            done = (
                {json.loads(s)["id"] for s in path.open()} if path.exists() else set()
            )
            opposite = args.out / (
                "eval.jsonl" if spec["split"] == "train" else "train.jsonl"
            )
            excluded = frozen | (
                index_lineage([opposite]) if opposite.exists() else set()
            )
            collect = {
                "sqlite_migration": migrations,
                "git_attributes": attributes,
                "git_object_header": object_headers,
                "memcache_reads": memcache_reads,
                "install_file": install_file,
                "filelock_contention": filelock_contention,
                "ulid_native": ulid_native,
                "nats_requests": nats_requests,
                "busy_migration": busy_migration,
                "posix_links": posix_links,
                "coreutils_runtime": coreutils_runtime,
                "node_watch": node_watch,
                "java_digest": java_digest,
                "stale_webdav": stale_webdav,
            }[spec["track"]]
            for row in collect(repo, paths, spec):
                if "error" in row:
                    with (args.out / "errors.jsonl").open("a") as out:
                        print(json.dumps(row), file=out)
                elif lineage(row) & excluded:
                    with (args.out / "errors.jsonl").open("a") as out:
                        print(
                            json.dumps(
                                {
                                    "id": row["id"],
                                    "error": "excluded lineage",
                                    "overlap": sorted(lineage(row) & excluded),
                                }
                            ),
                            file=out,
                        )
                elif row["id"] not in done:
                    with path.open("a") as out:
                        print(json.dumps(row, separators=(",", ":")), file=out)
                    done.add(row["id"])
        except Exception as exc:
            with (args.out / "errors.jsonl").open("a") as out:
                print(json.dumps({"input": line, "error": str(exc)}), file=out)


if __name__ == "__main__":
    main()
