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
            }[spec["track"]]
            for row in collect(repo, paths, spec):
                if "error" in row:
                    with (args.out / "errors.jsonl").open("a") as out:
                        print(json.dumps(row), file=out)
                elif row["id"] not in done and not lineage(row) & excluded:
                    with path.open("a") as out:
                        print(json.dumps(row, separators=(",", ":")), file=out)
                    done.add(row["id"])
        except Exception as exc:
            with (args.out / "errors.jsonl").open("a") as out:
                print(json.dumps({"input": line, "error": str(exc)}), file=out)


if __name__ == "__main__":
    main()
