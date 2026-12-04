#!/usr/bin/env python3
"""Record loopback HTTP, peer file rotation, and graceful signal handling by darkhttpd."""

import argparse
import base64
import http.client
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multilang.reactive import verified_messages


def record(binary, folder, source, signame):
    old, new = source.splitlines(keepends=True)[:2]
    asset = folder / "notice.txt"
    asset.write_text(old)
    args = [
        "stdbuf",
        "-oL",
        str(binary),
        str(folder),
        "--addr",
        "127.0.0.1",
        "--port",
        "0",
    ]
    proc = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        bufsize=0,
    )
    events, trace = [], []

    def call(op, arg, value):
        trace.append({"operation": op, "arguments": [arg], "result": value})

    def push(kind, **p):
        ev = {"eventId": "e" + str(len(events)), "kind": kind, **p}
        events.append(ev)
        call("event.recv", {"timeoutMs": 5000}, ev)
        return ev["eventId"]

    hook = {
        "afterCall": "event.reply",
        "occurrence": 1,
        "mutation": {"operation": "fs.writeText", "path": "notice.txt", "data": new},
    }
    try:
        log = b""
        deadline = time.monotonic() + 5
        while not (m := re.search(rb"listening on: http://127.0.0.1:(\d+)/", log)):
            if not select.select(
                [proc.stdout], [], [], max(0, deadline - time.monotonic())
            )[0]:
                raise TimeoutError("darkhttpd startup timed out")
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                raise ValueError("daemon closed startup pipe")
            log += chunk
        port = int(m[1])
        for method, path in [
            ("GET", "/notice.txt"),
            ("HEAD", "/notice.txt"),
            ("GET", "/notice.txt"),
        ]:
            eid = push("http_req", method=method, path=path, headers={}, body="")
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                for attempt in range(20):
                    try:
                        conn.request(method, path)
                        break
                    except ConnectionRefusedError:
                        conn.close()
                        if attempt == 19:
                            raise
                        time.sleep(0.025)
                resp = conn.getresponse()
                body = resp.read().decode()
                headers = {
                    k.lower(): v
                    for k, v in resp.getheaders()
                    if k.lower()
                    not in (
                        "server",
                        "date",
                        "last-modified",
                        "connection",
                        "keep-alive",
                    )
                }
            finally:
                conn.close()
            if method == "GET":
                if body != asset.read_text() or resp.status != 200:
                    raise ValueError("daemon returned stale data")
                call("fs.readText", {"path": "notice.txt"}, {"content": body})
            call(
                "event.reply",
                {
                    "eventId": eid,
                    "status": resp.status,
                    "headers": headers,
                    "body": body,
                },
                {"ack": True},
            )
            if eid == "e0":
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import sys,pathlib;pathlib.Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())",
                        asset,
                    ],
                    input=new.encode(),
                    check=True,
                )
        push("signal", signal=signame)
        proc.send_signal(getattr(signal, signame))
        code = proc.wait(timeout=5)
        push("eof")
        if code != 0:
            raise ValueError("daemon failed graceful shutdown")
        return (
            trace,
            {"events": events, "fs": {"notice.txt": old}, "peerMutations": [hook]},
            {
                "browser": {},
                "stdout": "",
                "stderr": "",
                "fs": {"notice.txt": base64.b64encode(asset.read_bytes()).decode()},
                "peerMutations": [hook],
            },
        )
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        proc.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sha = "71dd1e983d6b18b0d4cd6f80d07b7bb1e24c5df1"
    files = {
        p: subprocess.check_output(
            ["git", "-C", args.repo, "show", sha + ":" + p]
        ).decode()
        for p in ["darkhttpd.c", "COPYING"]
    }
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        (tmp / "darkhttpd.c").write_text(files["darkhttpd.c"])
        subprocess.run(
            ["cc", "-O2", "-o", tmp / "server", tmp / "darkhttpd.c"], check=True
        )
        (tmp / "www").mkdir()
        path = args.out / "train.jsonl"
        done = {json.loads(s)["id"] for s in path.open()} if path.exists() else set()
        for sig in ("SIGTERM", "SIGINT"):
            uid = "w52b-darkhttpd-" + sig.lower()
            if uid in done:
                continue
            trace, initial, world = record(
                tmp / "server", tmp / "www", files["COPYING"], sig
            )
            if (trace, initial, world) != record(
                tmp / "server", tmp / "www", files["COPYING"], sig
            ):
                raise ValueError("daemon recordings diverged")
            task = dict(
                id=uid,
                files=files,
                language="c",
                worldMode="reactive",
                prompt="Serve the received requests using darkhttpd. The document may change between requests. Return the process exit code at EOF.",
                initialWorld=initial,
                expectedFinalWorld=world,
                expectedEffects=trace,
                expectedReturn=0,
                declaredTools=["code.load", "event.recv", "event.reply", "fs.readText"],
            )
            row = dict(
                id=uid,
                language="c",
                track="reactive_http_daemon",
                split="train",
                metadata={
                    "oss_repo": "emikulic/darkhttpd",
                    "oss_commit": sha,
                    "oss_license": "ISC",
                    "peerVerified": True,
                },
                task=task,
                messages=verified_messages(task, "darkhttpd.c"),
            )
            with path.open("a") as out:
                print(json.dumps(row, separators=(",", ":")), file=out)


if __name__ == "__main__":
    main()
