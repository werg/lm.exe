#!/usr/bin/env python3
"""Native Chromium-independent Wave 52 collection of protobuf and Kconfig programs."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

import pexpect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multilang.interaction_surface import (
    frozen_paths,
    index_lineage,
    lineage,
)
from tinker_multilang.reactive import verified_messages


def call(op, arg, value):
    return {"operation": op, "arguments": [arg], "result": value}


def encoded(data):
    return base64.b64encode(data).decode()


def proto(path, source, tmp):
    (tmp / path).parent.mkdir(parents=True, exist_ok=True)
    (tmp / path).write_text(source)
    command = [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
        "-I.",
        "--descriptor_set_out=descriptor.pb",
        path,
    ]
    subprocess.run(
        [
            "strace",
            "-qq",
            "-yy",
            "-e",
            "read,write,writev",
            "-o",
            "native.trace",
            *command,
        ],
        cwd=tmp,
        check=True,
        timeout=10,
        capture_output=True,
    )
    native = (tmp / "native.trace").read_text(errors="replace")
    if not any(
        f"<{tmp/path}>" in line and line.startswith("read(")
        for line in native.splitlines()
    ):
        raise ValueError("missing native schema read")
    if not any(
        f"<{tmp/'descriptor.pb'}>" in line and line.startswith(("write(", "writev("))
        for line in native.splitlines()
    ):
        raise ValueError("missing native descriptor write")
    binary = (tmp / "descriptor.pb").read_bytes()
    if len(binary) > 2048:
        raise ValueError("descriptor beyond episode budget")
    raw = source.encode()
    result = {
        "byteLength": len(raw),
        "sha256": sha256(raw).hexdigest(),
        "base64": encoded(raw),
    }
    trace = [
        call("fs.readBytes", {"path": path}, result),
        call(
            "fs.writeBytes",
            {"path": "descriptor.pb", "base64": encoded(binary)},
            {"byteLength": len(binary), "sha256": sha256(binary).hexdigest()},
        ),
    ]
    return (
        trace,
        {"fs": {path: source}},
        {"fs": {path: encoded(raw), "descriptor.pb": encoded(binary)}},
        "Run protoc -I. --descriptor_set_out=descriptor.pb "
        + path
        + ". Read the source and write the compiled descriptor as bytes. Return null on success.",
    )


def kconfig(path, source, tmp):
    target = tmp / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source)
    child = pexpect.spawn(
        sys.executable,
        ["-m", "oldconfig", path],
        cwd=str(tmp),
        env={"PATH": os.defpath, "HOME": str(tmp), "LC_ALL": "C.UTF-8"},
        encoding="utf-8",
        echo=False,
        timeout=3,
        dimensions=(30, 512),
    )
    child.delaybeforesend = None
    child.delayafterclose = 0
    trace, flushes = [], []
    stdout = ""
    try:
        for i in range(12):
            which = child.expect([r"\] |choice\[1-\d+\]: ", pexpect.EOF])
            text = child.before + (child.after if which == 0 else "")
            text = text.replace("\r\n", "\n")
            if "warning:" in text or "Traceback" in text:
                raise ValueError("unresolved Kconfig environment")
            arg = {"stream": "stdout", "data": text}
            if which == 1:
                child.close()
                if child.exitstatus != 0 or not flushes:
                    raise ValueError("no completed prompt exchange")
                config = (tmp / ".config").read_text()
                trace.append(
                    call(
                        "fs.writeText",
                        {"path": ".config", "content": config},
                        {"ok": True},
                    )
                )
                if text:
                    stdout += text
                    trace.append(call("io.write", arg, {"bytes": len(text.encode())}))
                return (
                    trace,
                    {"fs": {}, "flushes": flushes},
                    {"fs": {".config": encoded(config.encode())}, "stdout": stdout},
                    "Run Kconfiglib oldconfig on "
                    + path
                    + ". Flush each prompt and read the reply. Write .config and flush the terminal's final message. Return null.",
                )
            answer = "y\n" if re.search(r"\[[^\]]*y[^\]]*\] $", text, re.I) else "\n"
            stdout += text
            trace.extend(
                [
                    call("io.write", arg, {"bytes": len(text.encode())}),
                    call(
                        "io.readLine",
                        {"maxBytes": 65536},
                        {"data": answer, "eof": False},
                    ),
                ]
            )
            flushes.append({"afterWrite": arg, "data": answer})
            child.send(answer)
        raise ValueError("journey exceeds turn budget")
    finally:
        if not child.closed:
            child.close(force=True)


def collect(job):
    spec, repo, rel, uid = job
    try:
        source = (repo / rel).read_text()
        with tempfile.TemporaryDirectory() as tmp:
            capture = proto if spec["track"] == "protobuf_descriptor" else kconfig
            trace, initial, world, prompt = capture(rel, source, Path(tmp))
        world = {"browser": {}, "stdout": "", "stderr": "", **world}
        task = {
            "id": uid,
            "files": {rel: source},
            "language": spec["language"],
            "prompt": prompt,
            "worldMode": "reactive",
            "declaredTools": sorted({e["operation"] for e in trace} | {"code.load"}),
            "initialWorld": initial,
            "expectedEffects": trace,
            "expectedFinalWorld": world,
            "expectedReturn": None,
        }
        return {
            "id": uid,
            "language": spec["language"],
            "track": spec["track"],
            "split": spec["split"],
            "task": task,
            "metadata": {
                "oss_repo": spec["repo"],
                "oss_commit": spec["commit"],
                "oss_license": spec["license"],
                "oss_files": [rel],
            },
            "messages": verified_messages(task, rel),
        }
    except Exception as exc:
        return {"id": uid, "error": str(exc)[:600], "file": rel}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--frozen-runs", type=Path, default=Path("runs"))
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Reattempt previously logged task failures",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frozen = index_lineage(frozen_paths(args.frozen_runs))
    for line in args.catalog.read_text().splitlines():
        try:
            spec = json.loads(line)
            if {("repo", spec["repo"].lower()), ("commit", spec["commit"])} & frozen:
                raise ValueError("repository overlaps frozen evaluations")
            repo = (args.sources / spec["repo"].split("/")[-1]).resolve()
            head = subprocess.check_output(
                ["git", "-C", repo, "rev-parse", "HEAD"], text=True
            ).strip()
            if head != spec["commit"] or subprocess.call(
                ["git", "-C", repo, "diff", "--quiet", head]
            ):
                raise ValueError("checkout does not match pinned tree")
            target = args.out / (spec["split"] + ".jsonl")
            opposite = args.out / (
                "train.jsonl" if spec["split"] == "eval" else "eval.jsonl"
            )
            excluded = frozen | (
                index_lineage([opposite]) if opposite.exists() else set()
            )
            ids = set()
            done = 0
            if target.exists():
                with target.open() as existing:
                    for record in map(json.loads, existing):
                        ids.add(record["id"])
                        if (
                            record["track"] == spec["track"]
                            and record["metadata"]["oss_repo"] == spec["repo"]
                        ):
                            done += 1
                            excluded.update(
                                k for k in lineage(record) if k[0] == "file"
                            )
            if done >= spec["limit"]:
                continue
            errors = args.out / "errors.jsonl"
            if errors.exists() and not args.retry_failed:
                ids.update(
                    json.loads(s)["id"]
                    for s in errors.open()
                    if '"id"' in s and "id" in json.loads(s)
                )
            paths = sorted(repo.rglob(spec["glob"]))
            random.Random(52).shuffle(paths)
            jobs = []
            for p in paths:
                rel = p.relative_to(repo).as_posix()
                if (
                    p.is_symlink()
                    or not p.is_file()
                    or p.stat().st_size > 6500
                    or re.search(r"(^|/)(test(s|data)?|examples?|samples?)/", rel, re.I)
                ):
                    continue
                source = p.read_text(errors="replace")
                if spec["track"] == "protobuf_descriptor":
                    if re.search(r"^\s*import\b", source, re.M) or not re.search(
                        r"\b(message|enum)\s+\w+\s*\{", source
                    ):
                        continue
                elif re.search(
                    r"^\s*(o?r?source)\b|\$\(", source, re.M
                ) or not re.search(r'^\s*(bool|tristate|string|int)\s+"', source, re.M):
                    continue
                digest = sha256(source.encode()).hexdigest()
                uid = "w52-" + sha256((spec["commit"] + rel).encode()).hexdigest()[:20]
                if uid not in ids and ("file", digest) not in excluded:
                    jobs.append((spec, repo, rel, uid))
                    excluded.add(("file", digest))
            with ThreadPoolExecutor(args.workers) as pool, target.open(
                "a"
            ) as out, errors.open("a") as err:
                for i in range(0, len(jobs), args.workers):
                    if done >= spec["limit"]:
                        break
                    for row in pool.map(
                        collect, jobs[i : i + min(args.workers, spec["limit"] - done)]
                    ):
                        stream = err if "error" in row else out
                        print(
                            json.dumps(row, separators=(",", ":")),
                            file=stream,
                            flush=True,
                        )
                        done += int("error" not in row)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            with (args.out / "errors.jsonl").open("a") as out:
                print(json.dumps({"input": line, "error": str(exc)}), file=out)


if __name__ == "__main__":
    main()
