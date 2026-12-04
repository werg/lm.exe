#!/usr/bin/env python3
"""Execute pinned upstream SQLite migrations and line-oriented Git attribute programs."""

import argparse
import base64
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import select
import sqlite3
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multilang.effects_v2 import SqliteDbHost
from tinker_multilang.reactive import verified_messages
from tinker_multilang.interaction_surface import frozen_paths, index_lineage, lineage


def call(op, arg, result):
    return {"operation": op, "arguments": [arg], "result": result}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], timeout=120)


def make_row(spec, entry, files, trace, initial, final, prompt, visible):
    digest = hashlib.sha256(
        json.dumps([spec, entry, trace], sort_keys=True).encode()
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
        expectedReturn=None,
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
