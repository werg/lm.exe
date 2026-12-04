"""Record a normal-shell teacher in an isolated transformation episode."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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
from tinker_multimodal.transform_script import runtime as script_runtime
from tinker_multimodal.transform_cli import compiler_mounts, go_toolchain, invoke

INLINE_SOURCE_LIMIT = 65_536
INLINE_SOURCE_HEADER = "\nComplete initial files (JSON absolute path to UTF-8 text):\n"
SOURCE_TRAVERSAL = r"""The full original tree is mounted read-only at /src. To list every entry in path order, use
  find /src -mindepth 1 -print0 | LC_ALL=C sort -z | xargs -0r printf '%q\n' | sed -n '1,80p'
Advance to lines 81–160 and onward until the listing ends. The paths are shell-quoted.
Use the same listing under /work for starter or edited files. Read text with sed -n '1,80p' -- "$file", then continue with the next line range.
If a range contains long lines or binary data, use stat -Lc %s -- "$file" and read byte ranges:
  dd if="$file" bs=1 skip=0 count=4096 status=none | base64 -w0
Advance the byte offset by 4096 until you reach the file size. Use small ranges to stay within the shell output window."""


def save(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        json.dump(value, out, sort_keys=True, ensure_ascii=True)
        out.write("\n")
    Path(out.name).replace(path)


@contextmanager
def episode(row, session):
    from tinker_multimodal.multi_env import create_interactive_env
    from student_prefix import mask_prefix
    prefix_path = session / "student-prefix.json"
    prefix = json.loads(prefix_path.read_bytes()) if prefix_path.exists() else {}
    with create_interactive_env(row, artifact_dir=session / "episode", repo_store=session / "artifacts",
                                max_turns=prefix.get("student_max_turns", 256), repo_context=prefix.get("context", "stored"),
                                obs_role=prefix.get("observation_role", "tool")) as env:
        if prefix:
            env.restore_checkpoint(prefix["checkpoint"])
            if repo_snapshot.snapshot(env._require_ws() / "src") != env.source_digest:
                raise ValueError("restored student source differs from the original protected checkout")
            # Preserve the frozen student's boundary; the new teacher has its own continuation budget.
            env.max_turns = env.turn + 256
            mask_prefix(env.messages)
            state_path = session / "state.json"
            state = json.loads(state_path.read_bytes()) if state_path.exists() else {}
            if pin := state.get("teacher_dependency"):
                from dependency import amendment, install
                source = env._require_ws() / "src"
                rel = install(session, source, pin)
                env.source_digest = repo_snapshot.snapshot(source)
                if state["source"] != env.source_digest:
                    raise ValueError("learner and teacher dependency views differ")
                instruction = amendment(pin, f"src://{rel}/")
                env.messages.append({"role": "user", "content": instruction})
                env._initial_messages[0]["content"] += "\n" + instruction
        yield env


def public_task_text(env, row, instruction, *, student_run=False, compact_examples=True):
    task = env.messages[0]["content"].split("\nUse <tool_call>", 1)[0]
    if not compact_examples:
        task = task.rpartition("\nPublic examples (CLI byte prefixes use base64) ")[0] or task
    if row["verifier"].get("expose_public_cli_worlds"):
        task += ("\n/public contains numbered public fixtures. Inspect stdin, stdout, stderr and case.json; "
                 "world/ contains the exact input files. Copy a world to /tmp for a writable test.")
    if student_run:
        task += "\n" + "\n".join(str(m["content"]) for m in env.messages[1:] if m["role"] == "user")
        task += "\nThe student's target is mounted at /work. Its prior visible conversation is at /student.json."
    return task + "\n" + instruction + "\n"


def raise_walk_error(error):
    raise error


def inline_source(env):
    root = env._require_ws()
    files = {}
    remaining = INLINE_SOURCE_LIMIT
    for folder, mount in (("src", "/src"), ("dst", "/work")):
        for directory, subdirs, names in os.walk(root / folder, onerror=raise_walk_error):
            path = Path(directory)
            if any((path / name).is_symlink() for name in subdirs):
                return ""
            for name in names:
                file = path / name
                label = mount + "/" + file.relative_to(root / folder).as_posix()
                if file.is_symlink() or not file.is_file():
                    return ""
                remaining -= file.stat().st_size + len(os.fsencode(label))
                if remaining < 0:
                    return ""
                try:
                    label.encode("utf-8")
                    files[label] = file.read_bytes().decode("utf-8")
                except UnicodeError:
                    return ""
    if not any(path.startswith("/src/") for path in files):
        return ""
    contents = json.dumps(files, ensure_ascii=False, sort_keys=True)
    if len(contents.encode("utf-8")) > INLINE_SOURCE_LIMIT:
        return ""
    return INLINE_SOURCE_HEADER + contents + "\n"


def teacher_task_text(env, row, instruction, *, paged=False, student_run=False):
    from public_example import public_example

    cli = row["verifier"]["target_contract"]["run_interface"]["kind"] == "cli"
    teacher_row = {**row, "verifier": {**row["verifier"], "expose_public_cli_worlds": cli}}
    text = public_task_text(env, teacher_row, instruction, student_run=student_run, compact_examples=not cli)
    text += "\n" + SOURCE_TRAVERSAL + "\n"
    if paged and cli and not row["verifier"].get("expose_public_cli_worlds"):
        text += "Inspect /public with Bash. PAGE public:// is available when fixtures are shared with the learner.\n"
    if paths := row["verifier"].get("target_edit_files"):
        text += "Editable files relative to /work are " + json.dumps(paths) + ".\n"
    if example := public_example(teacher_row):
        text += "\n" + example + "\n"
    # A restored target can differ from its starter and is already available in /work.
    inline = "" if paged or student_run else inline_source(env)
    return text + inline, "inline" if inline else "navigation"


def initialize(args, s, *, teacher_context=True):
    if (s / "state.json").exists():
        raise ValueError("session already initialized")
    with args.rows.open() as fp:
        row = next(r for r in map(json.loads, fp) if r["id"] == args.task)
    if row["split"] != "train" or row["verifier"]["kind"] != "repo_transform_cli":
        raise ValueError("expected native CLI training task")
    if getattr(args, "expose_public_worlds", False):
        row["parent_task_id"] = row["id"]
        row["id"] += "/public-fixtures"
        row["verifier"]["expose_public_cli_worlds"] = True
    save(s / "row.private.json", row)
    student_run = getattr(args, "student_run", None)
    paged = getattr(args, "paged_writing_context", False)
    if paged and student_run:
        raise ValueError("paged shell projection starts a fresh student trajectory")
    if student_run:
        from student_prefix import import_checkpoint
        save(s / "student-prefix.json", import_checkpoint(student_run, s, row))
    with episode(row, s) as env:
        root = env._require_ws()
        for src, dst in (("src", "src"), ("dst", "work")):
            digest = repo_snapshot.snapshot(root / src, s / "trees")
            dest = s / dst
            if dest.exists():
                if repo_snapshot.snapshot(dest) != digest:
                    raise ValueError(f"{dest}: partial session belongs to another workspace")
            else:
                with tempfile.TemporaryDirectory(dir=s) as staging:
                    restored = Path(staging) / "tree"
                    repo_snapshot.restore(restored, s / "trees", digest)
                    restored.rename(dest)
        cli = row["verifier"]["target_contract"]["run_interface"]["kind"] == "cli"
        if teacher_context and cli and not row["verifier"].get("expose_public_cli_worlds"):
            from tinker_multimodal.public_cli import materialize

            materialize(root / "public", row["verifier"]["public_cases"])
        if (root / "public").is_dir():
            dest = s / "public"
            if dest.exists():
                if repo_snapshot.snapshot(dest) != repo_snapshot.snapshot(root / "public"):
                    raise ValueError(f"{dest}: partial session belongs to another public fixture panel")
            else:
                with tempfile.TemporaryDirectory(dir=s) as staging:
                    shutil.copytree(root / "public", Path(staging) / "public").rename(dest)
        if student_run:
            save(s / "student-public.json", env.messages)
        if teacher_context:
            text, source_context = teacher_task_text(env, row, args.instruction, paged=paged, student_run=student_run)
        else:
            text = public_task_text(env, row, args.instruction, student_run=student_run)
    (s / "task.txt").write_text(text)
    initial = repo_snapshot.snapshot(s / "work", s / "trees")
    state = {"initial": initial, "events": [], "instruction": args.instruction,
             "complete_writing_context": getattr(args, "complete_writing_context", False),
             "source": repo_snapshot.snapshot(s / "src"), "task": row["id"]}
    if teacher_context:
        state["teacher_source_context"] = source_context
    if paged:
        state["paged_writing_context"] = True
    if getattr(args, "public_after_write", False):
        state["public_after_write"] = True
    save(s / "state.json", state)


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
    mounts = compiler_mounts()
    task = s / "task.txt"
    if pin := state.get("teacher_dependency"):
        from dependency import amendment
        mounts += ["--ro-bind", str(s / "src/_teacher_deps" / pin["name"]), "/deps"]
        task = s / "amended-task.txt"
        task.write_text((s / "task.txt").read_text() + "\n" + amendment(pin, "/deps") + "\n")
    mounts += ["--ro-bind", str(s / "src"), "/src", "--ro-bind", str(task), "/task.txt",
               "--bind", str(s / "work"), "/work"]
    if (s / "public").is_dir():
        mounts += ["--ro-bind", str(s / "public"), "/public"]
    if (s / "student-public.json").exists():
        mounts += ["--ro-bind", str(s / "student-public.json"), "/student.json"]
    env = {"HOME": "/tmp"}
    if shutil.which("go"):
        go_mounts, env = go_toolchain()
        mounts += go_mounts
        env["PATH"] = "/tool/go/bin:/usr/bin:/bin"
    row = json.loads((s / "row.private.json").read_bytes())
    if "ruby" in {row.get("source_language"), row["verifier"]["target_contract"]["language"]}:
        ruby_mounts, ruby = script_runtime("ruby")
        mounts.extend(ruby_mounts)
        env["PATH"] = str(Path(ruby[0]).parent) + ":" + env.get("PATH", "/usr/bin:/bin")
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
    event = {"kind": "shell", "before": before, "after": after, "exit": code,
             "transcript": repo_snapshot.store_json(s / "logs", log)}
    if state.get("public_after_write") and before != after:
        from project import native_public
        # Publish one event only after both the shell write and its observation finish.
        event.update(public=native_public(s, row), public_trigger="after_write")
    state["events"].append(event)
    save(s / "state.json", state)
    (s / "pending.json").unlink()
    sys.stdout.buffer.write(stdout)
    sys.stderr.buffer.write(stderr)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "dependency", "exec", "page", "read-next", "public", "finish"])
    parser.add_argument("--pages", type=int, help="Number of sequential source pages to display with read-next (1–16).")
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--instruction", default="")
    context = parser.add_mutually_exclusive_group()
    context.add_argument("--complete-writing-context", action="store_true", help="Supply both writing views with the complete initial inline text trees.")
    context.add_argument("--paged-writing-context", action="store_true", help="Record teacher-requested source pages and publish incremental views only.")
    parser.add_argument("--expose-public-worlds", action="store_true",
                        help="Share the teacher's public native CLI fixtures with the projected student.")
    parser.add_argument("--public-after-write", action=argparse.BooleanOptionalAction, default=False,
                        help="Run native public checks after each changed shell tree (set at initialization).")
    parser.add_argument("--dependency", type=Path, help="pinned Git source/notice descriptor for a shared library")
    parser.add_argument("--student-run", type=Path, help="restore the sampled student checkpoint before opening the normal shell")
    args = parser.parse_args()
    if args.pages is not None and (args.action != "read-next" or not 1 <= args.pages <= 16):
        parser.error("--pages requires read-next and a count from 1 to 16")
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
        if (before != repo_snapshot.snapshot(s / "work") or
                args.action != "dependency" and state["source"] != repo_snapshot.snapshot(s / "src")):
            raise ValueError("workspace changed outside recorded history")
        if args.action == "dependency":
            from dependency import attach
            if not args.dependency:
                parser.error("dependency action requires --dependency")
            attach(s, args.dependency, state)
            return
        if args.action == "exec":
            return shell(s, state, before)
        from project import grade, record_page
        if args.action == "read-next":
            for _ in range(args.pages or 1):
                page = record_page(s, state, before, {"tool": "next"})
                print(json.dumps({key: value for key, value in page.items() if key != "content"}, sort_keys=True))
                if "content" in page:
                    print(page["content"])
                sys.stdout.flush()
                if page.get("done"):
                    break
            return
        if args.action == "page":
            print(json.dumps(record_page(s, state, before, json.loads(sys.stdin.buffer.read(8192))), sort_keys=True))
            return
        print(json.dumps(grade(s, state, args.action, before), sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
