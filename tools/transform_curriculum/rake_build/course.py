"""Generate native Ruby-to-Python Rake build graph translation tasks."""
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "location_code"))
from native import ROOT, checkout, content, encode, json_bytes, key, save, sha256
sys.path.insert(0, str(HERE.parent / "shell_teacher"))
from project import checked_call
from record import episode
from tinker_multimodal import repo_snapshot, transform_script
from tinker_multimodal.transform_cli import mismatches, observe
from tinker_multimodal.visual_tool_wire import format_tool_call
from tinker_multimodal.writing_packet import install_prompt

import fixtures

SOURCE = {"repo": "https://github.com/ruby/rake", "revision": "d84f6ef7f3540a1d0e95fabe451ea3a16157791b", "license": "MIT"}
CONSUMER = {"repo": "https://github.com/ruby/racc", "revision": "f2e9dc6ccaa7d24e7cc569e6e81c6842b9a2ac21", "license": "BSD-2-Clause"}
OUT = ROOT / "runs/rake-build"
BASE = "rake-build/release/"
ID = "native-rake-build-python"
TARGET = {"language":"python", "entry":"main.py", "build_cmd":[], "run_interface":{"kind":"cli", "exports":["program"]}}
RUBY = {**TARGET, "language":"ruby", "entry":"main.rb"}


def materialize(root, files, directories=()):
    root.mkdir(exist_ok=True)
    for path in directories:
        (root / path).mkdir(parents=True, exist_ok=True)
    for path, body in files.items():
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body)


def capture(item, native, target):
    request = {"tasks": item.tasks, "steps": item.steps}
    case = {"id": item.lineage[0] + "/" + key(request)[:12], "lineage": item.lineage,
            "argv": [], "stdin": encode(json_bytes(request)), "stdout_codec": "json",
            "files": {p:encode(body.encode()) for p,body in item.files.items()}}
    manifest = []
    observed, _ = observe(case, native, manifest_out=manifest)
    repeated, _ = observe(case, native)
    if observed != repeated or observed["exit"] or base64.b64decode(observed["stderr"]).decode() != item.stderr:
        detail = base64.b64decode(observed["stderr"]).decode()
        raise ValueError(f"{case['id']}: unexpected or unstable native output {detail}")
    values = json.loads(base64.b64decode(observed["stdout"]))
    traces = [[event["task"] for event in row["events"]] for row in values]
    if traces != item.traces:
        raise ValueError(f"{case['id']}: unexpected native event order {traces}")
    with tempfile.TemporaryDirectory() as tmp:
        world = Path(tmp) / "expected"
        materialize(world, {**item.files, **item.after}, item.directories)
        if observed["world_sha256"] != repo_snapshot.snapshot(world):
            raise ValueError(f"{case['id']}: unexpected native final file tree")
    case.update(expected=observed, public_world_manifest=manifest)
    actual, _ = observe(case, target)
    if diff := mismatches(case, actual):
        detail = base64.b64decode(actual["stdout"] if diff == ["stdout"] else actual["stderr"]).decode()
        raise ValueError(f"{case['id']}: target mismatch {diff} {detail}")
    return case


def task(tag, source, public, private, *, split="train", starter=None):
    task_id = "ruby-rake-to-python/" + tag
    verifier = {
        "kind":"repo_transform_cli", "workspace_files":source, "target_contract":TARGET,
        "public_cases":public, "private_cases": [{k:v for k,v in c.items() if k != "public_world_manifest"} for c in private],
        "required_source_copies":{"LICENSE":"LICENSE"}, "expose_public_cli_worlds":True,
    }
    prompt = (
        "Port the supplied serial Rake build workload to Python. Follow main.rb and the bundled Rake runtime. "
        "Support named and scoped tasks, direct and transitive prerequisites, file and creation tasks, timestamp "
        "checks, reenable and cached failures, dry runs, and named argument inheritance. Run each process action "
        "in a real Python child. An action script names a same-runtime callback by basename, with .py on the "
        "target. Preserve subprocess status and streams, event order, file contents and final filesystem state. "
        "Publish main.py and copy src://LICENSE to dst://LICENSE."
    )
    if starter:
        verifier["target_starter_files"] = {p:body for p,body in starter.items() if p != "graph.py"}
        verifier["target_edit_files"] = ["graph.py"]
        prompt += " Complete dst://graph.py in the supplied target starter."
    return {
        "id":task_id, "task_id":task_id, "schema":"repo-transform-cli/v1", "split":split, "language":"python",
        "source_language":"ruby", "source_entry":"main.rb", "source_files":sorted(source),
        "oss_repo":SOURCE["repo"], "oss_commit":SOURCE["revision"], "oss_license":SOURCE["license"],
        "provenance":[SOURCE] if split == "train" else [SOURCE, CONSUMER],
        "domain":"build_task_graph", "track":"whole_workload_translation", "prompt":prompt, "verifier":verifier,
    }


def teacher(row, files, mode):
    starter = row["verifier"].get("target_starter_files", {})
    edits = [({"file":"dst://LICENSE", "copy_from":"src://LICENSE"} if p == "LICENSE" else
              {"file":"dst://" + p, "content":body}) for p, body in sorted(files.items()) if p not in starter]
    with tempfile.TemporaryDirectory() as tmp, episode(row, Path(tmp)) as env:
        if mode == "one_shot":
            install_prompt(env, row, mode)
            answer = json.dumps({"edits": edits}, ensure_ascii=False)
            messages = [*env.messages, {"role":"assistant", "content":answer}]
            verdict = env.step(answer)
        else:
            for path in ["main.rb", "lib/rake/task.rb", "lib/rake/file_task.rb", "lib/rake/file_creation_task.rb"]:
                checked_call(env, "repo.read", {"path":"src://" + path, "mode":"file"})
            for edit in edits:
                if edit["file"] == "dst://graph.py":
                    body = edit["content"].replace("        if self.kind == \"create\":\n            return float(\"-inf\")\n", "")
                    checked_call(env, "repo.edit", {"edits":[{**edit, "content":body}]})
                else:
                    checked_call(env, "repo.edit", {"edits":[edit]})
            before = checked_call(env, "repo.run_test", {})
            if before.get("mismatch") != ["stdout"]:
                raise ValueError(f"{row['id']}: directory timestamp regression had unexpected output {before}")
            env.messages[-1]["content"] = json.dumps({k:v for k,v in before.items() if k != "run_seconds"}, sort_keys=True)
            fixed = next(edit for edit in edits if edit["file"] == "dst://graph.py")
            repair = ("A file creation task always reports the EARLY sentinel timestamp. Applying the real "
                      "directory mtime forces unrelated file targets to rebuild. Restore the sentinel.")
            step = env.step(repair + "\n" + format_tool_call("repo.edit", {"edits":[fixed]}))
            if not step.tool_result or not step.tool_result["ok"] or step.done:
                raise ValueError(f"{row['id']}: correction failed {step.tool_result}")
            after = checked_call(env, "repo.run_test", {})
            if not after["passed"]:
                raise ValueError(f"{row['id']}: correction failed public checks {after}")
            env.messages[-1]["content"] = json.dumps({k:v for k,v in after.items() if k != "run_seconds"}, sort_keys=True)
            verdict = env.step("Submit the verified Rake build translation.")
            messages = env.messages
        if not verdict.passed or not verdict.metrics.get("submitted_final"):
            raise ValueError(f"{row['id']}: ordinary submission failed {verdict.metrics}")
        artifact = verdict.metrics["artifact"]
        keep = {k:row[k] for k in ("split", "language", "source_language", "oss_repo", "oss_commit", "oss_license", "provenance")}
        return {
            **keep, "id":row["id"] + "/" + mode, "task_id":row["id"], "view":mode,
            "source":"offline_source_based_port", "artifact":artifact, "artifact_id":artifact["artifact_id"],
            "passed":True, "messages":messages,
            "mechanistic_trace":"Invoke prerequisites in lookup scope before testing file timestamps. Cache prior "
                                "invocation outcomes, propagate named arguments across scopes, and execute each "
                                "action in a real subprocess with output and status captured.",
        }


def main():
    repo = checkout(SOURCE, OUT / "source")
    consumer = checkout(CONSUMER, OUT / "racc")
    paths = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "-r", "--name-only",
                                     SOURCE["revision"], "lib"], text=True).splitlines()
    source = {p:content(repo,SOURCE,p) for p in paths if p.endswith(".rb")}
    source.update({name:(HERE / name).read_text() for name in ("main.rb", "worker.rb")})
    source["LICENSE"] = content(repo, SOURCE, "MIT-LICENSE")
    target = {p.name:p.read_text() for p in (HERE / "target").glob("*.py")}
    target["LICENSE"] = source["LICENSE"]
    train = fixtures.training(repo, SOURCE)
    held = fixtures.held(consumer, CONSUMER)
    checks, failures = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        materialize(root / "source", source)
        materialize(root / "target", target)
        native = transform_script.prepare(root / "source", RUBY)
        port = transform_script.prepare(root / "target", TARGET)
        for index, fixture in enumerate(train + held):
            try:
                checks.append(capture(fixture, native, port))
            except (OSError, ValueError, RuntimeError) as err:
                failures[f"{index}/{fixture.lineage[0]}"] = str(err)
        save(OUT / "attempts.json", json_bytes(failures))
        if failures:
            raise ValueError(f"{len(failures)} failed inputs, see attempts.json")
        older_source_ignored = target["graph.py"].replace(
            '        return stamp == float("inf") or any(\n',
            '        return stamp == float("inf") or False and any(\n',
        )
        materialize(root / "held_control", {**target, "graph.py":older_source_ignored})
        faulty = transform_script.prepare(root / "held_control", TARGET)
        actual, _ = observe(checks[-1], faulty)
        if mismatches(checks[-1], actual) != ["stdout"]:
            raise ValueError("the Racc held stale-build control was not rejected by the semantic observation")
    training = checks[:len(train)]
    holdout = checks[len(train):]
    selection = [0, 6, 8, 10, 13]
    public = [training[i] for i in selection]
    private = [c for i,c in enumerate(training) if i not in selection]
    whole = task("workload", source, public, private)
    rung = task("graph.py", source, public, private, starter=target)
    rows = [whole, rung]
    teachers = [teacher(whole, target, "one_shot"), teacher(whole, target, "incremental"),
                teacher(rung, target, "incremental")]
    dev = task("held-racc", source, holdout[:1], holdout[1:], split="dev")
    held_artifact = teacher(dev, target, "one_shot")["artifact"]
    save(OUT / "dev.private.jsonl", json_bytes(dev))
    dest = OUT / "release"
    exports = {}
    for kind, data in (("interactive", rows), ("teacher", teachers)):
        raw = b"".join(map(json_bytes, data))
        save(dest / (kind + ".jsonl"), raw)
        exports[kind] = sha256(raw).hexdigest()
    report = {
        "counts":{"interactive":len(rows), "teacher":len(teachers), "train_cases":len(train), "held_cases":len(held)},
        "source":SOURCE, "held_consumer":CONSUMER, "exports":exports, "checks_sha256":key(checks),
        "source_sha256":key(source), "target_sha256":key(target), "artifact":teachers[0]["artifact"],
        "held_artifact":held_artifact, "public_directory_timestamp_control_rejected":True,
        "held_stale_regeneration_control_rejected":True, "assistance":"offline source-based Ruby to Python port",
    }
    save(dest / "report.json", json_bytes(report))
    save(HERE / "observed.json", json_bytes(report))
    notices = []
    for pin,path,filename,notice in [
        (SOURCE,"MIT-LICENSE","LICENSE",source["LICENSE"]), (CONSUMER,"BSDL","RACC-BSDL",content(consumer,CONSUMER,"BSDL")),
    ]:
        raw = notice.encode()
        save(dest / filename, raw)
        notices.append({**pin, "path":path, "runs_copy":BASE + filename, "sha256":sha256(raw).hexdigest()})
    save(dest / "registry.json", json_bytes({
        "inventory_entry": {
            "id":ID,"operator":"transpile","evidence":"native_reference","path":BASE + "report.json",
            "select":["counts", "source", "held_consumer", "exports", "artifact"],
            "rows":[BASE + kind + ".jsonl" for kind in exports],
            "row_sha256":{BASE + kind + ".jsonl":["exports", kind] for kind in exports},
            "supporting_notices":notices,
        },
        "sources":[{"path":BASE+"interactive.jsonl", "inventory":ID, "pool":"visual_loop_sources"},
                   {"path":BASE+"teacher.jsonl", "inventory":ID, "pool":"likelihood_rl_sources", "privileged_trace":True}],
    }))
    print(report["counts"])


if __name__ == "__main__":
    main()
