"""Generate verified Node.js ports of CPython FileInput and filecmp workloads."""
import base64
import json
from pathlib import Path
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

SOURCE = {"repo": "https://github.com/python/cpython", "revision": "60403a5409ff2c3f3b07dd2ca91a7a3e096839c7",
          "license": "PSF-2.0"}
OLDER = {**SOURCE, "revision": "0fb18b02c8ad56299d6a2910be0bab8ad601ef24"}
OUT = ROOT / "runs/cpython-stateful"
BASE = "cpython-stateful/release/"
ID = "native-cpython-stateful-js-workloads"
TARGET = {"language": "javascript", "entry": "main.cjs", "build_cmd": [],
          "run_interface": {"kind": "cli", "exports": ["program"]}}
PYTHON = {**TARGET, "language": "python", "entry": "main.py"}
COURSES = {
    "fileinput": {
        "starter": "fileinput.cjs",
        "control": ("      fs.fchmodSync(this.output, mode);", "      fs.fchmodSync(this.output, 0o600);"),
        "held_control": ("main.cjs", "stream.write(stream.binary ?", "if (!stream.binary) stream.write(stream.binary ?"),
        "mismatch": ["world_sha256"],
        "contract": "Read, drain, skip and inspect a stream over multiple files and '-' for injected stdin. "
                    "Match text and binary line boundaries, line and file status, ASCII replacement, lazy "
                    "decoding, and in-place rewrites with optional backup retention and original file modes.",
        "mechanism": "Open the next input only when read, keep the cumulative count across files, and redirect "
                     "writes to a replacement whose mode matches the input until that input closes.",
        "feedback": "The replacement mode must survive the process umask. Apply fchmod to the open replacement.",
    },
    "filecmp": {
        "starter": "comparison.cjs",
        "control": ("  if (shallow && stamp(a) === stamp(b)) return true;", ""),
        "held_control": ("main.cjs", "op === 'partial' ? 1 : Infinity", "op === 'partial' ? 1 : 0"),
        "mismatch": ["stdout"],
        "contract": "Compare files and directory pairs with shallow/stat and deep/content modes. Keep the "
                    "comparison cache across requests, classify missing and type-mismatched paths, honor "
                    "hide/ignore, and support single, partial and recursive directory reports.",
        "mechanism": "Separate file signatures and byte comparisons from directory phases. Propagate shallow "
                     "and filtering options down the tree and cache by the path names and both stat signatures.",
        "feedback": "A shallow comparison must accept matching signatures before it compares any file contents.",
    },
}


def bytes_of(body):
    return body if isinstance(body, bytes) else body.encode()


def write_files(root, files):
    root.mkdir(exist_ok=True)
    for path, body in files.items():
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(bytes_of(body))


def capture(case, native, target):
    req = case["request"]
    fixture = {
        "id": case["origin"] + "/" + key(req)[:12],
        "lineage": [case["origin"], *case.get("lineage", [])],
        "argv": [], "stdin": encode(json_bytes(req)), "stdout_codec": "json",
        "directories": case["dirs"],
        "files": {p: encode(bytes_of(body)) for p, body in case["files"].items()},
    }
    manifest = []
    observed, _ = observe(fixture, native, manifest_out=manifest)
    repeated, _ = observe(fixture, native)
    if observed != repeated or observed["exit"] or observed["stderr"]:
        raise ValueError(f"{fixture['id']}: native execution did not produce a stable successful observation {observed}")
    semantic = json.loads(base64.b64decode(observed["stdout"]))
    if case.get("returns") is not None and json_bytes(case["returns"]) != json_bytes(semantic):
        raise ValueError(f"{fixture['id']}: unexpected native return {semantic!r}")
    with tempfile.TemporaryDirectory() as work:
        world = Path(work) / "world"
        write_files(world, {**case["files"], **case["after"]})
        for directory in case["dirs"]:
            (world / directory).mkdir(parents=True, exist_ok=True)
        for file, mode in case["modes"].items():
            (world / file).chmod(mode)
            backup = file + req.get("backup", ".bak")
            if backup in case["after"]:
                (world / backup).chmod(mode)
        if observed["world_sha256"] != repo_snapshot.snapshot(world):
            raise ValueError(f"{fixture['id']}: unexpected native final file bytes, mode, or membership")
    fixture["expected"] = observed
    fixture["public_world_manifest"] = manifest
    actual, _ = observe(fixture, target)
    if diff := mismatches(fixture, actual):
        raise ValueError(f"{fixture['id']}: port mismatch {diff}: {actual}")
    return fixture


def row(name, suffix, source, public, private, *, split="train", starter=None):
    specification = COURSES[name]
    task = f"cpython-{name}-to-js/{suffix}"
    verifier = {
        "kind": "repo_transform_cli", "workspace_files": source, "target_contract": TARGET,
        "required_source_copies": {"LICENSE":"LICENSE"}, "public_cases": public,
        "private_cases": [{k:v for k,v in c.items() if k != "public_world_manifest"} for c in private],
        "expose_public_cli_worlds": True,
    }
    prompt = (f"Translate the supplied CPython {name} workload to Node.js by following main.py and its upstream "
              f"module. {specification['contract']} Preserve the JSON interface and real filesystem effects. "
              "Publish main.cjs and copy src://LICENSE to dst://LICENSE.")
    if starter is not None:
        module = specification["starter"]
        verifier["target_starter_files"] = {p: body for p, body in starter.items() if p != module}
        verifier["target_edit_files"] = [module]
        prompt += f" The supplied target starter needs dst://{module}."
    return {
        "id": task, "task_id": task, "schema": "repo-transform-cli/v1", "split": split,
        "language": "javascript", "source_language": "python", "oss_repo": SOURCE["repo"],
        "oss_commit": SOURCE["revision"], "oss_license": SOURCE["license"],
        "provenance": [SOURCE, *([OLDER] if name == "filecmp" and split != "train" else [])],
        "source_entry": "main.py", "source_files": sorted(source), "domain": name,
        "track": "whole_workload_translation", "prompt": prompt, "verifier": verifier,
    }


def edits_for(target, starter):
    return [({"file": "dst://LICENSE", "copy_from": "src://LICENSE"} if p == "LICENSE" else
             {"file": "dst://" + p, "content": body})
            for p, body in sorted(target.items()) if p not in starter]


def record(name, row, target, mode):
    spec = COURSES[name]
    starter = row["verifier"].get("target_starter_files", {})
    edits = edits_for(target, starter)
    with tempfile.TemporaryDirectory() as temp, episode(row, Path(temp)) as env:
        if mode == "one_shot":
            install_prompt(env, row, mode)
            answer = json.dumps({"edits": edits}, ensure_ascii=False)
            messages = [*env.messages, {"role":"assistant", "content":answer}]
            verdict = env.step(answer)
        else:
            checked_call(env, "repo.read", {"path":"src://main.py", "mode":"file"})
            checked_call(env, "repo.read", {"path":f"src://upstream_{name}.py", "mode":"file"})
            module = "dst://" + spec["starter"]
            old, new = spec["control"]
            faulty = [{**edit, "content": edit["content"].replace(old, new)} if edit["file"] == module else edit
                      for edit in edits]
            for edit in faulty:
                checked_call(env, "repo.edit", {"edits":[edit]})
            before = checked_call(env, "repo.run_test", {})
            if before.get("mismatch") != spec["mismatch"]:
                raise ValueError(f"{row['id']}: unexpected public control result {before}")
            env.messages[-1]["content"] = json.dumps({k:v for k,v in before.items() if k != "run_seconds"}, sort_keys=True)
            fixed = next(edit for edit in edits if edit["file"] == module)
            proof = env.step(spec["feedback"] + "\n" + format_tool_call("repo.edit", {"edits":[fixed]}))
            if not proof.tool_result or not proof.tool_result["ok"] or proof.done:
                raise ValueError(f"{row['id']}: correction failed {proof.tool_result}")
            after = checked_call(env, "repo.run_test", {})
            if not after["passed"]:
                raise ValueError(f"{row['id']}: corrected public checks failed {after}")
            env.messages[-1]["content"] = json.dumps({k:v for k,v in after.items() if k != "run_seconds"}, sort_keys=True)
            verdict = env.step(f"Submit the verified {name} port.")
            messages = env.messages
        if not verdict.passed or not verdict.metrics.get("submitted_final"):
            raise ValueError(f"{row['id']}: ordinary submission failed {verdict.metrics}")
        artifact = verdict.metrics["artifact"]
        keep = {k:row[k] for k in ("split", "language", "source_language", "oss_repo", "oss_commit", "oss_license", "provenance")}
        return {
            **keep, "id":row["id"] + "/" + mode, "task_id":row["id"], "view":mode,
            "source":"offline_source_based_port", "artifact":artifact, "artifact_id":artifact["artifact_id"],
            "passed":True, "messages":messages, "mechanistic_trace":spec["mechanism"],
        }


def main():
    repo = checkout(SOURCE, OUT / "source")
    checkout(OLDER, repo)
    notice = content(repo, SOURCE, "LICENSE")
    rows, teachers, dev, results = [], [], [], {}
    for name in COURSES:
        source = {
            "main.py": (HERE / name / "main.py").read_text(),
            f"upstream_{name}.py": content(repo, SOURCE, "Lib/" + name + ".py"),
            "LICENSE": notice,
        }
        target = {p.name: p.read_text() for p in (HERE / name / "target").glob("*.cjs")}
        target["LICENSE"] = notice
        train, held = (fixtures.fileinput(repo, SOURCE) if name == "fileinput" else fixtures.filecmp(repo, SOURCE, OLDER))
        checked, failures = [], {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_files(root / "source", source)
            write_files(root / "target", target)
            native = transform_script.prepare(root / "source", PYTHON)
            port = transform_script.prepare(root / "target", TARGET)
            for case in train + held:
                try:
                    checked.append(capture(case, native, port))
                except (OSError, ValueError, RuntimeError) as err:
                    failures[case["origin"] + "/" + key(case["request"])[:12]] = str(err)
            if not failures:
                file, old, new = COURSES[name]["held_control"]
                control = {**target, file: target[file].replace(old, new)}
                write_files(root / "held_control", control)
                faulty = transform_script.prepare(root / "held_control", TARGET)
                actual, _ = observe(checked[-1 if name == "fileinput" else -2], faulty)
                held_diff = mismatches(checked[-1 if name == "fileinput" else -2], actual)
                if held_diff != COURSES[name]["mismatch"]:
                    raise ValueError(f"{name}: unexpected held control mismatch {held_diff}")
        save(OUT / (name + "-attempts.json"), json_bytes(failures))
        if failures:
            raise ValueError(f"{name}: {len(failures)} failed inputs, see {name}-attempts.json")
        training = checked[:len(train)]
        holdout = checked[len(train):]
        if {c["stdin"] for c in training} & {c["stdin"] for c in holdout}:
            raise ValueError(f"{name}: held request overlaps a train request")
        # Select one real stateful counterexample for each public suite, with stable specialized private fixtures.
        selection = [0, 3, 5, 6, 9] if name == "fileinput" else [0, 2, 4, 5, 8]
        public = [training[i] for i in selection]
        private = [c for i, c in enumerate(training) if i not in selection]
        whole = row(name, "workload", source, public, private)
        rung = row(name, COURSES[name]["starter"], source, public, private, starter=target)
        rows.extend([whole, rung])
        for item, mode in ((whole, "one_shot"), (whole, "incremental"), (rung, "incremental")):
            teachers.append(record(name, item, target, mode))
        dev_row = row(name, "holdout", source, holdout[:1], holdout[1:], split="dev")
        dev.append(dev_row)
        held_artifact = record(name, dev_row, target, "one_shot")["artifact"]
        results[name] = {"train_cases": len(train), "held_cases": len(held), "source_sha256": key(source),
                         "target_sha256": key(target), "comparisons_sha256": key(checked),
                         "public_feedback_control_rejected": True, "held_control_mismatch": held_diff,
                         "artifact": teachers[-3]["artifact"], "held_artifact": held_artifact}
    save(OUT / "dev.private.jsonl", b"".join(map(json_bytes, dev)))
    dest = OUT / "release"
    exports = {}
    for kind, records in (("interactive", rows), ("teacher", teachers)):
        raw = b"".join(map(json_bytes, records))
        save(dest / (kind + ".jsonl"), raw)
        exports[kind] = sha256(raw).hexdigest()
    report = {"counts":{"interactive":len(rows), "teacher":len(teachers), "holdouts":len(dev)},
              "source": SOURCE, "held_revision": OLDER, "workloads": results, "exports": exports,
              "assistance": "offline source-based JS ports"}
    save(dest / "report.json", json_bytes(report))
    save(HERE / "observed.json", json_bytes(report))
    license_bytes = notice.encode()
    save(dest / "LICENSE", license_bytes)
    save(dest / "registry.json", json_bytes({
        "inventory_entry": {
            "id": ID, "operator": "transpile", "evidence": "native_reference",
            "path": BASE + "report.json", "select": ["counts", "source", "held_revision", "workloads", "exports"],
            "rows": [BASE + k + ".jsonl" for k in exports],
            "row_sha256": {BASE + k + ".jsonl": ["exports", k] for k in exports},
            "supporting_notices": [{**SOURCE, "path":"LICENSE", "runs_copy": BASE + "LICENSE",
                                    "sha256":sha256(license_bytes).hexdigest()}],
        },
        "sources": [
            {"path": BASE + "interactive.jsonl", "inventory": ID, "pool": "visual_loop_sources"},
            {"path": BASE + "teacher.jsonl", "inventory": ID, "pool": "likelihood_rl_sources", "privileged_trace": True},
        ],
    }))
    print(report["counts"])


if __name__ == "__main__":
    main()
