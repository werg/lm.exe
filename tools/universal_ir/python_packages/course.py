"""Build split-isolated Python package lowering and Apply examples."""

import argparse
import hashlib
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "training")]

from build import save
from duration_bridge import translate
from fixtures import authored_agreement, duration_cases, width_cases
from lower import lower_package
from tinker_js.likelihood_opsd_rl import build_privileged_hint_text
from tinker_multimodal.downstream_package import verify_downstream
from tinker_multimodal.encoder_downstream import ExecutorReply, package_inputs, validate_encoder_row
from tinker_multimodal.free_pseudo import PagedPackageExecutor, package_text
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.pseudo_notation import module_document, module_reference
from tinker_multimodal.pseudo_package import execute, snapshot
from tinker_multimodal.pseudo_runner import run
from tinker_multimodal.pseudo_text import reference, render
from tinker_multimodal.repo_artifact import checkout
from tinker_multimodal.repo_source_pages import read_source, source_read_budget
from tinker_multimodal.round1_mastery import wire
from tinker_multimodal.transform_cli import VerificationError, invoke


PACKAGES = (
    {"name": "wcwidth", "split": "train", "repo": "jquast/wcwidth",
     "revision": "c71459ea91af86f3bbcdac2c8ed5e7773da2d848", "notice": "LICENSE.txt",
     "fixture": "wcwidth/tests/test_core.py",
     "modules": ["__init__.py", "wcwidth.py", "table_wide.py", "table_zero.py"]},
    {"name": "durationpy", "split": "dev", "repo": "icholy/durationpy",
     "revision": "98eb26b1d33747a0a119c277fbb9d6124b7f3e45", "notice": "LICENSE",
     "fixture": "test.py", "modules": ["__init__.py", "duration.py"]},
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def key(data):
    return sha(json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())


def pinned(repo, spec, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{spec['revision']}:{path}"])


def native(name, root, fixture):
    with tempfile.TemporaryDirectory() as work:
        world = Path(work) / "world"
        world.mkdir(mode=0o700)
        mounts = ["--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
                  "--ro-bind", str(root), "/source", "--ro-bind", str(HERE / "oracle.py"), "/oracle.py",
                  "--bind", str(world), "/world", "--tmpfs", "/tmp", "--dev", "/dev"]
        status, stdout, stderr, _ = invoke(mounts, ["/usr/bin/python3", "-I", "-B", "/oracle.py"],
                                          cwd="/world", stdin=wire({"package": name, "calls": fixture["calls"]}).encode())
        if status:
            raise ValueError(stderr.decode(errors="replace")[-800:])
        return {"calls": json.loads(stdout), "world": snapshot(world), "root_mode": stat.S_IMODE(world.stat().st_mode)}


def matches(expected, value):
    return verify_downstream({"verifier": {"expected_json": wire(expected)}}, wire(value))["passed"]


def interactive(row, modules, store):
    verifier = row["verifier"]
    workspace = verifier["workspace_files"]
    edits = {path + ".ir.json": wire(module_document(ir)) for path, ir in modules.items()}
    turns = source_read_budget(workspace.values()) + len(edits) + 10
    with create_interactive_env(row, repo_store=store, max_turns=turns, obs_role="tool") as env:
        def tool(name, args):
            reply = env.step(format_tool_call(name, args)).tool_result
            if not reply["ok"]:
                raise ValueError(f"{row['id']}: {reply}")
            return reply
        for path, source in workspace.items():
            read_source(env, path, source)
        for path, content in edits.items():
            tool("repo.edit", {"edits": [{"file": "dst://" + path, "content": content}]})
        tool("repo.edit", {"edits": [{"file": "dst://" + path, "copy_from": "src://" + path}
                                  for path in workspace.keys() - modules.keys()]})
        if not tool("repo.run_test", {})["passed"]:
            raise ValueError("the ordinary public test failed")
        result = env.step("Publish the complete translated package.")
        if not result.passed:
            raise ValueError(f"the ordinary concealed verifier failed: {result.metrics}")
        return result.metrics["artifact"], env.messages


def views(row, modules, artifact, traces):
    base = {name: row[name] for name in ("oss_repo", "oss_commit", "oss_license", "provenance", "split", "language")}
    native_case = row["verifier"]["public_cases"][0]
    fixture = native_case["fixture"]
    expected = native_case["observable"]
    prompt_log = []

    def teacher(prompt):
        prompt_log.append(prompt)
        return ExecutorReply(wire(expected))

    executor = PagedPackageExecutor({"teacher": ("native-reference", teacher)})
    payload = package_text({name: render(module) for name, module in modules.items()}, row["source_entry"])
    reply, _ = executor.apply("teacher", payload, package_inputs(fixture), "lm.pseudo/1",
                              guide=reference(compact_data=True), max_turns=1)
    if len(prompt_log) != 1 or not matches(expected, json.loads(reply.text)):
        raise ValueError("ordinary Apply reference did not replay")
    header = row["prompt"] + "\nReturn a JSON module map keyed by each original file path.\n"
    source = "\n".join(f"{p}\n{row['verifier']['workspace_files'][p]}" for p in row["source_files"])
    encode = header + module_reference(compact_data=True) + "\n" + source
    target = wire({p: module_document(ir) for p, ir in modules.items()})
    trace = ["Shared IR counters across the upstream call group (cumulative)."]
    for i, step in enumerate(traces[fixture["id"]], 1):
        trace.append(f"Call {i}: loaded={','.join(step['modules'])}; called={','.join(step['calledModules'])}; "
                     f"invocations={step['calls']}; branches={step['taken']} taken, {step['skipped']} skipped.")
    common = {**base, "passed": True, "parent_task_id": row["id"], "artifact_id": artifact["artifact_id"],
              "artifact_sha256": key(modules), "native_output_sha256": key(expected),
              "native_corpus_id": row["id"] + "/" + fixture["id"], "mechanistic_trace": "\n".join(trace)}
    result = {}
    for kind, prompt, answer in (("encoder", encode, target), ("executor", prompt_log[0], reply.text)):
        record = {**common, "id": f"{row['id']}/{kind}", "track": kind + "_sft_opsd",
                  "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer, "train": True}]}
        if kind == "executor":
            record["verifier"] = {"kind": "neural_package_apply", "expected_json": reply.text}
        if "<mechanistic_trace>" not in build_privileged_hint_text(record["messages"], turn_msg_index=1, row=record):
            raise ValueError("the actual OPSD path rejected the observed VM trace")
        result[kind] = record
    return result


def qualify(spec, upstream, out):
    name = spec["name"]
    repo = upstream / name
    files = {f"{name}/{path}": pinned(repo, spec, f"{name}/{path}") for path in spec["modules"]}
    sources = {path: raw.decode() for path, raw in files.items()}
    fixture_raw = pinned(repo, spec, spec["fixture"])
    notice_raw = pinned(repo, spec, spec["notice"])
    notice = name + "/LICENSE"
    modules = (lower_package if name == "wcwidth" else translate)(sources)
    loader = width_cases if name == "wcwidth" else duration_cases
    entry = name + "/__init__.py"
    traces, cases = {}, []

    with tempfile.TemporaryDirectory() as work:
        native_root = Path(work)
        for path, raw in files.items():
            destination = native_root / path
            destination.parent.mkdir(exist_ok=True, parents=True)
            destination.write_bytes(raw)
        for fixture, authored, lines in loader(fixture_raw.decode()):
            a = native(name, native_root, fixture)
            b = native(name, native_root, fixture)
            trace = []
            machine, _ = execute("pseudo", modules, entry, fixture, trace=trace)
            if not authored_agreement(authored, a["calls"]) or not matches(a, b) or not matches(a, machine):
                raise ValueError(f"{name}/{fixture['id']}: native, authored, and lowered observations differ: {key(a)} {key(machine)}")
            traces[fixture["id"]] = trace
            cases.append({"fixture": fixture, "observable": a, "upstream_fixture": {
                "file": spec["fixture"], "fixture_sha256": sha(fixture_raw), "lines": lines}})

    rejected = {}
    for path in modules:
        reduced = {name: ir for name, ir in modules.items() if name != path}
        for case in cases:
            try:
                wrong, _ = execute("pseudo", reduced, entry, case["fixture"])
                differs = not matches(case["observable"], wrong)
            except VerificationError as error:
                differs = "unknown module" in str(error)
            if differs:
                rejected[path] = case["fixture"]["id"]
                break
    if len(rejected) != len(modules):
        raise ValueError("a module omission escaped the native verifier")
    if name == "wcwidth":
        wrong_table = run("compile", source="exports.WIDE_EASTASIAN=[[0,0]];", compactData=True)
        neutral = {**modules, "wcwidth/table_wide.py": wrong_table}
        wrong, _ = execute("pseudo", neutral, entry, cases[0]["fixture"])
        if matches(cases[0]["observable"], wrong) or any("return" not in step for step in wrong["calls"]):
            raise ValueError("the wrong but runnable Unicode table matched the authored Japanese phrase")

    pin = {"repository": "https://github.com/" + spec["repo"], "revision": spec["revision"], "license": "MIT",
           "notice_sha256": sha(notice_raw), "license_path": spec["notice"]}
    info = {"id": "python-package-to-ir/" + name, "schema": "repo-transform-cli/v1", "track": "whole_package_to_ir",
            "source_language": "python", "language": "lm.pseudo/1", "split": spec["split"],
            "source_entry": entry, "source_files": list(sources), "oss_repo": pin["repository"],
            "oss_commit": pin["revision"], "oss_license": pin["license"], "provenance": {name: pin},
            "prompt": f"Translate the complete {name} Python package into executable lm.pseudo/1. "
                      "Keep the original Python file paths as logical module IDs and append .ir.json for target files. "
                      "Preserve relative imports, public functions, integer semantics, Unicode code points and notices. "
                      "Use the common module ABI. Each relative require must name the original file including .py.",
            "verifier": {"kind": "repo_transform_cli", "workspace_files": {**sources, notice: notice_raw.decode()},
                         "target_contract": {"language": "lm.pseudo/1", "entry": entry + ".ir.json", "build_cmd": [],
                                             "run_interface": {"kind": "pseudo_apply", "exports": ["commonjs"]}},
                         "public_cases": cases[:1], "private_cases": cases[1:]}}
    if name == "durationpy":
        info["prompt"] += (" At the JSON boundary, represent timedelta as normalized day, second and microsecond fields "
                           "named days, seconds, and microseconds. Preserve DurationError and its messages.")
    if spec["split"] == "train":
        validate_encoder_row(info)
    store = out / (spec["split"] + "-artifacts")
    artifact, messages = interactive(info, modules, store)
    with checkout(store, artifact["artifact_id"]) as (metadata, tree):
        if metadata != artifact or any((tree / (path + ".ir.json")).read_text() != wire(module_document(ir))
                                       for path, ir in modules.items()):
            raise ValueError("published artifact differs from checked whole-package lowering")
    notice_export = out / (spec["split"] + "-notices") / pin["notice_sha256"]
    save(notice_export, notice_raw.decode())
    breakouts = {"artifact": artifact, "modules": len(modules), "split": spec["split"],
                 "fixtures": len(cases), "concealed_fixtures": len(cases) - 1,
                 "authored_calls": sum(len(c["fixture"]["calls"]) for c in cases),
                 "native_errors": sum("error" in step for c in cases for step in c["observable"]["calls"]),
                 "source_sha256": {path: sha(raw) for path, raw in files.items()},
                 "module_omission_rejected": rejected, "pin": pin, "native_fixture_sha256": sha(fixture_raw),
                 "wrong_runnable_wide_table_rejected": name == "wcwidth"}
    if spec["split"] == "dev":
        return info, breakouts, {}, None
    references = views(info, modules, artifact, traces)
    replay = {**{field: info[field] for field in ("oss_repo", "oss_commit", "oss_license", "provenance", "split")},
              "id": info["id"] + "/interactive-reference", "task_id": info["id"], "passed": True,
              "artifact": artifact, "messages": messages}
    return info, breakouts, references, replay


def registry(out, pin):
    base = out.resolve().relative_to(ROOT / "runs")
    roles = ("train", "encoder", "executor", "interactive")
    names = {role: str(base / f"{role}.jsonl") for role in roles}
    ident = "native-python-multifile-pseudo"
    notice = {"repo": pin["repository"].removeprefix("https://github.com/"), "revision": pin["revision"],
              "license": pin["license"], "path": pin["license_path"], "sha256": pin["notice_sha256"],
              "runs_copy": str(base / "train-notices" / pin["notice_sha256"])}
    inventory = {"id": ident, "operator": "pseudo", "evidence": "native_reference",
                 "path": str(base / "report.json"), "select": ["exports", "counts", "projects", "failures"],
                 "rows": list(names.values()), "row_sha256": {path: ["exports", role] for role, path in names.items()},
                 "source_language": "python", "workload": "whole_python_package_lowering_and_apply",
                 "effect": "unicode_width_and_final_filesystem", "supporting_notices": [notice]}
    sources = []
    for role, path in names.items():
        source = {"path": path, "inventory": ident,
                  "pool": "visual_loop_sources" if role == "train" else "likelihood_rl_sources"}
        if role in ("encoder", "executor"):
            source["privileged_trace"] = True
        if role == "encoder":
            source.update(dedup_group="shared-vocabulary-encoder-artifact", dedup_fields=["artifact_sha256"])
        sources.append(source)
    return {"inventory": [inventory], "auxiliary_sources": sources}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/python-package-ir/release")
    parser.add_argument("--upstream", type=Path, default=ROOT / "runs/python-package-ir/upstream")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    records = {}
    rows = {name: [] for name in ("train", "dev", "encoder", "executor", "interactive")}
    failures = {}
    for spec in PACKAGES:
        try:
            row, receipt, references, replay = qualify(spec, args.upstream, args.out)
        except (ValueError, OSError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
            failures[spec["name"]] = str(error)
            print(f"{spec['name']}: {error}", flush=True)
            continue
        records[spec["name"]] = receipt
        rows[spec["split"]].append(row)
        for kind, reference_row in references.items():
            rows[kind].append(reference_row)
        if replay:
            rows["interactive"].append(replay)
        print(f"{spec['name']}: {receipt['fixtures']} upstream fixtures and {receipt['authored_calls']} authored calls", flush=True)

    exports = {}
    for name, data in rows.items():
        raw = "".join(wire(row) + "\n" for row in data)
        save(args.out / f"{name}.jsonl", raw)
        exports[name] = sha(raw.encode())
    save(args.out / "report.json", json.dumps({"exports": exports, "projects": records, "failures": failures,
         "counts": {name: len(data) for name, data in rows.items()}}, indent=2, sort_keys=True) + "\n")
    if not failures:
        save(args.out / "registry-entries.json", json.dumps(registry(args.out, records["wcwidth"]["pin"]), indent=2) + "\n")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
