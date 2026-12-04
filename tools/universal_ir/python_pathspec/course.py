"""Publish PathSpec's portable matching runtime as a shared IR package and Apply course."""
import argparse
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EXPANSION = HERE.parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(EXPANSION), str(ROOT / "training"), str(EXPANSION / "python_packages"),
                str(ROOT / "tools/transform_curriculum/location_code")]

from build import save
from native import checkout as fetch_pin
from python_packages.course import matches, registry, sha, views
from tinker_multimodal.encoder_downstream import validate_encoder_row
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.pseudo_notation import module_document
from tinker_multimodal.pseudo_package import execute, snapshot
from tinker_multimodal.pseudo_runner import run
from tinker_multimodal.repo_artifact import checkout
from tinker_multimodal.repo_source_pages import read_source, source_read_budget
from tinker_multimodal.round1_mastery import wire
from tinker_multimodal.transform_cli import VerificationError, invoke

import pathspec_fixtures as fixtures
from windows import ACTION_LIMIT, Context, edit, encoder_windows, writes

SOURCE = {"repo":"https://github.com/cpburnz/python-pathspec", "revision":"a7c783059e9bfaf89cc10583c205762fb44c6bf2", "license":"MIT"}
BLACK = {"repo":"https://github.com/psf/black", "revision":"8a737e727ac5ab2f1d4cf5876720ed276dc8dc4b", "license":"MIT"}
ENTRY = "pathspec/__init__.py"
BASE = ROOT / "runs/pathspec-ir"
PUBLIC = {"test_excluded_ancestor", "test_pattern_filename_end/gitignore", "test_pattern_separator/gitwildmatch",
          "test_01_check_file_1_include", "test_01_match_files_preserves_path_objects/git", "test_1_stream_lines/0/0"}


def write_files(root, files, directories=()):
    for directory in directories:
        (root / directory).mkdir(mode=0o755, exist_ok=True, parents=True)
    for path, body in files.items():
        dest = root / path
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(body.encode())
        dest.chmod(0o644)


def observe(root, fixture):
    with tempfile.TemporaryDirectory() as work:
        world = Path(work)
        write_files(world, {item["path"]:item["text"] for item in fixture.get("files", [])}, fixture.get("dirs", []))
        before = snapshot(world)
        mounts = ["--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
                  "--ro-bind", str(root), "/source", "--ro-bind", str(HERE / "oracle.py"), "/oracle.py",
                  "--bind", str(world), "/world", "--tmpfs", "/tmp", "--dev", "/dev"]
        status, stdout, stderr, _ = invoke(mounts, ["/usr/bin/python3", "-I", "-B", "/oracle.py"], cwd="/world",
                                          stdin=wire({"calls":fixture["calls"]}).encode())
        if status or stderr:
            raise ValueError(f"native status {status}: {stderr.decode(errors='replace')[-1600:]}")
        final = snapshot(world)
        if before != final:
            raise ValueError("the read-only runtime modified the authored fixture tree")
        return {"calls":json.loads(stdout), "world":final, "root_mode":stat.S_IMODE(world.stat().st_mode)}


def verify(root, modules, fixture, authored):
    first = observe(root, fixture)
    second = observe(root, fixture)
    trace = []
    actual, _ = execute("pseudo", modules, ENTRY, fixture, trace=trace)
    if not authored(first):
        raise ValueError(f"native output failed the authored assertion: {first['calls']}")
    if not matches(first, second):
        raise ValueError("native observations were nondeterministic")
    if not matches(first, actual):
        delta = [name for name in first if first[name] != actual[name]]
        raise ValueError(f"shared IR mismatch {delta}: {first['calls']} != {actual['calls']}")
    return first, trace


def make_row(pin, sources, modules, public, private, *, split):
    ident = "python-pathspec-to-ir/" + ("portable-runtime" if split == "train" else "black-consumer")
    return {
        "id":ident, "schema":"repo-transform-cli/v1", "track":"whole_package_to_ir", "source_language":"python",
        "language":"lm.pseudo/1", "split":split, "source_entry":ENTRY, "source_files":list(modules),
        "oss_repo":pin["repository"], "oss_commit":pin["revision"], "oss_license":pin["license"],
        "provenance":{"pathspec":pin} if split == "train" else {"pathspec":pin, "black":{
            "repository":BLACK["repo"], "revision":BLACK["revision"], "license":BLACK["license"]}},
        "prompt":(
            "Translate the portable PathSpec matching runtime to executable lm.pseudo/1 CommonJS modules. "
            "Keep the logical Python module paths and append .ir.json for target files. Copy LICENSE. "
            "Use the simple backend for these JSON APIs. The syntax 'git' uses GitIgnoreSpec with ancestor "
            "resolution. 'gitignore' and 'gitwildmatch' use the basic or Git-compatible grammar with PathSpec's "
            "last matching rule. check(syntax, lines, files, options={}) returns [{file,include,index}], with null "
            "for unmatched values. select returns the original matched paths in order and honors options.negate. "
            "Preserve explicit separators, globstar, bracket classes, escapes, directory suffixes, leading "
            "anchors, pattern order, and rule indices. fromFile(syntax, path, files, options={}) reads the authored "
            "UTF-8 policy via fs. checkTree(syntax, path, root, options={}) reads the policy and checks regular "
            "files in the working tree, sorted by relative path."
        ),
        "verifier":{"kind":"repo_transform_cli", "workspace_files":sources,
                    "required_source_copies":{"LICENSE":"LICENSE"},
                    "target_contract":{"language":"lm.pseudo/1", "entry":ENTRY + ".ir.json", "build_cmd":[],
                                       "run_interface":{"kind":"pseudo_apply","exports":["commonjs"]}},
                    "public_cases":public, "private_cases":private},
    }


def publish(row, modules, store, context=None):
    sources = row["verifier"]["workspace_files"]
    edits = {path + ".ir.json":wire(module_document(ir)) for path, ir in modules.items()}
    changes = [change for path, body in edits.items() for change in writes(path, body)]
    turns = source_read_budget(sources[p] for p in modules) + len(changes) + 10
    with create_interactive_env(row, repo_store=store, max_turns=turns, obs_role="tool") as env:
        def tool(name, args):
            reply = env.step(format_tool_call(name, args)).tool_result
            if not reply["ok"]:
                raise ValueError(f"{row['id']}: {reply}")
            return reply
        for path in modules:
            if context is not None:
                context.compact(env, context.tokens(sources[path]) + 3_000)
            read_source(env, path, sources[path])
        for change in changes:
            edit(env, context, change, tool)
        edit(env, context, {"file":"dst://LICENSE", "copy_from":"src://LICENSE"}, tool)
        written = env._require_ws() / "dst"
        if any((written / path).read_bytes() != body.encode() for path, body in edits.items()):
            raise ValueError("bounded writes changed final verified module bytes")
        if context is not None:
            context.compact(env, 3_000)
        outcome = tool("repo.run_test", {})
        if not outcome["passed"]:
            raise ValueError(f"{row['id']}: public verification failed: {outcome}")
        env.messages[-1]["content"] = wire({k:v for k,v in outcome.items() if k != "run_seconds"})
        verdict = env.step("Publish the complete translated PathSpec runtime.")
        if not verdict.passed or not verdict.metrics.get("submitted_final"):
            raise ValueError(f"{row['id']}: concealed verification failed: {verdict.metrics}")
        windows = [event["pre_handover_messages"] for event in env.handover_events] + [env.messages]
        return verdict.metrics["artifact"], windows


def omission(modules, cases):
    result = {}
    for path in modules:
        candidate = {p:ir for p, ir in modules.items() if p != path}
        for case in cases:
            try:
                actual, _ = execute("pseudo", candidate, ENTRY, case["fixture"])
            except VerificationError as error:
                if "unknown module" not in str(error):
                    raise
                actual = None
            if actual is None or not matches(case["observable"], actual):
                result[path] = case["fixture"]["id"]
                break
        if path not in result:
            raise ValueError(f"{path}: omission of a claimed runtime module was accepted")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "windowed")
    args = parser.parse_args()
    out = args.out
    repo = fetch_pin(SOURCE, BASE / "modern")
    consumer = fetch_pin(BLACK, BASE / "black")
    paths = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "-r", "--name-only",
                                     SOURCE["revision"], "pathspec"], text=True).splitlines()
    source = {p:fixtures.read(repo, SOURCE["revision"], p) for p in paths if p.endswith(".py")}
    notice = fixtures.read(repo, SOURCE["revision"], "LICENSE-MIT")
    source["LICENSE"] = notice
    pin = {"repository":SOURCE["repo"], "revision":SOURCE["revision"], "license":SOURCE["license"],
           "license_path":"LICENSE-MIT", "notice_sha256":sha(notice.encode())}
    base = HERE / "ir_source"
    code = {p.relative_to(base).as_posix().removesuffix(".cjs"):p.read_text()
            for p in sorted(base.rglob("*.cjs"))}
    if not code.keys() <= source.keys():
        raise ValueError("a translation module does not correspond to a real upstream module")
    modules = {path:run("compile", source=body, compactData=True) for path, body in code.items()}
    authored = list(fixtures.training(repo, SOURCE["revision"]))
    held = list(fixtures.black(consumer, BLACK["revision"]))
    cases, dev, traces, failures = [], [], {}, {}
    with tempfile.TemporaryDirectory() as source_dir:
        root = Path(source_dir)
        write_files(root, source)
        for group, records in ((authored, cases), (held, dev)):
            for fixture, provenance, predicate in group:
                ident = fixture["id"]
                try:
                    observed, trace = verify(root, modules, fixture, predicate)
                    traces[ident] = trace
                    records.append({"fixture":fixture, "observable":observed, "upstream_fixture":provenance})
                except (KeyError, OSError, TypeError, ValueError, VerificationError) as err:
                    failures[ident] = str(err)
                    print(f"{ident} failed: {err}", flush=True)
    save(out / "attempts.json", wire(failures) + "\n")
    if failures:
        return 1
    reached = {p for case in cases + dev for step in traces[case["fixture"]["id"]] for p in step["calledModules"]}
    if reached != modules.keys():
        raise ValueError(f"claimed runtime modules outside observed call graph: {modules.keys() - reached}")
    dropped = omission(modules, cases + dev)
    control = {**modules, "pathspec/_backends/simple/gitignore.py":run("compile", source=code[
        "pathspec/_backends/simple/gitignore.py"].replace("return match(file, true);", "return match(file, false);"),
        compactData=True)}
    ancestor = next(c for c in cases if c["fixture"]["id"] == "test_excluded_ancestor")
    actual, _ = execute("pseudo", control, ENTRY, ancestor["fixture"])
    if matches(ancestor["observable"], actual) or actual["world"] != ancestor["observable"]["world"]:
        raise ValueError("disabling ancestor lookup did not expose a pure matching regression")
    public = [case for case in cases if case["fixture"]["id"] in PUBLIC]
    hidden = [case for case in cases if case["fixture"]["id"] not in PUBLIC]
    row = make_row(pin, source, modules, public, hidden, split="train")
    validate_encoder_row(row)
    store = out / "train-artifacts"
    context = Context(ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json")
    artifact, trajectories = publish(row, modules, store, context)
    devrow = make_row(pin, source, modules, dev[:1], dev[1:], split="dev")
    held_artifact, _ = publish(devrow, modules, out / "dev-artifacts")
    save(out / "dev.private.jsonl", wire(devrow) + "\n")
    with checkout(store, artifact["artifact_id"]) as (metadata, tree):
        if metadata != artifact or any((tree / (path + ".ir.json")).read_text() != wire(module_document(ir))
                                       for path, ir in modules.items()):
            raise ValueError("published artifact differs from checked lowering")
    rows = {"train":[row], "encoder":[], "executor":[], "interactive":[{
        **{field:row[field] for field in ("oss_repo","oss_commit","oss_license","provenance","split")},
        "id":row["id"] + f"/interactive-reference/{index}", "task_id":row["id"], "passed":True,
        "artifact":artifact, "messages":messages,
        "mechanistic_trace":"Pinned source reads and bounded edits replayed through the real repository environment. "
                            "All edited modules reconstruct the shared IR tree checked against the native PathSpec oracle.",
    } for index, messages in enumerate(trajectories)]}
    interactive_measurements = {record["id"]:context.verify(record, ACTION_LIMIT) for record in rows["interactive"]}
    encoder_measurements = {}
    for case in public:
        selected = {**row, "verifier":{**row["verifier"], "public_cases":[case]}}
        example = views(selected, modules, artifact, traces)
        if not rows["encoder"]:
            rows["encoder"], encoder_measurements = encoder_windows(
                row, modules, example["encoder"], context)
        example["executor"]["id"] += "/" + case["fixture"]["id"]
        rows["executor"].append(example["executor"])
    exports = {}
    for role, records in rows.items():
        raw = "".join(wire(record) + "\n" for record in records)
        save(out / (role + ".jsonl"), raw)
        exports[role] = sha(raw.encode())
    save(out / "train-notices" / pin["notice_sha256"], notice)
    save(out / "dev-notices" / "black-LICENSE", fixtures.read(consumer, BLACK["revision"], "LICENSE"))
    report = {
        "exports":exports, "counts":{role:len(records) for role, records in rows.items()},
        "projects":{"pathspec":{"pin":pin, "artifact":artifact, "modules":sorted(modules), "source_runtime_modules":len(source)-1,
                               "case_count":len(cases), "native_calls":sum(len(c["fixture"]["calls"]) for c in cases),
                               "public_cases":len(public), "concealed_cases":len(hidden), "omissions":dropped,
                               "portable_runtime_all_modules_called":True,"ancestor_control_rejected":True,
                               "encoder_windows":encoder_measurements,"repo_windows":interactive_measurements}},
        "failures":failures,
    }
    evidence = {**report, "held":{"consumer":BLACK,"artifact":held_artifact,"cases":len(dev),
                                  "calls":sum(len(c["fixture"]["calls"]) for c in dev),"source":"Black test_black.py"}}
    save(out / "report.json", json.dumps(report, indent=2, sort_keys=True) + "\n")
    if out.resolve() == (BASE / "windowed").resolve():
        save(HERE / "observed.json", json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    fragment = registry(out, pin)
    entry = fragment["inventory"][0]
    entry.update(id="native-python-pathspec-portable-runtime", workload="pathspec_package_lowering_and_apply",
                 effect="gitignore_classification_and_file_tree_reads")
    for item in fragment["auxiliary_sources"]:
        item["inventory"] = entry["id"]
        if item["path"].endswith("/encoder.jsonl"):
            item["dedup_group"] = "shared-vocabulary-encoder-module-group"
            item["dedup_fields"] = ["artifact_sha256", "target_module_group"]
    save(out / "registry-entries.json", json.dumps(fragment, indent=2) + "\n")
    print(report["counts"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
