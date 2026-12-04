"""Build independently matched whole-package SemVer and Base58 translation tasks."""
import argparse
import ast
import base64
from hashlib import sha256
import itertools
import json
from pathlib import Path
import re
import subprocess
import tempfile

import ref
from tinker_multimodal import repo_snapshot, transform_script
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.transform_cli import build_native, invoke

ROOT = Path(__file__).resolve().parents[3]
PINS = {
    "npm-semver": ("npm/node-semver", "281055e7716ef0415a8826972471331989ede58c", "ISC", "LICENSE"),
    "go-semver": ("Masterminds/semver", "1558ca3488226e3490894a145e831ad58a5ff958", "MIT", "LICENSE.txt"),
    "python-semver": ("rbarrois/python-semanticversion", "e49b5b065b845cd7798c0219e0fa8986c75f6a4a", "BSD-2-Clause", "LICENSE"),
    "js-base-x": ("cryptocoinjs/base-x", "b7b0cec52bf60d993957902e8e7c96906ac39c7c", "MIT", "LICENSE.md"),
    "go-base58": ("mr-tron/base58", "cd0e5141f51dfcadb8311fd8e495eb11126a8010", "MIT", "LICENSE"),
    "python-base58": ("keis/base58", "11c293f4479fafffbc7b766fcb703a835c02dccd", "MIT", "COPYING"),
}
FAMILIES = {"semver": ("npm-semver", "go-semver", "python-semver"),
            "base58": ("js-base-x", "go-base58", "python-base58")}
SOURCE_ENTRY = {"npm-semver": "index.js", "go-semver": "upstream/version.go",
                "python-semver": "semantic_version/base.py", "js-base-x": "src/cjs/index.cjs",
                "go-base58": "upstream/base58.go", "python-base58": "base58/__init__.py"}
BTC = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def dump(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, sort_keys=True).encode()


def sha(data):
    return sha256(data).hexdigest()


def b64(data):
    return base64.b64encode(data).decode()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def pin(name):
    repo, revision, license_, _ = PINS[name]
    return {"repo": "https://github.com/" + repo, "revision": revision, "license": license_}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], timeout=100)


def checkout(sources, name):
    root = sources / name
    if not root.is_dir():
        root.mkdir(parents=True)
        git(root, "init", "-q")
    commit = pin(name)["revision"]
    if subprocess.run(["git", "-C", str(root), "cat-file", "-e", commit + "^{commit}"],
                      capture_output=True).returncode:
        git(root, "fetch", "--depth=1", pin(name)["repo"], commit)
    git(root, "checkout", "-q", "--detach", commit)
    return root


def read(repo, name, path):
    return git(repo, "show", pin(name)["revision"] + ":" + path)


def contract(name):
    kind = name.split("-")[0]
    language = {"npm": "javascript", "js": "javascript", "python": "python", "go": "go"}[kind]
    return {"language": language, "entry": {"javascript": "main.cjs", "python": "main.py", "go": "main.go"}[language],
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."] if language == "go" else [],
            "run_interface": {"kind": "cli", "exports": ["program"]}}


def closure(repo, name, family):
    files = {"LICENSE": read(repo, name, PINS[name][3])}
    language = contract(name)["language"]
    paths = git(repo, "ls-tree", "-r", "--name-only", pin(name)["revision"]).decode().splitlines()
    if name == "npm-semver":
        include = lambda path: path in {"index.js", "preload.js", "range.bnf", "package.json"} or path.startswith(
            ("classes/", "functions/", "internal/", "ranges/", "bin/"))
        adapter = ref.JAVASCRIPT.replace("BACKEND", ref.JS_SEMVER)
    elif name == "js-base-x":
        include = lambda path: path.startswith(("src/", "ts_src/")) or path == "package.json"
        adapter = ref.JAVASCRIPT.replace("BACKEND", ref.JS_BASE58)
    elif language == "python":
        prefix = "semantic_version/" if family == "semver" else "base58/"
        include = lambda path: path.startswith(prefix) or path in {"setup.py", "setup.cfg"}
        backend = ref.PY_SEMVER if family == "semver" else ref.PY_BASE58
        adapter = ref.PYTHON.replace("BACKEND", backend)
        if family == "semver":
            files["semantic_version-2.10.0.dist-info/METADATA"] = b"Name: semantic-version\nVersion: 2.10.0\n"
    else:
        include = lambda path: (path.endswith(".go") and not path.endswith("_test.go")
                                and not path.startswith("examples/")) or path == "go.mod"
        backend, imports = ((ref.GO_SEMVER, ref.GO_SEMVER_IMPORT) if family == "semver"
                            else (ref.GO_BASE58, ref.GO_BASE58_IMPORT))
        adapter = ref.GO.replace("BACKEND_IMPORT", imports).replace("BACKEND", backend)
    for path in filter(include, paths):
        files[("upstream/" if language == "go" else "") + path] = read(repo, name, path)
    files[contract(name)["entry"]] = adapter.encode()
    return files


def authored(repo, name, path, operations, *, offset=0):
    digest = sha(read(repo, name, path))
    return [{"origin": name, "path": path, "fixture_sha256": digest, "index": idx, "operation": op}
            for idx, op in enumerate(operations, offset)]


def npm_fixtures(repo, names):
    dependencies = ["internal/constants.js", *names]
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        materialize(root, {path: read(repo, "npm-semver", path) for path in dependencies})
        mounts, node = transform_script.runtime("javascript")
        status, stdout, stderr, _ = invoke(
            [*mounts, "--ro-bind", work, "/fixtures", "--dev", "/dev", "--tmpfs", "/tmp"],
            [*node, "-e", "console.log(JSON.stringify(process.argv.slice(1).map(path => require('/fixtures/' + path))))",
             *names],
            cwd="/fixtures", seconds=15,
        )
    if status or stderr:
        raise ValueError(f"npm fixture extraction failed: {stderr.decode(errors='replace')[-1000:]}")
    return json.loads(stdout)


def suite(repos, family):
    tests = []
    if family == "semver":
        npm = "npm-semver"
        names = {f"test/fixtures/{name}.js": op for name, op in (
            ("comparisons", "compare"), ("equality", "compare"), ("valid-versions", "parse"),
            ("invalid-versions", "parse"), ("range-include", "range"), ("range-exclude", "range"),
        )}
        for (path, operation), fixtures in zip(names.items(), npm_fixtures(repos[npm], list(names)), strict=True):
            operations = []
            for item in fixtures:
                values = [item] if isinstance(item, str) else item
                if operation == "parse" and isinstance(values[0], str):
                    operations.append([operation, values[0]])
                elif operation == "compare" and len(values) >= 2 and all(isinstance(v, str) for v in values[:2]):
                    operations.append([operation, *values[:2]])
                elif operation == "range" and len(values) == 2 and all(isinstance(v, str) for v in values):
                    operations.append([operation, values[1], values[0]])
            tests.extend(authored(repos[npm], npm, path, operations))
        go = "go-semver"
        path = "constraints_test.go"
        contents = read(repos[go], go, path).decode()
        operations = [["range", version, constraint] for constraint, version in
                      re.findall(r'\{"([^"\\]*)", "([^"\\]*)", (?:true|false)\}', contents)]
        tests.extend(authored(repos[go], go, path, operations))
        py = "python-semver"
        path = "tests/test_npm.py"
        node = next(n for n in ast.walk(ast.parse(read(repos[py], py, path)))
                    if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "examples")
        tests.extend(authored(repos[py], py, path, [
            ["range", version, spec] for spec, groups in ast.literal_eval(node.value).items()
            for group in groups for version in group
        ]))
    else:
        js = "js-base-x"
        path = "test/fixtures.json"
        source = json.loads(read(repos[js], js, path))
        valid = [
            [op, item[key], BTC] for item in source["valid"] if item.get("alphabet") == "base58"
            for op, key in (("encode", "hex"), ("decode", "string"))
        ]
        tests.extend(authored(repos[js], js, path, valid))
        tests.extend(authored(repos[js], js, path, [
            ["decode", item["string"], BTC] for item in source["invalid"]
            if item.get("alphabet") == "base58" and isinstance(item.get("string"), str)
        ], offset=len(valid)))
        go = "go-base58"
        path = "base58_2_test.go"
        content = read(repos[go], go, path).decode().split("testAddr := []string{", 1)[1].split("}", 1)[0]
        tests.extend(authored(repos[go], go, path, [["decode", value, BTC] for value in re.findall(r'"([^"]+)"', content)]))
        py = "python-base58"
        path = "test_base58.py"
        operations = []
        for node in ast.walk(ast.parse(read(repos[py], py, path))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords
                    and node.func.id in {"b58encode", "b58decode"} and len(node.args) == 1
                    and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, (str, bytes))):
                value = node.args[0].value
                op = "encode" if node.func.id == "b58encode" else "decode"
                if op == "encode":
                    value = value.encode() if isinstance(value, str) else value
                    operations.append([op, value.hex(), BTC])
                else:
                    operations.append([op, value.decode() if isinstance(value, bytes) else value, BTC])
        tests.extend(authored(repos[py], py, path, operations))
    return tests


def materialize(root, files):
    for path, data in files.items():
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


def probe(root, target, tests):
    if target["build_cmd"]:
        binary = root.parent / "program"
        binary.write_bytes(build_native(root, target))
        binary.chmod(0o555)
        mounts = ["--ro-bind", str(binary), "/program"]
        argv = ["/program"]
    else:
        script = transform_script.prepare(root, target)
        mounts, argv = list(script.mounts), script.argv
    workspace = root.parent / "probe"
    workspace.mkdir()
    tests_path = workspace / "fixtures.json"
    tests_path.write_bytes(dump([test["operation"] for test in tests]))
    payload = [{"input": "fixtures.json", "output": "generated/results.json"}]
    status, stdout, stderr, _ = invoke(
        [*mounts, "--bind", str(workspace), "/world", "--dev", "/dev", "--tmpfs", "/tmp"],
        argv, cwd="/world", stdin=dump(payload), seconds=15,
    )
    if status or stdout or stderr:
        raise ValueError(f"{target['entry']} probe failed: {status}: {stderr.decode(errors='replace')[-1000:]}")
    if tests_path.read_bytes() != dump([test["operation"] for test in tests]):
        raise ValueError("the implementation changed its package suite")
    answers = json.loads((workspace / "generated/results.json").read_bytes())
    if not isinstance(answers, list) or len(answers) != len(tests):
        raise ValueError("native observations did not cover all fixture operations")
    return answers


def panels(tests, results, primary):
    split = {"train": [], "held": []}
    seen = set()
    # Reserve any input that appears in the independent authored suite for held verification.
    ordered = sorted(zip(tests, zip(*results, strict=True), strict=True), key=lambda item: item[0]["origin"] == primary)
    disagreement = 0
    for test, answers in ordered:
        if len(set(map(dump, answers))) != 1:
            disagreement += 1
            continue
        key = dump(test["operation"])
        if key in seen:
            continue
        seen.add(key)
        group = "train" if test["origin"] == primary else "held"
        split[group].append({**test, "answer": answers[0]})
    for name in split:
        split[name].sort(key=lambda case: (case["operation"][0], case["origin"], case["path"], case["index"]))
    return split, disagreement


def fixture_case(identifier, fixtures, public=False):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        files = {}
        jobs = []
        answers = {}
        # Separate files exercise nested path creation and leave the input files in the final world.
        for start in range(0, len(fixtures), 10):
            batch = fixtures[start:start + 10]
            path = f"authored/requests/{start:03d}.json"
            dest = f"generated/results/{start:03d}.json"
            files[path] = dump([item["operation"] for item in batch])
            jobs.append({"input": path, "output": dest})
            answers[dest] = dump([item["answer"] for item in batch])
        materialize(root, {**files, **answers})
        manifest = [] if public else None
        digest = repo_snapshot.snapshot(root, manifest_out=manifest)
    return {
        "id": identifier, "files": {name: b64(data) for name, data in files.items()},
        "stdin": b64(dump(jobs)), "expected": {"exit": 0, "stdout": "", "stderr": "", "world_sha256": digest},
        "lineage": [pin(name) for name in sorted({item["origin"] for item in fixtures})],
        "authored_queries": [f"{item['origin']}/{item['path']}/{item['index']}" for item in fixtures],
        **({"public_world_manifest": manifest} if public else {}),
    }


def learner(source, target, family, source_files, split):
    by_operation = {op: next(item for item in split["train"] if item["operation"][0] == op)
                    for op in sorted({item["operation"][0] for item in split["train"]})}
    public = list(by_operation.values())
    private = [item for item in split["train"] if item not in public]
    task = f"whole-package/{family}/{source}-to-{target}/train"
    requirements = (
        "Implement parse of version text as [major,minor,patch,prereleaseIdentifiers,buildIdentifiers] "
        "where the identifiers are strings, compare by SemVer precedence as -1, 0 or 1, and range "
        "membership as a Boolean. Operations are [\"parse\",version], [\"compare\",left,right] and "
        "[\"range\",version,range]. Invalid operands produce null when the native shared profile rejects them."
        if family == "semver" else
        "Each operation is [\"encode\",hex,alphabet] or [\"decode\",text,alphabet]. "
        "Use the supplied 58-character alphabet and preserve leading zero bytes. Decode returns lowercase hex, "
        "invalid operands return null, and encoding returns text."
    )
    source_pin, target_pin = pin(source), pin(target)
    return {
        "id": task, "task_id": task, "track": "paired_independent_whole_package_translation",
        "domain": family, "split": "train", "language": contract(target)["language"],
        "source_language": contract(source)["language"], "source_entry": SOURCE_ENTRY[source],
        "oss_repo": source_pin["repo"], "oss_commit": source_pin["revision"], "oss_license": source_pin["license"],
        "target_oss_repo": target_pin["repo"], "target_oss_commit": target_pin["revision"],
        "target_oss_license": target_pin["license"], "provenance": [source_pin, target_pin],
        "prompt": (
            f"Translate the supplied {source} runtime package closure into {contract(target)['language']} "
            "for the shared native package profile below. Read a JSON array of jobs on stdin. Each job has "
            "an input path to a UTF-8 JSON array of operations and an output path. Write a compact JSON result "
            "array at each output path, preserving order, with no trailing newline. Create output parents, "
            "keep all inputs intact, and exit 0 with empty stdout and stderr. " + requirements +
            " The repository must run offline. Copy src://LICENSE to dst://source-notices/LICENSE."
        ),
        "verifier": {
            "kind": "repo_transform_cli", "workspace_files": {name: data.decode() for name, data in source_files.items()},
            "target_contract": contract(target), "required_source_copies": {"source-notices/LICENSE": "LICENSE"},
            "expose_public_cli_worlds": True, "public_cases": [fixture_case(f"{family}/public", public, True)],
            "private_cases": [fixture_case(f"{family}/concealed/{start}", private[start:start + 36])
                              for start in range(0, len(private), 36)],
        },
    }


def reference_replay(row, target_files, store, held):
    with tempfile.TemporaryDirectory() as work, create_interactive_env(
        row, artifact_dir=Path(work), repo_store=store, max_turns=128,
    ) as env:
        def tool(name, args):
            reply = env.step(format_tool_call(name, args))
            if not (reply.tool_result and reply.tool_result["ok"] and not reply.done):
                raise ValueError(f"{name}: {reply.tool_result}")
            return reply.tool_result

        tool("repo.read", {"path": "src://" + row["source_entry"], "start_line": 1, "end_line": 55})
        operations = [{"file": "dst://" + path, "content": raw.decode()} for path, raw in sorted(target_files.items())]
        operations.append({"file": "dst://source-notices/LICENSE", "copy_from": "src://LICENSE"})
        for start in range(0, len(operations), 10):
            tool("repo.edit", {"edits": operations[start:start + 10]})
        public = tool("repo.run_test", {})
        if not public["passed"]:
            raise ValueError(f"public replay: {public}")
        env.messages[-1]["content"] = json.dumps({k: v for k, v in public.items() if k != "run_seconds"}, sort_keys=True)
        final = env.step("Publish the complete independently implemented reference workspace.")
        if not final.passed or not final.metrics.get("submitted_final"):
            raise ValueError(f"concealed replay: {final.metrics}")
        artifact = final.metrics["artifact"]
        from tinker_multimodal.transform_cli import verify

        assessed = verify(env.store, artifact, held)
        if not assessed["passed"]:
            raise ValueError(f"independent held native replay: {assessed}")
        demo = {
            **{key: row[key] for key in ("split", "language", "source_language", "oss_repo", "oss_commit", "oss_license",
                                        "target_oss_repo", "target_oss_commit", "target_oss_license", "provenance", "track")},
            "id": row["id"] + "/paired-reference", "task_id": row["id"], "passed": True, "view": "incremental",
            "source": "verified_independent_peer_with_reference_adapter",
            "artifact": artifact, "artifact_id": artifact["artifact_id"], "messages": env.messages,
            "mechanistic_trace": (
                "The target runtime uses the pinned independent upstream peer and a thin file adapter. "
                "The source package was opened from the supplied source closure. The peer implementation files "
                "and both upstream notices were installed into an empty target workspace. Native executions of "
                "the independent implementations agreed on the retained authored fixture operations. The exact "
                "published artifact reproduced the target filesystem on public, concealed and separately held batches."
            ),
        }
        return demo, {"artifact": artifact, "held_batches": assessed["verified_cases"],
                      "source_files": len(row["verifier"]["workspace_files"]), "target_files": len(operations)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/whole-package-ports")
    parser.add_argument("--family", choices=FAMILIES, action="append")
    args = parser.parse_args()
    args.out = args.out.resolve()
    wanted = args.family or FAMILIES.keys()
    failed = []
    for family in wanted:
        try:
            if not qualify(args.out, family):
                failed.append(family)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            failed.append(family)
            save(args.out / family / "qualification-error.json", dump({"error": str(error)[:1500]}) + b"\n")
            print(f"{family}: qualification failed: {error}", flush=True)
    return int(bool(failed))


def qualify(root, family):
    out = root / family
    members = FAMILIES[family]
    repos = {name: checkout(root / "upstream", name) for name in members}
    tests = suite(repos, family)
    runtime = {name: closure(repos[name], name, family) for name in members}
    native = []
    for name in members:
        with tempfile.TemporaryDirectory() as work:
            closure_root = Path(work) / "closure"
            materialize(closure_root, runtime[name])
            native.append(probe(closure_root, contract(name), tests))
        print(f"{family}: observed {len(tests)} authored operations on {name}", flush=True)
    split, disagreements = panels(tests, native, members[0])
    if not split["held"] or not split["train"]:
        raise ValueError(f"{family}: an authored workload split is empty")
    held = held_panels(family, split["held"])
    tasks, demos, routes = [], [], []
    for source, target in itertools.permutations(members, 2):
        try:
            row = learner(source, target, family, runtime[source], split)
            demo, receipt = reference_replay(row, runtime[target], out / "artifacts", held)
        except (OSError, ValueError, RuntimeError) as error:
            routes.append({"source": source, "target": target, "error": str(error)[:1500]})
            print(f"{family}/{source}-to-{target}: {error}", flush=True)
            continue
        routes.append({"task": row["id"], **receipt})
        tasks.append(row)
        demos.append(demo)
        print(f"{row['id']}: verified public, concealed and held", flush=True)
    publish(out, family, runtime, split, disagreements, routes, tasks, demos, held)
    return bool(tasks)


def held_panels(family, fixtures):
    seen = set()
    public = []
    concealed = []
    for item in fixtures:
        op = item["operation"][0]
        if op not in seen:
            public.append(item)
            seen.add(op)
        else:
            concealed.append(item)
    if not public or not concealed:
        raise ValueError(f"{family}: insufficient distinct held fixtures")
    cases = [fixture_case(f"{family}/held-public", public, True)]
    cases.extend(fixture_case(f"{family}/held-concealed/{start}", concealed[start:start + 30])
                 for start in range(0, len(concealed), 30))
    return cases


def export_held(out, tasks, cases, count):
    rows = []
    for row in tasks:
        task = row["id"].removesuffix("/train") + "/held"
        verifier = {**row["verifier"], "public_cases": cases[:1], "private_cases": cases[1:]}
        rows.append({**row, "id": task, "task_id": task, "split": "dev", "verifier": verifier})
    data = b"".join(dump(row) + b"\n" for row in rows)
    save(out / "held.jsonl", data)
    return {"rows": len(rows), "sha256": sha(data), "authored_operations_per_row": count}


def publish(out, family, runtime, split, disagreements, routes, tasks, demos, held):
    data = {"interactive": b"".join(dump(row) + b"\n" for row in tasks),
            "teacher": b"".join(dump(row) + b"\n" for row in demos)}
    prefix = out.relative_to(ROOT / "runs").as_posix()
    identity = f"native-whole-package-{family}-ports"
    names = {f"{prefix}/{name}.jsonl": name for name in data}
    reports = {"training": {"interactive": len(tasks), "teacher": len(demos)},
               "exports": {name: sha(raw) for name, raw in data.items()}, "routes": routes,
               "authored_operations": {key: len(rows) for key, rows in split.items()},
               "native_disagreements_excluded": disagreements,
               "fixture_sha256": {key: sha(dump(rows)) for key, rows in split.items()},
               "held_export": export_held(out, tasks, held, len(split["held"])) if tasks else None,
               "projects": [{"name": name, **pin(name), "runtime_files": sorted(files)} for name, files in runtime.items()],
               "reference_kind": "independent upstream peer implementation with a repository-local reference adapter"}
    notices = []
    for name, files in runtime.items():
        path = f"notices/{name}.LICENSE"
        save(out / path, files["LICENSE"])
        notices.append({**pin(name), "path": PINS[name][3], "runs_copy": f"{prefix}/{path}", "sha256": sha(files["LICENSE"])})
    registry = {"inventory_entry": {
                    "id": identity, "operator": "transpile", "evidence": "native_reference",
                    "path": f"{prefix}/report.json", "select": ["training", "exports", "projects", "routes", "authored_operations"],
                    "rows": list(names), "row_sha256": {path: ["exports", name] for path, name in names.items()},
                    "supporting_notices": notices},
                "sources": [{"path": path, "inventory": identity,
                             "pool": "visual_loop_sources" if name == "interactive" else "likelihood_rl_sources",
                             **({"privileged_trace": True} if name == "teacher" else {})}
                            for path, name in names.items()]}
    for name, rows in data.items():
        save(out / (name + ".jsonl"), rows)
    save(out / "fixtures.json", dump(split) + b"\n")
    save(out / "report.json", dump(reports) + b"\n")
    if tasks:
        save(out / "registry.json", dump(registry) + b"\n")


if __name__ == "__main__":
    raise SystemExit(main())
