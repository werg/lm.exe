"""Qualify whole JMESPath runtime ports with exact consumer-held queries."""
import argparse
from collections import Counter
import importlib.util
import itertools
import json
from pathlib import Path
from subprocess import CalledProcessError
import tempfile

from collect import ROOT, b64, dump, git, materialize, save, sha
import jmespath_adapters as adapter
from tinker_multimodal import repo_snapshot, transform_script
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.semantic_json import observation
from tinker_multimodal.transform_cli import build_native, invoke, verify

ORACLE_PATH = ROOT / "tools/operational_semantics/jmespath/build.py"
SPEC = importlib.util.spec_from_file_location("jmespath_source_corpus", ORACLE_PATH)
corpus = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(corpus)

ENGINES = {
    "jmespath.js": ("javascript", "main.cjs", adapter.JAVASCRIPT),
    "jmespath.py": ("python", "main.py", adapter.PYTHON),
    "jmespath-go": ("go", "main.go", adapter.GO),
    "jmespath-ruby": ("ruby", "main.rb", adapter.RUBY),
}
PINS = {
    **corpus.PINS,
    "jmespath-go": ("jmespath/go-jmespath", "3d4fd11601ddca248480565884e34e393313cd62", "Apache-2.0", "LICENSE"),
    "jmespath-ruby": ("jmespath/jmespath.rb", "8336859844c3ebf053cf9498dcf5f494ee805750", "Apache-2.0", "LICENSE.txt"),
}
PAGES = {
    "jmespath.js": [("jmespath.js", start) for start in (236, 503, 860, 1125)],
    "jmespath.py": [(f"jmespath/{part}.py", start) for part, start in
                    (("lexer", 8), ("parser", 35), ("visitor", 100), ("functions", 67))],
    "jmespath-go": [(f"upstream/{part}.go", start) for part, start in
                    (("lexer", 1), ("parser", 1), ("interpreter", 1), ("functions", 121))],
    "jmespath-ruby": [(f"lib/jmespath/{part}.rb", start) for part, start in
                      (("lexer", 7), ("parser", 6), ("runtime", 1), ("nodes/function", 1))],
}


def pin(name):
    repo, revision, license_, _ = PINS[name]
    return {"repo": "https://github.com/" + repo, "revision": revision, "license": license_}


def checkout(root, name):
    home = (corpus.SOURCES if name in corpus.PINS else root / "upstream") / name
    commit = pin(name)["revision"]
    if not home.is_dir():
        home.mkdir(parents=True)
        git(home, "init", "-q")
    try:
        git(home, "cat-file", "-e", commit + "^{commit}")
    except CalledProcessError:
        git(home, "fetch", "--depth=1", pin(name)["repo"], commit)
    return home


def blob(repos, name, path):
    return git(repos[name], "show", f"{pin(name)['revision']}:{path}")


def contract(name):
    language, entry, _ = ENGINES[name]
    return {"language": language, "entry": entry,
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."] if language == "go" else [],
            "run_interface": {"kind": "cli", "exports": ["program"]}}


def closure(repos, name):
    language, entry, program = ENGINES[name]
    files = {"LICENSE": blob(repos, name, PINS[name][3]), entry: program.encode()}
    paths = git(repos[name], "ls-tree", "-r", "--name-only", pin(name)["revision"]).decode().splitlines()
    for path in paths:
        if language == "javascript":
            include = path in {"jmespath.js", "jp.js", "package.json", "artifacts/jmespath.min.js"}
        elif language == "python":
            include = path.startswith("jmespath/") or path in {"bin/jp.py", "setup.py", "setup.cfg"}
        elif language == "ruby":
            include = path.startswith("lib/") or path in {"bin/jmespath.rb", "jmespath.gemspec", "VERSION"}
        else:
            include = ("/" not in path and path.endswith(".go") and not path.endswith("_test.go")) or path == "go.mod"
        if include:
            files[("upstream/" if language == "go" else "") + path] = blob(repos, name, path)
    return files


def vendored_cases(repos):
    name = "jmespath.js"
    revision = pin(name)["revision"]
    prefix = "test/compliance/"
    paths = git(repos[name], "ls-tree", "-r", "--name-only", revision, prefix).decode().splitlines()
    for path in paths:
        raw = blob(repos, name, path)
        family = Path(path).stem
        for group, spec in enumerate(json.loads(raw)):
            for position, row in enumerate(spec["cases"]):
                if "result" not in row and "error" not in row:
                    continue
                yield {"id": f"compliance/{family}/{group}/{position}", "group": family,
                       "query": row["expression"], "data": spec["given"], "origin": name,
                       "path": path, "fixture_sha256": sha(raw),
                       "answer": {"value": row["result"]} if "result" in row else {"error": True},
                       **({"error_class": row["error"]} if "error" in row else {})}


def held_cases():
    # Keep the original consumer documents and query texts, including all paginator pages.
    records = [*corpus.botocore(corpus.SOURCES), *corpus.aws_cli(corpus.SOURCES)]
    old = {row["id"]: row for row in corpus.rows(corpus.OUTPUT / "blind.private.jsonl")}
    if {row["id"] for row in records} != old.keys() or len(records) != 15:
        raise ValueError("the original consumer panel changed")
    result = []
    for row in records:
        frozen = old[row["id"]]
        for field in ("query", "data", "source"):
            if corpus.dump(frozen[field]) != corpus.dump(row[field]):
                raise ValueError(f"{row['id']}: existing consumer input differs from upstream")
        result.append({**row, "origin": row["source"]["pin"], "answer": {"value": frozen["expected"]}})
    return result


def guest_files(records):
    files = {}
    for start in range(0, len(records), 16):
        # Preserve member order in input data where native projections encounter object keys.
        files[f"inputs/query/{start:04d}.json"] = corpus.dump(
            [[row["query"], row["data"]] for row in records[start:start + 16]],
        ).encode()
    return files


def journal(results):
    return "".join("error\n" if row.get("error") else "ok\n" for row in results).encode()


def probe(name, files, records, repetitions):
    target = contract(name)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        implementation = root / "package"
        materialize(implementation, files)
        if target["build_cmd"]:
            program = root / "program"
            program.write_bytes(build_native(implementation, target))
            program.chmod(0o555)
            mounts, argv = ["--ro-bind", str(program), "/program"], ["/program"]
        else:
            program = transform_script.prepare(implementation, target)
            mounts, argv = list(program.mounts), program.argv
        data = guest_files(records)
        for index in range(repetitions):
            world = root / f"world-{index}"
            materialize(world, data)
            status, stdout, stderr, _ = invoke(
                [*mounts, "--bind", str(world), "/world", "--dev", "/dev", "--tmpfs", "/tmp"],
                argv, cwd="/world", stdin=dump(list(data)), seconds=30,
            )
            if status or stderr:
                raise ValueError(f"{name}: native adapter exit {status}: {stderr.decode(errors='replace')[-1000:]}")
            results = json.loads(stdout)
            if (not isinstance(results, list) or len(results) != len(records)
                    or any(not isinstance(row, dict) or set(row) not in ({"value"}, {"error"}) for row in results)
                    or any((world / path).read_bytes() != content for path, content in data.items())
                    or (world / "generated/processed.txt").read_bytes() != journal(results)):
                raise ValueError(f"{name}: incomplete native invocation or incorrect side effects")
            yield results


def case(name, rows, public=False):
    data = guest_files(rows)
    expected = [row["answer"] for row in rows]
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        materialize(root, {**data, "generated/processed.txt": journal(expected)})
        manifest = [] if public else None
        digest = repo_snapshot.snapshot(root, manifest_out=manifest)
    return {"id": name, "files": {path: b64(raw) for path, raw in data.items()}, "stdin": b64(dump(list(data))),
            "stdout_codec": "json", "authored_queries": [row["id"] for row in rows],
            "lineage": [pin(name) for name in sorted({row["origin"] for row in rows})],
            "expected": {"exit": 0, "stdout": b64(dump(expected)), "stderr": "", "world_sha256": digest},
            **({"public_world_manifest": manifest} if public else {})}


def lesson(source, target, files, public, concealed):
    ident = f"whole-package/jmespath/{source}-to-{target}/train"
    source_pin, target_pin = pin(source), pin(target)
    return {
        "id": ident, "task_id": ident, "track": "paired_independent_whole_package_translation",
        "domain": "jmespath", "split": "train", "language": contract(target)["language"],
        "source_language": contract(source)["language"], "source_entry": PAGES[source][0][0],
        "oss_repo": source_pin["repo"], "oss_commit": source_pin["revision"], "oss_license": source_pin["license"],
        "target_oss_repo": target_pin["repo"], "target_oss_commit": target_pin["revision"],
        "target_oss_license": target_pin["license"], "provenance": [source_pin, target_pin, pin("jmespath.js")],
        "prompt": (
            "Translate the supplied JMESPath runtime package into the target language, preserving the shared "
            "native query behavior. The program reads on stdin a JSON list of paths to UTF-8 input files. "
            "Each file contains a JSON array of [expression, inputValue] pairs. Evaluate the pairs in order "
            "and write one JSON array to stdout with an object per pair. A successful evaluation returns "
            "{\"value\":result}, including JSON null. A syntax or runtime query error returns {\"error\":true}. "
            "Create generated/processed.txt with one line per pair, containing ok or error in request order. "
            "Preserve input files, emit no stderr, and run offline. Copy src://LICENSE to dst://source-notices/LICENSE."
        ),
        "verifier": {
            "kind": "repo_transform_cli", "workspace_files": {name: data.decode() for name, data in files.items()},
            "target_contract": contract(target), "required_source_copies": {"source-notices/LICENSE": "LICENSE"},
            "expose_public_cli_worlds": True, "public_cases": public, "private_cases": concealed,
        },
    }


def demo_row(row, source, target_files, store, held):
    with tempfile.TemporaryDirectory() as work, create_interactive_env(
        row, artifact_dir=Path(work), repo_store=store, max_turns=128,
    ) as env:
        def tool(name, args):
            reply = env.step(format_tool_call(name, args))
            if not (reply.tool_result and reply.tool_result["ok"] and not reply.done):
                raise ValueError(f"{name}: {reply.tool_result}")
            return reply.tool_result

        pages = []
        for path, start in PAGES[source]:
            request = {"path": "src://" + path, "mode": "range", "start_line": start,
                       "end_line": start + 35, "maxBytes": 2700}
            response = tool("repo.read", request)
            pages.append({"request": request, "response_sha256": sha(dump(response))})
        edits = [{"file": "dst://" + path, "content": raw.decode()} for path, raw in sorted(target_files.items())]
        edits.append({"file": "dst://source-notices/LICENSE", "copy_from": "src://LICENSE"})
        for start in range(0, len(edits), 8):
            tool("repo.edit", {"edits": edits[start:start + 8]})
        public = tool("repo.run_test", {})
        if not public["passed"]:
            raise ValueError(f"public replay: {public}")
        env.messages[-1]["content"] = json.dumps({k: v for k, v in public.items() if k != "run_seconds"}, sort_keys=True)
        final = env.step("Publish the complete independently implemented JMESPath reference workspace.")
        if not final.passed or not final.metrics.get("submitted_final"):
            raise ValueError(f"concealed replay: {final.metrics}")
        artifact = final.metrics["artifact"]
        grades = verify(env.store, artifact, held)
        if not grades["passed"]:
            raise ValueError(f"consumer-held replay: {grades}")
        demo = {
            **{key: row[key] for key in ("split", "language", "source_language", "oss_repo", "oss_commit", "oss_license",
                                        "target_oss_repo", "target_oss_commit", "target_oss_license", "provenance", "track")},
            "id": row["id"] + "/paged-peer-reference", "task_id": row["id"], "passed": True, "view": "incremental",
            "source": "verified_page_conditioned_independent_jmespath_peer",
            "artifact": artifact, "artifact_id": artifact["artifact_id"], "messages": env.messages,
            "mechanistic_trace": (
                "The source lexer, parser, interpreter and function runtime were consulted through recorded public "
                "source ranges. The complete independent upstream peer and its thin adapter were installed into an "
                "empty target. The target evaluated native JSON values and query errors, recorded actual processing "
                "in the filesystem, and preserved the input files. The published artifact also matched the pinned "
                "consumer-held pages from Botocore and AWS CLI."
            ),
        }
        receipt = {"task": row["id"], "artifact": artifact, "source_pages": pages,
                   "source_files": len(row["verifier"]["workspace_files"]), "target_files": len(edits),
                   "consumer_cases": sum(len(batch["authored_queries"]) for batch in held)}
        return demo, receipt


def qualified_panel(repos, fixtures, held):
    engines = {}
    counts = {}
    accepted = set(range(len(fixtures)))
    both = fixtures + held
    semantics = [observation(dump(row["answer"])) for row in both]
    for name in ENGINES:
        files = closure(repos, name)
        try:
            repeats = 3 if name == "jmespath-go" else 2
            results = list(probe(name, files, both, repeats))
        except (OSError, ValueError, RuntimeError) as error:
            counts[name] = {"failure": str(error)[:1500]}
            print(f"{name}: {error}", flush=True)
            continue
        matching = {index for index in range(len(both))
                    if all(observation(dump(sample[index])) == semantics[index] for sample in results)}
        counts[name] = {"tested": len(both), "repeat_runs": repeats, "compliance_matched": sum(
            i < len(fixtures) for i in matching), "consumer_matched": sum(i >= len(fixtures) for i in matching)}
        print(f"{name}: {counts[name]}", flush=True)
        if not all(i in matching for i in range(len(fixtures), len(both))):
            counts[name]["failure"] = "an original consumer-held query did not qualify"
            continue
        aggregates = {}
        for row, observed in zip(held, results[0][len(fixtures):], strict=True):
            if "page_group" in row:
                aggregate = aggregates.setdefault(row["page_group"], {"values": [], "expected": row["aggregate"]})
                value = observed["value"]
                aggregate["values"].extend(value if isinstance(value, list) else [value])
        if len(aggregates) != 4 or any(not corpus.same(item["values"], item["expected"]) for item in aggregates.values()):
            counts[name]["failure"] = "an authored Botocore aggregate did not qualify"
            continue
        counts[name]["botocore_aggregates_matched"] = len(aggregates)
        engines[name] = files
        accepted &= matching
    if len(engines) < 2:
        raise ValueError("fewer than two complete native engines covered all consumer pages")
    train = [row for index, row in enumerate(fixtures) if index in accepted]
    return engines, train, counts


def publish(out, repos, engines, train, held, counts, routes, tasks, demos, held_verifier, excluded):
    prefix = out.relative_to(ROOT / "runs").as_posix()
    identity = "native-whole-package-jmespath-ports"
    held_rows = []
    for row in tasks:
        ident = row["id"].removesuffix("/train") + "/consumer-held"
        held_rows.append({**row, "id": ident, "task_id": ident, "split": "dev",
                          "verifier": {**row["verifier"], "public_cases": [], "private_cases": held_verifier}})
    encoded = {name: b"".join(dump(row) + b"\n" for row in rows) for name, rows in
               (("interactive", tasks), ("teacher", demos), ("held", held_rows))}
    groups = {}
    for group in sorted({row["group"] for row in train}):
        rows = [row for row in train if row["group"] == group]
        errors = Counter(item["error_class"] for item in rows if "error_class" in item)
        witnesses = {kind: next(item["id"] for item in rows if kind in item["answer"])
                     for kind in ("value", "error") if any(kind in item["answer"] for item in rows)}
        groups[group] = {"count": len(rows), "errors": dict(errors), "witnesses": witnesses}
    notices = []
    licensed = sorted(set(engines) | {"jmespath.js", "jmespath-awscli", "jmespath-botocore"})
    for name in licensed:
        paths = [PINS[name][3], "NOTICE"] if name == "jmespath-botocore" else [PINS[name][3]]
        for path in paths:
            raw = blob(repos, name, path)
            relative = f"notices/{name}-{path}"
            save(out / relative, raw)
            notices.append({**pin(name), "path": path, "sha256": sha(raw), "runs_copy": f"{prefix}/{relative}"})
    report = {
        "training": {"interactive": len(tasks), "teacher": len(demos)},
        "exports": {name: sha(raw) for name, raw in encoded.items()},
        "projects": [{"name": name, **pin(name), "closure_files": len(files), "closure_paths": sorted(files)}
                     for name, files in engines.items()],
        "routes": routes, "native": counts, "compliance_groups": groups,
        "workload": {"compliance_train": len(train), "consumer_held": len(held),
                     "consumer_distinct_queries": len({row["query"] for row in held}),
                     "consumer_query_collisions_excluded": excluded,
                     "successful": sum("value" in row["answer"] for row in train),
                     "erroneous": sum("error" in row["answer"] for row in train),
                     "held_rows": len(held_rows),
                     "consumer_held_sha256": sha(dump(held)), "compliance_train_sha256": sha(dump(train))},
        "reference_kind": "independent upstream peer with a reference adapter and live bounded source pages",
    }
    names = {f"{prefix}/{name}.jsonl": name for name in ("interactive", "teacher")}
    registry = {
        "inventory_entry": {
            "id": identity, "operator": "transpile", "evidence": "native_reference",
            "path": f"{prefix}/report.json", "rows": list(names),
            "select": ["training", "exports", "projects", "workload", "native", "compliance_groups"],
            "row_sha256": {path: ["exports", name] for path, name in names.items()}, "supporting_notices": notices,
        },
        "sources": [{"path": path, "inventory": identity,
                     "pool": "visual_loop_sources" if kind == "interactive" else "likelihood_rl_sources",
                     **({"privileged_trace": True} if kind == "teacher" else {})}
                    for path, kind in names.items()],
    }
    for name, raw in encoded.items():
        save(out / f"{name}.jsonl", raw)
    save(out / "compliance-selected.jsonl", b"".join(dump(row) + b"\n" for row in train))
    save(out / "consumer-held.private.jsonl", b"".join(dump(row) + b"\n" for row in held))
    save(out / "report.json", dump(report) + b"\n")
    if tasks:
        save(out / "registry.json", dump(registry) + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/whole-package-ports/jmespath")
    args = parser.parse_args()
    out = args.out.resolve()
    repos = {name: checkout(out.parent, name) for name in PINS if name != "jmespath.test"}
    held = held_cases()
    held_queries = {row["query"] for row in held}
    all_cases = list(vendored_cases(repos))
    fixtures = [row for row in all_cases if row["query"] not in held_queries]
    engines, train, counts = qualified_panel(repos, fixtures, held)
    assert held_queries.isdisjoint(row["query"] for row in train)
    if not any("error" in row["answer"] for row in train):
        raise ValueError("the common panel must retain native query errors")
    public_rows = {}
    for row in train:
        key = row.get("error_class", row["group"])
        public_rows.setdefault(key, row)
    public = [case("jmespath/compliance-public", list(public_rows.values()), True)]
    private = [row for row in train if row not in public_rows.values()]
    concealed = [case(f"jmespath/compliance-concealed/{start}", private[start:start + 48])
                 for start in range(0, len(private), 48)]
    held_verifier = [case("jmespath/botocore-held", [row for row in held if row["origin"] == "jmespath-botocore"]),
                     case("jmespath/aws-cli-held", [row for row in held if row["origin"] == "jmespath-awscli"])]
    tasks, demos, receipts = [], [], []
    for source, target in itertools.permutations(engines, 2):
        row = lesson(source, target, engines[source], public, concealed)
        try:
            demo, receipt = demo_row(row, source, engines[target], out / "artifacts", held_verifier)
        except (OSError, ValueError, RuntimeError) as error:
            receipts.append({"task": row["id"], "failure": str(error)[:1200]})
            print(f"{row['id']}: {error}", flush=True)
            continue
        print(f"{row['id']}: qualified", flush=True)
        tasks.append(row)
        demos.append(demo)
        receipts.append(receipt)
    publish(out, repos, engines, train, held, counts, receipts, tasks, demos, held_verifier, len(all_cases) - len(fixtures))
    return int(not tasks)


if __name__ == "__main__":
    raise SystemExit(main())
