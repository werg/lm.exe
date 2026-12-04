#!/usr/bin/env python3
"""Qualify existing OSS train sources by fresh native execution and compilation."""

import argparse
import base64
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from tinker_multimodal.transform_cli import guest_path, invoke, observe
from wave36_algorithms_codecs_geometry import (
    _extract_repos_and_commits_recursive, semantic_json_equal, strict_json_loads,
)

COHORT = {
    "wave32-long-horizon-dsl": {
        "thomasquintana/declarative-fsm", "davecan/easychain",
        "muhammadabdullah80/sqlite-audit-log", "swami529796/sql-sales-analytics",
    },
    "wave35-compilers-interpreters-vms": {
        "benthepoet/c-sexpr-parser", "nukata/little-scheme-in-python",
        "dmatlack/chip8", "ccode-archives/chex",
    },
    "wave36-algorithms-codecs-geometry": {
        "rafagafe/base85", "jackchouchani/reedsolomon",
        "biroeniko/lzw-compression", "trevorprater/pymorton",
    },
    "wave37-storage-databases-crdt": {
        "krabduke/kvstore", "arpitbbhayani/s4db", "stand1210/c-lru-", "nicolasff/keystack",
    },
}
HELD_OUT = re.compile(r"(?:^|[-_.])(?:eval|dev|development|validation|heldout|test|blind|promotion|sealed)(?:[-_.]|$)")
GIT_SHA = re.compile(r"[a-f\d]{40}")
FILE_BLOCK = re.compile(r"^#### `([^`\n]+)`\n(`{3,})[^\n]*\n(.*?)^\2[ \t]*$", re.M | re.S)
RUNTIME_ENV = {"PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "LC_ALL": "C"}
COMPILE_PYTHON = """
from pathlib import Path
import py_compile
import sys

for name in sys.argv[1:]:
    target = Path('/out', name).with_suffix('.pyc')
    target.parent.mkdir(parents=True, exist_ok=True)
    py_compile.compile('/src/' + name, cfile=str(target), dfile='/source/' + name,
                       doraise=True, invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)
"""


def items(path, errors=None):
    with path.open() as stream:
        for index, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("JSON row must be an object")
            except ValueError as error:
                if errors is None:
                    raise
                errors.append({"source_file": str(path), "source_line": index, "reason": str(error)})
                continue
            yield index, row


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def lineage_fields(row):
    task = row["task"] if isinstance(row.get("task"), dict) else {}
    for value in (row, row.get("metadata"), row.get("provenance"), row.get("verifier"),
                  row.get("oss_source"), task, task.get("metadata"), task.get("provenance")):
        if not isinstance(value, dict):
            continue
        repo = value.get("oss_repo") or value.get("oss_url") or value.get("repo")
        commit = value.get("oss_commit") or value.get("commit") or value.get("revision")
        pairs = [(repo, commit), (value.get("target_oss_repo"), value.get("target_oss_commit")),
                 (value.get("specializer_repo"), value.get("specializer_commit"))]
        for repo, commit in pairs:
            if not isinstance(repo, str) and not isinstance(commit, str):
                continue
            slug = re.sub(r"^(?:https?://|git@)github\.com[:/]|\.git/?$", "",
                          repo.lower() if isinstance(repo, str) else "").strip("/")
            yield slug, commit.lower() if isinstance(commit, str) else ""


def frozen_lineages(root):
    repos, commits = set(), set()
    paths = sorted(path for path in root.rglob("*.jsonl")
                   if HELD_OUT.search(path.name) or
                   any(HELD_OUT.fullmatch(part) for part in path.relative_to(root).parts[:-1]))
    unreadable = []
    for path in paths:
        try:
            for _, row in items(path):
                _extract_repos_and_commits_recursive(row, repos, commits)
                for repo, commit in lineage_fields(row):
                    if repo:
                        repos.add(repo)
                    if GIT_SHA.fullmatch(commit):
                        commits.add(commit)
        except (ValueError, OSError, AttributeError) as error:
            unreadable.append({"path": str(path), "reason": str(error)})
    if unreadable:
        raise ValueError(f"Unable to check frozen evaluation overlap: {unreadable}")
    if not repos or not commits:
        raise ValueError("No frozen evaluation lineage identifiers were found")
    return repos, commits, paths


def parse_prompt(row):
    prompt, = [message["content"] for message in row["messages"] if message["role"] == "user"]
    sources, tail = prompt.split("### Source Files\n", 1)[1].split("### Exact Invocation\n", 1)
    source_section, separator, input_section = sources.partition("### Initial Workspace Input Files\n")
    source, fixture = (
        {guest_path(name): content for name, _, content in FILE_BLOCK.findall(section)}
        for section in (source_section, input_section)
    )
    if not source or (separator and not fixture) or set(source) & set(fixture):
        raise ValueError("Invalid source or fixture section")
    block = re.match(r"^\s*```bash\n([^\n]+)\n```", tail)
    if not block:
        raise ValueError("Workload has no supported invocation")
    if row["language"] in {"python", "sqlite"}:
        entry = re.fullmatch(r"python3 ([A-Za-z0-9_./-]+\.py)", block[1])
        if not entry or guest_path(entry[1]) not in source:
            raise ValueError("Unsupported Python invocation")
        return source, fixture, ("python", entry[1])
    invocation = re.fullmatch(
        r"gcc -std=(c11|gnu11) ((?:[A-Za-z0-9_./-]+\.c )+)-o bin -lm && \./bin", block[1]
    )
    if row["language"] != "c" or not invocation:
        raise ValueError("Unsupported C invocation")
    units = [guest_path(name) for name in invocation[2].split()]
    if any(name not in source for name in units):
        raise ValueError("C invocation references an undeclared file")
    return source, fixture, ("c", invocation[1], *units)


def write_sources(root, files):
    for name, text in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)


def run_build(source, output, argv):
    mounts = ["--ro-bind", "/usr", "/usr", "--ro-bind", "/etc/alternatives", "/etc/alternatives",
              "--tmpfs", "/tmp", "--dev", "/dev", "--ro-bind", str(source), "/src",
              "--bind", str(output), "/out"]
    for name in ("/bin", "/lib", "/lib64"):
        path = Path(name)
        if path.is_symlink():
            mounts.extend(("--symlink", str(path.readlink()), name))
        elif path.exists():
            mounts.extend(("--ro-bind", name, name))
    status, _, stderr, _ = invoke(mounts, argv, cwd="/src", seconds=25)
    if status:
        raise ValueError(stderr.decode(errors="replace")[-1400:])


def assert_output(actual, expected, tolerance):
    if actual["exit"] or not semantic_json_equal(actual["output"], expected, float_tol=tolerance):
        raise ValueError("Fresh execution differed from the corpus oracle")


def execution(case, program, runtime=None):
    observed, elapsed = observe(case, program, runtime=runtime)
    if observed["exit"]:
        stderr = base64.b64decode(observed["stderr"]).decode(errors="replace").strip()
        raise ValueError(f"Native exit {observed['exit']}: {stderr[-800:]}")
    output = strict_json_loads(base64.b64decode(observed.pop("stdout")).decode())
    return {**observed, "output": output}, round(elapsed, 6)


def agrees(reference, candidate, tolerance):
    return (
        reference["exit"] == candidate["exit"]
        and reference["stderr"] == candidate["stderr"]
        and reference["world_sha256"] == candidate["world_sha256"]
        and semantic_json_equal(reference["output"], candidate["output"], float_tol=tolerance)
    )


def qualify(row, artifact):
    source, fixture, recipe = parse_prompt(row)
    if recipe[0] == "python":
        fixture.update({name: content for name, content in source.items() if not name.endswith(".py")})
    case = {"files": {name: base64.b64encode(text.encode()).decode() for name, text in fixture.items()},
            "env": RUNTIME_ENV}
    tolerance = float(row["verifier"].get("float_tol", 1e-6))
    with tempfile.TemporaryDirectory(prefix="lm-operator-reuse-") as work:
        root = Path(work)
        source_path = root / "source"
        build_path = root / "build"
        source_path.mkdir()
        build_path.mkdir()
        write_sources(source_path, source)
        if recipe[0] == "python":
            _, entry = recipe
            reference, reference_seconds = execution(
                case, source_path, ("/usr/bin/python3", "-B", f"/source/{entry}"),
            )
            run_build(source_path, build_path, [
                "/usr/bin/python3", "-c", COMPILE_PYTHON, *sorted(name for name in source if name.endswith(".py")),
            ])
            pyc_entry = str(Path(entry).with_suffix(".pyc"))
            candidate, candidate_seconds = execution(
                case, build_path, ("/usr/bin/python3", "-B", f"/source/{pyc_entry}"),
            )
            operator = "python_source_to_bytecode"
            target_entry = pyc_entry
        else:
            _, standard, *units = recipe
            gcc = ["/usr/bin/cc", f"-std={standard}"]
            run_build(source_path, build_path, [*gcc, "-O0", "-static", *units, "-lm", "-o", "/out/reference"])
            reference, reference_seconds = execution(case, (build_path / "reference").read_bytes())
            assembly = []
            for index, unit in enumerate(units):
                name = f"/out/unit-{index}.s"
                run_build(source_path, build_path, [*gcc, "-O2", "-S", unit, "-o", name])
                assembly.append(name)
            run_build(source_path, build_path, ["/usr/bin/cc", "-static", *assembly, "-lm", "-o", "/out/optimized"])
            candidate, candidate_seconds = execution(case, (build_path / "optimized").read_bytes())
            (build_path / "reference").unlink()
            operator = "c_source_to_optimized_assembly"
            target_entry = "optimized"

        assert_output(reference, row["verifier"]["expectedOutput"], tolerance)
        if not agrees(reference, candidate, tolerance):
            raise ValueError("Compiled artifact changed semantic output or final world")
        initial = case["initial_world_sha256"]
        effectful = initial != reference["world_sha256"]
        if effectful and agrees(reference, {**candidate, "world_sha256": initial}, tolerance):
            raise ValueError("Final-world control failed to detect a removed effect")
        artifact.mkdir(parents=True, exist_ok=True)
        digests = {}
        for file in sorted(build_path.rglob("*")):
            if file.is_file():
                relative = file.relative_to(build_path)
                raw = file.read_bytes()
                target = artifact / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                pending = target.with_name(target.name + ".pending")
                pending.unlink(missing_ok=True)
                pending.write_bytes(raw)
                if operator == "c_source_to_optimized_assembly" and relative.as_posix() == target_entry:
                    pending.chmod(0o555)
                pending.replace(target)
                digests[relative.as_posix()] = sha(raw)
        return {
            "operator": operator, "target_entry": target_entry,
            "reference": reference, "compiled": candidate,
            "fresh_execution_matches_corpus": True, "compiled_matches_fresh_execution": True,
            "initial_world_sha256": initial, "observable_filesystem_effect": effectful,
            "removed_effect_control_rejected": effectful,
            "reference_seconds": reference_seconds, "compiled_seconds": candidate_seconds,
            "artifact_sha256": digests, "source_sha256": {name: sha(text.encode()) for name, text in source.items()},
            "fixture_sha256": {name: sha(text.encode()) for name, text in fixture.items()},
            "tolerance": tolerance,
        }


def export(runs, out, max_rows):
    final_manifest = out / "manifest.json"
    if (out / "train.jsonl").exists() and (
        not final_manifest.exists() or json.loads(final_manifest.read_text()).get("schema") != "lm.exe/operator-train-reuse/1"
    ):
        raise ValueError("Output directory already contains an unrelated training file")
    evaluation_repos, evaluation_commits, inputs = frozen_lineages(runs)
    by_lineage = defaultdict(list)
    skipped = []
    out.mkdir(parents=True, exist_ok=True)
    for wave, repos in COHORT.items():
        source_file = runs / wave / "train.jsonl"
        remaining = Counter()
        for number, row in items(source_file, skipped):
            metadata = row.get("metadata") or {}
            repo = metadata.get("oss_repo", "").lower()
            commit = metadata.get("oss_commit", "").lower()
            if repo not in repos or metadata.get("task_style") not in {"exec_json", "exec_stateful"}:
                continue
            if remaining[repo] >= max_rows:
                continue
            remaining[repo] += 1
            row_id = row.get("id", "")
            identity = {"id": row_id, "wave": wave, "repo": repo, "commit": commit,
                        "license": metadata.get("oss_license"), "source_line": number,
                        "source_file": str(source_file.relative_to(runs)),
                        "source_row_sha256": sha(json.dumps(row, sort_keys=True).encode())}
            try:
                if row["split"] != "train" or not metadata.get("realOss") or not identity["license"] or not GIT_SHA.fullmatch(commit):
                    raise ValueError("Unpinned or non-train source")
                if repo in evaluation_repos or commit in evaluation_commits:
                    raise ValueError("Lineage overlaps a frozen evaluation input")
                artifact = out / "artifacts" / guest_path(row_id)
                evidence = qualify(row, artifact)
                write(artifact / "execution.json", {**identity, **evidence})
            except Exception as error:
                skipped.append({**identity, "reason": str(error)})
                print(f"{row_id}: {error}", flush=True)
                continue
            by_lineage[(repo, commit)].append(({**identity, **evidence}, row))
            print(f"{row_id}: native and {evidence['operator']} matched", flush=True)

    qualified, lineages, counters = [], [], defaultdict(Counter)
    with (out / "train.jsonl.tmp").open("w") as stream:
        for (repo, commit), cases in sorted(by_lineage.items()):
            verified_ids = []
            for evidence, row in cases:
                wrong = next((other["id"] for other, _ in cases if other["id"] != evidence["id"]
                              and not semantic_json_equal(other["reference"]["output"], evidence["reference"]["output"],
                                                          float_tol=evidence["tolerance"])), None)
                if wrong is None:
                    skipped.append({**evidence, "reason": "No discriminating same-lineage case"})
                    continue
                evidence["wrong_case_control_rejected"] = wrong
                verified_ids.append(evidence["id"])
                qualified.append(evidence)
                for operator in ("source_to_execution", evidence["operator"]):
                    counters[operator]["rows"] += 1
                    counters[operator]["wrong_case_controls_rejected"] += 1
                    counters[operator]["effectful_rows"] += int(evidence["observable_filesystem_effect"])
                    counters[operator]["removed_effect_controls_rejected"] += int(evidence["removed_effect_control_rejected"])
                messages = [message for message in row["messages"] if message["role"] != "assistant"]
                messages.append({"role": "assistant", "content": json.dumps(evidence["reference"]["output"], ensure_ascii=False)})
                stream.write(json.dumps({
                    "id": f"reuse/{evidence['id']}", "split": "train", "lang": row["language"],
                    "operator": "source_to_execution", "messages": messages, "passed": True,
                    "metadata": {key: evidence[key] for key in ("repo", "commit", "license", "source_row_sha256")},
                }, ensure_ascii=False) + "\n")
            if verified_ids:
                lineages.append({"repo": repo, "commit": commit, "verified_ids": verified_ids})
                for operator in {"source_to_execution", *(case["operator"] for case, _ in cases)}:
                    counters[operator]["lineages"] += 1

    (out / "train.jsonl.tmp").replace(out / "train.jsonl")
    toolchains = {name: subprocess.check_output(command, text=True).splitlines()[0] for name, command in (
        ("python", ["/usr/bin/python3", "--version"]), ("c", ["/usr/bin/cc", "--version"]),
    )}
    manifest = {"schema": "lm.exe/operator-train-reuse/1", "split": "train", "reused_lineages": lineages,
                "frozen_inputs": [str(path.relative_to(runs)) for path in inputs], "operators": dict(counters),
                "toolchains": toolchains, "qualified": qualified, "skipped": skipped}
    write(final_manifest, manifest)
    print(json.dumps({"operators": dict(counters), "skipped": len(skipped)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rows-per-lineage", type=int, default=3)
    args = parser.parse_args()
    if args.max_rows_per_lineage < 2:
        parser.error("At least two cases per lineage are required for the wrong-case control")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        export(args.runs.resolve(), out, args.max_rows_per_lineage)


if __name__ == "__main__":
    main()
