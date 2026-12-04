#!/usr/bin/env python3
"""Export native-verified semantic rows across disjoint upstream source scopes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory
import tarfile
from urllib.request import urlopen

from run import HERE, ROOT, digest, find_tool, invoke, mounts_for, safe_path, write

SAT = re.compile(r"(?:sat|unsat)\Z")
SMT_COMMENT = re.compile(r'("(?:""|[^"])*"|\|[^|]*\|)|;[^\n]*')
SMT_STATUS = re.compile(r"(?m)^[ \t]*\(set-info\s+:status\s+(?:sat|unsat|unknown)\s*\)\s*")
STAGE_DIR = "lib/tests"


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def store_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as pending:
        pending.write(text)
    Path(pending.name).replace(path)


def acquire(project, paths, cache):
    value = {}
    for path in paths:
        local = cache / project["revision"] / safe_path(path)
        if not local.is_file():
            url = f'https://raw.githubusercontent.com/{project["repo"]}/{project["revision"]}/{path}'
            with urlopen(url, timeout=20) as response:
                data = response.read(4 * 1024 * 1024 + 1)
            if len(data) > 4 * 1024 * 1024 or digest(data) != project["sha256"][path]:
                raise ValueError(f"Unexpected upstream bytes for {path}")
            local.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=local.parent, delete=False) as pending:
                pending.write(data)
            Path(pending.name).replace(local)
        data = local.read_bytes()
        if digest(data) != project["sha256"][path]:
            raise ValueError(f"Changed cached upstream bytes for {path}")
        value[path] = data
    return value


def invoke_observed(root, tool, argv, stdin=b"", *, seconds=10, extra_mount=(), env=None):
    if tool.startswith("/"):
        executable = Path(tool).expanduser().resolve(strict=True)
        args = [str(executable), *argv]
        more = ["--ro-bind", str(executable), str(executable)]
    else:
        executable = Path(find_tool(tool, {}))
        args = [str(executable), *argv]
        more = []
    code, stdout, stderr, _ = invoke(mounts_for(root, {}) + more + list(extra_mount), args, cwd="/work", stdin=stdin,
                                     seconds=seconds, memory_mb=2048, env={"HOME": "/tmp", **(env or {})})
    if code != 0:
        detail = (stderr or stdout).decode(errors="replace")[-350:]
        raise ValueError(f"{executable.name} returned {code}: {detail}")
    return stdout.decode(), stderr.decode(), digest(executable.read_bytes())


def statuses(output):
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines or not all(SAT.fullmatch(line) for line in lines):
        raise ValueError("Output contains something besides complete sat/unsat results")
    return lines


def smt(project, item, files, root):
    source = files[item["source"]].decode()
    program = SMT_COMMENT.sub(lambda match: match[1] or "", source)
    program = SMT_STATUS.sub("", program).strip()
    if not program or len(program.encode()) > 7500:
        raise ValueError("SMT program outside the curated prompt-size budget")
    if item.get("expected"):
        expected = statuses(files[item["expected"]].decode())
    else:
        expected = re.findall(r"(?m)^;\s*EXPECT:\s*(sat|unsat)\s*$", source) or re.findall(r"\(set-info\s+:status\s+(sat|unsat)\)", source)
        if not expected:
            raise ValueError("No matching upstream expected decision")
    versions = []
    for version, payload in [("4.12.1", source), ("4.14.1", program)]:
        path = str(Path.home() / ".local/opt/dafny/z3/bin" / f"z3-{version}")
        output, stderr, executable_sha = invoke_observed(root, path, ["-smt2", "-in"], payload.encode())
        if statuses(output) != expected or stderr.strip():
            raise ValueError("Z3 decision stream differs from the upstream expectation")
        versions.append({"version": version, "executable_sha256": executable_sha, "stdout_sha256": digest(output.encode())})
    prompt = "Evaluate the SMT-LIB 2 script. Return a JSON array containing only the sat or unsat decision for each check in order.\n\n"
    return prompt + program, expected, versions


def number_lines(output):
    lines = output.replace("\\\n", "").splitlines()
    if not lines or not all(re.fullmatch(r"-?(?:\d+(?:\.\d*)?|\.\d+)", line.strip()) for line in lines):
        raise ValueError("Output is not an exact decimal stream")
    return [line.strip() for line in lines]


def bc(project, item, files, root):
    source = files[item["source"]].decode().strip()
    if not source or len(source.encode()) > 7500:
        raise ValueError("Calculator program outside the curated prompt-size budget")
    expected = number_lines(files[item["expected"]].decode())
    evidence = []
    for _ in range(2):
        output, stderr, executable_sha = invoke_observed(root, "bc", ["-q", "-l"], files[item["source"]])
        if number_lines(output) != expected or stderr.strip():
            raise ValueError("Native GNU bc disagrees with the upstream decimal stream")
        evidence.append({"executable_sha256": executable_sha, "stdout_sha256": digest(output.encode())})
    prompt = (
        "Run the bc program with the standard math library available. Return a JSON array of the "
        "printed decimal lines as strings, preserving signs and scale.\n\n"
    )
    return prompt + source, expected, evidence


def nix_output(root, name, extra=()):
    output, _, tool_hash = invoke_observed(root, "nix", [
        "--extra-experimental-features", "nix-command", "eval", "--store", "dummy://", "--json",
        "--file", name, *extra,
    ], seconds=15)
    return json.loads(output), {"executable_sha256": tool_hash, "stdout_sha256": digest(output.encode())}


def nix(project, item, files, root):
    result, run_a = nix_output(root, item["source"])
    expected, run_b = nix_output(root, item["expected"])
    if encode(result) != encode(expected):
        raise ValueError("Nix array result differs from the upstream reference expression")
    prompt = "Evaluate this Nix expression, including its supplied support definitions. Return only the resulting JSON value.\n\n"
    source = files[item["source"]].decode()
    if "lib.nix" in source:
        support = next((data.decode() for name, data in files.items() if name.endswith("/lib.nix")), None)
        if support is None:
            raise ValueError("Missing Nix support scope")
        prompt += f"Support file lib.nix\n{support}\n\n"
    return prompt + source, result, [run_a, run_b]


def archived_subtree(project, cache):
    key = cache / project["revision"] / "lib-checkout"
    ready = key / ".verified-library"
    if ready.is_file():
        return key
    with TemporaryDirectory(prefix="nix-lib-stage-", dir=cache) as directory:
        stage = Path(directory)
        with urlopen(f'https://codeload.github.com/{project["repo"]}/tar.gz/{project["revision"]}', timeout=60) as response:
            with NamedTemporaryFile(dir=stage) as archive:
                shutil.copyfileobj(response, archive)
                archive.flush()
                with tarfile.open(archive.name) as tf:
                    for member in tf:
                        parts = member.name.split("/", 1)
                        if len(parts) != 2:
                            continue
                        rel = parts[1]
                        if rel == "lib" or rel.startswith("lib/") or rel in (".version", ".version-suffix", ".git-revision", "README.md"):
                            safe_path(rel)
                            member.name = rel
                            tf.extract(member, stage, filter="data")
        key.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(stage, key, dirs_exist_ok=True)
        ready.touch()
    return key


def nixpkgs(project, item, files, library):
    source = files[item["source"]].decode()
    token = "\nrunTests {"
    if source.count(token) != 1:
        raise ValueError("Nixpkgs test fixture has changed its exact test wrapper")
    case = item["test"]
    if not re.fullmatch(r"test[A-Za-z0-9_]+", case):
        raise ValueError("Unexpected Nixpkgs attribute name")
    match = re.search(rf"(?m)^  {case} = \{{\n    expr = ([\s\S]*?);\n    expected = ", source)
    if not match:
        raise ValueError("No pinned expr/expected pair for Nixpkgs task")
    program = match[1]
    with TemporaryDirectory(prefix="nixpkgs-pure-lib-") as directory:
        root = Path(directory)
        shutil.copytree(library / "lib", root / "lib")
        relative = f"{STAGE_DIR}/isolated-probe.nix"
        (root / relative).write_text(source.replace(token, "\n{", 1))
        predicate = f"tests: {{ actual = tests.{case}.expr; expected = tests.{case}.expected; }}"
        primary, run_a = nix_output(root, relative, ("--apply", predicate))
        replay, run_b = nix_output(root, relative, ("--apply", predicate))
    if encode(primary) != encode(replay) or encode(primary["actual"]) != encode(primary["expected"]):
        raise ValueError("Nixpkgs native evaluation differs from the upstream expected field")
    return ("Evaluate this real Nixpkgs lib test expression in the standard nixpkgs lib scope. "
            "Return only the resulting JSON value.\n\n" + program, primary["actual"], [run_a, run_b])


def execute(project, item, cache, library=None):
    identity = {"repo": project["repo"], "revision": project["revision"], "source": item["source"],
                "source_sha256": project["sha256"][item["source"]], "license": project["license"]}
    try:
        paths = [item["source"], project["notice"], *item.get("support", [])]
        if item.get("expected"):
            paths.append(item["expected"])
        files = acquire(project, paths, cache)
        with TemporaryDirectory(prefix="diverse-guest-") as folder:
            root = Path(folder)
            for path, data in files.items():
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            if project["mode"] == "nixpkgs":
                prompt, answer, observed = nixpkgs(project, item, files, library)
            else:
                prompt, answer, observed = {"smt": smt, "bc": bc, "nix": nix}[project["mode"]](project, item, files, root)
        row = {"id": item["id"], "split": project["split"], "language": project["language"],
               "task": "native-semantic-execution", "provenance": identity,
               "messages": [{"role": "user", "content": prompt}]}
        if project["split"] == "train":
            row["messages"].append({"role": "assistant", "content": encode(answer)})
        return {"row": row, "answer": answer, "receipt": {**identity, "passed": True, "runs": observed,
                "answer_sha256": digest(encode(answer).encode()), "scope": project["split"]}}
    except Exception as error:
        return {"receipt": {**identity, "passed": False, "reason": str(error), "scope": project["split"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=HERE / "diversity-cases.json")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/expansion-declarative")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/polyglot-expansion-cache")
    parser.add_argument("--grade", type=Path, help="candidate JSON object keyed by held-out row ID")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.grade:
        local = args.output / "dev-gold.private.json"
        if digest(local.read_bytes()) != json.loads((args.output / "verification.json").read_text())["private_gold_sha256"]:
            raise ValueError("Held-out observations do not match the native verification receipt")
        expected = json.loads(local.read_text())
        actual = json.loads(args.grade.read_text())
        correct = [key for key, value in expected.items() if isinstance(actual, dict) and key in actual and encode(actual[key]) == encode(value)]
        extras = sorted(set(actual) - set(expected)) if isinstance(actual, dict) else ["non-object"]
        passed = len(correct) == len(expected) and not extras
        print(encode({"passed": passed, "matched": len(correct), "total": len(expected), "extras": extras}))
        return 0 if passed else 1
    registry = json.loads(args.registry.read_text())
    train_projects = {p["repo"] for p in registry if p["split"] == "train"}
    dev_projects = {p["repo"] for p in registry if p["split"] == "dev"}
    if train_projects & dev_projects:
        raise ValueError("Project split overlap")
    library = {}
    rejected = {}
    for project in registry:
        try:
            notice = project["notice"]
            named_notice = args.output / "notices" / project["repo"].replace("/", "--")
            named_notice.parent.mkdir(parents=True, exist_ok=True)
            named_notice.write_bytes(acquire(project, [notice], args.cache)[notice])
        except Exception as error:
            rejected[project["repo"]] = str(error)
        if project["mode"] == "nixpkgs":
            try:
                library[project["repo"]] = archived_subtree(project, args.cache)
            except Exception as error:
                rejected[project["repo"]] = str(error)

    receipts = {}
    accepted = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        tasks = [(pool.submit(execute, project, item, args.cache, library.get(project["repo"])), project, item)
                 for project in registry if project["repo"] not in rejected for item in project["cases"]]
        for future, project, item in tasks:
            result = future.result()
            receipts[item["id"]] = result["receipt"]
            if result["receipt"]["passed"]:
                accepted.append(result)
            else:
                print(item["id"], result["receipt"]["reason"], flush=True)
    rows = {split: [] for split in ("train", "dev")}
    gold = {}
    signatures = set()
    outcomes = {}
    for result in accepted:
        row = result["row"]
        program = re.sub(r"\s+", "", row["messages"][0]["content"])
        identity = row["language"], program
        if identity in signatures:
            receipts[row["id"]]["duplicate_filtered"] = True
            continue
        signatures.add(identity)
        rows[row["split"]].append(row)
        outcomes.setdefault(row["language"], set()).add(encode(result["answer"]))
        if row["split"] == "dev":
            gold[row["id"]] = result["answer"]
    for split, examples in rows.items():
        store_text(args.output / f"{split}.jsonl", "".join(encode(row) + "\n" for row in examples))
    write(args.output / "dev-gold.private.json", gold)
    report = {
        "attempted_programs": sum(len(project["cases"]) for project in registry),
        "private_gold_sha256": digest((args.output / "dev-gold.private.json").read_bytes()),
        "native_verified_rows": {split: len(examples) for split, examples in rows.items()},
        "language_counts": {language: {split: sum(row["language"] == language for row in examples)
                                        for split, examples in rows.items()}
                            for language in sorted({p["language"] for p in registry})},
        "train_projects": sorted(train_projects), "dev_projects": sorted(dev_projects),
        "disjoint_projects": True, "failed_dependency_closures": rejected, "cases": receipts,
        "distinct_native_outcomes": {language: len(values) for language, values in sorted(outcomes.items())},
    }
    write(args.output / "verification.json", report)
    print(encode(report["language_counts"]), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
