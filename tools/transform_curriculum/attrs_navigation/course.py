"""Replay a real upstream attrs change in a complete native repository."""
import argparse
import ast
import difflib
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile

from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv, format_tool_call

ROOT = Path(__file__).resolve().parents[3]
BASE = "inkling-v17-stage5-attrs-navigation"
REPO = "https://github.com/python-attrs/attrs"
BEFORE = "d3a98cf05ab15769003dcca3eae91cdd6504b83b"
AFTER = "4b5b295bb815bf845fa3570bf63781a88212db40"
SOURCE_PATHS = ["src/attr/_compat.py", "src/attr/_make.py"]
FIXTURE = "tests/test_setattr.py"
NOTICE = "LICENSE"
ID = "attrs-add-generator-setattr"
PUBLIC_FILE = "tests/test_stage5_public_setattr.py"
HELD_FILE = "tests/test_stage5_held_setattr.py"
PUBLIC = (
    "test_change", "test_change_with_generator_hook", "test_generator_hook_with_define",
)
HELD = (
    "test_generator_hook_executes_after_yielding", "test_generator_hook_not_called_in_init",
    "test_generator_hook_class_level", "test_generator_pre_yield_exception",
    "test_generator_post_yield_exception", "test_generator_yields_multiple_times",
)


def sha(body):
    return sha256(body).hexdigest()


def json_bytes(record):
    return (json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n").encode()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], timeout=60)


def prepare_checkout(repo):
    repo.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        git(repo, "init", "-q")
    for revision in BEFORE, AFTER:
        has_object = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "-e", revision + "^{commit}"],
            capture_output=True, check=False,
        )
        if has_object.returncode:
            git(repo, "fetch", "--depth=1", REPO, revision)
    header = git(repo, "cat-file", "commit", AFTER).split(b"\n\n", 1)[0].splitlines()
    if b"parent " + BEFORE.encode() not in header:
        raise ValueError("The published upstream commit has a different parent")


def file_at(repo, rev, path):
    return git(repo, "show", f"{rev}:{path}")


def case_file(text, names):
    suite = next(node for node in ast.parse(text).body if isinstance(node, ast.ClassDef) and node.name == "TestSetAttr")
    methods = {node.name: node for node in suite.body if isinstance(node, ast.FunctionDef)}
    lines = text.splitlines(keepends=True)
    source = "\n".join("".join(lines[methods[name].lineno - 1:methods[name].end_lineno]) for name in names)
    preamble = """# Pinned upstream TestSetAttr methods, replayed with native pytest.
import json
import os
from pathlib import Path
import re
import sys

import attr
import pytest


class TestSetAttr:
"""
    runner = """

if __name__ == "__main__":
    root = Path.cwd()
    paths = sorted((root / "src").rglob("*.py"))
    for path in paths:
        compile(path.read_bytes(), str(path), "exec")
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    result = pytest.main(["-c", "/dev/null", "--noconftest", "-p", "no:cacheprovider", "-q", __file__])
    modules = sorted(
        Path(module.__file__).relative_to(root).as_posix()
        for name, module in sys.modules.copy().items()
        if name.split(".", 1)[0] in {"attr", "attrs"} and getattr(module, "__file__", None)
    )
    print(json.dumps({"compiled_modules": len(paths), "imported_modules": modules}))
    sys.exit(result)
"""
    return preamble + source + runner


def replay(row, steps, expected_files=None):
    def summary(test):
        if not test["test_details"].get("total_tests"):
            raise ValueError(f"No native tests ran: {test}")
        return {
            "checks": test["test_details"], "exit_code": test["exit_code"],
            "package": next(
                json.loads(line)
                for line in test["stdout"].splitlines() if line.startswith('{"compiled_modules"')
            ),
        }

    with LargeRepoExecLoopEnv(row, max_turns=8, max_output_chars=6000) as env:
        observations = []
        for tool, args in steps:
            result = env.step(format_tool_call(tool, args))
            if not result.tool_result.get("ok") or result.done:
                raise ValueError(f"{tool}: {result.tool_result}")
            # Native timing is not part of the imitation target.
            stable = {key: value for key, value in result.tool_result.items() if key != "duration_s"}
            if "stdout" in stable:
                stable["stdout"] = re.sub(r" in [0-9.]+s", "", stable["stdout"])
            env.messages[-1]["content"] = json.dumps(stable, ensure_ascii=False, sort_keys=True)
            observations.append(stable)
        result = env.step("Submit the workspace after checking the public tests.")
        data = result.metrics
        if expected_files is not None:
            for path, content in expected_files.items():
                if (env.workspace_dir / path).read_bytes() != content.encode():
                    raise ValueError(f"{path}: verified workspace differs from the upstream change")
        return {
            "passed": result.passed, "submitted_final": env.submitted_final,
            "workspace_files": env.tree_meta["total_files"], "read_files": data["read_files"],
            "edited_files": data["edited_files"], "candidate_sha256": data["candidate_sha256"],
            "public": summary(data["public_test"]), "held": summary(data["hidden_test"]),
        }, env.messages, observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / BASE)
    parser.add_argument("--source", type=Path, default=ROOT / "runs" / BASE / "upstream")
    opts = parser.parse_args()
    base = opts.out.resolve().relative_to(ROOT / "runs").as_posix()
    out = opts.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    repo = opts.source
    prepare_checkout(repo)
    upstream_tree = git(repo, "archive", "--format=tar", BEFORE)
    archive_path = out / "attrs.tar.gz"
    archive_path.write_bytes(gzip.compress(upstream_tree, mtime=0))
    with tarfile.open(fileobj=io.BytesIO(upstream_tree), mode="r:") as tar:
        files = [member.name for member in tar.getmembers() if member.isfile()]
    if len(files) < 100:
        raise ValueError("Expected the complete attrs source tree")
    license_bytes = file_at(repo, BEFORE, NOTICE)
    if file_at(repo, AFTER, NOTICE) != license_bytes:
        raise ValueError("Pinned notice changed")
    (out / NOTICE).write_bytes(license_bytes)
    tests = file_at(repo, AFTER, FIXTURE)
    public = case_file(tests.decode(), PUBLIC)
    held = case_file(tests.decode(), HELD)
    gold = [
        {"file": path, "old": file_at(repo, BEFORE, path).decode(), "new": file_at(repo, AFTER, path).decode()}
        for path in SOURCE_PATHS
    ]
    prompt = (
        "Update this attrs checkout so a generator function can be used as an on_setattr hook for "
        "attr.s and attrs.define, at either field or class level. Set the attribute to its single "
        "yielded value. The pre-yield body sees the old value and the post-yield body sees the "
        "assigned value. Propagate exceptions, preserve existing behavior for regular hooks and "
        "initialization, and close a generator that yields again before reporting the invalid hook. "
        "Inspect the package through the repository tools and submit the verified Python code."
    )
    test_cmd = ["python3", PUBLIC_FILE]
    row = {
        "id": ID, "split": "train", "language": "python", "track": "repository_navigation_repair",
        "oss_repo": REPO, "oss_commit": BEFORE, "oss_license": "MIT",
        "provenance": [{"repo": REPO, "revision": AFTER, "license": "MIT"}],
        "messages": [{"role": "user", "content": prompt}],
        "verifier": {
            "kind": "wave41_large_repo_bugfix", "repo_archive_path": f"runs/{base}/{archive_path.name}",
            "workspace_files": {PUBLIC_FILE: public}, "hidden_files": {HELD_FILE: held},
            "target_files": SOURCE_PATHS, "allow_custom_test_cmd": False, "forbid_test_edits": True,
            "run_config": {"test_cmd": test_cmd, "env": {"PYTHONPATH": "src"}, "timeout_s": 30},
            "hidden_test_cmd": ["python3", HELD_FILE],
        },
    }
    negative, _, _ = replay(row, [])
    if negative["passed"] or negative["public"]["checks"]["passed_tests"] != 1:
        raise ValueError("The upstream parent did not reproduce the original failure")
    # Match the checked edits to the exact upstream patch, retaining compact local context.
    edits = []
    for change in gold:
        original = change["old"].splitlines(keepends=True)
        changed = change["new"].splitlines(keepends=True)
        chunks = difflib.SequenceMatcher(a=original, b=changed, autojunk=False).get_grouped_opcodes(n=4)
        for group in chunks:
            old = "".join(original[group[0][1]:group[-1][2]])
            new = "".join(changed[group[0][3]:group[-1][4]])
            if change["old"].count(old) != 1:
                raise ValueError(f"Ambiguous source edit in {change['file']}")
            edits.append({"file": change["file"], "old": old, "new": new})
    steps = [
        ("repo.list", {"glob": "src/attr/*.py", "max_results": 30}),
        ("repo.search", {"pattern": "def add_setattr", "glob": "src/attr/*.py", "max_matches": 20}),
        ("repo.read", {"path": SOURCE_PATHS[1], "start_line": 1164, "end_line": 1210}),
        ("repo.read", {"path": SOURCE_PATHS[0], "start_line": 1, "end_line": 115}),
        ("repo.edit", {"edits": edits}),
        ("repo.run_test", {}),
    ]
    repaired, messages, observations = replay(row, steps, {item["file"]: item["new"] for item in gold})
    if (not repaired["passed"] or not repaired["submitted_final"] or repaired["edited_files"] != SOURCE_PATHS
            or repaired["public"]["checks"]["passed_tests"] != len(PUBLIC)
            or repaired["held"]["checks"]["passed_tests"] != len(HELD)):
        raise ValueError(f"Upstream patch failed normal submission: {repaired}")
    if len(repaired["held"]["package"]["imported_modules"]) < 9:
        raise ValueError("Held executions did not load the package's required import closure")
    if any(name in str(messages) for name in HELD):
        raise ValueError("Held fixture names appeared in the model-visible teacher trajectory")
    if SOURCE_PATHS[1] not in observations[1]["files_matched"]:
        raise ValueError("Source navigation did not locate the setter implementation")
    partial = json.loads(json.dumps(edits))
    resumes = "                try:\n                    next(gen)\n"
    target = next(edit for edit in partial if resumes in edit["new"])
    target["new"] = target["new"].replace(resumes, "                return\n" + resumes, 1)
    control, _, _ = replay(row, [("repo.edit", {"edits": partial})])
    if (control["passed"] or control["public"]["checks"]["passed_tests"] != len(PUBLIC)
            or control["held"]["checks"]["passed_tests"] >= len(HELD)):
        raise ValueError(f"Wrong artifact did not isolate the held semantics: {control}")
    teacher = {key: row[key] for key in ("language", "split", "oss_repo", "oss_commit", "oss_license", "provenance", "track")}
    teacher.update(id=ID + "/navigation", task_id=ID, passed=True, messages=messages)
    exports = {}
    for kind, record in {"interactive": row, "teacher": teacher}.items():
        raw = json_bytes(record)
        (out / f"{kind}.jsonl").write_bytes(raw)
        exports[kind] = sha(raw)
    report = {
        "repository": REPO, "starting_revision": BEFORE, "upstream_fix_revision": AFTER,
        "archive": {"sha256": sha(archive_path.read_bytes()), "tracked_files": len(files)},
        "license_sha256": sha(license_bytes), "fixture_file": FIXTURE, "fixture_sha256": sha(tests),
        "public_methods": PUBLIC, "held_methods": HELD, "exports": exports, "baseline": negative,
        "upstream_repair": repaired, "missing_post_yield_control": control,
        "navigation": [step for step, _ in steps],
        "qualification": "Whole native source tree repair and package compilation; tests exercise generator setters.",
    }
    (out / "report.json").write_bytes(json_bytes(report))
    evidence_id = "native-attrs-large-repository-navigation"
    rows = [f"{base}/{kind}.jsonl" for kind in exports]
    (out / "registry.json").write_bytes(json_bytes({
        "inventory_entry": {
            "id": evidence_id, "operator": "transpile", "evidence": "native_reference",
            "path": f"{base}/report.json", "rows": rows,
            "row_sha256": {path: ["exports", kind] for path, kind in zip(rows, exports, strict=True)},
            "select": ["archive", "exports", "upstream_repair", "missing_post_yield_control", "navigation"],
            "workload": "large_repository_navigation_and_upstream_repair",
            "supporting_notices": [
                {"repo": REPO, "revision": revision, "license": "MIT", "path": NOTICE,
                 "runs_copy": f"{base}/{NOTICE}", "sha256": sha(license_bytes)}
                for revision in (BEFORE, AFTER)
            ],
        },
        "sources": [
            {"path": path, "inventory": evidence_id, "pool": pool}
            for path, pool in zip(rows, ("visual_loop_sources", "likelihood_rl_sources"), strict=True)
        ],
    }))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
