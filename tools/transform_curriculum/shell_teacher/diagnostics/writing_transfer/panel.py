"""Derive a repository-held Python port from the original unist-util-position tests."""
import base64
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile

from tinker_multimodal import transform_cli, transform_script
from tinker_multimodal.repo_snapshot import manifest_digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "tools/transform_curriculum/editorconfig"))
from collect import blob, ensure, encode, digest, dump

PIN = {"repo": "https://github.com/syntax-tree/unist-util-position",
       "revision": "f7e6a973448608b0b9b20fdbc48a7b32f7630644", "license": "MIT"}
API = ("position", "pointStart", "pointEnd")
DRIVER = """import json
import sys
import position

jobs = json.load(sys.stdin)
print(json.dumps([getattr(position, method)(*args) for method, args in jobs]))
"""


def contract(language, entry):
    return {"language": language, "entry": entry, "build_cmd": [],
            "run_interface": {"kind": "cli", "exports": ["program"]}}


def native_cases(repo):
    files = {f: blob(repo, PIN, f).decode() for f in ("index.js", "lib/index.js", "license", "package.json")}
    test = blob(repo, PIN, "test.js").decode()
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp)
        for path, body in files.items():
            (target / path).parent.mkdir(exist_ok=True, parents=True)
            (target / path).write_text(body)
        # Interpose only the package imports in its test, forwarding arguments to the real implementation.
        (target / "capture.mjs").write_text(
            "import * as api from './index.js';\n"
            "function wrap(name) { return (...args) => {const result = api[name](...args);"
            "console.error(JSON.stringify([name,args,result])); return result;};}\n" +
            "\n".join(f"export const {name} = wrap('{name}');" for name in API))
        (target / "test.js").write_text(test.replace("'unist-util-position'", "'./capture.mjs'"))
        program = transform_script.prepare(target, contract("javascript", "test.js"))
        samples = []
        for _ in range(2):
            observation, _ = transform_cli.observe({}, program)
            stdout = base64.b64decode(observation["stdout"])
            if observation["exit"] or b"# fail 0" not in stdout:
                raise ValueError(f"Original test suite failed: {stdout[-400:]!r}")
            samples.append(base64.b64decode(observation["stderr"]).decode().splitlines())
        if samples[0] != samples[1]:
            raise ValueError("Upstream call traces differ across two isolated runs")
    by_args = defaultdict(dict)
    for line in samples[0]:
        name, args, value = json.loads(line)
        group = by_args[dump(args)]
        if name not in API or name in group:
            raise ValueError("Unknown or duplicate call in pinned test")
        group[name] = value
    if len(by_args) != 7 or any(set(group) != set(API) for group in by_args.values()):
        raise ValueError("Expected 21 upstream calls on seven argument lists")
    fixtures = []
    for args, values in by_args.items():
        queries = [[name, json.loads(args)] for name in API]
        result = [values[name] for name in API]
        fixtures.append({"id": digest(args.encode())[:16], "stdin": encode(dump(queries).encode()),
                         "stdout_codec": "json", "expected": {"exit": 0, "stdout": encode(dump(result).encode()),
                         "stderr": "", "world_sha256": manifest_digest([])}})
    # First call group is the valid complete node, and the empty argument list is the omitted node.
    public = [fixtures[0], fixtures[list(by_args).index("[]")]]
    private = [f for f in fixtures if f not in public]
    return files, public, private


def make_rows():
    repo = ensure(ROOT / "runs/operator-attainability/inputs/unist-util-position", PIN)
    files, public, private = native_cases(repo)
    rows = []
    for rung in ("library", "whole"):
        task = f"writing-transfer/unist-util-position/{rung}"
        verifier = {"kind": "repo_transform_cli", "target_contract": contract("python", "main.py"),
                    "workspace_files": files, "expose_public_cli_worlds": True,
                    "required_source_copies": {"license": "license"}, "public_cases": public, "private_cases": private}
        if rung == "library":
            verifier.update(target_starter_files={"main.py": DRIVER}, target_edit_files=["position.py", "license"])
        prompt = ("Port the complete unist-util-position package to an offline Python module position.py "
                  "exporting position, pointStart and pointEnd under their original names. A Python consumer "
                  "will import and call them directly. Return None for JavaScript undefined. Omit undefined "
                  "fields inside objects. Preserve the upstream license at dst://license. The main.py CLI "
                  "reads a JSON array of [method, arguments] pairs on stdin, calls the module, and prints "
                  "the ordered JSON results to stdout. Exit zero with empty stderr and no filesystem changes. ")
        prompt += ("The provided main.py consumer is already installed." if rung == "library" else
                   "Supply main.py as well as position.py in the initially empty target.")
        rows.append({"id": task, "task_id": task, "split": "dev", "language": "python",
                     "source_language": "javascript", "source_entry": "index.js", "oss_repo": PIN["repo"],
                     "oss_commit": PIN["revision"], "oss_license": PIN["license"], "prompt": prompt,
                     "verifier": verifier})
    return rows


def import_grade(target, cases):
    program = transform_script.prepare(target, contract("python", "main.py"))
    program = replace(program, argv=(*program.argv[:-1], "-c", "import sys\nsys.path.insert(0, '/target')\n" + DRIVER))
    outcomes = {}
    for case in cases:
        actual, _ = transform_cli.observe(case, program)
        outcomes[case["id"]] = transform_cli.mismatches(case, actual)
    return {"passed": all(not errors for errors in outcomes.values()), "mismatches": outcomes}
