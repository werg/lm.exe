"""Generate held fixtures from original upstream package tests and callers."""
import base64
import json
from pathlib import Path
import re
import sys
import tempfile

from tinker_multimodal import transform_cli, transform_script

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "tools/transform_curriculum/editorconfig"))
from collect import blob, digest, dump, encode, ensure

PINS = {
    "has-flag": {
        "repo": "https://github.com/sindresorhus/has-flag",
        "revision": "0b718d4ddc93676df1fd79c26161a8a158ed0330",
        "license": "MIT", "api": ["hasFlag"], "cases": 11,
        "contract": "Export hasFlag(flag, argv omitted) and use sys.argv for the omitted argv.",
    },
    "comma-separated-tokens": {
        "repo": "https://github.com/wooorm/comma-separated-tokens",
        "revision": "1c089f821008a95b4c001b5c288fa705506ea784",
        "license": "MIT", "api": ["parse", "stringify"], "cases": 11,
        "contract": "Export parse(value omitted) and stringify(values, options omitted), "
                    "with omitted values and JSON null handled as the upstream source specifies.",
    },
}
AVA_ADAPTER = """import test from 'node:test';
import assert from 'node:assert/strict';
export default (name, body) => test(name, () => body({
  true: (value, message) => assert.equal(value, true, message),
  false: (value, message) => assert.equal(value, false, message),
}));
"""
CAPTURE = """
function wrap(name, callable) {
  return (...args) => {
    const result = callable(...args);
    console.error(JSON.stringify([name, args, result]));
    return result;
  };
}
"""
NATIVE_CALLER = """import fs from 'node:fs';
const jobs = JSON.parse(fs.readFileSync(0, 'utf8'));
console.log(JSON.stringify(jobs.map(([name, args]) => api[name](...args))));
"""
PYTHON_CALLER = """import json
import sys

import port

jobs = json.load(sys.stdin)
print(json.dumps([getattr(port, name)(*args) for name, args in jobs]))
"""


STARTERS = {
    "has-flag": """def hasFlag(flag, argv=()):
    prefix = "" if flag.startswith("-") else "-" if len(flag) == 1 else "--"
    flag = prefix + flag
    for argument in argv:
        if argument == "--":
            break
        if argument == flag:
            return True
    return False
""",
    "comma-separated-tokens": """def parse(value):
    tokens = str(value or "").split(",")
    tokens = [token.strip() for token in tokens]
    if not tokens[-1]:
        tokens.pop()
    return tokens


def stringify(values, options=None):
    options = options or {}
    separator = (" " if options.get("padRight") else "") + ","
    if options.get("padLeft") is not False:
        separator += " "
    values = [str(value) for value in values]
    if values and values[-1] == "":
        values.append("")
    return separator.join(values).strip()
""",
}


def contract(language, entry):
    return {"language": language, "entry": entry, "build_cmd": [],
            "run_interface": {"kind": "cli", "exports": ["program"]}}


def native_observation(program, case):
    actual, _ = transform_cli.observe(case, program)
    second, _ = transform_cli.observe(case, program)
    if actual != second or actual["exit"] or actual["world_sha256"] != case["initial_world_sha256"]:
        raise ValueError(f"{program.argv[-1]}: unstable, failed, or changed the fixture tree: {actual!r}")
    return actual


def traces(program, argv=(), test=False):
    if not test:
        observation = native_observation(program, {"argv": list(argv)})
        return [json.loads(line) for line in base64.b64decode(observation["stderr"]).decode().splitlines()]

    samples = []
    for _ in range(2):
        case = {"argv": list(argv)}
        observation, _ = transform_cli.observe(case, program)
        stdout = base64.b64decode(observation["stdout"])
        if observation["exit"] or b"# fail 0" not in stdout or (
                observation["world_sha256"] != case["initial_world_sha256"]):
            raise ValueError(f"{program.argv[-1]}: original test suite failed: {stdout!r}")
        samples.append([json.loads(line) for line in base64.b64decode(observation["stderr"]).decode().splitlines()])
    if samples[0] != samples[1]:
        raise ValueError("Upstream call traces differ across isolated runs")
    return samples[0]


def native_cases(files, pin):
    api = pin["api"]
    default = api == ["hasFlag"]
    original_module = "import upstream from './index.js'; const api = {hasFlag: upstream};\n" if default else (
        "import * as api from './index.js';\n"
    )
    instrumented = files["test.js"].replace("'./index.js'", "'./capture.js'").replace("'ava'", "'./ava-adapter.js'")
    exports = ("export default wrap('hasFlag', api.hasFlag);" if default else "\n".join(
        f"export const {name} = wrap('{name}', api.{name});" for name in api
    ))
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        staged = {**files, "test.js": instrumented, "ava-adapter.js": AVA_ADAPTER,
                  "capture.js": original_module + CAPTURE + exports, "caller.js": original_module + NATIVE_CALLER}
        documented = []
        argv = []
        if default:
            readme = files["readme.md"]
            snippet = re.search(r"```js\n(.*?)```", readme, re.S)[1]
            argv = re.search(r"^\$ node foo\.js (.*)", readme, re.M)[1].split()
            staged["foo.js"] = snippet.replace("'has-flag'", "'./capture.js'")
            documented = [match == "true" for match in re.findall(r"//=> (true|false)", snippet)]
        for name, body in staged.items():
            (root / name).write_bytes(body.encode())

        def program(entry):
            return transform_script.prepare(root, contract("javascript", entry))

        cases = traces(program("test.js"), test=True)
        if len(cases) != pin["cases"]:
            raise ValueError("Incomplete upstream calls")
        if default:
            public = traces(program("foo.js"), argv=argv)
            if [r[2] for r in public] != documented or not all(len(r[1]) == 1 for r in public):
                raise ValueError("Implicit argv caller differs from its upstream examples")
            batches = [(argv, public[:2]), (argv, public[2:]), ([], cases)]
        else:
            if cases[0] != ["parse", [], []]:
                raise ValueError("Upstream test no longer verifies the omitted argument")
            batches = [([], [cases[0]]), ([], cases[1:])]

        results = []
        caller = program("caller.js")
        for argv, group in batches:
            requests = [[name, args] for name, args, _ in group]
            expected = [value for _, _, value in group]
            case = {"id": digest(dump([argv, requests]).encode())[:16], "argv": argv,
                    "stdin": encode(dump(requests).encode()), "stdout_codec": "json"}
            actual = native_observation(caller, case)
            if actual["stderr"] or json.loads(base64.b64decode(actual["stdout"])) != expected:
                raise ValueError("Native caller differs from original upstream assertions")
            results.append({**case, "expected": actual})
    return results


def make_rows():
    rows = []
    for name, pin in PINS.items():
        repo = ensure(ROOT / "runs/fresh-held-writer/inputs" / name, pin)
        names = ("index.js", "license", "package.json", "readme.md", "test.js")
        files = {f: blob(repo, pin, f).decode() for f in names}
        public, *private = native_cases(files, pin)
        task = f"fresh-writing-transfer/{name}/library"
        prompt = (
            f"Repair the Python port of {name} in port.py. {pin['contract']} "
            "The supplied main.py is an independent "
            "caller that imports port and invokes its library functions using the original argument list. "
            "It is read-only. Run the public tests to diagnose the defect, repair it, rerun tests and submit the passing target. "
            "Use the original implementation to interpret the behavioral contract."
        )
        verifier = {"kind": "repo_transform_cli", "target_contract": contract("python", "main.py"),
                    "workspace_files": {f: files[f] for f in ("index.js", "license", "package.json")},
                    "expose_public_cli_worlds": True,
                    "required_source_copies": {"license": "license"},
                    "target_starter_files": {"main.py": PYTHON_CALLER, "port.py": STARTERS[name],
                                             "license": files["license"]}, "target_edit_files": ["port.py"],
                    "public_cases": [public], "private_cases": private}
        rows.append({"id": task, "task_id": task, "split": "dev", "language": "python",
                     "source_language": "javascript", "source_entry": "index.js", "oss_repo": pin["repo"],
                     "oss_commit": pin["revision"], "oss_license": pin["license"], "prompt": prompt,
                     "verifier": verifier})
    return rows
