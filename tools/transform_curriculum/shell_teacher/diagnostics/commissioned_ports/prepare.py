"""Rebuild commissioned package tasks from pinned native packages and authored cases."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multimodal import transform_script
from tinker_multimodal.transform_cli import invoke, observe

BASE = "stage5-commissioned-ports"
CONFIG = {
    "strip-json-comments": {
        "repo": "sindresorhus/strip-json-comments",
        "rev": "fb80504e71684a1e61eafc619edd8ba357c05470",
        "license": "MIT", "notice": "license", "entry": "index.js",
        "paths": ("index.js", "index.d.ts", "package.json", "readme.md"),
        "adapter": "strip.mjs",
        "prompt": (
            "Port the supplied strip-json-comments runtime package to Python using its standard library. "
            "Provide main.py and a reusable comment-stripping module. The CLI reads a JSON object with "
            "a file path under 'input' on stdin. The named file contains a JSON array of operations, "
            "each an array containing a value and optionally an options object with whitespace and "
            "trailingCommas. Input values outside the string domain return null. Print the result "
            "array as JSON. Preserve JavaScript's UTF-16 offsets when blanking comment characters. "
            "Consume all jobs without modifying the input files."
        ),
    },
    "ini": {
        "repo": "npm/ini",
        "rev": "3c96c74fd42584bd655e17a4e63e2ef0a3b406ee",
        "license": "ISC", "notice": "LICENSE", "entry": "lib/ini.js",
        "paths": ("lib/ini.js", "package.json", "README.md"),
        "adapter": "ini.cjs",
        "prompt": (
            "Port the supplied npm ini package to Python using only its standard library. "
            "Provide main.py and reusable encoding and decoding functions. Read a JSON object with "
            "a file path under 'input' on stdin. The file contains a JSON array of operations. "
            "Each operation is [method, value] or [method, value, options]. Supported methods are "
            "decode, parse, encode, stringify, safe and unsafe. Use the same defaults and options "
            "as the upstream library, including the optional string section shorthand and win32 "
            "line endings. Print the array of results as JSON and preserve the input files."
        ),
    },
    "mkdirp": {
        "repo": "isaacs/node-mkdirp",
        "rev": "b694079b54a0a59ef150c54b29c7c24e90d642f5",
        "license": "MIT", "notice": "LICENSE", "entry": "bin/cmd.js",
        "paths": ("bin/cmd.js", "index.js", "map.js", "lib/find-made.js", "lib/mkdirp-manual.js",
                  "lib/mkdirp-native.js", "lib/opts-arg.js", "lib/path-arg.js", "lib/use-native.js",
                  "package.json", "readme.markdown"),
        "prompt": (
            "Port the supplied mkdirp package's POSIX CLI to Python using only its standard library. "
            "Provide main.py and a reusable recursive directory creation module. Support multiple "
            "operands, the two mode forms, manual mode, first-created-path printing, help, version "
            "and the option terminator. Match final directory paths and POSIX modes, absolute paths "
            "in printed results, and CLI exit status and streams for native errors. Existing "
            "directories and files must keep their contents and mode."
        ),
    },
}

STRIP_CAPTURE = """import {writeFileSync} from 'node:fs';
import realTest from 'node:test';
import realStrip from './index.js';
const records = [];
let title;
const test = (name, fn) => realTest(name, () => {
    title = name;
    fn();
});
const stripJsonComments = (...args) => {
    if (typeof args[0] !== 'string' || args[0].length <= 50_000) records.push({title, args});
    return realStrip(...args);
};
process.on('exit', () => writeFileSync('/tmp/commission-cases.json', JSON.stringify(records, (_, v) =>
    typeof v === 'bigint' ? null : v)));
"""

INI_CAPTURE = """const fs = require('node:fs');
const real = require('./lib/ini.js');
const Module = require('node:module');
const load = Module._load;
const cases = [];
let title;
let origin;
const api = Object.fromEntries(Object.entries(real).map(([method, fn]) => [method, (...args) => {
  const values = JSON.parse(JSON.stringify(args));
  if (['encode', 'stringify'].includes(method) && process.platform === 'win32') {
    values[1] = typeof values[1] === 'string'
      ? {section: values[1], platform: 'win32'}
      : {...values[1], platform: 'win32'};
  }
  cases.push({title, origin, args: [method, ...values]});
  return fn(...args);
}]));
const noop = () => {};
const tap = {test(name, fn) {
  title = name;
  fn(tap);
}, end: noop, matchSnapshot: noop, not: noop, comment: noop, same: noop, equal: noop};
Module._load = (name, parent, ...args) => {
  if (name === 'tap') return tap;
  if (name === '..' || name === '../') return api;
  return load(name, parent, ...args);
};
for (const name of process.argv.slice(2)) {
  origin = name;
  title = name;
  require('./' + name);
}
console.log(JSON.stringify(cases));
"""

def dump(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def b64(raw):
    return base64.b64encode(raw).decode()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dump(value) + b"\n")


def pinned(out, name, conf):
    local = Path("/tmp") / f"lm-commission-{name}"
    dest = out / "checkouts" / name
    repo = "https://github.com/" + conf["repo"]
    if not (dest / ".git").exists():
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(dest)], check=True)
    probe = subprocess.run(["git", "-C", str(dest), "cat-file", "-e", conf["rev"] + "^{commit}"],
                           capture_output=True)
    if probe.returncode:
        origin = str(local) if (local / ".git").exists() else repo
        subprocess.run(["git", "-C", str(dest), "fetch", "-q", "--depth=1", origin, conf["rev"]],
                       check=True, timeout=90)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", "--detach", conf["rev"]], check=True)
    return dest


def native(root, entry, argv=(), writable=False):
    mounts, node = transform_script.runtime("javascript")
    status, stdout, stderr, _ = invoke(
        [*mounts, "--tmpfs", "/tmp", "--dev", "/dev",
         "--bind" if writable else "--ro-bind", str(root), "/upstream"],
        [*node, "/upstream/" + entry, *argv], cwd="/upstream", seconds=25,
    )
    if status or stderr:
        raise ValueError(f"{entry} failed ({status}): {(stderr + stdout)[-2000:].decode(errors='replace')}")
    return stdout


def strip_operations(checkout):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("package.json", "index.js", "sample.json", "sample-big.json"):
            shutil.copyfile(checkout / name, root / name)
        original = "import test from 'node:test';\nimport assert from 'node:assert/strict';\nimport stripJsonComments from './index.js';"
        source = (checkout / "test.js").read_text()
        if original not in source:
            raise ValueError("strip test imports changed")
        captured = STRIP_CAPTURE.replace("/tmp/commission-cases.json", "/upstream/capture.json")
        (root / "test.js").write_text(source.replace(original, "import assert from 'node:assert/strict';\n" + captured))
        native(root, "test.js", writable=True)
        records = json.loads((root / "capture.json").read_bytes())
    for item in records:
        item["origin"] = "test.js"
        if item["title"].startswith("the bundled sample"):
            item["origin"] = "sample-big.json" if len(item["args"][0]) > 50_000 else "sample.json"
    return records


def ini_operations(checkout):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(checkout / "lib", root / "lib")
        shutil.copytree(checkout / "test", root / "test")
        (root / "capture.cjs").write_text(INI_CAPTURE)
        names = ["test/foo.js", "test/duplicate-properties.js", "test/win32.js", "test/bar.js"]
        return json.loads(native(root, "capture.cjs", names))


def claim(checkout, conf, path, title):
    return {"repo": "https://github.com/" + conf["repo"], "revision": conf["rev"],
            "path": path, "sha256": digest((checkout / path).read_bytes()), "title": title}


def operations_cases(checkout, conf, name):
    records = strip_operations(checkout) if name == "strip-json-comments" else ini_operations(checkout)
    groups = {"public": [], "concealed": [], "held": []}
    seen = set()
    for item in records:
        title, origin, args = item["title"], item["origin"], item["args"]
        if not title or dump(args) in seen:
            continue
        seen.add(dump(args))
        if name == "strip-json-comments":
            if origin.startswith("sample") or title.startswith("non-ASCII"):
                group = "held"
            elif title in {"replace comments with whitespace", "remove comments", "strips trailing commas"}:
                group = "public"
            else:
                group = "concealed"
        elif origin == "test/bar.js":
            group = "held"
        elif title in {"decode from file", "encode with option", "decode with duplicate properties"}:
            group = "public"
        else:
            group = "concealed"
        groups[group].append(item)
    for group, items in groups.items():
        items = [item for item in items if len(dump(item["args"])) <= 850_000]
        width = 8 if group == "public" else 24
        for offset in range(0, len(items), width):
            batch = items[offset:offset + width]
            # Large sample files use separate cases to preserve the per-invocation stream limit.
            if group == "held" and name == "strip-json-comments":
                continue
            yield group, operation_case(checkout, conf, f"{group}/{offset}", batch)
        if group == "held" and name == "strip-json-comments":
            for index, item in enumerate(items):
                yield group, operation_case(checkout, conf, f"{group}/{index}", [item])


def operation_case(checkout, conf, ident, items):
    path = "fixtures/authored.json"
    return {"id": ident, "stdin": b64(dump({"input": path})),
            "files": {path: b64(dump([item["args"] for item in items]))}, "stdout_codec": "json",
            "lineage": [claim(checkout, conf, item["origin"], item["title"]) for item in items]}


def mkdirp_cases(checkout, conf):
    source = (checkout / "test/cmd.js").read_text()
    examples = [
        ("public", "making dirs", ["a", "b/c/d", "e"]),
        ("public", "print modes", ["a", "-m775", "-p"]),
        ("concealed", "noisily", ["a", "b/c/d", "--print"]),
        ("concealed", "manual", ["a", "b/c/d", "-p", "--manual"]),
        ("concealed", "invalid mode", ["--mode=XYZ"]),
        ("concealed", "make dir named --help", ["-p", "--", "--help"]),
        ("held", "-h --help prints usage", ["--help"]),
        ("held", "-v --version prints version", ["--version"]),
        ("held", "no dirs -> stderr usage", []),
    ]
    for group, title, args in examples:
        if repr(title) not in source:
            raise ValueError(f"missing authored test {title!r}")
        yield group, {"id": f"{group}/{title}", "argv": args,
                      "lineage": [claim(checkout, conf, "test/cmd.js", title)]}


def case_sets(checkout, conf, name):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path in conf["paths"]:
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checkout / path, dest)
        entry = conf["entry"]
        if adapter := conf.get("adapter"):
            entry = adapter
            shutil.copyfile(HERE / adapter, root / entry)
        target = contract("javascript", entry)
        program = transform_script.prepare(root, target)
        groups = {"public": [], "concealed": [], "held": []}
        iterator = mkdirp_cases(checkout, conf) if name == "mkdirp" else operations_cases(checkout, conf, name)
        for group, case in iterator:
            manifest = [] if group == "public" else None
            expected, _ = observe(case, program, manifest_out=manifest)
            if name != "mkdirp":
                if expected["exit"] or expected["stderr"]:
                    raise ValueError(f"native fixture failed: {case['id']}")
                answers = json.loads(base64.b64decode(expected["stdout"]))
                if len(answers) != len(case["lineage"]):
                    raise ValueError(f"incomplete native fixture: {case['id']}")
            case["expected"] = expected
            if manifest is not None:
                case["public_world_manifest"] = manifest
            groups[group].append(case)
    return groups


def contract(language, entry):
    return {"language": language, "entry": entry, "build_cmd": [],
            "run_interface": {"kind": "cli", "exports": ["program"]}}


def prepare(out, name):
    conf = CONFIG[name]
    checkout = pinned(out, name, conf)
    files = {path: (checkout / path).read_text() for path in (*conf["paths"], conf["notice"])}
    groups = case_sets(checkout, conf, name)
    pin = {"repo": "https://github.com/" + conf["repo"], "revision": conf["rev"], "license": conf["license"]}
    task = f"commissioned-package/{name}/javascript-to-python"
    row = {
        "id": task, "task_id": task, "split": "train", "language": "python",
        "track": "commissioned_whole_package_translation",
        "source_language": "javascript", "source_entry": conf["entry"], "oss_repo": pin["repo"],
        "oss_commit": conf["rev"], "oss_license": conf["license"], "provenance": [pin],
        "prompt": conf["prompt"] + f" Copy src://{conf['notice']} to dst://SOURCE-LICENSE.",
        "verifier": {"kind": "repo_transform_cli", "workspace_files": files,
                     "target_contract": contract("python", "main.py"),
                     "required_source_copies": {"SOURCE-LICENSE": conf["notice"]},
                     "expose_public_cli_worlds": True, "public_cases": groups["public"],
                     "private_cases": groups["concealed"]},
    }
    write(out / name / "task.jsonl", row)
    write(out / name / "held.json", groups["held"])
    notice = out / name / conf["notice"]
    notice.write_bytes((checkout / conf["notice"]).read_bytes())
    print(name, {group: sum(len(case["lineage"]) for case in cases) for group, cases in groups.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / BASE)
    parser.add_argument("--package", choices=CONFIG, action="append")
    args = parser.parse_args()
    failures = []
    for name in args.package or CONFIG:
        try:
            prepare(args.out.resolve(), name)
        except Exception as exc:
            failures.append((name, repr(exc)))
    if failures:
        raise SystemExit(failures)


if __name__ == "__main__":
    main()
