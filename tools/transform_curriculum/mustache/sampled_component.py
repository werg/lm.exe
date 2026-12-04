"""Audit the unchanged sampled Hogan module against native scan and parse."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from suite import ROOT, blob, dump, ref, samples, save, sha


DEST = ROOT / "runs/mustache-course/sampled-component"
SESSION = ROOT / "runs/shell-teacher-campaign-final/sessions/2d2f72bc7f3bbad7d545"
MODULE_SHA = "268430bd891772c8d4e7a8457c3c6541ce6737dac137634f68c8ec10b848a3ac"

NODE = """
const fs = require('node:fs');
const imported = require('/input/module.js');
const source = imported.default ?? imported;
if (typeof source.parse !== 'function') throw new TypeError('parse export missing');
const run = f => { try { return {value: f()}; } catch (e) { return {error: e.message}; } };
const fixtures = JSON.parse(fs.readFileSync(0, 'utf8'));
const rows = fixtures.map(({text}) => {
  if (process.argv[1] === 'wrong') {
    return {scan: run(() => source.parse(text)), parse: run(() => source.parse(text))};
  }
  return {
    scan: run(() => source.scan(text)),
    parse: run(() => source.parse(source.scan(text), text, {})),
  };
});
console.log(JSON.stringify({imported: true, rows}));
"""

PYTHON = """
import importlib.util
import json
import sys

def run(function):
    try:
        return {"value": function()}
    except Exception as error:
        return {"error": str(error)}

spec = importlib.util.spec_from_file_location("sampled_hogan", "/input/module.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
rows = []
for fixture in json.load(sys.stdin):
    text = fixture["text"]
    rows.append({
        "scan": run(lambda: module.scan(text)),
        "parse": run(lambda: module.parse(module.scan(text), text, {})),
    })
json.dump({"imported": True, "rows": rows}, sys.stdout)
"""


def execute(module, code, fixtures, role):
    with tempfile.TemporaryDirectory() as temp:
        compiled = Path(temp) / ("module.py" if role == "sampled" else "module.js")
        compiled.write_bytes(module)
        sandbox = ["/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session",
                   "--clearenv", "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr",
                   "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
                   "--dev", "/dev", "--proc", "/proc", "--ro-bind", str(compiled), "/input/" + compiled.name,
                   "--size", "16777216", "--tmpfs", "/tmp", "--chdir", "/tmp", "--"]
        cmd = (["/usr/bin/python3", "-I", "-B", "-c", code] if role == "sampled"
               else ["/usr/bin/node", "--max-old-space-size=96", "-e", code, role])
        proc = subprocess.run(sandbox + cmd, input=dump(fixtures), capture_output=True, timeout=30, check=True)
    return json.loads(proc.stdout)


def fixtures_for(workload):
    rows = []
    for row in workload:
        rows.append({"project": row["project"], "kind": "template", "id": row["id"], "text": row["template"]})
        for name, text in row["partials"].items():
            rows.append({"project": row["project"], "kind": "partial", "id": row["id"] + "/" + name, "text": text})
    return rows


def score(fixtures, reference, candidate):
    panel = {}
    differences = []
    for fixture, want, have in zip(fixtures, reference["rows"], candidate["rows"], strict=True):
        group = panel.setdefault(fixture["project"] + "/" + fixture["kind"],
                                 dict(scan=0, parse=0, both=0, total=0, native_errors=0, candidate_errors=0))
        matches = {op: dump(want[op]) == dump(have[op]) for op in ("scan", "parse")}
        for op, match in matches.items():
            group[op] += match
        group["both"] += all(matches.values())
        group["total"] += 1
        group["native_errors"] += any("error" in want[op] for op in matches)
        group["candidate_errors"] += any("error" in have[op] for op in matches)
        if not all(matches.values()):
            differences.append({"fixture": fixture, "native": want, "candidate": have, "matches": matches})
    return panel, differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, default=SESSION)
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    module = (args.session / "work/modules/hogan.py").read_bytes()
    if sha(module) != MODULE_SHA:
        raise ValueError("the sampled module changed")
    compiler = blob("hogan.js", "lib/compiler.js")
    if compiler != (args.session / "src/lib/compiler.js").read_bytes():
        raise ValueError("sampled source differs from the pinned Hogan compiler")
    fixtures = fixtures_for(samples())
    counts = {project: sum(item["kind"] == "template" and item["project"] == project for item in fixtures)
              for project in ("spec", "mustache.js")}
    if counts != {"spec": 130, "mustache.js": 39}:
        raise ValueError(f"the pinned workload panel changed: {counts}")
    reference = execute(compiler, NODE, fixtures, "reference")
    candidate = execute(module, PYTHON, fixtures, "sampled")
    wrong = execute(blob("mustache.js", "mustache.js"), NODE, fixtures, "wrong")
    observed, differences = score(fixtures, reference, candidate)
    controls, _ = score(fixtures, reference, wrong)
    whole = json.loads((args.session / "teacher-result.json").read_bytes())
    summary = {
        "source": {**ref("hogan.js"), "path": "lib/compiler.js", "sha256": sha(compiler)},
        "workload_pins": [ref(pin) for pin in counts],
        "fixture_sha256": sha(dump(fixtures)),
        "sample": {"session": args.session.name, "path": "modules/hogan.py", "sha256": sha(module),
                   **{key: whole[key] for key in ("task", "checkpoint", "submitted", "passed", "tokens_used", "turns")}},
        "sandbox_imported": candidate["imported"],
        "observed": observed,
        "wrong_module": {**ref("mustache.js"), "imported": wrong["imported"], "observed": controls},
        "component_passed": not differences,
        "standalone_scanner_passed": all(group["scan"] == group["total"] for group in observed.values()),
    }
    save(args.out / "observed.json", (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode())
    save(args.out / "differences.private.json", dump(differences) + b"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
