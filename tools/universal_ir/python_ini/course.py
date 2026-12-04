"""Verify and publish the pinned three-module iniconfig workload."""

import argparse
import json
from pathlib import Path
import stat
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "training")]
sys.path.append(str(HERE.parent / "python_packages"))

from build import save
from ini_fixtures import cases
from ini_lower import EXPECTED, lower
# Import the package lane helpers without importing this script as course.
from python_packages.course import interactive, matches, pinned, registry, sha, views
from tinker_multimodal.encoder_downstream import validate_encoder_row
from tinker_multimodal.pseudo_notation import module_document
from tinker_multimodal.pseudo_package import execute, snapshot
from tinker_multimodal.repo_artifact import checkout
from tinker_multimodal.round1_mastery import wire
from tinker_multimodal.transform_cli import VerificationError, invoke


SPEC = {"revision": "93f5930e668c0d1ddf4597e38dd0dea4e2665e7a", "repo": "pytest-dev/iniconfig"}
ENTRY = "src/iniconfig/__init__.py"
BASE = ROOT / "runs/stage17-native-non-js"


def native(source, fixture):
    with tempfile.TemporaryDirectory() as work:
        world = Path(work)
        for file in fixture.get("files", []):
            path = world / file["path"]
            path.write_text(file["text"], encoding="utf-8")
            path.chmod(0o644)
        mounts = ["--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
                  "--ro-bind", str(source), "/source", "--ro-bind", str(HERE / "oracle.py"), "/oracle.py",
                  "--bind", str(world), "/world", "--tmpfs", "/tmp", "--dev", "/dev"]
        status, stdout, stderr, _ = invoke(mounts, ["/usr/bin/python3", "-I", "-B", "/oracle.py"], cwd="/world",
                                          stdin=wire({"calls": fixture["calls"]}).encode())
        if status:
            raise ValueError(stderr.decode(errors="replace")[-800:])
        return {"calls": json.loads(stdout), "world": snapshot(world), "root_mode": stat.S_IMODE(world.stat().st_mode)}


def verify(repo, out):
    sources = {"src/iniconfig/" + name: pinned(repo, SPEC, "src/iniconfig/" + name).decode() for name in EXPECTED}
    fixture_paths = ("testing/test_iniconfig.py", "example.ini")
    authored = {path: pinned(repo, SPEC, path).decode() for path in fixture_paths}
    revision = SPEC["revision"]
    notice = pinned(repo, SPEC, "LICENSE")
    pin = {"repository": "https://github.com/" + SPEC["repo"], "revision": revision, "license": "MIT",
           "notice_sha256": sha(notice), "license_path": "LICENSE"}
    modules = lower(sources)
    verified, failures, traces = [], {}, {}
    with tempfile.TemporaryDirectory() as work:
        source = Path(work)
        for path, text in sources.items():
            dest = source / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
        for fixture, provenance, predicate in cases(*authored.values()):
            ident = fixture["id"]
            try:
                first = native(source, fixture)
                second = native(source, fixture)
                trace = []
                translated, _ = execute("pseudo", modules, ENTRY, fixture, trace=trace)
                if not predicate(first) or not matches(first, second) or not matches(first, translated):
                    raise ValueError(f"{first} != {translated}")
                verified.append({"fixture": fixture, "observable": first, "upstream_fixture": provenance})
                traces[ident] = trace
            except (ValueError, KeyError, TypeError, OSError, VerificationError) as error:
                failures[ident] = str(error)
                print(f"{ident} failed: {error}", flush=True)

    def rejected(candidate, case):
        try:
            actual, _ = execute("pseudo", candidate, ENTRY, case["fixture"])
            return not matches(case["observable"], actual)
        except VerificationError as error:
            return "unknown module" in str(error)

    disk = next(case for case in verified if case["fixture"]["id"] == "readme-example")
    omitted = [path for path in modules if rejected({p: ir for p, ir in modules.items() if p != path}, disk)]
    if len(omitted) != len(modules):
        raise ValueError("the module omission probe unexpectedly succeeded")
    public_ids = {"readme-example", "tokenize-authored", "pypirc-multiline", "test_iniconig_section_duplicate_fails",
                  "lookup-default", "comment-characters"}
    public = [case for case in verified if case["fixture"]["id"] in public_ids]
    hidden = [case for case in verified if case["fixture"]["id"] not in public_ids]
    row = {
        "id": "python-package-to-ir/iniconfig", "schema": "repo-transform-cli/v1", "track": "whole_package_to_ir",
        "source_language": "python", "language": "lm.pseudo/1", "split": "train", "source_entry": ENTRY,
        "source_files": list(sources), "oss_repo": pin["repository"], "oss_commit": revision, "oss_license": "MIT",
        "provenance": {"iniconfig": pin},
        "prompt": (
            "Translate the iniconfig runtime package into executable lm.pseudo/1, using the supplied CommonJS ABI. "
            "Keep original file paths as logical module IDs and append .ir.json for target files. Preserve the license. "
            "Adapt the upstream IniConfig interface at the JSON boundary. "
            "load(path, data=null) returns sections in source order as "
            "[{name, line, items:[{name, value, line}]}]. Section and item lines are one-based. "
            "If data is null or omitted, load reads a UTF-8 file from the working directory via fs.readFileSync. "
            "lookup(path, data, section, name, fallback=null) implements IniConfig.get without a conversion callback. "
            "tokenize(path, text) returns [lineno, section, name, value] tuples as arrays with zero-based lines. "
            "iscommentline(line) returns an upstream comment check. Keep ParseError names and messages."
        ),
        "verifier": {"kind": "repo_transform_cli", "workspace_files": {**sources, "LICENSE": notice.decode()},
                     "target_contract": {"language": "lm.pseudo/1", "entry": ENTRY + ".ir.json", "build_cmd": [],
                                         "run_interface": {"kind": "pseudo_apply", "exports": ["commonjs"]}},
                     "public_cases": public, "private_cases": hidden},
    }
    validate_encoder_row(row)
    store = out / "train-artifacts"
    artifact, messages = interactive(row, modules, store)
    with checkout(store, artifact["artifact_id"]) as (metadata, tree):
        if metadata != artifact or any((tree / (path + ".ir.json")).read_text() != wire(module_document(ir))
                                       for path, ir in modules.items()):
            raise ValueError("published artifact differs from checked lowering")
    rows = {"train": [row], "encoder": [], "executor": [], "interactive": []}
    for case in public:
        selected = {**row, "verifier": {**row["verifier"], "public_cases": [case]}}
        example = views(selected, modules, artifact, traces)
        if not rows["encoder"]:
            rows["encoder"].append(example["encoder"])
        example["executor"]["id"] += "/" + case["fixture"]["id"]
        rows["executor"].append(example["executor"])
    rows["interactive"].append({
        **{field: row[field] for field in ("oss_repo", "oss_commit", "oss_license", "provenance", "split")},
        "id": row["id"] + "/interactive-reference", "task_id": row["id"], "passed": True,
        "artifact": artifact, "messages": messages,
    })
    exports = {}
    for kind, data in rows.items():
        raw = "".join(wire(record) + "\n" for record in data)
        save(out / (kind + ".jsonl"), raw)
        exports[kind] = sha(raw.encode())
    save(out / "train-notices" / pin["notice_sha256"], notice.decode())
    project = {"artifact": artifact, "pin": pin, "modules": EXPECTED,
               "authored_source_sha256": {path: sha(text.encode()) for path, text in authored.items()},
               "cases": len(verified), "public_cases": len(public), "concealed_cases": len(hidden),
               "native_calls": sum(len(case["fixture"]["calls"]) for case in verified),
               "native_errors": sum("error" in step for case in verified for step in case["observable"]["calls"]),
               "filesystem_cases": [case["fixture"]["id"] for case in verified if case["observable"]["world"]],
               "module_omission_rejected": omitted}
    report = {"exports": exports, "counts": {kind: len(data) for kind, data in rows.items()},
              "projects": {"iniconfig": project}, "failures": failures}
    save(out / "report.json", json.dumps(report, indent=2, sort_keys=True) + "\n")
    fragment = registry(out, pin)
    inventory = fragment["inventory"][0]
    inventory.update(id="native-iniconfig-multifile-pseudo", effect="ordered_ini_parsing_and_native_disk_reads",
                     workload="python_iniconfig_lowering_and_apply")
    for item in fragment["auxiliary_sources"]:
        item["inventory"] = inventory["id"]
    save(out / "registry-entries.json", json.dumps(fragment, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "release")
    parser.add_argument("--upstream", type=Path, default=BASE / "upstream/iniconfig")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    return verify(args.upstream, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
