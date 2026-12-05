"""Commission and verify stateful literal rimraf and two HTTP parser package ports."""
import argparse
import gzip
import json
from pathlib import Path
import re
import shutil
import tempfile

from prepare import (HERE, ROOT, b64, claim, contract, digest, native,
                     operation_case, pinned, write)
from release import ARCHIVES, Renderer, capture, replay, save, write_rows
from evidence import restore_members
from tinker_multimodal import repo_snapshot, transform_script
from tinker_multimodal.transform_cli import invoke, observe

BASE = "stage5-commissioned-extensions"
INVENTORY = "native-commissioned-shell-filesystem-http"
PACKAGES = {
    "rimraf": {
        "repo": "isaacs/rimraf", "rev": "8c10fb8d685d5cc35708e0ffc4dac9ec5dd5b444",
        "license": "ISC", "notice": "LICENSE", "entry": "bin.js",
        "paths": ("bin.js", "rimraf.js", "README.md", "package.json"),
        "prompt": (
            "Port the POSIX literal-path workload of the pinned rimraf package to standard-library Python. "
            "Provide main.py and a reusable recursive removal module. Implement the native CLI stream and "
            "exit behavior for help, missing operands, and the -G, --no-glob, and -- argument forms. "
            "Delete supplied files, symbolic links themselves, and recursively remove directories. "
            "Process operands in order and ignore paths that do not exist. Paths are confined to the fixture "
            "world. Interpret path metacharacters literally in the no-glob profile. Leave unrelated files "
            "untouched."
        ),
    },
    "content-type": {
        "repo": "jshttp/content-type", "rev": "6115a4064e4dfd9845241c3f89c233ee2423deeb",
        "license": "MIT", "notice": "LICENSE", "entry": "index.js",
        "paths": ("index.js", "README.md", "package.json"),
        "tests": ("test/contentType_parse.js", "test/contentType_format.js"),
        "prompt": (
            "Port the pinned content-type parse and format package to standard-library Python. "
            "Each operation is [parse, value] or [format, value]. parse accepts header text, "
            "an object containing a lower-case header bag under headers, or a responseHeader object "
            "representing a ServerResponse's Content-Type value. The parse result is "
            "{type, parameters}. Format accepts {type, parameters} and returns exact header text. "
            "On failure return {error: message} with the upstream argument, media type, parameter, "
            "or missing header diagnostic."
        ),
    },
    "range-parser": {
        "repo": "jshttp/range-parser", "rev": "0f56ff8d4b579599f9f225f0a19f4ef1628c585f",
        "license": "MIT", "notice": "LICENSE", "entry": "index.js",
        "paths": ("index.js", "README.md", "package.json"),
        "tests": ("test/range-parser.js",),
        "prompt": (
            "Port the pinned range-parser package to standard-library Python. Each operation is "
            "[range, size, header] with an optional fourth options object containing combine. "
            "Return {type, ranges} on success. Each range is an inclusive {start, end} pair. "
            "Use the upstream -2 malformed and -1 unsatisfiable return values. For a thrown error "
            "return {error: message}. Preserve the native merge and original ordering when combining."
        ),
    },
}
EXTERNAL = {
    "content-type": {"repo": "expressjs/body-parser", "rev": "ce0ae132c13fc9d38ee19e4abaa41575408ba3fa",
                     "license": "MIT", "notice": "LICENSE", "name": "body-parser"},
    "range-parser": {"repo": "pillarjs/send", "rev": "4d246b3429f3ea44bb3a3193ef30d4497400f8ef",
                     "license": "MIT", "notice": "LICENSE", "name": "send"},
}
HEADER_PROMPT = (
    " Provide main.py and a reusable package module. The CLI reads a JSON object with "
    "an input fixture file path on stdin. The named file contains an array of operations. "
    "Print the result array as JSON and preserve all fixture files."
)


def source_native(repo, conf, root, files):
    for path in files:
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / path, dest)
    return conf["entry"]


def header_cases(out, name, conf, repo, root):
    tests = conf["tests"]
    source_native(repo, conf, root, (*conf["paths"], *tests))
    for script in ("header-fixtures.cjs", "headers.cjs"):
        shutil.copyfile(HERE / script, root / script)
    items = json.loads(native(root, "header-fixtures.cjs", tests))
    seen = set()
    groups = {"public": [], "concealed": [], "held": []}
    caller = EXTERNAL[name]
    upstream = pinned(out, caller["name"], caller)
    cache = out / "external" / caller["repo"] / caller["notice"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(upstream / caller["notice"], cache)

    def append(group, item):
        key = json.dumps(item["args"], sort_keys=True)
        if key in seen:
            return
        seen.add(key)
        groups[group].append(item)

    if name == "content-type":
        for path in ("test/json.js", "test/text.js", "test/raw.js"):
            raw = (upstream / path).read_text()
            values = re.findall(r"\.set\('Content-Type', '([^']+)'\)", raw)
            for value in dict.fromkeys(values):
                if ";" not in value:
                    continue
                append("held", {"origin": path, "title": "Original body-parser request header",
                                "args": ["parse", {"headers": {"content-type": value}}]})
    else:
        path = "test/send.js"
        raw = (upstream / path).read_text()
        requests = re.findall(r"\.get\('/([^']+)'\)\s*\.set\('Range', '([^']+)'\)", raw)
        for file, value in requests:
            fixture = upstream / "test" / "fixtures" / file
            if fixture.is_file():
                append("held", {"origin": path, "title": f"Original send Range request for {file}",
                                "args": ["range", fixture.stat().st_size, value, {"combine": True}],
                                "fixture": fixture.relative_to(upstream).as_posix()})

    for item in items:
        title = item["title"]
        group = "public" if title in {
            "should parse parameters", "should format basic type", "should parse str asking for last n bytes",
            "should combine overlapping ranges", "should return -2 for invalid str",
        } else "concealed"
        append(group, item)
    for group, items in groups.items():
        closure, pin = (upstream, caller) if group == "held" else (repo, conf)
        for start in range(0, len(items), 14):
            batch = items[start:start + 14]
            case = operation_case(closure, pin, f"{group}/{start}", batch)
            for entry, item in zip(case["lineage"], batch, strict=True):
                if fixture := item.get("fixture"):
                    entry["input_file"] = fixture
                    entry["input_sha256"] = digest((closure / fixture).read_bytes())
            yield group, case


def rimraf_cases(repo, conf):
    path = "test/bin.js"
    raw = (repo / path).read_text()
    files = {path: b64(b"\n") for path in re.findall(r"fs.writeFileSync\('([^']+)', '\\n'\)", raw)}
    if len(files) != 24:
        raise ValueError("the primary upstream fixture changed")
    for group, name, args in (
        ("public", "literal matches glob metacharacter", ["x/y/*.txt", "-G"]),
        ("concealed", "missing literal containing stars", ["**/*.txt", "-G"]),
        ("concealed", "short help", ["-h"]),
        ("held", "long help", ["--help"]),
    ):
        yield group, {"id": f"{group}/{name}", "argv": args, "files": files,
                      "lineage": [claim(repo, conf, path, name)]}

    basic = (repo / "test/basic.js").read_text()
    raw = (repo / "test/fill.js").read_text()
    if "rimraf.sync(__dirname + '/target')" not in basic or "fill(4, 10, 2" not in raw:
        raise ValueError("the recursive deletion test changed")
    # Keep upstream relative paths and regular files. Symlinks from fill.js are outside
    # the fixture mounting interface used here.
    filled = {}
    folders = []

    def fixture(depth, root):
        for slot in range(1, 11):
            filled[f"{root}/f-{depth}-{slot}"] = ""
        filled[f"{root}/[a-z0-9].txt"] = ""
        if depth > 1:
            for slot in (1, 2):
                folders.append(f"{root}/folder-{depth-1}-{slot}")
                fixture(depth - 1, f"{root}/d-{depth-1}-{slot}")

    fixture(4, "target")
    for group, case_name, args, data in (
        ("public", "sync removal", ["-G", "target"], filled),
        ("held", "initial clean", ["-G", "target"], {}),
        ("held", "refresh recursive cleanup", ["-G", "target", "target"], {**filled, **files}),
    ):
        lineage = [claim(repo, conf, "test/basic.js", case_name), claim(repo, conf, "test/fill.js", "regular entries")]
        yield group, {"id": f"{group}/{case_name}", "argv": args, "files": data,
                      "directories": folders if data else [], "lineage": lineage}


def prepare(out, name, conf):
    repo = pinned(out, name, conf)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        if name == "rimraf":
            entry = source_native(repo, conf, root, conf["paths"])
            cases = rimraf_cases(repo, conf)
        else:
            entry = "headers.cjs"
            cases = header_cases(out, name, conf, repo, root)
        groups = {"public": [], "concealed": [], "held": []}
        for group, case in cases:
            program = transform_script.prepare(root, contract("javascript", entry))
            manifest = [] if group == "public" else None
            expected, _ = observe(case, program, manifest_out=manifest)
            if expected["exit"] or expected["stderr"]:
                raise ValueError(f"{name}/{case['id']}: native fixture failed")
            case["expected"] = expected
            if manifest is not None:
                case["public_world_manifest"] = manifest
            groups[group].append(case)
    task = f"commissioned-package/{name}/javascript-to-python"
    source = {"repo": "https://github.com/" + conf["repo"], "revision": conf["rev"], "license": conf["license"]}
    prompt = conf["prompt"] + (HEADER_PROMPT if name != "rimraf" else "") + " Copy src://LICENSE to dst://SOURCE-LICENSE."
    row = {
        "id": task, "task_id": task, "split": "train", "language": "python",
        "track": "commissioned_whole_package_translation",
        "source_language": "javascript", "source_entry": conf["entry"], "oss_repo": source["repo"],
        "oss_commit": conf["rev"], "oss_license": conf["license"], "provenance": [source], "prompt": prompt,
        "verifier": {"kind": "repo_transform_cli",
                     "workspace_files": {path: (repo / path).read_text() for path in (*conf["paths"], conf["notice"])},
                     "target_contract": contract("python", "main.py"),
                     "required_source_copies": {"SOURCE-LICENSE": conf["notice"]}, "expose_public_cli_worlds": True,
                     "public_cases": groups["public"], "private_cases": groups["concealed"]},
    }
    if any(not items for items in groups.values()):
        raise ValueError(f"{name}: each panel needs a retained authored case")
    write(out / name / "task.jsonl", row)
    write(out / name / "held.json", groups["held"])
    print(name, {group: len(items) for group, items in groups.items()}, flush=True)



def rimraf_symlinks(out, *, record):
    name = "rimraf"
    conf = PACKAGES[name]
    archive = ARCHIVES / "rimraf-cases.json.gz"
    bundle = json.loads(gzip.decompress(archive.read_bytes()))
    if record:
        repo = pinned(out, name, conf)
        path = "test/fill.js"
        fixture = (repo / path).read_text()
        entries = (
            "fs.symlinkSync('f-' + depth + '-1', target + '/link-' + depth + '-good'",
            "fs.symlinkSync('does-not-exist', target + '/link-' + depth + '-bad'",
        )
        if any(entry not in fixture for entry in entries):
            raise ValueError("the upstream link fixture changed")
        bundle["symlink_fixture"] = {
            "lineage": claim(repo, conf, path, "valid and dangling link entries from the depth-four world"),
            "links": {"target/link-4-good": "f-4-1", "target/link-4-bad": "does-not-exist"},
            "files": ["target/f-4-1", "target/[a-z0-9].txt"],
            "argv": ["-G", "target/link-4-good", "target/link-4-bad", "target/link-4-good"],
        }
        archive.write_bytes(gzip.compress(json.dumps(bundle, sort_keys=True).encode(), mtime=0))

    case = bundle["symlink_fixture"]
    history = json.loads(gzip.decompress((ARCHIVES / "rimraf-shell.json.gz").read_bytes()))
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        source = root / "source"
        source.mkdir()
        for path, body in bundle["row"]["verifier"]["workspace_files"].items():
            (source / path).write_text(body)
        restore_members(root, history)
        target = root / "candidate"
        repo_snapshot.restore(target, root / "trees", history["state"]["sealed"])
        results = []
        for workspace, spec in (
            (source, contract("javascript", "bin.js")),
            (target, bundle["row"]["verifier"]["target_contract"]),
        ):
            world = workspace / "fixtures"
            world.mkdir()
            for file in case["files"]:
                dest = world / file
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.touch()
            for path, link in case["links"].items():
                (world / path).symlink_to(link)
            initial = repo_snapshot.snapshot(world)
            program = transform_script.prepare(workspace, spec)
            status, stdout, stderr, _ = invoke(
                [*program.mounts, "--bind", str(world), "/world", "--dev", "/dev", "--tmpfs", "/tmp"],
                [*program.argv, *case["argv"]], cwd="/world", memory_mb=1792,
            )
            for file in case["files"]:
                if not (world / file).is_file() or (world / file).read_bytes() != b"":
                    raise ValueError("literal link removal consumed a regular file")
            if any((world / path).is_symlink() for path in case["links"]):
                raise ValueError(f"{workspace.name}: literal link removal left a symbolic link ({status}, {stderr!r})")
            results.append({"initial_tree_sha256": initial, "final_tree_sha256": repo_snapshot.snapshot(world),
                            "exit": status, "stdout": b64(stdout), "stderr": b64(stderr)})
        if results[0] != results[1] or results[0]["exit"]:
            raise ValueError(f"rimraf fresh link workload mismatch: {results}")
    return {"passed": True, **case, **results[0]}


def release(out, *, record):
    renderer = Renderer()
    rows, tasks, notices, failures = [], {}, [], {}
    for name, conf in PACKAGES.items():
        try:
            if record:
                capture(out, name, conf)
                if pin := EXTERNAL.get(name):
                    archive = ARCHIVES / f"{name}-cases.json.gz"
                    bundle = json.loads(gzip.decompress(archive.read_bytes()))
                    notice = (out / "external" / pin["repo"] / pin["notice"]).read_text()
                    bundle["external_notices"].append({
                        "repo": "https://github.com/" + pin["repo"], "revision": pin["rev"],
                        "license": pin["license"], "path": pin["notice"], "text": notice,
                    })
                    archive.write_bytes(gzip.compress(json.dumps(bundle, sort_keys=True).encode(), mtime=0))
            link_holdout = rimraf_symlinks(out, record=record) if name == "rimraf" else None
            row, receipt, pin = replay(name, conf, out, renderer, base=BASE)
            if link_holdout is not None:
                receipt["symlink_holdout"] = link_holdout
            rows.append(row)
            tasks[name] = receipt
            notices.append(pin)
            print(name, receipt["artifact"]["artifact_id"], flush=True)
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            failures[name] = str(exc)
    if failures:
        save(out / "failures.json", failures)
        write_rows(out / "qualified-partial.jsonl", rows)
        raise SystemExit(failures)
    train = out / "train.jsonl"
    write_rows(train, rows)
    report = {"exports": {"teacher": digest(train.read_bytes())}, "rows": len(rows),
              "tasks": tasks, "scope": "Independent shell ports of one literal filesystem CLI and two HTTP parser packages."}
    reference = HERE / "extension-observed.json"
    if record:
        save(reference, report)
    elif report != json.loads(reference.read_bytes()):
        raise ValueError("independent extension replay differs from the frozen receipt")
    save(out / "report.json", report)
    name = f"{BASE}/train.jsonl"
    save(out / "registry.json", {
        "inventory_entry": {
            "id": INVENTORY, "operator": "transpile", "evidence": "native_reference",
            "path": f"{BASE}/report.json", "rows": [name], "row_sha256": {name: ["exports", "teacher"]},
            "select": list(report), "supporting_notices": notices,
        },
        "sources": [{"inventory": INVENTORY, "path": name, "pool": "likelihood_rl_sources",
                     "privileged_trace": True, "dedup_group": "shell-writing-view",
                     "dedup_fields": ["task_id", "artifact_id"]}],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "capture", "replay"))
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / BASE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        failures = {}
        for name, conf in PACKAGES.items():
            try:
                prepare(args.out, name, conf)
            except (ValueError, RuntimeError, OSError, KeyError) as exc:
                failures[name] = str(exc)
        if failures:
            raise SystemExit(failures)
    else:
        release(args.out, record=args.action == "capture")


if __name__ == "__main__":
    main()
