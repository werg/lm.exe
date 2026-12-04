"""Generate native transformation tasks from a pinned file-backed application and upstream databases."""
import base64
from hashlib import sha1, sha256
import json
from pathlib import Path
import sqlite3
import tempfile

from native import HERE, OUT, ROOT, SOURCE, UTILS, fetch, prepare, sources
from tinker_multimodal.transform_cli import invoke, observe


def encode(data):
    return base64.b64encode(data).decode()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def lines(rows):
    return "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows).encode()


def ref(pin):
    return {k: pin[k] for k in ("repo", "revision", "license")}


def capture_case(case, oracle):
    reference, _ = observe(case, oracle)
    actual, _ = observe(case, oracle)
    if actual != reference:
        raise ValueError(f"{case['id']}: native replay differed")
    expected_exit = int(case["id"].endswith("/exists"))
    if reference["exit"] != expected_exit or (reference["stderr"] and not expected_exit):
        raise ValueError(f"{case['id']}: unexpected oracle diagnostic {base64.b64decode(reference['stderr'])[:400]}")
    return {**case, "expected": reference}


def get_panel(pin, fixture, oracle):
    path = fetch(pin, fixture["path"])
    raw = path.read_bytes()
    if sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() != fixture["sha"]:
        raise ValueError(f"Git blob differs at {path}")
    with sqlite3.connect(path.resolve().as_uri() + "?immutable=1", uri=True) as db:
        tables = [t[0] for t in db.execute("SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    if not tables:
        raise ValueError("fixture has no application tables")
    name = f'{pin["repo"].split("/")[-1]}/{path.stem}'
    common = {"lineage": [ref(pin)], "env": {"NODE_NO_WARNINGS": "1"}, "stdin": ""}
    def case(action, argv, files, **extra):
        return {**common, "id": name + "/" + action, "argv": argv, "files": files, **extra}
    original = {"input.db": encode(raw)}
    args = ["dump", "input.db", "dump", "--all"]
    results = [capture_case(case("dump", args, original), oracle)]
    if len(tables) > 1:
        results.append(capture_case(case("exclude", [*args, "--exclude", tables[0]], original), oracle))
    # Materialize the native output tree as a real input to the other two commands.
    with tempfile.TemporaryDirectory() as work:
        world = Path(work)
        (world / "input.db").write_bytes(raw)
        status, _, stderr, _ = invoke([*oracle.mounts, "--bind", work, "/world", "--dev", "/dev", "--tmpfs", "/tmp"],
                                      [*oracle.argv, *args], cwd="/world")
        if status:
            raise ValueError(stderr.decode(errors="replace")[-500:])
        exported = {p.relative_to(world).as_posix(): encode(p.read_bytes()) for p in (world / "dump").iterdir()}
    # A complete table, including its genuine SQL schema and all rows.
    for table in sorted(tables, key=lambda n: (not bool(exported.get(f"dump/{n}.ndjson")), len(exported.get(f"dump/{n}.ndjson", "")), n)):
        core = f"dump/{table.replace('/', '')}"
        part = {path: exported[path] for path in (core + ".metadata.json", core + ".ndjson")}
        if sum(map(len, part.values())) > 125000:
            continue
        load = ["load", "out.db", "dump"]
        results.append(capture_case(case("load", load, part, sqlite_databases=["out.db"]), oracle))
        existing = {**part, "out.db": original["input.db"]}
        results.append(capture_case(case("exists", load, existing, sqlite_databases=["out.db"]), oracle))
        results.append(capture_case(case("replace", load + ["--replace"], existing, sqlite_databases=["out.db"]), oracle))
        for mode, suffix in (("array", ["--array"]), ("ndjson-file", ["--output", "records.jsonl"])):
            results.append(capture_case(case(mode, ["objects", core + ".ndjson", *suffix], part), oracle))
        break
    # Large published tables still qualify as complete dump workloads.
    return results


def task(split, cases, pins):
    ident = "sqlite-diffable/whole/" + split
    prompt = ("Port the supplied sqlite-diffable application to JavaScript using Node's node:sqlite. Publish main.js and "
              "the modules it requires. Preserve dump (--all, table names, repeated --exclude), load (--replace), "
              "and objects (--array, -o/--output) for the supplied CLI contract. File content and formatting are "
              "externally visible in this diff-friendly format. Match stdout, stderr, exit, directory contents "
              "and the reopened SQLite database. Preserve LICENSE in dst://source-notices/LICENSE.")
    target = {"language": "javascript", "entry": "main.js", "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}}
    # Supply a successful public case for each CLI operation and a real existing-table failure.
    public = [next(c for c in cases if c["id"].endswith("/" + suffix)) for suffix in ("dump", "array", "load", "exists")]
    return {"id": ident, "task_id": ident, "schema": "repo-transform-cli/v1", "split": split, "track": "whole_workload_translation",
            "domain": "sqlite_diffable", "source_language": "python", "language": "javascript", "source_entry": "main.py",
            "source_files": sorted(sources()), "oss_repo": SOURCE["repo"], "oss_commit": SOURCE["revision"],
            "oss_license": SOURCE["license"], "provenance": [ref(p) for p in pins], "prompt": prompt,
            "verifier": {"kind": "repo_transform_cli", "workspace_files": sources(), "target_contract": target,
                         "required_source_copies": {"source-notices/LICENSE": "LICENSE"},
                         "public_cases": public, "private_cases": [c for c in cases if c not in public]}}


def main():
    oracle = prepare()
    panels = {"train": [], "dev": []}
    provenance = {"train": [], "dev": []}
    failures = {}
    fixtures = json.loads((HERE / "fixtures.json").read_bytes())
    for pin in fixtures:
        for file in pin["files"]:
            label = pin["repo"] + "/" + file["path"]
            key = sha256((label + pin["revision"]).encode()).hexdigest()
            cache = OUT / "observations" / (key + ".json")
            # Invalidate evidence if the runtime, observer, native app, or collection recipe changes.
            from tinker_multimodal import transform_cli, repo_snapshot, sqlite_world, transform_script
            inputs = [Path(m.__file__) for m in (transform_cli, repo_snapshot, sqlite_world, transform_script)]
            inputs += [HERE / "collect.py", HERE / "native.py", HERE / "main.py", Path(oracle.argv[0])]
            fingerprint = sha256(b"".join(sha256(p.read_bytes()).digest() for p in inputs) + lines([pin, SOURCE, UTILS])).hexdigest()
            try:
                saved = json.loads(cache.read_bytes()) if cache.exists() else {}
                if (saved.get("fingerprint") == fingerprint and
                    sha256(lines(saved["cases"])).hexdigest() == saved["sha256"]):
                    result = saved["cases"]
                else:
                    result = get_panel(pin, file, oracle)
                    write(cache, lines([{"fingerprint": fingerprint, "sha256": sha256(lines(result)).hexdigest(), "cases": result}]))
                panels[pin["split"]].extend(result)
                if pin not in provenance[pin["split"]]:
                    provenance[pin["split"]].append(pin)
                print(label, len(result), flush=True)
            except (OSError, ValueError, sqlite3.Error) as exc:
                failures[label] = str(exc)
                print(label, str(exc), flush=True)
    write(OUT / "attempt.json", lines([{"failures": failures}]))
    if failures:
        raise ValueError("Incomplete native collection, see attempt.json")
    for split, cases in panels.items():
        write(OUT / (split + ".jsonl"), lines([task(split, cases, provenance[split])]))


if __name__ == "__main__":
    main()
