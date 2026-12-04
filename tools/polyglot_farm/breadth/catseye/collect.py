"""Reobserve pinned literate tests from standalone Cat's Eye language distributions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE.parent / "native_suites"), str(ROOT / "training")]

from collect import digest, dump, invoke, mounts_for, native_process_limit
from collect import render, require_train_language, snapshot, wire, write


PINS = json.loads((HERE / "pins.json").read_bytes())
SKIP = re.compile(r"exploit|vulnerab|attack|sandbox.?escape|/etc/|/proc/|/sys/|\.\./", re.I)
FUNCTION = re.compile(r'^    -> Tests for functionality "([^"]+)"$')
LINE = re.compile(r"^    ([|+=?])(?: (.*))?$")
HOST_LIMIT = {"ERL_FLAGS": "+S 1:1 +A 1 +SDio 1 +SDcpu 1", "TZ": "UTC", "LC_ALL": "C.utf8",
              "HOME": "/tmp", "PATH": "/usr/bin:/bin"}


def normalize(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def exclusions():
    haker = ROOT / "runs/esolang-native-units/engine/esolangs.json"
    bangyen = ROOT / "runs/polyglot-breadth/published-guests/upstream.tar.gz"
    ple = ROOT / "tools/polyglot_farm/bulk/evidence/wave56-portable-ple.json"
    exact = {normalize(row[key]) for row in json.loads(haker.read_bytes()) for key in ("id", "name")}
    with tarfile.open(bangyen) as bundle:
        for path in bundle.getnames():
            match = re.match(r"[^/]+/src/esolangs/languages/([^/]+)/", path)
            if match:
                exact.add(normalize(match[1]))
    exact.update(normalize(label) for label in json.loads(ple.read_bytes())["guests"])
    exact.update({"racket", "hedy", "befunge93", "befunge", "funge98", "thue"})
    return exact, {"hakerh400_manifest": digest(haker.read_bytes()), "bangyen_archive": digest(bangyen.read_bytes()),
                   "ple_receipt": digest(ple.read_bytes())}


def cases(text, scope, limit):
    block = {marker: [] for marker in "|+=?"}
    active = None
    line_number = 0

    def flush():
        if active != scope or not block["|"] or bool(block["="]) == bool(block["?"]):
            return None
        program = "\n".join(block["|"]) + "\n"
        stdin = "\n".join(block["+"]) + ("\n" if block["+"] else "")
        expected = "\n".join(block["="])
        error = "\n".join(block["?"]) if block["?"] else None
        if not program.strip() or max(map(len, (program, stdin, expected))) > 9000 or SKIP.search(program + stdin):
            return None
        return {"line": line_number, "program": program, "stdin": stdin,
                "expected_stdout": expected, "expected_error": error}

    emitted = 0
    for number, line in enumerate([*text.splitlines(), ""], 1):
        field = LINE.fullmatch(line)
        if field:
            marker, content = field.groups()
            if marker == "|" and (block["="] or block["?"]):
                result = flush()
                if result:
                    yield result
                    emitted += 1
                block = {marker: [] for marker in "|+=?"}
            if not block["|"]:
                line_number = number
            block[marker].append(content or "")
        else:
            result = flush()
            if result:
                yield result
                emitted += 1
            block = {marker: [] for marker in "|+=?"}
            if directive := FUNCTION.fullmatch(line):
                active = directive[1]
        if emitted >= limit:
            return


def read_pin(source, meta, path):
    return subprocess.check_output(["git", "-C", str(source), "show", f"{meta['revision']}:{path}"], timeout=8)


def prepare(name, meta, cache, out, budget, *, cached_only=False):
    source = cache / name
    rev = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if rev != meta["revision"]:
        raise ValueError("checked out revision differs from pinned tag object")
    diff = subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD"], timeout=8)
    if diff.returncode:
        raise ValueError("tracked interpreter bytes changed")
    native = Path(shutil.which(meta["host"]) or "").resolve(strict=True)
    if not native.is_file():
        raise ValueError(f"{meta['host']} missing")
    build = out / "runtime-cache" / name
    build.mkdir(parents=True, exist_ok=True)
    host_hash = digest(native.read_bytes())
    readme = read_pin(source, meta, meta["notice"])
    letters = out / (meta["split"] + "-notices")
    letters.mkdir(exist_ok=True)
    (letters / name).write_bytes(readme)
    notices = {"repo": meta["repository"], "revision": rev, "license": meta["license"], "path": meta["notice"],
               "sha256": digest(readme), "runs_copy": str((letters / name).resolve().relative_to(ROOT / "runs"))}
    tool_mounts = []
    if not native.is_relative_to("/usr") and not native.is_relative_to("/nix/store"):
        tool_mounts += ["--ro-bind", str(native), str(native)]
    if meta["host"] != "ghc":
        argv = [str(native), "-BS"] if meta["host"] == "python3" else [str(native)]
        return source, argv + ["/source/" + meta["entry"]], tool_mounts, host_hash, notices
    gmp = next(iter(sorted(Path("/usr/lib").glob("*/libgmp.so.10"))), None)
    if gmp is None:
        raise ValueError("the installed native GMP ABI is missing")
    identity = digest(wire([rev, host_hash, meta, digest(gmp.read_bytes()), "serial-ghc-v2"]).encode())
    marker = build / "pin"
    binary = build / "guest-lang"
    if not marker.exists() or marker.read_text() != identity or not binary.is_file():
        if cached_only:
            raise ValueError("no previously qualified native build")
        # The system has the versioned runtime library without the development
        # linker alias. Bind only the exact existing ABI through our build dir.
        alias = build / "libgmp.so"
        if not alias.exists():
            alias.symlink_to(gmp)
        ghc_root = native.parents[1]
        mounts = mounts_for(build, {"tool_roots": [str(ghc_root)]})
        status, _, error, _ = invoke([*mounts, "--ro-bind", str(source), "/source"],
                                     [str(native), "--make", "-j1", "-L/work", "-i/source/src", "-outputdir", "/work",
                                      "/source/" + meta["entry"], "-o", "/work/guest-lang"],
                                     cwd="/work", env=HOST_LIMIT, seconds=38, memory_mb=1024, process_limit=budget)
        if status:
            (build / "link-diagnostic.txt").write_bytes(error)
            raise ValueError("native build: " + error.decode(errors="replace")[:330])
        marker.write_text(identity)
    return source, ["/runtime"], ["--ro-bind", str(binary), "/runtime"], digest(binary.read_bytes()), notices


def observe(case, meta, engine, budget):
    source, command, tool_mounts, _, _ = engine
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        world = root / "world"
        world.mkdir()
        program = root / "guest"
        program.write_text(case["program"])
        mounts = [*mounts_for(world, {}), *tool_mounts, "--ro-bind", str(source), "/source",
                  "--ro-bind", str(program), "/guest"]
        args = [*command, *meta["argv"], "/guest"]
        prefix = meta.get("stdout_prefix_bytes")
        if prefix == 60:
            args = ["/bin/sh", "-c", '"$@" | head -c 60', "bounded", *args]
        if prefix == 80:
            args = ["/bin/sh", "-c", '"$@" 2>&1 | head -c 80', "bounded", *args]
        status, stdout, stderr, _ = invoke(mounts, args, cwd="/work", stdin=case["stdin"].encode(),
                                          seconds=5, memory_mb=1024, process_limit=budget, env=HOST_LIMIT)
        if len(stdout) + len(stderr) > 16000:
            raise ValueError("bounded observation size exceeded")
        return {"status": status, "stdout": stdout.decode(), "stderr": stderr.decode(), "world": snapshot(world)}


def verify(case, result):
    if case["expected_error"] is not None:
        return (result["status"] > 0 and result["status"] != 124
                and case["expected_error"] in result["stderr"] + result["stdout"])
    return (result["status"] == 0 and not result["stderr"]
            and result["stdout"].removesuffix("\n") == case["expected_stdout"])


def training_row(name, meta, record, support, claims):
    profile = (f"Report the first {meta['stdout_prefix_bytes']} bytes of the upstream bounded observation."
               if "stdout_prefix_bytes" in meta else "Report the entire stdout and stderr including line endings.")
    examples = "\n".join("Program:\n" + p["program"] + "\nstdin: " + wire(p["stdin"]) + "\nObserved: " + wire(obs)
                         for p, obs in support)
    prompt = (f"Execute the following {name} guest program. Operation: {meta['scope']}. {profile} "
              "Return JSON with status, stdout, stderr and the complete final working filesystem. "
              "The interpreter and source are mounted separately from the fresh working filesystem. "
              "Here are separately authored examples.\n\n" + examples + "\n\nQuery program:\n"
              + record["program"] + "\nstdin: " + wire(record["stdin"]))
    answer = wire(record["observation"])
    row = {"id": f"catseye-native/{name}/{record['line']}", "split": meta["split"], "track": "native_guest_apply",
           "source_language": name, "language": name, "oss_repo": "https://github.com/" + meta["repository"],
           "oss_commit": meta["revision"], "oss_license": meta["license"], "artifact_sha256": claims,
           "guest_program_sha256": digest(record["program"].encode()),
           "support_program_sha256": [digest(case["program"].encode()) for case, _ in support],
           "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer, "train": True}],
           "verifier": {"kind": "neural_interpreter_apply", "expected_json": answer}}
    if meta["split"] == "train":
        require_train_language(row)
    return row


def release_registry(out, notices):
    base = out.resolve().relative_to(ROOT / "runs")
    row_source = str(base / "train.jsonl")
    ident = "native-catseye-falderal-guests"
    return {
        "inventory": [{"id": ident, "operator": "interpreter", "evidence": "native_reference",
                       "path": str(base / "report.json"), "rows": [row_source],
                       "row_sha256": {row_source: ["exports", "train.jsonl"]},
                       "select": ["exports", "rows", "languages", "native_verified", "pin_exclusions", "stage17"],
                       "workload": "held_support_guest_apply", "effect": "process_streams_and_final_filesystem",
                       "supporting_notices": notices}],
        "auxiliary_sources": [{"path": row_source, "inventory": ident, "pool": "single_turn_sources"}],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/catseye-breadth/release")
    parser.add_argument("--sources", type=Path, default=ROOT / "runs/catseye-breadth/sources")
    parser.add_argument("--limit", type=int, default=18)
    parser.add_argument("--only", choices=PINS, nargs="+")
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--cached-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    forbidden, source_ids = exclusions()
    native_budget = native_process_limit()
    shards = {"train": [], "dev": []}
    reports, failures, notices, rejected = {}, {}, [], {}
    for name in args.only or PINS:
        meta = PINS[name]
        try:
            if normalize(name) in forbidden:
                raise ValueError("language already pinned in a prior collection")
            runtime = prepare(name, meta, args.sources, args.out, native_budget, cached_only=args.cached_only)
            text = read_pin(runtime[0], meta, meta["fixture"])
            done = []
            seen = set()
            errors = Counter()
            receipts = args.out / (meta["split"] + "-receipts") / name
            receipts.mkdir(exist_ok=True, parents=True)
            for case in cases(text.decode(), meta["scope"], args.limit):
                ident = digest(wire([case["program"], case["stdin"]]).encode())
                if ident in seen:
                    continue
                seen.add(ident)
                path = receipts / f"{ident}.json"
                try:
                    prior = json.loads(path.read_bytes()) if path.is_file() else {}
                    if (prior.get("runtime_sha256") == runtime[3] and prior.get("fixture_sha256") == digest(text)
                            and all(prior.get(key) == value for key, value in case.items())
                            and verify(case, prior["observation"])):
                        done.append(prior)
                        continue
                    if args.cached_only:
                        continue
                    first = observe(case, meta, runtime, native_budget)
                    if not verify(case, first):
                        errors["authored expectation differed"] += 1
                        continue
                    if first != observe(case, meta, runtime, native_budget):
                        errors["fresh native worlds disagree"] += 1
                        continue
                    verified = {**case, "program_sha256": digest(case["program"].encode()),
                                "runtime_sha256": runtime[3], "fixture_sha256": digest(text), "observation": first}
                    write(path, verified)
                    done.append(verified)
                except (ValueError, KeyError, OSError, RuntimeError) as error:
                    errors[str(error)[:150]] += 1
            rejected[name] = dict(errors)
            positive = [c for c in done if c["expected_error"] is None]
            distinct = {c["program_sha256"] for c in positive}
            if len(distinct) < 3 or len({c["observation"]["stdout"] for c in positive}) < 2:
                raise ValueError(f"insufficient distinct successful authored programs ({len(distinct)} programs)")
            support = [positive[0], next(c for c in positive[1:] if c["observation"]["stdout"] != positive[0]["observation"]["stdout"])]
            queries = [item for item in done if item["program_sha256"] not in {case["program_sha256"] for case in support}]
            records = [training_row(name, meta, c, [(case, case["observation"]) for case in support], runtime[3]) for c in queries]
            if not records:
                raise ValueError("all qualified programs were selected as supports")
            shards[meta["split"]].extend(records)
            reports[name] = {"split": meta["split"], "programs": len({c["program_sha256"] for c in done}),
                             "positive_programs": len(distinct), "authored_fixtures": len(done),
                             "error_fixtures": len(done)-len(positive), "query_rows": len(records),
                             "support_programs": [c["program_sha256"] for c in support], "runtime_sha256": runtime[3],
                             "fixture_sha256": digest(text), "profile": meta, "notice": runtime[4]}
            if meta["split"] == "train":
                notices.append(runtime[4])
            print(f"{name} qualified {len(done)} tests {len(records)} queries", flush=True)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as error:
            failures[name] = str(error)[:360]
            print(f"{name} excluded {failures[name]}", flush=True)
    exports = {str(name) + ".jsonl": dump(args.out / f"{name}.jsonl", rows) for name, rows in shards.items()}
    result = {"exports": exports, "rows": {name: len(data) for name, data in shards.items()}, "languages": reports,
              "native_verified": sum(r["authored_fixtures"] for r in reports.values()), "pin_exclusions": source_ids,
              "failures": failures, "fixture_exclusions": rejected, "supporting_notices": notices}
    if not args.skip_render and shards["train"]:
        result["stage17"] = render(shards["train"])
    write(args.out / "report.json", result)
    if "stage17" in result:
        write(args.out / "registry-entries.json", release_registry(args.out, notices))
    print(json.dumps({key: result[key] for key in ("rows", "native_verified", "failures")}), flush=True)


if __name__ == "__main__":
    main()
