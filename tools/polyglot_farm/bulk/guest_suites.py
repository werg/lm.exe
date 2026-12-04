"""Verify new native guest languages against their original independent suites."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tarfile
import tempfile
from urllib.request import urlopen

from phpt import ROOT, canonical, jsonl
from ple import CPU, hash_file, invoke, mounts_for, resolve_package, tool_path, write

PROJECTS = {
    "Jsonnet": ("google/jsonnet", "2ef32abf3d5b83c24863949e8413b810d54c7f2a", "f876d01926477150da5013f2a38fe378db9605d8ee052c0eb68885a3715cde10", "LICENSE", "Apache-2.0"),
    "Dhall": ("dhall-lang/dhall-lang", "56b0997a4800bfc815ea221529a6bb2bfd6723dc", "88bec0924bfe3c4637e9d82e0a6e866d6e158f4c617e417a532b3cfb76a800a2", "LICENSE", "BSD-3-Clause"),
    "Rego": ("open-policy-agent/opa", "9849c20d07523a136137e014cad10fabc39a4c94", "68df151b9b13441cae20440ce1a63a9d6156865eff3e8ecb85baa5a770e4b410", "LICENSE", "Apache-2.0"),
    "WebAssembly": ("WebAssembly/spec", "4be0857b2e017869ed4c1e7e834a08bdada5caf8", "e4c303ac6999a62dc6e300be324fde957128edfc825ceda8e0504325b4177a7a", "test/LICENSE", "Apache-2.0"),
    "Nickel": ("nickel-lang/nickel", "434566095c4d397fea9b3a9efd2ba41754559d18", "dc2fd035b9c939672cb69f5d04a351a0a4f3933cfe7355a776fbe26bdef3ceb4", "LICENSE", "MIT"),
    "Raku": ("Raku/roast", "8a08413a1609a4a54a1d6e3998d2ae02cde96fc1", "292c282e5f94542ca3a642a8c201107e5cc46c62628da821c98fe7928275730a", "LICENSE", "Artistic-2.0"),
    "MiniZinc": ("MiniZinc/libminizinc", "03a74d6a9ee768c67fdc58c641a6ff6e5fd711c5", "b151c0b9439228f73a67ba12a5b35618f1372892a612292ecc70b5f3ed62bd17", "LICENSE.txt", "MPL-2.0"),
    "Nu": ("nushell/nushell", "af8b178e03eaca3882e2dbbf7a04c85c06f0bb0b", "ec940d0cb5169d3de46a34cb2f5de35ef7559af29bacf317da92df9389b327cb", "LICENSE", "MIT"),
}


def sha(data):
    return sha256(data).hexdigest()


def acquire(cache, guest):
    repo, pin, digest, _, _ = PROJECTS[guest]
    name = repo.split("/")[1]
    archive = cache / (name + ".tar.gz")
    if not archive.is_file():
        with urlopen(f"https://codeload.github.com/{repo}/tar.gz/{pin}", timeout=90) as reply:
            data = reply.read(128 * 1024 * 1024 + 1)
        if sha(data) != digest:
            raise ValueError(f"{guest} archive checksum mismatch")
        archive.write_bytes(data)
    if hash_file(archive) != digest:
        raise ValueError(f"{guest} cached archive checksum mismatch")
    root = cache / f"{name}-{pin}"
    if not root.is_dir():
        with tempfile.TemporaryDirectory(dir=cache) as directory, tarfile.open(archive) as source:
            source.extractall(directory, filter="data")
            directories = [folder for folder in Path(directory).iterdir() if folder.is_dir()]
            if len(directories) != 1:
                raise ValueError("Unexpected upstream archive structure")
            directories[0].replace(root)
    return root


def sandbox(root, source, argv, stdin=b"", cwd="/work", seconds=25):
    mounts = mounts_for(root, {}) + ["--ro-bind", str(source), "/source"]
    args = ["/usr/bin/taskset", "-c", CPU, *map(str, argv)]
    code, stdout, stderr, elapsed = invoke(mounts, args, cwd=cwd, stdin=stdin,
        env={"HOME": "/tmp", "XDG_CACHE_HOME": "/tmp", "NO_COLOR": "1"}, seconds=seconds, memory_mb=4096)
    if code:
        raise ValueError(f"native exit {code}: {(stderr or stdout).decode(errors='replace')[-350:]}")
    if stderr:
        raise ValueError("native stderr: " + stderr.decode(errors="replace")[-350:])
    return stdout.decode(), round(elapsed, 3)


def paired(root, guest):
    if guest == "Jsonnet":
        names = ("array_comparison", "array_comparison2", "digitsep", "dos_line_endings",
                 "invariant_manifest", "safe_integer_conversion", "sanity", "sanity2",
                 "stdlib", "unicode_bmp", "unix_line_endings")
        for stem in names:
            yield f"test_suite/{stem}.jsonnet", f"test_suite/{stem}.jsonnet.golden"
    if guest == "Dhall":
        directory = root / "tests/normalization/success/unit"
        terms = ("List", "NaturalFold", "Optional", "Record", "Let", "Prefer", "Text", "With")
        picked = []
        groups = Counter()
        for source in sorted(directory.glob("*A.dhall"), key=lambda p: sha(p.name.encode())):
            category = next((name for name in terms if name.lower() in source.name.lower()), None)
            expected = source.with_name(source.name[:-7] + "B.dhall")
            if category and groups[category] < 4 and expected.is_file() and source.stat().st_size <= 7000:
                picked.append((source, expected))
                groups[category] += 1
        for source, expected in picked:
            yield source.relative_to(root).as_posix(), expected.relative_to(root).as_posix()
    if guest == "Nickel":
        directory = root / "cli/tests/snapshot"
        cases = []
        for source in (directory / "inputs/eval").rglob("*.ncl"):
            contents = source.read_text()
            if not (re.search(r"^# command = \['eval'\]", contents, re.M) and "capture = 'stdout'" in contents):
                continue
            hits = list((directory / "snapshots").glob("snapshot__eval_stdout_" + source.name + ".snap"))
            if len(hits) == 1 and len(contents) <= 5000:
                cases.append((source, hits[0]))
        for source, expected in sorted(cases, key=lambda pair: sha(pair[0].name.encode()))[:24]:
            yield source.relative_to(root).as_posix(), expected.relative_to(root).as_posix()


def check_pair(guest, root, paths, lookup):
    source, expected = paths
    program = "/source/" + source
    gold = (root / expected).read_text()
    with tempfile.TemporaryDirectory(prefix="native-conformance-pair-") as directory:
        work = Path(directory)
        if guest == "Jsonnet":
            wanted = canonical(json.loads(gold))
            results = []
            for package in ("jsonnet", "go-jsonnet"):
                executable = lookup(package, "jsonnet")
                raw, elapsed = sandbox(work, root, [executable, program], cwd="/source/test_suite")
                actual = canonical(json.loads(raw))
                if actual != wanted:
                    raise ValueError(f"{package} disagrees with upstream JSON")
                results.append(elapsed)
            return wanted, results
        if guest == "Dhall":
            tool = lookup("dhall", "dhall")
            formatted, _ = sandbox(work, root, [tool, "--plain", "format"], stdin=gold.encode())
            wanted = formatted.strip()
            results = []
            for _ in range(2):
                out, elapsed = sandbox(work, root, [tool, "--plain", "normalize", "--file", program],
                                       cwd=str(Path(program).parent))
                formatted_actual, _ = sandbox(work, root, [tool, "--plain", "format"], stdin=out.encode())
                if formatted_actual.strip() != wanted:
                    raise ValueError("Native normal form differs from upstream expected AST rendering")
                results.append(elapsed)
            return wanted, results
        wanted = gold.split("---", 2)[2].strip()
        results = []
        for _ in range(2):
            out, elapsed = sandbox(work, root, [lookup("nickel", "nickel"), "eval", program])
            if out.strip() != wanted:
                raise ValueError("Native output differs from upstream CLI snapshot")
            results.append(elapsed)
        return wanted, results


def wasm(root, source, lookup):
    with tempfile.TemporaryDirectory(prefix="native-wast-conformance-") as directory:
        work = Path(directory)
        path = "/source/" + source
        _, conversion = sandbox(work, root, [lookup("wabt", "wast2json"), "--enable-all", path, "-o", "/work/spec.json"])
        out, wabt = sandbox(work, root, [lookup("wabt", "spectest-interp"), "--enable-all", "/work/spec.json"])
        result = re.search(r"(\d+)/(\d+) tests passed", out)
        if not result or int(result[1]) != int(result[2]) or int(result[2]) < 2:
            raise ValueError("WABT did not report complete official spec assertions")
        _, wasmtime = sandbox(work, root, [lookup("wasmtime", "wasmtime"), "wast", "-O", "memory-reservation=16777216",
                                           "-O", "memory-guard-size=65536", path], seconds=45)
        # Preserve numeric/action assertion diversity from the original conformance manifest.
        manifest = json.loads((work / "spec.json").read_text())
        assertions = [dict(kind=record["type"], line=record["line"], action=record.get("action"),
                           expected=record.get("expected")) for record in manifest["commands"]
                      if record["type"].startswith("assert_")]
        if not assertions:
            raise ValueError("WAST contains no applicable upstream assertions")
        return {"assertions": assertions, "wabt_passed": int(result[1])}, [conversion, wabt, wasmtime]


def raku(root, source, lookup):
    contents = (root / source).read_text()
    literal = re.search(r"^plan\s+(\d+)\s*;", contents, re.M)
    if not literal:
        raise ValueError("File has no literal top-level TAP plan")
    expected = int(literal[1])
    seen = []
    for _ in range(2):
        with tempfile.TemporaryDirectory(prefix="native-raku-tap-") as directory:
            out, elapsed = sandbox(Path(directory), root, [lookup("rakudo", "raku"), "-I/source/packages",
                                   "/source/" + source], cwd="/source")
            plan = re.findall(r"^1\.\.(\d+)$", out, re.M)
            outcomes = re.findall(r"^(not ok|ok)\s+(\d+)(.*)$", out, re.M)
            passed = [item for item in outcomes if item[0] == "ok" and not re.search(r"#\s*(?:SKIP|TODO)", item[2], re.I)]
            if plan != [str(expected)] or len(outcomes) != expected or len(passed) != expected:
                raise ValueError(f"TAP plan {plan}, passed {len(passed)}/{expected}")
            seen.append(elapsed)
    return {"assertions": expected, "native_passed": expected}, seen


def rego_cases(root):
    import yaml
    base = root / "v1/test/cases/testdata/v1"
    for group in ("aggregates", "arithmetic", "array", "comprehensions", "every", "sets", "object", "functions", "defaultkeyword"):
        records = []
        for fixture in sorted((base / group).glob("*.yaml")):
            for index, case in enumerate(yaml.safe_load(fixture.read_text()).get("cases", [])):
                if "want_result" in case and case.get("modules") and case.get("query") and "want_error" not in case:
                    if len(canonical(case)) < 9000:
                        records.append((fixture.relative_to(root).as_posix(), index, case))
        yield from sorted(records, key=lambda item: sha(canonical(item).encode()))[:4]


def rego(root, case, lookup):
    expected = case["want_result"]
    def standard(value):
        return sorted(value, key=canonical) if case.get("sort_bindings") else value

    attempts = []
    for _ in range(2):
        with tempfile.TemporaryDirectory(prefix="native-rego-case-") as directory:
            work = Path(directory)
            args = [lookup("open-policy-agent", "opa"), "eval", "--format", "json"]
            for index, source in enumerate(case["modules"]):
                name = f"policy-{index}.rego"
                (work / name).write_text(source)
                args.extend(["--data", "/work/" + name])
            if "data" in case:
                (work / "data.json").write_text(canonical(case["data"]))
                args.extend(["--data", "/work/data.json"])
            if "input" in case:
                (work / "input.json").write_text(canonical(case["input"]))
                args.extend(["--input", "/work/input.json"])
            raw, elapsed = sandbox(work, root, [*args, case["query"]])
            actual = [row.get("bindings", {}) for row in json.loads(raw).get("result", [])]
            if canonical(standard(actual)) != canonical(standard(expected)):
                raise ValueError("Native Rego disagrees with upstream expected bindings")
            attempts.append(elapsed)
    return standard(expected), attempts


def minizinc_candidates(root):
    import yaml
    class TestLoader(yaml.SafeLoader):
        pass
    for tag in ("!Test", "!Result", "!Solution"):
        TestLoader.add_constructor(tag, lambda loader, node: loader.construct_mapping(node, deep=True))
    for group in ("general", "globals", "search", "optional", "regression"):
        picked = []
        for file in sorted((root / "tests/spec/unit" / group).glob("*.mzn")):
            text = file.read_text()
            meta = re.match(r"/\*\*\*\n(.*?)\n\*\*\*/", text, re.S)
            if not meta or len(text) > 9000:
                continue
            try:
                spec = yaml.load(meta[1], Loader=TestLoader)
                solution = spec.get("expected", {}).get("solution")
                if isinstance(solution, dict) and solution and not any(k in spec for k in ("extra_files", "args")):
                    canonical(solution)
                    picked.append((file.relative_to(root).as_posix(), solution))
            except (yaml.YAMLError, ValueError, TypeError, AttributeError):
                continue
        yield from sorted(picked, key=lambda item: sha(item[0].encode()))[:5]


def minizinc(root, path, expected, lookup):
    attempts = []
    for _ in range(2):
        with tempfile.TemporaryDirectory(prefix="native-minizinc-case-") as directory:
            output, elapsed = sandbox(Path(directory), root, [lookup("minizinc", "minizinc"), "--solver", "gecode",
                "--json-stream", "--output-mode", "json", "/source/" + path], cwd=str(Path("/source/" + path).parent))
            events = [json.loads(line) for line in output.splitlines() if line.strip()]
            actual = [event["output"]["json"] for event in events if event["type"] == "solution"]
            if not actual or any(key not in actual[-1] or canonical(value) != canonical(actual[-1][key])
                                 for key, value in expected.items()):
                raise ValueError("Gecode solution differs from upstream expected fields")
            attempts.append(elapsed)
    return expected, attempts


def nu_cases(root):
    suite = root / "crates/nu-command/tests/commands"
    for group in ("conversions", "strings", "math", "dataframe", "stor", "format"):
        retained = []
        for path in (suite / group).rglob("*.rs"):
            source = path.read_text()
            string = r'"(?:[^"\\]|\\.)*"'
            value = rf'(?:{string}|-?[0-9]+|true|false)'
            pattern = rf'let\s+(\w+)\s*=\s*({string});\s*test\(\)\s*\.run\(\1\)\s*\.expect_value_eq\(({value})\)'
            for match in re.finditer(pattern, source):
                try:
                    command, expected = json.loads(match[2]), json.loads(match[3])
                except ValueError:
                    continue
                if "|" in command and not command.lstrip().startswith("^") and len(command) < 4000:
                    retained.append((path.relative_to(root).as_posix(), source.count("\n", 0, match.start()) + 1,
                                     command, expected))
        yield from sorted(retained, key=lambda item: sha(canonical(item).encode()))[:5]


def nu(root, command, expected, lookup):
    attempts = []
    for _ in range(2):
        with tempfile.TemporaryDirectory(prefix="native-nu-pipeline-") as directory:
            observed = "do { " + command + " } | to json --raw"
            output, elapsed = sandbox(Path(directory), root,
                [lookup("nushell", "nu"), "--no-config-file", "-c", observed])
            if canonical(json.loads(output)) != canonical(expected):
                raise ValueError("Native scalar differs from original Rust-harness assertion")
            attempts.append(elapsed)
    return expected, attempts


def jobs(guest, root):
    if guest in {"Jsonnet", "Dhall", "Nickel"}:
        for source, expected in paired(root, guest):
            yield source, None, expected, check_pair, (guest, root, (source, expected))
    elif guest == "WebAssembly":
        for name in ("fac", "loop", "local_get", "factorial", "int_exprs", "br_if", "switch", "store"):
            source = f"test/core/{name}.wast"
            if (root / source).is_file():
                yield source, None, "WAST embedded assertions", wasm, (root, source)
    elif guest == "Raku":
        for name in ("bit", "composition", "eqv", "defined-or", "minmax", "junction",
                     "short-circuit", "infix-S", "assignment", "hyper", "reduce"):
            source = f"S03-operators/{name}.t"
            if (root / source).is_file():
                yield source, None, "TAP plan and assertions", raku, (root, source)
    elif guest == "Rego":
        for source, index, case in rego_cases(root):
            yield source, index, "want_result", rego, (root, case)
    elif guest == "MiniZinc":
        for source, expected in minizinc_candidates(root):
            yield source, None, "source !Solution", minizinc, (root, source, expected)
    elif guest == "Nu":
        for source, line, command, expected in nu_cases(root):
            yield source, line, "Rust harness typed scalar assertion", nu, (root, command, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/polyglot-bulk/guest-suites")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/polyglot-bulk/cache/guest-suites")
    parser.add_argument("--toolchains", type=Path, default=ROOT / "runs/polyglot-bulk/toolchains")
    parser.add_argument("--guest", action="append", choices=PROJECTS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)

    def lookup(package, executable):
        return tool_path(resolve_package(args.toolchains, package), executable)

    reports = []
    rows = []
    selected = args.guest or list(PROJECTS)
    tasks = []
    metadata = {}
    runtime_key = hash_file(Path(__file__))
    for guest in selected:
        try:
            root = acquire(args.cache, guest)
            repo, pin, archive, notice, license_ = PROJECTS[guest]
            raw = (root / notice).read_bytes()
            (args.out / (guest + "-LICENSE.txt")).write_bytes(raw)
            metadata[guest] = {"repo": f"https://github.com/{repo}", "revision": pin, "archive_sha256": archive,
                               "license": license_, "notice_sha256": sha(raw)}
            tasks.extend((guest, root, entry) for entry in jobs(guest, root))
        except Exception as error:
            reports.append({"guest": guest, "source": None, "passed": False, "error": str(error)})

    def execute(work):
        guest, root, (source, index, expected, runner, options) = work
        record = {"guest": guest, "source": source, "source_sha256": hash_file(root / source), "line_or_case": index,
                  "expected_fixture": expected}
        try:
            tools = {}
            def measured(package, command):
                tool = lookup(package, command)
                tools[str(tool)] = hash_file(tool)
                return tool
            value, native_times = runner(*options, measured)
            record.update(passed=True, exact_observation_sha256=sha(canonical(value).encode()),
                          native_wall_s=native_times, tools=tools)
            return record, value
        except Exception as error:
            record.update(passed=False, error=str(error))
            return record, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        for record, value in pool.map(execute, tasks):
            reports.append(record)
            if record["passed"]:
                guest = record["guest"]
                provenance = metadata[guest]
                rows.append(record | {"upstream": provenance, "exact_observation": value})
                print(guest, record["source"], record["line_or_case"], "verified", flush=True)
    jsonl(args.out / "programs.jsonl", rows)
    manifest = {"upstream": metadata, "attempted": len(reports), "verified": len(rows),
                "source_files": len({(row["guest"], row["source"]) for row in rows}),
                "distinct_observations": len({row["exact_observation_sha256"] for row in rows}),
                "guest_counts": Counter(row["guest"] for row in rows),
                "unverified_guests": sorted(set(selected) - {row["guest"] for row in rows}), "cases": reports,
                "runner_sha256": runtime_key}
    write(args.out / "report.json", manifest)
    print(canonical({key: value for key, value in manifest.items() if key not in {"cases", "upstream"}}))
    if not rows:
        sys.exit(1)


if __name__ == "__main__":
    main()
