"""Run exact cross-language upstream workload fixtures in four-CPU native worlds."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
import re
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "expansion"))
from run import invoke, mounts_for, write

PIN = "eb6af6b549121c3fa39f570624f156548fe2a139"
ARCHIVE = "3bf0ef91fd1b34ab5084e2fb533da71018c8d169e1f91d42b8bb5a6ded6f0f20"
REPO = "https://github.com/rtoal/ple"
NIX = "478c8314389ef60a6286b825d8ab363ab62f73bd"
CPU = ",".join(str(cpu) for cpu in sorted(os.sched_getaffinity(0))[:4])


@dataclass(frozen=True)
class Case:
    guest: str
    file: str
    package: str
    output: str
    command: tuple[str, ...]
    build: tuple[str, ...] = ()
    stdin: str | None = None


CASES = (
    Case("ALGOL 68", "algol68/clockhands.a68", "algol68g", "clockhands_expected", ("a68g", "$file")),
    Case("Fish", "fish/clockhands.fish", "fish", "clockhands_expected", ("fish", "--no-config", "$file")),
    Case("Janet", "janet/clockhands.janet", "janet", "clockhands_expected", ("janet", "$file")),
    Case("Zsh", "zsh/clockhands.zsh", "zsh", "clockhands_expected", ("zsh", "-f", "$file")),
    Case("Ada", "ada/antiparallel_clock_hands.adb", "gnat", "clockhands_expected",
         ("/work/program",), ("gnatmake", "-q", "$file", "-o", "/work/program")),
    Case("COBOL", "cobol/ClockHands.cob", "gnucobol", "clockhands_expected",
         ("/work/program",), ("cobc", "-x", "$file", "-o", "/work/program")),
    Case("Pascal", "pascal/clockhands.pas", "fpc", "clockhands_expected",
         ("/work/program",), ("fpc", "-o/work/program", "$file")),
    Case("Standard ML", "sml/clockhands.sml", "mlton", "clockhands_expected",
         ("/work/program",), ("mlton", "-output", "/work/program", "$file")),
    Case("Neko", "neko/clockhands.neko", "haxe", "clockhands_expected",
         ("neko", "clockhands.n"), ("nekoc", "$file")),
    Case("Haxe", "haxe/ClockHands.hx", "haxe", "clockhands_expected", ("haxe", "--run", "ClockHands")),
    Case("Haxe", "haxe/Anagrams.hx", "haxe", "rats_heap_expected", ("haxe", "--run", "Anagrams", "rats")),
    Case("Haxe", "haxe/TopTenScorers.hx", "haxe", "wnba_expected", ("haxe", "--run", "TopTenScorers"), stdin="wnba_input"),
    Case("Haxe", "haxe/WordCount.hx", "haxe", "wordcount_ascii_expected", ("haxe", "--run", "WordCount"),
         stdin="wordcount_ascii_input"),
    Case("Haxe", "haxe/WordCount.hx", "haxe", "wordcount_expected", ("haxe", "--run", "WordCount"),
         stdin="wordcount_input"),
    Case("Clojure", "clojure/clockhands.clj", "clojure", "clockhands_expected",
         ("java", "-cp", "$clojure_jar", "clojure.main", "$file")),
    Case("Clojure", "clojure/anagrams.clj", "clojure", "rats_heap_expected",
         ("java", "-cp", "$clojure_jar", "clojure.main", "$file", "rats")),
    Case("Clojure", "clojure/permutations.clj", "clojure", "carrots_expected",
         ("java", "-cp", "$clojure_jar", "clojure.main", "$file", "I", "like", "carrots")),
    Case("Clojure", "clojure/top_ten_scorers.clj", "clojure", "wnba_expected",
         ("java", "-cp", "$clojure_jar", "clojure.main", "$file"), stdin="wnba_input"),
    Case("Clojure", "clojure/word_count.clj", "clojure", "wordcount_ascii_expected",
         ("java", "-cp", "$clojure_jar", "clojure.main", "$file"), stdin="wordcount_ascii_input"),
    Case("Clojure", "clojure/word_count_slurp.clj", "clojure", "wordcount_ascii_expected",
         ("java", "-cp", "$clojure_jar", "clojure.main", "$file"), stdin="wordcount_ascii_input"),
    Case("Kotlin", "kotlin/permutations.kts", "kotlin", "carrots_expected",
         ("kotlin", "$file", "I", "like", "carrots")),
    Case("Kotlin", "kotlin/top_ten_scorers.kts", "kotlin", "wnba_expected",
         ("kotlin", "$file"), stdin="wnba_input"),
    Case("Julia", "julia/clockhands.jl", "julia-bin", "clockhands_expected", ("julia", "--startup-file=no", "$file")),
    Case("Julia", "julia/anagrams.jl", "julia-bin", "rats_heap_expected", ("julia", "--startup-file=no", "$file", "rats")),
    Case("Julia", "julia/wordcount.jl", "julia-bin", "wordcount_ascii_expected", ("julia", "--startup-file=no", "$file"),
         stdin="wordcount_ascii_input"),
    Case("Julia", "julia/top_ten_scorers.jl", "julia-bin", "wnba_expected", ("julia", "--startup-file=no", "$file"),
         stdin="wnba_input"),
    Case("CoffeeScript", "coffeescript/anagrams.coffee", "coffeescript", "rats_heap_expected",
         ("coffee", "$file", "rats")),
    Case("CoffeeScript", "coffeescript/wordcount.coffee", "coffeescript", "wordcount_expected",
         ("coffee", "$file"), stdin="wordcount_input"),
    Case("D", "d/clockhands.d", "ldc", "clockhands_expected",
         ("/work/program",), ("ldc2", "$file", "-of=/work/program")),
    Case("V", "v/clockhands.v", "vlang", "clockhands_expected",
         ("/work/program",), ("v", "-o", "/work/program", "$file")),
    Case("Vala", "vala/clockhands.vala", "vala", "clockhands_expected",
         ("/work/program",), ("valac", "-o", "/work/program", "$file")),
    Case("Crystal", "crystal/clockhands.cr", "crystal", "clockhands_expected",
         ("/work/program",), ("crystal", "build", "$file", "-o", "/work/program")),
    Case("PowerShell", "powershell/clockhands.ps1", "powershell", "clockhands_expected",
         ("pwsh", "-NoProfile", "-NonInteractive", "-File", "$file")),
    Case("Io", "io/clockhands.io", "io", "clockhands_expected", ("io", "$file")),
    Case("Uiua", "uiua/clockhands.ua", "uiua", "clockhands_expected", ("uiua", "run", "$file")),
    Case("Factor", "factor/clockhands.factor", "factor", "clockhands_expected", ("factor", "$file")),
    Case("LOLCODE", "lolcode/clockhands.lol", "lolcode", "clockhands_expected", ("lolcode-lci", "$file")),
    Case("Squirrel", "squirrel/clockhands.nut", "squirrel", "clockhands_expected", ("sq", "$file")),
    Case("Scala", "scala/clockhands.scala", "scala", "clockhands_expected", ("scala", "$file")),
    Case("Swift", "swift/top_ten_scorers.swift", "swift", "wnba_expected", ("swift", "$file"), stdin="wnba_input"),
)


def hash_bytes(contents):
    return sha256(contents).hexdigest()


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def acquire(cache):
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / "ple.tar.gz"
    if not file.exists():
        url = f"https://codeload.github.com/rtoal/ple/tar.gz/{PIN}"
        with urlopen(url, timeout=60) as response:
            data = response.read(16 * 1024 * 1024 + 1)
        if hash_bytes(data) != ARCHIVE:
            raise ValueError("Pinned PLE archive SHA-256 mismatch")
        file.write_bytes(data)
    if hash_file(file) != ARCHIVE:
        raise ValueError("Cached PLE archive SHA-256 mismatch")
    repo = cache / f"ple-{PIN}"
    if not repo.is_dir():
        with tempfile.TemporaryDirectory(dir=cache) as sub, tarfile.open(file) as raw:
            raw.extractall(sub, filter="data")
            (Path(sub) / repo.name).replace(repo)
    return repo


def resolve_package(logs, package):
    log = logs / (package + ".log")
    if not log.is_file():
        return []
    return [Path(line) for line in log.read_text().splitlines() if line.startswith("/nix/store/")
            and Path(line).is_dir()]


def tool_path(package_roots, name):
    choices = [root / "bin" / name for root in package_roots]
    if name in {"neko", "nekoc"}:
        choices.extend(Path("/nix/store").glob("*-neko-*/bin/" + name))
    tool = next((path for path in choices if path.is_file()), None)
    if tool is None:
        resolved = shutil.which(name)
        if resolved:
            tool = Path(resolved)
    if tool is None:
        raise FileNotFoundError(f"Native tool unavailable: {name}")
    tool = tool.resolve()
    if not any(tool.is_relative_to(Path(base)) for base in ("/usr", "/nix/store")):
        raise ValueError(f"Native tool is outside the allowed mounts: {tool}")
    return tool


def command(tokens, case, roots):
    if not tokens:
        return ()
    executable, *args = tokens
    if "$clojure_jar" in args:
        jars = sorted(path for root in roots for path in (root / "libexec").glob("clojure-tools-*.jar"))
        if not jars:
            raise FileNotFoundError("Pinned Clojure tool jar unavailable")
        args = [str(jars[0]) if token == "$clojure_jar" else token for token in args]
    args = [Path(case.file).name if token == "$file" else token for token in args]
    return (executable if executable.startswith("/work/") else str(tool_path(roots, executable)), *args)


def evaluate(case, repo, logs, receipts, version, bare=False):
    ident = case.file + (":" + case.stdin if case.stdin else "")
    details = {"id": ident, "guest": case.guest, "path": case.file, "stdin": case.stdin, "expected": case.output}
    try:
        roots = resolve_package(logs, case.package)
        if not roots and case.package in {"haxe", "clojure"}:
            raise FileNotFoundError(f"Pinned Nix closure unavailable: {case.package}")
        launch = command(case.command, case, roots)
        compile_cmd = command(case.build, case, roots)
        source = (repo / case.file).read_bytes()
        expected = (repo / "test" / case.output).read_bytes()
        stdin = (repo / "test" / case.stdin).read_bytes() if case.stdin else b""
        details.update(source_sha256=hash_bytes(source), expected_sha256=hash_bytes(expected),
                       stdin_sha256=hash_bytes(stdin), tools={
                           cmd[0]: hash_file(Path(cmd[0])) for cmd in (launch, compile_cmd)
                           if cmd and not cmd[0].startswith("/work/")})
        key = hash_bytes(json.dumps([details, version, bare], sort_keys=True).encode())
        receipt = receipts / (key + ".json")
        if receipt.is_file():
            return json.loads(receipt.read_text())
        observations = []
        relative = Path(case.file)
        for _ in range(2):
            with tempfile.TemporaryDirectory(prefix="native-ple-bulk-") as directory:
                temp = Path(directory)
                if bare:
                    (temp / relative.parent).mkdir()
                    (temp / relative).write_bytes(source)
                    mounts = mounts_for(temp, {})
                else:
                    shutil.copytree(repo / relative.parent, temp / relative.parent, symlinks=True)
                    mounts = mounts_for(temp, {}) + ["--ro-bind", str(repo / "test"), "/work/test"]
                java_conf = Path("/etc/java-25-openjdk")
                if case.guest in {"Clojure", "Kotlin", "Scala"} and java_conf.is_dir():
                    mounts += ["--ro-bind", str(java_conf), str(java_conf)]
                env = {"HOME": "/tmp", "JULIA_DEPOT_PATH": "/tmp/julia", "JAVA_TOOL_OPTIONS":
                       "-XX:ActiveProcessorCount=4 -Xmx512m -Xms32m -XX:+UseSerialGC"}
                runtime_libs = {"COBOL": "*-gnucobol-3.2-lib/lib/libcob.so.4",
                                "Crystal": "*-boehm-gc-8.2.12/lib/libgc.so.1"}
                if case.guest in runtime_libs:
                    libraries = sorted(Path("/nix/store").glob(runtime_libs[case.guest]))
                    if libraries:
                        env["LD_LIBRARY_PATH"] = str(libraries[0].parent)
                if case.guest == "Vala":
                    glib = sorted(Path("/nix/store").glob("*-glib-*-dev/lib/pkgconfig/glib-2.0.pc"))
                    if glib:
                        env["PKG_CONFIG_PATH"] = ":".join(str(path.parent) for path in glib)
                if case.guest == "PowerShell":
                    env["DOTNET_SYSTEM_GLOBALIZATION_INVARIANT"] = "1"
                base = ["/usr/bin/taskset", "-c", CPU]
                if compile_cmd:
                    status, stdout, stderr, _ = invoke(mounts, [*base, *compile_cmd], cwd="/work/" + str(relative.parent),
                                                       env=env, seconds=38, memory_mb=6144)
                    if status:
                        raise ValueError(f"compile exit {status}: {(stderr or stdout).decode(errors='replace')[-450:]}")
                status, out, err, duration = invoke(
                    mounts, [*base, *launch], cwd="/work/" + str(relative.parent), stdin=stdin,
                    env=env, seconds=50, memory_mb=6144)
                visible_stderr = b"\n".join(line for line in err.splitlines() if not line.startswith(
                    (b"NOTE: Picked up JAVA_TOOL_OPTIONS", b"Picked up JAVA_TOOL_OPTIONS")))
                uiua_deprecation = case.guest == "Uiua" and re.fullmatch(
                    r"Warning: \. duplicate is deprecated[^\n]*\n  at clockhands\.ua:2:14"
                    r"\n2 \| [^\n]+\n[ +─]+", visible_stderr.decode(errors="replace")) is not None
                qualified = status == 0 and out == expected and (not visible_stderr or uiua_deprecation)
                observations.append({"exit": status, "stdout_sha256": hash_bytes(out), "stderr_sha256": hash_bytes(visible_stderr),
                                     "wall_seconds": round(duration, 3), "matched": qualified,
                                     "diagnostic": visible_stderr.decode(errors="replace") if uiua_deprecation else None})
                if not qualified:
                    details["failure_excerpt"] = (visible_stderr or out).decode(errors="replace")[-350:]
        result = details | {"passed": all(item["matched"] for item in observations), "runs": observations}
        if result["passed"]:
            result["input_output"] = {"exact_stdout": expected.decode(), "stdin": stdin.decode(),
                                      "program": source.decode(), "invocation": launch, "build": compile_cmd}
        write(receipt, result)
        return result
    except Exception as error:
        return details | {"passed": False, "error": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/polyglot-bulk/ple")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/polyglot-bulk/cache")
    parser.add_argument("--toolchains", type=Path, default=ROOT / "runs/polyglot-bulk/toolchains")
    parser.add_argument("--guest", action="append")
    parser.add_argument("--bare", action="store_true", help="Expose only the verified original source file")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    repo = acquire(args.cache)
    notice = (repo / "LICENSE").read_bytes()
    (args.out / "PLE-LICENSE.txt").write_bytes(notice)
    runtime_key = hash_file(Path(__file__))
    cases = [case for case in CASES if not args.guest or case.guest in args.guest]
    output = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(evaluate, case, repo, args.toolchains, args.out / "native-cache", runtime_key, args.bare):
                   case for case in cases}
        for future in as_completed(futures):
            result = future.result()
            output.append(result)
            print(result["id"], "qualified" if result["passed"] else result.get("error", "output mismatch"), flush=True)
    output.sort(key=lambda result: result["id"])
    passed = [item for item in output if item["passed"]]
    report = {"repository": REPO, "revision": PIN, "license": "MIT", "license_sha256": hash_bytes(notice),
              "archive_sha256": ARCHIVE, "nixpkgs_revision": NIX, "attempted": len(output),
              "verified": len(passed), "guests": sorted({row["guest"] for row in passed}),
              "distinct_files": len({row["path"] for row in passed}),
              "bare_source_only": args.bare, "distinct_observations": len({row["expected_sha256"] for row in passed}),
              "excluded_by_profile": {"GP visual": "PLE supplies a visual project archive requiring its original GUI."},
              "per_guest": Counter(row["guest"] for row in passed), "cases": output}
    target = args.out / "programs.jsonl"
    with target.open("w") as stream:
        for record in passed:
            stream.write(json.dumps({key: record[key] for key in ("id", "guest", "path", "input_output")}
                                    | {"oss_repo": REPO, "oss_commit": PIN, "oss_license": "MIT"},
                                    ensure_ascii=False) + "\n")
    if args.bare:
        with (args.out / "train.jsonl").open("w") as stream:
            for record in passed:
                item = record["input_output"]
                invocation = list(item["invocation"])
                invocation[0] = Path(invocation[0]).name
                invocation = [Path(arg).name if arg.startswith("/nix/store/") else arg for arg in invocation]
                request = ("Execute the single source file in the stated native guest with the supplied standard input. "
                           "Return exact stdout as a JSON string including all line breaks.\n\n" +
                           json.dumps({"language": record["guest"], "source": item["program"], "stdin": item["stdin"],
                                       "command": invocation}, ensure_ascii=False))
                expected = json.dumps(item["exact_stdout"], ensure_ascii=False)
                row = {"id": "ple:" + record["id"], "language": record["guest"], "source": record["path"],
                       "oss_repo": REPO, "oss_commit": PIN, "oss_license": "MIT", "split": "train",
                       "task_mode": "neural_interpreter_apply",
                       "verifier": {"kind": "neural_interpreter_apply", "expected_json": expected},
                       "messages": [{"role": "user", "content": request},
                                    {"role": "assistant", "content": expected, "train": True}]}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    for record in output:
        record.pop("input_output", None)
    write(args.out / "report.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
