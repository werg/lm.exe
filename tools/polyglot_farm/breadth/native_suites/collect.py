"""Reobserve upstream guest suites with authors' output and error contracts."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / "tools/polyglot_farm/expansion"), str(ROOT / "tools/operator_portfolio")]
from run import digest, invoke, mounts_for, write
from ledger import require_train_language
from tinker_multimodal.transform_cli import native_process_limit

PINS = json.loads((HERE / "sources.json").read_text())
NAMES = {"wren": "Wren", "wren-cli": "Wren", "craftinginterpreters": "Lox",
         "starlark-go": "Starlark", "luau": "Luau"}
BUILD = {
    "wren": [["make", "-C", "projects/make", "-j4", "wren_test"]],
    "wren-cli": [["make", "-C", "projects/make", "-j4"]],
    "craftinginterpreters": [["make", "-j4", "clox"], ["make", "-j4", "jlox"]],
    "starlark-go": [["go", "test", "./starlark", "-run", "^TestExecFile$"],
                    ["go", "build", "-trimpath", "-o", "native_farm", "native_farm.go"]],
    "luau": [["cmake", "-S", ".", "-B", "build-farm", "-DCMAKE_BUILD_TYPE=Release",
              "-DLUAU_BUILD_TESTS=OFF", "-DLUAU_BUILD_WEB=OFF"],
             ["cmake", "--build", "build-farm", "--target", "Luau.Repl.CLI", "-j8"]],
}
BINARIES = {
    "wren": "bin/wren_test", "wren-cli": "bin/wren_cli", "craftinginterpreters": "clox",
    "starlark-go": "native_farm", "luau": "build-farm/luau",
}
RISK = re.compile(r"security|exploit|sandbox|fuzz|vuln|regression/crash", re.I)


def wire(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def dump(path, values):
    raw = "".join(wire(row) + "\n" for row in values).encode()
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(raw)
    temporary.replace(path)
    return digest(raw)


def prepare(key, cache):
    repo, revision, sha256, _, _ = PINS[key]
    archive = cache / f"{key}.tar.gz"
    if not archive.exists():
        with urlopen(f"https://codeload.github.com/{repo}/tar.gz/{revision}", timeout=60) as response:
            raw = response.read(64 * 1024 * 1024 + 1)
        if digest(raw) != sha256:
            raise ValueError(f"{repo}: acquired archive does not match pin")
        archive.write_bytes(raw)
    if digest(archive.read_bytes()) != sha256:
        raise ValueError(f"{repo}: cached archive does not match pin")
    # Keep unmodified source extraction separate from the compiler work tree.
    pristine, build = cache / f"{key}-{revision}-source", cache / f"{key}-{revision}-build"
    if not pristine.exists():
        with tempfile.TemporaryDirectory(dir=cache) as temporary, tarfile.open(archive) as source:
            source.extractall(temporary, filter="data")
            (Path(temporary) / f"{key}-{revision}").replace(pristine)
    if not build.exists():
        shutil.copytree(pristine, build, symlinks=True)
    if key == "starlark-go":
        bridge = HERE / "starlark.go"
        if not (build / "native_farm.go").is_file() or bridge.read_bytes() != (build / "native_farm.go").read_bytes():
            shutil.copyfile(bridge, build / "native_farm.go")
            (build / BINARIES[key]).unlink(missing_ok=True)
    binary = build / BINARIES[key]
    if not binary.is_file() or (key == "craftinginterpreters" and
                                not (build / "build/java/com/craftinginterpreters/lox/Lox.class").is_file()):
        for command in BUILD[key]:
            subprocess.run(command, cwd=build, check=True, timeout=600, capture_output=True)
    return pristine, build, binary


@dataclass(frozen=True)
class Case:
    key: str
    path: str
    source: str
    guest: str
    oracle: dict
    line: int = 1
    stdin: str = ""
    files: dict = field(default_factory=dict)

    @property
    def identity(self):
        return f"native-suite/{self.key}/{self.path}:{self.line}"


def strip_tags(program):
    # Preserve line numbers and trailing newlines, and remove only harness annotations.
    return re.sub(r"[ \t]*(?:// (?:expect\b|\[(?:line|java line|c line)\b)[^\n]*|### [^\n]*)", "", program)


def textual_cases(key, root):
    for path in sorted((root / "test").rglob("*.lox" if key == "craftinginterpreters" else "*.wren")):
        relative = path.relative_to(root).as_posix()
        if RISK.search(relative) or "/benchmark/" in relative or "/unit/" in relative:
            continue
        if key == "wren-cli" and not relative.startswith("test/io/"):
            continue
        if key == "wren" and not relative.startswith(("test/core/", "test/language/")):
            continue
        program = path.read_bytes().decode("utf-8", errors="replace")
        if "\ufffd" in program or len(program.encode()) > 12000 or re.search(r"// (skip|nontest):?", program):
            continue
        # The core collector uses self-contained cases. CLI fixture files are
        # declared by their unchanged authored references.
        if key == "wren" and re.search(r'^\s*import\s+"(?!random"|meta")', program, re.M):
            continue
        world = {}
        if key == "wren-cli":
            for data in sorted((root / "test/io").rglob("*.txt")):
                name = data.relative_to(root).as_posix()
                if name in program or (name.startswith("test/io/directory/dir/") and "test/io/directory/dir" in program):
                    world[name] = data.read_bytes().decode()
            if path.stem == "delete_open":
                seed = root / "test/io/file/file.txt"
                world["file.temp"] = seed.read_bytes().decode()
        stdout = re.findall(r"// expect: ?([^\r\n]*)", program)
        runtime = re.findall(r"// expect (handled )?runtime error: ([^\r\n]+)", program)
        compile_error = []
        for number, line in enumerate(program.split("\n"), start=1):
            if key == "craftinginterpreters":
                if match := re.search(r"// (Error.*)", line):
                    compile_error.append(f"[{number}] {match[1].rstrip()}")
                elif match := re.search(r"// \[(?:(java|c) )?line (\d+)\] (Error.*)", line):
                    if match[1] != "java":
                        compile_error.append(f"[{match[2]}] {match[3].rstrip()}")
            elif match := re.search(r"// expect error(?: line (\d+))?", line):
                compile_error.append(int(match[1]) if match[1] else number)
        if runtime and compile_error or len(runtime) > 1:
            continue
        if not any((stdout, runtime, compile_error)):
            continue
        oracle = {"stdout": "".join(line + "\n" for line in stdout), "status": 0}
        if runtime:
            handled, message = runtime[0]
            oracle["status"] = 0 if handled else 70
            if handled:
                continue
            oracle["error"] = message
        if compile_error:
            oracle.update(status=65, compile_errors=compile_error)
        stdin = "\n".join(re.findall(r"// stdin: ([^\r\n]*)", program))
        guest = re.sub(r"[ \t]*// stdin: [^\n]*", "", strip_tags(program))
        guest = re.sub(r"[ \t]*// Error[^\n]*", "", guest) if key == "craftinginterpreters" else guest
        yield Case(key, relative, program, guest, oracle, stdin=stdin, files=world)


def starlark_cases(root):
    for path in sorted((root / "starlark/testdata").glob("*.star")):
        if path.stem in {"bazel", "benchmark", "module", "paths", "proto", "time"}:
            continue
        relative = path.relative_to(root).as_posix()
        line = 1
        for program in path.read_text().split("\n---\n"):
            patterns = re.findall(r'###\s*("(?:[^"\\]|\\.)*")', program)
            tested = bool(re.search(r"\bassert\.\w+\(", program))
            if len(program.encode()) <= 12000 and (len(patterns) == 1 or (tested and not patterns)):
                oracle = {"error_pattern": json.loads(patterns[0])} if patterns else {"assertions": True}
                # Keep the native intent while preventing expectations in
                # fixture annotations from leaking into the prompt.
                yield Case("starlark-go", relative, program, strip_tags(program), oracle, line=line)
            line += program.count("\n") + 2


def luau_cases(root):
    for path in sorted((root / "tests/conformance").glob("*.luau")):
        relative = path.relative_to(root).as_posix()
        if RISK.search(relative) or path.stat().st_size > 12000:
            continue
        program = path.read_text(errors="replace")
        if "\ufffd" in program or not re.search(r"(?m)^return ['\"]OK['\"]\s*$", program) or "assert(" not in program:
            continue
        yield Case("luau", relative, program, program, {"return": "OK"})


def snapshot(root):
    result = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            result[name] = {"kind": "directory", "mode": stat.S_IMODE(mode)}
        elif stat.S_ISREG(mode) and path.stat().st_size <= 8000:
            try:
                result[name] = {"kind": "file", "mode": stat.S_IMODE(mode), "text": path.read_bytes().decode()}
            except UnicodeDecodeError:
                result[name] = {"kind": "file", "mode": stat.S_IMODE(mode), "hex": path.read_bytes().hex()}
        else:
            raise ValueError(f"unqualified effect: {name}")
    return result


def launch(case, build, binary, *, java=False, process_limit=None):
    with tempfile.TemporaryDirectory(prefix="native-suite-") as directory:
        root = Path(directory)
        sources, world = root / "sources", root / "world"
        sources.mkdir()
        world.mkdir()
        target = sources / case.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(case.guest.encode())
        if case.key == "luau":
            # Measure the actual native return from the unmodified module.
            (target.parent / "observer.luau").write_text(f'print(require("./{target.stem}"))\n')
        for path, content in case.files.items():
            dest = world / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content.encode())
            dest.chmod(0o644)
        before = snapshot(world)
        mounts = mounts_for(world, {}) + ["--ro-bind", str(sources), "/sources",
                                          "--ro-bind", str(binary), "/runtime"]
        argv = ["/runtime", "/sources/" + case.path]
        if case.key == "luau":
            argv[1] = "/sources/" + str(Path(case.path).parent / "observer.luau")
        if java:
            jvm = Path(shutil.which("java")).resolve(strict=True)
            mounts += ["--ro-bind", str(build / "build/java"), "/classes"]
            argv = [str(jvm), "-XX:+UseSerialGC", "-Xmx64m", "-cp", "/classes",
                    "com.craftinginterpreters.lox.Lox", argv[1]]
        argv = ["/bin/sh", "-c", 'umask 022; exec "$@"', "set-umask", *argv]
        rc, stdout, stderr, _ = invoke(mounts, argv, cwd="/work", stdin=case.stdin.encode(),
                                     env={"HOME": "/tmp", "TZ": "UTC", "LC_ALL": "C.utf8"},
                                     seconds=5, memory_mb=8192 if case.key == "starlark-go" or java else 1024,
                                     process_limit=process_limit)
        if len(stdout) + len(stderr) > 32000:
            raise ValueError("unqualified observation size")
        after = snapshot(world)
        delta = {name: after.get(name) for name in sorted(before.keys() | after.keys())
                 if before.get(name) != after.get(name)}
        return {"status": rc, "stdout": stdout.decode(), "world_delta": delta}, stderr.decode()


def verify(case, result, stderr):
    spec = case.oracle
    if case.key == "starlark-go":
        if result["status"] or stderr:
            raise ValueError(f"observer failed: {stderr[-250:]}")
        native = json.loads(result["stdout"])
        if native.get("assertion_errors"):
            raise ValueError(f"upstream assertion failed: {native['assertion_errors'][0]}")
        error = native.get("error")
        if "error_pattern" in spec:
            if not error or not re.search(spec["error_pattern"], error):
                raise ValueError(f"authored native error differed: {error}")
            return {"status": "runtime_error", "error": error, "stdout": native["stdout"],
                    "globals": native["globals"], "world_delta": result["world_delta"]}
        if error or not (native["globals"] or native["stdout"]):
            raise ValueError(f"no observable successful program: {error}")
        return {"status": "completed", "stdout": native["stdout"], "globals": native["globals"],
                "world_delta": result["world_delta"]}
    if case.key == "luau":
        stdout, separator, last = result["stdout"].removesuffix("\n").rpartition("\n")
        if not separator:
            stdout = ""
        if stderr or result["status"] or last != spec["return"]:
            raise ValueError(f"Luau authored return differed: {stderr[-200:]} {last!r}")
        return {**result, "stdout": stdout + separator, "return": last}
    if result["status"] != spec["status"] or result["stdout"] != spec["stdout"]:
        raise ValueError(f"upstream status or output differed: {result['status']} {result['stdout'][:160]!r} {stderr[:180]}")
    if spec["status"] == 65:
        if case.key == "craftinginterpreters":
            errors = set(f"[{line}] {message}" for line, message in re.findall(
                r"(?m)^\[.*line (\d+)\] (Error.+)$", stderr))
        else:
            errors = {int(line) for line in re.findall(r"(?m)^\[.* line (\d+)\] Error", stderr)}
        if errors != set(spec["compile_errors"]):
            raise ValueError("authored compile diagnostics differed: " + stderr[:200])
    if spec["status"] == 70 and spec["error"] not in stderr.splitlines():
        raise ValueError(f"authored runtime error differed: {stderr[:200]}")
    if spec["status"] == 0 and stderr:
        raise ValueError(f"unexpected stderr: {stderr[:200]}")
    return result


def collect(case, build, binary, checkpoints, fingerprint, process_limit):
    entry = {
        "id": case.identity, "case": case, "source_sha256": digest(case.source.encode()),
        "executed_sha256": digest(case.guest.encode()),
    }
    receipt_file = checkpoints / (digest(wire([fingerprint, asdict(case)]).encode()) + ".json")
    if receipt_file.is_file():
        return {**entry, **json.loads(receipt_file.read_text())}
    try:
        first, diagnostic = launch(case, build, binary, process_limit=process_limit)
        observation = verify(case, first, diagnostic)
        second, repeat_diagnostic = launch(case, build, binary, process_limit=process_limit)
        if (observation, diagnostic) != (verify(case, second, repeat_diagnostic), repeat_diagnostic):
            raise ValueError("unreproducible fresh-world observation")
        corroborated = False
        if case.key == "craftinginterpreters" and not first["status"]:
            java, java_diagnostic = launch(case, build, binary, java=True, process_limit=process_limit)
            corroborated = verify(case, java, java_diagnostic) == observation
            if not corroborated:
                raise ValueError("independent Java Lox disagreed with C Lox")
        wire(observation)
        receipt = {"observation": observation, "authored_oracle": case.oracle,
                   "diagnostic_sha256": digest(diagnostic.encode()), "java_crosscheck": corroborated}
        write(receipt_file, receipt)
        return {**entry, **receipt}
    except (OSError, RuntimeError, ValueError, TimeoutError) as error:
        return {**entry, "omission": str(error)[:350]}


def instructions(case):
    contract = {
        "craftinginterpreters": "Interpret the Lox program.",
        "wren": "Interpret the Wren program.",
        "wren-cli": "Interpret the Wren CLI program with the given stdin and initial files.",
        "starlark-go": ("Execute Starlark under the fixture dialect. The assert.star module "
                        "provides assertions and freeze. Report public globals encodable as JSON, along with stdout."),
        "luau": "Interpret the Luau module, reporting its return value and stdout.",
    }[case.key]
    if case.key == "starlark-go":
        shape = "status (completed or runtime_error), stdout, globals, world_delta, and error on failure"
    elif case.key == "luau":
        shape = "status (integer exit code), stdout, return, and world_delta"
    else:
        shape = "status (integer exit code), stdout, and world_delta"
    return (contract + " Return one JSON object with " + shape + ". Preserve stdout byte for byte. "
            "world_delta maps changed relative paths to their final state or null for deletions. "
            "Use kind, integer mode, and text or hex for files, and kind and integer mode for directories. "
            "Omit unchanged paths.")


def task(entry):
    case = entry["case"]
    return wire({"program": case.guest, "stdin": case.stdin, "initial_files": case.files})


def row_for(entry, *, context="", split="train", condition="direct"):
    case, answer = entry["case"], entry["observation"]
    repo, commit, _, license_id, _ = PINS[case.key]
    row = {
        "id": f"{case.identity}/{condition}", "split": split, "task": "native-language-apply",
        "track": "native_guest_suites", "task_mode": "neural_interpreter_apply", "passed": True,
        "language": NAMES[case.key], "family": f"{case.key}/{Path(case.path).parent.name}",
        "complexity": "short" if len(case.guest) < 800 else "long",
        "oss_repo": "https://github.com/" + repo, "oss_commit": commit, "oss_license": license_id,
        "source_sha256": entry["source_sha256"], "source_path": case.path, "source_line": case.line,
        "native_observation_sha256": digest(wire(answer).encode()), "condition": condition,
        "messages": [
            {"role": "user", "content": instructions(case) + "\n\n" + context + task(entry)},
            {"role": "assistant", "content": wire(answer), "train": split == "train"},
        ],
        "verifier": {"kind": "neural_interpreter_apply", "expected_json": wire(answer)},
    }
    require_train_language(row)
    return row


PUBLIC = {"write_bytes", "create"}
HELD = {"write_bytes_from_offset", "create_block", "write_bytes_after_close", "delete_open"}
RULES = (
    "In Wren CLI, File.create(path) opens a writable file and truncates it if it already exists. "
    "File.create(path) {|file| ... } closes the handle when the block finishes. A retained reference "
    "can still be examined after closure, but attempting to write through it is a runtime error. "
    "A write with an explicit byte offset replaces bytes from that offset, retaining existing bytes "
    "outside the written interval. When the offset is omitted, writeBytes appends. "
    "File.read(path) reads existing file contents. File.delete(path) removes the directory entry. "
    "On the POSIX runner, deleting a file that has an open handle does not invalidate the handle."
)
WRONG_RULES = RULES.replace("replaces bytes from that offset, retaining existing bytes outside the written interval",
                           "inserts bytes at that offset, shifting the existing suffix")


def transfer(entries, out, prepared):
    by_stem = {Path(entry["case"].path).stem: entry for entry in entries
               if entry["case"].key == "wren-cli" and "observation" in entry
               and entry["case"].path.startswith("test/io/file/")}
    if not (PUBLIC | HELD) <= by_stem.keys():
        raise ValueError(f"Wren transfer cases failed: {sorted((PUBLIC | HELD) - by_stem.keys())}")
    support = [
        {"path": by_stem[stem]["case"].path, "source_sha256": by_stem[stem]["source_sha256"],
         "workload": json.loads(task(by_stem[stem])), "native": by_stem[stem]["observation"]}
        for stem in sorted(PUBLIC)
    ]
    def examples_for(items):
        return "Worked native examples.\n" + wire(items) + "\n\nExecute this query.\n"

    examples = examples_for(support)
    contexts = {"direct": "", "examples": examples,
                "rules_examples": "Operational rules.\n" + RULES + "\n\n" + examples}
    dev = [
        row_for(by_stem[stem], context=context, split="dev", condition=condition)
        for stem in sorted(HELD) for condition, context in contexts.items()
    ]
    counterfactual = row_for(by_stem["write_bytes_from_offset"], split="dev",
                             condition="incorrect_offset_rule", context="Operational rules.\n" + WRONG_RULES + "\n\n" + examples)
    dev.append(counterfactual)
    # Derive the counterfactual independently of the prompt text using the
    # actual authored arguments. Keep the native answer as the grader target.
    data = ""
    for chunk, offset in re.findall(r'writeBytes\("([^"]*)", (\d+)\)', by_stem["write_bytes_from_offset"]["case"].guest):
        offset = int(offset)
        data = data[:offset] + chunk + data[offset:]
    correct = by_stem["write_bytes_from_offset"]["observation"]["stdout"]
    if not data or data + "\n" == correct:
        raise ValueError("offset substitution did not change observable bytes")
    root, _, _ = prepared["wren"]
    manual = "doc/site/cli/modules/io/file.markdown"
    os_manual = "doc/site/cli/modules/io/directory.markdown"
    contextual_train = [
        row_for(by_stem[stem], condition="rules_examples",
                context="Operational rules.\n" + RULES + "\n\n" +
                examples_for([item for item in support if Path(item["path"]).stem != stem]))
        for stem in sorted(PUBLIC)
    ]
    artifact = {
        "queries": len(HELD), "rows": len(dev), "sha256": dump(out / "transfer.dev.jsonl", dev),
        "partition": "All Wren CLI file tests are excluded from bulk train except the two public support programs.",
        "rule_sources": [{"path": item, "sha256": digest((root / item).read_bytes())}
                         for item in (manual, os_manual)],
        "rule_source_repo": PINS["wren"][0], "rule_source_commit": PINS["wren"][1],
        "support": sorted(PUBLIC), "query_stems": sorted(HELD),
        "support_workloads": support, "rules": RULES,
        "offset_control": {"native_stdout": correct, "incorrect_rule_stdout": data + "\n",
                           "derivation": "Pure insertion at the authored byte offsets. No native run used the incorrect rule."},
    }
    write(out / "transfer.json", artifact)
    return artifact, contextual_train


def render(rows):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, dispatch_unified_verifier

    model = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    longest = 0
    for row in rows:
        native = row["verifier"]["expected_json"]
        altered = json.loads(native)
        altered["stdout"] += "\0"
        if not dispatch_unified_verifier(row, native)["passed"] or dispatch_unified_verifier(row, wire(altered))["passed"]:
            raise ValueError(f"verifier did not distinguish native and corrupted output: {row['id']}")
        datums, length = build_multimodal_sft_datums(renderer, TrainOnWhat.CUSTOMIZED,
                                                       row, max_ctx=16384, repo_root=ROOT)
        if len(datums) != 1 or not any(weight > 0 for weight in datums[0].loss_fn_inputs["weights"].data):
            raise ValueError(f"missing supervised native answer: {row['id']}")
        longest = max(longest, length)
    return {"model": model, "datums": len(rows), "max_context_tokens": longest}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/polyglot-breadth/native-suites")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only", choices=PINS, nargs="+")
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "cache"
    cache.mkdir(exist_ok=True)
    (args.out / "notices").mkdir(exist_ok=True)
    results, prepared, failures, runtimes = [], {}, {}, {}
    for key in args.only or PINS:
        try:
            root, build, binary = prepared[key] = prepare(key, cache)
            (args.out / "notices" / key).write_bytes((root / PINS[key][-1]).read_bytes())
            if key == "luau":
                shutil.copyfile(root / "lua_LICENSE.txt", args.out / "notices/luau-lua")
            runtimes[key] = {"binary_sha256": digest(binary.read_bytes()), "archive_sha256": PINS[key][2]}
            if key == "craftinginterpreters":
                jvm = Path(shutil.which("java")).resolve(strict=True)
                classes = build / "build/java"
                runtimes[key]["java_sha256"] = digest(jvm.read_bytes())
                runtimes[key]["java_class_hashes"] = {
                    path.relative_to(classes).as_posix(): digest(path.read_bytes())
                    for path in sorted(classes.rglob("*.class"))
                }
            find = {"starlark-go": starlark_cases, "luau": luau_cases}.get(key)
            cases = list(find(root) if find else textual_cases(key, root))
            protocol = [runtimes[key], digest(Path(__file__).read_bytes()),
                        digest(Path(invoke.__code__.co_filename).read_bytes())]
            fingerprint = digest(wire(protocol).encode())
            checkpoints = args.out / "checkpoints" / key
            checkpoints.mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                limit = native_process_limit()
                observed = list(pool.map(lambda case: collect(case, build, binary, checkpoints, fingerprint, limit), cases))
            results.extend(observed)
            print(f"{key}: {sum('observation' in r for r in observed)}/{len(observed)} replayed", flush=True)
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            failures[key] = {"message": str(error)[:400]}
            if getattr(error, "stderr", None):
                failures[key]["stderr_tail"] = error.stderr[-1200:].decode(errors="replace")
            print(key, failures[key], flush=True)

    portable, seen, rows, negatives = [], set(), [], []
    for entry in results:
        case = entry["case"]
        receipt = {key: value for key, value in entry.items() if key != "case"}
        receipt.update(key=case.key, path=case.path, line=case.line, initial_files=case.files,
                       stdin=case.stdin, **({"program": case.guest} if "observation" in entry else {}))
        portable.append(receipt)
        if "observation" not in entry:
            continue
        observed = entry["observation"]
        if observed["status"] in {65, 70, "runtime_error"}:
            negatives.append(receipt)
        if case.key == "wren-cli" and case.path.startswith("test/io/file/") and Path(case.path).stem not in PUBLIC:
            continue
        identity = (NAMES[case.key], entry["executed_sha256"], case.stdin, wire(case.files))
        if identity not in seen:
            seen.add(identity)
            rows.append(row_for(entry))
    receipts = dump(args.out / "native.jsonl", portable)
    controls = dump(args.out / "native-controls.jsonl", negatives)
    panel = None
    if {"wren", "wren-cli"} <= prepared.keys():
        try:
            panel, contextual_train = transfer(results, args.out, prepared)
            rows.extend(contextual_train)
        except (OSError, ValueError) as error:
            failures["transfer"] = {"message": str(error)}
            print("transfer", failures["transfer"], flush=True)
    candidate_train = dump(args.out / "train.jsonl", rows)
    renderer = None if args.skip_render else render(rows)
    report = {
        "guests": sorted({row["language"] for row in rows}),
        "train_rows": len(rows), "rows_per_language": Counter(row["language"] for row in rows),
        "rows_per_project": Counter(row["oss_repo"] for row in rows),
        "unique_train_source_hashes": len({row["source_sha256"] for row in rows}),
        "native_verified": sum("observation" in r for r in portable),
        "native_controls": len(negatives), "controls_by_runtime": Counter(r["key"] for r in negatives),
        "distinct_changed_worlds": sum(bool(r.get("observation", {}).get("world_delta")) for r in portable),
        "lox_java_native_agreements": sum(r.get("java_crosscheck", False) for r in portable),
        "omissions_by_runtime": Counter(r["key"] for r in portable if "omission" in r),
        "runtimes": runtimes, "sources": {key: PINS[key] for key in prepared}, "failures": failures,
        "sha256": {"train": candidate_train, "native": receipts, "native_controls": controls,
                   "transfer": panel["sha256"] if panel else None},
        "trainer": renderer, "transfer": {k: panel[k] for k in ("queries", "rows", "offset_control")} if panel else None,
    }
    write(args.out / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "runtimes"}, indent=2))
    if not rows:
        raise RuntimeError("no verified native training rows")


if __name__ == "__main__":
    main()
