"""Harvest independent published guest suites with native observables and controls."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "native_suites"))
from collect import ROOT, digest, dump, invoke, mounts_for, native_process_limit
from collect import render, require_train_language, snapshot, wire, write

PINS = json.loads((HERE / "pins.json").read_bytes())
NIX_REVISION = "478c8314389ef60a6286b825d8ab363ab62f73bd"
SKIP = re.compile(r"attac|exploit|security|virus|vuln|privileg|auth|passwd|fuzz|sandbox|socket", re.I)


@dataclass(frozen=True)
class Case:
    key: str
    path: str
    line: int
    program: str
    stdout: str | None
    status: int = 0
    stderr: str = ""
    directives: str = ""


def extract(key, cache):
    pin = PINS[key]
    archive = cache / f"{key}.tar.gz"
    url = pin.get("url") or f'https://codeload.github.com/{pin["repo"]}/tar.gz/{pin["revision"]}'
    if not archive.is_file():
        with urlopen(url, timeout=90) as response:
            raw = response.read(128 * 1024 * 1024 + 1)
        if digest(raw) != pin["sha256"]:
            raise ValueError(f"{key} download digest mismatch")
        archive.write_bytes(raw)
    if digest(archive.read_bytes()) != pin["sha256"]:
        raise ValueError(f"{key} cached archive digest mismatch")
    root = cache / f'{key}-{pin["revision"]}'
    if not root.is_dir():
        with tempfile.TemporaryDirectory(dir=cache) as tmp, tarfile.open(archive) as bundle:
            bundle.extractall(tmp, filter="data")
            source, = Path(tmp).iterdir()
            source.replace(root)
    return root


def elvish_cases(root):
    paths = sorted((root / "pkg/eval").glob("*.elvts"))
    paths.extend(root / path for path in ["pkg/mods/os/os_test.elvts", "pkg/mods/path/path_test.elvts"])
    for path in paths:
        if SKIP.search(path.name):
            continue
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            if not line.startswith("~> "):
                continue
            j = i + 1
            program = [line[3:]]
            while j < len(lines) and lines[j].startswith("   "):
                program.append(lines[j][3:])
                j += 1
            stdout, stderr = [], ""
            while j < len(lines) and lines[j] and not lines[j].startswith(("~>", "//", "#", "  ")):
                if lines[j].startswith("Exception: "):
                    stderr = lines[j]
                    break
                stdout.append(lines[j])
                j += 1
            if len(stdout) + bool(stderr) == 0:
                continue
            source = "\n".join(program) + "\n"
            if SKIP.search(source) or re.search(r'/etc|/proc|/sys|\b(exec|external|eval)\b', source):
                continue
            relative = path.relative_to(root).as_posix()
            if "pkg/mods/" in relative:
                namespace = path.parent.name
                if f"{namespace}:" in source:
                    source = f"use {namespace}\n" + source
            yield Case("elvish", relative, i + 1, source, "".join(s + "\n" for s in stdout),
                       2 if stderr else 0, stderr)


def teal_cases(root):
    for name in ("run_spec.lua", "check_spec.lua"):
        path = root / "spec/cli" / name
        raw = path.read_text()
        for match in re.finditer(r'\bit\("([^"]+)", function\(\)([\s\S]+?)(?=\bit\("|\Z)', raw):
            body = match[2]
            guest = re.search(r'write_tmp_file\(finally, \[\[([\s\S]+?)\]\]\)', body)
            expected = re.search(r'assert_line_by_line\(\[\[([\s\S]*?)\]\], output\)', body)
            error = re.search(r'assert\.match\("(\d+) (syntax error|errors):", output, 1, true\)', body)
            if not guest or not (expected or error) or SKIP.search(match[1]):
                continue
            program = guest[1].strip() + "\n"
            line = raw.count("\n", 0, match.start()) + 1
            stdout = "\n".join(part.strip() for part in expected[1].strip().splitlines()) + "\n" if expected else ""
            diagnostic = f"{error[1]} {'syntax' if error[2].startswith('syntax') else 'type'} error(s)" if error else ""
            if name == "check_spec.lua" and not error:
                continue
            yield Case("teal", path.relative_to(root).as_posix(), line, program, stdout,
                       1 if error else 0, diagnostic)


def pari_cases(root):
    suites = ("addprimes", "agm", "apply", "arith", "bit", "chinese", "cmp", "combinat", "concat",
              "forsubset", "forvec", "gcdext", "matpermanent", "polmod", "polser", "round")
    for test in suites:
        path = root / "src/test/in" / test
        reference = root / "src/test/32" / test
        if not path.is_file() or not reference.is_file():
            continue
        source = path.read_text()
        gold = reference.read_text()
        expected, separator, _ = gold.rpartition("Total time spent:")
        if separator and expected and len(expected.encode()) < 16000 and not SKIP.search(source):
            yield Case("pari", path.relative_to(root).as_posix(), 1, source, expected,
                       directives="authored-errors" if "  *** " in expected else "")


def scala_cases(root):
    for gold in sorted((root / "tests/run").glob("*.check"))[:300]:
        path = gold.with_suffix(".scala")
        if not path.is_file() or path.stat().st_size > 8000:
            continue
        text = path.read_text()
        stdout = gold.read_text()
        if not stdout or SKIP.search(text) or not re.search(r"def main\(|@main", text):
            continue
        if re.search(r"//\s*(using|scalac|options)|scala.scalajs|java.io|java.net", text):
            continue
        yield Case("scala", path.relative_to(root).as_posix(), 1, text, stdout)


def swift_cases(root):
    for path in sorted((root / "test/Interpreter").glob("*.swift")):
        if path.stat().st_size > 12000:
            continue
        source = path.read_text()
        if SKIP.search(source) or not source.startswith("// RUN: %target-run-simple-swift | %FileCheck %s"):
            continue
        expectations = re.findall(r"(?m)^\s*// CHECK(?:-NEXT)?: (.+)$", source)
        if not expectations or any(re.search(r"\{\{|\[\[", item) for item in expectations):
            continue
        if re.search(r"//\s*CHECK-(?:NOT|DAG|SAME|LABEL|COUNT)|// RUN:.*\b(not|target-build|target-runs)\b", source):
            continue
        guest = re.sub(r"(?m)^\s*// CHECK(?:-NEXT)?: .*$", "", source)
        yield Case("swift", path.relative_to(root).as_posix(), 1, guest, "\n".join(expectations) + "\n")


def gap_cases(root):
    for path in sorted((root / "tst/testinstall").glob("*.tst")):
        if path.stat().st_size > 9500 or SKIP.search(path.name):
            continue
        text = path.read_text()
        if not re.search(r"(?m)^gap> ", text) or SKIP.search(text):
            continue
        # These two upstream harness commands only mark suite boundaries
        # and emit timing. All authored guest statements remain exact.
        text = re.sub(r"(?m)^gap> (?:START|STOP)_TEST\(.*?\);\s*$", "", text)
        prompts = re.findall(r"(?m)^(?:gap> |> ).*$", text)
        if not prompts or len(prompts) > 30 or not re.search(r"(?m)^gap>.*\n[^>g#\n]", text):
            continue
        yield Case("gap", path.relative_to(root).as_posix(), 1, text, None,
                   directives="authored-errors" if re.search(r"(?m)^Error,", text) else "")


COLLECTORS = {"elvish": elvish_cases, "teal": teal_cases, "pari": pari_cases,
              "scala": scala_cases, "swift": swift_cases, "gap": gap_cases}
TOOLS = {
    "pari": ("pari-2.17.3", "gp"),
    "scala": ("scala-3.9.0", "scala"),
    "swift": ("swiftc-6.4.2", "swift"),
    "gap": ("gap-*", "gap"),
}


def tool_for(key, root, cache, gap_root):
    if key == "gap" and gap_root:
        return (gap_root / "usr/lib/x86_64-linux-gnu/gap/gap").resolve(strict=True)
    if key == "teal":
        return Path(shutil.which("lua") or "/usr/bin/lua").resolve(strict=True)
    if key == "elvish":
        result = cache / f'elvish-{PINS[key]["revision"]}.bin'
        if not result.is_file():
            subprocess.run(["go", "build", "-p", "1", "-trimpath", "-o", str(result), "./cmd/elvish"],
                           cwd=root, timeout=360, check=True, capture_output=True)
        return result
    package, binary = TOOLS[key]
    choices = sorted(path for path in Path("/nix/store").glob(f"*-{package}/bin/{binary}") if path.is_file())
    if not choices:
        raise FileNotFoundError(f"missing Nix tool {package}/bin/{binary}")
    return choices[-1]


def execute(case, root, tool, process_limit):
    with tempfile.TemporaryDirectory(prefix="native-independent-") as tmp:
        base = Path(tmp)
        sources, world = base / "source", base / "world"
        sources.mkdir()
        world.mkdir()
        key = case.key
        source = sources / f"guest.{ {'elvish': 'elv','teal': 'tl','pari': 'gp','scala': 'scala','swift': 'swift','gap': 'tst'}[key]}"
        source.write_text(case.program)
        guest = "/source/" + source.name
        mounts = mounts_for(world, {}) + ["--ro-bind", str(sources), "/source"]
        binary = str(tool)
        if not tool.is_relative_to(Path("/nix/store")) and not tool.is_relative_to(Path("/usr")):
            mounts += ["--ro-bind", str(tool), "/native-tool"]
            binary = "/native-tool"
        stdin = b""
        env = {"HOME": "/tmp", "XDG_CACHE_HOME": "/tmp/cache", "LC_ALL": "C.utf8", "TERM": "dumb",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        match key:
            case "elvish":
                argv = [binary, "-norc", guest]
            case "teal":
                mounts += ["--ro-bind", str(root / "teal.lua"), "/compiler/teal.lua",
                           "--ro-bind", str(HERE / "teal.lua"), "/compiler/observe.lua"]
                env["LUA_PATH"] = "/compiler/?.lua;;"
                argv = [binary, "/compiler/observe.lua", guest]
            case "pari":
                argv = [binary, "-q", "--test"]
                stdin = case.program.encode()
            case "scala":
                env["JAVA_TOOL_OPTIONS"] = "-XX:ActiveProcessorCount=1 -XX:+UseSerialGC -Xmx256m"
                argv = [binary, "--power", "run", "--server=false", "--offline", "--workspace", "/tmp/scala", guest]
            case "swift":
                argv = [binary, "-module-cache-path", "/tmp/swift-cache", guest]
            case "gap":
                argv = [binary, "-q", "-b", "-A"]
                if not tool.is_relative_to(Path("/nix/store")):
                    package_root = tool.parents[4]
                    mounts += ["--ro-bind", str(package_root / "usr"), "/gap"]
                    env["LD_LIBRARY_PATH"] = "/gap/lib/x86_64-linux-gnu"
                    argv += ["-l", "/gap/share/gap"]
                # Native Test compares every authored result before the
                # observer exposes the actual, recorded transcript output.
                stdin = (
                    f'if Test("{guest}", rec(showProgress:=false, ignoreSTOP_TEST:=false)) then '
                    'for value in TEST.lastTestDataRec.cmp do Print(value); od; '
                    'else QUIT_GAP(4); fi; QUIT_GAP(0);\n'
                ).encode()
        command = 'umask 022; exec "$@"'
        if key == "pari":
            command += " 2>&1"
        argv = ["/bin/sh", "-c", command, "stable-mode", *argv]
        rc, stdout, stderr, _ = invoke(mounts, argv, cwd="/work", stdin=stdin, env=env,
                                     seconds=15 if key in {"swift", "scala", "gap"} else 6,
                                     memory_mb=8192 if key in {"swift", "scala", "elvish"} else 2048,
                                     process_limit=process_limit)
        return {"status": rc, "stdout": stdout.decode(), "world": snapshot(world)}, stderr.decode()


def normalize(case, obs, stderr):
    if case.key == "pari":
        observed = obs["stdout"]
        prior, suffix, _ = observed.rpartition("Total time spent:")
        if suffix:
            observed = prior
        return {**obs, "stdout": observed}
    return obs


def qualify(case, root, tool, checkpoints, fingerprint, limit):
    ref = digest(wire([fingerprint, asdict(case)]).encode())
    target = checkpoints / (ref + ".json")
    if target.is_file():
        return json.loads(target.read_text())
    record = {"case": asdict(case), "key": case.key, "id": f"native-independent/{case.key}/{case.path}:{case.line}",
              "program_sha256": digest(case.program.encode())}
    try:
        obs, stderr = execute(case, root, tool, limit)
        second, next_stderr = execute(case, root, tool, limit)
        value, again = normalize(case, obs, stderr), normalize(case, second, next_stderr)
        if value != again or (case.key != "pari" and stderr != next_stderr):
            raise ValueError("fresh-world repeat differed")
        if (value["status"] != case.status or
                (case.stdout is not None and value["stdout"] != case.stdout) or
                (case.key == "gap" and not value["stdout"])):
            raise ValueError(f"authored observation differs from native {value['status']} {value['stdout'][:160]!r} {stderr[:180]}")
        plain_error = re.sub(r"\x1b\[[0-9;]*m", "", stderr)
        if case.key == "scala":
            plain_error = re.sub(r"(?m)^Picked up JAVA_TOOL_OPTIONS: .+\n", "", plain_error)
            warning = ("The `--offline` option is experimental\n"
                       "Please bear in mind that non-ideal user experience should be expected.\n"
                       "If you encounter any bugs or have feedback to share, make sure to reach out to "
                       "the maintenance team at https://github.com/VirtusLab/scala-cli\n")
            plain_error = plain_error.removeprefix(warning)
        if (case.stderr and case.stderr not in plain_error) or (not case.stderr and plain_error):
            raise ValueError("native diagnostic differs from authored expectation: " + stderr[:220])
        record.update(observation=value, diagnostic_sha256=digest(stderr.encode()))
        if case.stderr:
            record["observation"]["diagnostic"] = case.stderr
        write(target, record)
        return record
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        return {**record, "omission": str(error)[:350]}


def train_row(entry):
    case, observation = entry["case"], entry["observation"]
    pin = PINS[entry["key"]]
    prompt = (f"Execute the {pin['language']} guest. Return one JSON object with integer status, "
              "exact stdout and final world. The world maps relative paths to final file or directory "
              "objects, including kind and integer mode and file contents as text or hex. "
              "Include diagnostic only for an expected native failure. The initial working tree is empty.")
    guest = case["program"]
    if entry["key"] == "gap":
        prompt += " The GAP session displays each unsuppressed result. Concatenate its output across commands."
        guest = "\n".join(line for line in guest.splitlines()
                          if line.startswith(("gap> ", "> ", "#@local "))) + "\n"
    if entry["key"] == "pari":
        prompt += " Use GP test output mode, excluding the timing footer."
    answer = wire(observation)
    result = {
        "id": entry["id"], "split": "train", "task_mode": "neural_interpreter_apply", "passed": True,
        "track": "independent_native_guest", "language": pin["language"], "family": Path(case["path"]).stem,
        "complexity": "long" if len(case["program"]) > 900 else "short",
        "oss_repo": pin.get("homepage") or "https://github.com/" + pin["repo"], "oss_commit": pin["revision"],
        "oss_license": pin["license"], "source_path": case["path"], "source_line": case["line"],
        "source_sha256": entry["program_sha256"],
        "verifier": {"kind": "neural_interpreter_apply", "expected_json": answer},
        "messages": [{"role": "user", "content": prompt + "\n\n" + guest},
                     {"role": "assistant", "content": answer, "train": True}],
    }
    require_train_language(result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/independent-native-runtimes")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--gap-root", type=Path)
    parser.add_argument("--only", choices=PINS, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=150)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cache = (args.cache or args.out / "cache").resolve()
    cache.mkdir(exist_ok=True, parents=True)
    notices = args.out / "notices"
    notices.mkdir(exist_ok=True)
    registry = json.loads((ROOT / "tools/polyglot_farm/inventory.json").read_bytes())
    all_rows, evidence, errors, receipts = [], {}, {}, []
    for key in args.only or ("elvish", "teal", "pari"):
        try:
            root = extract(key, cache)
            pin = PINS[key]
            notice = (root / pin["notice"]).read_bytes()
            (notices / key).write_bytes(notice)
            tool = tool_for(key, root, cache, args.gap_root)
            rt = {"path": str(tool), "sha256": digest(tool.read_bytes())}
            if key == "gap" and args.gap_root:
                packages = sorted(args.gap_root.resolve().parent.glob("*.deb"))
                rt["toolchain_deb_sha256"] = {p.name: digest(p.read_bytes()) for p in packages}
            fingerprint = digest(wire([rt, pin, digest(Path(__file__).read_bytes()),
                                       digest((HERE / "teal.lua").read_bytes()),
                                       digest(Path(invoke.__code__.co_filename).read_bytes())]).encode())
            checkpoint = args.out / "checkpoints" / key
            checkpoint.mkdir(exist_ok=True, parents=True)
            cases = list(COLLECTORS[key](root))
            # Sweep a deterministic cross-section before spending resources
            # on all fixtures. The per-case cache supports later expansion.
            cases = sorted(cases, key=lambda case: digest(wire(asdict(case)).encode()))[:args.limit]
            limit = native_process_limit()
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                observed = list(pool.map(lambda case: qualify(case, root, tool, checkpoint, fingerprint, limit), cases))
            receipts.extend(observed)
            verified = [entry for entry in observed if "observation" in entry]
            controls = [entry for entry in verified if entry["case"]["status"] or entry["case"]["stderr"]
                        or entry["case"]["directives"] == "authored-errors"]
            eligible = [entry for entry in verified if entry not in controls]
            rows = [train_row(entry) for entry in eligible]
            all_rows.extend(rows)
            evidence[key] = {"pin": pin, "runtime": rt, "notice_sha256": digest(notice),
                             "verified": len(verified), "rows": len(rows), "controls": len(controls),
                             "world_changes": sum(bool(entry["observation"]["world"]) for entry in verified),
                             "omissions": len(observed) - len(verified)}
            if lead := pin.get("lead"):
                evidence[key]["registry_lead"] = next(c for c in registry["candidates"]
                                                       if [c["ecosystem"], c["attr"]] == lead)
            print(key, evidence[key]["verified"], "verified;", len(controls), "negative;", evidence[key]["omissions"], "omissions", flush=True)
            dump(args.out / f"{key}.jsonl", rows)
            dump(args.out / f"{key}.native.jsonl", observed)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            errors[key] = str(error)[:400]
            print(key, errors[key], flush=True)
    seen = set()
    rows = []
    for row in all_rows:
        identity = row["language"], row["source_sha256"]
        if identity not in seen:
            seen.add(identity)
            rows.append(row)
    report = {
        "native_verified": sum("observation" in entry for entry in receipts),
        "rows_per_language": Counter(row["language"] for row in rows),
        "runtimes": evidence, "omissions": errors, "registry": NIX_REVISION,
        "trainer": render(rows),
        "exports": {"train": dump(args.out / "train.jsonl", rows),
                    "native": dump(args.out / "native.jsonl", receipts)}
    }
    write(args.out / "report.json", report)
    print(json.dumps(report, indent=2))
    if not rows:
        raise ValueError("no independent language cases qualified")


if __name__ == "__main__":
    main()
