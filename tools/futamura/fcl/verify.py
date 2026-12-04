"""Recover and verify the actual native pe-gen Flow Chart Language specializer."""

import argparse
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from math import gcd
from pathlib import Path
import re
import shutil
from statistics import median
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools/polyglot_farm/expansion"))
from run import digest, invoke, mounts_for, write

PIN = "2a99b7cf27ee075ae4e5129a8e4ed23424c8b104"
URL = f"https://codeload.github.com/bonii/pe-gen/tar.gz/{PIN}"
ARCHIVE_SHA256 = "2f801ec595911caa36b3375d2fcaa87003b14618525fbb7023e26b6c3618f2b5"
INT = "/work/fcl_int/bin/fcl_int"
SPEC = "/work/fcl_spec/bin/fcl_spec"
FLAGS = "-std=gnu89 -O2 -g -fcommon"
LICENSE = "GPL-3.0-or-later"


@dataclass(frozen=True)
class Case:
    id: str
    program: str
    arguments: tuple[str, ...]
    fixed: dict[str, int]
    queries: tuple[tuple[int, ...], ...]
    oracle: object
    repetitions: int = 120_000
    global_analysis: bool = False

    def full(self, dynamic):
        values = iter(dynamic)
        return tuple(self.fixed[arg] if arg in self.fixed else next(values) for arg in self.arguments)


def fibonacci(n):
    if n <= 1:
        return 1
    a, b = 1, 1
    for _ in range(n):
        a, b = b, a + b
    return b


def perfect_after(n):
    for candidate in range(n + 1, 500):
        if sum(d for d in range(1, candidate) if candidate % d == 0) == candidate:
            return candidate
    raise ValueError("Perfect-number check exceeded its intended fixture domain")


CASES = (
    Case("power-fixed-exponent", "power", ("b", "e"), {"e": 5}, ((-2,), (0,), (1,), (2,), (3,), (5,)), pow),
    Case("power-fixed-base", "power", ("b", "e"), {"b": 2}, ((0,), (1,), (2,), (5,), (10,), (15,)), pow),
    Case("euclid-fixed-first", "euclid", ("a", "b"), {"a": 144}, ((3,), (13,), (24,), (144,), (216,)), gcd),
    Case("euclid-mod-fixed-first", "euclid_mod", ("a", "b"), {"a": 144}, ((3,), (13,), (24,), (144,), (216,)), gcd),
    Case("fibonacci-static", "fibonacci", ("n",), {"n": 5}, ((),), fibonacci),
    Case("perfect-static", "perfect_numbers", ("num",), {"num": 6}, ((),), perfect_after, 15_000, True),
)


def archive(path):
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(URL, timeout=30) as reply:
            content = reply.read(2_000_001)
    if digest(content) != ARCHIVE_SHA256:
        raise ValueError("Pinned pe-gen archive SHA-256 mismatch")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return content


def unpack(contents, folder):
    with tarfile.open(fileobj=BytesIO(contents), mode="r:gz") as source:
        source.extractall(folder, filter="data")
    return folder / f"pe-gen-{PIN}"


def run(root, command, *, cwd="/work", tech=None, stdin=b"", seconds=12):
    mounts = mounts_for(root, {})
    env = {"HOME": "/tmp"}
    if tech is not None:
        mounts += ["--ro-bind", str(tech), "/toolchain"]
        env["BISON_PKGDATADIR"] = "/toolchain/share/bison"
    return invoke(mounts, [str(part) for part in command], cwd=cwd,
                  stdin=stdin, env=env, seconds=seconds)


def require(result, stage, allow_stderr=False):
    code, stdout, stderr, _ = result
    if code or (stderr and not allow_stderr):
        raise ValueError(f"{stage} failed ({code}): {(stderr or stdout).decode(errors='replace')[-1000:]}")
    return stdout


def make(root, component, tech, *targets):
    return run(root, ["/usr/bin/make", "YACC=/toolchain/bin/bison", "LEX=/toolchain/bin/flex",
                      f"CFLAGS={FLAGS}", *targets], cwd="/work/" + component, tech=tech, seconds=45)


def build(root, tech):
    for component in ("fcl_int", "fcl_spec"):
        require(make(root, component, tech), component, allow_stderr=True)


def derive(root, program, output, bindings, broad=False):
    flags = ("-g",) if broad else ()
    values = ",".join(f"{key}={value}" for key, value in bindings.items())
    return run(root, [SPEC, "-i", program, "-o", output, "-a", values, *flags], seconds=15)


def read_result(root, binary, path, argv):
    output = require(run(root, [binary, path, *argv]), f"interpreting {path}")
    match = re.fullmatch(rb">> (-?\d+)\n", output)
    if not match:
        raise ValueError(f"Unexpected native return stream: {output!r}")
    return int(match[1])


def build_bench(root):
    shutil.copyfile(HERE / "bench.c", root / "fcl_int/bench.c")
    command = ["/usr/bin/gcc", "-O2", "-fcommon", "-Iinclude", "-Ibuild"]
    require(run(root, [*command, "-std=gnu89", "-DFCL_MAIN", "-Dmain=fcl_cli_main", "-c",
                       "src/main.c", "-o", "build/bench_interp.o"], cwd="/work/fcl_int"), "compile benchmark interpreter")
    require(run(root, [*command, "bench.c", "build/bench_interp.o", "build/y.tab.o", "build/lex.yy.o",
                       "build/ast.o", "build/util.o", "-o", "bin/bench"], cwd="/work/fcl_int"), "link benchmark")


def partition(root, path, contents):
    path.mkdir()
    shutil.copy2(root / "fcl_int/bin/fcl_int", path / "fcl_int")
    shutil.copy2(root / "fcl_int/bin/bench", path / "bench")
    (path / "subject.fcl").write_bytes(contents)


def evaluate(build_root, worlds, case):
    result = {"id": case.id, "source": f"fcl_spec/test/{case.program}.fcl",
              "static_arguments": case.fixed, "dynamic_arguments": [v for v in case.arguments if v not in case.fixed]}
    try:
        source = (build_root / result["source"]).read_bytes()
        artifact_name = f"emitted-{case.id}.fcl"
        emitted = derive(build_root, "/work/" + result["source"], "/work/" + artifact_name, case.fixed, case.global_analysis)
        require(emitted, "specialize")
        residual = (build_root / artifact_name).read_bytes()
        if not residual:
            raise ValueError("Specializer returned an empty artifact")
        result.update(source_sha256=digest(source), residual_sha256=digest(residual),
                      source_bytes=len(source), residual_bytes=len(residual), generation_wall_ms=round(emitted[3]*1000, 3))
        again = "/work/replay-" + artifact_name
        require(derive(build_root, "/work/" + result["source"], again, case.fixed, case.global_analysis), "repeat specialize")
        if residual != (build_root / again.rsplit("/", 1)[1]).read_bytes():
            raise ValueError("Specializer did not reproduce the emitted artifact")
        generic = worlds / (case.id + "-original")
        specialized = worlds / (case.id + "-residual")
        partition(build_root, generic, source)
        partition(build_root, specialized, residual)
        checks = result["checks"] = []
        for args in case.queries:
            full = case.full(args)
            expected = case.oracle(*full)
            before = read_result(generic, "/work/fcl_int", "/work/subject.fcl", full)
            after = read_result(specialized, "/work/fcl_int", "/work/subject.fcl", args)
            checks.append({"dynamic": args, "original_return": before, "residual_return": after, "independent_return": expected})
        if any(c["original_return"] != c["independent_return"] or c["residual_return"] != c["independent_return"] for c in checks):
            raise ValueError("Independent arithmetic oracle disproved the specialization")
        result.update(passed=True, directories=(generic, specialized), source_text=source.decode(), residual_text=residual.decode())
    except Exception as error:
        result.update(passed=False, error=str(error))
    return result


def benchmark(case, roots):
    def one(root, queries, repetitions):
        args = [value for query in queries for value in query]
        out = require(run(root, ["/work/bench", "/work/subject.fcl", repetitions, len(queries), *args], seconds=22),
                      "CPU-time benchmark")
        cpu, checksum = map(int, out.split())
        expected = repetitions * sum(case.oracle(*case.full(query)) for query in case.queries)
        if checksum != expected:
            raise ValueError(f"Timed execution checksum={checksum}, expected checksum={expected}")
        invocations = repetitions * len(queries)
        return {"cpu_ns": cpu, "checksum": checksum, "invocations": invocations,
                "ns_per_invocation": cpu / invocations}

    queries = [tuple(map(case.full, case.queries)), case.queries]
    repetitions = [case.repetitions, case.repetitions]
    for slot in range(2):
        while one(roots[slot], queries[slot], repetitions[slot])["cpu_ns"] < 5_000_000:
            repetitions[slot] *= 2
            if repetitions[slot] > 4_000_000:
                raise ValueError("CPU calibration reached the invocation bound")
    results = [[], []]
    for visit in range(5):
        for slot in (visit % 2, 1 - visit % 2):
            measured = one(roots[slot], queries[slot], repetitions[slot])
            if not measured["cpu_ns"]:
                raise ValueError("CPU sample fell below clock resolution")
            results[slot].append(measured)
    native, residual = (median(item["ns_per_invocation"] for item in runs) for runs in results)
    return {"runs": 5, "original": results[0], "residual": results[1],
            "original_median_ns_per_invocation": round(native, 3),
            "residual_median_ns_per_invocation": round(residual, 3),
            "original_over_residual": round(native / residual, 3)}


def negative_control(root, worlds, case, verified):
    args = (3,)
    original = Path(verified["directories"][0])
    right = read_result(original, "/work/fcl_int", "/work/subject.fcl", case.full(args))
    filename = "/work/negative-power.fcl"
    require(derive(root, "/work/" + verified["source"], filename, {"e": 4}), "wrong binding control")
    stage = worlds / "wrong-power"
    partition(root, stage, (root / "negative-power.fcl").read_bytes())
    wrong = read_result(stage, "/work/fcl_int", "/work/subject.fcl", args)
    if right == wrong or wrong != pow(args[0], 4):
        raise ValueError("Wrong-binding control did not distinguish the original program")
    return {"dynamic": args, "expected": right, "actual_under_wrong_binding": wrong, "rejected": True}


def training_row(case, result):
    prompt = ("Partially evaluate this upstream Flow Chart Language program. "
              "Keep unbound inputs in their original order. Return only runnable FCL.\n\n"
              + json.dumps({"static_bindings": case.fixed, "program": result["source_text"]},
                           ensure_ascii=False, indent=2))
    return {"id": "pe-gen:" + case.id, "task": "fcl-specialize", "split": "train", "language": "FCL",
            "oss_repo": "https://github.com/bonii/pe-gen", "oss_commit": PIN, "oss_license": LICENSE,
            "source": result["source"], "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": result["residual_text"], "train": True},
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/fcl-pe-gen")
    parser.add_argument("--tools", type=Path, default=Path("/usr"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tools = args.tools.resolve(strict=True)
    for name in ("bison", "flex"):
        if not (tools / "bin" / name).is_file():
            raise SystemExit(f"Supply a tool root with bin/{name} using --tools")
    content = archive(args.out / "cache" / (PIN + ".tar.gz"))

    with TemporaryDirectory(prefix="native-fcl-") as folder:
        workspace = Path(folder)
        root = unpack(content, workspace)
        if (root / "COPYING").read_bytes() != (HERE / "COPYING").read_bytes():
            raise ValueError("License bytes differ from the pinned upstream license")
        build(root, tools)
        power = "/work/fcl_spec/test/power.fcl"
        baseline = {"interpreter": run(root, [INT, power, "2", "5"])[0],
                    "specializer": derive(root, power, "/work/unpatched.fcl", {"e": 5})[0]}
        require(run(root, ["/usr/bin/patch", "-p1"], stdin=(HERE / "pe-gen-repair.patch").read_bytes()),
                "apply native compatibility patch")
        for component in ("fcl_int", "fcl_spec"):
            require(make(root, component, tools, "clean"), "clean native build")
        build(root, tools)
        build_bench(root)
        mix = make(root, "fcl_spec", tools, "mix")
        worlds = workspace / "deployments"
        worlds.mkdir()
        with ThreadPoolExecutor(max_workers=4) as pool:
            outcomes = list(pool.map(lambda case: evaluate(root, worlds, case), CASES))

        training = []
        for case, result in zip(CASES, outcomes):
            if result["passed"]:
                try:
                    result["cpu"] = benchmark(case, result["directories"])
                except Exception as error:
                    result["benchmark_error"] = str(error)
                (args.out / (case.id + ".fcl")).write_text(result["residual_text"])
                training.append(training_row(case, result))
        verified_power = next(result for result in outcomes if result["id"] == "power-fixed-exponent")
        control = negative_control(root, worlds, CASES[0], verified_power) if verified_power["passed"] else None
        for result in outcomes:
            for field in ("directories", "source_text", "residual_text"):
                result.pop(field, None)
        receipt = {"upstream": {"repo": "https://github.com/bonii/pe-gen", "revision": PIN, "archive_sha256": ARCHIVE_SHA256,
                               "license": LICENSE},
                   "compiler_flags": FLAGS, "build_tools": {name: digest((tools / "bin" / name).read_bytes())
                                                          for name in ("bison", "flex")},
                   "repair_sha256": digest((HERE / "pe-gen-repair.patch").read_bytes()),
                   "unpatched_power_exit_codes": baseline, "wrong_binding_control": control,
                   "projection_build": {"target": "fcl_spec mix", "exit": mix[0],
                                        "stderr": mix[2].decode(errors="replace")[-1200:]},
                   "training_rows": len(training), "cases": outcomes}
        write(args.out / "proof.json", receipt)
        (args.out / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in training))
        print(json.dumps({"passed": len(training), "total": len(CASES),
                          "observations": sum(len(row.get("checks", [])) for row in outcomes if row["passed"]),
                          "benchmark_failures": [r["id"] for r in outcomes if "benchmark_error" in r],
                          "control": control, "proof": str(args.out / "proof.json")}, indent=2))
        if not training:
            sys.exit(1)


if __name__ == "__main__":
    main()
