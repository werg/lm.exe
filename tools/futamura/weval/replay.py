"""Build and qualify real Lua closures with the pinned weval WASM partial evaluator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import shutil
from statistics import median
import subprocess
import sys
import tarfile
import tempfile
from time import monotonic
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multimodal.transform_cli import compiler_mounts, invoke

REVISIONS = {
    "lua/lua": "84f4a3763ce47e4a517e719d821275ce2625b20b",
    "bytecodealliance/weval": "47164ae9e5bacfdcc23ddaeb2fa491c8f61c644d",
}
RELEASES = {
    "wasi-sdk-28.0-x86_64-linux": (
        "https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-28/wasi-sdk-28.0-x86_64-linux.tar.gz",
        "c45dc661bf6afefe73dd2ae47ae372c9f90db5d4111febc84c9cf38991a3235d",
    ),
    "weval-v0.5.1-x86_64-linux": (
        "https://github.com/bytecodealliance/weval/releases/download/v0.5.1/weval-v0.5.1-x86_64-linux.tar.xz",
        "ed36a23a4e7f5fdd72659c68647427ab9aee137278e2439bddd813de7db1e2c8",
    ),
}
GUESTS = {
    "lrotate": ("lrotate",),
    "arshift": ("arshift",),
    "rrotate": ("lrotate", "rrotate"),
}
HELD_GUESTS = {
    "lshift": ("lshift",),
    "rshift": ("rshift",),
}
MAIN_SOURCES = (
    "lapi", "lauxlib", "lcode", "lctype", "ldebug", "ldo", "ldump", "lfunc", "lgc",
    "llex", "lmem", "lobject", "lopcodes", "lparser", "lstate", "lstring", "ltable",
    "ltm", "lundump", "lvm", "lzio",
)
MASK = (1 << 32) - 1
MASK64 = (1 << 64) - 1


def digest(body):
    return sha256(body).hexdigest()


def release(root, name):
    url, expected = RELEASES[name]
    archive = root / url.rsplit("/", 1)[1]
    if not archive.exists():
        root.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=60) as response, tempfile.NamedTemporaryFile(dir=root) as download:
            shutil.copyfileobj(response, download)
            download.seek(0)
            raw = download.read()
            if digest(raw) != expected:
                raise ValueError(f"{name}: downloaded tool digest differs from release manifest")
            archive.write_bytes(raw)
    if digest(archive.read_bytes()) != expected:
        raise ValueError(f"{name}: cached tool archive failed digest check")
    with tarfile.open(archive) as source:
        source.extractall(root, filter="data")
    return root / name


def snapshot(root, repository, folder):
    revision = REVISIONS[repository]
    checkout = root / repository.rsplit("/", 1)[1]
    if not checkout.exists():
        checkout.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", checkout], check=True)
    if subprocess.run(["git", "-C", checkout, "cat-file", "-e", revision + "^{commit}"],
                      capture_output=True).returncode:
        subprocess.run(["git", "-C", checkout, "fetch", "--depth=1", f"https://github.com/{repository}.git",
                        revision], check=True, timeout=90)
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "-C", checkout, "archive", revision], stdout=archive, check=True, timeout=30)
        archive.seek(0)
        with tarfile.open(fileobj=archive) as source:
            source.extractall(folder, filter="data")


def command(root, args, stdin=b"", *, seconds=45, mounts=(), memory_mb=4096):
    status, stdout, stderr, elapsed = invoke(
        [*compiler_mounts(), "--bind", str(root), "/work", *mounts],
        args, cwd="/work", stdin=stdin, env={"HOME": "/tmp", "RAYON_NUM_THREADS": "2"},
        seconds=seconds, memory_mb=memory_mb,
    )
    if status:
        raise ValueError(f"{args[0]} exited {status}: {stderr[-1200:].decode(errors='replace')}")
    return stdout, stderr, elapsed


def guest_code(upstream, name):
    definitions = []
    for scoped in (GUESTS | HELD_GUESTS)[name]:
        pattern = rf"^function bit\.{scoped}\s*\([^\n]*\).*?^end$"
        [definition] = re.findall(pattern, upstream, flags=re.MULTILINE | re.DOTALL)
        definitions.append(definition)
    return ("local bit = {}\n" + "\n".join(definitions) + f"\nreturn bit.{name}\n").encode()


def shift(value, distance):
    value &= MASK64
    if distance >= 64 or distance <= -64:
        return 0
    return value >> distance if distance >= 0 else (value << -distance) & MASK64


def oracle(name, value, distance):
    value &= MASK
    if name in HELD_GUESTS:
        return shift(value, -distance if name == "lshift" else distance) & MASK
    if name == "arshift":
        low = shift(value, distance)
        if distance > 0 and value & (1 << 31):
            low |= ~shift(MASK, distance)
        return low & MASK
    distance = (-distance if name == "rrotate" else distance) & 31
    return ((value << distance) | (value >> (32 - distance))) & MASK


def panel():
    rng = random.Random(0x775651)
    boundaries = (0, 1, -1, 0x7fffffff, 0x80000000, 0xffffffff, (1 << 63) - 1, -(1 << 63))
    distances = (-70, -64, -33, -1, 0, 1, 7, 16, 31, 32, 63, 64, 70)
    return [(value, shift) for value in boundaries for shift in distances] + [
        (rng.randrange(-(1 << 63), 1 << 63), rng.randrange(-128, 128)) for _ in range(24)
    ]


def largest_dispatch(ir):
    return max((line.count("block") - 1 for line in ir.splitlines()
                if re.match(r"\s*select v\d+, \[block", line)), default=0)


def benchmark_results(observed):
    generic, residual = map(lambda item: median(item["samples"]), observed)
    return {"generic_ns_per_call": round(generic, 3), "residual_ns_per_call": round(residual, 3),
            "generic_over_residual": round(generic / residual, 3),
            "observations": [item["samples"] for item in observed]}


def observe_wasm(paths, request):
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        shutil.copy2(HERE / "observe.mjs", folder)
        names = []
        for index, artifact in enumerate(paths):
            name = f"module-{index}.wasm"
            shutil.copy2(artifact, folder / name)
            names.append(name)
        stdout, _, _ = command(
            folder, ["/usr/bin/node", "--no-warnings", "--disable-wasm-trap-handler", "observe.mjs", *names],
            request, memory_mb=8192,
        )
    return json.loads(stdout)


def generate(folder, weval, kind):
    with tempfile.TemporaryDirectory() as work:
        ws = Path(work)
        shutil.copy2(folder / "input.wasm", ws)
        stdout, stderr, elapsed = command(
            ws, ["/tools/weval", "weval", "-w", "-v", "--show-stats", "--init-func", f"freeze_{kind}",
                 "--output-ir", "ir", "-i", "input.wasm", "-o", "result.wasm"],
            mounts=["--ro-bind", str(weval), "/tools"], memory_mb=8192,
        )
        artifact = (ws / "result.wasm").read_bytes()
        (folder / f"{kind}.wasm").write_bytes(artifact)
        (folder / f"{kind}.log").write_bytes(stdout + stderr)
        shutil.copytree(ws / "ir", folder / f"ir-{kind}", dirs_exist_ok=True)
    return {"wasm_sha256": digest(artifact), "wasm_bytes": len(artifact),
            "build_wall_ms": round(elapsed * 1000, 3)}


def profile(root, name, upstream, tools):
    program = guest_code(upstream, name)
    folder = root / name
    folder.mkdir(exist_ok=True)
    (folder / "guest.lua").write_bytes(program)
    (folder / "guest.h").write_text("static const unsigned char guest[] = {" +
                                    ",".join(map(str, program)) + "};\n")
    shutil.copy2(HERE / "driver.c", folder)
    source_sets = {variant: [f"/source/{variant}/{stem}.c" for stem in MAIN_SOURCES]
                   for variant in ("native", "wasm")}
    mounts = ["--ro-bind", str(root), "/source"]
    sdk, weval = tools
    build_receipt = folder / "compilation.json"
    signature = digest(b"".join([program, (HERE / "driver.c").read_bytes(),
                                 (HERE / "lua.patch").read_bytes(), Path(__file__).read_bytes(),
                                 subprocess.check_output(["/usr/bin/cc", "--version"])]))
    artifacts = [folder / "native", folder / "input.wasm"]
    cached = (build_receipt.exists() and all(path.exists() for path in artifacts) and
              json.loads(build_receipt.read_bytes()) ==
              [signature, *[digest(path.read_bytes()) for path in artifacts]])
    if not cached:
        command(folder, ["/usr/bin/cc", "-O2", "-I/source/native", "driver.c", *source_sets["native"],
                         "-lm", "-o", "native"], seconds=90, mounts=mounts)
        command(folder, ["/sdk/bin/clang", "-O2", "-DWEVAL_LUA", "-D_WASI_EMULATED_SIGNAL", "-DLUA_USE_JUMPTABLE=0",
                         "-I/source/wasm", "-I/source/weval/include", "-mexec-model=reactor", "driver.c",
                         *source_sets["wasm"], "-lwasi-emulated-signal", "-o", "input.wasm"],
                seconds=90, mounts=[*mounts, "--ro-bind", str(sdk), "/sdk"])
        build_receipt.write_text(json.dumps([signature, *[digest(path.read_bytes()) for path in artifacts]]))
    specialize = {kind: generate(folder, weval, kind) for kind in ("generic", "target")}
    [generic_ir] = (folder / "ir-target").glob("generic_*.txt")
    [target_ir] = (folder / "ir-target").glob("specialized_*.txt")
    statistics_text = (folder / "target.log").read_text()
    [generic_shape] = re.findall(r"Function func\d+: (\d+) blocks, (\d+) insts", statistics_text)
    [target_shape] = re.findall(r"specialized \(1 times\): (\d+) blocks, (\d+) insts", statistics_text)
    for metadata, path, shape in ((specialize["generic"], generic_ir, generic_shape),
                                  (specialize["target"], target_ir, target_shape)):
        metadata.update(ir_sha256=digest(path.read_bytes()), max_table_entries=largest_dispatch(path.read_text()),
                        blocks=int(shape[0]), instructions=int(shape[1]))
    if specialize["target"]["max_table_entries"] >= specialize["generic"]["max_table_entries"]:
        raise ValueError("the VM-sized dispatch table survived partial evaluation")
    cases = panel()
    expected = [oracle(name, *args) for args in cases]
    with tempfile.TemporaryDirectory() as world:
        shutil.copy2(folder / "native", Path(world) / "native")
        native, _, _ = command(Path(world), ["/work/native"],
                               "".join(f"{a} {b}\n" for a, b in cases).encode())
    if list(map(int, native.splitlines())) != expected:
        raise ValueError("native Lua disagrees with the independent bit arithmetic oracle")
    request = json.dumps({"inputs": [list(map(str, args)) for args in cases]}).encode()
    observed = observe_wasm([folder / "generic.wasm", folder / "target.wasm"], request)
    [isolated] = observe_wasm([folder / "target.wasm"], request)
    if any([int(value) for value in record["values"]] != expected for record in [*observed, isolated]):
        raise ValueError("WebAssembly disagrees with native Lua")
    if [int(record["specialized_calls"]) for record in [*observed, isolated]] != [0, len(cases), len(cases)]:
        raise ValueError("instrumentation did not distinguish generic and specialized dispatch")
    (folder / "cases.private.json").write_text(json.dumps({"inputs": cases, "expected": expected}))
    return {"status": "verified", "cases": len(cases), "guest_sha256": digest(program),
            "native_output_sha256": digest(native), "artifacts": specialize,
            "specialized_calls": len(cases), "warm_wasm_timing": benchmark_results(observed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/weval-lua-f1")
    parser.add_argument("--sources", type=Path, default=ROOT / "runs/transform-sources")
    parser.add_argument("--tools", type=Path, default=ROOT / "runs/weval-toolchain")
    parser.add_argument("--held-shifts", action="store_true", help="Qualify the two additional upstream shift guests.")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    sdk, weval = [release(args.tools.resolve(), name) for name in RELEASES]
    snapshot(args.sources, "lua/lua", args.out / "native")
    snapshot(args.sources, "bytecodealliance/weval", args.out / "weval")
    shutil.copytree(args.out / "native", args.out / "wasm", dirs_exist_ok=True)
    subprocess.run(["patch", "-p1", "--batch", "--input", HERE / "lua.patch"], cwd=args.out / "wasm", check=True)
    upstream = (args.out / "native/testes/bitwise.lua").read_text()
    source_digest = digest((args.out / "native/testes/bitwise.lua").read_bytes())

    def qualify(name):
        try:
            return profile(args.out, name, upstream, (sdk, weval))
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            return {"status": "failed", "error": str(error)}

    guests = HELD_GUESTS if args.held_shifts else GUESTS
    with ThreadPoolExecutor(max_workers=2) as workers:
        subjects = dict(zip(guests, workers.map(qualify, guests), strict=True))
    report = {"projection": "F1", "source_revisions": REVISIONS,
              "tool_archives": {name: pin for name, (_, pin) in RELEASES.items()},
              "source": "testes/bitwise.lua", "source_sha256": source_digest,
              "bridge_sha256": digest((HERE / "lua.patch").read_bytes()),
              "driver_sha256": digest((HERE / "driver.c").read_bytes()),
              "observability_sha256": digest((HERE / "observe.mjs").read_bytes()),
              "node": subprocess.check_output(["node", "--version"], text=True).strip(),
              "subjects": subjects}
    if all(subject["status"] == "verified" for subject in subjects.values()):
        # Swap two genuine, independently generated residuals and prove semantic rejection.
        cases = panel()
        request = json.dumps({"inputs": [list(map(str, args)) for args in cases]}).encode()
        substitute, expected = ("lshift", "rshift") if args.held_shifts else ("lrotate", "arshift")
        [other] = observe_wasm([args.out / substitute / "target.wasm"], request)
        disagreements = sum(int(value) != oracle(expected, *args)
                            for value, args in zip(other["values"], cases, strict=True))
        report["negative_control"] = {"substituted": substitute, "expected": expected,
                                      "mismatches": disagreements, "rejected": disagreements > 0}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({name: case.get("error", case["status"]) for name, case in subjects.items()}))
    return not report.get("negative_control", {}).get("rejected", False)


if __name__ == "__main__":
    raise SystemExit(main())
