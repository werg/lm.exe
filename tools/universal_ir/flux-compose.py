#!/usr/bin/env python3
"""Check real Lua Flux -> restored shared IR -> edited IR -> executable C."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))

from tinker_multimodal.transform_cli import VerificationError, invoke

SOURCE_ROOT = Path(__file__).with_name("fixtures") / "flux"
SOURCE = SOURCE_ROOT / "flux.lua"
NOTICE = SOURCE_ROOT / "LICENSE"
PINS = {
    "source": "https://github.com/rxi/flux",
    "revision": "bb330231b87eabf84fbd68322f13a6320db30a41",
    "path": "flux.lua",
    "sha256": "11542ab78001f99d94d0b9ca3f99072494e1e4f4ce395db203bf4f7e6f7889d5",
    "license": "MIT",
    "license_sha256": "504727cc20e477470296b326f3dd57c3ee2ef9dddb42d334c62e85a78c2c36ca",
}
MODE = "inout"
PUBLIC = [0.0, 0.5, 1.0]
HIDDEN = [0.03125, 0.083, 0.17, 0.25, 0.381, 0.49999999, 0.50000001,
          0.5357142, 0.5357144, 0.614, 0.75, 0.883, 0.947, 0.999]
START, END = 0.2, 0.76
MAX_ABS_ERROR = 2e-13
MAX_REL_ERROR = 2e-13
LUA_RUNNER = r"""local flux = dofile("/flux.lua")
local easing = assert(flux.easing[arg[1]], "unknown easing")
local start, finish = tonumber(arg[2]), tonumber(arg[3])
for line in io.lines() do
  local p = assert(tonumber(line))
  assert(p >= 0 and p <= 1)
  if start then p = start + (finish - start) * p end
  io.write(string.format("%.17g\n", easing(p)))
end
"""


def digest(contents):
    return hashlib.sha256(contents).hexdigest()


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def write_json(path, value):
    path.write_bytes(json_bytes(value) + b"\n")


def decode_lines(output):
    values = [float(line) for line in output.splitlines()]
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite native result")
    return values


def encode_points(points):
    return "".join(f"{p:.17g}\n" for p in points).encode()


def sandbox_mounts(executable):
    mounts = ["--ro-bind", str(executable), "/runtime", "--tmpfs", "/tmp", "--dev", "/dev"]
    for directory in ("/lib", "/lib64", "/usr/share/nodejs"):
        if Path(directory).exists():
            mounts += ["--ro-bind", directory, directory]
    return mounts


def run_guest(mounts, argv, stdin):
    status, stdout, stderr, _ = invoke(mounts, argv, cwd="/tmp", stdin=stdin, seconds=12, memory_mb=1792)
    if status:
        raise VerificationError(stderr.decode(errors="replace")[-1400:])
    return stdout


def run_stage(action, **payload):
    mounts = sandbox_mounts(Path("/usr/bin/node").resolve(strict=True))
    for file in ("node_modules/acorn", "tools/lm_pseudo/core.mjs", "tools/universal_ir/flux.mjs"):
        mounts += ["--ro-bind", str(ROOT / file), "/app/" + file]
    command = ["/runtime", "--jitless", "--no-global-search-paths", "--max-old-space-size=96", "/app/tools/universal_ir/flux.mjs"]
    return json.loads(run_guest(mounts, command, json_bytes({"action": action, **payload})))


def run_lua(executable, runner, curve, points, interval=()):
    mounts = sandbox_mounts(executable)
    mounts += ["--ro-bind", str(SOURCE), "/flux.lua", "--ro-bind", str(runner), "/runner.lua"]
    command = ["/runtime", "/runner.lua", curve + MODE, *map(str, interval)]
    return decode_lines(run_guest(mounts, command, encode_points(points)))


def compile_c(source, out_dir, name):
    compiler = Path(shutil.which("cc")).resolve(strict=True)
    mounts = ["--ro-bind", "/usr", "/usr", "--ro-bind", "/etc/alternatives", "/etc/alternatives",
              "--tmpfs", "/tmp", "--dev", "/dev",
              "--ro-bind", str(source), "/input.c", "--bind", str(out_dir), "/out"]
    for directory in ("/lib", "/lib64"):
        if Path(directory).exists():
            mounts += ["--ro-bind", directory, directory]
    binary = out_dir / name
    run_guest(mounts, [str(compiler), "-std=c17", "-O2", "-ffp-contract=off", "-static",
                       "/input.c", "-o", "/out/" + name, "-lm"], b"")
    if not binary.is_file() or binary.read_bytes()[:4] != b"\x7fELF":
        raise VerificationError("Missing compiled ELF backend")
    return binary


def run_c(binary, points):
    # This runtime sandbox only sees the ELF and a scratch directory.
    mounts = ["--ro-bind", str(binary), "/ease", "--tmpfs", "/tmp", "--dev", "/dev"]
    return decode_lines(run_guest(mounts, ["/ease"], encode_points(points)))


def errors(actual, expected):
    if len(actual) != len(expected):
        raise ValueError("Flux response count mismatch")
    different = [index for index, (a, b) in enumerate(zip(actual, expected))
                 if not math.isclose(a, b, rel_tol=MAX_REL_ERROR, abs_tol=MAX_ABS_ERROR)]
    return {"mismatch_indices": different, "max_abs_error": max(abs(a - b) for a, b in zip(actual, expected))}


def require_equal(actual, expected, boundary):
    result = errors(actual, expected)
    if result["mismatch_indices"]:
        raise ValueError(f"{boundary}: {result}")
    return result


def require_different(actual, expected, boundary):
    result = errors(actual, expected)
    if not result["mismatch_indices"]:
        raise ValueError(f"{boundary} did not discriminate")
    return result


def restored(path, points):
    return run_stage("apply", ir=json.loads(path.read_bytes()), points=points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/grand-flux-composition")
    parser.add_argument("--lua", type=Path, default=Path(shutil.which("lua") or "/usr/bin/lua"))
    args = parser.parse_args()
    args.output = args.output.resolve()
    exe = args.lua.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if digest(SOURCE.read_bytes()) != PINS["sha256"] or digest(NOTICE.read_bytes()) != PINS["license_sha256"]:
        raise ValueError("Flux source or notice failed provenance verification")
    source = SOURCE.read_text()
    points = PUBLIC + HIDDEN
    report = {
        "upstream": PINS, "lua": run_guest(sandbox_mounts(exe), ["/runtime", "-v"], b"").decode().strip(),
        "compiler": subprocess.check_output(["cc", "--version"], text=True).splitlines()[0],
        "public_progress": PUBLIC, "hidden_progress": HIDDEN,
        "edit": {"start": START, "end": END},
        "comparison_tolerances": {"absolute": MAX_ABS_ERROR, "relative": MAX_REL_ERROR},
        "lineages": {}, "mutations": {},
    }
    with TemporaryDirectory(prefix="flux-lineage-") as directory:
        scratch = Path(directory)
        runner = scratch / "runner.lua"
        runner.write_text(LUA_RUNNER)
        for curve in ("quad", "elastic"):
            family = curve + MODE
            native = run_lua(exe, runner, curve, points)
            edited_native = run_lua(exe, runner, curve, points, (START, END))
            lower_file = args.output / f"{family}.pseudo.json"
            write_json(lower_file, run_stage("lower", source=source, curve=curve, mode=MODE))
            original = require_equal(restored(lower_file, points), native, family + " original IR")
            ir_file = args.output / f"{family}-retimed.pseudo.json"
            write_json(ir_file, run_stage("retime", ir=json.loads(lower_file.read_bytes()), start=START, end=END))
            edited = require_equal(restored(ir_file, points), edited_native, family + " restored edited IR")
            distinguishes_edit = require_different(native, edited_native, family + " application edit")
            c_file = args.output / f"{family}-retimed.c"
            c_file.write_text(run_stage("emit", ir=json.loads(ir_file.read_bytes())))
            binary = compile_c(c_file, scratch, family)
            backend = require_equal(run_c(binary, points), edited_native, family + " independent C")
            report["lineages"][family] = {
                "original_ir_sha256": digest(lower_file.read_bytes()), "edited_ir_sha256": digest(ir_file.read_bytes()),
                "backend_source_sha256": digest(c_file.read_bytes()), "backend_elf_sha256": digest(binary.read_bytes()),
                "native_original": native, "native_retimed": edited_native, "original_comparison": original,
                "restored_comparison": edited, "backend_comparison": backend, "edit_disagreement": distinguishes_edit,
            }
            if curve == "quad":
                oracle = native
                edited_oracle = edited_native
                quad_ir = ir_file
                quad_source = c_file

        # A real sibling Flux curve matches every public knot and fails fresh inputs.
        replaced = run_stage("lower", source=source, curve="cubic", mode=MODE)
        sibling = run_stage("apply", ir=replaced, points=points)
        require_equal(sibling, run_lua(exe, runner, "cubic", points), "actual sibling curve")
        report["mutations"]["real_sibling_curve"] = {
            "public": require_equal(sibling[:len(PUBLIC)], oracle[:len(PUBLIC)], "public knot alias"),
            "hidden": require_different(sibling[len(PUBLIC):], oracle[len(PUBLIC):], "hidden knot alias"),
        }
        changed_ir = run_stage("retime", ir=json.loads((args.output / "quadinout.pseudo.json").read_bytes()),
                               start=START + 0.05, end=END)
        changed = run_stage("apply", ir=changed_ir, points=points)
        report["mutations"]["changed_ir_interval"] = require_different(changed, edited_oracle, "changed affine binding")
        changed_c_path = scratch / "changed.c"
        changed_c = quad_source.read_text().replace("double result = ease(progress);", "double result = -ease(progress);")
        if changed_c == quad_source.read_text():
            raise ValueError("Mutation did not change emitted C")
        changed_c_path.write_text(changed_c)
        changed_bin = compile_c(changed_c_path, scratch, "changed")
        report["mutations"]["emitted_backend_negated"] = require_different(run_c(changed_bin, points), edited_oracle, "changed emitted backend")
        unqualified = json.loads(quad_ir.read_bytes())
        unqualified["body"][0]["value"]["value"]["body"]["body"][0]["value"]["op"] = "alien_operator"
        try:
            run_stage("emit", ir=unqualified)
        except VerificationError as error:
            if "Unqualified operation for Flux C backend: alien_operator" not in str(error):
                raise
            report["mutations"]["unknown_ir_operator"] = "rejected before backend source emission"
        else:
            raise ValueError("C backend accepted an unsupported IR node")

    write_json(args.output / "report.json", report)
    print(json.dumps({tag: len(points) for tag in report["lineages"]}, indent=2))


if __name__ == "__main__":
    main()
