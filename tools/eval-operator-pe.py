#!/usr/bin/env python3
"""Verify standalone residuals and measure paired executions from two OSS consumers."""

import argparse
import ast
from dataclasses import dataclass
import fcntl
from functools import cache
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
from statistics import median
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from tinker_multimodal.repo_snapshot import snapshot
from tinker_multimodal.transform_cli import invoke
from wave36_algorithms_codecs_geometry import semantic_json_equal
from wave52_natural_parallel import QUERY

PYTHON = Path("/usr/bin/python3").resolve()
JQ = Path("/usr/bin/jq")
STRACE = Path("/usr/bin/strace")
STDLIB = Path("/usr/lib") / PYTHON.name
VENDOR = Path("/usr/lib/python3/dist-packages")
COMPILER = Path(__file__).with_name("specialize-operator.py")
JSON_REV = "322063822f66533bb81ef8e938fd07e5f6394917"
NATVIS_PATH = "tools/generate_natvis/nlohmann_json.natvis.j2"
NATVIS_ORACLE = """
import hashlib
import json
import jinja2
import sys

env = jinja2.Environment(autoescape=True, trim_blocks=True,
                         lstrip_blocks=True, keep_trailing_newline=True)
with open('/program/template.j2', encoding='utf-8') as file:
    template = env.from_string(file.read())
for line in sys.stdin:
    value = template.render(namespaces=json.loads(line))
    with open('result.natvis', 'w', encoding='utf-8') as output:
        output.write(value)
    print(json.dumps(hashlib.sha256(value.encode()).hexdigest()), flush=True)
"""


@dataclass(frozen=True)
class Program:
    binary: Path
    args: tuple[str, ...]
    files: Path
    vendor: bool = False


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def git_blob(path, revision, file):
    return subprocess.check_output(["git", "-C", str(path), "show", f"{revision}:{file}"])


@cache
def elf_mounts(binary):
    paths = {binary}
    dependencies = subprocess.check_output(["ldd", str(binary)], text=True)
    for line in dependencies.splitlines():
        if "not found" in line:
            raise RuntimeError(f"Missing dependency for {binary}: {line}")
        match = re.search(r"(/\S+) \(0x[0-9a-f]+\)", line)
        if match:
            paths.add(Path(match[1]))
    return [(path.resolve(), path) for path in sorted(paths)]


def execute(program, inputs, writable=False, trace=False):
    mounts = list(elf_mounts(program.binary))
    mounts.append((program.files, Path("/program")))
    if program.binary == PYTHON:
        mounts.append((STDLIB, STDLIB))
    if program.vendor:
        mounts.extend((VENDOR / name, Path("/vendor") / name) for name in ("jinja2", "markupsafe"))
    if trace:
        mounts += [pair for pair in elf_mounts(STRACE) if pair not in mounts]
    command = [str(program.binary), *program.args]
    if trace:
        command = [str(STRACE), "-f", "-qq", "-yy", "-s", "1024", "-e", "trace=open,openat,openat2", *command]
    namespace = ["--tmpfs", "/tmp", "--dev", "/dev"]
    for source, target in mounts:
        namespace += ["--ro-bind", str(source), str(target)]
    env = {"PYTHONDONTWRITEBYTECODE": "1", "LC_ALL": "C"}
    if program.vendor:
        env["PYTHONPATH"] = "/vendor"
    with tempfile.TemporaryDirectory(prefix="lm-operator-pe-world-") as work:
        root = Path(work)
        namespace += ["--bind" if writable else "--ro-bind", str(root), "/world"]
        initial = snapshot(root)
        status, stdout, stderr, elapsed = invoke(
            namespace, command, cwd="/world", stdin=b"".join(encode(item) + b"\n" for item in inputs),
            env=env, seconds=20,
        )
        if status:
            raise ValueError(f"{program.binary.name} exited {status}: {stderr.decode(errors='replace')[-1000:]}")
        final = snapshot(root)
        result = ((root / "result.natvis").read_bytes() if (root / "result.natvis").exists() else None)
        closure = None
        if trace:
            opened = set()
            for line in stderr.decode(errors="replace").splitlines():
                if "O_RDONLY" not in line or not re.search(r"= \d+(?:<[^>]+>)?$", line):
                    continue
                pathname = re.search(r'"(/[^"]+)"', line)
                if pathname:
                    opened.add(Path(pathname[1]))
            opened.add(program.binary)
            resolved = {}
            for guest in opened:
                for source, target in mounts:
                    if guest == target or target in guest.parents:
                        candidate = (source / guest.relative_to(target)).resolve()
                        if candidate.is_file():
                            resolved[candidate] = str(guest)
                        break
            closure = {"unique_files": len(resolved),
                       "bytes": sum(path.stat().st_size for path in resolved),
                       "file_sha256": {resolved[path]: sha(path.read_bytes()) for path in sorted(resolved)}}
        return stdout, initial, final, result, round(elapsed, 9), closure


def compiler_program(root, vendor):
    compiler_dir = root / "compiler"
    compiler_dir.mkdir()
    (compiler_dir / "specialize.py").write_bytes(COMPILER.read_bytes())
    return Program(PYTHON, ("-S", "/program/specialize.py"), compiler_dir, vendor)


def specialize(compiler, kind, static):
    source, initial, final, effect, elapsed, _ = execute(compiler, [{"kind": kind, "static": static}])
    if initial != final or effect is not None:
        raise ValueError("Specialization wrote to the runtime world")
    return source, elapsed


def admit_residual(source, static):
    text = source.decode()
    if static in text or "{%" in text or "{{" in text:
        raise ValueError("Residual retains unspecialized static input")
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import) and any(name.name not in {"json", "sys", "hashlib"} for name in node.names):
            raise ValueError("Residual imports a parser, policy engine or process launcher")
        if isinstance(node, (ast.ImportFrom, ast.Attribute)) and (
            isinstance(node, ast.ImportFrom) or node.attr in {"system", "exec", "eval", "Popen"}
        ):
            raise ValueError("Residual contains unsupported runtime dispatch")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {
            "exec", "eval", "compile", "__import__",
        }:
            raise ValueError("Residual evaluates program text")


def make_programs(kind, root, static, residual):
    reference, target = root / "reference", root / "residual"
    reference.mkdir()
    target.mkdir()
    (target / "residual.py").write_bytes(residual)
    candidate = Program(PYTHON, ("-S", "/program/residual.py"), target)
    if kind == "jq":
        (reference / "filter.jq").write_text(f"[{static.strip()}]\n")
        return Program(JQ, ("-Mc", "--unbuffered", "-f", "/program/filter.jq"), reference), candidate
    (reference / "reference.py").write_text(NATVIS_ORACLE)
    (reference / "template.j2").write_text(static)
    return Program(PYTHON, ("-S", "/program/reference.py"), reference, vendor=True), candidate


def observations(result):
    stdout, initial, final, file, _, _ = result
    return tuple(json.loads(line) for line in stdout.splitlines()), initial, final, file


def equivalent(first, second):
    return first[1:] == second[1:] and semantic_json_equal(list(first[0]), list(second[0]), float_tol=0.0)


def paired(reference, residual, inputs, writable, rng):
    order = [("reference", reference), ("residual", residual)]
    rng.shuffle(order)
    out = {key: execute(program, inputs, writable=writable) for key, program in order}
    if not equivalent(observations(out["reference"]), observations(out["residual"])):
        raise ValueError("Independent residual execution changed semantic output or final world")
    return out, [key for key, _ in order]


def timing(samples, divisor, specialization):
    seconds = [[pair[0] / divisor, pair[1] / divisor] for pair in samples]
    saving = median(a - b for a, b in seconds)
    return {
        "paired_samples_seconds_per_call": seconds,
        "reference_median_seconds": median(a for a, _ in seconds),
        "residual_median_seconds": median(b for _, b in seconds),
        "median_paired_speedup": median(a / b for a, b in seconds),
        "break_even_calls": math.ceil(specialization / saving) if saving > 0 else None,
    }


def pinned_cases(kind, runs):
    if kind == "jq":
        baseline = runs / "wave52-natural-parallel"
        provenance = json.loads((baseline / "manifest.json").read_text())["provenance"]
        raw = (baseline / "source.json").read_bytes()
        if sha(raw) != provenance["data_sha256"] or sha(JQ.read_bytes()) != provenance["toolchain"]["jq_binary_sha256"]:
            raise ValueError("Wave52 source or pinned jq binary changed")
        rows = json.loads(raw)
        matching = [row for row in rows if row["dim"] == 1]
        other = [row for row in rows if row["dim"] != 1]
        cases = [matching[i::3] + other[i::6] for i in range(3)] + [other[3::6]]
        return QUERY, QUERY.replace(".dim == 1", ".dim == 2"), cases, {
            "engine": provenance["implementations"]["jq"], "dataset_sha256": sha(raw),
            "dataset_revision": provenance["data_revision"], "dataset_path": provenance["data_file"],
            "dataset_license": provenance["data_license_basis"],
        }
    repo = runs / "transform-sources" / "json"
    raw = git_blob(repo, JSON_REV, NATVIS_PATH)
    header_path = "include/nlohmann/detail/abi_macros.hpp"
    header = git_blob(repo, JSON_REV, header_path)
    with tempfile.TemporaryDirectory(prefix="lm-natvis-abi-") as work:
        programs = Path(work)
        macros = programs / header_path
        macros.parent.mkdir(parents=True)
        macros.write_bytes(header)
        generator = git_blob(repo, JSON_REV, "tools/generate_natvis/generate_natvis.py")
        (programs / "generate_natvis.py").write_bytes(generator)
        (programs / "abi.py").write_text(
            "import jinja2\nimport json\nfrom generate_natvis import abi_info\n"
            "print(json.dumps([abi_info('/program'), jinja2.__version__]))\n"
        )
        command = Program(PYTHON, ("-S", "/program/abi.py"), programs, vendor=True)
        (tag_metadata, release), engine_version = json.loads(execute(command, [])[0])
        tags = [entry[0] for entry in tag_metadata]
        version = release.replace(".", "_")
    if len(tags) < 3:
        raise ValueError("Expected varied upstream ABI tags")
    suffixes = [("",), *[(tag,) for tag in tags], *list(itertools.combinations(tags, 2))]
    namespaces = [f"nlohmann::json_abi{''.join(parts)}" for parts in suffixes]
    cases = [["nlohmann", *namespaces[i::3], *[name + "_v" + version for name in namespaces[i::3]]]
             for i in range(3)]
    cases.append([name + "_v" + version for name in namespaces[-3:]])
    template = raw.decode()
    tampered = template.replace("'detail::json_default_base'", "'detail::json_default_base_v2'")
    if tampered == template:
        raise ValueError("Static control could not alter pinned template")
    return template, tampered, cases, {
        "repo": "nlohmann/json", "commit": JSON_REV, "source_path": NATVIS_PATH,
        "template_sha256": sha(raw), "header_sha256": sha(header), "generator_sha256": sha(generator),
        "abi_tags": tags, "version": version, "template_engine": f"Jinja {engine_version}", "license": "MIT",
    }


def measure(kind, runs, output, repeats):
    static, tampered, cases, provenance = pinned_cases(kind, runs)
    rng = random.Random(20261204)
    writable = kind == "natvis"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lm-operator-pe-") as work:
        root = Path(work)
        compiler = compiler_program(root, writable)
        residual, specialization = specialize(compiler, kind, static)
        admit_residual(residual, static)
        reference, target = make_programs(kind, root, static, residual)
        altered_dir = root / "tampered"
        altered_dir.mkdir()
        altered, _ = specialize(compiler, kind, tampered)
        (altered_dir / "residual.py").write_bytes(altered)
        altered_program = Program(PYTHON, target.args, altered_dir)
        wrapper = NATVIS_ORACLE.encode() if writable else (
            b"import sys\nimport subprocess\n"
            b"subprocess.run(['/usr/bin/jq', '-Mc', '-f', '/program/filter.jq'], stdin=sys.stdin, check=True)\n"
        )
        try:
            admit_residual(wrapper, static)
        except ValueError:
            wrapper_rejected = True
        else:
            raise ValueError("Engine forwarding wrapper was accepted")

        cold, warm, order, evidence, recorded = [], [], [], [], []
        for index, case in enumerate(cases):
            results, shuffled = paired(reference, target, [case], writable, rng)
            positive = observations(results["residual"])
            negative = observations(execute(altered_program, [case], writable=writable))
            changed = not equivalent(positive, negative)
            if writable and positive[1] == positive[2]:
                raise ValueError("Natvis runtime did not write the output file")
            evidence.append({
                "case": index, "dynamic_input_sha256": sha(encode(case)),
                "semantic_output_sha256": sha(encode(positive[0])), "final_world_sha256": positive[2],
                "tampered_static_rejected": changed, "output_file_sha256": sha(positive[3]) if positive[3] else None,
            })
            recorded.append(positive)
            cold.append([results["reference"][4], results["residual"][4]])
            order.append({"phase": "cold", "case": index, "order": shuffled})
        if not any(row["tampered_static_rejected"] for row in evidence):
            raise ValueError("Tampered static parameter escaped every dynamic case")
        for index, positive in enumerate(recorded):
            different = next((other for other, observation in enumerate(recorded)
                              if index != other and not equivalent(positive, observation)), None)
            if different is None:
                raise ValueError("No distinguishable dynamic input substitution")
            evidence[index]["wrong_dynamic_substitution_rejected"] = different
        for index in range(repeats):
            case = cases[index % len(cases)]
            results, shuffled = paired(reference, target, [case], writable, rng)
            cold.append([results["reference"][4], results["residual"][4]])
            order.append({"phase": "cold", "case": index % len(cases), "order": shuffled})
            batch = cases * 3
            rng.shuffle(batch)
            results, shuffled = paired(reference, target, batch, writable, rng)
            warm.append([results["reference"][4], results["residual"][4]])
            order.append({"phase": "warm", "batch_sha256": sha(encode(batch)), "order": shuffled})

        footprint = {name: execute(program, [cases[0]], writable=writable, trace=True)[5]
                     for name, program in (("reference", reference), ("residual", target))}
        required_reference = "jinja2" if writable else "libjq"
        if not any(required_reference in path for path in footprint["reference"]["file_sha256"]):
            raise ValueError("Reference dependency trace missed the original runtime")
        if any("jinja2" in path or "libjq" in path or path.endswith("/jq")
               for path in footprint["residual"]["file_sha256"]):
            raise ValueError("Residual unexpectedly touched its original engine")
        for case_index, case in enumerate(cases):
            (output / f"dynamic-{case_index}.json").write_bytes(encode(case) + b"\n")
        (output / "residual.py").write_bytes(residual)
        reference_copy = output / "reference"
        reference_copy.mkdir(exist_ok=True)
        for file in reference.files.iterdir():
            (reference_copy / file.name).write_bytes(file.read_bytes())
        if writable:
            license_text = git_blob(runs / "transform-sources" / "json", JSON_REV, "LICENSE.MIT")
            (output / "LICENSE.MIT").write_bytes(license_text)
            provenance["license_sha256"] = sha(license_text)
        return {
            "operator": kind, "provenance": provenance, "original_static_bytes": len(static.encode()),
            "reference_entry_and_static_bytes": sum(file.stat().st_size for file in reference.files.iterdir()),
            "residual_source_bytes": len(residual), "residual_sha256": sha(residual),
            "observed_runtime_read_footprint": footprint,
            "specialization_seconds": specialization, "readonly_specialization_passed": True,
            "wrapper_rejected": wrapper_rejected, "qualified_dynamic_inputs": len(cases),
            "dynamic_cases": evidence, "execution_orders": order,
            "cold_fresh_process": timing(cold, 1, specialization),
            "warm_batch": timing(warm, len(cases) * 3, specialization),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected at least one paired warm-batch repetition")
    args.output.mkdir(parents=True, exist_ok=True)
    reports, failures = {}, {}
    with (args.output / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for kind in ("jq", "natvis"):
            try:
                reports[kind] = measure(kind, args.runs, args.output / kind, args.repeats)
                print(f"{kind}: {reports[kind]['qualified_dynamic_inputs']} fresh dynamic inputs verified", flush=True)
            except Exception as error:
                failures[kind] = f"{type(error).__name__}: {error}"
                print(f"{kind}: {failures[kind]}", flush=True)
            manifest = args.output / "manifest.json"
            pending = manifest.with_suffix(".tmp")
            pending.write_text(json.dumps({"reports": reports, "failures": failures}, indent=2) + "\n")
            pending.replace(manifest)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
