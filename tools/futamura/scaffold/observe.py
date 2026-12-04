"""Execute one native or specialized scaffold and observe its final world."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import stat
import sys
import tempfile
from time import perf_counter_ns

from cookiecutter.generate import generate_files
from jinja2 import Environment


def tree(root):
    result = {}
    for path in sorted(root.rglob("*")):
        metadata = path.lstat()
        mode = stat.S_IMODE(metadata.st_mode)
        if stat.S_ISREG(metadata.st_mode):
            body = path.read_bytes()
            result[path.relative_to(root).as_posix()] = {
                "kind": "file", "mode": mode, "bytes": len(body),
                "sha256": sha256(body).hexdigest(),
            }
        elif stat.S_ISDIR(metadata.st_mode):
            result[path.relative_to(root).as_posix()] = {"kind": "directory", "mode": mode}
        else:
            raise ValueError(f"unhandled world entry {path}")
    return result


def no_compiler(*args, **kwargs):
    raise AssertionError("specialized runtime attempted to compile a template")


def target(source, context, output):
    spec = importlib.util.spec_from_file_location("scaffold_residual", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.apply(context, output)


def native(source, context, output):
    return Path(generate_files(source, context, output, accept_hooks=False)).name


def main():
    route, source, repeat, focus = sys.argv[1:]
    context = json.load(sys.stdin)
    duration = []
    baseline = None
    if route == "target":
        Environment.compile = no_compiler
        Environment.from_string = no_compiler
    run = {"target": target, "native": native}[route]
    for _ in range(int(repeat)):
        with tempfile.TemporaryDirectory(dir=".") as temporary:
            output = Path(temporary).resolve()
            start = perf_counter_ns()
            value = run(source, context, output)
            duration.append(perf_counter_ns() - start)
            state = {"return": value, "tree": tree(output)}
            if focus:
                state["text"] = (output / value / focus).read_bytes().decode("utf-8")
            if baseline is not None and state != baseline:
                raise ValueError("execution changed between repetitions")
            baseline = state
    print(json.dumps({"world": baseline, "elapsed_ns": duration}, sort_keys=True))


if __name__ == "__main__":
    main()
