"""Qualify frozen GNU M4 libraries on pinned Autoconf conformance programs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import stat
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

REPO = "https://github.com/autotools-mirror/autoconf"
PIN = "6199cff2909e0ac84c9391aa49ed097d6a33268d"
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
SUGAR = "m4sugar/m4sugar.m4"
SHELL = "m4sugar/m4sh.m4"
FOREACH = "m4sugar/foreach.m4"
SHELLS = {
    "mkdir": ("AS@&t@_MKDIR_P", "train", [{}, {"a": "obstruction"}, {"a/b/c": None}]),
    "reexec": ("No extra re-exec with CONFIG_SHELL", "train", [{}, {"ok": "preexisting\n"}]),
    "catfile": ("AS@&t@_SET_CATFILE", "train", [{}]),
    "version": ("AS@&t@_VERSION_COMPARE", "dev", [{}]),
    "functions": ("Functions Support", "dev", [{}]),
}
SUGARS = {
    "stack": ("m4@&t@_stack", "train"),
    "cond": ("m4@&t@_cond", "train"),
    "split": ("m4@&t@_split", "train"),
    "compare": ("m4@&t@_version_compare", "dev"),
    "join": ("m4@&t@_join", "dev"),
}


def digest(raw):
    return sha256(raw).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode()


def command(argv, cwd=None, *, check=True):
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "TZ": "UTC", "HOME": "/tmp"}
    return subprocess.run(argv, cwd=cwd, env=env, capture_output=True, timeout=60, check=check, umask=0o22)


def checkout(source):
    if not (source / ".git").exists():
        source.mkdir(parents=True, exist_ok=True)
        command(["git", "init", "-q", source])
    if command(["git", "-C", source, "cat-file", "-e", PIN + "^{commit}"], check=False).returncode:
        command(["git", "-C", source, "fetch", "-q", "--depth=1", REPO, PIN])

    def pinned(file):
        return command(["git", "-C", source, "show", PIN + ":" + file]).stdout

    return pinned


def bracket_at(raw, start):
    """Read one balanced Autotest square-quoted argument and its end."""
    if raw[start] != "[":
        raise ValueError("unquoted Autotest argument")
    depth = 1
    for end in range(start + 1, len(raw)):
        if raw[end] == "[":
            depth += 1
        elif raw[end] == "]":
            depth -= 1
            if depth == 0:
                return raw[start + 1:end], end + 1
    raise ValueError("unclosed Autotest argument")


def fixture(text, test, macro, *, filename=False):
    begin = f"AT_SETUP([{test}])"
    [_, tail] = text.split(begin, 1)
    body = tail.split("AT_CLEANUP", 1)[0]
    start = body.index(macro + "(") + len(macro + "(")
    if filename:
        _, end = bracket_at(body, start)
        start = body.index("[", end)
    while body[start].isspace():
        start += 1
    argument, tail = bracket_at(body, start)
    if not argument.startswith("[") or not argument.endswith("]"):
        raise ValueError(f"{test}: expected a literal double-quoted fixture")
    return argument[1:-1].encode(), body[tail:]


def write(root, relative, raw):
    file = root / relative
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(raw)


def prepare(pinned, libraries):
    files = {f"lib/{name}": pinned("lib/" + name) for name in (SUGAR, SHELL, FOREACH)}
    template = pinned("lib/version.in").decode()
    substitutions = {
        "configure_input": "lib/version.m4.  Generated from version.in by configure.",
        "PACKAGE_NAME": "GNU Autoconf", "PACKAGE_TARNAME": "autoconf", "PACKAGE_VERSION": "2.72",
        "PACKAGE_STRING": "GNU Autoconf 2.72", "PACKAGE_BUGREPORT": "bug-autoconf@gnu.org",
        "PACKAGE_URL": "https://www.gnu.org/software/autoconf/", "RELEASE_YEAR": "2023",
    }
    version = re.sub(r"@([A-Za-z_]+)@", lambda match: substitutions[match[1]], template)
    files["lib/version.m4"] = version.encode()
    for path, raw in files.items():
        write(libraries, path, raw)
    return {path: digest(raw) for path, raw in files.items()}


def freeze(libraries, out):
    snapshots = {}
    for family, modules in (("sugar", (SUGAR,)), ("shell", (SUGAR, SHELL)), ("wrong-empty", ())):
        root = out / family
        root.mkdir(exist_ok=True)
        artifact = root / "state.m4f"
        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            staged = work / "state.m4f"
            start = perf_counter_ns()
            process = command(["m4", "-I", str(libraries / "lib"),
                               *[libraries / "lib" / m for m in modules],
                               "-F", staged], work, check=False)
            elapsed = perf_counter_ns() - start
            # The target directory sees no guest source or inputs.
            if process.returncode or process.stdout or process.stderr or sorted(work.iterdir()) != [staged]:
                raise ValueError(f"unexpected compile-time effects for {family}: {process.stderr!r}")
            shutil.copyfile(staged, artifact)
        snapshots[family] = {
            "file": str(artifact.relative_to(out)), "sha256": digest(artifact.read_bytes()),
            "residual_bytes": artifact.stat().st_size,
            "static_source_bytes": sum((libraries / "lib" / m).stat().st_size for m in modules)
            + ((libraries / "lib/version.m4").stat().st_size if modules else 0),
            "specialization_ns": elapsed,
        }
    return snapshots


def expand(work, definitions, includes, fixture_name):
    start = perf_counter_ns()
    run = command(["autom4te", "--no-cache", "-I", includes, "-o", "-", *definitions, fixture_name],
                  work, check=False)
    return {
        "status": run.returncode, "stdout": run.stdout.decode(), "stderr": run.stderr.decode(),
    }, perf_counter_ns() - start


def shell(world, script):
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        write(root, "script", script.encode())
        (root / "script").chmod(0o755)
        for path, data in world.items():
            entry = root / path
            if data is None:
                entry.mkdir(parents=True, exist_ok=True)
            else:
                write(root, path, data.encode())
        # Preserve the seeded file modes independently of the caller's umask.
        for entry in root.rglob("*"):
            if entry != root / "script":
                entry.chmod(0o775 if entry.is_dir() else 0o664)
        mounts = [argument for path in ("/usr", "/bin", "/lib", "/lib64", "/etc/alternatives") if Path(path).exists()
                  for argument in ("--ro-bind", path, path)]
        argv = ["bwrap", "--unshare-all", "--die-with-parent", "--clearenv", *mounts, "--proc", "/proc",
                "--dev", "/dev", "--tmpfs", "/tmp", "--bind", root, "/work", "--chdir", "/work",
                "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "LC_ALL", "C", "--setenv", "TZ", "UTC",
                "--setenv", "HOME", "/tmp", "--", "/bin/sh", "./script"]
        run = command(argv, check=False)
        if run.stderr.startswith(b"bwrap:"):
            raise ValueError(f"native shell worker unavailable: {run.stderr!r}")
        if (root / "script").read_bytes() != script.encode():
            raise ValueError("the candidate modified its input script")
        tree = {}
        # The emitted script is compared separately before execution.
        for path in sorted(root.rglob("*")):
            name = path.relative_to(root).as_posix()
            if name == "script":
                continue
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                tree[name] = {"kind": "directory", "mode": stat.S_IMODE(mode)}
            elif stat.S_ISREG(mode):
                raw = path.read_bytes()
                tree[name] = {"kind": "file", "mode": stat.S_IMODE(mode), "sha256": digest(raw),
                              "text": raw.decode()}
            else:
                raise ValueError(f"unexpected filesystem entry {name}")
        return {"status": run.returncode, "stdout": run.stdout.decode(), "stderr": run.stderr.decode(), "tree": tree}


def compare(family, key, guest, worlds, expected, libraries, support, out, snaps, repeat):
    filename = "input.as" if family == "shell" else "input.m4"
    source_names = (SUGAR, SHELL) if family == "shell" else (SUGAR,)
    report = {"guest_sha256": digest(guest), "worlds": []}
    with TemporaryDirectory() as temporary:
        work = Path(temporary)
        write(work, filename, guest)
        plans = [
            ("native", [libraries / "lib" / name for name in source_names], libraries / "lib"),
            ("residual", [out / snaps[family]["file"]], support),
        ]
        times = {key: [] for key, *_ in plans}
        baseline = None
        for index in range(repeat):
            paired = plans if index % 2 == 0 else plans[::-1]
            for label, modules, includes in paired:
                value, elapsed = expand(work, modules, includes, filename)
                if value["status"] or (family == "shell" and value["stderr"]):
                    raise ValueError(f"{key} rejected by {label}: {value['stderr']}")
                if baseline is not None and value != baseline:
                    raise ValueError(f"{key}: expanded output differs")
                baseline = value
                times[label].append(elapsed)
        wrong_family = "sugar" if family == "shell" else "wrong-empty"
        wrong, _ = expand(work, [out / snaps[wrong_family]["file"]], support, filename)
        if wrong == baseline:
            raise ValueError(f"{key}: wrong static library passed")
        report.update(
            timed_runs_ns=times, native_median_ns=median(times["native"]), target_median_ns=median(times["residual"]),
            emitted_bytes=len(baseline["stdout"].encode()), emitted_sha256=digest(baseline["stdout"].encode()),
            wrong_snapshot_status=wrong["status"], wrong_snapshot_rejected=True,
        )
        if expected is not None and any(baseline[stream] != answer for stream, answer in expected.items()):
            raise ValueError(f"{key}: native output differs from authored expectation")
        if family == "sugar":
            report["expansion"] = baseline
        if family == "shell":
            original, _ = expand(work, plans[0][1], plans[0][2], filename)
            for world in worlds:
                native_world = shell(world, original["stdout"])
                residual_world = shell(world, baseline["stdout"])
                if native_world != residual_world:
                    raise ValueError(f"{key}: native shell worlds differ")
                expected_status = 1 if key == "mkdir" and world.get("a") == "obstruction" else 0
                if native_world["status"] != expected_status:
                    raise ValueError(f"{key}: native fixture failed its expected status: {native_world['stderr']}")
                report["worlds"].append({"input": world, "observation": native_world})
    return report, baseline["stdout"]


def load_cases(pinned, failures):
    sources = {"shell": "tests/m4sh.at", "sugar": "tests/m4sugar.at"}
    for family, definitions in (("shell", SHELLS), ("sugar", SUGARS)):
        source = sources[family]
        text = pinned(source).decode()
        for key, pattern in definitions.items():
            test, split, *worlds = pattern
            try:
                if family == "shell":
                    guest, _ = fixture(text, test, "AT_DATA_M4SH", filename=True)
                    yield family, key, split, source, guest, worlds[0], None
                else:
                    guest, rest = fixture(text, test, "AT_CHECK_M4SUGAR_TEXT")
                    target, stop = bracket_at(rest, rest.index("["))
                    if not target.startswith("[") or not target.endswith("]"):
                        raise ValueError("expected a fully literal upstream expected result")
                    diagnostics = ""
                    tail = rest[stop:].lstrip()
                    if tail.startswith(","):
                        value, _ = bracket_at(tail, tail.index("["))
                        if value:
                            if not value.startswith("[") or not value.endswith("]"):
                                raise ValueError("expected literal upstream diagnostics")
                            diagnostics = value[1:-1]
                    program = b"m4_init\nm4_divert_push([])[]dnl\n" + guest + b"[]dnl\nm4_divert_pop([])\n"
                    expected = {"stdout": target[1:-1].replace("@&t@", ""), "stderr": diagnostics}
                    yield family, key, split, source, program, [], expected
            except (ValueError, IndexError) as error:
                failures[f"{family}/{key}"] = str(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/futamura-m4"))
    parser.add_argument("--checkout", type=Path, default=Path("runs/futamura-m4-source/autoconf"))
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pinned = checkout(args.checkout.resolve())
    files = prepare(pinned, out / "source")
    support = out / "runtime"
    write(support, FOREACH, pinned("lib/" + FOREACH))
    notices = {name: pinned(name) for name in ("COPYINGv3", "COPYING.EXCEPTION")}
    for name, body in notices.items():
        write(out, "notices/" + name, body)
    snapshots = freeze(out / "source", out)
    report = {
        "oss_url": REPO, "oss_commit": PIN, "source_files_sha256": files,
        "notice_sha256": {name: digest(raw) for name, raw in notices.items()},
        "m4": command(["m4", "--version"]).stdout.decode().splitlines()[0],
        "autom4te": command(["autom4te", "--version"]).stdout.decode().splitlines()[0],
        "snapshots": snapshots, "cases": {}, "failures": {},
    }
    for family, key, split, src, program, worlds, expected in load_cases(pinned, report["failures"]):
        label = f"{family}/{key}"
        try:
            proof, emitted = compare(family, key, program, worlds, expected, out / "source", support,
                                     out, snapshots, args.repeat)
            proof.update(family=family, split=split, upstream_guest_path=src, upstream_guest_sha256=digest(pinned(src)))
            report["cases"][label] = proof
            write(out, f"{label}/input", program)
            write(out, f"{label}/emitted", emitted.encode())
            print(f"{label}: {len(worlds)} shell worlds", flush=True)
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            report["failures"][label] = str(error)
            print(f"{label}: {error}", flush=True)
    if "shell/mkdir" in report["cases"] and "shell/catfile" in report["cases"]:
        reference = report["cases"]["shell/mkdir"]["worlds"][0]
        wrong = shell(reference["input"], (out / "shell/catfile/emitted").read_text())
        expected = reference["observation"]
        if wrong["status"] != expected["status"] or wrong["tree"] == expected["tree"]:
            raise ValueError("the wrong shell target did not isolate the filesystem effect boundary")
        report["wrong_guest_control"] = {"reference": "shell/mkdir", "substitution": "shell/catfile",
                                        "return_matches": True, "tree_matches": False}
    write(out, "observed.json", json_bytes(report))
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
