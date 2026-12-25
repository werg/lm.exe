"""Offline compilation and fresh-world observation for native CLI transformations."""
from __future__ import annotations

import base64
import hashlib
import math
import os
import platform
import random
from pathlib import Path, PurePosixPath
import selectors
import shutil
import signal
import stat
import statistics
import subprocess
import tempfile
import time

from . import repo_snapshot
from .repo_artifact import checkout
from . import transform_script

OUTPUT_LIMIT = 1024 * 1024


class VerificationError(ValueError):
    pass


def guest_path(value):
    p = PurePosixPath(value)
    if not p.parts or p.is_absolute() or ".." in p.parts or p.as_posix() != value or "\0" in value:
        raise VerificationError("expected a normalized relative file name")
    return value


def native_process_limit():
    # RLIMIT_NPROC is charged to the host UID (including unrelated threads).
    # Leave room for the namespace and compiler workers relative to actual usage.
    tasks = 0
    for status_file in Path("/proc").glob("[0-9]*/status"):
        try:
            status = dict(line.split(":", 1) for line in status_file.read_text().splitlines() if ":" in line)
            if int(status["Uid"].split()[0]) == os.getuid():
                tasks += int(status["Threads"])
        except (OSError, KeyError, ValueError):
            continue
    return tasks + 1024


def invoke(mounts, argv, *, cwd, stdin=b"", env=None, seconds=5, memory_mb=1024, cpu=None, process_limit=None):
    """Bound CPU, process count, output, address space and per-file size. Kill the group on failure."""
    limit = native_process_limit() if process_limit is None else process_limit
    cmd = ["prlimit", "--cpu=" + str(seconds + 1), f"--as={memory_mb*1024*1024}", "--fsize=67108864",
           "--nofile=128", f"--nproc={limit}", "--", "bwrap", "--unshare-all", "--die-with-parent",
           "--cap-drop", "ALL", "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
           "--setenv", "LANG", "C", "--setenv", "TZ", "UTC", *mounts, "--chdir", cwd]
    if cpu is not None:
        cmd[:0] = ["taskset", "--cpu-list", str(cpu)]
    for key, value in (env or {}).items():
        cmd.extend(["--setenv", key, value])
    with tempfile.TemporaryFile() as input_file:
        input_file.write(stdin)
        input_file.seek(0)
        start = time.monotonic()
        with subprocess.Popen([*cmd, "--", *argv], stdin=input_file, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, start_new_session=True,
                              env={"PATH": "/usr/bin:/bin"}) as process, selectors.DefaultSelector() as streams:
            buffers = [bytearray(), bytearray()]
            try:
                for i, stream in enumerate((process.stdout, process.stderr)):
                    streams.register(stream, selectors.EVENT_READ, i)
                while streams.get_map():
                    remaining = seconds - (time.monotonic() - start)
                    if remaining <= 0:
                        raise VerificationError("timeout")
                    for key, _ in streams.select(remaining):
                        chunk = os.read(key.fd, 65536)
                        if chunk:
                            buffers[key.data].extend(chunk)
                            if len(buffers[key.data]) > OUTPUT_LIMIT:
                                raise VerificationError("output_limit")
                        else:
                            streams.unregister(key.fileobj)
                status = process.wait(timeout=max(0.01, seconds - (time.monotonic() - start)))
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    if buffers[1].startswith((b"bwrap: ", b"prlimit: ", b"taskset: ")):
        raise VerificationError(f"runner:{status} {bytes(buffers[1][:300])!r}")
    if status < 0:
        raise VerificationError(f"signal:{status} {bytes(buffers[1][:300])!r}")
    return status, bytes(buffers[0]), bytes(buffers[1]), time.monotonic() - start


def compiler_mounts():
    sandbox = ["--ro-bind", "/usr", "/usr", "--ro-bind", "/etc/alternatives", "/etc/alternatives",
               "--tmpfs", "/tmp", "--dev", "/dev", "--proc", "/proc"]
    for name in ("bin", "lib", "lib64"):
        p = Path("/") / name
        if p.is_symlink():
            sandbox += ["--symlink", os.readlink(p), str(p)]
        elif p.exists():
            sandbox += ["--ro-bind", str(p), str(p)]
    return sandbox


def go_toolchain():
    go = shutil.which("go")
    if not go:
        raise VerificationError("Go toolchain unavailable")
    goroot = subprocess.check_output([go, "env", "GOROOT"], text=True).strip()
    env = {"CGO_ENABLED": "0", "GOROOT": "/tool/go", "GOCACHE": "/tmp/go-cache",
           "GOPROXY": "off", "GOSUMDB": "off", "GOENV": "off", "GO111MODULE": "off",
           "GOTOOLCHAIN": "local", "GOMAXPROCS": "2", "HOME": "/tmp"}
    return ["--ro-bind", goroot, "/tool/go"], env


def build_native(root, target):
    """Compile exactly the trusted build recipe. The writable build directory starts empty."""
    cmd = target["build_cmd"]
    go = bool(cmd and cmd[0] == "/tool/go/bin/go" and cmd[1:2] == ["build"])
    rust = bool(
        cmd
        and cmd[0] == "/usr/bin/rustc"
        and any("crt-static" in a for a in cmd)
        and "-o" in cmd
    )
    if not go and not rust and (not cmd or cmd[0] not in ("/usr/bin/cc", "/usr/bin/c++") or "-static" not in cmd):
        raise VerificationError("unsupported native CLI build recipe")
    sandbox = compiler_mounts()
    with tempfile.TemporaryDirectory() as tmp:
        build = Path(tmp)
        sandbox += ["--ro-bind", str(root), "/target", "--bind", tmp, "/out"]
        env = {}
        if go:
            mounts, env = go_toolchain()
            sandbox += mounts
        elif rust:
            env = {"HOME": "/tmp", "TMPDIR": "/tmp", "RAYON_NUM_THREADS": "1"}
        status, _, stderr, _ = invoke(sandbox, cmd, cwd="/target", env=env, seconds=90, memory_mb=3072)
        if status:
            raise VerificationError("build_failed:" + stderr.decode(errors="replace")[-2000:])
        program = build / "program"
        if not program.exists() or not stat.S_ISREG(program.lstat().st_mode):
            raise VerificationError("build did not produce /out/program")
        if program.stat().st_size > 64 * 1024 * 1024:
            raise VerificationError("binary_size_limit")
        return program.read_bytes()


def final_world_digest(world, case, *, manifest_out=None):
    databases = case.get("sqlite_databases", [])
    if not databases:
        return repo_snapshot.snapshot(world, manifest_out=manifest_out)
    if not isinstance(databases, list) or not all(isinstance(name, str) for name in databases):
        raise VerificationError("invalid SQLite observation paths")
    names = []
    for supplied in databases:
        name = guest_path(supplied)
        path = world / name
        if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
            raise VerificationError(f"missing regular database: {name}")
        names.append(name)
    import json
    from . import sqlite_world

    mounts, argv = transform_script.runtime("python")
    code = Path(sqlite_world.__file__)
    status, stdout, stderr, _ = invoke(
        [*mounts, "--ro-bind", str(world), "/world", "--ro-bind", str(code), "/observer.py",
         "--tmpfs", "/tmp", "--dev", "/dev"],
        [*argv, "-I", "/observer.py", *names], cwd="/world",
    )
    if status or stderr:
        raise VerificationError("independent SQLite observer failed")
    digests = json.loads(stdout)
    semantic = {name: "sqlite:" + digests[name] for name in names}
    # The independent connection already read committed WAL content and recovered hot
    # journals. Preserve the presence, type and permissions of sidecars in the tree.
    for name in names:
        for suffix in ("-shm", "-wal", "-journal"):
            rel = name + suffix
            path = world / rel
            if path.exists():
                if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
                    raise VerificationError("invalid SQLite sidecar")
                semantic[rel] = "sqlite-sidecar:" + suffix
    return repo_snapshot.snapshot(world, semantic_digests=semantic, manifest_out=manifest_out)


def observe(case, program, *, runtime=None, cpu=None, manifest_out=None, world_observer=None, seconds=5):
    """Observe the CLI streams and the complete final fixture tree on this invocation."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        world = root / "world"
        world.mkdir()
        for name in case.get("directories", []):
            (world / guest_path(name)).mkdir(parents=True, exist_ok=True)
        for name, encoded in case.get("files", {}).items():
            f = world / guest_path(name)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(base64.b64decode(encoded, validate=True))
        if "expected" not in case:
            case["initial_world_sha256"] = repo_snapshot.snapshot(world)
        mounts = ["--bind", str(world), "/world", "--dev", "/dev", "--tmpfs", "/tmp"]
        if isinstance(program, transform_script.ScriptTarget):
            mounts.extend(program.mounts)
            cmd = list(program.argv)
        elif runtime is None:
            exe = root / "program"
            exe.write_bytes(program)
            exe.chmod(0o555)
            mounts += ["--ro-bind", str(exe), "/program"]
            cmd = ["/program"]
        else:
            # Trusted source-side oracle. Its checkout and runtime mounts appear only in this namespace.
            mounts += ["--ro-bind", "/usr", "/usr", "--ro-bind", str(program), "/source"]
            for name in ("bin", "lib", "lib64"):
                path = Path("/") / name
                if path.is_symlink():
                    mounts += ["--symlink", os.readlink(path), str(path)]
                elif path.exists():
                    mounts += ["--ro-bind", str(path), str(path)]
            cmd = runtime
        if not all(isinstance(s, str) for s in case.get("argv", [])):
            raise VerificationError("invalid argv")
        sec_limit = max(1, min(60, int(math.ceil(float(seconds)))))
        status, stdout, stderr, elapsed = invoke(
            mounts, [*cmd, *case.get("argv", [])], cwd="/world",
            stdin=base64.b64decode(case.get("stdin", ""), validate=True), env=case.get("env"), cpu=cpu,
            seconds=sec_limit,
            memory_mb=1792 if isinstance(program, transform_script.ScriptTarget) else 1024)
        # Special files require a separate declared observer. Never flatten their semantics.
        for directory, dirs, names in os.walk(world):
            for name in [*dirs, *names]:
                mode = (Path(directory) / name).lstat().st_mode
                if not any(test(mode) for test in (stat.S_ISDIR, stat.S_ISREG, stat.S_ISLNK)):
                    raise VerificationError("unsupported final filesystem node")
        observation = {"exit": status, "stdout": base64.b64encode(stdout).decode(),
                       "stderr": base64.b64encode(stderr).decode(), "world_sha256": final_world_digest(world, case, manifest_out=manifest_out)}
        if world_observer is not None:
            world_observer(world)
        return observation, elapsed


def mismatches(case, actual):
    """Match the trusted observation, using exact JSON types when declared."""
    expected = case["expected"]
    diff = {k for k in actual if actual[k] != expected.get(k)}
    if case.get("stdout_codec") in ("json", "decoder-batch", "toml-test-batch"):
        from .semantic_json import observation

        value = observation(base64.b64decode(expected["stdout"], validate=True), case["stdout_codec"])
        try:
            same = value == observation(base64.b64decode(actual["stdout"], validate=True), case["stdout_codec"])
        except (ValueError, RecursionError):
            same = False
        if same:
            diff.discard("stdout")
        else:
            diff.add("stdout")
    return sorted(diff)


def verify(store, handle, cases, *, public_feedback=False, performance=None):
    if not cases:
        raise VerificationError("no independent cases supplied")
    with checkout(store, handle["artifact_id"]) as (target, root):
        if target["run_interface"]["kind"] == "pseudo_apply":
            from .pseudo_runner import verify_apply
            return verify_apply(target, root, cases, public_feedback=public_feedback)
        if target["run_interface"]["kind"] != "cli":
            raise VerificationError("this runner requires the CLI interface")
        if target["language"] in ("python", "javascript", "ruby"):
            candidate = transform_script.prepare(root, target)
            size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
            identity = {"target_tree_sha256": target["tree_sha256"], "target_bytes": size}
        else:
            candidate = build_native(root, target)
            identity = {"binary_bytes": len(candidate), "binary_sha256": hashlib.sha256(candidate).hexdigest()}
        return verify_cases(candidate, cases, public_feedback, performance, identity)


def public_world_difference(actual, expected):
    by_path = [{entry[0]: entry[1:] for entry in manifest} for manifest in (actual, expected)]
    observed, reference = by_path
    changes = []
    for path in sorted(observed.keys() | reference.keys()):
        if observed.get(path) == reference.get(path):
            continue
        def describe(entry):
            if entry is None:
                return None
            mode, kind, value = entry
            return {"kind": kind, "mode": oct(stat.S_IMODE(mode)), "value": str(value)[:96] if value is not None else None}
        changes.append({"path": path[:240], "actual": describe(observed.get(path)), "expected": describe(reference.get(path))})
        if len(changes) == 4:
            break
    return changes


def verify_cases(candidate, cases, public_feedback, performance, identity):
    durations = []
    for index, case in enumerate(cases):
        reference = case.get("public_world_manifest") if public_feedback else None
        actual_manifest = [] if reference is not None else None
        actual, elapsed = observe(case, candidate, manifest_out=actual_manifest)
        durations.append(elapsed)
        diff = mismatches(case, actual)
        if diff:
            report = {"passed": False, "reason": "semantic_mismatch", "case_index": index, "mismatch": diff}
            if public_feedback:
                details = {}
                for key in diff:
                    a, b = actual[key], case["expected"][key]
                    if key in ("stdout", "stderr"):
                        a, b = base64.b64decode(a), base64.b64decode(b)
                        if key == "stdout" and case.get("stdout_codec") in {"json", "decoder-batch", "toml-test-batch"}:
                            from .semantic_json import first_public_difference
                            details[key] = first_public_difference(a, b, case["stdout_codec"])
                            continue
                        pos = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a), len(b)))
                        if key == "stderr":
                            actual_txt = a.decode("utf-8", errors="replace")
                            expected_txt = b.decode("utf-8", errors="replace")
                            details[key] = {
                                "first_differing_byte": pos,
                                "actual_bytes": len(a),
                                "expected_bytes": len(b),
                                "actual_tail": actual_txt[-800:],
                                "expected_tail": expected_txt[-400:],
                            }
                        else:
                            a_slice = a[max(0, pos - 40) : pos + 240]
                            b_slice = b[max(0, pos - 40) : pos + 240]
                            details[key] = {
                                "first_differing_byte": pos,
                                "actual_bytes": len(a),
                                "expected_bytes": len(b),
                                "actual": a_slice.decode("utf-8", errors="replace") if b"\x00" not in a_slice else repr(a_slice),
                                "expected": b_slice.decode("utf-8", errors="replace") if b"\x00" not in b_slice else repr(b_slice),
                            }
                    else:
                        details[key] = {"actual": a, "expected": b}
                if ("world_sha256" in diff and reference is not None
                        and repo_snapshot.manifest_digest(reference) == case["expected"]["world_sha256"]):
                    details["world_sha256"]["paths"] = public_world_difference(actual_manifest, reference)
                report["public_diff"] = details
            return report
    result = {"passed": True, "reason": "ok", "verified_cases": len(cases), **identity, "run_seconds": durations}
    if performance is not None:
        try:
            timings = compare_performance(cases, candidate, *performance)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
            timings = {"status": "unavailable", "reason": str(exc)[:300], "bonus": 0.0}
        if timings["status"] == "candidate_mismatch":
            result.update(passed=False, reason="performance_repetition_mismatch")
        result["performance"] = timings
    return result


def fingerprint_source(root, recipe):
    """Prepare a pinned oracle and return its checkout and execution identities."""
    head = {"tree_sha256": repo_snapshot.snapshot(root), "recipe": recipe}
    if isinstance(recipe, dict) and recipe.get("language") in {"python", "javascript", "ruby"}:
        program = transform_script.prepare(root, recipe)
        with Path(program.argv[0]).open("rb") as interpreter:
            head["runtime_sha256"] = hashlib.file_digest(interpreter, "sha256").hexdigest()
        return head, program, None
    if isinstance(recipe, dict):
        program = build_native(root, recipe)
        head["binary_sha256"] = hashlib.sha256(program).hexdigest()
        return head, program, None
    if not isinstance(recipe, list) or not recipe or recipe[0] not in ("/usr/bin/mawk", "/usr/bin/python3"):
        raise VerificationError("unsupported performance source runtime")
    with Path(recipe[0]).open("rb") as interpreter:
        head["runtime_sha256"] = hashlib.file_digest(interpreter, "sha256").hexdigest()
    return head, root, recipe


def deployed_bytes(program):
    if isinstance(program, bytes):
        return len(program)
    root = program.tree if isinstance(program, transform_script.ScriptTarget) else program
    total = 0
    for directory, dirs, names in os.walk(root, followlinks=False):
        for name in [*dirs, *names]:
            info = (Path(directory) / name).lstat()
            if stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
                total += info.st_size
    return total


def specialization_bonus(program, candidate, speed_bonus):
    # Compare like units: the shipped executable, or the whole deployed script project.
    # Shared system runtimes are outside both archives. Tree size includes the starter.
    source_bytes, target_bytes = deployed_bytes(program), deployed_bytes(candidate)
    if not source_bytes:
        raise VerificationError("empty source deployment")
    size_bonus = min(0.5, max(0.0, 1.0 - target_bytes / source_bytes))
    return {"bonus": (speed_bonus + size_bonus) / 2, "speed_bonus": speed_bonus,
            "size_bonus": size_bonus, "source_deployed_bytes": source_bytes, "target_deployed_bytes": target_bytes}


def compare_performance(cases, candidate, root, recipe, specification):
    source, program, runtime = fingerprint_source(root, recipe)
    if source != specification["source"]:
        raise VerificationError("performance oracle fingerprint changed")
    indices = specification["case_indices"]
    if (not indices or len(indices) > 8 or len(set(indices)) != len(indices)
            or any(type(index) is not int or index < 0 or index >= len(cases) for index in indices)):
        raise VerificationError("invalid performance case indices")
    if len(cases) > 1 and len(indices) < 2:
        raise VerificationError("performance requires distinct workload inputs")
    repeats = specification["pairs"]
    if type(repeats) is not int or not 6 <= repeats <= 20 or repeats % 2:
        raise VerificationError("performance requires 6–20 balanced pairs per case")
    cpu = min(os.sched_getaffinity(0))
    rng = random.Random(specification["seed"])
    records = []
    summaries = []
    for index in indices:
        case = cases[index]
        # Fixed, randomized AB/BA order. New process and fixture tree for every arm.
        order = ["AB", "BA"] * (repeats // 2)
        rng.shuffle(order)
        for pair in order:
            elapsed = {}
            for arm in pair:
                options = (program, runtime) if arm == "A" else (candidate, None)
                try:
                    actual, elapsed[arm] = observe(case, options[0], runtime=options[1], cpu=cpu)
                except (VerificationError, subprocess.TimeoutExpired) as exc:
                    if str(exc).startswith("runner:"):
                        raise
                    return {"status": "source_mismatch" if arm == "A" else "candidate_mismatch",
                            "case_index": index, "reason": str(exc)[:300], "bonus": 0.0}
                diff = mismatches(case, actual)
                if diff:
                    return {"status": "source_mismatch" if arm == "A" else "candidate_mismatch",
                            "case_index": index, "mismatch": diff, "bonus": 0.0}
            records.append({"case_index": index, "order": pair, "source_s": elapsed["A"], "target_s": elapsed["B"]})
        pairs = records[-repeats:]
        ratios = [row["target_s"] / row["source_s"] for row in pairs]
        deltas = [row["source_s"] - row["target_s"] for row in pairs]
        summaries.append({
            "case_index": index, "median_ratio": statistics.median(ratios),
            "median_seconds_saved": statistics.median(deltas),
            "faster_pairs": sum(delta > 0 for delta in deltas),
            "source_median_s": statistics.median(row["source_s"] for row in pairs),
            "target_median_s": statistics.median(row["target_s"] for row in pairs),
        })
    # Guard against fluctuations around the fixed runner overhead and workloads
    # that improve one convenient case while regressing another.
    conservative = max(summary["median_ratio"] for summary in summaries)
    earns_bonus = conservative <= 0.8 and all(
        summary["median_seconds_saved"] >= 0.001 and summary["faster_pairs"] >= repeats - 1
        for summary in summaries
    )
    speed_bonus = min(0.5, 1.0 - conservative) if earns_bonus else 0.0
    reward = (specialization_bonus(program, candidate, speed_bonus) if specification.get("reward_artifact_size")
              else {"bonus": speed_bonus})
    return {"status": "measured", "measurement": "sandboxed_fresh_process_wall_seconds",
            "cpu": cpu, "host": platform.machine(), "kernel": platform.release(),
            **reward,
            "summaries": summaries, "paired_trials": records}
