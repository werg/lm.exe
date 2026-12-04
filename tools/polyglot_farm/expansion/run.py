#!/usr/bin/env python3
"""Replay pinned upstream guest-language witnesses in fresh isolated worlds."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "training"))

from tinker_multimodal.transform_cli import invoke

MAX_SOURCE = 4 * 1024 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as pending:
        json.dump(value, pending, indent=2, sort_keys=True, ensure_ascii=False)
        pending.write("\n")
    Path(pending.name).replace(path)


def safe_path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts or path.as_posix() != value:
        raise ValueError(f"Unqualified source path: {value!r}")
    return path


def load_source(case, cache, source):
    path = safe_path(source["path"])
    file = cache / case["revision"] / Path(path)
    if file.exists():
        content = file.read_bytes()
    else:
        with urlopen(f'https://raw.githubusercontent.com/{case["repo"]}/{case["revision"]}/{path}', timeout=25) as response:
            content = response.read(MAX_SOURCE + 1)
        if len(content) > MAX_SOURCE or digest(content) != source["sha256"]:
            raise ValueError(f"Unexpected upstream bytes: {path}")
        file.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=file.parent, delete=False) as pending:
            pending.write(content)
        Path(pending.name).replace(file)
    if digest(content) != source["sha256"]:
        raise ValueError(f"Changed cached upstream bytes: {path}")
    return content


def sources(case, cache):
    return {path: load_source(case, cache, {"path": path, "sha256": sha})
            for path, sha in case["sources"].items()}


def normalize_observed(name, data, case):
    if name not in case.get("ninja_log_ordered_targets", []):
        return data
    lines = data.decode().splitlines()
    if not lines or not re.fullmatch(r"# ninja log v[0-9]+", lines[0]):
        raise ValueError("Unrecognized native Ninja log")
    events = []
    for line in lines[1:]:
        start, end, mtime, target, command_hash = line.split("\t")
        if not (start.isdigit() and end.isdigit() and re.fullmatch(r"-?\d+", mtime)):
            raise ValueError("Unrecognized native Ninja timing fields")
        events.append(target + "\t" + command_hash)
    return ("\n".join([lines[0], *events]) + "\n").encode()


def workspace_snapshot(root, case):
    result = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        info = path.lstat()
        if path.is_symlink():
            result[name] = {"target": os.readlink(path)}
        elif stat.S_ISREG(info.st_mode):
            data = normalize_observed(name, path.read_bytes(), case)
            result[name] = {"mode": stat.S_IMODE(info.st_mode), "sha256": digest(data), "bytes": len(data)}
    return result


def mounts_for(writable_root, case):
    mounts = ["--ro-bind", "/usr", "/usr", "--dev", "/dev", "--proc", "/proc",
              "--tmpfs", "/tmp", "--bind", str(writable_root), "/work"]
    for directory in ("/lib", "/lib64", "/bin", "/etc/alternatives", "/nix/store"):
        path = Path(directory)
        if not path.exists():
            continue
        if directory in {"/lib", "/lib64", "/bin"} and path.is_symlink():
            mounts += ["--symlink", os.readlink(path), directory]
        else:
            mounts += ["--ro-bind", directory, directory]
    for root in case.get("tool_roots", ()):
        path = Path(root).expanduser().resolve(strict=True)
        mounts += ["--ro-bind", str(path), str(path)]
    return mounts


def find_tool(tool, case):
    if tool.startswith("@nix:"):
        pattern, binary = tool[5:].split(":", 1)
        paths = sorted(path for path in Path("/nix/store").glob(pattern + "/bin/" + binary)
                       if path.is_file() and os.access(path, os.X_OK))
        if not paths:
            raise FileNotFoundError(f"Missing Nix tool: {tool}")
        return str(paths[0])
    path = shutil.which(tool)
    if not path:
        raise FileNotFoundError(f"Missing executable: {tool}")
    resolved = Path(path).resolve(strict=True)
    if resolved.is_relative_to(Path("/usr")) or resolved.is_relative_to(Path("/nix/store")):
        return str(resolved)
    if any(resolved.is_relative_to(Path(root).expanduser().resolve()) for root in case.get("tool_roots", ())):
        return str(resolved)
    if tool in case.get("direct_tools", ()) and resolved.read_bytes()[:4] == b"\x7fELF":
        return str(resolved)
    raise ValueError(f"Declare isolated tool root for {tool}: {resolved}")


def check(value, check_, pinned):
    if ("contains" in check_ and not all(s.encode() in value for s in check_["contains"])
            or "regex" in check_ and not re.search(check_["regex"].encode(), value, re.M | re.S)):
        return False
    if "equals" in check_ and value.strip() != check_["equals"].encode().strip():
        return False
    if "expected_source" in check_:
        expected = pinned[check_["expected_source"]]
        if check_.get("decimal_linewrap"):
            wrap = bytes([92, 10])
            expected, value = expected.replace(wrap, b""), value.replace(wrap, b"")
        if value.strip() != expected.strip():
            return False
    return True


def selected_data(writable, result, witness, case):
    if "file" in witness:
        file = writable / safe_path(witness["file"])
        if not file.is_file() or file.is_symlink():
            return None
        return normalize_observed(witness["file"], file.read_bytes(), case)
    stage = result[witness.get("step", 0)]
    return stage[witness.get("stream", "stdout")]


def workspace(pinned, case, root):
    aliases = case.get("aliases", {})
    for path, content in pinned.items():
        dest = root / safe_path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        for alias in aliases.get(path, []):
            target = root / safe_path(alias)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    for extracted in case.get("extractions", ()):
        content = pinned[extracted["from"]]
        match = re.search(extracted["regex"].encode(), content, re.M | re.S)
        if not match:
            raise ValueError("Pinned test block could not be extracted exactly")
        path = root / safe_path(extracted["to"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(match.group(1))


def evaluate(case, pinned, kind):
    with TemporaryDirectory(prefix="native-expansion-") as directory:
        root = Path(directory)
        workspace(pinned, case, root)
        before = workspace_snapshot(root, case)
        mounts = mounts_for(root, case)
        observed = []
        tool_hashes = {}
        for step in case[kind]:
            tool, *inputs = step["argv"]
            executable = find_tool(tool, case)
            tool_hashes[tool] = {"path": executable, "sha256": digest(Path(executable).read_bytes())}
            stdin = (root / safe_path(step["stdin"])).read_bytes() if "stdin" in step else b""
            mounted = mounts + (["--ro-bind", executable, executable] if tool in case.get("direct_tools", ()) else [])
            env = {"HOME": "/tmp", **case.get("environment", {}), **step.get("environment", {})}
            code, stdout, stderr, _ = invoke(mounted, [executable, *inputs], cwd="/work", stdin=stdin,
                                              env=env, seconds=case.get("seconds", 15),
                                              memory_mb=case.get("memory_mb", 2048))
            if code != step.get("exit", 0):
                raise ValueError(f"{kind} {tool} returned {code}: {stderr.decode(errors='replace')[-700:]}")
            observed.append({"status": code, "stdout": stdout, "stderr": stderr})
        after = workspace_snapshot(root, case)
        differences = {path: value for path, value in after.items() if before.get(path) != value}
        removed = sorted(set(before) - set(after))
        witnesses = case["witnesses"] if kind == "primary" else case.get("control_witnesses", [])
        checked = []
        for witness in witnesses:
            value = selected_data(root, observed, witness, case)
            if value is None or not check(value, witness, pinned):
                detail = None if value is None else value.decode(errors="replace")[:400]
                raise ValueError(f"{kind} semantic witness failed: {witness!r}; output {detail!r}")
            checked.append({"assertion": witness, "bytes": len(value), "sha256": digest(value)})
        pattern = case.get("separating_witness", case["witnesses"][0])
        value = selected_data(root, observed, pattern, case)
        return {
            "commands": [{"status": part["status"], "streams": {
                name: {"sha256": digest(part[name]), "bytes": len(part[name]),
                       "preview": part[name][:360].decode(errors="replace")}
                for name in ("stdout", "stderr")}}
                for part in observed],
            "witnesses": checked, "positive_predicate_held": value is not None and check(value, pattern, pinned),
            "delta": differences, "removed": removed, "tools": tool_hashes,
        }


def run_case(case, cache, output, fresh=False):
    result_path = output / "cases" / (case["id"] + ".json")
    receipt = {key: case[key] for key in ("id", "language", "domain", "repo", "revision", "license", "notice", "sources")}
    try:
        tools = {}
        for step in [*case["primary"], *case["control"]]:
            tool = step["argv"][0]
            if tool not in tools:
                tools[tool] = digest(Path(find_tool(tool, case)).read_bytes())
        identity = digest(json.dumps([case, tools, digest(Path(__file__).read_bytes())], sort_keys=True).encode())
        receipt["run_identity"] = identity
        if not fresh and result_path.is_file():
            previous = json.loads(result_path.read_text())
            if previous.get("passed") and previous.get("run_identity") == identity:
                return previous
        pinned = sources(case, cache)
        primary = evaluate(case, pinned, "primary")
        replay = evaluate(case, pinned, "primary")
        control = evaluate(case, pinned, "control")
        if primary != replay:
            raise ValueError("Fresh replay produced different observations")
        if not primary["witnesses"] or not primary["positive_predicate_held"] or control["positive_predicate_held"]:
            raise ValueError("The negative control did not discriminate from the native semantic witness")
        if not set(case.get("required_files", ())).issubset(primary["delta"]):
            raise ValueError("Native execution did not create its required file artifacts")
        receipt.update(passed=True, primary=primary, control=control, fresh_native_replays=2)
        (output / "notices").mkdir(parents=True, exist_ok=True)
        (output / "notices" / case["id"]).write_bytes(pinned[case["notice"]])
    except Exception as error:
        receipt.update(passed=False, failure=str(error))
    write(result_path, receipt)
    print(case["language"], "passed" if receipt["passed"] else receipt["failure"], flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=HERE / "cases.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/polyglot-expansion-cache")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/polyglot-native-expansion")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--case", action="append")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text())
    cases = [case for case in registry["cases"] if not args.case or case["id"] in args.case]
    if not cases or len({case["language"] for case in cases}) != len(cases):
        parser.error("Select a nonempty collection of distinct guest languages")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_case, case, args.cache, args.output, args.fresh): case["id"] for case in cases}
        receipts = {futures[future]: future.result() for future in as_completed(futures)}
    languages = sorted(receipt["language"] for receipt in receipts.values() if receipt["passed"])
    overlaps = sorted(set(languages) & set(registry["known_overlapping_guests"]))
    incremental = sorted(set(languages) - set(overlaps))
    write(args.output / "observed.json", {
        "named_guest_languages": languages, "verified_languages": len(languages),
        "overlapping_guests": overlaps, "incremental_languages": incremental,
        "incremental_language_count": len(incremental),
        "registry_sha256": digest(args.registry.read_bytes()), "unreachable": registry["unreachable"],
        "cases": receipts,
    })
    return 0 if all(receipt["passed"] for receipt in receipts.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
