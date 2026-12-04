"""Verify held-out native PHPT programs from two independent PEAR applications."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

from phpt import ROOT, WRAPPER, canonical, extract, file_sha, invoke, jsonl, mounts_for, normalize, sections, sha, tool_path, write

PACKAGES = {
    "Console_Getopt": ("a41f8d3e668987609178c7c4a9fe48fecac53fa0", "console-getopt-143.tar.gz",
                       "bc7701d6ab80078c3aa874c188c42c5a47436bc553e8831671a9584e110c6361", "BSD-2-Clause"),
    "Archive_Tar": ("a0d2c458a2ff6ee8943ac4271b7f57d613529ae0", "archive.tar.gz",
                    "3e5b9cb102210b7067b88e0800bbff506a04e3b456a15996765df74187594478", "BSD-2-Clause"),
    "pear-core-minimal": ("c7b55789d01de0ce090d289b73f1bbd6a2f113b1", "pear-core-minimal.tar.gz",
                          "01f0de8f4a64e2d8522d526f42164df3c60fddd7cdb91c180b4efa866f21d1ca", "BSD-3-Clause"),
}
SELECTED = {
    "Console_Getopt": ("001-getopt", "bug10557", "bug11068", "bug13140"),
    "Archive_Tar": ("create", "512nbytesfile", "dir_permissions", "permissions", "longfilename", "pax"),
}


def source(cache, package):
    revision, filename, fingerprint, _ = PACKAGES[package]
    cache.mkdir(parents=True, exist_ok=True)
    artifact = cache / filename
    if not artifact.is_file():
        with urlopen(f"https://codeload.github.com/pear/{package}/tar.gz/{revision}", timeout=30) as reply:
            contents = reply.read(8 * 1024 * 1024 + 1)
        if sha(contents) != fingerprint:
            raise ValueError(f"{package} archive hash mismatch")
        artifact.write_bytes(contents)
    if file_sha(artifact) != fingerprint:
        raise ValueError(f"{package} cache hash mismatch")
    repo = cache / f"{package}-{revision}"
    if not repo.is_dir():
        with tempfile.TemporaryDirectory(dir=cache) as directory, tarfile.open(artifact) as bundle:
            bundle.extractall(directory, filter="data")
            (Path(directory) / repo.name).replace(repo)
    return repo


def snapshot(work):
    return {path.relative_to(work).as_posix(): file_sha(path) for path in work.rglob("*")
            if path.is_file() and not path.is_symlink() and path.name not in
            {"run-tests.php", "selection.txt", "statuses.txt", "harness.log"}}


def run_case(package, stem, repo, dependency, runner, tool):
    path = f"tests/{stem}.phpt"
    raw = (repo / path).read_bytes()
    pieces = sections(raw)
    if "FILE" not in pieces or "EXPECT" not in pieces:
        raise ValueError("Selected fixture must have literal expected output")
    expected = normalize(pieces["EXPECT"].decode())
    observations = []
    for _ in range(2):
        with tempfile.TemporaryDirectory(prefix="native-pear-held-") as directory:
            world = Path(directory)
            subprocess.run(["cp", "-a", str(repo) + "/.", str(world)], check=True)
            shutil.copyfile(runner, world / "run-tests.php")
            (world / "selection.txt").write_text(f"/work/{path}\n")
            before = snapshot(world)
            mounts = mounts_for(world, {}) + ["--ro-bind", str(dependency / "src"), "/pear"]
            include = ".:/work:/pear"
            opts = [str(tool), "/work/run-tests.php", "-q", "--no-progress", "--no-color", "--offline",
                    "--set-timeout", "6", "-d", "include_path=" + include, "-W", "/work/statuses.txt",
                    "-r", "/work/selection.txt"]
            from ple import CPU
            status, _, error, elapsed = invoke(mounts, ["/bin/sh", "-c", WRAPPER, "harness",
                "/usr/bin/taskset", "-c", CPU, *opts], cwd="/work", seconds=18,
                env={"HOME": "/tmp", "TEST_PHP_EXECUTABLE": str(tool), "NO_INTERACTION": "1"}, memory_mb=1024)
            marker = world / "statuses.txt"
            line = marker.read_text().split("\t", 1)[0].strip() if marker.is_file() else "MISSING"
            after = snapshot(world)
            delta = {key: after.get(key) for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
            log = world / "harness.log"
            observations.append({"status": line, "exit": status, "wall_s": round(elapsed, 3), "file_delta": delta,
                                 "diagnostic": None if line == "PASSED" else (error.decode(errors="replace") or
                                     (log.read_text(errors="replace")[-1400:] if log.is_file() else ""))})
    identity = f"pear:{package}:{path}"
    passed = all(row["status"] == "PASSED" for row in observations) and observations[0]["file_delta"] == observations[1]["file_delta"]
    details = {"id": identity, "package": package, "path": path, "source_sha256": sha(raw),
               "native_observation_sha256": sha(expected.encode()), "native": observations, "passed": passed}
    message = ("Run this upstream PHP test in its repository with the declared PEAR dependency. "
               "Return the exact normalized merged output as a JSON string. Preserve internal line breaks.\n\n"
               + pieces["FILE"].decode())
    prompt = {"id": identity, "split": "dev", "language": "PHP", "task": "phpt-native-apply",
              "oss_repo": "https://github.com/pear/" + package, "oss_commit": PACKAGES[package][0],
              "oss_license": PACKAGES[package][3], "source": path,
              "messages": [{"role": "user", "content": message}]}
    return details, prompt, {"id": identity, "answer": expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/polyglot-bulk/pear")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/polyglot-bulk/cache")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runner = extract(args.cache) / "run-tests.php"
    repos = {name: source(args.cache / "getopt-work", name) for name in PACKAGES}
    receipts, prompts, truth = [], [], []
    for package, stems in SELECTED.items():
        repo = repos[package]
        notice = (repo / "LICENSE").read_bytes() if (repo / "LICENSE").is_file() else (repo / "Archive/Tar.php").read_bytes().split(b"*/", 1)[1].split(b"*/", 1)[0] + b"*/\n"
        (args.out / (package + "-LICENSE.txt")).write_bytes(notice)
        for stem in stems:
            try:
                item, prompt, gold = run_case(package, stem, repo, repos["pear-core-minimal"], runner, tool_path())
                receipts.append(item)
                if item["passed"]:
                    prompts.append(prompt)
                    truth.append(gold)
                print(item["id"], item["passed"], flush=True)
            except Exception as error:
                receipts.append({"package": package, "path": stem, "passed": False, "error": str(error)})
    jsonl(args.out / "dev.jsonl", prompts)
    jsonl(args.out / "dev-oracles.private.jsonl", truth)
    report = {"packages": PACKAGES, "attempted": len(receipts), "verified": len(prompts),
              "guests": ["PHP"] if prompts else [], "per_package": Counter(item["package"] for item in receipts if item["passed"]),
              "cases": receipts}
    write(args.out / "report.json", report)
    print(canonical({key: value for key, value in report.items() if key != "cases"}))


if __name__ == "__main__":
    main()
