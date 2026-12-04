"""Build the pinned native Squirrel VM and replay six original PLE workloads."""

import argparse
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen

from phpt import ROOT, canonical, jsonl
from ple import CPU, PIN as PLE_PIN, REPO as PLE_REPO, acquire, hash_bytes, hash_file, invoke, mounts_for, write

PIN = "f92bc298784ceea459b12e2de33bdff672bfeb83"
ARCHIVE = "722f1a5f271dfb7ac90a42d3789a861b381b4741499de29ce06d238384645f2d"
REPO = "https://github.com/albertodemichelis/squirrel"
CASES = (
    ("anagrams.nut", b"rats\n", "rats_heap_expected"),
    ("clockhands.nut", None, "clockhands_expected"),
    ("clockhands_time.nut", None, "clockhands_expected"),
    ("permutations.nut", b"I like carrots\n", "carrots_expected"),
    ("top_ten_scorers.nut", "wnba_input", "wnba_expected"),
    ("wordcount.nut", "wordcount_ascii_input", "wordcount_ascii_expected"),
)


def bundle(cache):
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / "squirrel.tar.gz"
    if not file.exists():
        with urlopen(f"https://codeload.github.com/albertodemichelis/squirrel/tar.gz/{PIN}", timeout=30) as reply:
            data = reply.read(4 * 1024 * 1024 + 1)
        if hash_bytes(data) != ARCHIVE:
            raise ValueError("Squirrel runtime archive SHA-256 mismatch")
        file.write_bytes(data)
    if hash_file(file) != ARCHIVE:
        raise ValueError("Cached Squirrel runtime archive SHA-256 mismatch")
    return file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/polyglot-bulk/squirrel")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/polyglot-bulk/cache")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = acquire(args.cache)
    trial = []
    data = []
    with tempfile.TemporaryDirectory(prefix="native-squirrel-build-") as directory:
        build = Path(directory)
        with tarfile.open(bundle(args.cache / "runtime-sources")) as source:
            source.extractall(build, filter="data")
        repo = build / f"squirrel-{PIN}"
        build_env = {"HOME": "/tmp"}
        argv = ["/usr/bin/taskset", "-c", CPU, "/usr/bin/make", "-j4", "sq64"]
        status, stdout, stderr, elapsed = invoke(mounts_for(repo, {}), argv, cwd="/work", seconds=120,
                                                  memory_mb=1024, env=build_env)
        if status:
            raise ValueError((stderr or stdout).decode(errors="replace")[-2000:])
        notice = (repo / "COPYRIGHT").read_bytes()
        (args.out / "Squirrel-MIT.txt").write_bytes(notice)
        binary = repo / "bin/sq"
        build_info = {"binary_sha256": hash_file(binary), "compile_wall_s": round(elapsed, 3),
                      "runtime_license_sha256": hash_bytes(notice), "native_tool": "make -j4 sq64"}
        for program, input_, expected in CASES:
            path = "squirrel/" + program
            code = (cases / path).read_bytes()
            gold = (cases / "test" / expected).read_bytes()
            stdin = (cases / "test" / input_).read_bytes() if isinstance(input_, str) else input_ or b""
            receipts = []
            for _ in range(2):
                try:
                    with tempfile.TemporaryDirectory(prefix="native-squirrel-case-") as world:
                        root = Path(world)
                        (root / program).write_bytes(code)
                        shutil.copyfile(binary, root / "sq")
                        (root / "sq").chmod(0o755)
                        status, stdout, stderr, elapsed = invoke(mounts_for(root, {}),
                            ["/usr/bin/taskset", "-c", CPU, "/work/sq", "/work/" + program], cwd="/work",
                            stdin=stdin, env=build_env, seconds=15)
                        receipts.append({"exit": status, "stdout_sha256": hash_bytes(stdout), "wall_s": round(elapsed, 3),
                                         "passed": status == 0 and not stderr and stdout == gold,
                                         "failure_excerpt": None if status == 0 and not stderr and stdout == gold else
                                            (stderr or stdout).decode(errors="replace")[-400:]})
                except Exception as error:
                    receipts.append({"passed": False, "error": str(error)})
            good = all(item["passed"] for item in receipts)
            trial.append({"path": path, "expected": expected, "source_sha256": hash_bytes(code),
                          "expected_sha256": hash_bytes(gold), "stdin_sha256": hash_bytes(stdin),
                          "passed": good, "runs": receipts})
            if good:
                data.append({"id": path, "guest": "Squirrel", "path": path, "oss_repo": PLE_REPO, "oss_commit": PLE_PIN,
                             "oss_license": "MIT", "input_output": {"program": code.decode(), "stdin": stdin.decode(),
                                "invocation": ["sq", program], "exact_stdout": gold.decode()}})
    jsonl(args.out / "programs.jsonl", data)
    report = {"guest": "Squirrel", "runtime_repo": REPO, "runtime_revision": PIN, "license": "MIT",
              "runtime_archive_sha256": ARCHIVE, "runtime_build": build_info, "attempted": len(trial), "verified": len(data),
              "distinct_observations": len({item["expected_sha256"] for item in trial if item["passed"]}),
              "cases": trial, "oss_repo": PLE_REPO, "oss_commit": PLE_PIN}
    write(args.out / "report.json", report)
    print(canonical({key: value for key, value in report.items() if key != "cases"}))


if __name__ == "__main__":
    main()
