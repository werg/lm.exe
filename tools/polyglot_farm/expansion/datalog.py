"""Verify and export real textual Datalog examples from the Racket distribution."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
import tarfile
from urllib.request import urlopen

from run import ROOT, digest, invoke, mounts_for, write

# Runtime packages shipped with the installed Racket 8.15 release.
PINS = {
    "datalog": "3a30258c7a11f6f1836f52590e26542c11865714",
    "parser-tools": "1fe9d2d3f30302a744914d14f33683d9f8fd41bc",
    "syntax-color": "ed90fe2eaa64f2bb761b9463094c139aaabad832",
    "option-contract": "50d72f706ef944689e21b65a6c94b3c819989c59",
    "rackunit": "8bfb68b303bfca60af37583c5c4a703923cdea5a",
}
RACKET_PIN = "34ef1af7ec740f471274781ccb57adf399563cf2"
REPORT_TESTING = "pkgs/compiler-lib/raco/testing.rkt"
CASES = (
    "ancestor", "bidipath", "fac", "hello", "idpath", "laps", "long",
    "path", "pq", "revpath", "says", "student", "sym", "true", "tutorial",
)


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for project, revision in PINS.items():
        dest = cache / f"{project}-{revision}"
        if dest.is_dir():
            continue
        url = f"https://codeload.github.com/racket/{project}/tar.gz/{revision}"
        with urlopen(url, timeout=30) as response, NamedTemporaryFile() as raw, TemporaryDirectory(dir=cache) as folder:
            shutil.copyfileobj(response, raw)
            raw.flush()
            with tarfile.open(raw.name) as archive:
                archive.extractall(folder, filter="data")
            extracted = Path(folder) / dest.name
            extracted.replace(dest)
    guest = cache / "guest"
    guest.mkdir(exist_ok=True)
    alias = guest / "datalog"
    if not alias.exists():
        alias.symlink_to("../datalog-" + PINS["datalog"])
    extra = cache / "extra/raco/testing.rkt"
    if not extra.is_file():
        with urlopen(f"https://raw.githubusercontent.com/racket/racket/{RACKET_PIN}/{REPORT_TESTING}", timeout=15) as result:
            extra.parent.mkdir(parents=True, exist_ok=True)
            extra.write_bytes(result.read())
    roots = [
        guest, cache / "extra",
        cache / f'parser-tools-{PINS["parser-tools"]}' / "parser-tools-lib",
        cache / f'syntax-color-{PINS["syntax-color"]}' / "syntax-color-lib",
        cache / f'option-contract-{PINS["option-contract"]}' / "option-contract-lib",
        cache / f'rackunit-{PINS["rackunit"]}' / "rackunit-lib",
        cache / f'rackunit-{PINS["rackunit"]}' / "testing-util-lib",
    ]
    return ":".join(map(str, roots)) + ":"


def lines(output):
    return sorted(line.strip() for line in output.splitlines() if line.strip())


def evaluate(cache, name, racket, addon, collects):
    path = f"tests/examples/{name}.rkt"
    repo = cache / ("datalog-" + PINS["datalog"])
    src = repo / path
    expected_file = src.with_suffix(".txt")
    receipt = {"id": f"datalog-{name}", "source": path, "expected": expected_file.relative_to(repo).as_posix()}
    try:
        code = src.read_text()
        expected = lines(expected_file.read_text())
        if not code.startswith("#lang datalog\n") or len(code.encode()) > 8500 or not expected:
            raise ValueError("Unqualified Datalog program size, language, or empty witness")
        observed = []
        for _ in range(2):
            with TemporaryDirectory(prefix="native-datalog-") as directory:
                root = Path(directory)
                mounts = mounts_for(root, {}) + ["--ro-bind", str(cache), str(cache),
                          "--ro-bind", str(racket.parent.parent), str(racket.parent.parent),
                          "--ro-bind", str(addon), str(addon)]
                status, stdout, stderr, _ = invoke(mounts, [str(racket), "-t", str(src)], cwd="/work",
                    env={"PLTCOLLECTS": collects, "PLTADDONDIR": str(addon), "HOME": "/tmp"}, seconds=35,
                    memory_mb=1792)
                if status or stderr.strip() or lines(stdout.decode()) != expected:
                    raise ValueError((stderr or stdout).decode(errors="replace")[-400:])
                observed.append(digest(stdout))
        receipt.update(passed=True, source_sha256=digest(src.read_bytes()), golden_sha256=digest(expected_file.read_bytes()),
                       outcome_sha256=digest(wire(expected).encode()), recovered_literals=len(expected), stdout_sha256=observed)
        return {"receipt": receipt, "answer": expected, "row": {
            "id": f"datalog-{name}", "split": "train", "language": "Datalog",
            "task": "native-semantic-execution", "provenance": {
                "repo": "racket/datalog", "revision": PINS["datalog"], "license": "Apache-2.0 OR MIT", "source": path,
            }, "messages": [
                {"role": "user", "content": "Run this textual Datalog program. Return the resulting query literals as a JSON array containing their printed lines sorted lexically, preserving multiplicity.\n\n" + code},
                {"role": "assistant", "content": wire(expected)},
            ],
        }}
    except Exception as error:
        receipt.update(passed=False, reason=str(error))
        return {"receipt": receipt}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/polyglot-expansion-cache/racket-datalog")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/expansion-datalog")
    args = parser.parse_args()
    args.cache = args.cache.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    racket = Path(shutil.which("racket")).resolve(strict=True)
    addon = Path(subprocess.check_output([racket, "-e", "(display (find-system-path 'addon-dir))"], text=True).strip())
    collects = prepare(args.cache)
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(lambda name: evaluate(args.cache, name, racket, addon, collects), CASES))
    unique = set()
    rows = []
    for result in results:
        if result["receipt"]["passed"]:
            signature = (result["receipt"]["source_sha256"], result["receipt"]["outcome_sha256"])
            if signature not in unique:
                rows.append(result["row"])
                unique.add(signature)
    (args.output / "train.jsonl").write_text("".join(wire(row) + "\n" for row in rows))
    notice = args.cache / f'datalog-{PINS["datalog"]}' / "LICENSE"
    shutil.copy2(notice, args.output / "DATALOG-LICENSE")
    write(args.output / "verification.json", {
        "attempted": len(CASES), "native_verified_train_rows": len(rows),
        "native_verified_dev_rows": 0, "source_scope": "racket/datalog tests/examples",
        "dev_scope": "No independent public project in this runtime's dialect was qualified",
        "distinct_outcomes": len({result["receipt"]["outcome_sha256"] for result in results if result["receipt"]["passed"]}),
        "license_sha256": digest(notice.read_bytes()), "runtime_sources": PINS,
        "racket_revision_for_testing_support": RACKET_PIN,
        "racket_testing_module_sha256": digest((args.cache / "extra/raco/testing.rkt").read_bytes()),
        "native_executable_sha256": digest(racket.read_bytes()),
        "examples": [result["receipt"] for result in results],
    })
    print(len(rows), "/", len(CASES), flush=True)


if __name__ == "__main__":
    main()
