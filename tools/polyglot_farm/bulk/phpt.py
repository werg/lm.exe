"""Bulk replay of exact-output upstream PHPT programs using the pinned native harness."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import subprocess
import tarfile
import tempfile
from time import perf_counter
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "expansion"))
from run import invoke, mounts_for, write

PIN = "46bcb661df53d9ded93fef239e15707bf7cea2e9"
ARCHIVE = "b14c347426e94522b99adfeb2bdfe826fcc28a83dbfc568fcebaf1fc570fdb11"
REPO = "https://github.com/php/php-src"
VERSION = "8.5.13"
SECTIONS = re.compile(rb"^--([A-Z_]+)--[ \t]*\r?$", re.M)
LIMIT = 16_384
WRAPPER = 'exec "$@" > /work/harness.log 2>&1'
# Identity of the original native invocation and selection contract. Recovery
# below preserves completed cases collected under that exact protocol.
HARNESS_PROTOCOL_SHA = "a31aff7de17ee22eaf48adb3d4f709bb886ada2665b40179a4b21b473cab9660"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def extract(cache):
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / "php-src.tar.gz"
    if not file.exists():
        url = f"https://codeload.github.com/php/php-src/tar.gz/{PIN}"
        with urlopen(url, timeout=100) as response, tempfile.NamedTemporaryFile(dir=cache, delete=False) as pending:
            shutil.copyfileobj(response, pending)
            downloaded = Path(pending.name)
        if file_sha(downloaded) != ARCHIVE:
            downloaded.unlink()
            raise ValueError("PHPT archive SHA-256 mismatch")
        downloaded.replace(file)
    if file_sha(file) != ARCHIVE:
        raise ValueError("PHPT cached archive SHA-256 mismatch")
    root = cache / f"php-src-{PIN}"
    if not root.is_dir():
        with tempfile.TemporaryDirectory(dir=cache) as folder, tarfile.open(file) as bundle:
            bundle.extractall(folder, filter="data")
            (Path(folder) / root.name).replace(root)
    return root


def sections(raw):
    headers = list(SECTIONS.finditer(raw))
    pieces = {}
    for index, header in enumerate(headers):
        name = header[1].decode()
        if name in pieces:
            raise ValueError("repeated PHPT section")
        nxt = headers[index+1].start() if index+1 < len(headers) else len(raw)
        pieces[name] = raw[header.end():nxt].lstrip(b"\r\n")
    return pieces


def normalize(data):
    # The upstream harness normalizes CRLF and trims ASCII outer whitespace.
    return data.replace("\r\n", "\n").strip(" \t\n\r\0\x0b")


def discover(source, path_filter):
    eligible = []
    excluded = Counter()
    seen = set()
    allowed = {"TEST", "DESCRIPTION", "CREDITS", "XFAIL", "SKIPIF", "INI", "ENV", "ARGS",
               "STDIN", "FILE", "EXPECT", "CLEAN", "EXTENSIONS", "CONFLICTS"}
    for path in sorted(source.rglob("*.phpt")):
        relative = path.relative_to(source).as_posix()
        if path_filter and not re.search(path_filter, relative):
            excluded["path filter"] += 1
            continue
        if path.stat().st_size > LIMIT:
            excluded["fixture byte bound"] += 1
            continue
        data = path.read_bytes()
        try:
            pieces = sections(data)
            if set(pieces) - allowed or "EXPECT" not in pieces or "FILE" not in pieces:
                excluded["requires nonliteral assertion or non-CLI harness"] += 1
                continue
            if "XFAIL" in pieces:
                excluded["upstream expected failure"] += 1
                continue
            text = {key: value.decode("utf-8") for key, value in pieces.items()}
        except (UnicodeError, ValueError):
            excluded["non-UTF8 or malformed input"] += 1
            continue
        if not text["FILE"].strip() or not normalize(text["EXPECT"]):
            excluded["empty PHP source or semantic observation"] += 1
            continue
        # The unit of counting is the executable PHP program plus declared inputs.
        # TEST labels, capability guards and expected answers are not part of this key.
        parts = [text.get(name, "") for name in ("FILE", "STDIN", "ARGS", "ENV", "INI", "EXTENSIONS")]
        identity = sha(canonical(parts).encode())
        if identity in seen:
            excluded["identical source and declared inputs"] += 1
            continue
        seen.add(identity)
        eligible.append({"path": relative, "identity": identity, "source_sha256": sha(data), "sections": text})
    return eligible, excluded


def harness(world, tool, cases, cpus, timeout):
    (world / "selection.txt").write_text("".join("/work/" + row["path"] + "\n" for row in cases))
    (world / "statuses.txt").unlink(missing_ok=True)
    args = ["/usr/bin/taskset", "-c", cpus, str(tool), "/work/run-tests.php", "-q",
            "-j4", "--no-progress", "--no-color", "--offline", "--set-timeout", "6",
            "-W", "/work/statuses.txt", "-r", "/work/selection.txt", "-x"]
    start = perf_counter()
    error = None
    try:
        code, stdout, stderr, _ = invoke(mounts_for(world, {}), ["/bin/sh", "-c", WRAPPER, "harness", *args],
            cwd="/work", env={"HOME": "/tmp", "TEST_PHP_EXECUTABLE": str(tool), "NO_INTERACTION": "1"},
            seconds=timeout, memory_mb=1024)
    except Exception as fault:
        code, stdout, stderr = None, b"", b""
        error = str(fault)
    output = world / "statuses.txt"
    statuses = {}
    if output.is_file():
        for line in output.read_text(errors="replace").splitlines():
            if "\t" not in line:
                continue
            status, test = line.split("\t", 1)
            statuses[test.removeprefix("/work/")] = status
    result = {"statuses": statuses, "exit": code, "elapsed_s": round(perf_counter()-start, 3),
              "stderr": (stderr or stdout).decode(errors="replace")[-2000:]}
    if len(statuses) != len(cases):
        log = world / "harness.log"
        if log.is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 2400))
                result["harness_tail"] = stream.read().decode(errors="replace")
    if error:
        result["error"] = error
    return result


def dataset_row(case, notice):
    text = case["sections"]
    source = {key: text[key] for key in ("FILE", "STDIN", "ARGS", "ENV", "INI", "EXTENSIONS") if key in text}
    label = normalize(text["EXPECT"])
    message = (
        "Run the upstream PHPT program on PHP 8.5.13 CLI with the declared test inputs. "
        "Return the exact normalized merged output as a JSON string. Preserve internal line breaks.\n\n"
        + json.dumps(source, ensure_ascii=False, indent=2)
    )
    target = json.dumps(label, ensure_ascii=False)
    return {"id": "php-src:" + case["path"], "language": "PHP", "split": "train", "task": "phpt-native-apply",
            "oss_repo": REPO, "oss_commit": PIN, "oss_license": "PHP-3.01", "source": case["path"],
            "notice_sha256": notice, "execution_context": "upstream PHPT directory and companion fixtures",
            "verifier": {"kind": "neural_interpreter_apply", "expected_json": target},
            "messages": [{"role": "user", "content": message},
                         {"role": "assistant", "content": target, "train": True}]}


def jsonl(path, rows):
    pending = path.with_suffix(".tmp")
    pending.write_text("".join(canonical(row) + "\n" for row in rows))
    pending.replace(path)


def run(args):
    started = perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    source = extract(args.cache)
    if not tool_path().is_relative_to(Path("/nix/store")):
        raise ValueError("Expected sandbox-visible native PHP toolchain in the Nix store")
    tool = tool_path()
    notice = (source / "LICENSE").read_bytes()
    (args.out / "PHP-LICENSE.txt").write_bytes(notice)
    runtime = invoke(mounts_for(args.out, {}), [str(tool), "-r", "echo PHP_VERSION;"], cwd="/work",
                     env={"HOME": "/tmp"}, seconds=8)
    if runtime[0] or runtime[1].decode() != VERSION:
        raise ValueError(f"Native PHP must match release {VERSION}")
    cpus = ",".join(str(cpu) for cpu in sorted(os.sched_getaffinity(0))[:4])
    cases, exclusions = discover(source, args.path_filter)
    cases = cases[:args.limit] if args.limit else cases
    coverage = {"runtime": "PHP", "version": VERSION, "binary_sha256": file_sha(tool), "workers": 4,
                "repository": REPO, "revision": PIN, "archive_sha256": ARCHIVE, "license": "PHP-3.01",
                "license_sha256": sha(notice), "harness_sha256": file_sha(source / "run-tests.php")}
    identity = sha(canonical([coverage, HARNESS_PROTOCOL_SHA, args.timeout]).encode())
    verified = []
    statuses = Counter()
    receipts = []
    replay_count = 0
    batch_stats = []
    shard = args.out / "batch-status"
    shard.mkdir(exist_ok=True)
    worlds = {}
    with tempfile.TemporaryDirectory(prefix="native-phpt-bulk-") as directory:
        for index in range(0, len(cases), args.batch):
            batch = cases[index:index+args.batch]
            key = sha(canonical([identity, [row["source_sha256"] for row in batch]]).encode())
            marker = shard / (key + ".json")
            replay = marker.exists()
            if replay:
                artifact = json.loads(marker.read_text())
                replay_count += len(batch)
            else:
                artifact = {}
            for arm in ("first", "reference"):
                previous = artifact.get(arm, {"statuses": {}})
                missing = [row for row in batch if row["path"] not in previous["statuses"]]
                if not missing:
                    continue
                if arm not in worlds:
                    folder = Path(directory) / arm
                    subprocess.run(["cp", "-a", "--reflink=auto", str(source), str(folder)], check=True)
                    worlds[arm] = folder
                if not replay:
                    artifact[arm] = harness(worlds[arm], tool, missing, cpus, args.timeout)
                    continue
                retries = []
                for offset in range(0, len(missing), 32):
                    piece = harness(worlds[arm], tool, missing[offset:offset+32], cpus, args.timeout)
                    previous["statuses"].update(piece.pop("statuses"))
                    retries.append(piece)
                previous["recovered_attempts"] = retries
                artifact[arm] = previous
            write(marker, artifact)
            matched = 0
            for case in batch:
                path = case["path"]
                first = artifact.get("first", {}).get("statuses", {}).get(path, "MISSING")
                second = artifact.get("reference", {}).get("statuses", {}).get(path, "MISSING")
                statuses[f"{first}/{second}"] += 1
                if first == "PASSED" and second == "PASSED":
                    matched += 1
                    verified.append(dataset_row(case, sha(notice)))
                    receipts.append({"path": path, "source_sha256": case["source_sha256"],
                                     "program_input_sha256": case["identity"],
                                     "observation_sha256": sha(normalize(case["sections"]["EXPECT"]).encode())})
            batch_stats.append({"attempted": len(batch), "qualified": matched, "cache_hit": replay,
                                "native": {arm: {k: v for k, v in summary.items() if k != "statuses"}
                                           for arm, summary in artifact.items()}})
            print(f"PHPT {index+len(batch)}/{len(cases)} attempted, {len(verified)} qualified", flush=True)
            jsonl(args.out / "train.jsonl", verified)
            jsonl(args.out / "verified.jsonl", receipts)
            write(args.out / "report.json", coverage | {
                "eligible": len(cases), "attempted": index + len(batch), "verified": len(verified),
                "distinct_programs": len({row["program_input_sha256"] for row in receipts}),
                "distinct_observations": len({row["observation_sha256"] for row in receipts}),
                "selection_exclusions": exclusions, "native_pair_statuses": statuses,
                "cache_recovered_candidates": replay_count, "batches": batch_stats,
                "wall_seconds": round(perf_counter()-started, 3), "split": "train-only",
                "train_sha256": file_sha(args.out / "train.jsonl"),
            })
    if not verified:
        sys.exit(1)


def tool_path():
    value = shutil.which("php")
    if not value:
        raise FileNotFoundError("PHP CLI toolchain was not found")
    return Path(value).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/polyglot-bulk/php")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/polyglot-bulk/cache")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=150)
    parser.add_argument("--path-filter")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
