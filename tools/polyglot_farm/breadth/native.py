"""Qualify published CUE, Futhark and Koka cases using bounded native runtimes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bulk"))
from ple import CPU, invoke, mounts_for  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
PINS = {
    "CUE": ("cue-lang/cue", "81b90d2963ed1d60b99306e45507fe6d73f37bb5", "Apache-2.0", "cue-0.18.0"),
    "Koka": ("koka-lang/koka", "facb7932ce6871fdb063f762a304bd8238f35fba", "Apache-2.0", "koka-3.2.9"),
    "Futhark": ("diku-dk/futhark", "f547a39abb1f3773f7cdb324ec8ea7cb8cf13ea0", "ISC", "futhark-0.27.1"),
}


def digest(raw):
    return sha256(raw).hexdigest()


def wire(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def dump(path, rows):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(wire(row) + "\n" for row in rows))
    tmp.replace(path)


def sandbox(work, argv, stdin=b"", *, seconds=20, compiler=False):
    rc, stdout, stderr, _ = invoke(mounts_for(work, {}), ["/usr/bin/taskset", "-c", CPU, *map(str, argv)],
        cwd="/work", stdin=stdin, env={"HOME": "/tmp", "XDG_CACHE_HOME": "/tmp", "GOTOOLCHAIN": "local",
        "GHCRTS": "-N1", "CC": "/usr/bin/gcc", "CUE_REGISTRY": "none"}, seconds=seconds, memory_mb=4096 if compiler else 2048)
    if rc or (stderr and not compiler):
        raise ValueError(f"status {rc}: {(stderr or stdout).decode(errors='replace')[-350:]}")
    return stdout


def futhark_cases(root):
    for path in sorted((root / "tests").rglob("*.fut"), key=lambda p: digest(p.relative_to(root).as_posix().encode())):
        raw = path.read_bytes()
        if len(raw) > 12_000:
            continue
        text = raw.decode()
        if not re.search(r"^(?:entry|def|let) main\b", text, re.M) or re.search(r'^\s*import\s+', text, re.M):
            continue
        for match in re.finditer(r"^--\s*input\s*\{([^{}\n]*)\}\s*output\s*\{([^{}\n]*)\}\s*$", text, re.M):
            offset = text[:match.start()].count("\n") + 1
            yield path, offset, {path.name: text}, [path.name], match[1].strip(), match[2].strip()


def cue_cases(root):
    tests = root / "cmd/cue/cmd/testdata/script"
    for path in sorted(tests.glob("*.txtar"), key=lambda p: digest(p.name.encode())):
        source = path.read_text()
        if len(source) > 16_000 or re.search(r"auth|registry|fuzz|vuln", path.stem):
            continue
        parts = re.split(r"^-- ([^\r\n]+) --\r?\n", source, flags=re.M)
        commands = [s for line in parts[0].splitlines() if (s := line.strip()) and not s.startswith("#")]
        if len(commands) < 2 or not re.match(r"^(?:exec )?cue (?:eval|export|def)\b", commands[0]):
            continue
        match = re.fullmatch(r"cmp stdout ([\w.-]+)", commands[1])
        if not match:
            continue
        files = dict(zip(parts[1::2], parts[2::2], strict=True))
        args = shlex.split(commands[0].removeprefix("exec "))[1:]
        gold = files.pop(match[1], None)
        if gold is None or any(not re.fullmatch(r"[\w.-]+\.(cue|json|yaml|yml)", name) for name in files):
            continue
        if not any(name.endswith(".cue") for name in files) or any(
            x == "-" or x.startswith("/") or "$" in x or ".." in x for x in args
        ):
            continue
        yield path, 1, files, args, "", gold


def koka_cases(root):
    paths = sorted((root / "test").rglob("*.kk.out"), key=lambda p: digest(p.relative_to(root).as_posix().encode()))
    # Keep authored executable outcomes and discard compile-time type listings.
    for expected in paths:
        path = expected.with_suffix("")
        if not path.is_file() or path.stat().st_size > 8000:
            continue
        program = path.read_text()
        gold, sep, _ = expected.read_text().partition("\n \n")
        if not sep or not gold or not re.search(r"^fun main\(", program, re.M):
            continue
        if re.search(r"random|std/os/|std/async/", program):
            continue
        yield path, 1, {path.name: program}, [path.name], "", gold + "\n"


def check(guest, native, case, root):
    path, index, sources, args, stdin, gold = case
    relative = path.relative_to(root).as_posix()
    identity = digest(wire([guest, relative, index, sources, args, stdin]).encode())
    repo, revision, license_id, _ = PINS[guest]
    row = {"id": f"native-breadth/{guest.lower()}/{identity}", "language": guest, "source_path": relative,
           "source_case": index, "source_sha256": digest(path.read_bytes()),
           "oss_repo": repo, "oss_commit": revision, "oss_license": license_id}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for name, content in sources.items():
                (work / name).write_text(content)
            if guest == "Futhark":
                expected = sandbox(work, [native, "dataset", "-b"], (gold + "\n").encode())
                first = sandbox(work, [native, "run", *args], (stdin + "\n").encode())
                sandbox(work, [native, "c", "-o", "native-program", *args])
                second = sandbox(work, ["/work/native-program"], (stdin + "\n").encode())
                if any(sandbox(work, [native, "dataset", "-b"], value) != expected for value in (first, second)):
                    raise ValueError("upstream typed value differs")
                value = first.decode().strip()
            elif guest == "Koka":
                sandbox(work, [native, "-v0", "-j1", "-c", "-o", "/work/native-program", *args],
                        seconds=60, compiler=True)
                first, second = (sandbox(work, ["/work/native-program"]) for _ in range(2))
                if first != gold.encode() or second != first:
                    raise ValueError(f"upstream stdout differs: {first[:100]!r}")
                value = first.decode()
            else:
                first, second = (sandbox(work, [native, *args]) for _ in range(2))
                if first != gold.encode() or second != first:
                    raise ValueError("upstream stdout differs")
                value = first.decode()
    except (OSError, ValueError, UnicodeError) as error:
        return {**row, "error": str(error)}, None
    description = ("Execute the pinned Koka program and return its exact stdout as a JSON string." if guest == "Koka" else
                   "Evaluate the pinned Futhark program with the given stdin and return the typed stdout as a JSON string."
                   if guest == "Futhark" else
                   "Evaluate the given CUE workspace under the stated command and return exact stdout as a JSON string.")
    expected_json = wire(value)
    row.update(split="train", track="source_execution", verifier={"kind": "neural_interpreter_apply", "expected_json": expected_json},
               messages=[{"role": "user", "content": description + "\n" + wire({"files": sources, "arguments": args, "stdin": stdin})},
                         {"role": "assistant", "content": expected_json, "train": True}])
    return {"id": row["id"], "input_sha256": identity, "value_sha256": digest(first),
            "second_sha256": digest(second), "fixture": relative, "case": index}, row


def checkpointed(guest, native, case, root, checkpoints, fingerprint):
    path, index, sources, args, stdin, gold = case
    key = digest(wire([fingerprint, path.relative_to(root).as_posix(), index, sources, args, stdin, gold]).encode())
    target = checkpoints / f"{key}.json"
    if target.is_file():
        item = json.loads(target.read_bytes())
        if item["fingerprint"] != key:
            raise ValueError(f"{target}: stale checkpoint")
        return item["receipt"], item["row"]
    receipt, row = check(guest, native, case, root)
    temp = target.with_suffix(".tmp")
    temp.write_text(wire({"fingerprint": key, "receipt": receipt, "row": row}) + "\n")
    temp.replace(target)
    return receipt, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/polyglot-breadth")
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--guest", choices=PINS)
    args = parser.parse_args()
    for guest, collector in (("CUE", cue_cases), ("Futhark", futhark_cases), ("Koka", koka_cases)):
        if args.guest and guest != args.guest:
            continue
        repo, revision, _, tool_tag = PINS[guest]
        root = args.out / "sources" / guest.lower()
        actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if actual != revision or subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"]):
            raise ValueError(f"{guest}: input checkout is not the immutable upstream revision")
        native = next(Path("/nix/store").glob(f"*-{tool_tag}/bin/{guest.lower()}"))
        dest = args.out / guest.lower()
        dest.mkdir(exist_ok=True, parents=True)
        cases = list(collector(root))
        checkpoints = dest / "checkpoints"
        checkpoints.mkdir(exist_ok=True)
        runtime_sha256 = digest(native.read_bytes())
        fingerprint = [revision, runtime_sha256, digest(Path(__file__).read_bytes())]
        with ThreadPoolExecutor(max_workers=4) as executor:
            outcomes = list(executor.map(lambda c: checkpointed(guest, native, c, root, checkpoints, fingerprint),
                                         cases[:args.limit]))
        rows = [row for _, row in outcomes if row]
        dump(dest / "train.jsonl", rows)
        dump(dest / "native.jsonl", [record for record, _ in outcomes])
        (dest / "LICENSE").write_bytes((root / "LICENSE").read_bytes())
        report = {"guest": guest, "repo": repo, "revision": revision, "eligible": len(cases), "attempted": len(outcomes),
                  "verified": len(rows), "distinct_programs": len({r["source_sha256"] for r in rows}),
                  "distinct_outcomes": len({r["verifier"]["expected_json"] for r in rows}),
                  "exports": {"train": digest((dest / "train.jsonl").read_bytes())}, "runtime_sha256": runtime_sha256,
                  "errors": Counter(r["error"] for r, row in outcomes if row is None)}
        (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(guest, len(rows), "/", len(outcomes), flush=True)


if __name__ == "__main__":
    main()
