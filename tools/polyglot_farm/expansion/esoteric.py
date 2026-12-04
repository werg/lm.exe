"""Replay revision-cited published programs against pinned guest runtimes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory
import tomllib
from urllib.request import urlopen

if sys.argv[1:] != ["--worker"]:
    from run import ROOT, digest, invoke, mounts_for, safe_path, write

REPO = "bangyen/esolangs"
REVISION = "203bf6fcd8f1bea0f73b2fba61d17aee0086aae6"
ARCHIVE_SHA256 = "39fcdbd6545f02bec2b81f28ede00bae81ad714f1d3e6de4be18bdb5b521f441"
ARCHIVE_URL = f"https://codeload.github.com/{REPO}/tar.gz/{REVISION}"
LANGUAGES = Path("src/esolangs/languages")
SELECTED = {
    "algebraic_programming_language": ("floor-ceiling", "input-order", "div-mod", "implied-multiplication"),
    "back": ("reflect-once", "reflect-twice"),
    "befunge": ("factorial", "fibonacci", "fizzbuzz", "calculator", "calculator-2", "a-plus-b"),
    "brainfuck": ("cell-size", "quine-505"),
    "brainif": ("echo-e", "echo-e-other"),
    "chicken": ("quine", "a-plus-b"),
    "circlefuck": ("quine-short",),
    "deadfish": ("exact-trap", "past-trap", "underflow"),
    "egl": ("output-grid", "loop-sets-cell"),
    "emblema": ("double-3", "divide-by-3"),
    "false": ("factorial-5", "fibonacci-10", "99-bottles"),
    "fish": ("cat-stdin", "tiny-cat", "fibonacci", "lucas"),
    "fractran": ("multiply-3-4", "multiply-6-7", "multiply-0-5"),
    "laserfuck": ("rng-seed0", "rng-seed1"),
    "malbolge": ("cat",),
    "nandypants": ("nand-writes",),
    "nybbleist": ("ascii-predecessor", "copy"),
    "shakespeare": ("truth-machine-zero", "cat"),
    "slashes": ("roman-calculator", "decimal-to-unary", "unary-to-decimal", "thue-morse", "fibonacci"),
    "sonata": ("apple", "apple-substring", "two-tag-collatz"),
    "stisp": ("simple", "eval-cons"),
    "subleq": ("trace-loop", "hi-any-halt"),
    "super_snusp": ("cat-as-published",),
    "thue": ("multiply", "unary-to-decimal", "kolakoski"),
    "underload": ("factorial", "fibonacci-decimal", "look-and-say", "rule-110", "binary-counting-tm"),
    "unlambda": ("palindrome-e", "parse-number", "print-numeral"),
    "whitespace": ("truth-machine-0",),
}
# Keep distinctive variants separate in the evidence but count conservatively.
COUNT_EXCLUSIONS = {
    "back": "Only observed the interpreter’s own serialized tape, beyond the published halt claim.",
    "nandypants": "Selected assertion uses downstream-authored source, not a published guest program.",
}
CANONICAL = {
    "befunge": "Befunge",
    "fish": "><>",
    "slashes": "///",
    "brainfuck": "Brainfuck",
    "subleq": "SUBLEQ",
    "shakespeare": "Shakespeare Programming Language",
    "super_snusp": "SNUSP",
}


def acquire(cache):
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / f"{REVISION}.tar.gz"
    if file.exists():
        content = file.read_bytes()
    else:
        with urlopen(ARCHIVE_URL, timeout=30) as response:
            content = response.read(32 * 1024 * 1024 + 1)
    if digest(content) != ARCHIVE_SHA256:
        raise ValueError("Pinned archive SHA-256 mismatch")
    if not file.exists():
        file.write_bytes(content)
    return content


def fixture_text(manifest, case, key):
    if f"{key}_file" in case:
        return (manifest.parent / safe_path(case[f"{key}_file"])).read_bytes().decode("utf-8")
    return case.get(key, "")


def decode(name, output):
    if name in {"bits_lsb", "bits_msb"}:
        bits = [char for char in output if char in "01"]
        chunks = ("".join(bits[start:start+8]) for start in range(0, len(bits)-7, 8))
        return "".join(chr(int(chunk[::-1] if name == "bits_lsb" else chunk, 2)) for chunk in chunks)
    if name == "unpad":
        return "\n".join(line.strip(" \0") for line in output.split("\n"))
    if name == "acgt":
        return output.translate(str.maketrans("ACGT", "NNNN"))
    if name == "codes":
        return "".join(str(ord(char)) for char in output)
    if name is None:
        return output
    raise ValueError(f"Unsupported output decoding {name}")


def worker():
    import esolangs
    item = json.load(sys.stdin)
    settings = esolangs.Language(item["language"]).settings(**item["settings"])
    limit = esolangs.ExecutionLimits(max_steps=item["max_steps"])
    outcome = esolangs.run(item["language"], item["source"], stdin=item["stdin"],
                           seed=item["seed"], settings=settings, limits=limit)
    print(json.dumps({"status": outcome.status, "output": decode(item["decode"], outcome.observation.output),
                      "error_type": type(outcome.error).__name__ if outcome.error else None}))


def matches(outcome, status, expected):
    return outcome["status"] == status and outcome["output"] == expected


def evaluate(case, repo, tool):
    key, program_id = case
    receipt = {"id": f"{key}/{program_id}", "implementation_id": key}
    try:
        relative = LANGUAGES / key / "tests/cases.toml"
        manifest = repo / relative
        data = tomllib.loads(manifest.read_text())
        spec = next(row for row in data["examples"] if row["id"] == program_id)
        receipt.update(language=CANONICAL.get(key, data["language"]), fixture=str(relative),
                       published_source=f"https://esolangs.org/w/index.php?oldid={data['oldid']}")
        source = fixture_text(manifest, spec, "source")
        expected = fixture_text(manifest, spec, "expected")
        identity = tomllib.loads((manifest.parent.parent / "language.toml").read_text())
        excluded = COUNT_EXCLUSIONS.get(key)
        if not excluded and identity.get("curation", {}).get("bf_derivative"):
            excluded = "Brainfuck derivative, retained as an executed variant."
        if (not data["oldid"] or not source or not ("expected" in spec or "expected_file" in spec)
                or spec.get("source_file", "").endswith(".png")):
            raise ValueError("Missing cited program, textual source, or upstream outcome")
        stop = spec.get("stop", "halt")
        payload = {"language": data["language"], "source": source, "stdin": spec.get("stdin", ""),
                   "settings": spec.get("settings", {}), "seed": spec.get("seed"), "decode": spec.get("decode"),
                   "max_steps": spec.get("max_steps", 300_000)}
        target = {"halt": "completed", "eof": "input_exhausted", "steps": "limit"}[stop]
        receipt.update(source_sha256=digest(source.encode()), stdin_sha256=digest(payload["stdin"].encode()),
                       fixture_sha256=digest(manifest.read_bytes()), source_bytes=len(source.encode()),
                       expected=expected, stop=stop, settings=payload["settings"],
                       source_note=spec.get("note"), count_exclusion=excluded)
        observed = []
        for _ in range(2):
            with TemporaryDirectory(prefix="native-esoteric-") as directory:
                root = Path(directory)
                mounts = mounts_for(root, {}) + ["--ro-bind", str(repo), "/upstream",
                                                "--ro-bind", str(Path(__file__).resolve()), "/replay.py"]
                status, stdout, stderr, _ = invoke(mounts, [str(tool), "-B", "/replay.py", "--worker"],
                    cwd="/work", stdin=json.dumps(payload).encode(),
                    env={"PYTHONPATH": "/upstream/src", "HOME": "/tmp"}, seconds=14, memory_mb=1024)
                if status or stderr:
                    raise ValueError(f"Interpreter exited {status}: {stderr.decode(errors='replace')[-350:]}")
                if any(root.iterdir()):
                    raise ValueError("Guest changed files in its working directory")
                value = json.loads(stdout)
                observed.append(value)
        receipt["observed"] = observed
        exact = all(matches(result, target, expected) for result in observed)
        prefix = all(result["status"] == target and result["output"].startswith(expected) for result in observed)
        receipt["bounded_prefix_passed"] = stop == "steps" and bool(expected) and prefix and observed[0] == observed[1]
        receipt["passed"] = stop != "steps" and exact and observed[0] == observed[1]
        receipt["changed_expected_rejected"] = not matches(observed[0], target, expected + "\0")
        if receipt["passed"] and not receipt["changed_expected_rejected"]:
            raise ValueError("Changed expected output unexpectedly accepted")
    except Exception as error:
        receipt.update(passed=False, error=str(error))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/esoteric-published/verification.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/esoteric-published/cache")
    parser.add_argument("--language", action="append", choices=SELECTED)
    args = parser.parse_args()
    tool = Path(shutil.which("python3.13") or shutil.which("python3.12") or "/missing-python").resolve(strict=True)
    content = acquire(args.cache)
    chosen = args.language or list(SELECTED)
    cases = [(name, program) for name in chosen for program in SELECTED[name]]
    with TemporaryDirectory(prefix="native-languages-upstream-") as extracted:
        with tarfile.open(fileobj=BytesIO(content), mode="r:gz") as archive:
            archive.extractall(extracted, filter="data")
        repo = Path(extracted) / f"esolangs-{REVISION}"
        catalog = {}
        for file in sorted((repo / LANGUAGES).glob("*/tests/cases.toml")):
            data = tomllib.loads(file.read_text())
            catalog[file.parent.parent.name] = len(data.get("examples", []))
        with ThreadPoolExecutor(max_workers=8) as pool:
            receipts = list(pool.map(lambda item: evaluate(item, repo, tool), cases))
        license_id = digest((repo / "LICENSE").read_bytes())
    passed = sorted({row["language"] for row in receipts
                     if row.get("passed") and row["expected"] and not row["count_exclusion"]})
    distinct_outcomes = {name: len({row["expected"] for row in receipts
                                  if row.get("passed") and row["language"] == name}) for name in passed}
    data = {"repo": f"https://github.com/{REPO}", "revision": REVISION, "archive_sha256": ARCHIVE_SHA256,
            "upstream_license_sha256": license_id, "tool": str(tool), "tool_sha256": digest(tool.read_bytes()),
            "qualified_guests": passed, "distinct_exact_outcomes_per_qualified_guest": distinct_outcomes,
            "configured_programs": len(cases),
            "upstream_published_examples_per_implementation": catalog, "receipts": receipts}
    write(args.out, data)
    print(json.dumps({"qualified_guests": passed, "exact_programs": sum(r["passed"] for r in receipts),
                      "bounded_prefix_observations": sum(r.get("bounded_prefix_passed", False) for r in receipts),
                      "attempted_programs": len(cases), "receipt": str(args.out)}, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        main()
