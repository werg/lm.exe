"""Reobserve distinct, previously uncounted guest languages from one pinned fixture archive."""
import json
import sys


def worker():
    import esolangs
    from esolangs.exceptions import EsolangError

    probe = json.load(sys.stdin)
    try:
        settings = esolangs.Language(probe["language"]).settings(**probe["settings"])
        result = esolangs.run(
            probe["language"], probe["program"], stdin=probe["stdin"], settings=settings,
            seed=probe["seed"], limits=esolangs.ExecutionLimits(max_steps=probe["max_steps"]),
        )
        answer = {"status": result.status, "output": result.observation.output,
                  "error_type": type(result.error).__name__ if result.error else None}
    except EsolangError as error:
        answer = {"status": "rejected_before_run", "output": "", "error_type": type(error).__name__}
    print(json.dumps(answer, ensure_ascii=True))


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    worker()
    sys.exit(0)

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import shutil
import tarfile
import tempfile
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / "tools/polyglot_farm/expansion"), str(ROOT / "tools/operator_portfolio")]
from esoteric import ARCHIVE_SHA256, ARCHIVE_URL, LANGUAGES, REPO, REVISION, fixture_text
from hyperpolyglot.registry import catalogue, normalized
from ledger import require_train_language
from run import digest, invoke, mounts_for, write

SELECTED = {
    "b_tapemark": "two sparse grids with a shared direction",
    "bleh": "lazy bitstring functions with ordered pattern matching",
    "blindfolded_arithmetic": "six cyclic integer registers halting on division by zero",
    "clockwise": "clockwise grid traversal and bitwise input/output",
    "container": "synchronous conditional deltas across named containers",
    "eval": "stack language with quoted nested evaluation and explicit frames",
    "fargo": "token-resolved recursive definitions with numeric input and arrays",
    "forbin": "bit-valued functions, scoped definitions and range iteration",
    "hot": "head reduction over Zot-style combinators and bit streams",
    "inject": "self-modifying named text blocks and regex substitution",
    "kiss": "two-combinator head reduction with effectful underapplication",
    "slow_acv_mammalian": "accumulator and pointer over twenty-three mutable arrays",
    "taglate": "integer queue arithmetic, rotations and conditional loops",
    "three_x": "rational stack manipulation and keyed storage",
    "unsquare": "stack and accumulator language with data-dependent loops",
}
CONSERVATIVE_EXCLUSIONS = {
    "back": "previous farm inspected the language and retained no externally observable positive witness",
    "hq9": "narrow joke command set and no typed native error fixture",
    "nope": "published programs share a constant observation",
    "six_five": "digit-spelled tape-machine variant kept outside distinct-label count",
    "one_866_025_4037": "Unlambda-syntax combinatory variant kept outside distinct-label count",
    "creativescript_v2": "published manifest has no immutable Wiki revision citation",
}


def wire(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def policy(out):
    coverage = ROOT / "tools/polyglot_farm/breadth/evidence/coverage.json"
    baseline = json.loads(coverage.read_bytes())
    alien = ROOT / "runs/alien-lang-bench-v1/benchmark.jsonl"
    alien_labels = set()
    for line in alien.read_text().splitlines():
        value = json.loads(line)
        for key in ("language", "lang", "family"):
            field = value.get(key)
            if isinstance(field, str):
                alien_labels.add(normalized(field))
    registry, languages, families, _, _, _ = catalogue()
    hyper = ROOT / "tools/operator_portfolio/hyperpolyglot/registry.json"
    labels = {normalized(x) for x in baseline["reported_native_source_labels"]}
    exclusions = labels | alien_labels | set(languages) | set(families)
    result = {
        "baseline_native_labels": len(labels), "baseline_receipt_sha256": digest(coverage.read_bytes()),
        "alien_labels": sorted(alien_labels), "alien_manifest_sha256": digest(alien.read_bytes()),
        "hyperpolyglot_reservations": len(registry["reservations"]),
        "hyperpolyglot_registry_sha256": digest(hyper.read_bytes()),
        "excluded_names_and_aliases": sorted(exclusions),
        "conservative_exclusions": CONSERVATIVE_EXCLUSIONS,
        "candidate_implementation_ids": sorted(SELECTED),
    }
    write(out / "preflight.json", result)
    return exclusions, result


def launch(pinned, tool, probe):
    with tempfile.TemporaryDirectory(prefix="native-new-guest-") as directory:
        root = Path(directory)
        mounts = mounts_for(root, {}) + ["--ro-bind", str(pinned), "/upstream",
                                        "--ro-bind", str(Path(__file__).resolve()), "/observe.py"]
        status, stdout, stderr, _ = invoke(mounts, [str(tool), "-B", "/observe.py", "--worker"],
                                          cwd="/work", stdin=wire(probe).encode(),
                                          env={"PYTHONPATH": "/upstream/src", "HOME": "/tmp"},
                                          seconds=14, memory_mb=1024)
        if status != 0 or stderr or any(root.iterdir()):
            raise ValueError(f"unqualified worker observation {status}: {stderr.decode(errors='replace')[-350:]}")
        return {"guest": json.loads(stdout), "process_status": status, "stdout_sha256": digest(stdout),
                "stderr_sha256": digest(stderr), "world": []}


def fixture(manifest, spec, language, *, control=False):
    source = spec["program"] if control else fixture_text(manifest, spec, "source")
    if not source or len(source.encode()) > 12000:
        raise ValueError("outside the bounded textual fixture scope")
    return {"language": language, "program": source, "stdin": spec.get("stdin", ""),
            "settings": spec.get("settings", {}), "seed": spec.get("seed"),
            "max_steps": spec.get("max_steps", 300_000)}


def collect_language(key, pinned, tool, excluded, records, protocol):
    result_path = records / (key + ".json")
    if result_path.exists():
        saved = json.loads(result_path.read_text())
        if saved["protocol"] == protocol:
            return saved
    path = LANGUAGES / key / "tests/cases.toml"
    manifest = pinned / path
    source = tomllib.loads(manifest.read_text())
    curation = tomllib.loads((manifest.parent.parent / "language.toml").read_text())
    language = source["language"]
    if (normalized(language) in excluded or curation.get("curation", {}).get("bf_derivative")
            or key in CONSERVATIVE_EXCLUSIONS or not source.get("oldid")):
        raise ValueError(f"Disallowed language lineage or absent published attribution: {language}")
    receipt = {"language": language, "implementation": key, "semantics": SELECTED[key],
               "fixture_path": path.as_posix(), "fixture_sha256": digest(manifest.read_bytes()),
               "published_revision": "https://esolangs.org/w/index.php?oldid=" + str(source["oldid"]),
               "protocol": protocol, "accepted": [], "controls": [], "omissions": {}}
    for spec in source.get("examples", []):
        name = spec["id"]
        try:
            if spec.get("decode") or spec.get("stop", "halt") not in {"halt", "eof"}:
                raise ValueError("requires projected output or incomplete execution")
            expected = fixture_text(manifest, spec, "expected")
            if not expected:
                raise ValueError("no nonempty published output")
            work = fixture(manifest, spec, language)
            first, second = (launch(pinned, tool, work) for _ in range(2))
            status = "completed" if spec.get("stop", "halt") == "halt" else "input_exhausted"
            if first != second or first["guest"]["status"] != status or first["guest"]["output"] != expected:
                raise ValueError("native replay disagrees with cited fixture or repeat")
            receipt["accepted"].append({"case": name, "probe": work, "observation": first,
                                         "source_sha256": digest(work["program"].encode()),
                                         "input_sha256": digest(work["stdin"].encode())})
        except (ValueError, RuntimeError, OSError) as exc:
            receipt["omissions"][name] = str(exc)[:280]
    if receipt["accepted"]:
        # Prefer substantive halt/parser errors to EOF, which is an authored
        # positive result for some guest programs.
        controls = sorted(enumerate(source.get("spec_triggers", [])),
                          key=lambda item: (item[1]["expect"] not in {"HaltError", "ProgramError"}, item[0]))
        for position, spec in controls:
            if not spec["expect"].endswith("Error"):
                continue
            try:
                work = fixture(manifest, spec, language, control=True)
                first, repeat = (launch(pinned, tool, work) for _ in range(2))
                if (first != repeat or first["guest"]["error_type"] != spec["expect"]
                        or first["guest"]["status"] == "completed"):
                    raise ValueError("published failure class did not reproduce")
                if any(first["guest"] == entry["observation"]["guest"] for entry in receipt["accepted"]):
                    raise ValueError("native failure control did not distinguish an admitted observation")
                receipt["controls"].append({
                    "index": position, "probe": work, "expected_error": spec["expect"], "observation": first,
                    "source_sha256": digest(work["program"].encode()), "claim": spec.get("claim"),
                })
            except (ValueError, RuntimeError, OSError) as exc:
                receipt["omissions"][f"control:{position}"] = str(exc)[:280]
            if len(receipt["controls"]) == 2:
                break
    write(result_path, receipt)
    return receipt


def row_for(receipt, entry):
    query = entry["probe"]
    answer = entry["observation"]["guest"]
    prompt = (
        "Execute the provided guest program with the given input, dialect settings and seed. "
        "Return a single JSON object with status, output and error_type. "
        "Use completed when the program terminates and input_exhausted when it stops requesting further input. "
        "Use null when there is no error type. Preserve every output character.\n\n"
        + wire(query)
    )
    row = {
        "id": f"native-published-guest/{receipt['implementation']}/{entry['case']}", "split": "train",
        "task": "esoteric-operational-apply", "track": "native_guest_published_fixture",
        "task_mode": "neural_interpreter_apply", "language": receipt["language"], "passed": True,
        "oss_repo": "https://github.com/" + REPO, "oss_commit": REVISION, "oss_license": "GPL-3.0-or-later",
        "source_sha256": entry["source_sha256"], "fixture_sha256": receipt["fixture_sha256"],
        "source_path": receipt["fixture_path"], "published_case": receipt["published_revision"],
        "native_observation_sha256": digest(wire(entry["observation"]).encode()),
        "messages": [{"role": "user", "content": prompt},
                     {"role": "assistant", "content": wire(answer), "train": True}],
        "verifier": {"kind": "neural_interpreter_apply", "expected_json": wire(answer)},
    }
    require_train_language(row)
    return row


def render(rows):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, dispatch_unified_verifier

    model = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    longest = 0
    for row in rows:
        native = row["verifier"]["expected_json"]
        altered = json.loads(native)
        altered["output"] += "\0"
        if not dispatch_unified_verifier(row, native)["passed"] or dispatch_unified_verifier(row, wire(altered))["passed"]:
            raise ValueError("trainer changed exact output semantics")
        datums, length = build_multimodal_sft_datums(renderer, TrainOnWhat.CUSTOMIZED,
                                                       row, max_ctx=16384, repo_root=ROOT)
        if len(datums) != 1 or not any(weight > 0 for weight in datums[0].loss_fn_inputs["weights"].data):
            raise ValueError("normal trainer did not supervise the native answer")
        longest = max(longest, length)
    return {"model": model, "datums": len(rows), "max_context_tokens": longest}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "runs/polyglot-breadth/published-guests")
    cli.add_argument("--archive", type=Path, default=ROOT / "runs/esoteric-published/cache" / (REVISION + ".tar.gz"))
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    records = args.out / "receipts"
    records.mkdir(exist_ok=True)
    excluded, preflight = policy(args.out)
    # This lane uses the already acquired immutable archive. There is no network acquisition.
    source = args.archive.read_bytes()
    if digest(source) != ARCHIVE_SHA256:
        raise ValueError("published interpreter archive hash changed")
    tool = Path(shutil.which("python3.13")).resolve(strict=True)
    runtime_sha = digest(tool.read_bytes())
    protocol = digest(wire([preflight, ARCHIVE_SHA256, runtime_sha, digest(Path(__file__).read_bytes())]).encode())
    with tempfile.TemporaryDirectory() as work:
        with tarfile.open(fileobj=BytesIO(source), mode="r:gz") as archive:
            archive.extractall(work, filter="data")
        pinned = Path(work) / ("esolangs-" + REVISION)
        notice = (pinned / "LICENSE").read_bytes()
        manifest = tomllib.loads((pinned / "pyproject.toml").read_text())
        if manifest["project"]["license"] != "GPL-3.0-or-later":
            raise ValueError("source fixture project's license changed")
        def collect(key):
            try:
                result = collect_language(key, pinned, tool, excluded, records, protocol)
                print(key, len(result["accepted"]), "positive;", len(result["controls"]), "actual native failures", flush=True)
                return result
            except (ValueError, OSError, RuntimeError) as exc:
                return {"implementation": key, "error": str(exc)[:280]}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            receipts = list(pool.map(collect, sorted(SELECTED)))
    (args.out / "LICENSE").write_bytes(notice)
    (args.out / "upstream.tar.gz").write_bytes(source)
    suitable = [r for r in receipts if r.get("accepted") and r.get("controls")]
    rows, seen = [], set()
    for receipt in suitable:
        for entry in receipt["accepted"]:
            identity = (receipt["language"], entry["source_sha256"], entry["input_sha256"], wire(entry["probe"]["settings"]))
            if identity not in seen:
                seen.add(identity)
                rows.append(row_for(receipt, entry))
    trainer = render(rows)
    raw = "".join(wire(row) + "\n" for row in rows).encode()
    report = {
        "guests": sorted({row["language"] for row in rows}),
        "train_rows": len(rows), "distinct_programs": len({row["source_sha256"] for row in rows}),
        "rows_per_language": dict(Counter(row["language"] for row in rows)), "exports": {"train": digest(raw)},
        "actual_native_failure_controls": sum(len(r["controls"]) for r in suitable),
        "native_failure_kinds": dict(Counter(c["expected_error"] for r in suitable for c in r["controls"])),
        "runtime_projects": 1, "fixture_projects": 1, "runtime": str(tool), "runtime_sha256": runtime_sha,
        "repo": "https://github.com/" + REPO, "revision": REVISION, "fixture_archive_sha256": ARCHIVE_SHA256,
        "fixture_archive_url": ARCHIVE_URL, "license_sha256": digest(notice),
        "preflight_sha256": digest((args.out / "preflight.json").read_bytes()),
        "receipts_sha256": digest(wire(receipts).encode()), "trainer": trainer,
        "unqualified": {r["implementation"]: r.get("error", r.get("omissions")) for r in receipts if r not in suitable},
    }
    if rows:
        (args.out / "train.jsonl").write_bytes(raw)
    write(args.out / "native.private.json", receipts)
    write(args.out / "report.json", report)
    print(json.dumps(report, indent=2))
    if not rows:
        raise ValueError("No additional published guest language qualified")


if __name__ == "__main__":
    main()
