#!/usr/bin/env python3
"""Stream source-pinned upstream CommonJS fixtures into native-verified shared IR."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from itertools import islice
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "training")]

from build import save
from receipts import REPO_PROTOCOL, protocol, validate_handles
from distribution_pins import distribution_pins
from registry import digest, github_archive, github_tests, members, probe_path, release
from tinker_multimodal.pseudo_notation import module_document
from tinker_multimodal.pseudo_package import execute, verify_package
from tinker_multimodal.repo_artifact import checkout, publish
from tinker_multimodal.semantic_json import observation

MAX_CASES = 24
MAX_ATTEMPTS = 64


def lines(values):
    return "".join(json.dumps(value, ensure_ascii=True) + "\n" for value in values)


def key(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode())


def read(path, identity, validate):
    try:
        record = json.loads(path.read_text())
        result = record["result"]
        if record["protocol_input"] != identity or record["sha256"] != key(result):
            return None
        validate(result)
        return result
    except (OSError, KeyError, TypeError, ValueError):
        return None


def write(path, identity, result):
    save(path, json.dumps({"protocol_input": identity, "sha256": key(result), "result": result}))


def node(payload):
    return json.loads(subprocess.check_output(
        ["node", str(HERE / "inspect.mjs")], input=json.dumps(payload).encode(),
        stderr=subprocess.PIPE, timeout=100,
    ))


def equivalent(left, right):
    def canonical(value):
        return observation(json.dumps(value, allow_nan=False).encode())
    return canonical(left) == canonical(right)


def bool_js(value):
    if isinstance(value, dict) and value.get("$undefined") is True:
        return False
    if isinstance(value, dict) and value.get("$number") == "NaN":
        return False
    return True if isinstance(value, (dict, list)) else bool(value)


def fixture_gold(expected, actual):
    call = actual["calls"][0]
    if "return" not in call:
        return False
    if "equal" in expected:
        # Keep strictly matching expectations even for upstream assertions that permit coercion.
        return equivalent(call["return"], expected["equal"])
    return bool_js(call["return"]) == expected["truth"]


def example_path(file):
    path = Path(file)
    if path.suffix.lower() == ".md":
        return path.name.lower().startswith(("readme", "usage", "example")) or path.parts[0] == "docs"
    return path.suffix in (".js", ".cjs", ".mjs") and (
        probe_path(file) or path.stem.lower().startswith("example")
        or any(part in {"example", "examples", "demo", "demos"} for part in path.parts[:-1])
    )


def source_pins(candidate, cache, *, include_examples=False):
    pins = {}
    archived = {}
    for name, version in candidate["versions"].items():
        pin, raw = release(cache, name, version)
        expected = {entry["file"] for entry in candidate["members"].values() if entry["package"] == name}
        def is_notice(file):
            basename = Path(file).name.lower()
            return any(basename == term or basename.startswith((term + ".", term + "-"))
                       for term in ("license", "licence", "copying"))

        picked = members(raw, lambda file: file in expected or probe_path(file) or is_notice(file))
        if include_examples and name == candidate["name"]:
            picked.update(members(raw, example_path))
        accepted = [file for file in picked if is_notice(file)]
        origin = "npm-release"
        if not accepted:
            github = github_archive(cache, pin)
            git_notices = members(github, is_notice, max_files=24)
            accepted = list(git_notices)
            picked.update(git_notices)
            origin = "github-pinned-commit"
        if not accepted:
            raise ValueError(f"{name}: published license notice is missing")
        notice = min(accepted, key=lambda file: (file.count("/"), file.lower()))
        pin.update(license_path=notice, notice_sha256=digest(picked[notice]), license_origin=origin)
        pins[name] = pin
        archived[name] = picked
    for target, member in candidate["members"].items():
        raw = archived[member["package"]].get(member["file"])
        if raw is None or raw != candidate["sources"][target].encode():
            raise ValueError(f"{member['package']}: installed source differs from the exact npm release")
        member["sha256"] = digest(raw)
    notices = {name + "/LICENSE": archived[name][pin["license_path"]].decode() for name, pin in pins.items()}
    return pins, archived, notices


def upstream_cases(candidate, pin, archived, cache, *, include_examples=False):
    main = candidate["entry"].split("/", 1)[1]

    def inspect(files, source, source_digest):
        text = {path: raw.decode(errors="replace") for path, raw in files.items() if probe_path(path)}
        for case in node({"mode": "tests", "name": candidate["name"], "main": main, "files": text}):
            yield {**case, "origin": source, "origin_sha256": source_digest,
                   "fixture_sha256": digest(files[case["file"]]),
                   "companion_fixture_sha256": {file: digest(files[file]) for file in case["companions"]}}

    distribution = pin.get("distribution_source")
    if distribution:
        cases = list(inspect(archived, "signed-distribution-original-source", distribution["tar_sha256"]))
    else:
        cases = list(inspect(archived, "npm-release", pin["registry_integrity"]))
    if len(cases) < 6:
        try:
            tests, archive_sha = github_tests(cache, pin)
            cases += list(inspect(tests, "github-pinned-commit", archive_sha))
        except (OSError, ValueError):
            if not cases and not include_examples:
                raise
    seen = set()
    for case in cases:
        query = key([[case["fixture"]], case["env"]])
        if query in seen:
            continue
        seen.add(query)
        yield {"id": query[:20], "calls": [case["fixture"]], "env": case["env"]}, case
    if include_examples:
        yield from example_cases(candidate, pin, archived, cache, seen)


def example_cases(candidate, pin, archived, cache, seen):
    name = candidate["name"]
    main = candidate["entry"].split("/", 1)[1]

    def recover(files, source, source_digest):
        examples = {file: raw for file, raw in files.items() if example_path(file)}
        documents = [{"consumer": name, "file": file, "source": raw.decode(errors="replace")}
                     for file, raw in examples.items()]
        queries = node({"mode": "consumer", "documents": documents, "targets": [name], "main": main})
        for case in sorted(queries, key=lambda query: (-len(query["calls"]), query["file"], query["offset"])):
            calls = case["calls"]
            query = key([calls, {}])
            if query in seen:
                continue
            seen.add(query)
            file = case["file"]
            form = "documentation" if file.endswith(".md") else "executable-site"
            yield {"id": query[:20], "calls": calls, "env": {}}, {
                "file": file, "offset": case["offset"], "origin": f"{source}-{form}",
                "origin_sha256": source_digest, "fixture_sha256": digest(examples[file]),
                "companion_fixture_sha256": {}, "suite_probe": False,
            }

    yield from recover(archived, "npm-release", pin["registry_integrity"])
    try:
        raw = github_archive(cache, pin)
    except (OSError, ValueError):
        return
    yield from recover(members(raw, example_path), "github-pinned-commit", digest(raw))


def negative_control(candidate, cases):
    # All runtime-only dependency modules must be indispensable on this panel.
    removed = {}
    for name in sorted(candidate["modules"]):
        reduced = {key: value for key, value in candidate["modules"].items() if key != name}
        for case in cases:
            try:
                predicted, _ = execute("pseudo", reduced, candidate["entry"], case["fixture"])
                rejected = not equivalent(predicted, case["observable"])
            except (OSError, ValueError, RuntimeError) as err:
                text = str(err)
                # Treat inability to launch a sandbox as missing evidence, not a negative control.
                if text.startswith("runner:") or "timeout" in text:
                    raise
                rejected = "unknown module" in text
            if rejected:
                removed[name] = case["fixture"]["id"]
                break
    return removed


def qualify(args, candidate, identity, *, external_fixtures=None):
    name = candidate["name"]
    receipt = args.out / "receipts" / f"{name}.json"
    stored = read(receipt, identity, lambda value: validate_handles(args.out / "artifacts", [value["artifact"]]))
    if stored:
        return stored
    if args.distribution is not None:
        pins, archived, notices = distribution_pins(candidate, args.out / "downloads", args.distribution)
    else:
        pins, archived, notices = source_pins(candidate, args.out / "downloads",
                                              include_examples=getattr(args, "npm_examples", False))
    upstream = pins[name]
    blocked = {pin["repository"].lower().removesuffix(".git") for pin in pins.values()} & getattr(args, "excluded", set())
    if blocked:
        raise ValueError(f"prior frozen repository lineage: {', '.join(sorted(blocked))}")
    cases = []
    skipped = Counter()
    probes = (external_fixtures if external_fixtures is not None
              else upstream_cases(candidate, upstream, archived[name], args.out / "downloads",
                                  include_examples=getattr(args, "npm_examples", False)))
    for fixture, expected in islice(probes, MAX_ATTEMPTS):
        if len(cases) >= MAX_CASES:
            break
        try:
            native, _ = execute("native", candidate["sources"], candidate["entry"], fixture)
            agrees = (fixture_gold(expected["expected"], native) if "expected" in expected
                      else all("return" in call for call in native["calls"]))
            if not agrees:
                reason = "native_disagrees_with_upstream" if "expected" in expected else "consumer_call_threw_in_isolation"
                skipped[reason] += 1
                continue
            repeat, _ = execute("native", candidate["sources"], candidate["entry"], fixture)
            if not equivalent(repeat, native):
                skipped["nondeterministic_native"] += 1
                continue
            actual, _ = execute("pseudo", candidate["modules"], candidate["entry"], fixture)
            if not equivalent(actual, native):
                skipped["shared_ir_diverges"] += 1
                continue
        except (OSError, ValueError, RuntimeError) as err:
            skipped[type(err).__name__] += 1
            continue
        source = {key: expected[key] for key in ("file", "offset", "origin", "origin_sha256", "fixture_sha256",
                                         "companion_fixture_sha256", "suite_probe")}
        if "consumer" in expected:
            source["consumer"] = expected["consumer"]
        cases.append({"fixture": fixture, "observable": native, "upstream_fixture": source})
    if len(cases) < 2:
        raise ValueError(f"fewer than two upstream input observations: {len(cases)}; exclusions={dict(skipped)}")
    if len({key(case["observable"]) for case in cases}) < 2:
        raise ValueError("constant-output observation panel")
    removed = negative_control(candidate, cases)
    if set(removed) != set(candidate["modules"]):
        raise ValueError(f"untested or dispensable modules: {sorted(set(candidate['modules']) - removed.keys())}")
    contract = {"language": "lm.pseudo/1", "entry": candidate["entry"] + ".ir.json", "build_cmd": [],
                "run_interface": {"kind": "pseudo_apply", "exports": ["commonjs"]}}
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp)
        for file, module in candidate["modules"].items():
            path = target / (file + ".ir.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(module_document(module), separators=(",", ":"), ensure_ascii=True))
        for file, notice in notices.items():
            (target / file).write_text(notice)
        handle = publish(target, args.out / "artifacts", **contract)
    with checkout(args.out / "artifacts", handle["artifact_id"]) as (metadata, target):
        certification = verify_package(metadata, target, cases, public_feedback=False)
        if not certification["passed"]:
            raise ValueError("published compact shared IR did not reproduce native fixtures")
    external_pins = {f"consumer:{source['repository']}": source
                     for c in cases if (source := c["upstream_fixture"].get("consumer")) is not None
                     and source["repository"] not in {pin["repository"] for pin in pins.values()}}
    result = {
        "id": f"bulk-package/{name}", "schema": "repo-transform-cli/v1", "track": "whole_package_to_ir",
        "source_entry": candidate["entry"], "source_files": sorted(candidate["sources"]),
        "oss_repo": upstream["repository"], "oss_commit": upstream["revision"], "oss_license": upstream["license"],
        "provenance": {**pins, **external_pins}, "language": "lm.pseudo/1",
        "prompt": f"Translate the reachable CommonJS closure of {name} into executable lm.pseudo/1. "
                  "Keep module paths, relative requires, exports, call results, errors and effects. "
                  "Export each module with .ir.json appended to its original path and preserve notices.",
        "verifier": {"kind": "repo_transform_cli", "workspace_files": {**candidate["sources"], **notices},
                     "target_contract": contract, "public_cases": cases[:1], "private_cases": cases[1:]},
    }
    receipt_data = {"row": result, "artifact": handle, "ir_digest": candidate["irDigest"], "modules": candidate["members"],
                    "cases": len(cases), "band": "multimodule" if len(candidate["modules"]) > 1 else "single_module", "controls": {"missing_module": removed, "constant_output_rejected": True},
                    "exclusions": dict(skipped), "source_bytes": candidate["sourceBytes"],
                    "evidence_origins": dict(Counter(case["upstream_fixture"]["origin"] for case in cases)),
                    "execution_calls": sum(len(case["fixture"]["calls"]) for case in cases),
                    "stateful_fixtures": sum(len(case["fixture"]["calls"]) > 1 for case in cases)}
    write(receipt, identity, receipt_data)
    return receipt_data


def export(args, accepted, failures, screening, seen_historical, frozen_splits=None, families=None):
    """Split dependency-connected components together and discard forks and repeated Git releases."""
    selected, root_repos, source_digests, row_ids = [], set(), set(), set()
    exclusions = Counter()
    families = families or {}

    def lineage(url):
        original = url.lower().removesuffix(".git")
        return families.get(original, original)

    for result in sorted(accepted.values(), key=lambda value: value["row"]["id"]):
        row = result["row"]
        project = lineage(row["oss_repo"])
        repos = {lineage(pin["repository"]) for pin in row["provenance"].values()}
        if repos & seen_historical:
            exclusions["historical_repository"] += 1
        elif project in root_repos or result["ir_digest"] in source_digests or row["id"] in row_ids:
            exclusions["duplicate_repo_or_ir"] += 1
        else:
            selected.append((result, repos))
            root_repos.add(project)
            row_ids.add(row["id"])
            source_digests.add(result["ir_digest"])
    groups = []
    for result, repos in selected:
        linked = [group for group in groups if group[0] & repos]
        entries = [result]
        for old_repos, old_entries in linked:
            repos |= old_repos
            entries += old_entries
        groups = [group for group in groups if group not in linked]
        groups.append((repos, entries))
    partitions = {"train": [], "dev": []}
    qualified = {}
    for repos, entries in groups:
        held = {frozen_splits[repo] for repo in repos if frozen_splits and repo in frozen_splits}
        if len(held) > 1:
            raise ValueError("Selected dependency component mixes frozen splits")
        split = next(iter(held)) if held else ("dev" if int(key(sorted(repos))[:8], 16) % 4 == 0 else "train")
        for result in entries:
            row = {**result["row"], "split": split}
            partitions[split].append(row)
            qualified[row["id"]] = {**{k: v for k, v in result.items() if k != "row"}, "split": split,
                                    "oss_repo": row["oss_repo"], "oss_commit": row["oss_commit"],
                                    "row_sha256": key(row)}
    for split, rows in partitions.items():
        total = sorted(rows, key=lambda row: row["id"])
        save(args.out / f"{split}.jsonl", lines(total))
        for band in ("multimodule", "single_module"):
            save(args.out / f"{split}-{band}.jsonl", lines(
                row for row in total if qualified[row["id"]]["band"] == band
            ))
    exports = {path.name: digest(path.read_bytes()) for path in args.out.glob("*.jsonl")
               if path.stem in ("train", "dev")}
    origins = Counter()
    for entry in qualified.values():
        origins.update(entry.get("evidence_origins", {"legacy-upstream-assertion": entry["cases"]}))
    external = ("signed-upstream-documentation", "signed-upstream-executable-site",
                "signed-downstream-consumer", "native-downstream-dependency",
                "npm-release-documentation", "npm-release-executable-site",
                "github-pinned-commit-documentation", "github-pinned-commit-executable-site")
    external_repositories = {pin["repository"] for rows in partitions.values() for row in rows
                             for name, pin in row["provenance"].items() if name.startswith("consumer:")}
    report = {"repositories": len(qualified), "exports": exports,
              "qualified_upstream_assertions": sum(count for origin, count in origins.items() if origin not in external),
              "qualified_execution_fixtures": sum(origins.values()), "evidence_origins": dict(origins),
              "downstream_consumer_repositories": len(external_repositories),
              "execution_calls": sum(r.get("execution_calls", r["cases"]) for r in qualified.values()),
              "stateful_fixtures": sum(r.get("stateful_fixtures", 0) for r in qualified.values()),
              "rows": {split: len(rows) for split, rows in partitions.items()}, "static_screen": screening,
              "rejections": failures, "bands": dict(Counter(row["band"] for row in qualified.values())), "dedup_exclusions": dict(exclusions), "qualified": qualified}
    save(args.out / "report.json", json.dumps(report, indent=2))
    print(json.dumps({key: report[key] for key in ("repositories", "qualified_upstream_assertions", "rows")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/ir-bulk-packages")
    parser.add_argument("--installed", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--distribution", type=Path, help="qualify a signed source archive staging directory instead of npm")
    parser.add_argument("--npm-examples", action="store_true", help="recover native inputs from pinned npm and Git examples")
    parser.add_argument("--exclude-report", type=Path, action="append", default=[])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--band", choices=("all", "multimodule", "single_module"), default="all")
    args = parser.parse_args()
    if args.npm_examples and args.distribution:
        parser.error("--npm-examples requires npm source")
    args.out.mkdir(parents=True, exist_ok=True)
    roots = [args.distribution] if args.distribution else args.installed or [Path("/usr/share/nodejs")]
    catalog = {item.name: str(item) for root in roots for item in sorted(root.iterdir())
               if item.is_dir() and not item.name.startswith(("@", ".")) and (item / "package.json").is_file()}
    names = sorted(catalog)[:args.limit or None]
    historical = json.loads((ROOT / "tools/lm_pseudo/provenance.json").read_text())
    seen = {value["repository"].lower().removesuffix(".git") for value in historical.values()}
    prior = HERE.parent / "package_expansion/observed-2026-12-04.json"
    if prior.is_file():
        for result in json.loads(prior.read_text())["qualified"].values():
            seen.update(value["repository"].lower().removesuffix(".git") for value in result["sources"].values())
    for path in args.exclude_report:
        manifest = json.loads(path.read_text())
        seen.update(record["oss_repo"].lower().removesuffix(".git") for record in manifest["qualified"].values())
        for split in ("train", "dev"):
            partition = path.parent / f"{split}.jsonl"
            if partition.is_file():
                for line in partition.read_text().splitlines():
                    row = json.loads(line)
                    seen.update(pin["repository"].lower().removesuffix(".git") for pin in row["provenance"].values())
        ancestry = path.parent / "snapshots.json"
        if ancestry.is_file():
            known = json.loads(ancestry.read_text()).get("repository_families", {})
            seen.update(alias for alias, info in known.items() if alias in seen or info["family"] in seen)
            seen.update(info["family"] for alias, info in known.items() if alias in seen)
    args.excluded = seen
    fingerprint = protocol((*REPO_PROTOCOL, *(str((HERE / file).relative_to(ROOT)) for file in
                            ("collect.py", "inspect.mjs", "registry.py", "distribution_pins.py"))), (("node", "--version"), ("bwrap", "--version")))
    candidates, screening = [], Counter()
    for start in range(0, len(names), 64):
        batch = node({"mode": "screen", "catalog": catalog, "names": names[start:start + 64]})
        for result in batch:
            if "value" in result:
                value = result["value"]
                band = "multimodule" if len(value["modules"]) > 1 else "single_module"
                screening["lowerable_" + band] += 1
                if args.band in ("all", band):
                    candidates.append(value)
            else:
                reason = result["error"].split(" at ", 1)[0].split(":", 1)[0]
                screening[reason[:160]] += 1
    print(json.dumps({"installed_candidates": len(names), "screened_selected": len(candidates),
                      "rejections": dict(screening)}), flush=True)
    accepted, failures = {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(qualify, args, candidate,
                                   key([fingerprint, candidate, bool(args.distribution), args.npm_examples])): candidate["name"]
                   for candidate in candidates}
        for index, future in enumerate(as_completed(futures), 1):
            name = futures[future]
            try:
                accepted[name] = future.result()
                print(f"{name}: {accepted[name]['cases']} verified", flush=True)
            except Exception as error:
                failures[name] = str(error)[:450]
                print(f"{name}: {failures[name]}", flush=True)
            if index % 20 == 0:
                export(args, accepted, failures, dict(screening), seen)
    export(args, accepted, failures, dict(screening), seen)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
