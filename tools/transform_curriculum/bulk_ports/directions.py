"""Qualify cross-language native ports in each available target runtime."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import tempfile

from collect import (CONTRACTS, DEFAULT, FAMILIES, LANGUAGES, PINS, ROOT, TARGET, dump, prepare,
                     save, sha, store_rows)
from curriculum import load
from tinker_multimodal import repo_snapshot, transform_script
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.transform_cli import build_native, mismatches, observe

HERE = Path(__file__).resolve().parent
ENTRIES = {"python": "main.py", "javascript": "main.cjs", "go": "main.go", "ruby": "main.rb"}


def language(engine):
    # The source materializer compiles the original TypeScript packages to CommonJS.
    return "javascript" if LANGUAGES[engine] == "typescript" else LANGUAGES[engine]


def contract(engine):
    lang = language(engine)
    return TARGET if lang == "go" else {"language": lang, "entry": ENTRIES[lang], "build_cmd": [],
                                         "run_interface": {"kind": "cli", "exports": ["program"]}}


def files_for(args, family, engine):
    path = args.out / family / engine / "source-files.json"
    if path.exists():
        files = load(path)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            files, _, _, _ = prepare(args, Path(tmp), family, engine)
    receipt = load(args.out / family / engine / "native.json")
    if {p: sha(s) for p, s in files.items()} != receipt["source_file_sha256"]:
        raise ValueError(f"{engine} source bytes differ from native receipt")
    return files


def b64(value):
    return base64.b64encode(dump(value).encode()).decode()


def cases(family, panel, selected, engine):
    records = sorted((panel[k] for k in selected), key=lambda r: r["input_sha256"])
    # Put one valid and one rejected example in public when the suite supplies both.
    public = [next(r for r in records if r["expected"]["ok"])]
    rejected = next((r for r in records if not r["expected"]["ok"]), None)
    if rejected:
        public.append(rejected)
    elif len(records) > 2:
        public.append(records[1])
    hidden = [r for r in records if r not in public]
    if not hidden:
        raise ValueError("no concealed documents")
    groups = [[r] for r in public] + [hidden[i:i + 32] for i in range(0, len(hidden), 32)]
    with tempfile.TemporaryDirectory() as tmp:
        empty = repo_snapshot.snapshot(Path(tmp))
    out = [{"argv": [] if language(engine) == "go" else [family], "stdin": b64([r["input"] for r in group]),
            "stdout_codec": "toml-test-batch" if family == "toml" else "decoder-batch",
            "expected": {"exit": 0, "stdout": b64([r["expected"] for r in group]), "stderr": "",
                         "world_sha256": empty}, "lineage": [r["upstream"] for r in group]} for group in groups]
    return out[:len(public)], out[len(public):]


def task(family, source, target, files, public, private, native_report):
    a, b = PINS[source], PINS[target]
    fixture = PINS[FAMILIES[family][0]]
    provenance = [{"repo": fixture["repository"], "revision": fixture.get("data_revision", fixture["revision"]),
                   "license": fixture["license"]}]
    if "python-json-patch" in (source, target):
        companion = PINS["python-json-pointer"]
        provenance.append({"repo": companion["repository"], "revision": companion["revision"], "license": companion["license"]})
    spec = contract(target)
    semantics = CONTRACTS.get(family, "Parse each TOML document and emit the toml-test typed JSON representation.")
    return {"id": f"directed/{family}/{source}-to-{target}", "schema": "repo-transform-cli/v1", "split": "train",
            "track": "whole_workload_translation", "domain": family, "lang": language(target), "language": language(target),
            "source_language": language(source), "upstream_source_language": LANGUAGES[source],
            "upstream_target_language": LANGUAGES[target], "source_files": sorted(files), "source_entry": ENTRIES[language(source)],
            "repo_id": a["repository"], "oss_repo": a["repository"], "oss_commit": a["revision"], "oss_license": a["license"],
            "target_oss_repo": b["repository"], "target_oss_commit": b["revision"], "target_oss_license": b["license"],
            "provenance": provenance, "oracle_evidence_sha256": native_report,
            "prompt": f"Port this complete {language(source)} decoder workload to {language(target)}. {semantics} "
                      "Read a JSON array from stdin and write one JSON result in input order for each request. "
                      'Return {"ok":true,"value":...} for success or {"ok":false} for rejection. '
                      "Rejected results may include a string error description. Preserve stderr, exit status, "
                      "final files and upstream notices. The target runs offline. "
                      + ("The first CLI argument selects " + family + "." if spec != TARGET else "The executable takes no arguments."),
            "verifier": {"kind": "repo_transform_cli", "workspace_files": files, "target_contract": spec,
                         "public_cases": public, "private_cases": private}}


def write_files(root, files):
    for name, body in files.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body)


def verify_route(args, family, source, target, all_files, native, panel, case_ids, report_hash):
    public, private = cases(family, panel, case_ids, target)
    src, dst = all_files[source], all_files[target]
    row = task(family, source, target, src, public, private, report_hash)
    rid = row["id"]
    key = sha(dump([row, dst, args.implementation]))
    receipt = args.release / "verified" / (key + ".json")
    if receipt.is_file():
        return row, load(receipt)
    # Re-observe the actual source on the same batched inputs. Source and target ABIs differ only by selector.
    for case in [*public, *private]:
        src_case = dict(case, argv=[] if language(source) == "go" else [family])
        actual, _ = observe(src_case, native[source])
        if diff := mismatches(src_case, actual):
            raise ValueError(f"fresh source mismatch {diff}")
    with tempfile.TemporaryDirectory() as tmp, create_interactive_env(
        row, artifact_dir=Path(tmp), repo_store=args.release / "artifacts", max_turns=256
    ) as env:
        solution = dict(dst)
        for name, content in src.items():
            if Path(name).name.upper().startswith(("LICENSE", "NOTICE", "COPYING")):
                solution["source-notices/" + name] = content
        edits = [{"file": "dst://" + path, "content": value} for path, value in sorted(solution.items())]
        for offset in range(0, len(edits), 12):
            wrote = env.step(format_tool_call("repo.edit", {"edits": edits[offset:offset + 12]}))
            if not wrote.tool_result["ok"]:
                raise ValueError(wrote.tool_result)
        checked = env.step(format_tool_call("repo.run_test", {})).tool_result
        if not checked["passed"]:
            raise ValueError(f"public grade: {checked}")
        submission = env.step("Publish the complete target implementation.")
        if not submission.passed:
            raise ValueError(f"private grade: {submission.metrics.get('reason')}")
        handle = submission.metrics["artifact"]
        count = submission.metrics["verified_cases"]
    evidence = {"id": rid, "source_engine": source, "target_engine": target, "artifact": handle,
                "source_language": language(source), "target_language": language(target),
                "source_files": len(src), "target_files": len(solution),
                "public_fixtures": sum(len(c["lineage"]) for c in public),
                "private_fixtures": sum(len(c["lineage"]) for c in private),
                "source_and_target_batches": count, "native_pair_report": report_hash}
    save(receipt, evidence)
    return row, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--cache", type=Path, default=DEFAULT / "sources")
    parser.add_argument("--release", type=Path, default=ROOT / "runs/directed-native-ports")
    args = parser.parse_args()
    args.release.mkdir(exist_ok=True, parents=True)
    (args.release / "verified").mkdir(exist_ok=True)
    args.implementation = [sha(p.read_bytes()) for p in (Path(__file__), ROOT / "training/tinker_multimodal/semantic_json.py",
                           ROOT / "training/tinker_multimodal/transform_script.py", ROOT / "training/tinker_multimodal/transform_cli.py")]
    rows, records, failures, fixtures = [], [], {}, set()
    for family, (_, engines) in FAMILIES.items():
        report_path = args.out / family / "report.json"
        pair_report = load(report_path)
        panel = {r["id"]: r for r in map(json.loads, (args.out / family / "panel.jsonl").read_text().splitlines())}
        with tempfile.TemporaryDirectory() as temp:
            files, native = {}, {}
            for engine in engines:
                try:
                    files[engine] = files_for(args, family, engine)
                    root = Path(temp) / engine
                    write_files(root, files[engine])
                    native[engine] = (build_native(root, TARGET) if language(engine) == "go" else
                                      transform_script.prepare(root, contract(engine)))
                except Exception as exc:
                    failures[family + "/" + engine] = str(exc)
            with ThreadPoolExecutor(max_workers=3) as pool:
                jobs = {}
                for pair, common in pair_report["pairs"].items():
                    left, right = pair.split("/")
                    for source, target in ((left, right), (right, left)):
                        if language(source) == language(target) or source not in native or target not in native:
                            continue
                        job = pool.submit(verify_route, args, family, source, target, files, native, panel,
                                          common["case_ids"], sha(report_path.read_bytes()))
                        jobs[job] = source, target, common["case_ids"]
                for job in as_completed(jobs):
                    source, target, ids = jobs[job]
                    try:
                        row, record = job.result()
                        rows.append(row)
                        records.append(record)
                        fixtures.update(ids)
                        print(row["id"], len(ids), flush=True)
                    except Exception as exc:
                        failures[f"{family}/{source}-to-{target}"] = str(exc)[:900]
                        print(source, target, str(exc)[:500], flush=True)
    export = args.release / "train.jsonl"
    store_rows(export, sorted(rows, key=lambda row: row["id"]))
    manifest = {"exports": {"train": sha(export.read_bytes())}, "verified_routes": len(rows),
                "implementation_repositories": len({r[k] for r in rows for k in ("oss_repo", "target_oss_repo")}),
                "distinct_fixture_inputs": len(fixtures), "pair_fixture_instances": sum(r["public_fixtures"] + r["private_fixtures"] for r in records),
                "source_target_languages": sorted({r["source_language"] + " -> " + r["target_language"] for r in records}),
                "failures": failures, "routes": sorted(records, key=lambda r: r["id"])}
    save(args.release / "observed.json", manifest)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
