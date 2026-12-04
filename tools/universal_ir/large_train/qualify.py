"""Qualify full, independent CommonJS training closures against pinned upstream tests."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "bulk_packages"))

from collect import digest, equivalent, key, save
from registry import cached
from tinker_multimodal.pseudo_notation import module_document, restore_module
from tinker_multimodal.pseudo_package import execute, verify_package
from tinker_multimodal.repo_artifact import checkout, publish
from tinker_multimodal.transform_cli import VerificationError

BASE = ROOT / "runs/large-ir-train"
PINS = {
    "date-fns": {
        "version": "2.29.3", "repository": "https://github.com/date-fns/date-fns",
        "revision": "867360540c66f8fcf004f8aebc8522f7561f0bf2",
        "upstream_archive_sha256": "b7649521627cec030e011cc42e400853a7e2f45724248630d0e1bc48400ce90e",
        "registry_integrity": "sha512-dDCnyH2WnnKusqvZZ6+jA1O51Ibt8ZMRNkDZdyAyK4YfbDwa/cEmuztzG5pk6hqlp9aSBPYcjOlktquahGwGeA==",
        "license": "MIT", "license_path": "LICENSE.md",
    },
    "remeda": {
        "version": "1.27.0", "repository": "https://github.com/remeda/remeda",
        "revision": "06bb09642cb4f8c8bc6105fd84cbf4dfb5f7d227",
        "upstream_archive_sha256": "b6d5399dddaccf06dbab4eaa02cbbf936bb1a838968a7bb4023879e2c17c5076",
        "registry_integrity": "sha512-Vv4gz6z8WnKPA01ObvswV09bBOkB/jKjlszsfxAH82YEvEWfVvaelUuKOpKkLwlli1xyAwwlfWAAmpHlSXENRQ==",
        "license": "MIT", "license_path": "LICENSE",
    },
}
HELD = ROOT / "tools/operator_portfolio/hyperpolyglot/project-holdouts.json"


def wire(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def extract(raw, root):
    root.mkdir()
    with tarfile.open(fileobj=BytesIO(raw), mode="r:gz") as archive:
        archive.extractall(root, filter="data")
    result, = root.iterdir()
    return result


def acquire(name, pin, cache, work):
    tarball = f"https://registry.npmjs.org/{name}/-/{name}-{pin['version']}.tgz"
    slug = pin["repository"].removeprefix("https://github.com/")
    upstream_url = f"https://codeload.github.com/{slug}/tar.gz/{pin['revision']}"
    upstream = cached(cache, upstream_url)
    release = cached(cache, tarball)
    integrity = "sha512-" + base64.b64encode(hashlib.sha512(release).digest()).decode()
    if digest(upstream) != pin["upstream_archive_sha256"] or integrity != pin["registry_integrity"]:
        raise ValueError(f"{name}: source archive integrity changed")
    result = extract(release, work / "published")
    tests = extract(upstream, work / "upstream")
    pkg = json.loads((result / "package.json").read_text())
    authored = json.loads((tests / "package.json").read_text())
    if pkg["name"] != name or pkg["version"] != pin["version"] or pkg["license"] != pin["license"]:
        raise ValueError("published package metadata differs from pin")
    if authored["name"] != name:
        raise ValueError("upstream Git revision is a different project")
    if name == "remeda":
        metadata = json.loads(cached(cache, f"https://registry.npmjs.org/{name}/{pin['version']}"))
        if metadata["gitHead"] != pin["revision"] or metadata["dist"]["integrity"] != pin["registry_integrity"]:
            raise ValueError("registry Git HEAD and integrity differ from the source pin")
    return result, tests, tarball, upstream_url


def compile_and_extract(name, published, upstream, work):
    closure = work / "closure.json"
    cases = work / "candidates.jsonl"
    compile_result = subprocess.check_output(
        ["node", str(HERE / "harvest.mjs"), str(published), str(closure)], text=True, timeout=60,
    )
    extraction = subprocess.check_output(
        ["node", str(HERE / "fixtures.mjs"), name, str(upstream), str(cases)], text=True, timeout=60,
    )
    report = json.loads(compile_result)
    if report["findings"] or report["compiled"] < 50 or report["compiled"] != report["package_modules"]:
        raise ValueError(f"{name}: incomplete public CommonJS closure {report}")
    return json.loads(closure.read_text()), [json.loads(row) for row in cases.read_text().splitlines()], json.loads(extraction)


def observations(sources, ir, entry, candidates):
    accepted, reasons = [], Counter()
    seen = set()
    for start in range(0, len(candidates), 64):
        batch = candidates[start:start + 64]
        receipt = {"calls": [row["fixture"] for row in batch]}
        try:
            native, _ = execute("native", sources, entry, receipt)
            native_repeat, _ = execute("native", sources, entry, receipt)
            pseudo, _ = execute("pseudo", ir, entry, receipt)
            pseudo_repeat, _ = execute("pseudo", ir, entry, receipt)
        except (ValueError, RuntimeError, OSError):
            reasons["whole_worker_failure"] += len(batch)
            continue
        if any(out["world"] or out["root_mode"] != 0o700 for out in (native, native_repeat, pseudo, pseudo_repeat)):
            reasons["unexpected_world_effect"] += len(batch)
            continue
        for index, row in enumerate(batch):
            expected = {"return": row["expected"]}
            mismatches = [kind for kind, observed in (
                ("native", native), ("native_repeat", native_repeat), ("ir", pseudo), ("ir_repeat", pseudo_repeat)
            ) if not equivalent(observed["calls"][index], expected)]
            if mismatches:
                reasons["+".join(mismatches)] += 1
                continue
            signature = key(row["fixture"])
            if signature in seen:
                reasons["duplicate_authored_invocation"] += 1
                continue
            seen.add(signature)
            accepted.append(row)
        print(f"authored tests {start+len(batch)}/{len(candidates)}, {len(accepted)} verified", flush=True)
    return accepted, dict(reasons)


def group(accepted):
    all_sources = sorted({row["file"] for row in accepted}, key=key)
    visible = set(all_sources[:max(1, min(5, len(all_sources) // 5))])
    by_split = {
        "public": [row for row in accepted if row["file"] in visible],
        "private": [row for row in accepted if row["file"] not in visible],
    }
    groups = {}
    for split, rows in by_split.items():
        groups[split] = [{
            "fixture": {"calls": [r["fixture"] for r in rows[offset:offset+32]]},
            "observable": {"calls": [{"return": r["expected"]} for r in rows[offset:offset+32]],
                           "world": [], "root_mode": 0o700},
            "upstream_fixtures": [{k: r[k] for k in ("file", "sha256", "line", "title")}
                                  for r in rows[offset:offset+32]],
        } for offset in range(0, len(rows), 32)]
    if not groups["public"] or not groups["private"]:
        raise ValueError("missing public or concealed source-disjoint fixtures")
    return groups, {name: len(rows) for name, rows in by_split.items()}


def deterministic_capsule(path, files):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("wb") as target, gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            dirs = {parent.as_posix() for name in files for parent in PurePosixPath(name).parents if parent.parts}
            for name in sorted(dirs):
                directory = tarfile.TarInfo(name)
                directory.type = tarfile.DIRTYPE
                directory.mode = 0o755
                archive.addfile(directory)
            for name, raw in sorted(files.items()):
                entry = tarfile.TarInfo(name)
                entry.mtime = 0
                entry.mode = 0o644
                entry.size = len(raw)
                archive.addfile(entry, BytesIO(raw))
    return digest(path.read_bytes())


def qualify(name, out, cache):
    pin = PINS[name]
    held = json.loads(HELD.read_text())
    reserved = {"sindresorhus/camelcase", *held["whole_package_development"], *held["execution_pair_development"],
                *held["writing_development"], *held["shared_vocabulary"]["roots"], *held["shared_vocabulary"]["dependencies"]}
    if pin["repository"].removeprefix("https://github.com/") in reserved:
        raise ValueError("reserved package lineage")
    evidence_dir = out / name
    evidence_dir.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        published, upstream, release_url, upstream_url = acquire(name, pin, cache, work)
        closure, candidates, extraction = compile_and_extract(name, published, upstream, work)
        modules, sources, entry = (closure[k] for k in ("modules", "sources", "entry"))
        license_bytes = (published / pin["license_path"]).read_bytes()
        if pin["license_path"] not in (p.name for p in upstream.iterdir()):
            notice = next(p for p in sorted(upstream.iterdir()) if p.is_file() and p.name.lower().startswith("license"))
        else:
            notice = upstream / pin["license_path"]
        upstream_notice = notice.read_bytes()
        (evidence_dir / "LICENSE").write_bytes(license_bytes)
        initialized = {}
        for arm, project in [("native", sources), ("pseudo", modules)]:
            init, repeat = {}, {}
            execute(arm, project, entry, {"calls": []}, initialization=init)
            execute(arm, project, entry, {"calls": []}, initialization=repeat)
            if init != repeat or sorted(project) != init["modules"]:
                raise ValueError(f"{name}: {arm} didn't initialize the complete declared closure")
            initialized[arm] = init
        if initialized["native"] != initialized["pseudo"]:
            raise ValueError("public entry initialization or visible exports differ")
        accepted, rejected = observations(sources, modules, entry, candidates)
        groups, counts = group(accepted)
        target = work / "target"
        target.mkdir()
        target_files = {file + ".ir.json": wire(module_document(module)).encode()
                        for file, module in modules.items()}
        target_files[pin["license_path"]] = license_bytes
        for file, body in target_files.items():
            dest = target / file
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(body)
            dest.chmod(0o644)
        for directory in target.rglob("*"):
            if directory.is_dir():
                directory.chmod(0o755)
        contract = {"language": "lm.pseudo/1", "entry": entry + ".ir.json", "build_cmd": [],
                    "run_interface": {"kind": "pseudo_apply", "exports": ["commonjs"]}}
        store = out / "artifacts"
        handle = publish(target, store, **contract)
        with checkout(store, handle["artifact_id"]) as (metadata, restored):
            for file, module in modules.items():
                if restore_module(json.loads((restored / (file + ".ir.json")).read_text())) != module:
                    raise ValueError("restored module differs structurally")
            certificate = verify_package(metadata, restored, [*groups["public"], *groups["private"]], public_feedback=False)
            if not certificate["passed"]:
                raise ValueError("portable checkout failed exact native cases")
        missing = next(f for f in sorted(set(closure["edges"][entry])) if f != entry)
        reduced = {file: ir for file, ir in modules.items() if file != missing}
        try:
            execute("pseudo", reduced, entry, {"calls": []})
        except VerificationError as err:
            if "unknown module" not in str(err):
                raise
        else:
            raise ValueError("entry accepted an omitted initialization dependency")
        provenance = {name: {**pin, "registry_tarball": release_url, "upstream_archive_url": upstream_url,
                             "notice_sha256": digest(license_bytes), "upstream_notice_sha256": digest(upstream_notice)}}
        row = {
            "id": f"large-commonjs/{name}/{pin['version']}", "split": "train", "schema": "repo-transform-cli/v1",
            "track": "whole_package_to_ir", "language": "lm.pseudo/1", "source_language": "javascript",
            "oss_repo": pin["repository"], "oss_commit": pin["revision"], "oss_license": pin["license"],
            "source_files": sorted(sources), "source_entry": entry, "provenance": provenance,
            "prompt": f"Translate the complete published {name} CommonJS closure into lm.pseudo/1. "
                      "Write one .ir.json file per source module. Preserve public exports, relative module "
                      "resolution, native results and errors, and the original license. The call fixtures "
                      "encode Date values as $dateUtc epoch milliseconds and use null for invalid dates.",
            "verifier": {"kind": "repo_transform_cli", "workspace_files": {
                **sources, pin["license_path"]: license_bytes.decode()},
                         "public_cases": groups["public"], "private_cases": groups["private"], "target_contract": contract},
        }
        fixture_sources = {r["file"]: (upstream / r["file"]).read_bytes() for r in accepted}
        if any(digest(fixture_sources[r["file"]]) != r["sha256"] for r in accepted):
            raise ValueError("authored fixture source bytes changed")
        capsule = out / "capsules" / (name + ".tar.gz")
        capsule_files = {
            **{"src/" + f: raw.encode() for f, raw in row["verifier"]["workspace_files"].items()},
            **{"dst/" + f: raw for f, raw in target_files.items()},
            **{"upstream-tests/" + f: raw for f, raw in fixture_sources.items()},
            "authored-fixtures.jsonl": "".join(wire(r) + "\n" for r in accepted).encode(),
            "upstream-tests/LICENSE": upstream_notice,
            "task.jsonl": (wire(row) + "\n").encode(),
        }
        capsule_sha = deterministic_capsule(capsule, capsule_files)
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(capsule, mode="r:gz") as archive:
                archive.extractall(tmp, filter="data")
                for member in archive.getmembers():
                    if member.isdir():
                        (Path(tmp) / member.name).chmod(member.mode)
            if any((Path(tmp) / "src" / file).read_bytes() != raw.encode()
                   for file, raw in row["verifier"]["workspace_files"].items()):
                raise ValueError("offline capsule restore changed the source bytes")
            rebuilt = publish(Path(tmp) / "dst", store, **contract)
            if rebuilt != handle:
                raise ValueError("offline capsule restore changed the target artifact")
        report = {"package": name, "source_pin": provenance[name], "artifact": handle,
                  "modules": len(modules), "initialized_native": len(initialized["native"]["modules"]),
                  "initialized_ir": len(initialized["pseudo"]["modules"]), "initialization_sha256": key(initialized),
                  "public_exports": len(initialized["native"]["exports"]), "candidate_cases": len(candidates),
                  "verified_cases": len(accepted), "unique_verified_methods": len({r["fixture"]["method"] for r in accepted}),
                  "authored_case_counts": counts, "excluded": rejected, "extraction": extraction,
                  "capsule": path_relative(capsule), "capsule_sha256": capsule_sha,
                  "omitted_active_dependency": missing}
        save(evidence_dir / "initialization.json", json.dumps(initialized, indent=2, sort_keys=True))
        save(evidence_dir / "report.json", json.dumps(report, indent=2, sort_keys=True))
        return row, report


def path_relative(path):
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def trainer(rows, reports, out):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import hydrate_multimodal_messages, load_weighted_sft_pool
    from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env

    model = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    loaded = load_weighted_sft_pool([{"path": str((out / "train.jsonl").resolve()), "required": True}])
    if {r["id"] for r in loaded} != {r["id"] for r in rows}:
        raise ValueError("ordinary course loader changed the row inventory")
    proof = []
    for row in loaded:
        if classify_interactive_env(row) != "large_repo_loop":
            raise ValueError("expected ordinary repository verifier")
        report = reports[row["oss_repo"].rsplit("/", 1)[-1]]
        handle = report["artifact"]
        with checkout(out / "artifacts", handle["artifact_id"]) as (_, target):
            files = sorted(target.rglob("*"))
            edits = [{"file": "dst://" + f.relative_to(target).as_posix(), "directory": True,
                      "file_mode": 0o755} for f in files if f.is_dir()]
            edits.extend({"file": "dst://" + f.relative_to(target).as_posix(), "content": f.read_text(),
                          "file_mode": 0o644} for f in files if f.is_file())
        with tempfile.TemporaryDirectory() as root, create_interactive_env(
            row, artifact_dir=Path(root), repo_store=out / "artifacts", obs_role="tool",
        ) as env:
            prompt = renderer.build_generation_prompt(hydrate_multimodal_messages(env.messages), effort=0.0)
            result = env.step(wire({"edits": edits}))
            if not result.passed or result.metrics.get("artifact") != handle:
                raise ValueError("normal final submission did not republish exact target")
        proof.append({"id": row["id"], "generation_prompt_tokens": int(prompt.length),
                      "repository_cases": result.metrics["verified_cases"], "artifact_exactly_republished": True})
    return {"model": model, "rows": proof}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=BASE / "release-typed")
    cli.add_argument("--cache", type=Path, default=BASE / "downloads")
    cli.add_argument("--package", choices=sorted(PINS), action="append", default=[])
    args = cli.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    rows, reports, rejected = [], {}, {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        future_names = {pool.submit(qualify, name, out, args.cache): name for name in args.package or PINS}
        for future in as_completed(future_names):
            name = future_names[future]
            try:
                row, report = future.result()
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as err:
                rejected[name] = str(err)[:1100]
                print(name, rejected[name], flush=True)
                continue
            rows.append(row)
            reports[name] = report
            print(name, report["modules"], report["verified_cases"], flush=True)
    if not rows:
        raise ValueError("No large package qualified")
    raw = "".join(wire(r) + "\n" for r in sorted(rows, key=lambda row: row["id"]))
    save(out / "train.jsonl", raw)
    report = {"exports": {"train": digest(raw.encode())}, "train_rows": len(rows),
              "packages": reports, "rejected": rejected, "trainer": trainer(rows, reports, out)}
    save(out / "report.json", json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "packages"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
