"""Qualify and page the complete Ramda 0.28.0 CommonJS package as shared IR."""
import argparse
from hashlib import sha256, sha512
import base64
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

from tinker_multimodal import pseudo_workspace, repo_snapshot
from tinker_multimodal.pseudo_notation import module_document, restore_module
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.pseudo_text import parse
from tinker_multimodal.repo_artifact import checkout, publish
from tinker_multimodal.semantic_json import observation
from tinker_multimodal.transform_cli import VerificationError
from tinker_py.repo_pages import wire_bytes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PIN = "c207cf1be650e8373bef85a77198ba23647c9165"
ARCHIVE = "sha512-9QnLuG/kPVgWvMQ4aODhsBUFKOUmnbUnsSXACv+NCQZcHbeb+v8Lodp8OVxtRULN1/xOyYLLaL6npE6dMq5QTA=="
REPO = "https://github.com/ramda/ramda"
ENTRY = "src/index.js"
MAX_PAGE = 2400
WINDOW = 24 * 1024
CONTRACT = {"language": "lm.pseudo/1", "entry": ENTRY + ".ir.json", "build_cmd": [],
            "run_interface": {"kind": "pseudo_apply", "exports": ["commonjs"]}}


def dump(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha(body):
    return sha256(body).hexdigest()


def save(file, value):
    file.write_text(dump(value) + "\n")


def save_rows(file, rows):
    file.write_text("".join(dump(row) + "\n" for row in rows))


def require_archive(archive):
    if not archive.is_file():
        archive.parent.mkdir(parents=True, exist_ok=True)
        with urlopen("https://registry.npmjs.org/ramda/-/ramda-0.28.0.tgz", timeout=30) as reply:
            contents = reply.read(2 * 1024 * 1024)
        verify_archive(contents)
        archive.write_bytes(contents)
    verify_archive(archive.read_bytes())


def verify_archive(raw):
    token = "sha512-" + base64.b64encode(sha512(raw).digest()).decode()
    if token != ARCHIVE:
        raise ValueError("Ramda npm package integrity mismatch")


def require_sources(directory):
    if not directory.exists():
        subprocess.run(["git", "clone", "--depth=1", "--branch", "v0.28.0", REPO + ".git", directory],
                       check=True, timeout=90)
    commit = subprocess.check_output(["git", "-C", directory, "rev-parse", "HEAD"], text=True).strip()
    if commit != PIN or subprocess.check_output(
        ["git", "-C", directory, "status", "--porcelain", "--untracked-files=all", "--", "test"], text=True
    ):
        raise ValueError("expected an unchanged Ramda test tree at the npm source revision")


def module_tree(root, modules, notice):
    for name, module in modules.items():
        dest = root / (name + ".ir.json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        save(dest, module_document(module))
    (root / "LICENSE.txt").write_bytes(notice)


def roundtrip(module_root):
    return {path.relative_to(module_root).as_posix().removesuffix(".ir.json"):
            restore_module(json.loads(path.read_text())) for path in sorted(module_root.rglob("*.ir.json"))}


def replay_pages(source, destination, store):
    stage = destination
    pages = 0
    windows = []
    used = 0
    finished = 0
    checkpoint = None
    filenames = sorted(source.rglob("*.ir.json"))
    for file in filenames:
        name = file.relative_to(source).as_posix()
        original = file.read_text()
        text = ""
        request = {"view": "text", "maxBytes": MAX_PAGE}
        while True:
            page = pseudo_workspace.read(original, name, request, MAX_PAGE + 800)
            cost = wire_bytes(page)
            if used + cost > WINDOW:
                windows.append({"wire_bytes": used, "completed_modules": finished})
                used = 0
            used += cost
            pages += 1
            text += page["content"]
            if "nextCursor" not in page:
                break
            request = {**request, "cursor": page["nextCursor"]}
        tree = parse(text)
        if pseudo_workspace.digest(tree) != page["nodeSha256"]:
            raise ValueError("paged IR text differs from the native module tree: " + name)
        file_out = stage / name
        file_out.parent.mkdir(parents=True, exist_ok=True)
        save(file_out, module_document(tree))
        finished += 1
        if finished == len(filenames) // 2:
            tree = repo_snapshot.snapshot(stage, store)
            following = filenames[finished].relative_to(source).as_posix()
            token = repo_snapshot.store_json(store, {"tree": tree, "next_module": following, "pages": pages})
            saved = repo_snapshot.load_json(store, token)
            stage = destination.with_name(destination.name + "-resumed")
            repo_snapshot.restore(stage, store, saved["tree"])
            if saved["next_module"] != following or repo_snapshot.snapshot(stage) != tree:
                raise ValueError("paged reconstruction lost its midpoint state")
            checkpoint = {"handle": "sha256:" + token, "tree": tree, "next_module": following}
    windows.append({"wire_bytes": used, "completed_modules": finished})
    if checkpoint is None or len(windows) < 3 or pages <= len(filenames):
        raise ValueError("reference did not exercise bounded paging and cross-window recovery")
    return stage, {"pages": pages, "windows": windows, "window_budget_bytes": WINDOW,
                   "max_page_payload_bytes": MAX_PAGE, "checkpoint": checkpoint}


def same(first, second):
    return observation(dump(first).encode()) == observation(dump(second).encode())


def ground(sources, direct, paged, rows):
    reports, verified, groups = [], [], []
    for start in range(0, len(rows), 80):
        batch = rows[start:start + 80]
        fixture = {"calls": [row["fixture"] for row in batch]}
        observations = {}
        durations = {}
        for variant, engine, subject in (
            ("native", "native", sources), ("direct_ir", "pseudo", direct), ("paged_ir", "pseudo", paged),
        ):
            actual, elapsed = execute(engine, subject, ENTRY, fixture)
            if actual["world"] or actual["root_mode"] != 0o700:
                raise ValueError(variant + " mutated the empty observed world")
            observations[variant] = actual
            durations[variant] = elapsed
        accepted = []
        for index, row in enumerate(batch):
            values = {arm: observation["calls"][index] for arm, observation in observations.items()}
            expected = {"return": row["expected"]}
            mismatches = [arm for arm, actual in values.items() if not same(actual, expected)]
            if mismatches:
                reports.append({**row, "observed": values, "mismatches": mismatches})
                continue
            accepted.append(index)
            verified.append({
                "id": row["id"], "split": "dev",
                "fixture": {"calls": [row["fixture"]]},
                "observable": {"calls": [values["native"]], "world": [], "root_mode": 0o700},
                "provenance": {"repository": REPO, "revision": PIN, "license": "MIT", "path": row["file"],
                               "start_line": row["start_line"], "end_line": row["end_line"],
                               "file_sha256": row["file_sha256"], "assertion_sha256": sha(row["assertion"].encode())},
            })
        if accepted:
            groups.append({
                "fixture": {"calls": [batch[index]["fixture"] for index in accepted]},
                "observable": {"calls": [observations["native"]["calls"][index] for index in accepted],
                               "world": [], "root_mode": 0o700},
            })
        print(f"assertions {start + 1}–{start + len(batch)}: {len(accepted)} verified", flush=True)
    return verified, reports, groups


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    require_sources(args.git)
    require_archive(args.archive)
    with tempfile.TemporaryDirectory() as work:
        workspace = Path(work)
        with tarfile.open(args.archive) as source:
            source.extractall(workspace, filter="data")
        package = workspace / "package"
        version = json.loads((package / "package.json").read_bytes())
        if version["version"] != "0.28.0" or version["main"] != "./" + ENTRY:
            raise ValueError("published entry or version changed")
        subprocess.run(["node", str(HERE / "harvest.mjs"), package, args.git.resolve() / "test", out],
                       check=True, timeout=45)
        sources = {f.relative_to(package).as_posix(): f.read_text() for f in (package / "src").rglob("*.js")}
        notice = (package / "LICENSE.txt").read_bytes()
        (out / "LICENSE.txt").write_bytes(notice)
        save(out / "native-sources.json", sources)
        modules = json.loads((out / "ir.json").read_bytes())
        candidates = [json.loads(line) for line in (out / "candidate-fixtures.jsonl").read_text().splitlines()]
        artifact = workspace / "artifact"
        module_tree(artifact, modules, notice)
        store = out / "artifacts"
        descriptor = publish(artifact, store, **CONTRACT)
        with checkout(store, descriptor["artifact_id"]) as (_, restored):
            direct = roundtrip(restored)
            paged_root, pages = replay_pages(restored, workspace / "paged", store)
            paged = roundtrip(paged_root)
        if not (modules == direct == paged) or len(modules) != 344:
            raise ValueError("whole-source IR archive or paged restore changed the instruction trees")
        trace = []
        execute("pseudo", direct, ENTRY, {"calls": [{"method": "keys", "args": [{}]}]}, trace=trace)
        initialized = sorted(trace[0]["modules"])
        fixtures, discrepancies, groups = ground(sources, direct, paged, candidates)
        dependency = "src/add.js"
        broken = {name: raw for name, raw in paged.items() if name != dependency}
        try:
            execute("pseudo", broken, ENTRY, {"calls": [{"method": "add", "args": [3, 7]}]})
        except VerificationError as error:
            if "unknown module ./add.js" not in str(error) and "unknown module ./add" not in str(error):
                raise
        else:
            raise ValueError("the verifier accepted a missing entry dependency")
        for row in fixtures:
            row["initialized_modules"] = len(initialized)
            row["compiled_modules"] = len(modules)
            row["artifact_id"] = descriptor["artifact_id"]
        save_rows(out / "native-fixtures.jsonl", fixtures)
        save_rows(out / "discrepancies.jsonl", discrepancies)
        save(out / "artifact.json", descriptor)
        report = {"revision": PIN, "source": REPO, "npm_integrity": ARCHIVE,
                  "license": "MIT", "license_sha256": sha(notice),
                  "compiled_modules": len(modules), "initialized_modules": len(initialized),
                  "noninitialized_modules": sorted(set(modules) - set(initialized)),
                  "candidate_cases": len(candidates), "verified_cases": len(fixtures),
                  "exercised_methods": sorted({row["fixture"]["calls"][0]["method"] for row in fixtures}),
                  "distinct_verified_calls": len({dump(row["fixture"]) for row in fixtures}),
                  "discrepancies": len(discrepancies), "paging": pages, "artifact": descriptor,
                  "dependency_control": {"removed": dependency, "rejected": True},
                  "shared_ir_sha256": sha((out / "ir.json").read_bytes()),
                  "native_sources_sha256": sha((out / "native-sources.json").read_bytes()),
                  "extraction": json.loads((out / "extraction.json").read_bytes()),
                  "native_fixtures_sha256": sha((out / "native-fixtures.jsonl").read_bytes())}
        save(out / "report.json", report)
        row = {
            "id": "ramda-0.28.0-whole-commonjs-development", "schema": "repo-transform-cli/v1",
            "track": "whole_package_to_ir", "split": "dev", "language": "lm.pseudo/1",
            "oss_repo": REPO, "oss_commit": PIN, "oss_license": "MIT",
            "source_entry": ENTRY, "source_files": sorted(sources),
            "prompt": ("Translate the complete published Ramda CommonJS source tree to shared lm.pseudo/1. "
                       "Write one .ir.json file per source module, preserve exports and relative module resolution, "
                       "and publish the complete verified target tree."),
            "verifier": {"kind": "repo_transform_cli", "workspace_files": sources,
                         "public_cases": groups[:1], "private_cases": groups[1:], "target_contract": CONTRACT},
            "native_receipt_sha256": sha((out / "report.json").read_bytes()),
        }
        if not row["verifier"]["private_cases"]:
            raise ValueError("cannot produce a development task with no concealed fixtures")
        save_rows(out / "development.jsonl", [row])
    print(dump({key: report[key] for key in ("compiled_modules", "initialized_modules", "verified_cases", "discrepancies")}))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/large-ir-ramda/qualification")
    parser.add_argument("--archive", type=Path, default=ROOT / "runs/large-ir-ramda/ramda-0.28.0.tgz")
    parser.add_argument("--git", type=Path, default=ROOT / "runs/transform-sources/ramda")
    raise SystemExit(run(parser.parse_args()))
