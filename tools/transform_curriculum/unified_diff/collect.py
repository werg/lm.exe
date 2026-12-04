"""Qualify independent unified-diff implementations on real, ordered working trees."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256, sha512
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

from tinker_multimodal import repo_snapshot, transform_script
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.transform_cli import build_native, mismatches, observe

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PINS = {
    "python-patch-ng": ("conan-io/python-patch-ng", "1931f8c0f50d1cfa772b2496b5cf6a1ea17342df", "MIT"),
    "go-gitdiff": ("bluekeyes/go-gitdiff", "703f876c1784f15ce871acd16a5de80b660baf4f", "MIT"),
    "jsdiff": ("kpdecker/jsdiff", "370a9df73e12f3f4f4f6f001ac19617c4f9c1052", "BSD-3-Clause"),
    "slugify": ("sindresorhus/slugify", "99b35c2b0d6ccfad2b96ba9ce6997c6365b9a4b7", "MIT"),
    "click": ("pallets/click", "08b803cf32ceb2ae6a772c62d5da42757a897d44", "BSD-3-Clause"),
}
SDK = "sha512-uIFDxqpRZGZ6ThOk84hEfqWoHx2devRFvpTZcTHur85vImfaxUbTW9Ryh4CpCuDnToOP1CEtXKIgytHBPVff5A=="
ENGINES = {"python-patch-ng": ("python", "main.py"), "go-gitdiff": ("go", "main.go"),
           "jsdiff": ("javascript", "main.cjs")}
FIXTURES = (
    ("public-slugify", "slugify", ("index.js", "test.js"), "license", (
        "553c78f032e6e264dfb245d306f2d9c563f58787", "340c068eef427d3c85e4da2d4f740ba19d79f97e")),
    ("ordered-slugify", "slugify", ("index.js", "test.js"), "license", (
        "6ba9215ca79eaa7df2240a658fb9f2eda1426a58", "13baa5465f494291ef50a6a5e436ef2e5c2f52da",
        "72080bb42d44b1f226dda43aaadbc17adb50cf94", "f797b6e378a4a80536edbd0967ac0858099bc324",
        "8b71983f3eb8cb111ee86828439293bc5cadd373")),
    ("concealed-click", "click", ("src/click/core.py", "tests/test_options.py"), "LICENSE.txt", (
        "8d0cd41bb5c36b792cc3a22d2c668472b8b9b079", "e38188e9e205005d5af5f9e59df51904c984586a",
        "08b803cf32ceb2ae6a772c62d5da42757a897d44")),
)
ORACLE = 'set -eu\nfor patch do /usr/bin/git apply -- "$patch"; done\n'


def sha(raw):
    return sha256(raw).hexdigest()


def dump(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump(data) + "\n")


def b64(data):
    return base64.b64encode(data).decode()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], timeout=30)


def ensure(sources, name, revision=None):
    repository, head, _ = PINS[name]
    revision = revision or head
    path = sources / name
    if not path.exists():
        path.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", path], check=True)
    if subprocess.run(["git", "-C", path, "cat-file", "-e", revision + "^{commit}"],
                      capture_output=True).returncode:
        subprocess.run(["git", "-C", path, "fetch", "--depth=1", REPO(repository), revision], check=True, timeout=90)
    return path


def REPO(repository):
    return "https://github.com/" + repository


def contract(engine):
    language, entry = ENGINES[engine]
    build = ["/tool/go/bin/go", "build", "-o", "/out/program", "."] if language == "go" else []
    return {"language": language, "entry": entry, "build_cmd": build,
            "run_interface": {"kind": "cli", "exports": ["program"]}}


def files_to(root, entries):
    for name, body in entries.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)


def acquire_js(sources):
    file = sources / "diff-5.2.0.tgz"
    if not file.exists():
        with urlopen("https://registry.npmjs.org/diff/-/diff-5.2.0.tgz", timeout=30) as reply:
            file.write_bytes(reply.read(1024 * 1024))
    if "sha512-" + b64(sha512(file.read_bytes()).digest()) != SDK:
        raise ValueError("published jsdiff tarball integrity mismatch")
    with tarfile.open(file) as package:
        members = [item for item in package.getmembers() if item.isfile() and (
            item.name == "package/LICENSE" or (item.name.startswith("package/lib/") and
                                               item.name.endswith(".js") and not item.name.endswith(".es6.js")))]
        return {member.name.removeprefix("package/"): package.extractfile(member).read() for member in members}


def implementation(sources, engine):
    _, entry = ENGINES[engine]
    wrapper = {entry: (HERE / entry).read_bytes()}
    if engine == "jsdiff":
        return {**wrapper, **acquire_js(sources)}
    repo = ensure(sources, engine)
    revision = PINS[engine][1]
    if engine == "python-patch-ng":
        names = ["patch_ng.py", "LICENSE"]
    else:
        names = ["go.mod", "LICENSE", *(
            path for path in git(repo, "ls-tree", "-r", "--name-only", revision, "gitdiff").decode().splitlines()
            if path.count("/") == 1 and path.endswith(".go") and not path.endswith("_test.go"))]
    return {**wrapper, **{name: git(repo, "show", revision + ":" + name) for name in names}}


def cases(sources, root):
    ret = []
    oracle = root / "oracle"
    oracle.mkdir()
    (oracle / "run.sh").write_text(ORACLE)
    for name, fixture_repo, paths, notice, revisions in FIXTURES:
        repo = ensure(sources, fixture_repo)
        for revision in revisions:
            ensure(sources, fixture_repo, revision)
        first, last = revisions[0], revisions[-1]
        originals = {path: git(repo, "show", first + ":" + path) for path in (*paths, notice)}
        final = {path: git(repo, "show", last + ":" + path) for path in originals}
        argv = []
        patches = {}
        for index, (prior, commit) in enumerate(zip(revisions, revisions[1:]), 1):
            # Capture only the explicitly selected existing files in each actual commit.
            patch = git(repo, "diff", "--no-ext-diff", "--no-renames", prior, commit, "--", *paths)
            changed = git(repo, "diff", "--name-status", prior, commit, "--", *paths).decode().splitlines()
            if not changed or any(not item.startswith("M\t") for item in changed):
                raise ValueError(f"{name}: patch has no eligible text edits")
            path = f".updates/{index:02}.patch"
            patches[path] = patch
            argv.append(path)
        case = {"id": name, "argv": argv, "files": {p: b64(data) for p, data in {**originals, **patches}.items()}}
        actual, _ = observe(case, oracle, runtime=["/bin/sh", "/source/run.sh"])
        with tempfile.TemporaryDirectory() as work:
            files_to(Path(work), {**final, **patches})
            tree = repo_snapshot.snapshot(Path(work))
        expected = {"exit": 0, "stdout": "", "stderr": "", "world_sha256": tree}
        if actual != expected:
            raise ValueError(f"{name}: ordered native git application disagrees with final pinned file contents")
        case["expected"] = expected
        case["lineage"] = {"repo": PINS[fixture_repo][0], "revision": last, "license": PINS[fixture_repo][2],
                           "revisions": list(revisions), "paths": list(paths), "notice_path": notice}
        ret.append(case)
    return ret


def controls(program, case):
    files = case["lineage"]["paths"]
    modified = {**case["files"], files[0]: case["files"][files[1]]}
    candidates = {"wrong_order": {**case, "argv": list(reversed(case["argv"]))},
                  "wrong_file": {**case, "files": modified}}
    result = {}
    for kind, probe in candidates.items():
        actual, _ = observe(probe, program)
        diff = mismatches(probe, actual)
        if not diff:
            raise ValueError("undiscriminating control: " + kind)
        result[kind] = {"rejected": True, "mismatch": diff, "exit": actual["exit"]}
    return result


def learner_row(source, target, files, panels, digest):
    source_repo, source_pin, source_license = PINS[source]
    target_repo, target_pin, target_license = PINS[target]
    return {
        "id": f"directed/unified-diff/{source}-to-{target}", "schema": "repo-transform-cli/v1",
        "split": "train", "track": "whole_workload_translation", "domain": "unified-diff",
        "language": ENGINES[target][0], "source_language": ENGINES[source][0],
        "source_files": sorted(files), "source_entry": ENGINES[source][1],
        "oss_repo": REPO(source_repo), "oss_commit": source_pin, "oss_license": source_license,
        "target_oss_repo": REPO(target_repo), "target_oss_commit": target_pin, "target_oss_license": target_license,
        "provenance": [case["lineage"] for case in panels], "oracle_evidence_sha256": digest,
        "prompt": (
            f"Port this complete {ENGINES[source][0]} workload to {ENGINES[target][0]}. "
            "Apply the ordered Git-format unified text patch files from the command-line arguments to the "
            "existing relative file paths in the working directory. Support context matching for ordinary "
            "existing UTF-8 files. Preserve every resulting file, unchanged file, and patch file. "
            "On successful completion exit 0 without output. Preserve upstream notices and run offline."
        ),
        "verifier": {"kind": "repo_transform_cli", "workspace_files": {name: raw.decode() for name, raw in files.items()},
                     "target_contract": contract(target), "public_cases": panels[:1], "private_cases": panels[1:]},
    }


def reference_replay(row, source, target_files, store):
    with tempfile.TemporaryDirectory() as work, create_interactive_env(
        row, artifact_dir=Path(work), repo_store=store, max_turns=128,
    ) as env:
        out = {**target_files, "source-notices/" + source + "-LICENSE":
               row["verifier"]["workspace_files"]["LICENSE"].encode()}
        edits = [{"file": "dst://" + path, "content": raw.decode()} for path, raw in sorted(out.items())]
        for offset in range(0, len(edits), 12):
            result = env.step(format_tool_call("repo.edit", {"edits": edits[offset:offset+12]}))
            if not result.tool_result["ok"]:
                raise ValueError(str(result.tool_result))
        checked = env.step(format_tool_call("repo.run_test", {})).tool_result
        if not checked["passed"]:
            raise ValueError("published target failed public native replay")
        final = env.step("Publish the complete implementation.")
        if not final.passed:
            raise ValueError("published target failed concealed native replay")
        return {"artifact": final.metrics["artifact"], "verified_cases": final.metrics["verified_cases"],
                "source_files": len(row["source_files"]), "target_files": len(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/unified-diff-ports")
    parser.add_argument("--skip-course", action="store_true")
    args = parser.parse_args()
    args.out = args.out.resolve()
    sources = args.out / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        panels = cases(sources, root)

        def qualify(engine):
            try:
                contents = implementation(sources, engine)
                folder = root / engine
                files_to(folder, contents)
                spec = contract(engine)
                program = build_native(folder, spec) if engine == "go-gitdiff" else transform_script.prepare(folder, spec)
                checks = []
                for case in panels:
                    actual, _ = observe(case, program)
                    checks.append({"id": case["id"], "mismatch": mismatches(case, actual), "observed": actual})
                if any(c["mismatch"] for c in checks):
                    return {"status": "failed", "checks": checks}, contents
                return {"status": "verified", "checks": checks, "controls": controls(program, panels[1]),
                        "source_files": len(contents)}, contents
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                return {"status": "failed", "error": str(error)}, {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            outcomes = dict(zip(ENGINES, pool.map(qualify, ENGINES), strict=True))
        upstream = {
            "implementations": {name: item[0] for name, item in outcomes.items()},
            "fixtures": [{"id": c["id"], "lineage": c["lineage"], "world_sha256": c["expected"]["world_sha256"],
                          "patches": len(c["argv"])} for c in panels],
            "pins": PINS, "jsdiff_npm_integrity": SDK,
        }
        save(args.out / "native.json", upstream)
        save(args.out / "cases.json", panels)
        print(dump(upstream), flush=True)
        if args.skip_course:
            return 0
        tasks = []
        evidence = []
        digest = sha((args.out / "native.json").read_bytes())
        for source, (source_result, source_files) in outcomes.items():
            for target, (target_result, target_files) in outcomes.items():
                if source == target or {source_result["status"], target_result["status"]} != {"verified"}:
                    continue
                try:
                    row = learner_row(source, target, source_files, panels, digest)
                    item = reference_replay(row, source, target_files, args.out / "artifacts")
                    evidence.append({"id": row["id"], **item})
                    tasks.append(row)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                    evidence.append({"source": source, "target": target, "error": str(error)})
        training = "".join(dump(row) + "\n" for row in tasks).encode()
        (args.out / "train.jsonl").write_bytes(training)
        save(args.out / "report.json", {
            "native": upstream, "routes": evidence, "released_routes": len(tasks),
            "exports": {"train": sha(training)},
        })
        print(dump({"rows": len(tasks), "routes": evidence}), flush=True)
    return int(not tasks)


if __name__ == "__main__":
    raise SystemExit(main())
