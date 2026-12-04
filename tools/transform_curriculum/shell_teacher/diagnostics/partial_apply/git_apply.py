"""Replay upstream Git mixed-hunk Apply tests in fresh native CLI worlds."""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from tinker_multimodal import transform_cli
from tinker_multimodal.apply_world import world_delta

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "faulty_apply"))
from collect import MODEL, ROOT, canonical, final_world, observed_answer, read_pin, sha, write
from curriculum import VIEWS, full_relation, jsonl, validate_pair, with_view
from score import fixture_world

BASE = "partial-native-apply"
REPO = "https://github.com/git/git"
LICENSE = "GPL-2.0-only"
TEST = "t/t4117-apply-reject.sh"
DOC = "Documentation/git-apply.adoc"
ARCHIVE_PIN = "9487b15baa3e0c7d543b35fa528d78a6a3e37c30a4a74455957e524175ef4183"
RUNTIMES = {
    "current": {
        "path": "/usr/bin/git", "version": "2.53.0",
        "sha256": "d568b97d259381d6dc350a67339e62f1043b8136a08783e1a956e0b80907aac7",
        "revision": "67ad42147a7acc2af6074753ebd03d904476118f", "package": "1:2.53.0-1ubuntu1.2",
    },
    "historical": {
        "path": "/nix/store/0l63mqr7qx1asjxfz86j4zbs4758gn98-git-2.46.0/bin/git", "version": "2.46.0",
        "sha256": "e77c8e78e58ac0696a91a464819e448ad68f1713d8677718fc3f2d4062770791",
        "revision": "39bf06adf96da25b87c9aa7d35a32ef3683eb4a4", "package": "Nix git-2.46.0",
    },
}
ENV = {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null", "HOME": "/tmp"}
FLAGS = {"atomic": ["--verbose"], "reject": ["--reject", "--verbose"]}


def runtime(spec):
    path = Path(spec["path"])
    read_pin(path, spec["sha256"])
    banner = spec.get("banner", "git version " + spec["version"])
    if subprocess.check_output([path, "--version"], text=True).splitlines()[0] != banner:
        raise ValueError(f"{path}: native version differs")
    if path.is_relative_to("/nix/store"):
        roots = subprocess.check_output(["nix-store", "-qR", path.parents[1]], text=True).splitlines()
        return [argument for root in sorted(roots) for argument in ("--ro-bind", root, root)]
    return transform_cli.compiler_mounts()


def fixture_text(source):
    def lines(destination, after=None):
        scope = source if after is None else source.split(after, 1)[1]
        match = re.search(r"^\s*test_write_lines (.*?) >" + re.escape(destination) + r" &&$", scope, re.MULTILINE)
        if match is None:
            raise ValueError(f"Git fixture setup for {destination} changed")
        return "".join(value + "\n" for value in match[1].split())

    initial = lines("file1")
    changed = lines("file1", "git commit -m initial &&")
    expected = lines("expected")
    saved = lines("file1", "mv saved.file1 file1 &&")
    binary = RUNTIMES["current"]["path"]
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)

        def git(*args):
            return subprocess.check_output([binary, "-c", "core.abbrev=7", "-c", "color.ui=false", *args],
                                           cwd=root, env={**ENV, "PATH": "/usr/bin:/bin", "LANG": "C"}).decode()

        git("init", "--quiet")
        path = root / "file1"
        path.write_text(initial)
        git("update-index", "--add", "file1")
        initial_tree = git("write-tree").strip()
        path.write_text(changed)
        regular = git("diff")
        path.rename(root / "file2")
        git("update-index", "--add", "--remove", "file1", "file2")
        rename = git("diff", "-M", initial_tree)
    return {
        "mixed": {"files": {"file1": saved, "patch.1": regular}, "patch": "patch.1", "expected": expected,
                  "output": "file1", "exit": 1},
        "mixed-rename": {"files": {"file1": saved, "patch.2": rename}, "patch": "patch.2", "expected": expected,
                         "output": "file2", "exit": 1},
        "clean": {"files": {"file1": initial, "patch.1": regular}, "patch": "patch.1", "expected": changed,
                  "output": "file1", "exit": 0},
    }


def observe(spec, runtime_mounts, fixture, argv):
    initial = fixture_world(fixture)
    samples = []
    for _ in range(2):
        with tempfile.TemporaryDirectory() as scratch:
            world = Path(scratch)
            for name in fixture.get("directories", []):
                (world / transform_cli.guest_path(name)).mkdir(parents=True, exist_ok=True)
            for name, body in fixture["files"].items():
                (world / transform_cli.guest_path(name)).write_bytes(body.encode())
            if final_world(world) != initial:
                raise ValueError("materialized input differs from documented initial filesystem")
            status, stdout, stderr, _ = transform_cli.invoke(
                [*runtime_mounts, "--bind", scratch, "/world", "--dev", "/dev", "--tmpfs", "/tmp"],
                [spec["path"], *argv, *fixture["argv"]], cwd="/world", env=fixture["env_overrides"],
            )
            after = final_world(world)
            samples.append(observed_answer({"exit": status, "stdout": base64.b64encode(stdout),
                                             "stderr": base64.b64encode(stderr)}, after, "c"))
    if samples[0] != samples[1]:
        raise ValueError("fresh observations from the same Git command differ")
    return initial, samples[0]


def check_upstream(case, initial, role, answer):
    final = answer["world"]
    expected = dict(initial)
    output = case["output"]
    if case["exit"] == 0 or role == "reject":
        expected.pop("file1")
        expected[output] = {**initial["file1"], "content": case["expected"]}
    if case["exit"] and role == "reject":
        # Git's test requires the reject file and the exact changed target. The
        # rejected patch contents are captured byte-for-byte from execution.
        rejected = final.get(output + ".rej")
        if not rejected or not rejected["content"] or rejected["kind"] != "file":
            raise ValueError("upstream test expects a nonempty regular reject file")
        expected[output + ".rej"] = rejected
    if answer["exit"] != case["exit"] or final != expected or answer["stdout"]:
        raise ValueError(f"{role}: native result differs from the upstream fixture assertions")


def source_context(sources):
    docs = sources[DOC].split("\n--reject::", 1)[1].split("\n-z::", 1)[0].strip()
    code = sources["apply.c"].splitlines()
    # The validation, per-hunk failure and result-writing branches explain CLI diagnostics.
    regions = ((3129, 3150), (3281, 3307), (4089, 4106), (4620, 4661), (4689, 4728))
    excerpts = ["\n".join(code[start - 1:end]) for start, end in regions]
    if not all(token in "\n".join(excerpts) for token in ("patch failed:", "Checking patch", "Rejected hunk")):
        raise ValueError("pinned diagnostic excerpts have moved")
    return f"Git apply documentation for --reject\n{docs}\n\nSelected apply.c excerpts\n" + "\n\n".join(excerpts)


def export(out):
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    archive = json.loads(gzip.decompress(read_pin(HERE / "git-upstream.json.gz", ARCHIVE_PIN)))
    sources = archive["current"]
    runtime_mounts = {role: runtime(spec) for role, spec in RUNTIMES.items()}
    for role, spec in RUNTIMES.items():
        name = f"Git-{spec['version']}-COPYING"
        write(out / name, archive[role]["COPYING"].encode())
    tokenizer = tokenizer_utils.get_tokenizer(MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL), tokenizer)
    context = source_context(sources)
    current = RUNTIMES["current"]
    lineage = {"repo": REPO, "revision": current["revision"], "license": LICENSE}
    controls, rows, cases, skipped = {}, [], {}, {}
    for key, case in fixture_text(sources[TEST]).items():
        try:
            fixture = {"argv": [case["patch"]], "stdin": "", "env_overrides": ENV, "files": case["files"]}
            observations = {}
            for version, spec in RUNTIMES.items():
                observations[version] = {}
                for role, flags in FLAGS.items():
                    initial, result = observe(spec, runtime_mounts[version], fixture, ["apply", *flags])
                    check_upstream(case, initial, role, result)
                    observations[version][role] = result
                    if role == "reject" and case["exit"] != 0:
                        _, upstream = observe(spec, runtime_mounts[version], fixture, ["apply", "--reject"])
                        if upstream != result:
                            raise ValueError("the exact upstream reject invocation differs from its verbose control")
            results = observations["current"]
            relation = full_relation(results["atomic"], results["reject"])
            if relation != ("agreement" if key == "clean" else "failure_observation_divergence"):
                raise ValueError("native modes did not produce the expected agreement class")
            if observations["historical"] != results:
                raise ValueError("historic comparator did not match the current exact observations")
            paired = []
            for role, flags in FLAGS.items():
                target = results[role]
                prefix = (
                    f"Predict Git {current['version']} CLI behavior for `git apply {' '.join(flags)} {case['patch']}`. "
                    "The command starts in /world outside a Git repository, with LANG=C, TZ=UTC and umask 0002. "
                    "Every initial file has mode 0664. The unified patch is supplied byte-for-byte in the fixture. "
                )
                suffix = "\n\n" + context + "\n\nFixture\n" + json.dumps(fixture, indent=2)
                parent = {
                    "pair_id": f"{BASE}/git/{key}", "artifact_role": role, "split": "train", "passed": True,
                    "outcome_relation": relation, "language": "c", "track": "operational_observation",
                    "task_mode": "neural_interpreter_apply", "oss_repo": REPO, "oss_commit": current["revision"],
                    "oss_license": LICENSE, "provenance": [lineage], "initial_world": initial,
                    "fixture": {"input_sha256": sha(canonical(fixture).encode()), "test_case": key,
                                "public_test": f"{REPO}/blob/{current['revision']}/{TEST}",
                                "public_test_sha256": sha(sources[TEST].encode())},
                    "artifact": {"origin": "pinned native Git CLI", "binary_sha256": current["sha256"],
                                 "argv": ["git", "apply", *flags, *fixture["argv"]]},
                }
                members = []
                for view in VIEWS:
                    row = with_view(parent, prefix, suffix, target, view)
                    row["id"] = row["task_id"] = f"{BASE}/git/{key}/{role}/{view}"
                    members.append(row)
                paired.append(members)
            controls.update(validate_pair(paired, renderer))
            rows.extend(row for member in paired for row in member)
            cases[key] = {"initial_sha256": sha(canonical(initial).encode()), "relation": relation,
                          "observations": {role: {"exit": result["exit"],
                                                  "complete_sha256": sha(canonical(result).encode()),
                                                  "world_sha256": sha(canonical(result["world"]).encode()),
                                                  "changes": sorted(world_delta(initial, result["world"]))}
                                           for role, result in results.items()},
                          "historic_comparator_agrees": True, "runs_per_command": 2}
            print(key, relation, flush=True)
        except (ValueError, OSError, RuntimeError) as error:
            skipped[key] = str(error)
            print(key, error, flush=True)
    if skipped:
        write(out / "partial.jsonl", jsonl(rows))
        write(out / "failures.json", (canonical(skipped) + "\n").encode())
        raise ValueError("not all published upstream observations reproduced")

    path = f"{BASE}/train.jsonl"
    raw = jsonl(rows)
    report = {"exports": {"train": sha(raw)}, "rows": len(rows), "pairs": len(cases), "upstream_projects": 1,
              "native_tests": ["atomic mixed patch", "partial mixed patch", "partial mixed rename", "clean patch"],
              "scope": "Native Git CLI behavior on one pinned upstream regression, including mixed-hunk writes before nonzero exit.",
              "tested_runtimes": RUNTIMES, "source_archive_sha256": ARCHIVE_PIN, "cases": cases, "controls": controls,
              "max_context_tokens": max(row["context_tokens"] for row in controls.values())}
    registry = {
        "inventory_entry": {
            "id": BASE, "operator": "semantic_apply", "evidence": "native_reference",
            "path": f"{BASE}/report.json", "rows": [path], "row_sha256": {path: ["exports", "train"]},
            "select": [name for name in report if name != "controls"],
            "supporting_notices": [
                {"repo": REPO, "license": LICENSE, "revision": spec["revision"], "path": "COPYING",
                 "sha256": sha(archive[key]["COPYING"].encode()),
                 "runs_copy": f"{BASE}/Git-{spec['version']}-COPYING"} for key, spec in RUNTIMES.items()
            ],
        },
        "sources": [{"path": path, "inventory": BASE, "pool": "single_turn_sources"}],
    }
    return raw, report, registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / BASE)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    umask = os.umask(0o002)
    try:
        raw, report, registry = export(args.out)
    finally:
        os.umask(umask)
    receipt = HERE / "observed.json"
    if args.record:
        write(receipt, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    elif report != json.loads(receipt.read_bytes()):
        raise ValueError("partial Apply results differ from the published receipt")
    write(args.out / "train.jsonl", raw)
    for name, value in (("report.json", report), ("registry.json", registry)):
        write(args.out / name, (canonical(value) + "\n").encode())


if __name__ == "__main__":
    main()
