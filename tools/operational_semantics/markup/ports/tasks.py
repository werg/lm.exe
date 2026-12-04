"""Publish native-graded Markdown source-to-C tasks and validate reference and negative artifacts."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from verify_pairs import DEPS, HERE, PINS, ROOT, REPOS, git, sha, wire, write_jsonl
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.large_repo_env import format_tool_call

C_UNITS = ("blocks buffer cmark cmark_ctype commonmark houdini_href_e houdini_html_e houdini_html_u "
           "html inlines iterator latex man node references render scanners utf8 xml").split()
ENTRY = {
    "markdown-it": "src/index.ts", "marked": "src/marked.ts",
    "markdown-it-py": "markdown_it/main.py", "kramdown": "lib/kramdown.rb",
    "pulldown-cmark": "pulldown-cmark/src/main.rs",
}
PREFIX = {
    "markdown-it": ("src/",), "marked": ("src/",),
    "markdown-it-py": ("markdown_it/",), "kramdown": ("lib/",),
    "pulldown-cmark": ("pulldown-cmark/src/", "pulldown-cmark-escape/src/"),
}
EXTENSIONS = {".c", ".h", ".inc", ".rs", ".py", ".rb", ".mjs", ".js", ".ts", ".yaml", ".yml", ".json", ".toml"}
ENDPOINT = {
    "markdown-it": "Construct markdown-it with the commonmark preset and call render.",
    "marked": "Call marked.parse with gfm set to false.",
    "markdown-it-py": "Construct MarkdownIt with the commonmark preset and call render.",
    "kramdown": "Construct Kramdown::Document with default options and call to_html.",
    "pulldown-cmark": "Run the upstream pulldown-cmark CLI with default options.",
}
FIXTURE_HOLD = "thephpleague/commonmark"
SOURCE_HOLD = "pulldown-cmark"


def tracked_files(name, prefixes):
    _, pin, notice, _ = PINS[name]
    paths = git(DEPS / name, "ls-tree", "-r", "--name-only", pin).decode().splitlines()
    chosen = [path for path in paths if path == notice or
              (path.startswith(prefixes) and Path(path).suffix in EXTENSIONS) or
              path in {"README.md", "Cargo.toml", "package.json", "pyproject.toml", "LICENSE.markdown-it",
                       "pulldown-cmark/Cargo.toml", "pulldown-cmark-escape/Cargo.toml", "Cargo.lock", "package-lock.json"}]
    return {path: git(DEPS / name, "show", f"{pin}:{path}").decode() for path in chosen}


def source_tree(name):
    tree = tracked_files(name, PREFIX[name])
    if name == "markdown-it-py":
        tree.update({"vendor/mdurl/" + path: content for path, content in tracked_files("mdurl", ("src/",)).items()})
    return tree


def reference_c():
    tree = tracked_files("cmark", ("src/",))
    files = {path: text for path, text in tree.items() if path.startswith("src/")}
    for name in ("cmark_export.h", "cmark_version.h"):
        files["src/" + name] = (DEPS / "cmark-build/src" / name).read_text()
    files["NOTICE-cmark"] = tree["COPYING"]
    return files


def target_contract():
    return {"language": "c", "entry": "src/main.c",
            "build_cmd": ["/usr/bin/cc", "-O2", "-static", "-DCMARK_STATIC_DEFINE", "-Isrc",
                          "src/main.c", *["src/" + name + ".c" for name in C_UNITS], "-o", "/out/program"],
            "run_interface": {"kind": "cli", "exports": ["program"]}}


def pick(cases, maximum, per_fixture=None):
    outputs = set()
    seen = set()
    selected = []
    counts = {}
    for case in sorted(cases, key=lambda row: row["input_id"]):
        expected = case["checks"]["cmark"]["observed"]["stdout"]
        repo = case["repo"]
        if (case["input_id"] not in seen and expected not in outputs and
                (per_fixture is None or counts.get(repo, 0) < per_fixture)):
            outputs.add(expected)
            seen.add(case["input_id"])
            selected.append(case)
            counts[repo] = counts.get(repo, 0) + 1
            if len(selected) == maximum:
                break
    return selected


def make_case(row):
    expected = row["checks"]["cmark"]["observed"]
    return {"stdin": base64.b64encode(row["document"].encode()).decode(),
            "argv": [], "files": {}, "expected": expected,
            "lineage": {key: row[key] for key in ("repo", "revision", "path", "expected_path", "index", "input_id")}}


def task_for(name, cases, dev_ids):
    repo, pin, notice, language = PINS[name]
    eligible = [r for r in cases if r["repo"] not in {repo, PINS["cmark"][0]} and
                "observed" in r["checks"]["cmark"] and
                r["checks"][name].get("observed") == r["checks"]["cmark"]["observed"]]
    is_dev = name == SOURCE_HOLD
    public = pick([r for r in eligible if r["repo"] != FIXTURE_HOLD and r["input_id"] not in dev_ids], 4, 2)
    excluded = {r["input_id"] for r in public}
    private = pick([r for r in eligible if r["input_id"] not in excluded and
                    (r["repo"] == FIXTURE_HOLD if is_dev else r["input_id"] not in dev_ids)], 14, 5)
    if len(public) < 3 or len(private) < 4:
        raise ValueError(f"public/private variation below minimum ({len(public)}/{len(private)})")
    if len({r["repo"] for r in public + private}) < 2:
        raise ValueError("could not select independent upstream fixture projects")
    tree = source_tree(name)
    if ENTRY[name] not in tree:
        raise ValueError(f"missing endpoint source entry: {ENTRY[name]}")
    return {"id": "native-markdown-port/" + name, "split": "dev" if is_dev else "train",
            "schema": "repo-transform-cli/v1", "repo_id": repo, "oss_repo": repo,
            "oss_commit": pin, "oss_license": "MIT", "source_files": sorted(tree),
            "source_entry": ENTRY[name], "language": "c", "source_language": language,
            "track": "whole_workload_translation",
            "prompt": f"Port the Markdown parser endpoint in the pinned {repo} source tree to a standalone C CLI. {ENDPOINT[name]} "
                      "Read one UTF-8 Markdown document from stdin until EOF. Write HTML bytes to stdout with no additional "
                      "formatting or diagnostics. Preserve the observed source endpoint's newline and escaping conventions for "
                      "the CommonMark fragment cases shown. Exit successfully, write no files, and preserve the upstream notice "
                      f"from src://{notice}. Use the supplied target build contract's named C translation units.",
            "verifier": {"kind": "repo_transform_cli", "workspace_files": tree, "target_contract": target_contract(),
                         "public_cases": list(map(make_case, public)), "private_cases": list(map(make_case, private))}}


def private_mutation(row, original):
    private = row["verifier"]["private_cases"]
    sample = min((base64.b64decode(case["stdin"]) for case in private), key=len)
    anchor = "while ((bytes = fread(buffer, 1, sizeof(buffer), stdin)) > 0) {"
    if not sample or len(sample) >= 4096 or original.count(anchor) != 1:
        raise ValueError("could not create private-input negative control")
    match = "".join(fr"\x{byte:02x}" for byte in sample)
    injected = f'if (bytes == {len(sample)} && memcmp(buffer, "{match}", bytes) == 0) return 0;'
    return original.replace(anchor, anchor + "\n      " + injected)


def grade(row, c_files, directory, *, negative=False):
    with create_interactive_env(row, artifact_dir=directory, max_turns=20) as env:
        def tool(name, args):
            reply = env.step(format_tool_call(name, args)).tool_result
            if not reply["ok"]:
                raise ValueError(str(reply))
            return reply

        _, _, notice, _ = PINS[row["id"].split("/")[-1]]
        entry = row["source_entry"]
        tool("repo.read", {"path": "src://" + entry, "mode": "file", "maxBytes": 16384})
        edits = [{"file": "dst://LICENSE-source", "copy_from": "src://" + notice}]
        if row["oss_repo"] == PINS["markdown-it-py"][0]:
            edits.extend({"file": "dst://" + path, "copy_from": "src://" + source}
                         for path, source in [("LICENSE-mdurl", "vendor/mdurl/LICENSE"),
                                              ("LICENSE-markdown-it", "LICENSE.markdown-it")])
        for path, text in c_files.items():
            body = private_mutation(row, text) if negative and path == "src/main.c" else text
            edits.append({"file": "dst://" + path, "content": body})
        for i in range(0, len(edits), 5):
            tool("repo.edit", {"edits": edits[i:i+5]})
        public_result = tool("repo.run_test", {})
        final = env.step("Submit the offline C implementation.")
        if negative:
            if (not public_result["passed"] or final.passed or final.metrics.get("mismatch") != ["stdout"] or
                    final.metrics.get("case_index", -1) < len(row["verifier"]["public_cases"])):
                raise ValueError("private-input mutation did not fail ordinary private stdout grading")
        elif not public_result["passed"] or not final.passed:
            raise ValueError(f"ordinary C grading failed: {public_result.get('reason')}, {final.metrics}")
        return {"public_passed": public_result["passed"], "private_passed": final.passed,
                "public_verified_cases": public_result.get("verified_cases"), "final": final.metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/markup-ports")
    args = parser.parse_args()
    cases = [json.loads(line) for line in (args.out / "observations.jsonl").read_text().splitlines()]
    dev_ids = {row["input_id"] for row in cases if row["repo"] == FIXTURE_HOLD}
    targets = reference_c()
    splits = {"train": [], "dev": []}
    audit = {}
    def qualify(name):
        try:
            row = task_for(name, cases, dev_ids)
            task_dir = args.out / "grader-artifacts" / name
            task_dir.mkdir(parents=True, exist_ok=True)
            positive = grade(row, targets, task_dir)
            negative = grade(row, targets, task_dir, negative=True)
            public, private = (row["verifier"][f"{split}_cases"] for split in ("public", "private"))
            result = {"positive": positive, "negative": negative, "source_files": len(row["source_files"]),
                           "source_bytes": sum(len(s.encode()) for s in row["verifier"]["workspace_files"].values()),
                           "public_cases": len(public), "private_cases": len(private),
                           "public_fixtures": [r["lineage"] for r in public], "private_fixtures": [r["lineage"] for r in private]}
            return row, result
        except (ValueError, KeyError, RuntimeError, OSError) as exc:
            return None, {"error": str(exc)}

    names = [name for name in REPOS if name != "cmark"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, (row, result) in zip(names, pool.map(qualify, names), strict=True):
            audit[name] = result
            if row is not None:
                splits[row["split"]].append(row)
            print(name, "verified" if row else result, flush=True)
    for split, rows in splits.items():
        write_jsonl(args.out / (split + ".jsonl"), rows)
    manifest = {"task_counts": {split: len(rows) for split, rows in splits.items()}, "audit": audit,
                "cmark_revision": PINS["cmark"][1], "reference_files": {path: sha(text.encode()) for path, text in targets.items()}}
    (args.out / "grader.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    print(manifest["task_counts"], {key: r["error"] for key, r in audit.items() if "error" in r}, flush=True)


if __name__ == "__main__":
    main()
