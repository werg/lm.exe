"""Rescreen explicitly restored CommonJS syntax and replay authored native fixtures."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import json
from pathlib import Path
import re
import subprocess
import tempfile

from collect import HERE, ROOT, REPO_PROTOCOL, digest, export, key, node, protocol, qualify, save
from consumers import BASE, DISTRO, git_repo, historical_lineages, metadata

PREVIOUS = "cb9fcb2^"
RESERVED = {"https://github.com/sindresorhus/camelcase"}
SYNTAX = re.compile(r"^unsupported ([A-Z][A-Za-z]+) at (\d+)$")


@contextmanager
def inspector_for(core_bytes):
    core_dir = ROOT / "tools/lm_pseudo"
    with tempfile.NamedTemporaryFile(dir=core_dir, suffix=".mjs") as core:
        core.write(core_bytes)
        core.flush()
        relative = "../../lm_pseudo/" + Path(core.name).name
        old_text = (HERE / "inspect.mjs").read_text().replace("../../lm_pseudo/core.mjs", relative)
        with tempfile.NamedTemporaryFile(dir=HERE, suffix=".mjs") as inspector:
            inspector.write(old_text.encode())
            inspector.flush()

            def run(payload):
                raw = subprocess.check_output(["node", inspector.name], input=json.dumps(payload).encode(),
                                              stderr=subprocess.PIPE, timeout=100)
                return json.loads(raw)

            yield run


def reasons(results):
    totals = Counter()
    examples = {}
    for result in results:
        error = result.get("error")
        if not error:
            continue
        match = SYNTAX.search(error)
        if match:
            name = match[1]
            totals[name] += 1
            cases = examples.setdefault(name, [])
            if len(cases) < 6:
                cases.append({"package": result["name"], "error": error})
    return {"counts": dict(totals.most_common()), "examples": examples}


def diagnostic_examples(catalog, evidence):
    """Report the exact module and AST properties behind representative first failures."""
    trigger = "modules[id] = compile(source);"
    patch = r"""
    try {
      modules[id] = compile(source);
    } catch (error) {
      const match = / at (\d+)$/.exec(error.message);
      if (!match) throw error;
      const offset = Number(match[1]);
      const nodes = [];
      walk(ast(source), node => {
        if (node.start !== offset) return;
        nodes.push({
          type: node.type, operator: node.operator, kind: node.kind, method: node.method,
          computed: node.computed, target: node.left?.type,
        });
      });
      throw new Error(JSON.stringify({message: error.message, package: pkg, file: raw,
        line: source.slice(0, offset).split('\n').length, nodes}));
    }
    """
    text = (HERE / "inspect.mjs").read_text()
    if text.count(trigger) != 1:
        raise ValueError("Package compile instrumentation anchor changed")
    names = sorted({case["package"] for kind, _ in list(evidence["counts"].items())[:12]
                    for case in evidence["examples"][kind][:2]})
    with tempfile.NamedTemporaryFile(dir=HERE, suffix=".mjs") as inspector:
        inspector.write(text.replace(trigger, patch).encode())
        inspector.flush()
        result = subprocess.check_output(
            ["node", inspector.name], input=json.dumps({"mode": "screen", "catalog": catalog, "names": names}).encode(),
            stderr=subprocess.PIPE, timeout=100,
        )
    diagnostics = {}
    for item in json.loads(result):
        error = item.get("error", "")
        if error.startswith("{"):
            diagnostics[item["name"]] = json.loads(error)
    return diagnostics


def npm_roots(folders, distro):
    staged = metadata(distro)
    known_repos = {value[3] for value in staged.values()}
    names, catalog = {}, {}
    for folder in folders:
        for directory in sorted(folder.iterdir()):
            if directory.name.startswith(("@", ".")):
                continue
            try:
                meta = json.loads((directory / "package.json").read_text())
                repo = git_repo(meta, {})
            except (OSError, ValueError, TypeError):
                continue
            catalog[directory.name] = str(directory)
            if repo and directory.name not in staged and repo not in known_repos:
                names[directory.name] = repo
    return names, catalog


def prior_roots(paths):
    old = historical_lineages() | RESERVED
    for folder in paths:
        for split in ("train", "dev"):
            for line in (folder / f"{split}.jsonl").read_text().splitlines():
                row = json.loads(line)
                old.add(row["oss_repo"].lower().removesuffix(".git"))
                old.update(pin["repository"].lower().removesuffix(".git") for pin in row["provenance"].values())
        p = folder / "snapshots.json"
        if p.is_file():
            known = json.loads(p.read_text()).get("repository_families", {})
            old.update(info["family"] for repo, info in known.items() if repo in old)
            old.update(repo for repo, info in known.items() if info["family"] in old)
    return old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "lexical-for")
    parser.add_argument("--distribution", type=Path, default=DISTRO / "sources")
    parser.add_argument("--before", default=PREVIOUS)
    parser.add_argument("--reason", action="append", default=[])
    parser.add_argument("--npm-catalog", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--exclude", type=Path, action="append",
                        default=[BASE / "merged", DISTRO / "merged", BASE / "consumer-expansion-frozen",
                                 BASE / "consumer-dynamic"])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "downloads").mkdir(exist_ok=True)
    cache = BASE / "downloads" if args.npm_catalog else DISTRO / "downloads"
    for path in cache.iterdir():
        link = args.out / "downloads" / path.name
        if path.is_file() and not link.exists():
            link.symlink_to(path.resolve())
    args.excluded = prior_roots(args.exclude)
    if args.npm_catalog:
        roots, catalog = npm_roots(args.npm_catalog, args.distribution)
        names = [name for name in sorted(roots) if roots[name] not in args.excluded]
        args.distribution = None
    else:
        staged = metadata(args.distribution)
        catalog = {p.name: str(p) for p in args.distribution.iterdir() if (p / "package.json").is_file()}
        names = [name for name in sorted(staged) if staged[name][3] not in args.excluded]
    syntax = set(args.reason or ["VariableDeclaration"])
    old_rejected = {}
    remaining = []
    candidates = {}
    followup = Counter()
    current_core = ROOT / "tools/lm_pseudo/core.mjs"
    previous_core = subprocess.check_output(["git", "show", f"{args.before}:tools/lm_pseudo/core.mjs"], cwd=ROOT)
    current_bytes = current_core.read_bytes()
    with inspector_for(previous_core) as previous, inspector_for(current_bytes) as current:
        # Both static compilers are frozen for this comparison.
        for start in range(0, len(names), 64):
            batch = {"mode": "screen", "catalog": catalog, "names": names[start:start + 64]}
            before = previous(batch)
            after = current(batch)
            old = {r["name"]: r.get("error", "") for r in before}
            remaining.extend(after)
            for item in after:
                reason = SYNTAX.match(old[item["name"]])
                if not reason or reason[1] not in syntax:
                    continue
                old_rejected[item["name"]] = reason[1]
                if "value" in item:
                    candidates[item["name"]] = item["value"]
                else:
                    followup[item["error"].split(" at ", 1)[0].split(":", 1)[0]] += 1
    if current_core.read_bytes() != current_bytes:
        raise ValueError("Shared IR runtime changed during paired static screening; re-run on the final revision")
    evidence = {
        "previous": subprocess.check_output(["git", "rev-parse", args.before], text=True, cwd=ROOT).strip(),
        "previous_core_sha256": digest(previous_core), "current_core_sha256": digest(current_bytes),
        "roots_screened": len(names), "remaining": reasons(remaining), "prior_syntax_blockers": old_rejected,
        "selected_syntax": sorted(syntax),
        "newly_lowerable": sorted(candidates), "remaining_for_former_blockers": dict(followup),
    }
    evidence["diagnostic_examples"] = diagnostic_examples(catalog, evidence["remaining"])
    save(args.out / "screen.json", json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: evidence[k] for k in ("roots_screened", "newly_lowerable", "remaining_for_former_blockers")}), flush=True)
    screening = dict(Counter(item["error"].split(" at ", 1)[0].split(":", 1)[0]
                             for item in remaining if "error" in item))
    proof = protocol((*REPO_PROTOCOL, *(str((HERE / file).relative_to(ROOT)) for file in (
        "loop_rescreen.py", "inspect.mjs", "distribution_pins.py", "collect.py",
    ))), (("node", "--version"), ("bwrap", "--version")))
    accepted, failures = {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(qualify, args, candidate, key([proof, candidate])): name
                   for name, candidate in candidates.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                accepted[name] = future.result()
                print(f"{name}: {accepted[name]['cases']} witnessed authored assertions", flush=True)
            except Exception as error:
                failures[name] = str(error)[:450]
                print(f"{name}: {failures[name]}", flush=True)
    if current_core.read_bytes() != current_bytes:
        raise ValueError("Shared IR runtime changed during native qualification; refusing export")
    export(args, accepted, failures, screening, args.excluded)


if __name__ == "__main__":
    main()
