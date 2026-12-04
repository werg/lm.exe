"""Cross-check isolated Markdown implementations on independent pinned fixture projects."""
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE.parent), str(ROOT / "training")]
from collect import SOURCES, blocked, candidates, dom, git, sha, wire
from tinker_multimodal.transform_cli import invoke
from tinker_multimodal.repo_snapshot import snapshot

PINS = {
    "cmark": ("commonmark/cmark", "4bc0a0b7dee3434e340771893d3ae68d3a588763", "COPYING", "C"),
    "markdown-it-py": ("executablebooks/markdown-it-py", "bee6d1953be75717a3f2f6a917da6f464bed421d", "LICENSE", "Python"),
    "mdurl": ("executablebooks/mdurl", "596bf1c8752de45fa576a52c315d6d8cc5bb1a4e", "LICENSE", "Python"),
    **{repo.split("/")[1]: (repo, pin, notice, language)
       for repo, (pin, notice, _) in SOURCES.items()
       if (language := {"markdown-it": "TypeScript", "marked": "TypeScript", "kramdown": "Ruby",
                        "pulldown-cmark": "Rust"}.get(repo.split("/")[1]))},
}
DEPS = ROOT / "runs/collection-deps"
REPOS = [name for name in PINS if name != "mdurl"]


def commands():
    ruby = str(Path(shutil.which("ruby")).resolve())
    return {
        "cmark": ["/deps/cmark-build/src/cmark"],
        "pulldown-cmark": ["/deps/pulldown-release/target/release/pulldown-cmark"],
        "kramdown": [ruby, "-I", "/deps/kramdown/lib", "-r", "kramdown", "-e",
                     "STDOUT.write Kramdown::Document.new(STDIN.read).to_html"],
        "markdown-it-py": ["/usr/bin/python3", "-B", "-c",
                           "import sys; from markdown_it import MarkdownIt; sys.stdout.write(MarkdownIt('commonmark').render(sys.stdin.read()))"],
        "markdown-it": ["/usr/bin/node", "--input-type=module", "-e",
                        "import md from '/deps/markdown-it/dist/browser/markdown-it.esm.min.mjs';import fs from 'node:fs';process.stdout.write(md('commonmark').render(fs.readFileSync(0,'utf8')))"],
        "marked": ["/usr/bin/node", "--input-type=module", "-e",
                   "import {marked} from '/deps/marked-native.mjs';import fs from 'node:fs';process.stdout.write(marked.parse(fs.readFileSync(0,'utf8'),{gfm:false}))"],
    }


def fixtures(limit):
    all_rows = {}
    for repo, (pin, _, _) in SOURCES.items():
        local = DEPS / repo.split("/")[1]
        rows = []
        for source, expected, index, text, html in candidates(repo, local, pin):
            if not text.strip() or max(len(text.encode()), len(html.encode())) > 6000 or blocked(text) or blocked(html):
                continue
            try:
                tree = dom(html)
            except ValueError:
                continue
            if tree:
                key = sha(text.replace("\r\n", "\n").rstrip("\n").encode())
                rows.append(dict(repo=repo, revision=pin, path=source, expected_path=expected, index=index,
                                 document=text, upstream_html=html, upstream_dom=tree, input_id=key))
        all_rows.update({(repo, r["input_id"]): r for r in sorted(rows, key=lambda r: r["input_id"])[:limit]})
    observations = {}
    for row in all_rows.values():
        for other in all_rows.values():
            if row["input_id"] == other["input_id"] and row["upstream_dom"] != other["upstream_dom"]:
                observations[row["input_id"]] = True
    return [r for r in all_rows.values() if r["input_id"] not in observations]


def run(command, document):
    with tempfile.TemporaryDirectory() as folder:
        mounts = ["--ro-bind", "/usr", "/usr", "--ro-bind", "/nix/store", "/nix/store",
                  "--ro-bind", str(DEPS), "/deps", "--tmpfs", "/tmp", "--dev", "/dev",
                  "--bind", folder, "/world"]
        for name in ("bin", "lib", "lib64"):
            root = Path("/") / name
            if root.is_symlink():
                mounts += ["--symlink", str(root.readlink()), str(root)]
            elif root.exists():
                mounts += ["--ro-bind", str(root), str(root)]
        result = invoke(mounts, command, cwd="/world", stdin=document.encode(), seconds=4,
                        env={"LANG": "C.UTF-8", "PYTHONPATH": "/deps/markdown-it-py:/deps/mdurl/src",
                             "HOME": "/tmp"}, memory_mb=1536)
        status, stdout, stderr, elapsed = result
        observed = {"exit": status, "stdout": base64.b64encode(stdout).decode(),
                    "stderr": base64.b64encode(stderr).decode(), "world_sha256": snapshot(Path(folder))}
        return observed, elapsed


def verify_row(row, recipes):
    checks = {}
    for name in REPOS:
        try:
            a, a_time = run(recipes[name], row["document"])
            b, b_time = run(recipes[name], row["document"])
            if a != b or a["exit"] or a["stderr"]:
                failure = base64.b64decode(a["stderr"]).decode(errors="replace")[-300:]
                raise ValueError(f"unstable or unsuccessful: {a['exit']} {failure}")
            if dom(base64.b64decode(a["stdout"]).decode()) != row["upstream_dom"]:
                raise ValueError("upstream DOM differs")
            checks[name] = {"observed": a, "wall_s": [a_time, b_time]}
        except (ValueError, RuntimeError, OSError) as exc:
            checks[name] = {"error": str(exc)}
    return {**row, "checks": checks}


def write_jsonl(path, rows):
    path.write_text("".join(wire(row) + "\n" for row in rows))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/markup-ports")
    parser.add_argument("--per-fixture-project", type=int, default=45)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (_, pin, notice, _) in PINS.items():
        if git(DEPS / name, "rev-parse", "HEAD").decode().strip() != pin:
            raise ValueError(f"unexpected checkout for {name}")
        (args.out / (name + "-NOTICE.txt")).write_bytes(git(DEPS / name, "show", f"{pin}:{notice}"))
    recipes = commands()
    pairs = Counter()
    exact_c = Counter()
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool, (args.out / "observations.jsonl").open("w") as stream:
        for row in pool.map(lambda row: verify_row(row, recipes), fixtures(args.per_fixture_project)):
            verified = {name: report["observed"] for name, report in row["checks"].items() if "observed" in report}
            a = verified.get("cmark")
            if a:
                for name, b in verified.items():
                    if name != "cmark" and a == b and row["repo"] not in {PINS[name][0], PINS["cmark"][0]}:
                        exact_c[name] += 1
            for first, second in combinations(verified, 2):
                if row["repo"] not in {PINS[first][0], PINS[second][0]}:
                    pairs[first + " / " + second] += 1
            stream.write(wire(row) + "\n")
            stream.flush()
            results.append(row)
    report = {"fixture_rows": len(results), "unique_inputs": len({r["input_id"] for r in results}),
              "fixture_projects": dict(Counter(r["repo"] for r in results)), "implementation_pins": PINS,
              "native_matches": dict(Counter(k for r in results for k, v in r["checks"].items() if "observed" in v)),
              "independent_pair_cases": dict(pairs), "independent_cmark_byte_matches": dict(exact_c)}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
