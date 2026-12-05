"""Reproduce the two native language bindings and the Go drivers from pinned releases."""

import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = ROOT / "runs/lineage-coverage"
sys.path.insert(0, str(HERE.parent / "native_suites"))
from collect import prepare


def run(argv, **kwargs):
    subprocess.run(argv, check=True, **kwargs)


def main():
    (OUT / "repos").mkdir(parents=True, exist_ok=True)
    (OUT / "build").mkdir(exist_ok=True)
    for project, (repo, revision, _, _) in json.loads((HERE / "pins.json").read_text()).items():
        if project == "starlark-go":
            cache = ROOT / "runs/polyglot-breadth/native-suites/cache"
            cache.mkdir(parents=True, exist_ok=True)
            prepare(project, cache)
            continue
        tree = OUT / "repos" / project
        if not (tree / ".git").is_dir():
            run(["git", "init", "-q", tree])
            run(["git", "remote", "add", "origin", "https://github.com/" + repo], cwd=tree)
        if subprocess.run(
            ["git", "cat-file", "-e", revision + "^{commit}"], cwd=tree, capture_output=True
        ).returncode:
            run(["git", "fetch", "--depth", "1", "origin", revision], cwd=tree)
        run(["git", "checkout", "--detach", revision], cwd=tree)
    run(["uv", "venv", "--allow-existing", "--python", "3.12", OUT / "py"])
    run(["uv", "pip", "install", "--python", OUT / "py/bin/python", "-r", HERE / "native-requirements.txt"])
    run(
        ["go", "build", "-mod=vendor", "-p", "2", "-o", OUT / "build/cel-go", HERE / "cel_driver.go"],
        cwd=OUT / "repos/cel-go",
        env={**os.environ, "GOMAXPROCS": "2"},
    )


if __name__ == "__main__":
    main()
