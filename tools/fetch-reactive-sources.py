#!/usr/bin/env python3
"""Materialize missing pinned upstream inputs one repository at a time."""

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    seen = set()
    failures = []
    for path in opt.catalog:
        for record in map(json.loads, path.open()):
            repo, commit = record["repo"], record["commit"]
            if (repo, commit) in seen:
                continue
            seen.add((repo, commit))
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not re.fullmatch(
                "[a-f0-9]{40}", commit
            ):
                raise ValueError(f"invalid pinned source in {path}")
            target = opt.out / repo.split("/")[1]
            try:
                if target.exists():
                    resolved = subprocess.check_output(
                        ["git", "-C", target, "rev-parse", "HEAD"], text=True
                    ).strip()
                    if resolved != commit:
                        raise ValueError("existing checkout has a different commit")
                    continue
                with TemporaryDirectory(dir=opt.out) as temp:
                    checkout = Path(temp) / "checkout"
                    checkout.mkdir()
                    subprocess.run(["git", "init", "-q", checkout], check=True)
                    subprocess.run(
                        [
                            "git",
                            "-C",
                            checkout,
                            "fetch",
                            "-q",
                            "--depth=1",
                            f"https://github.com/{repo}.git",
                            commit,
                        ],
                        check=True,
                        timeout=300,
                    )
                    subprocess.run(
                        ["git", "-C", checkout, "checkout", "-q", "--detach", commit],
                        check=True,
                    )
                    checkout.rename(target)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                failures.append({"repo": repo, "commit": commit, "error": str(exc)})
    for failure in failures:
        print(json.dumps(failure))
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
