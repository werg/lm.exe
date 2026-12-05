"""Rebuild the sealed Go target and run the pinned downstream HTTP server on loopback."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = next(
    parent for parent in HERE.parents if (parent / "AGENTS.md").exists() and (parent / "training").is_dir()
)
OUT = ROOT / "runs/stage5-commissioned-ms"
SEND = "4d246b3429f3ea44bb3a3193ef30d4497400f8ef"
MS = "1c6264b795492e8fdecbc82cb8802fcfbfc08d26"


def digest(data):
    return sha256(data).hexdigest()


def snapshot(root):
    return {
        p.relative_to(root).as_posix(): (p.stat().st_mode, digest(p.read_bytes()))
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def capture():
    for repo, rev in [("ms", MS), ("send", SEND)]:
        path = OUT / "checkouts" / repo
        assert subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip() == rev
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        caller = root / "send"
        caller.mkdir()
        archive = root / "src.tar"
        subprocess.run(
            ["git", "-C", OUT / "checkouts/send", "archive", "--format=tar", "-o", archive, SEND],
            check=True,
        )
        with tarfile.open(archive) as tar:
            tar.extractall(caller, filter="data")
        deps = root / "deps"
        deps.mkdir()
        lock = json.loads((HERE / "dependency-lock.json").read_text())
        (deps / "package.json").write_text(json.dumps(lock["packages"][""]))
        shutil.copyfile(HERE / "dependency-lock.json", deps / "package-lock.json")
        subprocess.run(["npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund"], cwd=deps, check=True)
        (caller / "node_modules").symlink_to(deps / "node_modules", target_is_directory=True)
        sealed = json.loads((OUT / "report.json").read_text())["complete"]["artifact"]["tree_sha256"]
        trees = OUT / "ms/session/trees"
        assert digest((trees / sealed).read_bytes()) == sealed
        files = []
        for name, _, kind, ref in json.loads((trees / sealed).read_text()):
            if kind == "file" and name.endswith(".go"):
                raw = (trees / ref).read_bytes()
                assert digest(raw) == ref
                (root / name).write_bytes(raw)
                files.append(name)
        binary = root / "duration"
        subprocess.run(
            ["go", "build", "-trimpath", "-p", "2", "-o", binary, *files],
            cwd=root,
            check=True,
            env={**os.environ, "GOMAXPROCS": "2"},
        )
        fixtures = caller / "test/fixtures"
        before = snapshot(fixtures)
        runs = {}
        for mode in ("upstream", "go", "zero"):
            obs = subprocess.check_output(
                ["node", HERE / "observe.cjs", caller, OUT / "checkouts/ms", binary, mode],
                text=True,
                timeout=40,
            )
            runs[mode] = json.loads(obs)
            assert snapshot(fixtures) == before
        baseline = runs["upstream"]
        assert len(baseline) >= 6 and all(
            item["received"]["status"] == 200
            and item["received"]["headers"]["cache-control"] == item["expected"]
            and item["received"]["body"]
            for item in baseline
        )
        if baseline != runs["go"]:
            raise ValueError("Go substitution differs from the native HTTP consumer")
        observed = [r for r in baseline if r["duration_calls"]]
        wrong = [r["name"] for r, control in zip(baseline, runs["zero"], strict=True) if r != control]
        assert len(observed) >= 3 and len(wrong) >= 3
        return dict(
            send_revision=SEND,
            ms_revision=MS,
            go_target_tree=sealed,
            runtime_dependencies=digest((HERE / "dependency-lock.json").read_bytes()),
            fixture_files=len(before),
            unchanged_after_all_three_runs=True,
            upstream_and_go_http=baseline,
            zero_control_mismatches=wrong,
        )


if __name__ == "__main__":
    report = capture()
    (OUT / "consumer-http.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(len(report["upstream_and_go_http"]), report["zero_control_mismatches"])
