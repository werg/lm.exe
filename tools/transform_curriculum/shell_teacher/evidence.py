"""Pack or independently verify the frozen ordinary-shell trajectory for the CSV pilot."""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

from record import ROOT, episode, save
from project import qualification
from tinker_multimodal import repo_snapshot
from tinker_multimodal.transform_cli import VerificationError, build_native

HERE = Path(__file__).resolve().parent


def read_checked(store, digest):
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid digest")
    raw = (store / digest).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("content digest mismatch")
    return raw


def pack(s, path):
    state = json.loads((s / "state.json").read_text())
    if not state.get("sealed") or not json.loads((s / "result.json").read_text())["passed"]:
        raise ValueError("expected a sealed verified episode")
    keys = {state["initial"], *(e["after"] for e in state["events"])}
    trees = set(keys)
    for key in keys:
        trees.update(digest for _, _, kind, digest in repo_snapshot.load_json(s / "trees", key) if kind == "file")
    logs = {e["transcript"] for e in state["events"] if e["kind"] == "shell"}
    bundle = {"state": state, "task_packet": (s / "task.txt").read_text()}
    for name, members in (("trees", trees), ("logs", logs)):
        bundle[name] = {key: base64.b64encode(read_checked(s / name, key)).decode() for key in sorted(members)}
    path.write_bytes(gzip.compress(json.dumps(bundle, sort_keys=True).encode(), mtime=0))


def restore_members(s, bundle):
    for name in ("trees", "logs"):
        directory = s / name
        directory.mkdir()
        for key, encoded in bundle[name].items():
            content = base64.b64decode(encoded, validate=True)
            if hashlib.sha256(content).hexdigest() != key:
                raise ValueError("corrupt archived member")
            (directory / key).write_bytes(content)


def verify_archive(path, rows_path):
    record = json.loads((HERE / "observed.json").read_text())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != record["history_sha256"]:
        raise ValueError("unexpected shell archive")
    bundle = json.loads(gzip.decompress(path.read_bytes()))
    state = bundle["state"]
    with rows_path.open() as fp:
        row, = [r for r in map(json.loads, fp) if r["id"] == state["task"]]
    if row["oss_commit"] != record["revision"]:
        raise ValueError("different source revision")
    with tempfile.TemporaryDirectory() as temp:
        s = Path(temp)
        restore_members(s, bundle)
        with episode(row, s) as env:
            # Source modes may differ under another umask. The row supplies exact source bytes.
            (env._require_ws() / "src").rename(s / "src")
        result, views = qualification(s, row, state)
        for key in ("passed", "tree_sha256", "artifact", "views", "public_fixture_count", "private_fixture_count"):
            if result.get(key) != record[key]:
                raise ValueError(f"{key} did not reproduce")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "target"
            repo_snapshot.restore(work, s / "trees", state["sealed"])
            if (work / "LICENSE").read_bytes() != (s / "src/LICENSE").read_bytes():
                raise ValueError("license did not survive replay")
            required = []
            for source in sorted(work.glob("*.go")):
                hidden = work.parent / source.name
                source.rename(hidden)
                try:
                    build_native(work, row["verifier"]["target_contract"])
                except VerificationError as exc:
                    if not str(exc).startswith("build_failed:"):
                        raise
                    required.append(source.name)
                finally:
                    hidden.rename(source)
            if len(required) < 2:
                raise ValueError("two independently required Go files expected")
    return {"tree_sha256": result["tree_sha256"], "views": len(views), "history_sha256": digest,
            "required_go_files": required, "license_matches": True, "private_fixture_count": result["private_fixture_count"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "verify"])
    parser.add_argument("--session", type=Path, default=ROOT / "runs/shell-teacher-csv")
    parser.add_argument("--archive", type=Path, default=HERE / "csv-shell.json.gz")
    parser.add_argument("--rows", type=Path, default=ROOT / "runs/bulk-ports/curriculum/train.jsonl")
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.session, args.archive)
    else:
        print(json.dumps(verify_archive(args.archive, args.rows), indent=2))


if __name__ == "__main__":
    main()
