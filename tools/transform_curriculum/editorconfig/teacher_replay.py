"""Rebuild the blinded shell teacher's target and test fresh downstream project worlds."""
import argparse
import gzip
import base64
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
import tempfile

from collect import CORES, HERE, ROOT, contract, digest, dump, write
sys.path.insert(0, str(HERE.parent / "shell_teacher"))
from evidence import pack, restore_members
from tinker_multimodal import repo_snapshot, transform_script
from tinker_multimodal.repo_artifact import publish
from tinker_multimodal.transform_cli import mismatches, observe, verify


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--session", type=Path, default=ROOT / "runs/editorconfig-blind-sol")
    cli.add_argument("--out", type=Path, default=ROOT / "runs/editorconfig-ports")
    cli.add_argument("--pack", action="store_true")
    args = cli.parse_args()
    archive = HERE / "teacher-shell.json.gz"
    held = HERE / "held-worlds.private.json.gz"
    if args.pack:
        pack(args.session, archive)
        dev, = [r for r in map(json.loads, (args.out / "dev.jsonl").read_text().splitlines())
                if r["id"] == "editorconfig/python-to-ruby/whole/dev"]
        write(held, gzip.compress(dump({k: dev["verifier"][k] for k in ("public_cases", "private_cases")}).encode(), mtime=0))
    bundle = json.loads(gzip.decompress(archive.read_bytes()))
    state = bundle["state"]
    row, = [r for r in map(json.loads, (args.out / "train.jsonl").read_text().splitlines()) if r["id"] == state["task"]]
    dev = json.loads(gzip.decompress(held.read_bytes()))
    cases = dev["public_cases"] + dev["private_cases"]
    observations = []
    controls = []
    times = []
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        restore_members(root, bundle)
        target = root / "ruby"
        repo_snapshot.restore(target, root / "trees", state["sealed"])
        src = root / "python"
        for path, body in row["verifier"]["workspace_files"].items():
            f = src / path
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(body.encode())
        if repo_snapshot.snapshot(src) != state["source"]:
            raise ValueError("the restored source differs from the blinded teacher's input")
        for p in CORES["python"]["notices"]:
            if (src / p).read_bytes() != (target / "source-notices" / p).read_bytes():
                raise ValueError("source notice was lost")
        handle = publish(target, root / "artifacts", **contract("ruby"))
        programs = {"source": transform_script.prepare(src, contract("python")),
                    "target": transform_script.prepare(target, contract("ruby"))}
        for c in cases:
            results = {name: observe(c, p)[0] for name, p in programs.items()}
            observations.append({"id": c["id"], "queries": len(json.loads(base64.b64decode(c["stdin"]))),
                                 "source_match": not mismatches(c, results["source"]), "target_match": not mismatches(c, results["target"])})
        for module in sorted(target.glob("*.rb")):
            saved = root / module.name
            module.rename(saved)
            try:
                broken = publish(target, root / "artifacts", **contract("ruby"))
                rejected = not verify(root / "artifacts", broken, cases[:1])["passed"]
            except ValueError:
                rejected = True
            finally:
                saved.rename(module)
            controls.append({"removed": module.name, "rejected": rejected})
        cpu = min(os.sched_getaffinity(0))
        rng = random.Random(42)
        for c in [cases[0], cases[-1]]:
            orders = [("source", "target"), ("target", "source")] * 3
            rng.shuffle(orders)
            for order in orders:
                elapsed = {"case": c["id"], "order": list(order)}
                for name in order:
                    actual, seconds = observe(c, programs[name], cpu=cpu)
                    elapsed[name] = seconds
                    if mismatches(c, actual):
                        elapsed["diverged"] = name
                times.append(elapsed)
        sizes = {name: sum(p.stat().st_size for p in folder.rglob("*" + ext)) for name, folder, ext in
                 [("source", src, ".py"), ("target", target, ".rb")]}
    receipt = {"task": state["task"], "teacher": "blind ordinary-shell Sol agent", "archive_sha256": digest(archive.read_bytes()),
               "held_worlds_sha256": digest(held.read_bytes()), "artifact": handle, "source_tree": state["source"],
               "native_held": observations, "removed_module_controls": controls, "implementation_bytes": sizes,
               "timings": times, "median_fresh_process_seconds": {arm: median(r[arm] for r in times) for arm in ("source", "target")}}
    print(json.dumps({k: v for k, v in receipt.items() if k != "timings"}, sort_keys=True))
    write(args.out / "teacher-replay.json", (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode())
    if (not all(c["source_match"] and c["target_match"] for c in observations)
            or not all(c["rejected"] for c in controls) or any("diverged" in t for t in times)):
        raise ValueError("Native replay or dependency control failed. See teacher-replay.json.")


if __name__ == "__main__":
    main()
