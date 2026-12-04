"""Preserve student-prefix target transitions and reproduce native outcomes in independent workspaces."""
import argparse
import copy
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tarfile
import tempfile

from evidence import read_checked
from record import ROOT
from tinker_multimodal import repo_snapshot
from tinker_multimodal.repo_artifact import publish
from tinker_multimodal.transform_cli import verify

HERE = Path(__file__).resolve().parent
RELEASE = HERE / "continuations"
ARMS = {"csv": ("shell-from-sampled-csv-verified", True),
        "libyaml-stdlib": ("shell-libyaml-stdlib-continuation", False),
        "libyaml-pinned-library": ("shell-libyaml-student-continuation", True)}


def wire(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def pack(out):
    members, arms = {}, {}
    for arm, (name, admitted) in ARMS.items():
        path = ROOT / "runs" / name
        state = json.loads((path / "state.json").read_bytes())
        row = json.loads((path / "row.private.json").read_bytes())
        prefix = json.loads((path / "student-prefix.json").read_bytes())
        target = state.get("sealed") if admitted else state["events"][-1]["after"]
        if not target or admitted != (path / "train.jsonl").exists():
            raise ValueError(f"{arm}: unexpected training disposition")
        if admitted:
            accepted = json.loads((path / "result.json").read_bytes())
            assert accepted["passed"] and accepted["tree_sha256"] == target
        public = [e["public"] for e in state["events"] if e["kind"] == "public"]
        if not public or public[-1]["passed"] != admitted:
            raise ValueError(f"{arm}: claimed disposition differs from public feedback")
        manifests = {state["initial"], *(e["after"] for e in state["events"])}
        if pin := state.get("teacher_dependency"):
            manifests.add(pin["tree"])
        for key in manifests:
            members["trees/" + key] = read_checked(path / "trees", key)
            for _, _, kind, sha in repo_snapshot.load_json(path / "trees", key):
                if kind == "file":
                    members["trees/" + sha] = read_checked(path / "trees", sha)
        for event in state["events"]:
            if event["kind"] == "shell":
                key = event["transcript"]
                members["logs/" + key] = read_checked(path / "logs", key)
        # Native test packets here are training fixtures. Student checkpoints and hidden thought are omitted.
        members["arms/" + arm + ".json"] = wire({"task": row["id"], "target_contract": row["verifier"]["target_contract"],
            "public": row["verifier"]["public_cases"], "private": row["verifier"]["private_cases"] if admitted else [],
            "state": state, "student": prefix, "target": target})
        arms[arm] = {"upstream": row["oss_repo"], "revision": row["oss_commit"], "student_checkpoint": prefix["checkpoint"],
                     "initial_target": state["initial"], "final_target": target, "passed": admitted,
                     "shell_commands": sum(e["kind"] == "shell" for e in state["events"]),
                     "export": accepted["exports"]["train"] if admitted else None}
    if arms["libyaml-stdlib"]["student_checkpoint"] != arms["libyaml-pinned-library"]["student_checkpoint"]:
        raise ValueError("the two libyaml arms do not begin at the same sampled checkpoint")
    with tarfile.open(out, "w:xz") as archive:
        for name, data in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, BytesIO(data))
    return arms


def replay(archive, arms):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        with tarfile.open(archive, "r:xz") as package:
            package.extractall(root, filter="data")
        for arm, summary in arms.items():
            task = json.loads((root / "arms" / (arm + ".json")).read_bytes())
            start = root / (arm + "-student")
            repo_snapshot.restore(start, root / "trees", summary["initial_target"])
            target = root / (arm + "-target")
            repo_snapshot.restore(target, root / "trees", task["target"])
            handle = publish(target, root / "artifacts", **task["target_contract"])
            if handle["tree_sha256"] != summary["final_target"]:
                raise ValueError(f"{arm}: restored target tree changed")
            cases = [*task["public"], *task["private"]]
            result = verify(root / "artifacts", handle, cases, public_feedback=False)
            if result["passed"] != summary["passed"]:
                raise ValueError(f"{arm}: restored native disposition differs")
            if result["passed"] and result["verified_cases"] != len(cases):
                raise ValueError(f"{arm}: partial native replay")
            summary.update(artifact=handle["artifact_id"], cases_submitted=len(cases), replay_passed=result["passed"],
                           student_target_files=sum(f.is_file() for f in start.rglob("*")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--release", type=Path, default=RELEASE)
    opt = parser.parse_args()
    opt.release.mkdir(parents=True, exist_ok=True)
    file = opt.release / "shell-targets.tar.xz"
    receipt = opt.release / "observed.json"
    if opt.freeze:
        arms = pack(file)
        previous = None
    else:
        previous = json.loads(receipt.read_bytes())
        arms = copy.deepcopy(previous["arms"])
        if hashlib.sha256(file.read_bytes()).hexdigest() != previous["archive_sha256"]:
            raise ValueError("continuation archive digest differs")
    replay(file, arms)
    data = {"archive_sha256": hashlib.sha256(file.read_bytes()).hexdigest(), "arms": arms,
            "scope": "Native replay from observed shell trees and original sampled student targets."}
    if previous is not None and data != previous:
        raise ValueError("continuation replay diverged")
    if opt.freeze:
        receipt.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    print(json.dumps({arm: r["replay_passed"] for arm, r in arms.items()}))


if __name__ == "__main__":
    main()
