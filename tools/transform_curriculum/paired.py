"""Measure gated, base, and specialist checkpoints on the same immutable operator panel."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from build import ROOT, atomic

PANELS = {
    "semantics": ("wave55_active_jq","runs/jq-active/dev.jsonl","runs/inkling-v17-operator-active-semantics"),
    "translation": ("wave53_closures","runs/wave53-native-closures/dev.jsonl","runs/inkling-v17-operator-translation-rl"),
    "ir": ("wave54_ir","runs/universal-ir/dev.jsonl","runs/inkling-v17-operator-universal-ir"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator",choices=PANELS)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--wait",action="store_true",help="monitor the existing learner until its final checkpoint is ready")
    args = parser.parse_args()
    suite, dataset, learner = PANELS[args.operator]
    out = (args.out or ROOT/"runs"/("paired-transform-"+args.operator)).resolve()
    out.mkdir(parents=True,exist_ok=True)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        work = out/"runner"
        if not work.exists():
            subprocess.run(["git","-C",str(ROOT),"worktree","add","--quiet","--detach",str(work),"HEAD"], check=True)
        if not (work/"node_modules").exists():
            (work/"node_modules").symlink_to(ROOT/"node_modules", target_is_directory=True)
        panel = work/dataset
        if not panel.is_file():
            panel.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/dataset,panel)
        gatefile = out/"gate.json"
        if not gatefile.is_file():
            shutil.copyfile(ROOT/"runs/eval-v17-tier3c-final-canary-gate/canary_gate.json",gatefile)
        gate = json.loads(gatefile.read_text())
        if not gate["passed"]:
            raise ValueError("starting sampler lacks a passing canary")
        ids = {json.loads(line)["id"] for line in panel.read_text().splitlines() if line}
        def measure(arm, checkpoint=None):
            command = [sys.executable,"-u",str(work/"tools/eval-wave26-29-suite.py"),"--suites",suite,
                       "--max-turns","7","--max-ctx","32768","--max-tokens","4096","--effort","0",
                       "--model",gate["model"],"--concurrency","4","--output-dir",str(out/arm),"--resume"]
            if checkpoint:
                command.extend(["--checkpoint",checkpoint])
            with (out/(arm+".log")).open("a") as logs:
                subprocess.run(command, cwd=work,env={**os.environ,"PYTHONPATH":str(work/"training")},stdout=logs,
                               stderr=subprocess.STDOUT,check=True)
            records = [json.loads(line) for line in (out/arm/"results.jsonl").read_text().splitlines()]
            if len(records) != len(ids) or {r["id"] for r in records} != ids:
                raise ValueError(arm+" has incomplete evaluation coverage")
            return {r["id"]:{"passed":r["passed"], "reason":r["reason"], "tokens":r["gen_tokens"], "turns":r["turns"]}
                    for r in records}
        scores = {}
        for arm, checkpoint in (("gated",gate["checkpoint"]),("base",None)):
            scores[arm] = measure(arm, checkpoint)
            atomic(out/"paired.json",json.dumps(scores,indent=2))
        summary = ROOT/learner/"summary.json"
        while args.wait and not summary.exists():
            time.sleep(45)
        if summary.exists():
            learned = json.loads(summary.read_text())
            if learned["model"] != gate["model"]:
                raise ValueError("model family differs from baseline")
            scores["specialist"] = measure("specialist",learned["sampler_checkpoint"])
            atomic(out/"paired.json",json.dumps(scores,indent=2))


if __name__ == "__main__":
    main()
