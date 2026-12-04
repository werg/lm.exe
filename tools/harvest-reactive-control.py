#!/usr/bin/env python3
"""Exercise upstream SCPI instruments and articulated models in native simulators."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import mujoco
import pyvisa
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multilang.interaction_surface import frozen_paths, index_lineage, lineage
from tinker_multilang.reactive import verified_messages


def record(trace, op, p, v):
    trace.append({"operation": op, "arguments": [p], "result": v})


def scpi(source):
    raw = yaml.safe_load(source)
    for resource, dev in raw["resources"].items():
        device = raw["devices"][dev["device"]]
        for name, prop in device.get("properties", {}).items():
            if not all(k in prop for k in ("getter", "setter", "specs", "default")):
                continue
            getter = prop["getter"]["q"]
            if "{" in getter:
                continue
            constraints = prop["specs"]
            default = prop["default"]
            choices = constraints.get("valid", [])
            numeric = constraints.get("type") in ("int", "float")
            proposed = (
                choices
                if choices
                else ([constraints.get("min", float(default) + 1)] if numeric else [])
            )
            for changed in [x for x in proposed if str(x) != str(default)][:1]:
                with tempfile.TemporaryDirectory() as tmp, ExitStack() as cleanup:
                    path = Path(tmp) / "instrument.yaml"
                    path.write_text(source)
                    manager = pyvisa.ResourceManager(str(path) + "@sim")
                    cleanup.callback(manager.close)
                    inst = manager.open_resource(resource)
                    cleanup.callback(inst.close)
                    inst.timeout = 120
                    eom = next(
                        iter(device.get("eom", {}).values()), {"q": "\n", "r": "\n"}
                    )
                    inst.read_termination = eom["r"]
                    inst.write_termination = eom["q"]
                    trace = []
                    try:
                        initial = inst.query(getter)
                        record(trace, "scpi.query", {"command": getter}, initial)
                        for v in (changed, default):
                            v = {"int": int, "float": float}.get(
                                constraints.get("type"), str
                            )(v)
                            cmd = prop["setter"]["q"].format(v)
                            inst.write(cmd)
                            record(trace, "scpi.write", {"command": cmd}, None)
                            reply = inst.query(getter)
                            record(trace, "scpi.query", {"command": getter}, reply)
                        if trace[2]["result"] == initial or reply != initial:
                            continue
                        spec = {
                            "definition": source,
                            "resource": resource,
                            "probes": [getter],
                            "readTermination": eom["r"],
                            "writeTermination": eom["q"],
                        }
                        yield trace, {"scpi": spec}, {
                            "scpi": {getter: reply}
                        }, f"Read {name}, set it to {changed}, verify the readback, then restore and verify its original setting on {resource}."
                    except (ValueError, TypeError, pyvisa.errors.VisaIOError, KeyError):
                        continue


def physics(source):
    model = mujoco.MjModel.from_xml_string(source)
    for joint in range(min(model.nu, 5)):
        for polarity in (1, -1):
            d = mujoco.MjData(model)
            mujoco.mj_forward(model, d)

            def observe():
                return {
                    "time": round(d.time, 8),
                    "qpos": d.qpos.round(8).tolist(),
                    "qvel": d.qvel.round(8).tolist(),
                    "sensors": d.sensordata.round(8).tolist(),
                    "contacts": d.ncon,
                }

            trace = []
            record(trace, "mujoco.observe", {}, observe())
            ctrl = [0.0] * model.nu
            for value in (polarity * 0.1, 0.0, -polarity * 0.1, 0.0):
                ctrl[joint] = value
                d.ctrl[:] = ctrl
                mujoco.mj_step(model, d, nstep=5)
                record(
                    trace, "mujoco.step", {"ctrl": list(ctrl), "steps": 5}, observe()
                )
            yield trace, {"mujoco": {"xml": source}}, {
                "mujoco": observe()
            }, f"Observe the initialized model. Pulse actuator {joint} through {[polarity*0.1,0.,-polarity*0.1,0.]} for five steps each. Keep other controls zero, and inspect motion and contact feedback after each action."


def epics(source):
    from tinker_multilang.control_hosts import EpicsHost

    pv = "LOCAL:userCalcGlobalEnable"
    spec = {"definition": source, "probes": [pv], "macros": "P=LOCAL:"}
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as cleanup:
        host = EpicsHost(spec, tmp, cleanup)
        trace = []
        initial = host.call("epics.get", {"pv": pv})
        record(trace, "epics.get", {"pv": pv}, initial)
        for value in (1 - initial[0], initial[0]):
            arg = {"pv": pv, "value": value}
            record(trace, "epics.put", arg, host.call("epics.put", arg))
            reading = host.call("epics.get", {"pv": pv})
            if reading != [value]:
                raise ValueError("native IOC readback mismatch")
            record(trace, "epics.get", {"pv": pv}, reading)
        yield trace, {"epics": spec}, {
            "epics": host.snapshot()
        }, "Read the global calculation-enable PV, toggle it, verify the readback, then restore and verify its original setting."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frozen = index_lineage(frozen_paths(ROOT / "runs"))
    for spec in map(json.loads, args.catalog.read_text().splitlines()):
        repo = args.sources / spec["repo"].split("/")[-1]
        paths = subprocess.check_output(
            ["git", "-C", repo, "ls-tree", "-r", "--name-only", spec["commit"]],
            text=True,
        ).splitlines()
        output = args.out / (spec["split"] + ".jsonl")
        done = (
            {json.loads(s)["id"] for s in output.open()} if output.exists() else set()
        )
        for rel in filter(lambda p: Path(p).match(spec["glob"]), paths):
            try:
                source = subprocess.check_output(
                    ["git", "-C", repo, "show", spec["commit"] + ":" + rel], text=True
                )
                collect = {"scpi": scpi, "mujoco": physics, "epics": epics}[
                    spec["track"]
                ]
                for trace, initial, world, goal in collect(source):
                    uid = (
                        "w52c-"
                        + sha256((spec["commit"] + rel + goal).encode()).hexdigest()[
                            :20
                        ]
                    )
                    if uid in done:
                        continue
                    task = dict(
                        id=uid,
                        worldMode="reactive",
                        language=spec["track"],
                        files={rel: source},
                        initialWorld=initial,
                        expectedFinalWorld={
                            "stdout": "",
                            "stderr": "",
                            "browser": {},
                            **world,
                        },
                        prompt=goal + " Return null at completion.",
                        expectedEffects=trace,
                        expectedReturn=None,
                        declaredTools=sorted(
                            {step["operation"] for step in trace} | {"code.load"}
                        ),
                    )
                    row = dict(
                        id=uid,
                        task=task,
                        language=spec["track"],
                        track=spec["track"],
                        split=spec["split"],
                        metadata={
                            "oss_repo": spec["repo"],
                            "oss_commit": spec["commit"],
                            "oss_license": spec["license"],
                        },
                    )
                    if lineage(row) & frozen:
                        continue
                    row["messages"] = verified_messages(task, rel)
                    with output.open("a") as out:
                        print(json.dumps(row, separators=(",", ":")), file=out)
                    done.add(uid)
            except Exception as exc:
                with (args.out / "errors.jsonl").open("a") as out:
                    print(json.dumps({"file": rel, "error": str(exc)}), file=out)


if __name__ == "__main__":
    main()
