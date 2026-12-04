"""Run the translated Rake JSON workload."""
import json
import os
from pathlib import Path
import subprocess
import sys

from graph import Graph
from task_args import TaskArguments


def execute(request):
    attempts = {}
    events = []

    def action(task, args, spec):
        event = {"task": task.name, "args": args.named, "extras": args.extras}
        events.append(event)
        op = spec.get("op", "record")
        if op == "mkdir":
            Path(task.name).mkdir(parents=True, exist_ok=True)
        elif op == "fail_once":
            attempts[task.name] = attempts.get(task.name, 0) + 1
            if attempts[task.name] == 1:
                raise RuntimeError(spec["message"])
        elif op == "process":
            worker = spec.get("script")
            helper = worker + ".py" if worker else Path(__file__).with_name("worker.py")
            child = subprocess.run(
                [sys.executable, "-BS", helper, task.name, *spec.get("argv", ())],
                env={**os.environ, **spec.get("env", {})}, capture_output=True, check=False,
            )
            event["process"] = {"stdout": child.stdout.decode(), "stderr": child.stderr.decode(), "exit": child.returncode}
            if child.returncode:
                raise RuntimeError(f"Command failed with status {child.returncode}")

    graph = Graph(request["tasks"], action)
    graph.trace = sys.stderr
    results = []
    for step in request["steps"]:
        graph.dryrun = step.get("dryrun", False)
        graph.build_all = step.get("build_all", False)
        for path, epoch in step.get("mtimes", {}).items():
            os.utime(path, (epoch, epoch))
        events = []
        task = graph.lookup(step["task"])
        result = None
        match step.get("op", "invoke"):
            case "invoke":
                try:
                    graph.invoke(task, TaskArguments(task.arg_names, step.get("args", [])))
                except RuntimeError as exc:
                    result = str(exc)
            case "reenable":
                task.reenable()
            case "needed":
                result = graph.needed(task)
        results.append({"events": events, "result": result})
    return results


print(json.dumps(execute(json.load(sys.stdin))))
