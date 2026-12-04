"""The serial invocation, dependency lookup and timestamp logic for Rake's task workload."""
from pathlib import Path
import time

from task_args import TaskArguments


def unique(items):
    return list(dict.fromkeys(items))


class Task:
    def __init__(self, name, kind):
        self.name = name
        self.kind = kind
        self.scope = name.split(":")[:-1] if kind == "task" else []
        self.dependencies = []
        self.order = []
        self.arg_names = []
        self.actions = []
        self.reenable()

    def enhance(self, spec):
        self.dependencies = unique(self.dependencies + spec.get("deps", []))
        self.order = unique(self.order + [name for name in spec.get("order", []) if name not in self.dependencies])
        if spec.get("args"):
            self.arg_names = spec["args"]
        if "action" in spec:
            self.actions.append(spec["action"])

    def reenable(self):
        self.invoked = False
        self.error = None

    def timestamp(self):
        if self.kind == "task":
            return time.time_ns()
        if self.kind == "create":
            return float("-inf")
        try:
            return Path(self.name).stat().st_mtime_ns
        except FileNotFoundError:
            return float("inf")


class Graph:
    def __init__(self, tasks, action):
        self.tasks = {}
        self.action = action
        for spec in tasks:
            name = spec["name"]
            if name not in self.tasks:
                self.tasks[name] = Task(name, spec.get("type", "task"))
            self.tasks[name].enhance(spec)

    def lookup(self, name, scope=()):
        if name.startswith("rake:"):
            name = name[5:]
            scope = ()
        elif name.startswith("^"):
            prefix = len(name) - len(name.lstrip("^"))
            scope = scope[:-prefix]
            name = name[prefix:]
        for depth in range(len(scope), -1, -1):
            candidate = ":".join([*scope[:depth], name])
            if candidate in self.tasks:
                return self.tasks[candidate]
        if Path(name).exists():
            result = Task(name, "file")
            self.tasks[name] = result
            return result
        raise RuntimeError(f"Don't know how to build task '{name}' (See the list of available tasks with `rake --tasks`)")

    def prerequisites(self, task):
        for name in task.dependencies + task.order:
            found = self.lookup(name, task.scope)
            yield self.lookup(name) if found is task else found

    def all_prerequisites(self, task, seen):
        for prereq in self.prerequisites(task):
            if prereq.name in seen:
                continue
            seen.add(prereq.name)
            yield prereq
            yield from self.all_prerequisites(prereq, seen)

    def needed(self, task):
        if task.kind == "task":
            return True
        if task.kind == "create":
            return not Path(task.name).exists()
        stamp = task.timestamp()
        return stamp == float("inf") or any(
            dep.timestamp() > stamp or (dep.kind == "file" and self.build_all)
            for dep in self.all_prerequisites(task, set())
        ) or self.build_all

    def invoke(self, task, args, chain=()):
        if task.name in chain:
            raise RuntimeError("Circular dependency detected: TOP => " + " => ".join((*chain, task.name)))
        if task.invoked:
            if task.error:
                raise task.error
            return
        task.invoked = True
        try:
            chain = (*chain, task.name)
            for dep in self.prerequisites(task):
                self.invoke(dep, args.scope(dep.arg_names), chain)
            if self.needed(task):
                if self.dryrun:
                    print(f"** Execute (dry run) {task.name}", file=self.trace)
                    return
                for action in task.actions:
                    self.action(task, args, action)
        except RuntimeError as err:
            task.error = err
            raise
