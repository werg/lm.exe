"""Per-episode host for recorded pushes, native effects and browser transcripts."""

from __future__ import annotations

from contextlib import ExitStack, suppress
import base64
import copy
import errno
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile

from tinker_py.execution import parse_student_action
from .browser_world import BrowserWorld, expand_dom_trace, semantic_dom_effect
from .causal_dag import (
    build_causal_dag,
    effects_semantically_match,
    grade_causal_effect_trace,
)
from .codebase import serve_code_list, serve_code_search, serve_multilang_code_load
from .effects_v2 import (
    BinaryFsHost,
    DeterministicClockRngHost,
    FaultInjector,
    LoopbackTcpProxy,
    ProcExecHost,
    SqliteDbHost,
)
from .effects_v2_ext import PosixFsExtHost


class ReactiveHost:
    def __init__(self, spec):
        self.resources = ExitStack()
        self.root = Path(self.resources.enter_context(tempfile.TemporaryDirectory()))
        self.spec = spec
        self.children = {}
        self.peer_locks = {}
        self.hooks = list(spec.get("peerMutations", []))
        self.peer_log = []
        self.call_counts = {}
        self.input = bytearray(spec.get("stdin", "").encode())
        self.flushes = list(spec.get("flushes", []))
        self.output = {"stdout": "", "stderr": ""}
        self.events = list(spec.get("events", []))
        self.delivered = set()
        self.browser = BrowserWorld(
            spec.get("browser", {}), spec.get("responses", []), spec.get("dialogs", [])
        )
        self.faults = FaultInjector(spec.get("faultRules"))
        try:
            self.fs = self.resources.enter_context(
                PosixFsExtHost(self.root, initial_files=spec.get("fs"))
            )
            self.binary = BinaryFsHost(
                root_dir=self.root,
                initial_base64_files=spec.get("binaryFs"),
                fault_injector=self.faults,
            )
            self.db = SqliteDbHost(
                spec.get("db"),
                db_path=Path(
                    self.resources.enter_context(tempfile.TemporaryDirectory())
                )
                / "world.sqlite",
            )
            self.resources.callback(self.db.close)
            self.db.fault_injector = self.faults
            self.clock = DeterministicClockRngHost(**spec.get("clock", {}))
            self.proc = ProcExecHost(
                workspace_dir=self.root, fault_injector=self.faults
            )
            self.net = None
            self.controls = {}
            if "scpi" in spec:
                from .control_hosts import ScpiHost

                self.controls["scpi"] = ScpiHost(
                    spec["scpi"], self.root, self.resources
                )
            if "epics" in spec:
                from .control_hosts import EpicsHost

                self.controls["epics"] = EpicsHost(
                    spec["epics"], self.root, self.resources
                )
            if "mujoco" in spec:
                from .control_hosts import MujocoHost

                self.controls["mujoco"] = MujocoHost(spec["mujoco"])
            if "coro" in spec:
                from .coro_host import CoroutineHost

                self.controls["coro"] = CoroutineHost(spec["coro"])
        except BaseException:
            self.close()
            raise

    def close(self):
        for proc in self.children.values():
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                pipe.close()
        self.children.clear()
        self.resources.close()

    def call(self, op, p):
        domain = op.partition(".")[0]
        if domain in self.controls:
            return self.controls[domain].call(op, p)
        if op == "http.request":
            fault = self.faults.check_http(p)
            if fault is not None:
                self.browser.state.setdefault("requests", []).append(p)
                if fault["timeout"]:
                    return "rejected", {"code": fault["code"]}
                return {key: fault[key] for key in ("status", "headers", "body")}
        if op == "event.recv":
            if not self.events:
                raise TimeoutError("no event ready")
            event = self.events.pop(0)
            self.delivered.add(event["eventId"])
            if event["kind"] == "storage_event" and event.get("area") in (
                "local",
                "session",
            ):
                storage = self.browser.state.setdefault(event["area"], {})
                if event["key"] is None:
                    storage.clear()
                elif event["newValue"] is None:
                    storage.pop(event["key"], None)
                else:
                    storage[event["key"]] = event["newValue"]
            if event.get("name") == "popstate" and self.browser.state.get("history"):
                browser = self.browser.state
                direction = event.get("arguments", {}).get("direction", "back")
                browser["historyIndex"] = max(
                    0,
                    min(
                        len(browser["history"]) - 1,
                        browser["historyIndex"] + (1 if direction == "forward" else -1),
                    ),
                )
            if event["kind"] == "timer_tick":
                timers = self.browser.state.get("timers", {})
                timer = timers.get(event.get("timerId"))
                if timer and not timer.get("repeat"):
                    del timers[event["timerId"]]
            return event
        if op == "event.reply":
            self.delivered.remove(p["eventId"])
            return {"ack": True}
        if op == "io.write":
            stream, data = p["stream"], p["data"]
            if stream in self.spec.get("closedStreams", []):
                raise BrokenPipeError(32, "closed downstream")
            self.output[stream] += data
            if self.flushes and self.flushes[0]["afterWrite"] == p:
                self.input.extend(self.flushes.pop(0)["data"].encode())
            return {"bytes": len(data.encode())}
        if op in ("io.read", "io.readLine"):
            size = max(1, min(int(p.get("maxBytes", 65536)), 65536))
            if op == "io.readLine" and b"\n" in self.input:
                size = min(size, self.input.index(b"\n") + 1)
            raw = bytes(self.input[:size])
            try:
                data = raw.decode()
            except UnicodeDecodeError as exc:
                if exc.reason != "unexpected end of data" or exc.start == 0:
                    raise ValueError(
                        "maxBytes cannot represent the next UTF-8 character"
                    ) from exc
                raw = raw[: exc.start]
                data = raw.decode()
            del self.input[: len(raw)]
            return {"data": data, "eof": not data and not self.flushes}
        if op == "proc.spawn":
            if p not in self.spec.get("allowedProcesses", []):
                raise ValueError("unrecognized process specification")
            cwd = (self.root / p.get("cwd", ".")).resolve()
            if not cwd.is_relative_to(self.root):
                raise ValueError("cwd escapes workspace")
            proc = subprocess.Popen(
                p["cmd"],
                cwd=cwd,
                env={"PATH": os.defpath, **p.get("env", {})},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                start_new_session=True,
            )
            pid = len(self.children) + 1
            self.children[pid] = proc
            return {"pid": pid}
        if op in ("proc.write", "proc.read", "proc.wait"):
            proc = self.children[p["pid"]]
            timeout = min(10, max(0, p.get("timeoutMs", 5000) / 1000))
            if op == "proc.wait":
                try:
                    return {"exitCode": proc.wait(timeout)}
                except subprocess.TimeoutExpired as exc:
                    raise TimeoutError(errno.ETIMEDOUT, "child still running") from exc
            if op == "proc.write":
                data = p.get("data", "").encode()
                if (
                    len(data) > 4096
                    or not select.select([], [proc.stdin], [], timeout)[1]
                ):
                    raise TimeoutError("pipe write unavailable")
                n = proc.stdin.write(data)
                if p.get("closeStdin"):
                    proc.stdin.close()
                return {"bytes": n}
            pipe = {"stdout": proc.stdout, "stderr": proc.stderr}[p["stream"]]
            if not select.select([pipe], [], [], timeout)[0]:
                raise TimeoutError("pipe read timed out")
            raw = os.read(pipe.fileno(), min(65536, max(1, p.get("maxBytes", 65536))))
            return {"data": raw.decode(), "eof": not raw}
        if op == "proc.exec" and p not in self.spec.get("allowedProcesses", []):
            raise ValueError("unrecognized process specification")
        if op.startswith("net.") and op != "net.sendBeacon":
            if self.net is None:
                self.net = LoopbackTcpProxy(
                    **self.spec.get("tcp", {}), fault_injector=self.faults
                )
                self.net.start()
                self.resources.callback(self.net.stop)
            if op == "net.connect" and (p.get("host") or p.get("port")):
                raise ValueError("use the episode loopback endpoint")
            status, value = self.net.execute(op, [p])
            if op == "net.connect" and status == "fulfilled":
                value = {"connId": value["connId"]}
            return status, value
        for ops, host in (
            (("db.exec", "db.query"), self.db),
            (("proc.exec",), self.proc),
            (("time.sleep", "time.now", "rand.bytes"), self.clock),
            (("fs.readBytes", "fs.writeBytes"), self.binary),
        ):
            if op in ops:
                return host.execute(op, [p])
        if op == "fs.lock" and self.peer_locks and not p.get("nonBlocking", True):
            # A turn cannot unblock its own deterministic peer before it completes.
            p = {**p, "nonBlocking": True}
        if op in ("fs.exists", "fs.isFile", "fs.isDir"):
            st = self.fs.call("fs.stat", p)
            if isinstance(st, tuple):
                status_s, val_s = st
                if status_s != "fulfilled" or not isinstance(val_s, dict):
                    return False
                st = val_s
            if op == "fs.exists":
                return bool(st.get("exists", False))
            if op == "fs.isFile":
                return bool(st.get("isFile", False))
            return bool(st.get("isDir", False))
        if op in ("fs.writeText", "fs.appendText") and isinstance(p, dict) and "content" not in p:
            if "data" in p:
                p = {**p, "content": str(p["data"])}
            elif "text" in p:
                p = {**p, "content": str(p["text"])}
        if op.startswith("fs."):
            return self.fs.call(op, p)
        return self.browser.call(op, p)

    def _release_peer_lock(self, name):
        proc = self.peer_locks.pop(name, None)
        if proc is None:
            return
        proc.stdin.close()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        finally:
            proc.stdout.close()

    def _acquire_peer_lock(self, mutation):
        db_lock = mutation["operation"] == "db.lock"
        name = mutation["lockId"]
        if name in self.peer_locks:
            raise ValueError("duplicate peer lock")
        path = (
            self.db._db_target
            if db_lock
            else self.fs._resolve_followed(mutation["path"])
        )
        acquire = (
            "import sqlite3; c=sqlite3.connect(sys.argv[1],timeout=0); c.execute('BEGIN IMMEDIATE')"
            if db_lock
            else "import fcntl; f=open(sys.argv[1],'a+b'); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)"
        )
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys;"
                + acquire
                + ";print('ready',flush=True);sys.stdin.buffer.read()",
                str(path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.peer_locks[name] = proc
        self.resources.callback(self._release_peer_lock, name)
        if (
            not select.select([proc.stdout], [], [], 3)[0]
            or proc.stdout.readline() != b"ready\n"
        ):
            self._release_peer_lock(name)
            raise ValueError("peer failed to acquire lock")

    def advance_peer(self, operation=None, turn=None):
        if operation:
            self.call_counts[operation] = self.call_counts.get(operation, 0) + 1
        for hook in list(self.hooks):
            on_call = (
                operation is not None
                and hook.get("afterCall") == operation
                and self.call_counts[operation] == hook.get("occurrence", 1)
            )
            if not (on_call or (turn is not None and turn == hook.get("afterTurn"))):
                continue
            mutation = hook["mutation"]
            op = mutation["operation"]
            if op == "fs.writeText":
                target = self.fs._resolve_followed(mutation["path"])
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import pathlib,sys;pathlib.Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())",
                        target,
                    ],
                    input=mutation["data"].encode(),
                    check=True,
                    timeout=5,
                )
            elif op == "fs.rename":
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import os,sys;os.replace(sys.argv[1],sys.argv[2])",
                        self.fs._resolve_lexical(mutation["src"]),
                        self.fs._resolve_lexical(mutation["dst"]),
                    ],
                    check=True,
                    timeout=5,
                )
            elif op in ("fs.lock", "db.lock"):
                self._acquire_peer_lock(mutation)
            elif op in ("fs.unlock", "db.unlock"):
                self._release_peer_lock(mutation["lockId"])
            elif op == "db.exec":
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import sqlite3,sys; c=sqlite3.connect(sys.argv[1],timeout=0);"
                        "c.executescript(sys.stdin.read());c.close()",
                        self.db._db_target,
                    ],
                    input=mutation["sql"],
                    text=True,
                    check=True,
                    timeout=5,
                )
            elif op == "event.push":
                self.events.append(mutation["event"])
            else:
                raise ValueError("unknown peer mutation")
            self.peer_log.append(hook)
            self.hooks.remove(hook)

    def snapshot(self):
        result = {"browser": self.browser.state, **self.output}
        if "fs" in self.spec or "binaryFs" in self.spec:
            result["fs"] = {}
            for path in sorted(self.root.rglob("*")):
                if path.is_file() and not path.is_symlink():
                    result["fs"][path.relative_to(self.root).as_posix()] = (
                        base64.b64encode(path.read_bytes()).decode()
                    )
        if self.spec.get("posixFs"):
            result["posixFs"] = self.fs.snapshot()
        if self.spec.get("peerMutations"):
            result["peerMutations"] = self.peer_log
        if "db" in self.spec:
            result["db"] = self.db.snapshot()
        result.update({k: host.snapshot() for k, host in self.controls.items()})
        return result


def world_matches(actual, expected):
    """Network logs retain causal constraints while admitting equivalent independent requests."""
    worlds = []
    requests = []
    for world in (actual, expected):
        browser = dict(world.get("browser", {}))
        reqs = browser.pop("requests", [])
        requests.append([{"operation": "http.request", "arguments": [r]} for r in reqs])
        worlds.append({**world, "browser": browser})
    if worlds[0]["browser"].get("dom") != worlds[1]["browser"].get("dom"):
        from .browser_world import _dom_tree_has_focused, normalized_dom

        dom0 = worlds[0]["browser"].get("dom")
        dom1 = worlds[1]["browser"].get("dom")
        optional_dom_meta = {"url", "viewport", "aria"}
        if isinstance(dom0, dict) and isinstance(dom1, dict):
            dom0_cmp = {k: v for k, v in dom0.items() if (k in dom1 or k not in optional_dom_meta)}
            dom1_cmp = {k: v for k, v in dom1.items() if (k in dom0 or k not in optional_dom_meta)}
            drop_focus = not _dom_tree_has_focused(dom0_cmp.get("body"))
            worlds[0]["browser"]["dom"] = normalized_dom(dom0_cmp, drop_focus=drop_focus)
            worlds[1]["browser"]["dom"] = normalized_dom(dom1_cmp, drop_focus=drop_focus)
        else:
            for world in worlds:
                if "dom" in world["browser"]:
                    world["browser"]["dom"] = normalized_dom(world["browser"]["dom"])
    for world in worlds:
        fs_map = world.get("fs")
        if isinstance(fs_map, dict):
            norm_fs = dict(fs_map)
            for fpath, fval in fs_map.items():
                if isinstance(fpath, str) and fpath.lower().endswith(".json") and isinstance(fval, str):
                    s = fval.strip()
                    if s and s[0] in "{[":
                        try:
                            norm_fs[fpath] = json.loads(s)
                            continue
                        except Exception:
                            pass
                    if s:
                        try:
                            decoded = base64.b64decode(s, validate=True).decode("utf-8").strip()
                            if decoded and decoded[0] in "{[":
                                norm_fs[fpath] = json.loads(decoded)
                        except Exception:
                            pass
            world["fs"] = norm_fs
    return grade_causal_effect_trace(*requests)[
        "passed"
    ] and effects_semantically_match(
        {"op": "world", "args": [worlds[0]]}, {"op": "world", "args": [worlds[1]]}
    )


class ReactiveSession:
    """Expose the next admissible recorded input only after its causal predecessors."""

    def __init__(self, task):
        self.task = task
        self.gold = expand_dom_trace(task["expectedEffects"])
        self.preds, _ = build_causal_dag(self.gold)
        self.used = set()
        self.trace = []
        self.tokens = 0
        self.turns = 0
        self.handover_count = 0
        self.recoverable_errors = 0
        self.max_recoverable_errors = 2
        self.done = self.success = False
        self.reason = "incomplete"
        from .execution import _tool_declaration

        operations = sorted(
            set(task["declaredTools"])
            | ({"code.list", "code.search"} if len(task["files"]) > 1 else set())
        )
        self.messages = [
            {
                "role": "system",
                "content": (
                    "You ARE the direct execution engine/compiler/runtime for the supplied program (there is NO shell or external runner). "
                    "Inspect source with code.load, directly compute exact outputs, wire bytes, interactive prompts, or semantic DOM states, "
                    "and issue host calls in strict causal order using each tool's declared schema "
                    "(e.g., flush interactive prompts with io.write before reading replies with io.readLine; "
                    "poll browser events with event.recv and commit updated DOM states with dom.commit). "
                    'Finish with a final JSON completion object: {"type": "complete", "kind": "return", "value": <semantic return value>}.'
                ),
            },
            {
                "role": "tool_declare",
                "content": json.dumps(
                    [_tool_declaration(op, task["language"]) for op in operations]
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "goal": task["prompt"],
                        "files": sorted(task["files"]),
                        "initialWorld": task.get("visibleWorld", {}),
                        "operations": operations,
                    }
                ),
            },
        ]
        self.host = ReactiveHost(task["initialWorld"])

    def close(self):
        self.host.close()

    def grade(self, total=None):
        if total is not None:
            self.tokens = total
        return {
            "success": self.success,
            "reason": self.reason,
            "reward": float(self.success),
            "generatedTokens": self.tokens,
            "externalCalls": len(self.trace),
            "peerMutationCount": len(self.host.peer_log),
            "expectedExternalCalls": len(self.gold),
            "matchedExternalCalls": len(self.used),
            "handoverCount": self.handover_count,
        }

    @staticmethod
    def _normalize_host_arg(op: str, args: list) -> dict:
        if op == "mujoco.observe":
            if not args:
                return {}
            if isinstance(args[0], dict):
                return dict(args[0])
            return {}
        if op == "io.readLine":
            if not args:
                return {"maxBytes": 65536}
            if isinstance(args[0], dict):
                d = dict(args[0])
                d.setdefault("maxBytes", 65536)
                return d
            if isinstance(args[0], int) and not isinstance(args[0], bool):
                return {"maxBytes": int(args[0])}
            return {"maxBytes": 65536}
        if op in ("scpi.query", "scpi.write"):
            if len(args) == 1 and isinstance(args[0], dict):
                return dict(args[0])
            if len(args) == 1 and isinstance(args[0], str):
                return {"command": args[0].strip()}
            if len(args) == 2 and isinstance(args[0], str) and isinstance(args[1], str):
                return {"command": args[1].strip()}
        if op in ("fs.readText", "fs.readBytes", "fs.exists", "fs.isFile", "fs.isDir", "fs.stat", "fs.readdir", "fs.unlink", "fs.mkdir"):
            if len(args) == 1 and isinstance(args[0], str):
                return {"path": args[0]}
        if op in ("fs.writeText", "fs.appendText"):
            if len(args) == 2 and isinstance(args[0], str):
                return {"path": args[0], "content": str(args[1])}
            if len(args) == 1 and isinstance(args[0], dict):
                d = dict(args[0])
                if "content" not in d:
                    if "data" in d:
                        d["content"] = str(d["data"])
                    elif "text" in d:
                        d["content"] = str(d["text"])
                return d
        return args[0] if (args and isinstance(args[0], dict)) else (args[0] if args else {})

    def step(self, raw, total=None):
        from .execution import _observation

        messages = []
        compacted = False
        compacted_messages = None
        if not self.done:
            try:
                self.turns += 1
                if self.turns > self.task.get("maxTurns", 256):
                    raise ValueError("turn limit")
                action = parse_student_action(raw)
                if action["type"] == "complete":
                    self.done = True
                    self.success = (
                        grade_causal_effect_trace(self.trace, self.gold)["passed"]
                        and action["kind"] == "return"
                        and effects_semantically_match(
                            {"op": "return", "args": [action["value"]]},
                            {"op": "return", "args": [self.task["expectedReturn"]]},
                        )
                        and world_matches(
                            self.host.snapshot(), self.task["expectedFinalWorld"]
                        )
                    )
                    self.reason = (
                        "verified-complete-execution"
                        if self.success
                        else "outcome-mismatch"
                    )
                else:
                    for call in (
                        action["calls"] if action["type"] == "calls" else [action]
                    ):
                        op, args = call["operation"], call["arguments"]
                        if op == "context.handover":
                            payload = args[0] if (len(args) == 1 and isinstance(args[0], dict)) else {}
                            state_text = str(payload.get("state") or "").strip()
                            if not state_text or len(state_text) > 65536:
                                raise ValueError("context.handover requires a non-empty bounded state string")
                            raw_load = payload.get("load")
                            if raw_load is None:
                                raw_load = []
                            if not isinstance(raw_load, list):
                                raise ValueError("context.handover load must be a list")
                            drop_prev = payload.get("drop_previous_code")
                            if drop_prev is None:
                                drop_prev = payload.get("dropPreviousCode", True)
                            if not isinstance(drop_prev, bool):
                                raise ValueError("context.handover drop_previous_code must be a boolean")
                            load_results = []
                            if raw_load:
                                norm_directives = [
                                    {**item, "path": str(item.get("path", "")).removeprefix("src://")}
                                    for item in raw_load
                                    if isinstance(item, dict) and item.get("path")
                                ]
                                if norm_directives:
                                    load_results = serve_multilang_code_load(
                                        self.task["files"],
                                        norm_directives,
                                        language=self.task["language"],
                                    )
                            self.handover_count += 1
                            sys_msg = copy.deepcopy(self.messages[0])
                            td_msg = copy.deepcopy(self.messages[1])
                            base_user = copy.deepcopy(self.messages[2])
                            handover_block = {
                                "handoverCount": self.handover_count,
                                "state": state_text,
                                "completedExternalCalls": len(self.trace),
                                "loaded": load_results,
                            }
                            merged_user = {
                                "role": "user",
                                "content": (
                                    f"{base_user['content']}\n\n"
                                    f"[Context Handover #{self.handover_count}]\n"
                                    f"{json.dumps(handover_block, ensure_ascii=False)}"
                                ),
                            }
                            compacted = True
                            compacted_messages = [sys_msg, td_msg, merged_user]
                            status, value = "fulfilled", {
                                "compacted": True,
                                "handoverCount": self.handover_count,
                                "drop_previous_code": drop_prev,
                                "loaded": load_results,
                            }
                        elif (
                            op in ("code.list", "code.search")
                            and len(self.task["files"]) >= 1
                        ):
                            handler = (
                                serve_code_list
                                if op == "code.list"
                                else serve_code_search
                            )
                            status, value = "fulfilled", handler(
                                self.task["files"], args
                            )
                        elif op == "code.load":
                            raw_items = []
                            for item in args:
                                if isinstance(item, dict) and isinstance(item.get("requests"), list):
                                    raw_items.extend(item["requests"])
                                else:
                                    raw_items.append(item)
                            directives = [
                                (
                                    {**item, "path": str(item.get("path") or item.get("file") or "").removeprefix("src://")}
                                    if isinstance(item, dict)
                                    else {"path": str(item).removeprefix("src://")}
                                )
                                for item in raw_items
                            ]
                            status, value = "fulfilled", serve_multilang_code_load(
                                self.task["files"],
                                directives,
                                language=self.task["language"],
                            )
                        else:
                            effect = semantic_dom_effect(
                                {"operation": op, "arguments": args},
                                self.host.browser.state.get("dom"),
                            )
                            matched_idx = next(
                                (
                                    i
                                    for i, gold in enumerate(self.gold)
                                    if i not in self.used
                                    and self.preds[i] <= self.used
                                    and effects_semantically_match(
                                        effect,
                                        {
                                            "operation": gold["operation"],
                                            "arguments": gold["arguments"],
                                        },
                                    )
                                ),
                                None,
                            )
                            if matched_idx is None:
                                # 1. Redirect fs.readText on workspace source files (`src://...` or in task["files"])
                                #    when no remaining gold effect expects an fs.readText on that path.
                                if op == "fs.readText":
                                    raw_p = (
                                        str(args[0].get("path") or "")
                                        if len(args) == 1 and isinstance(args[0], dict)
                                        else (str(args[0]) if len(args) == 1 and isinstance(args[0], str) else "")
                                    )
                                    norm_ws_p = raw_p.removeprefix("src://").lstrip("./")
                                    if norm_ws_p in self.task["files"]:
                                        status, value = "fulfilled", serve_multilang_code_load(
                                            self.task["files"],
                                            [{"path": norm_ws_p}],
                                            language=self.task["language"],
                                        )
                                        messages.append(
                                            _observation(op, status, value, call.get("toolCallId"))
                                        )
                                        continue
                                # 2. Allow read-only exploratory FS metadata probes (never mutates world)
                                #    provided no pending gold step expects the exact same op on the same path.
                                if op in ("fs.exists", "fs.isFile", "fs.isDir", "fs.stat", "fs.readdir"):
                                    pending_same = any(
                                        i not in self.used
                                        and self.gold[i]["operation"] == op
                                        and effects_semantically_match(
                                            effect,
                                            {
                                                "operation": self.gold[i]["operation"],
                                                "arguments": self.gold[i]["arguments"],
                                            },
                                        )
                                        for i in range(len(self.gold))
                                    )
                                    if not pending_same:
                                        try:
                                            host_arg = self._normalize_host_arg(op, args)
                                            response = self.host.call(op, host_arg)
                                            status, value = (
                                                response
                                                if isinstance(response, tuple)
                                                else ("fulfilled", response)
                                            )
                                        except OSError as exc:
                                            status, value = "rejected", {
                                                "code": errno.errorcode.get(exc.errno, "EIO")
                                            }
                                        messages.append(
                                            _observation(op, status, value, call.get("toolCallId"))
                                        )
                                        continue
                                # 3. Multi-statement SQLite `db.exec` script (e.g. `BEGIN; CREATE INDEX ...; COMMIT;`):
                                #    split cleanly and match each statement sequentially against ready gold `db.exec` steps.
                                if op == "db.exec":
                                    raw_sql = (
                                        str(args[0].get("sql") or "")
                                        if len(args) == 1 and isinstance(args[0], dict)
                                        else (str(args[0]) if len(args) >= 1 and isinstance(args[0], str) else "")
                                    )
                                    has_params = (
                                        bool(args[0].get("params"))
                                        if len(args) == 1 and isinstance(args[0], dict)
                                        else (len(args) > 1 and bool(args[1]))
                                    )
                                    if raw_sql and not has_params and ";" in raw_sql:
                                        stmts: list[str] = []
                                        buf: list[str] = []
                                        in_sq = in_dq = False
                                        i_ch = 0
                                        n_ch = len(raw_sql)
                                        while i_ch < n_ch:
                                            ch = raw_sql[i_ch]
                                            nxt = raw_sql[i_ch + 1] if i_ch + 1 < n_ch else ""
                                            if not in_sq and not in_dq and ch == "-" and nxt == "-":
                                                nl = raw_sql.find("\n", i_ch)
                                                i_ch = n_ch if nl < 0 else nl + 1
                                                continue
                                            if not in_sq and not in_dq and ch == "/" and nxt == "*":
                                                end_c = raw_sql.find("*/", i_ch + 2)
                                                i_ch = n_ch if end_c < 0 else end_c + 2
                                                continue
                                            if ch == "'" and not in_dq:
                                                in_sq = not in_sq
                                                buf.append(ch)
                                            elif ch == '"' and not in_sq:
                                                in_dq = not in_dq
                                                buf.append(ch)
                                            elif ch == ";" and not in_sq and not in_dq:
                                                stmt = "".join(buf).strip()
                                                if stmt:
                                                    stmts.append(stmt)
                                                buf = []
                                            else:
                                                buf.append(ch)
                                            i_ch += 1
                                        tail_stmt = "".join(buf).strip()
                                        if tail_stmt:
                                            stmts.append(tail_stmt)
                                        if len(stmts) >= 2:
                                            sim_used = set(self.used)
                                            matched_indices: list[tuple[int, dict]] = []
                                            all_matched = True
                                            for st in stmts:
                                                sub_eff = {"operation": "db.exec", "arguments": [{"sql": st}]}
                                                sub_idx = next(
                                                    (
                                                        gi
                                                        for gi, gold in enumerate(self.gold)
                                                        if gi not in sim_used
                                                        and self.preds[gi] <= sim_used
                                                        and effects_semantically_match(
                                                            sub_eff,
                                                            {
                                                                "operation": gold["operation"],
                                                                "arguments": gold["arguments"],
                                                            },
                                                        )
                                                    ),
                                                    None,
                                                )
                                                if sub_idx is None:
                                                    all_matched = False
                                                    break
                                                sim_used.add(sub_idx)
                                                matched_indices.append((sub_idx, sub_eff))
                                            if all_matched:
                                                last_status, last_value = "fulfilled", {"ok": True}
                                                for sub_idx, sub_eff in matched_indices:
                                                    sub_resp = self.host.call("db.exec", sub_eff["arguments"][0])
                                                    last_status, last_value = (
                                                        sub_resp
                                                        if isinstance(sub_resp, tuple)
                                                        else ("fulfilled", sub_resp)
                                                    )
                                                    sub_eff.update(status=last_status, result=last_value)
                                                    self.trace.append(sub_eff)
                                                    self.used.add(sub_idx)
                                                    self.host.advance_peer(operation="db.exec")
                                                messages.append(
                                                    _observation(op, last_status, last_value, call.get("toolCallId"))
                                                )
                                                continue
                                raise StopIteration(f"unmatched effect: {op}")
                            index = matched_idx
                            try:
                                host_arg = self._normalize_host_arg(op, args)
                                response = self.host.call(op, host_arg)
                                status, value = (
                                    response
                                    if isinstance(response, tuple)
                                    else ("fulfilled", response)
                                )
                            except OSError as exc:
                                status, value = "rejected", {
                                    "code": errno.errorcode.get(exc.errno, "EIO")
                                }
                            is_arg_error = (
                                status == "rejected"
                                and isinstance(value, dict)
                                and value.get("error") in ("TypeError", "KeyError", "ValueError")
                            )
                            if not is_arg_error:
                                effect.update(status=status, result=value)
                                self.trace.append(effect)
                                self.used.add(index)
                                self.host.advance_peer(operation=op)
                        messages.append(
                            _observation(op, status, value, call.get("toolCallId"))
                        )
                    self.host.advance_peer(turn=self.turns)
            except (StopIteration, ValueError, TypeError, KeyError, IndexError):
                self.done, self.reason = True, "invalid-action-or-causal-order"
        out = {"messages": messages, "done": self.done, "grade": self.grade(total)}
        if compacted and compacted_messages is not None:
            out["compacted"] = True
            out["compactedMessages"] = compacted_messages
            out["handoverCount"] = self.handover_count
        return out


def verified_messages(task, entry, *, teaching_sources=None):
    """Replay the teacher through precisely the same session API as a rollout."""
    trace = task["expectedEffects"]
    session = ReactiveSession(task)
    messages = list(session.messages)
    try:
        # Source is visible in the teacher trajectory through the same bounded loader used at rollout.
        source_paths = [entry]
        if teaching_sources is not None:
            extra = dict.fromkeys(teaching_sources)
            if set(extra) - task["files"].keys():
                raise ValueError("teaching source is missing from the recorded workspace")
            source_paths.extend(path for path in extra if path != entry)
        elif "browser" in task["initialWorld"]:
            source_paths.extend(
                path
                for path in sorted(task["files"])
                if path != entry and path.endswith((".js", ".mjs", ".ts"))
            )
        calls = [
            {"operation": "code.load", "arguments": [{"path": "src://" + path}]}
            for path in source_paths
        ]
        calls.extend(trace)
        for i, step in enumerate(calls):
            call = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": step["operation"],
                            "arguments": json.dumps({"arguments": step["arguments"]}),
                        },
                    }
                ],
            }
            out = session.step(call)
            if out["done"]:
                raise ValueError(f"gold replay failed at {i}")
            messages.extend([call, *out["messages"]])
        complete = {
            "role": "assistant",
            "content": json.dumps(
                {"type": "complete", "kind": "return", "value": task["expectedReturn"]}
            ),
        }
        if not session.step(complete)["grade"]["success"]:
            raise ValueError("gold trace, completion or final world mismatch")
        messages.append(complete)
    finally:
        session.close()
    return messages
