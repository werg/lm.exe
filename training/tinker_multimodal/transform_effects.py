"""Causally observed HTTP and SQLite transformations in the CLI sandbox."""
from __future__ import annotations

import base64
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import socket
import socketserver
import sqlite3
import threading
import tempfile
import time
from urllib.parse import urlsplit

from tinker_multilang.capture_v2 import _FaultAwareHttpProxy, _snapshot_sqlite_file_nondestructive
from tinker_multilang.causal_dag import _normalize_sql_for_match, grade_causal_effect_trace
from tinker_multilang.effects_v2 import DbHostError, SqliteDbHost, _split_top_level_sql

from . import repo_snapshot
from .repo_artifact import checkout
from .semantic_json import observation as json_observation
from .transform_cli import VerificationError, build_native, invoke

PORT = 17483
ORIGIN = f"http://127.0.0.1:{PORT}"
JOURNAL_LIMIT = 128

# This trusted launcher exposes the observer only through a private loopback
# address. The guest cannot write the observer's event journal or database.
RELAY = """
import os, socket, subprocess, sys, time
server = subprocess.Popen(
    ['/usr/bin/socat', '-T', '3', 'TCP4-LISTEN:17483,bind=127.0.0.1,reuseaddr,fork,max-children=8',
     'UNIX-CONNECT:/observer.sock'],
    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
for _ in range(100):
    if server.poll() is not None:
        raise SystemExit('observer relay failed')
    try:
        socket.create_connection(('127.0.0.1', 17483), timeout=0.1).close()
        break
    except OSError:
        time.sleep(0.01)
else:
    raise SystemExit('observer relay unavailable')
os.execv(sys.argv[1], sys.argv[1:])
""".strip()


def compact(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _environment_mounts():
    mounts = ["--ro-bind", "/usr", "/usr", "--dev", "/dev", "--tmpfs", "/tmp"]
    for part in ("bin", "lib", "lib64"):
        path = Path("/") / part
        if path.is_symlink():
            mounts += ["--symlink", os.readlink(path), str(path)]
        elif path.exists():
            mounts += ["--ro-bind", str(path), str(path)]
    return mounts


class _ObserverRelay(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 8

    def __init__(self, path, proxy):
        self.target = (proxy.host, proxy.port)
        self.slots = threading.BoundedSemaphore(8)
        super().__init__(str(path), _RelayConnection)

    def verify_request(self, request, client_address):
        return self.slots.acquire(blocking=False)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class _RelayConnection(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            with socket.create_connection(self.server.target, timeout=3) as remote, selectors.DefaultSelector() as streams:
                self.request.settimeout(3)
                streams.register(self.request, selectors.EVENT_READ, remote)
                streams.register(remote, selectors.EVENT_READ, self.request)
                remaining = 2 * 1024 * 1024
                deadline = time.monotonic() + 10
                while streams.get_map() and remaining > 0:
                    timeout = min(3, deadline - time.monotonic())
                    if timeout <= 0 or not (ready := streams.select(timeout)):
                        break
                    for key, _ in ready:
                        data = key.fileobj.recv(min(65536, remaining))
                        if data:
                            key.data.sendall(data)
                            remaining -= len(data)
                        else:
                            streams.unregister(key.fileobj)
                            key.data.shutdown(socket.SHUT_WR)
        except OSError:
            return


@contextmanager
def _observer_mount(proxy, path):
    with _ObserverRelay(path, proxy) as relay:
        path.chmod(0o600)
        thread = threading.Thread(target=relay.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            yield ["--ro-bind", str(path), "/observer.sock"]
        finally:
            relay.shutdown()
            thread.join(timeout=2)


class HttpObserver:
    def __init__(self, initial):
        self.items = dict(initial)
        self.writes = {path: 0 for path in initial}
        self.effect_count = 0

    def request(self, request):
        self.effect_count += 1
        if self.effect_count > JOURNAL_LIMIT:
            raise VerificationError("HTTP effect limit")
        path = urlsplit(request["url"]).path
        method = request["method"]
        if path not in self.items:
            return {"status": 404, "body": {"error": "unknown resource"}}
        if method == "PUT":
            json_observation(request["body"].encode())
            self.items[path] = json.loads(request["body"])
            self.writes[path] += 1
        elif method != "GET":
            return {"status": 405, "body": {"error": "invalid method"}}
        return {"body": {"value": self.items[path], "writes": self.writes[path]}}

    def effects(self, calls):
        effects = []
        for record in calls:
            name = urlsplit(record["arguments"][0]["url"]).path
            access = "reads" if record["arguments"][0]["method"] == "GET" else "writes"
            effects.append({**{k: v for k, v in record.items() if k != "ts"},
                            "observedResources": {access: [f"http:{name}"]}})
        return effects

    def state(self):
        return {"items": self.items, "writes": self.writes}


def _db_statement(sql):
    parts = _split_top_level_sql(sql)
    return len(parts) == 1 and parts[0].strip().rstrip(";")


class SQLiteObserver:
    def __init__(self, path, permit):
        self.db = SqliteDbHost(db_path=path, foreign_keys=False)
        self.permitted = {self.key(sql) for sql in permit}
        self.effects = []
        self.db._conn.set_progress_handler(lambda: 1, 200_000)

    @staticmethod
    def key(sql):
        if not isinstance(sql, str) or not sql or len(sql) > 4000:
            return None
        sql = _db_statement(sql)
        return _normalize_sql_for_match(sql) if sql else None

    def request(self, request):
        if len(self.effects) >= JOURNAL_LIMIT:
            raise VerificationError("SQLite effect limit")
        json_observation(request["body"].encode())
        proposal = json.loads(request["body"])
        sql = proposal.get("sql")
        params = proposal.get("params", [])
        normalized = self.key(sql)
        allowed = normalized and normalized in self.permitted
        op = "db.query" if normalized and normalized.upper().startswith("SELECT ") else "db.exec"
        compact(params)  # Reject non-JSON values before execution.
        record = {"operation": op, "arguments": [{"sql": sql, "params": params}]}
        table = re.search(r'(?i)\b(?:INTO|FROM|UPDATE)\s+"?([a-z_][a-z_0-9]*)', sql or "")
        if table and op == "db.query":
            record["observedResources"] = {"reads": [f"sqlite:{table[1].lower()}"]}
        elif table and op == "db.exec":
            record["observedResources"] = {"writes": [f"sqlite:{table[1].lower()}"]}
        try:
            if not allowed or not isinstance(params, list) or len(params) > 8:
                raise ValueError("statement outside the activity contract")
            if op == "db.query":
                out = self.db.query(sql, params)
            else:
                out = {"changes": self.db.exec(sql, params)["changes"]}
            record["result"] = out
            return {"body": {"ok": True, **out}}
        except (ValueError, sqlite3.Error, DbHostError) as error:
            record.update(status="rejected", result={"code": type(error).__name__})
            return {"status": 400, "body": {"ok": False}}
        finally:
            self.effects.append(record)

    def state(self):
        # A separate connection sees only committed rows, even if a candidate
        # exits with a transaction open on its session.
        return {"db": self._committed_snapshot(),
                "open_transaction": self.db.in_transaction}

    def _committed_snapshot(self):
        with SqliteDbHost(db_path=self.db._db_target, foreign_keys=False) as reader:
            return reader.snapshot()

    def close(self):
        self.db.close()


def observe(case, program, *, runtime=None):
    """Run a fresh isolated program and read observer-owned effects and final state."""
    with tempfile.TemporaryDirectory(prefix="lm-transform-effects-") as directory:
        root = Path(directory)
        world = root / "world"
        world.mkdir()
        mounts = _environment_mounts() + ["--bind", str(world), "/world"]
        if runtime is None:
            executable = root / "program"
            executable.write_bytes(program)
            executable.chmod(0o555)
            mounts += ["--ro-bind", str(executable), "/program"]
            command = ["/program", case["effect_family"]]
        else:
            mounts += ["--ro-bind", str(program), "/source"]
            command = runtime

        family = case["effect_family"]
        if family == "http":
            observer = HttpObserver(case["initial"])
            # capture_v2 deep-copies route specs. A function retains the one
            # observer-owned connection and its committed state.
            routes = {("*", path): lambda request: observer.request(request) for path in case["initial"]}
        elif family == "sqlite":
            observer = SQLiteObserver(root / "storage.db", case["statements"])
            routes = {("POST", "/sqlite"): lambda request: observer.request(request)}
        else:
            raise VerificationError("unknown effect family")

        try:
            with _FaultAwareHttpProxy(routes, canonical_origin=ORIGIN) as proxy, _observer_mount(proxy, root / "http.sock") as relay:
                status, stdout, stderr, elapsed = invoke(
                    [*mounts, *relay], ["/usr/bin/python3", "-I", "-c", RELAY, *command],
                    cwd="/world", stdin=compact(case["input"]).encode(),
                    env={"EFFECT_URL": ORIGIN, "PYTHONDONTWRITEBYTECODE": "1"}, seconds=10,
                )
                if proxy.error:
                    raise VerificationError("observer rejected the transport")
                effects = observer.effects(proxy.recorded_calls) if family == "http" else observer.effects
                state = observer.state()
                if len(proxy.recorded_calls) > JOURNAL_LIMIT:
                    raise VerificationError("effect limit exceeded")
                if family == "sqlite" and len(proxy.recorded_calls) != len(effects):
                    raise VerificationError("unexpected SQLite transport request")
        finally:
            if family == "sqlite":
                observer.close()
        return {"exit": status, "stdout": base64.b64encode(stdout).decode(),
                "stderr": base64.b64encode(stderr).decode(), "effects": effects, "state": state,
                "workspace": repo_snapshot.snapshot(world)}, elapsed


def observe_sqlite_source(case, source, runtime, *, traced=True):
    """Observe the trusted upstream consumer and independently open its native database after exit."""
    with tempfile.TemporaryDirectory(prefix="lm-transform-sqlite-source-") as directory:
        world = Path(directory)
        mounts = _environment_mounts() + ["--bind", directory, "/world", "--ro-bind", str(source), "/source"]
        command = runtime if traced else [*runtime, "plain"]
        status, stdout, stderr, _ = invoke(mounts, command, cwd="/world", stdin=compact(case["input"]).encode(),
                                           env={"PYTHONDONTWRITEBYTECODE": "1"}, seconds=10)
        if status:
            raise VerificationError("SQLite source failed: " + stderr.decode(errors="replace")[-2000:])
        event = json.loads(stdout)
        state = _snapshot_sqlite_file_nondestructive(world / "storage.db")
        for name in ("storage.db", "storage.db-wal", "storage.db-shm", "storage.db-journal"):
            (world / name).unlink(missing_ok=True)
        return {"exit": status, "stdout": base64.b64encode(compact(event["answers"]).encode()).decode(),
                "stderr": base64.b64encode(stderr).decode(), "effects": event["effects"],
                "state": {"db": state, "open_transaction": False}, "workspace": repo_snapshot.snapshot(world)}


def compare(actual, expected):
    trace = grade_causal_effect_trace(actual["effects"], expected["effects"], observe_resources=True)
    differences = [key for key in ("exit", "stderr", "workspace") if actual[key] != expected[key]]
    if json_observation(compact(actual["state"]).encode()) != json_observation(compact(expected["state"]).encode()):
        differences.append("state")
    try:
        same_stdout = json_observation(base64.b64decode(actual["stdout"])) == json_observation(base64.b64decode(expected["stdout"]))
    except (ValueError, RecursionError):
        same_stdout = False
    if not same_stdout:
        differences.append("stdout")
    if not trace["passed"]:
        differences.append("effects")
    return differences, trace


def build_artifact(store, handle, cache=None):
    key = handle["artifact_id"]
    if cache is not None and key in cache:
        return cache[key]
    with checkout(store, key) as (target, root):
        if target["run_interface"]["kind"] != "cli":
            raise VerificationError("effectful transformation requires a CLI")
        executable = build_native(root, target)
    if cache is not None:
        cache.clear()
        cache[key] = executable
    return executable


def verify(store, handle, cases, *, public_feedback=False, cache=None):
    if not cases:
        raise VerificationError("effectful transformation requires cases")
    executable = build_artifact(store, handle, cache)
    observations = []
    for index, case in enumerate(cases):
        actual, elapsed = observe(case, executable)
        differences, trace = compare(actual, case["expected"])
        if differences:
            feedback = {"passed": False, "reason": "causal_observation_mismatch",
                        "mismatch": differences, "case_index": index}
            if public_feedback:
                feedback["effect_violation"] = trace["first_violation"]
            return feedback
        observations.append({"effects": len(actual["effects"]), "causal_edges": len(trace["causal_dag_edges"]),
                             "seconds": elapsed})
    return {"passed": True, "reason": "ok", "verified_cases": len(cases),
            "binary_sha256": hashlib.sha256(executable).hexdigest(), "observations": observations}
