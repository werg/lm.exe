"""Causal Partial-Order Concurrency Grader for Async, Parallel & Multi-Actor Traces.

Represents an async/concurrent execution trace as a **Causal DAG** (`events` +
explicit and inferred `happens_before` edges for locks, barriers, channel
send->recv, promise `.then`/`.await` chains, file-write->read dependencies, and
linearizable critical sections).

Design contract:
  - **LENIENT** on independent/concurrent events: ANY topological linearization
    of independent operations that achieves the exact final semantic world state
    and return values PASSES 100% — AND multiple independent operations issued
    in the SAME parallel tool-call turn are explicitly accepted, tracked, and
    encouraged!
  - **STRICT** on causal happens-before edges, mutex mutual exclusion (zero
    interleaving between critical sections on the same lock, and zero same-turn
    parallel contention on the same exclusive lock), barrier phases, channel
    send->recv causality, promise `.then`/`.await` chains, and linearizability
    invariants. Violating ANY causal edge or lock invariant HARD FAILS with an
    exact diagnostic naming the violated edge/lock/barrier/channel/promise!
  - **100% semantic comparison**: flat semantic equality, semantic JSON HTTP
    bodies, case-insensitive / transport-default HTTP headers, normalized POSIX
    paths, optional ULP/float tolerance, and real final world state — never
    brittle pointer-aliasing `$ref` ceremony.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import math
import posixpath
import re
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import urlsplit


_UNSET: Any = object()

_OP_ALIASES: dict[str, str] = {
    "fs_read_text": "fs.readText",
    "fs_read_bytes": "fs.readBytes",
    "fs_write_text": "fs.writeText",
    "fs_write_bytes": "fs.writeBytes",
    "fs_append_text": "fs.appendText",
    "fs_exists": "fs.exists",
    "fs_stat": "fs.stat",
    "fs_readdir": "fs.readdir",
    "fs_listdir": "fs.readdir",
    "fs.listdir": "fs.readdir",
    "fs_unlink": "fs.unlink",
    "fs.remove": "fs.unlink",
    "fs_mkdir": "fs.mkdir",
    "fs_rename": "fs.rename",
    "http_request": "http.request",
    "http_get": "http.get",
    "env_get": "env.get",
    "kv_get": "kv.get",
    "kv_set": "kv.set",
    "kv_del": "kv.delete",
    "kv_delete": "kv.delete",
    "db_query": "db.query",
    "db_exec": "db.exec",
    "mutex.lock": "lock.acquire",
    "mutex.acquire": "lock.acquire",
    "flock.lock": "lock.acquire",
    "lock_acquire": "lock.acquire",
    "mutex.unlock": "lock.release",
    "mutex.release": "lock.release",
    "flock.unlock": "lock.release",
    "lock_release": "lock.release",
    "channel.send": "chan.send",
    "chan_send": "chan.send",
    "channel.recv": "chan.recv",
    "chan_recv": "chan.recv",
    "barrier_wait": "barrier.wait",
    "promise_spawn": "promise.spawn",
    "promise_resolve": "promise.resolve",
    "promise_await": "promise.await",
    "promise_then": "promise.then",
}

_READ_ONLY_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_DEFAULT_TRANSPORT_CT = frozenset({"application/x-www-form-urlencoded", "text/plain"})
_LOCK_ACQUIRE_OPS = frozenset({"lock.acquire"})
_LOCK_RELEASE_OPS = frozenset({"lock.release"})
_CHAN_SEND_OPS = frozenset({"chan.send"})
_CHAN_RECV_OPS = frozenset({"chan.recv"})
_BARRIER_OPS = frozenset({"barrier.wait"})
_PROMISE_RESOLVE_OPS = frozenset({"promise.resolve", "promise.reject"})
_PROMISE_CONSUME_OPS = frozenset({"promise.await", "promise.then"})

_FS_READ_OPS = frozenset({"fs.readText", "fs.readBytes", "fs.exists", "fs.stat", "fs.isFile", "fs.isDir"})
_FS_WRITE_OPS = frozenset({"fs.writeText", "fs.writeBytes", "fs.appendText", "fs.unlink", "fs.mkdir"})


def canonicalize_op(op: Any) -> str:
    s = str(op or "").strip()
    return _OP_ALIASES.get(s, s)


def _norm_path(raw: Any) -> str:
    if not isinstance(raw, str) or not raw:
        return str(raw)
    cleaned = raw.replace("\\", "/")
    norm = posixpath.normpath(cleaned)
    if len(norm) > 1 and norm.endswith("/"):
        norm = norm[:-1]
    if norm.startswith("./"):
        norm = norm[2:]
    return norm or "."


def _extract_args(raw: Any) -> list[Any]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, tuple):
        return list(raw)
    return [raw]


def _normalize_headers(value: Any) -> dict[str, Any]:
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        s = value.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict):
                    value = parsed
            except Exception:
                return {}
        else:
            return {}
    if not isinstance(value, Mapping):
        return {}
    out: dict[str, Any] = {}
    for k, v in value.items():
        if isinstance(k, str) and k.strip():
            out[k.strip().lower()] = v.strip() if isinstance(v, str) else v
    return out


def _media_type(ct: Any) -> str | None:
    if not isinstance(ct, str):
        return None
    mt = ct.split(";", 1)[0].strip().lower()
    return mt or None


def semantic_equal(a: Any, b: Any, *, float_rel_tol: float = 0.0, float_abs_tol: float = 0.0) -> bool:
    """Flat semantic equality with IEEE-754 NaN support and optional numeric tolerance."""
    if a is b:
        return True
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        if float_rel_tol > 0.0 or float_abs_tol > 0.0:
            return math.isclose(a, b, rel_tol=float_rel_tol, abs_tol=float_abs_tol)
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if float_rel_tol > 0.0 or float_abs_tol > 0.0:
            return math.isclose(float(a), float(b), rel_tol=float_rel_tol, abs_tol=float_abs_tol)
        return float(a) == float(b)
    if isinstance(a, (str, bytes, bytearray)) or isinstance(b, (str, bytes, bytearray)):
        return type(a) is type(b) and a == b
    if a is None or b is None:
        return a is b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(
            semantic_equal(x, y, float_rel_tol=float_rel_tol, float_abs_tol=float_abs_tol)
            for x, y in zip(a, b)
        )
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if len(a) != len(b) or set(a.keys()) != set(b.keys()):
            return False
        return all(
            semantic_equal(a[k], b[k], float_rel_tol=float_rel_tol, float_abs_tol=float_abs_tol)
            for k in a
        )
    return a == b


def _http_headers_match(a_h: dict[str, Any], e_h: dict[str, Any], *, has_body: bool) -> bool:
    defaults_ignored = {"connection", "content-length", "date", "server", "transfer-encoding"}
    ah = {k: v for k, v in a_h.items() if k not in defaults_ignored}
    eh = {k: v for k, v in e_h.items() if k not in defaults_ignored}
    for k in set(ah) | set(eh):
        if k == "content-type":
            continue
        if k not in ah or k not in eh:
            return False
        av, ev = ah[k], eh[k]
        if isinstance(av, str) and isinstance(ev, str):
            if (av.lower() if k == "accept" else av) != (ev.lower() if k == "accept" else ev):
                return False
        elif not semantic_equal(av, ev):
            return False
    a_ct, e_ct = "content-type" in ah, "content-type" in eh
    if not a_ct and not e_ct:
        return True
    if a_ct and e_ct:
        return _media_type(ah["content-type"]) == _media_type(eh["content-type"])
    if a_ct and not e_ct:
        return has_body and _media_type(ah["content-type"]) in _DEFAULT_TRANSPORT_CT
    return has_body and _media_type(eh["content-type"]) in _DEFAULT_TRANSPORT_CT


def _http_bodies_match(a_body: Any, e_body: Any) -> bool:
    if semantic_equal(a_body, e_body):
        return True
    def _maybe_parse_json(val: Any) -> tuple[bool, Any]:
        if isinstance(val, str):
            s = val.strip()
            if s and s[0] in "{[":
                try:
                    return True, json.loads(s)
                except Exception:
                    return False, val
        elif isinstance(val, (Mapping, list)):
            return True, val
        return False, val

    a_ok, a_parsed = _maybe_parse_json(a_body)
    e_ok, e_parsed = _maybe_parse_json(e_body)
    if a_ok and e_ok:
        return semantic_equal(a_parsed, e_parsed)
    return False


def _normalize_http(op: str, args: list[Any]) -> dict[str, Any] | None:
    if op == "http.get" and len(args) == 1 and isinstance(args[0], str):
        return {"method": "GET", "url": args[0], "headers": {}, "body": ""}
    if len(args) == 1 and isinstance(args[0], Mapping) and isinstance(args[0].get("url"), str):
        req = args[0]
        return {
            "method": str(req.get("method") or "GET").strip().upper(),
            "url": str(req["url"]),
            "headers": _normalize_headers(req.get("headers")),
            "body": "" if req.get("body") is None else req.get("body"),
        }
    if len(args) >= 2 and isinstance(args[0], str) and isinstance(args[1], str):
        http_methods = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
        m0 = args[0].strip().upper()
        m1 = args[1].strip().upper()
        if m0 in http_methods or m1 in http_methods:
            method, url = (m0, args[1]) if m0 in http_methods else (m1, args[0])
            rest = list(args[2:])
            headers: dict[str, str] = {}
            body: Any = ""
            if len(rest) == 1:
                body = "" if rest[0] is None else rest[0]
            elif len(rest) >= 2:
                if isinstance(rest[0], Mapping):
                    headers = _normalize_headers(rest[0])
                    body = "" if rest[1] is None else rest[1]
                else:
                    body = "" if rest[0] is None else rest[0]
                    if isinstance(rest[1], Mapping):
                        headers = _normalize_headers(rest[1])
            return {"method": method, "url": url, "headers": headers, "body": body}
    return None


# ===========================================================================
# Core Data Structures
# ===========================================================================


@dataclass(frozen=True)
class CausalEvent:
    """Single event node inside a reference Causal DAG."""

    id: str
    operation: str
    arguments: list[Any] = field(default_factory=list)
    actor: str | None = None
    status: str = "fulfilled"
    result: Any = _UNSET
    lock: str | None = None
    lock_op: str | None = None  # "acquire" | "release" | "inside" | None
    critical_section: str | None = None
    barrier: str | None = None
    phase: int | None = None
    channel: str | None = None
    chan_op: str | None = None  # "send" | "recv" | None
    message_id: str | None = None
    promise_id: str | None = None
    await_of: tuple[str, ...] = ()
    resource: str | None = None
    access: str | None = None  # "read" | "write" | None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, default_id: str | None = None) -> "CausalEvent":
        eid = str(raw.get("id") or default_id or "")
        if not eid:
            raise ValueError("CausalEvent requires a non-empty 'id'")
        op = canonicalize_op(raw.get("operation") if "operation" in raw else raw.get("op"))
        args_val = raw.get("arguments") if "arguments" in raw else raw.get("args", [])
        args = _extract_args(args_val)

        lock = raw.get("lock") or raw.get("mutex")
        lock_op = raw.get("lock_op")
        if op in _LOCK_ACQUIRE_OPS:
            lock_op = lock_op or "acquire"
            if lock is None and args:
                lock = args[0].get("lock") or args[0].get("name") if isinstance(args[0], Mapping) else str(args[0])
        elif op in _LOCK_RELEASE_OPS:
            lock_op = lock_op or "release"
            if lock is None and args:
                lock = args[0].get("lock") or args[0].get("name") if isinstance(args[0], Mapping) else str(args[0])

        channel = raw.get("channel")
        chan_op = raw.get("chan_op")
        message_id = raw.get("message_id")
        if op in _CHAN_SEND_OPS:
            chan_op = chan_op or "send"
        elif op in _CHAN_RECV_OPS:
            chan_op = chan_op or "recv"
        if chan_op and args and isinstance(args[0], Mapping):
            channel = channel or args[0].get("channel")
            if message_id is None and "message_id" in args[0]:
                message_id = str(args[0]["message_id"])

        barrier = raw.get("barrier")
        phase = raw.get("phase")
        if op in _BARRIER_OPS and args and isinstance(args[0], Mapping):
            barrier = barrier or args[0].get("barrier") or args[0].get("name")
            if phase is None and "phase" in args[0]:
                phase = int(args[0]["phase"])

        promise_id = raw.get("promise_id")
        raw_await = raw.get("await_of")
        if args and isinstance(args[0], Mapping):
            if op in _PROMISE_RESOLVE_OPS or op == "promise.spawn":
                promise_id = promise_id or args[0].get("promise_id") or args[0].get("id")
            if op in _PROMISE_CONSUME_OPS and raw_await is None:
                raw_await = args[0].get("await_of") or args[0].get("promise_id") or args[0].get("promises")
        if raw_await is None:
            await_of: tuple[str, ...] = ()
        elif isinstance(raw_await, (list, tuple)):
            await_of = tuple(str(x) for x in raw_await)
        else:
            await_of = (str(raw_await),)

        res_val = raw["result"] if "result" in raw else (raw["value"] if "value" in raw else _UNSET)

        return cls(
            id=eid,
            operation=op,
            arguments=args,
            actor=str(raw["actor"]) if raw.get("actor") is not None else None,
            status=str(raw.get("status") or "fulfilled"),
            result=res_val,
            lock=str(lock) if lock is not None else None,
            lock_op=str(lock_op) if lock_op is not None else None,
            critical_section=str(raw["critical_section"]) if raw.get("critical_section") is not None else None,
            barrier=str(barrier) if barrier is not None else None,
            phase=int(phase) if phase is not None else None,
            channel=str(channel) if channel is not None else None,
            chan_op=str(chan_op) if chan_op is not None else None,
            message_id=str(message_id) if message_id is not None else None,
            promise_id=str(promise_id) if promise_id is not None else None,
            await_of=await_of,
            resource=str(raw["resource"]) if raw.get("resource") is not None else None,
            access=str(raw["access"]) if raw.get("access") is not None else None,
            metadata=dict(raw.get("metadata") or {}),
        )


@dataclass(frozen=True)
class CausalEdge:
    src: str
    dst: str
    kind: str = "explicit"
    detail: str = ""


@dataclass(frozen=True)
class CriticalSection:
    cs_id: str
    lock: str
    acquire_id: str
    release_id: str
    inner_ids: tuple[str, ...] = ()
    actor: str | None = None

    @property
    def all_ids(self) -> frozenset[str]:
        return frozenset({self.acquire_id, *self.inner_ids, self.release_id})


@dataclass(frozen=True)
class CausalViolation:
    code: str
    message: str
    edge: tuple[str, str] | None = None
    kind: str | None = None
    lock: str | None = None
    barrier: str | None = None
    channel: str | None = None
    promise: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.edge is not None:
            out["edge"] = list(self.edge)
        if self.kind is not None:
            out["kind"] = self.kind
        if self.lock is not None:
            out["lock"] = self.lock
        if self.barrier is not None:
            out["barrier"] = self.barrier
        if self.channel is not None:
            out["channel"] = self.channel
        if self.promise is not None:
            out["promise"] = self.promise
        if self.details:
            out["details"] = self.details
        return out


@dataclass
class CausalDAG:
    events: dict[str, CausalEvent]
    edges: list[CausalEdge]
    critical_sections: list[CriticalSection] = field(default_factory=list)
    predecessors: dict[str, set[str]] = field(default_factory=dict)
    successors: dict[str, set[str]] = field(default_factory=dict)
    edge_lookup: dict[tuple[str, str], list[CausalEdge]] = field(default_factory=dict)
    reachable: dict[str, set[str]] = field(default_factory=dict)

    def are_causally_ordered(self, a: str, b: str) -> bool:
        return b in self.reachable.get(a, ()) or a in self.reachable.get(b, ())

    def independent_pairs(self) -> list[tuple[str, str]]:
        """Return all unordered pairs `(u, v)` with no causal path and no same-lock CS contention."""
        ids = list(self.events.keys())
        cs_lock_by_event: dict[str, set[str]] = {eid: set() for eid in ids}
        for cs in self.critical_sections:
            for eid in cs.all_ids:
                cs_lock_by_event[eid].add(cs.lock)
        pairs: list[tuple[str, str]] = []
        for i in range(len(ids)):
            u = ids[i]
            for j in range(i + 1, len(ids)):
                v = ids[j]
                if self.are_causally_ordered(u, v):
                    continue
                if cs_lock_by_event[u] & cs_lock_by_event[v]:
                    continue
                pairs.append((u, v))
        return pairs

    def to_dict(self) -> dict[str, Any]:
        return {
            "events": [
                {
                    "id": ev.id,
                    "operation": ev.operation,
                    "arguments": ev.arguments,
                    **({"actor": ev.actor} if ev.actor is not None else {}),
                    **({"status": ev.status} if ev.status != "fulfilled" else {}),
                    **({"result": ev.result} if ev.result is not _UNSET else {}),
                    **({"lock": ev.lock} if ev.lock is not None else {}),
                    **({"lock_op": ev.lock_op} if ev.lock_op is not None else {}),
                    **({"critical_section": ev.critical_section} if ev.critical_section is not None else {}),
                    **({"barrier": ev.barrier} if ev.barrier is not None else {}),
                    **({"phase": ev.phase} if ev.phase is not None else {}),
                    **({"channel": ev.channel} if ev.channel is not None else {}),
                    **({"chan_op": ev.chan_op} if ev.chan_op is not None else {}),
                    **({"message_id": ev.message_id} if ev.message_id is not None else {}),
                    **({"promise_id": ev.promise_id} if ev.promise_id is not None else {}),
                    **({"await_of": list(ev.await_of)} if ev.await_of else {}),
                    **({"resource": ev.resource} if ev.resource is not None else {}),
                    **({"access": ev.access} if ev.access is not None else {}),
                }
                for ev in self.events.values()
            ],
            "happens_before": [
                {"from": e.src, "to": e.dst, "kind": e.kind, **({"detail": e.detail} if e.detail else {})}
                for e in self.edges
            ],
            "critical_sections": [
                {
                    "cs_id": cs.cs_id,
                    "lock": cs.lock,
                    "acquire_id": cs.acquire_id,
                    "release_id": cs.release_id,
                    "inner_ids": list(cs.inner_ids),
                    **({"actor": cs.actor} if cs.actor is not None else {}),
                }
                for cs in self.critical_sections
            ],
        }


@dataclass
class ConcurrencyGradeResult:
    passed: bool
    score: float
    violations: list[CausalViolation] = field(default_factory=list)
    matched_mapping: dict[str, int] = field(default_factory=dict)
    world_state_ok: bool = True
    return_value_ok: bool = True
    parallelism: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "score": round(self.score, 4),
            "world_state_ok": self.world_state_ok,
            "return_value_ok": self.return_value_ok,
            "violations": [v.to_dict() for v in self.violations],
            "matched_mapping": dict(self.matched_mapping),
            "parallelism": dict(self.parallelism),
        }


# ===========================================================================
# Resource Access Inference & DAG Builder
# ===========================================================================


def _infer_resource_access(ev: CausalEvent) -> tuple[set[str], set[str], set[str], set[str]]:
    """Return `(read_resources, write_resources, dir_reads, dir_mutates)` for RAW/WAR/WAW inference.

    Disjoint file writes in the same directory commute with each other; `dir_mutates`
    only conflicts with `dir_reads` (`fs.readdir`).
    """
    reads: set[str] = set()
    writes: set[str] = set()
    dir_reads: set[str] = set()
    dir_mutates: set[str] = set()
    if ev.resource:
        if ev.access == "write":
            writes.add(ev.resource)
        else:
            reads.add(ev.resource)
        return reads, writes, dir_reads, dir_mutates

    op = ev.operation
    args = ev.arguments

    def _path_arg() -> str | None:
        if args and isinstance(args[0], str):
            return _norm_path(args[0])
        if args and isinstance(args[0], Mapping) and isinstance(args[0].get("path"), str):
            return _norm_path(args[0]["path"])
        return None

    if op in _FS_READ_OPS:
        p = _path_arg()
        if p:
            reads.add(f"fs:{p}")
    elif op in _FS_WRITE_OPS:
        p = _path_arg()
        if p:
            writes.add(f"fs:{p}")
            dir_mutates.add(posixpath.dirname(p) or ".")
    elif op == "fs.readdir":
        p = _path_arg()
        if p:
            dir_reads.add(p)
    elif op == "fs.rename":
        src = dst = None
        if len(args) >= 2 and isinstance(args[0], str) and isinstance(args[1], str):
            src, dst = _norm_path(args[0]), _norm_path(args[1])
        elif args and isinstance(args[0], Mapping):
            s0 = args[0].get("src") or args[0].get("from")
            d0 = args[0].get("dst") or args[0].get("to")
            if isinstance(s0, str) and isinstance(d0, str):
                src, dst = _norm_path(s0), _norm_path(d0)
        if src and dst:
            reads.add(f"fs:{src}")
            writes.add(f"fs:{src}")
            writes.add(f"fs:{dst}")
            dir_mutates.add(posixpath.dirname(src) or ".")
            dir_mutates.add(posixpath.dirname(dst) or ".")
    elif op in ("kv.get", "kv.has"):
        k = args[0].get("key") if (args and isinstance(args[0], Mapping)) else (args[0] if args else None)
        if k is not None:
            reads.add(f"kv:{k}")
    elif op in ("kv.set", "kv.delete"):
        k = args[0].get("key") if (args and isinstance(args[0], Mapping)) else (args[0] if args else None)
        if k is not None:
            writes.add(f"kv:{k}")
    elif op in ("http.request", "http.get"):
        req = _normalize_http(op, args)
        if req is not None:
            sp = urlsplit(req["url"])
            ep = f"http:{sp.scheme.lower()}://{sp.netloc.lower()}{sp.path or '/'}"
            if req["method"] in _READ_ONLY_HTTP_METHODS:
                reads.add(ep)
            else:
                writes.add(ep)
    return reads, writes, dir_reads, dir_mutates


def _compute_transitive_closure(
    node_ids: Sequence[str],
    edges: Sequence[CausalEdge],
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    preds: dict[str, set[str]] = {nid: set() for nid in node_ids}
    succs: dict[str, set[str]] = {nid: set() for nid in node_ids}
    for e in edges:
        if e.src == e.dst:
            raise ValueError(f"Self-loop causal edge on {e.src!r} ({e.kind})")
        preds[e.dst].add(e.src)
        succs[e.src].add(e.dst)

    # Topological sort (Kahn) to verify acyclicity
    in_deg = {nid: len(preds[nid]) for nid in node_ids}
    queue = [nid for nid in node_ids if in_deg[nid] == 0]
    topo: list[str] = []
    while queue:
        u = queue.pop(0)
        topo.append(u)
        for v in succs[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)
    if len(topo) != len(node_ids):
        cyclic = sorted(nid for nid, d in in_deg.items() if d > 0)
        raise ValueError(f"Causal DAG contains a cycle involving nodes: {cyclic}")

    reachable: dict[str, set[str]] = {nid: set() for nid in node_ids}
    for u in reversed(topo):
        r = reachable[u]
        for v in succs[u]:
            r.add(v)
            r.update(reachable[v])
    return preds, succs, reachable


def build_causal_concurrency_dag(
    events: Sequence[CausalEvent | Mapping[str, Any]],
    *,
    happens_before: Sequence[CausalEdge | tuple[str, str] | tuple[str, str, str] | Mapping[str, Any]] = (),
    critical_sections: Sequence[CriticalSection | Mapping[str, Any]] = (),
    auto_infer: bool = True,
    fifo_channels: bool = True,
    strict_actor_order: bool = False,
) -> CausalDAG:
    """Build a verified CausalDAG with explicit + inferred happens-before edges and critical sections."""
    ev_map: dict[str, CausalEvent] = {}
    ev_order: list[str] = []
    for idx, raw in enumerate(events):
        ev = raw if isinstance(raw, CausalEvent) else CausalEvent.from_dict(raw, default_id=f"e{idx}")
        if ev.id in ev_map:
            raise ValueError(f"Duplicate event id in CausalDAG: {ev.id!r}")
        ev_map[ev.id] = ev
        ev_order.append(ev.id)

    edge_list: list[CausalEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def _add_edge(src: str, dst: str, kind: str, detail: str = "") -> None:
        if src not in ev_map or dst not in ev_map:
            raise ValueError(f"CausalEdge references unknown event: {src!r} -> {dst!r}")
        if src == dst:
            return
        key = (src, dst, kind)
        if key not in seen_edges:
            seen_edges.add(key)
            edge_list.append(CausalEdge(src=src, dst=dst, kind=kind, detail=detail))

    # 1. Explicit happens_before edges
    for raw_e in happens_before:
        if isinstance(raw_e, CausalEdge):
            _add_edge(raw_e.src, raw_e.dst, raw_e.kind, raw_e.detail)
        elif isinstance(raw_e, Mapping):
            _add_edge(
                str(raw_e["from"]),
                str(raw_e["to"]),
                str(raw_e.get("kind") or "explicit"),
                str(raw_e.get("detail") or ""),
            )
        elif isinstance(raw_e, (tuple, list)) and len(raw_e) >= 2:
            kind = str(raw_e[2]) if len(raw_e) >= 3 else "explicit"
            detail = str(raw_e[3]) if len(raw_e) >= 4 else ""
            _add_edge(str(raw_e[0]), str(raw_e[1]), kind, detail)
        else:
            raise ValueError(f"Unsupported happens_before edge spec: {raw_e!r}")

    # 2. Explicit critical sections
    cs_list: list[CriticalSection] = []
    explicit_cs_acquires: set[str] = set()
    for raw_cs in critical_sections:
        if isinstance(raw_cs, CriticalSection):
            cs = raw_cs
        else:
            cs = CriticalSection(
                cs_id=str(raw_cs["cs_id"]),
                lock=str(raw_cs["lock"]),
                acquire_id=str(raw_cs["acquire_id"]),
                release_id=str(raw_cs["release_id"]),
                inner_ids=tuple(str(x) for x in raw_cs.get("inner_ids", ())),
                actor=str(raw_cs["actor"]) if raw_cs.get("actor") is not None else None,
            )
        cs_list.append(cs)
        explicit_cs_acquires.add(cs.acquire_id)

    if auto_infer:
        # 2b. Auto-infer critical sections from lock.acquire / lock.release (grouped by critical_section or (actor, lock))
        by_cs_tag: dict[str, list[CausalEvent]] = {}
        untagged_lock_events: dict[tuple[str | None, str], list[CausalEvent]] = {}
        for eid in ev_order:
            ev = ev_map[eid]
            if ev.critical_section:
                by_cs_tag.setdefault(ev.critical_section, []).append(ev)
            elif ev.lock and ev.lock_op in ("acquire", "release", "inside"):
                untagged_lock_events.setdefault((ev.actor, ev.lock), []).append(ev)

        for cs_tag, evs in by_cs_tag.items():
            acqs = [e for e in evs if e.lock_op == "acquire"]
            rels = [e for e in evs if e.lock_op == "release"]
            if len(acqs) == 1 and len(rels) == 1 and acqs[0].id not in explicit_cs_acquires:
                lock_name = acqs[0].lock or rels[0].lock or cs_tag
                inners = tuple(e.id for e in evs if e.id not in (acqs[0].id, rels[0].id))
                cs_list.append(
                    CriticalSection(
                        cs_id=cs_tag,
                        lock=str(lock_name),
                        acquire_id=acqs[0].id,
                        release_id=rels[0].id,
                        inner_ids=inners,
                        actor=acqs[0].actor,
                    )
                )
                explicit_cs_acquires.add(acqs[0].id)

        for (actor, lock_name), evs in untagged_lock_events.items():
            cur_acq: CausalEvent | None = None
            cur_inners: list[str] = []
            cs_idx = 0
            for ev in evs:
                if ev.lock_op == "acquire" and ev.id not in explicit_cs_acquires:
                    cur_acq = ev
                    cur_inners = []
                elif ev.lock_op == "release" and cur_acq is not None:
                    cs_idx += 1
                    cs_list.append(
                        CriticalSection(
                            cs_id=f"cs:{lock_name}:{actor or 'anon'}:{cs_idx}",
                            lock=lock_name,
                            acquire_id=cur_acq.id,
                            release_id=ev.id,
                            inner_ids=tuple(cur_inners),
                            actor=actor,
                        )
                    )
                    explicit_cs_acquires.add(cur_acq.id)
                    cur_acq = None
                    cur_inners = []
                elif cur_acq is not None:
                    cur_inners.append(ev.id)

        # Add internal lock ordering edges for every critical section
        for cs in cs_list:
            if not cs.inner_ids:
                _add_edge(cs.acquire_id, cs.release_id, "lock", f"lock={cs.lock} cs={cs.cs_id}")
            else:
                for inner in cs.inner_ids:
                    _add_edge(cs.acquire_id, inner, "lock", f"lock={cs.lock} cs={cs.cs_id}")
                    _add_edge(inner, cs.release_id, "lock", f"lock={cs.lock} cs={cs.cs_id}")

        # 3. Barrier phase edges
        barriers_phases: dict[str, dict[int, list[CausalEvent]]] = {}
        barrier_waits: dict[str, dict[int, list[CausalEvent]]] = {}
        for eid in ev_order:
            ev = ev_map[eid]
            if ev.barrier is not None and ev.phase is not None:
                if ev.operation in _BARRIER_OPS:
                    barrier_waits.setdefault(ev.barrier, {}).setdefault(ev.phase, []).append(ev)
                else:
                    barriers_phases.setdefault(ev.barrier, {}).setdefault(ev.phase, []).append(ev)
        for bname in set(barriers_phases) | set(barrier_waits):
            phases_map = barriers_phases.get(bname, {})
            waits_map = barrier_waits.get(bname, {})
            all_phases = sorted(set(phases_map) | set(waits_map))
            for p in all_phases:
                # All phase p work -> phase p barrier waits
                for w_ev in waits_map.get(p, []):
                    for ev in phases_map.get(p, []):
                        if ev.actor is None or w_ev.actor is None or ev.actor == w_ev.actor:
                            _add_edge(ev.id, w_ev.id, "barrier", f"barrier={bname} phase={p}->wait")
                # Phase p waits (or phase p work if no explicit wait node) -> phase p+1 work
                next_work = phases_map.get(p + 1, [])
                if next_work:
                    gate = waits_map.get(p) or phases_map.get(p, [])
                    for g_ev in gate:
                        for nxt in next_work:
                            _add_edge(g_ev.id, nxt.id, "barrier", f"barrier={bname} phase={p}->{p+1}")

        # 4. Channel send -> recv edges
        sends_by_key: dict[tuple[str, str], CausalEvent] = {}
        sends_by_chan: dict[str, list[CausalEvent]] = {}
        recvs_by_chan: dict[str, list[CausalEvent]] = {}
        for eid in ev_order:
            ev = ev_map[eid]
            if ev.channel and ev.chan_op == "send":
                sends_by_chan.setdefault(ev.channel, []).append(ev)
                if ev.message_id is not None:
                    sends_by_key[(ev.channel, ev.message_id)] = ev
            elif ev.channel and ev.chan_op == "recv":
                recvs_by_chan.setdefault(ev.channel, []).append(ev)
        for ch, recvs in recvs_by_chan.items():
            sends = sends_by_chan.get(ch, [])
            for idx_r, r_ev in enumerate(recvs):
                if r_ev.message_id is not None and (ch, r_ev.message_id) in sends_by_key:
                    s_ev = sends_by_key[(ch, r_ev.message_id)]
                    _add_edge(s_ev.id, r_ev.id, "channel_send_recv", f"channel={ch} msg={r_ev.message_id}")
                elif idx_r < len(sends):
                    _add_edge(sends[idx_r].id, r_ev.id, "channel_send_recv", f"channel={ch} seq={idx_r}")
            if fifo_channels:
                for i in range(len(sends) - 1):
                    _add_edge(sends[i].id, sends[i + 1].id, "channel_fifo", f"channel={ch} send_order")
                for i in range(len(recvs) - 1):
                    _add_edge(recvs[i].id, recvs[i + 1].id, "channel_fifo", f"channel={ch} recv_order")

        # 5. Promise spawn -> resolve -> await/.then chains
        promise_spawns: dict[str, CausalEvent] = {}
        promise_resolves: dict[str, CausalEvent] = {}
        for eid in ev_order:
            ev = ev_map[eid]
            if ev.promise_id:
                if ev.operation == "promise.spawn":
                    promise_spawns[ev.promise_id] = ev
                else:
                    promise_resolves[ev.promise_id] = ev
        for pid, res_ev in promise_resolves.items():
            if pid in promise_spawns and promise_spawns[pid].id != res_ev.id:
                _add_edge(promise_spawns[pid].id, res_ev.id, "promise_chain", f"promise={pid} spawn->resolve")
        for eid in ev_order:
            ev = ev_map[eid]
            for dep_pid in ev.await_of:
                producer = promise_resolves.get(dep_pid) or promise_spawns.get(dep_pid)
                if producer is not None and producer.id != ev.id:
                    _add_edge(producer.id, ev.id, "promise_chain", f"promise={dep_pid} resolve->await")

        # 6. Resource RAW / WAR / WAW dependencies (skip same-lock CS pairs so lock order stays lenient!)
        cs_lock_map: dict[str, str] = {}
        for cs in cs_list:
            for eid in cs.all_ids:
                cs_lock_map[eid] = cs.lock
        last_writer: dict[str, str] = {}
        last_readers: dict[str, list[str]] = {}
        last_dir_mutators: dict[str, list[str]] = {}
        last_dir_readers: dict[str, list[str]] = {}
        for eid in ev_order:
            ev = ev_map[eid]
            reads, writes, dir_reads, dir_mutates = _infer_resource_access(ev)
            for res in reads:
                w = last_writer.get(res)
                if w is not None and w != eid:
                    # Do NOT artificially pin two different critical sections on the same lock in a fixed order!
                    if not (
                        cs_lock_map.get(w) is not None
                        and cs_lock_map.get(w) == cs_lock_map.get(eid)
                        and ev_map[w].critical_section != ev.critical_section
                    ):
                        kind = "fs_write_read" if res.startswith(("fs:", "dir:")) else "resource_raw"
                        _add_edge(w, eid, kind, f"resource={res}")
                last_readers.setdefault(res, []).append(eid)
            for res in writes:
                w = last_writer.get(res)
                if w is not None and w != eid:
                    if not (
                        cs_lock_map.get(w) is not None
                        and cs_lock_map.get(w) == cs_lock_map.get(eid)
                        and ev_map[w].critical_section != ev.critical_section
                    ):
                        _add_edge(w, eid, "resource_waw", f"resource={res}")
                for r_id in last_readers.get(res, ()):
                    if r_id != eid:
                        if not (
                            cs_lock_map.get(r_id) is not None
                            and cs_lock_map.get(r_id) == cs_lock_map.get(eid)
                            and ev_map[r_id].critical_section != ev.critical_section
                        ):
                            _add_edge(r_id, eid, "resource_war", f"resource={res}")
                last_writer[res] = eid
                last_readers[res] = []
            # Directory RAW/WAR (disjoint writes in same directory commute; only fs.readdir orders against them)
            for d in dir_reads:
                for m_id in last_dir_mutators.get(d, ()):
                    if m_id != eid:
                        _add_edge(m_id, eid, "fs_write_read", f"dir={d}")
                last_dir_readers.setdefault(d, []).append(eid)
            for d in dir_mutates:
                for dr_id in last_dir_readers.get(d, ()):
                    if dr_id != eid:
                        _add_edge(dr_id, eid, "resource_war", f"dir={d}")
                last_dir_mutators.setdefault(d, []).append(eid)

        # 7. Optional strict per-actor program order
        if strict_actor_order:
            last_by_actor: dict[str, str] = {}
            for eid in ev_order:
                ev = ev_map[eid]
                if ev.actor is not None:
                    prev = last_by_actor.get(ev.actor)
                    if prev is not None:
                        _add_edge(prev, eid, "program_order", f"actor={ev.actor}")
                    last_by_actor[ev.actor] = eid

    preds, succs, reachable = _compute_transitive_closure(ev_order, edge_list)
    edge_lookup: dict[tuple[str, str], list[CausalEdge]] = {}
    for e in edge_list:
        edge_lookup.setdefault((e.src, e.dst), []).append(e)

    return CausalDAG(
        events=ev_map,
        edges=edge_list,
        critical_sections=cs_list,
        predecessors=preds,
        successors=succs,
        edge_lookup=edge_lookup,
        reachable=reachable,
    )


# ===========================================================================
# Semantic Event Matching
# ===========================================================================


def _normalize_fs_args(op: str, args: list[Any]) -> tuple[Any, ...] | None:
    if op in _FS_READ_OPS or op in ("fs.readdir", "fs.unlink", "fs.mkdir"):
        if args and isinstance(args[0], str):
            return (_norm_path(args[0]),)
        if args and isinstance(args[0], Mapping) and isinstance(args[0].get("path"), str):
            return (_norm_path(args[0]["path"]),)
        return None
    if op in ("fs.writeText", "fs.appendText"):
        if len(args) == 2 and isinstance(args[0], str):
            return (_norm_path(args[0]), args[1])
        if len(args) == 1 and isinstance(args[0], Mapping) and isinstance(args[0].get("path"), str):
            txt = args[0].get("text") if "text" in args[0] else args[0].get("content")
            return (_norm_path(args[0]["path"]), txt)
        return None
    if op == "fs.writeBytes":
        if len(args) == 2 and isinstance(args[0], str):
            raw = args[1] if isinstance(args[1], bytes) else base64.b64decode(str(args[1]))
            return (_norm_path(args[0]), raw)
        if len(args) == 1 and isinstance(args[0], Mapping) and isinstance(args[0].get("path"), str):
            b = args[0].get("base64")
            raw = b if isinstance(b, bytes) else base64.b64decode(str(b or ""))
            return (_norm_path(args[0]["path"]), raw)
        return None
    if op == "fs.rename":
        if len(args) == 2 and isinstance(args[0], str) and isinstance(args[1], str):
            return (_norm_path(args[0]), _norm_path(args[1]))
        if len(args) == 1 and isinstance(args[0], Mapping):
            s = args[0].get("src") or args[0].get("from")
            d = args[0].get("dst") or args[0].get("to")
            if isinstance(s, str) and isinstance(d, str):
                return (_norm_path(s), _norm_path(d))
        return None
    return None


def events_semantically_match(
    actual: Mapping[str, Any],
    expected: CausalEvent,
    *,
    float_rel_tol: float = 0.0,
    float_abs_tol: float = 0.0,
) -> bool:
    """Semantic match between an observed candidate event and an expected CausalEvent."""
    a_op = canonicalize_op(actual.get("operation") if "operation" in actual else actual.get("op"))
    e_op = expected.operation
    if a_op != e_op and {a_op, e_op} != {"http.get", "http.request"}:
        return False

    if expected.actor is not None:
        if actual.get("actor") is None or str(actual.get("actor")) != expected.actor:
            return False

    a_status = str(actual.get("status") or "fulfilled")
    if a_status != expected.status:
        return False

    if expected.result is not _UNSET:
        has_res = "result" in actual or "value" in actual
        if not has_res:
            return False
        a_res = actual["result"] if "result" in actual else actual["value"]
        if not semantic_equal(a_res, expected.result, float_rel_tol=float_rel_tol, float_abs_tol=float_abs_tol):
            return False

    a_args = _extract_args(actual.get("arguments") if "arguments" in actual else actual.get("args", []))
    e_args = expected.arguments

    if a_op in ("http.request", "http.get"):
        ar = _normalize_http(a_op, a_args)
        er = _normalize_http(e_op, e_args)
        if ar is not None and er is not None:
            has_body = bool(ar["body"]) or bool(er["body"])
            return (
                ar["method"] == er["method"]
                and ar["url"] == er["url"]
                and _http_headers_match(ar["headers"], er["headers"], has_body=has_body)
                and _http_bodies_match(ar["body"], er["body"])
            )

    if a_op.startswith("fs."):
        afs = _normalize_fs_args(a_op, a_args)
        efs = _normalize_fs_args(e_op, e_args)
        if afs is not None and efs is not None:
            if a_op in ("fs.writeText", "fs.appendText") and len(afs) == 2 and len(efs) == 2:
                return afs[0] == efs[0] and (
                    semantic_equal(afs[1], efs[1]) or _http_bodies_match(afs[1], efs[1])
                )
            return semantic_equal(afs, efs)

    if a_op in ("kv.set", "kv.put"):
        def _norm_kv(args_in: list[Any]) -> tuple[str, Any] | None:
            if len(args_in) == 2 and isinstance(args_in[0], str):
                return (args_in[0], args_in[1])
            if len(args_in) == 1 and isinstance(args_in[0], Mapping):
                k = args_in[0].get("key") or args_in[0].get("k") or args_in[0].get("name")
                if isinstance(k, str) and ("value" in args_in[0] or "val" in args_in[0] or "v" in args_in[0]):
                    v = args_in[0].get("value", args_in[0].get("val", args_in[0].get("v")))
                    return (k, v)
            return None
        akv, ekv = _norm_kv(a_args), _norm_kv(e_args)
        if akv is not None and ekv is not None:
            return akv[0] == ekv[0] and (
                semantic_equal(akv[1], ekv[1], float_rel_tol=float_rel_tol, float_abs_tol=float_abs_tol)
                or _http_bodies_match(akv[1], ekv[1])
            )

    if a_op in ("chan.send", "channel.send", "pipe.write"):
        _chan_meta_keys = frozenset({"channel", "chan", "pipe", "name", "message_id", "actor", "id"})
        def _norm_csend(args_in: list[Any]) -> tuple[str, Any] | None:
            if len(args_in) == 2 and isinstance(args_in[0], str):
                return (args_in[0], args_in[1])
            if len(args_in) == 1 and isinstance(args_in[0], Mapping):
                ch = args_in[0].get("channel") or args_in[0].get("chan") or args_in[0].get("pipe") or args_in[0].get("name")
                if isinstance(ch, str):
                    for mk in ("message", "value", "amount", "payload", "data", "item", "msg", "val", "body", "content", "v"):
                        if mk in args_in[0]:
                            return (ch, args_in[0][mk])
                    extra_keys = [k for k in args_in[0] if k not in _chan_meta_keys]
                    if len(extra_keys) == 1:
                        return (ch, args_in[0][extra_keys[0]])
            return None
        acs, ecs = _norm_csend(a_args), _norm_csend(e_args)
        if acs is not None and ecs is not None:
            return acs[0] == ecs[0] and (
                semantic_equal(acs[1], ecs[1], float_rel_tol=float_rel_tol, float_abs_tol=float_abs_tol)
                or _http_bodies_match(acs[1], ecs[1])
            )

    if a_op in ("chan.recv", "channel.recv", "pipe.read"):
        def _norm_crecv(args_in: list[Any]) -> str | None:
            if len(args_in) == 1 and isinstance(args_in[0], str):
                return args_in[0]
            if len(args_in) == 1 and isinstance(args_in[0], Mapping):
                ch = args_in[0].get("channel") or args_in[0].get("chan") or args_in[0].get("pipe") or args_in[0].get("name")
                if isinstance(ch, str):
                    return ch
            return None
        acr, ecr = _norm_crecv(a_args), _norm_crecv(e_args)
        if acr is not None and ecr is not None:
            return acr == ecr

    if a_op in _LOCK_ACQUIRE_OPS or a_op in _LOCK_RELEASE_OPS:
        a_lock = actual.get("lock") or actual.get("mutex")
        if a_lock is None and a_args:
            a_lock = a_args[0].get("lock") or a_args[0].get("name") if isinstance(a_args[0], Mapping) else str(a_args[0])
        if expected.lock is not None and a_lock is not None:
            return str(a_lock) == expected.lock

    if a_op in _BARRIER_OPS:
        a_bar = actual.get("barrier")
        a_ph = actual.get("phase")
        if a_args and isinstance(a_args[0], Mapping):
            a_bar = a_bar or a_args[0].get("barrier") or a_args[0].get("name")
            if a_ph is None and "phase" in a_args[0]:
                a_ph = int(a_args[0]["phase"])
        elif a_args and isinstance(a_args[0], str):
            a_bar = a_bar or a_args[0]
            if a_ph is None and len(a_args) >= 2 and isinstance(a_args[1], (int, float)) and not isinstance(a_args[1], bool):
                a_ph = int(a_args[1])
        if expected.barrier is not None and a_bar is not None:
            if str(a_bar) != expected.barrier:
                return False
            if expected.phase is not None:
                if a_ph is not None:
                    return int(a_ph) == expected.phase
                return False
            return True

    return semantic_equal(a_args, e_args, float_rel_tol=float_rel_tol, float_abs_tol=float_abs_tol)


# ===========================================================================
# Multi-Turn / Parallel Tool-Call Trace Extraction
# ===========================================================================

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{(?:(?!</tool_call>).)*?\})\s*</tool_call>", flags=re.S | re.I)


_DEFAULT_EXPLORATORY_OPS: frozenset[str] = frozenset({
    "code.load",
    "code.list",
    "code.search",
    "code.outline",
    "code.imports",
    "repo.read",
    "repo.list",
    "repo.search",
    "repo.atlas",
    "scratch.mem",
    "context.handover",
})


def extract_parallel_trace_from_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    ignored_operations: frozenset[str] = frozenset(),
) -> list[list[dict[str, Any]]]:
    """Parse assistant turns containing one or more `<tool_call>` blocks into parallel event turns.

    Also expands `repo.read {"requests": [...]}` into parallel read events in the same turn so
    parallel tool-call usage is uniformly measured across both multi-`<tool_call>` and batched-request styles.
    """
    turns: list[list[dict[str, Any]]] = []
    idx = 0
    n = len(messages)
    while idx < n:
        msg = messages[idx]
        if msg.get("role") != "assistant":
            idx += 1
            continue
        content = msg.get("content")
        if isinstance(content, list):
            text = "\n".join(
                str(p.get("text") or "")
                for p in content
                if isinstance(p, Mapping) and p.get("type") == "text"
            )
        else:
            text = str(content or "")
        raw_calls = _TOOL_CALL_RE.findall(text)
        if not raw_calls:
            idx += 1
            continue

        # Gather immediately following tool response messages for this assistant turn
        tool_responses: list[Any] = []
        j = idx + 1
        while j < n and messages[j].get("role") == "tool":
            tc = messages[j].get("content")
            try:
                tool_responses.append(json.loads(tc) if isinstance(tc, str) else tc)
            except Exception:
                tool_responses.append(tc)
            j += 1

        turn_events: list[dict[str, Any]] = []
        for ci, raw_json in enumerate(raw_calls):
            try:
                parsed = json.loads(raw_json)
            except (ValueError, TypeError):
                continue
            if not isinstance(parsed, Mapping):
                continue
            name = str(parsed.get("name") or "")
            if not name or canonicalize_op(name) in ignored_operations or name in ignored_operations:
                continue
            args = parsed.get("arguments", parsed.get("args", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (ValueError, TypeError):
                    continue
            resp = tool_responses[ci] if ci < len(tool_responses) else None
            if name == "repo.read" and isinstance(args, Mapping) and isinstance(args.get("requests"), list):
                sub_results = resp.get("results") if isinstance(resp, Mapping) else None
                for ri, req in enumerate(args["requests"]):
                    ev: dict[str, Any] = {"operation": "repo.read", "arguments": [req]}
                    if isinstance(sub_results, list) and ri < len(sub_results):
                        ev["result"] = sub_results[ri]
                    turn_events.append(ev)
            else:
                ev_actor = None
                inner_args = args
                if (
                    isinstance(args, Mapping)
                    and "arguments" in args
                    and set(args.keys()) <= {"arguments", "actor", "promise_id", "await_of", "lock", "barrier", "phase", "channel", "message_id"}
                ):
                    if args.get("actor") is not None:
                        ev_actor = str(args["actor"])
                    inner_args = args["arguments"]
                ev = {
                    "operation": name,
                    "arguments": inner_args if isinstance(inner_args, list) else [inner_args],
                }
                if ev_actor is not None:
                    ev["actor"] = ev_actor
                elif isinstance(args, Mapping) and args.get("actor") is not None:
                    ev["actor"] = str(args["actor"])
                elif parsed.get("actor") is not None:
                    ev["actor"] = str(parsed["actor"])
                elif isinstance(inner_args, list) and inner_args and isinstance(inner_args[0], Mapping) and inner_args[0].get("actor") is not None:
                    ev["actor"] = str(inner_args[0]["actor"])
                elif isinstance(inner_args, list) and inner_args and isinstance(inner_args[0], Mapping) and "actor" in inner_args[0]:
                    ev["actor"] = inner_args[0]["actor"]
                if resp is not None:
                    if isinstance(resp, Mapping) and "result" in resp and "status" in resp:
                        ev["status"] = resp["status"]
                        ev["result"] = resp["result"]
                    else:
                        ev["result"] = resp
                turn_events.append(ev)
        if turn_events:
            turns.append(turn_events)
        idx = j
    return turns


# ===========================================================================
# Candidate Normalization & Constraint Checking
# ===========================================================================


@dataclass
class _CandEvent:
    pos: int
    turn: int
    raw: dict[str, Any]


def _normalize_candidate_trace(
    candidate_trace: Sequence[Mapping[str, Any]] | Sequence[Sequence[Mapping[str, Any]]],
) -> tuple[list[_CandEvent], bool]:
    """Normalize flat events or turn-batched parallel events into `(_CandEvent list, has_parallel_turns)`."""
    if not candidate_trace:
        return [], False
    first = candidate_trace[0]
    if isinstance(first, (list, tuple)):
        out: list[_CandEvent] = []
        pos = 0
        has_turns = True
        for t_idx, batch in enumerate(candidate_trace):
            for ev in batch:  # type: ignore[union-attr]
                out.append(_CandEvent(pos=pos, turn=t_idx, raw=dict(ev)))  # type: ignore[arg-type]
                pos += 1
        return out, has_turns

    out = []
    has_explicit_turns = any(
        isinstance(ev, Mapping) and ("turn" in ev or "batch" in ev)
        for ev in candidate_trace
    )
    for pos, ev in enumerate(candidate_trace):
        d = dict(ev)  # type: ignore[arg-type]
        turn = int(d["turn"]) if "turn" in d else (int(d["batch"]) if "batch" in d else pos)
        out.append(_CandEvent(pos=pos, turn=turn, raw=d))
    return out, has_explicit_turns


def _edge_satisfied(
    u_cand: _CandEvent,
    v_cand: _CandEvent,
    *,
    has_turns: bool,
    same_turn_ordered: bool,
) -> tuple[bool, str]:
    if has_turns and not same_turn_ordered:
        if u_cand.turn < v_cand.turn:
            return True, ""
        if u_cand.turn == v_cand.turn:
            return False, "same_parallel_turn"
        return False, "reversed_order"
    if u_cand.pos < v_cand.pos:
        return True, ""
    return False, "reversed_order"


def _check_mutex_exclusion(
    dag: CausalDAG,
    mapping: Mapping[str, int],
    cands: Sequence[_CandEvent],
    *,
    has_turns: bool,
    same_turn_ordered: bool,
) -> list[CausalViolation]:
    """Strictly verify zero overlapping or same-turn parallel critical sections on the same mutex."""
    violations: list[CausalViolation] = []
    by_lock: dict[str, list[CriticalSection]] = {}
    for cs in dag.critical_sections:
        by_lock.setdefault(cs.lock, []).append(cs)

    for lock_name, sections in by_lock.items():
        intervals: list[tuple[CriticalSection, _CandEvent, _CandEvent]] = []
        for cs in sections:
            if cs.acquire_id not in mapping or cs.release_id not in mapping:
                continue
            acq = cands[mapping[cs.acquire_id]]
            rel = cands[mapping[cs.release_id]]
            ok, reason = _edge_satisfied(acq, rel, has_turns=has_turns, same_turn_ordered=same_turn_ordered)
            if not ok:
                violations.append(
                    CausalViolation(
                        code="MUTEX_ACQUIRE_AFTER_RELEASE" if reason == "reversed_order" else "PARALLEL_MUTEX_ACQUIRE_RELEASE",
                        message=(
                            f"Mutex '{lock_name}' critical section '{cs.cs_id}': acquire '{cs.acquire_id}' "
                            f"(pos={acq.pos}, turn={acq.turn}) must strictly precede release '{cs.release_id}' "
                            f"(pos={rel.pos}, turn={rel.turn}) [{reason}]"
                        ),
                        edge=(cs.acquire_id, cs.release_id),
                        kind="lock",
                        lock=lock_name,
                        details={"cs_id": cs.cs_id, "reason": reason},
                    )
                )
                continue
            intervals.append((cs, acq, rel))

        # Check every pair of critical sections on the same lock for overlap / interleaving / same-turn contention
        for i in range(len(intervals)):
            cs_a, acq_a, rel_a = intervals[i]
            for j in range(i + 1, len(intervals)):
                cs_b, acq_b, rel_b = intervals[j]
                if has_turns and not same_turn_ordered:
                    # Either A completes strictly before B acquires (rel_a.turn < acq_b.turn)
                    # OR B completes strictly before A acquires (rel_b.turn < acq_a.turn)
                    a_before_b = rel_a.turn < acq_b.turn
                    b_before_a = rel_b.turn < acq_a.turn
                    if not (a_before_b or b_before_a):
                        same_turn_acq = acq_a.turn == acq_b.turn
                        code = "PARALLEL_MUTEX_CONTENTION" if same_turn_acq else "MUTEX_INTERLEAVING"
                        violations.append(
                            CausalViolation(
                                code=code,
                                message=(
                                    f"Mutex '{lock_name}' violation: critical sections '{cs_a.cs_id}' "
                                    f"(turns {acq_a.turn}..{rel_a.turn}) and '{cs_b.cs_id}' "
                                    f"(turns {acq_b.turn}..{rel_b.turn}) overlap or contend in the same parallel turn"
                                ),
                                kind="lock",
                                lock=lock_name,
                                details={
                                    "cs_a": cs_a.cs_id,
                                    "cs_b": cs_b.cs_id,
                                    "a_turns": [acq_a.turn, rel_a.turn],
                                    "b_turns": [acq_b.turn, rel_b.turn],
                                },
                            )
                        )
                else:
                    a_before_b = rel_a.pos < acq_b.pos
                    b_before_a = rel_b.pos < acq_a.pos
                    if not (a_before_b or b_before_a):
                        violations.append(
                            CausalViolation(
                                code="MUTEX_INTERLEAVING",
                                message=(
                                    f"Mutex '{lock_name}' interleaving: critical section '{cs_a.cs_id}' "
                                    f"(pos {acq_a.pos}..{rel_a.pos}) overlaps with '{cs_b.cs_id}' "
                                    f"(pos {acq_b.pos}..{rel_b.pos})"
                                ),
                                kind="lock",
                                lock=lock_name,
                                details={
                                    "cs_a": cs_a.cs_id,
                                    "cs_b": cs_b.cs_id,
                                    "a_span": [acq_a.pos, rel_a.pos],
                                    "b_span": [acq_b.pos, rel_b.pos],
                                },
                            )
                        )
    return violations


def _check_all_edges(
    dag: CausalDAG,
    mapping: Mapping[str, int],
    cands: Sequence[_CandEvent],
    *,
    has_turns: bool,
    same_turn_ordered: bool,
) -> list[CausalViolation]:
    violations: list[CausalViolation] = []
    for edge in dag.edges:
        if edge.src not in mapping or edge.dst not in mapping:
            continue
        u = cands[mapping[edge.src]]
        v = cands[mapping[edge.dst]]
        ok, reason = _edge_satisfied(u, v, has_turns=has_turns, same_turn_ordered=same_turn_ordered)
        if not ok:
            if reason == "same_parallel_turn":
                code = "PARALLEL_CAUSAL_VIOLATION"
            elif edge.kind == "barrier":
                code = "BARRIER_PHASE_VIOLATION"
            elif edge.kind in ("channel_send_recv", "channel_fifo"):
                code = "CHANNEL_CAUSAL_VIOLATION"
            elif edge.kind == "promise_chain":
                code = "PROMISE_CAUSAL_VIOLATION"
            elif edge.kind == "lock":
                code = "LOCK_ORDER_VIOLATION"
            else:
                code = "CAUSAL_ORDER_VIOLATION"

            src_ev = dag.events[edge.src]
            dst_ev = dag.events[edge.dst]
            violations.append(
                CausalViolation(
                    code=code,
                    message=(
                        f"Violated happens-before edge {edge.src} ({src_ev.operation}) -> "
                        f"{edge.dst} ({dst_ev.operation}) [kind={edge.kind}"
                        + (f", {edge.detail}" if edge.detail else "")
                        + f"]: got {edge.src} at (pos={u.pos}, turn={u.turn}) vs "
                        f"{edge.dst} at (pos={v.pos}, turn={v.turn}) ({reason})"
                    ),
                    edge=(edge.src, edge.dst),
                    kind=edge.kind,
                    lock=src_ev.lock or dst_ev.lock,
                    barrier=src_ev.barrier or dst_ev.barrier,
                    channel=src_ev.channel or dst_ev.channel,
                    promise=src_ev.promise_id or (dst_ev.await_of[0] if dst_ev.await_of else None),
                    details={"reason": reason, "src_pos": u.pos, "dst_pos": v.pos, "src_turn": u.turn, "dst_turn": v.turn},
                )
            )
    return violations


def _find_valid_causal_matching(
    dag: CausalDAG,
    cands: Sequence[_CandEvent],
    compat: Mapping[str, list[int]],
    *,
    has_turns: bool,
    same_turn_ordered: bool,
    max_nodes: int = 50000,
) -> tuple[dict[str, int] | None, dict[str, int] | None]:
    """Search for a bijection `ref_id -> cand_idx` satisfying all causal edges and mutex exclusion.

    Returns `(valid_mapping, best_semantic_mapping)` so if no valid causal mapping exists we can
    still produce exact edge/lock diagnostics on the closest semantic matching.
    """
    ref_ids = list(dag.events.keys())
    # Order variables by fewest candidates first (MRV) for fast backtracking
    order = sorted(ref_ids, key=lambda eid: (len(compat[eid]), -len(dag.predecessors[eid]) - len(dag.successors[eid])))

    # Quick feasibility check: does ANY semantic matching exist (ignoring order)?
    # We'll also keep track of a fallback semantic-only bijection for diagnostics.
    used: set[int] = set()
    mapping: dict[str, int] = {}
    best_semantic: dict[str, int] | None = None
    visited = 0

    # Pre-index critical section lookup by event id
    cs_by_id: dict[str, list[CriticalSection]] = {eid: [] for eid in ref_ids}
    cs_by_lock: dict[str, list[CriticalSection]] = {}
    for cs in dag.critical_sections:
        cs_by_lock.setdefault(cs.lock, []).append(cs)
        for eid in cs.all_ids:
            cs_by_id[eid].append(cs)

    def _partial_consistent(eid: str, cidx: int) -> bool:
        c_ev = cands[cidx]
        # Check already-assigned predecessors
        for p in dag.predecessors[eid]:
            if p in mapping:
                ok, _ = _edge_satisfied(cands[mapping[p]], c_ev, has_turns=has_turns, same_turn_ordered=same_turn_ordered)
                if not ok:
                    return False
        # Check already-assigned successors
        for s in dag.successors[eid]:
            if s in mapping:
                ok, _ = _edge_satisfied(c_ev, cands[mapping[s]], has_turns=has_turns, same_turn_ordered=same_turn_ordered)
                if not ok:
                    return False
        # Check mutex mutual exclusion for any complete CS pair touching eid's lock
        for cs in cs_by_id.get(eid, ()):
            acq_idx = cidx if eid == cs.acquire_id else mapping.get(cs.acquire_id)
            rel_idx = cidx if eid == cs.release_id else mapping.get(cs.release_id)
            if acq_idx is None or rel_idx is None:
                continue
            acq_c, rel_c = cands[acq_idx], cands[rel_idx]
            ok, _ = _edge_satisfied(acq_c, rel_c, has_turns=has_turns, same_turn_ordered=same_turn_ordered)
            if not ok:
                return False
            for other in cs_by_lock.get(cs.lock, ()):
                if other.cs_id == cs.cs_id:
                    continue
                if other.acquire_id in mapping and other.release_id in mapping:
                    o_acq = cands[mapping[other.acquire_id]]
                    o_rel = cands[mapping[other.release_id]]
                    if has_turns and not same_turn_ordered:
                        if not (rel_c.turn < o_acq.turn or o_rel.turn < acq_c.turn):
                            return False
                    else:
                        if not (rel_c.pos < o_acq.pos or o_rel.pos < acq_c.pos):
                            return False
        return True

    def _dfs_strict(depth: int) -> bool:
        nonlocal visited
        if depth == len(order):
            return True
        if visited >= max_nodes:
            return False
        visited += 1
        eid = order[depth]
        for cidx in compat[eid]:
            if cidx in used:
                continue
            if not _partial_consistent(eid, cidx):
                continue
            used.add(cidx)
            mapping[eid] = cidx
            if _dfs_strict(depth + 1):
                return True
            del mapping[eid]
            used.remove(cidx)
        return False

    if _dfs_strict(0):
        return dict(mapping), dict(mapping)

    # Strict search failed -> find a semantic-only bijection (preferring fewest causal violations)
    # for crisp diagnostic reporting.
    used.clear()
    mapping.clear()
    sem_visited = 0

    def _dfs_semantic(depth: int) -> bool:
        nonlocal sem_visited, best_semantic
        if depth == len(order):
            best_semantic = dict(mapping)
            return True
        if sem_visited >= 15000:
            return False
        sem_visited += 1
        eid = order[depth]
        # Prefer candidate positions closest to expected order for natural diagnostics
        for cidx in compat[eid]:
            if cidx in used:
                continue
            used.add(cidx)
            mapping[eid] = cidx
            if _dfs_semantic(depth + 1):
                return True
            del mapping[eid]
            used.remove(cidx)
        return False

    _dfs_semantic(0)
    return None, best_semantic


def _compute_parallelism_metrics(
    dag: CausalDAG,
    cands: Sequence[_CandEvent],
    mapping: Mapping[str, int] | None,
    *,
    has_turns: bool,
) -> dict[str, Any]:
    turn_buckets: dict[int, list[_CandEvent]] = {}
    for c in cands:
        turn_buckets.setdefault(c.turn, []).append(c)
    total_turns = len(turn_buckets)
    parallel_turns = sum(1 for b in turn_buckets.values() if len(b) >= 2)
    parallel_events = sum(len(b) for b in turn_buckets.values() if len(b) >= 2)
    max_width = max((len(b) for b in turn_buckets.values()), default=0)

    indep = dag.independent_pairs()
    parallelized_pairs = 0
    if mapping and has_turns:
        for u, v in indep:
            if u in mapping and v in mapping and cands[mapping[u]].turn == cands[mapping[v]].turn:
                parallelized_pairs += 1

    return {
        "total_events": len(cands),
        "total_turns": total_turns,
        "parallel_turns": parallel_turns,
        "parallel_events": parallel_events,
        "max_parallel_width": max_width,
        "used_parallel_tool_calls": parallel_turns > 0,
        "independent_pairs_in_dag": len(indep),
        "parallelized_independent_pairs": parallelized_pairs,
        "parallelism_ratio": round(parallel_events / len(cands), 4) if cands else 0.0,
    }


# ===========================================================================
# Main Grading Entrypoint
# ===========================================================================


def grade_concurrent_trace(
    dag: CausalDAG,
    candidate_trace: Sequence[Mapping[str, Any]] | Sequence[Sequence[Mapping[str, Any]]],
    *,
    expected_world_state: Any = _UNSET,
    actual_world_state: Any = _UNSET,
    expected_return: Any = _UNSET,
    actual_return: Any = _UNSET,
    same_turn_ordered: bool = False,
    require_parallel_calls: bool = False,
    float_rel_tol: float = 0.0,
    float_abs_tol: float = 0.0,
    linearizability_checker: Callable[[list[dict[str, Any]]], tuple[bool, str]] | None = None,
) -> ConcurrencyGradeResult:
    """Grade an async/concurrent execution trace against a CausalDAG + final semantic state.

    - LENIENT on any topological linearization of independent events AND accepts
      independent operations issued in the same parallel tool-call turn!
    - STRICT on all causal happens-before edges, mutex exclusion, barrier phases,
      channel send->recv, promise chains, linearizability, final world state, and
      return values.
    """
    cands, has_turns = _normalize_candidate_trace(candidate_trace)
    violations: list[CausalViolation] = []

    world_ok = True
    def _semantic_world_equal(a: Any, b: Any) -> bool:
        if semantic_equal(a, b, float_rel_tol=float_rel_tol, float_abs_tol=float_abs_tol):
            return True
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            if len(a) != len(b) or set(a.keys()) != set(b.keys()):
                return False
            return all(_semantic_world_equal(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(_semantic_world_equal(x, y) for x, y in zip(a, b))
        return _http_bodies_match(a, b)

    if expected_world_state is not _UNSET:
        if actual_world_state is _UNSET or not _semantic_world_equal(actual_world_state, expected_world_state):
            world_ok = False
            violations.append(
                CausalViolation(
                    code="WORLD_STATE_MISMATCH",
                    message="Final semantic world state does not match expected world state",
                    details={"expected": expected_world_state, "actual": None if actual_world_state is _UNSET else actual_world_state},
                )
            )

    ret_ok = True
    if expected_return is not _UNSET:
        if actual_return is _UNSET or not _semantic_world_equal(actual_return, expected_return):
            ret_ok = False
            violations.append(
                CausalViolation(
                    code="RETURN_VALUE_MISMATCH",
                    message="Return value does not match expected return value",
                    details={"expected": expected_return, "actual": None if actual_return is _UNSET else actual_return},
                )
            )

    n_exp = len(dag.events)
    n_act = len(cands)
    if n_act != n_exp:
        violations.append(
            CausalViolation(
                code="EVENT_COUNT_MISMATCH",
                message=f"Expected {n_exp} causal events, observed {n_act}",
                details={"expected_count": n_exp, "actual_count": n_act},
            )
        )
        par = _compute_parallelism_metrics(dag, cands, None, has_turns=has_turns)
        return ConcurrencyGradeResult(
            passed=False,
            score=0.0,
            violations=violations,
            world_state_ok=world_ok,
            return_value_ok=ret_ok,
            parallelism=par,
        )

    # Build semantic compatibility lists
    compat: dict[str, list[int]] = {}
    unmatched_refs: list[str] = []
    for eid, ev in dag.events.items():
        hits = [
            c.pos
            for c in cands
            if events_semantically_match(c.raw, ev, float_rel_tol=float_rel_tol, float_abs_tol=float_abs_tol)
        ]
        compat[eid] = hits
        if not hits:
            unmatched_refs.append(eid)

    if unmatched_refs:
        for eid in unmatched_refs:
            ev = dag.events[eid]
            violations.append(
                CausalViolation(
                    code="MISSING_SEMANTIC_EVENT",
                    message=f"No candidate event semantically matches expected event '{eid}' ({ev.operation})",
                    details={"event_id": eid, "operation": ev.operation, "arguments": ev.arguments},
                )
            )
        par = _compute_parallelism_metrics(dag, cands, None, has_turns=has_turns)
        return ConcurrencyGradeResult(
            passed=False,
            score=0.0,
            violations=violations,
            world_state_ok=world_ok,
            return_value_ok=ret_ok,
            parallelism=par,
        )

    valid_map, best_sem = _find_valid_causal_matching(
        dag, cands, compat, has_turns=has_turns, same_turn_ordered=same_turn_ordered
    )

    if valid_map is None:
        if best_sem is None:
            violations.append(
                CausalViolation(
                    code="SEMANTIC_MULTISET_MISMATCH",
                    message="Candidate events cannot be bijectively matched to expected events (duplicate/missing multiset mismatch)",
                )
            )
        else:
            edge_viols = _check_all_edges(dag, best_sem, cands, has_turns=has_turns, same_turn_ordered=same_turn_ordered)
            mutex_viols = _check_mutex_exclusion(dag, best_sem, cands, has_turns=has_turns, same_turn_ordered=same_turn_ordered)
            violations.extend(edge_viols)
            violations.extend(mutex_viols)
            if not edge_viols and not mutex_viols:
                violations.append(
                    CausalViolation(
                        code="CAUSAL_MATCH_UNSATISFIABLE",
                        message="No valid causal bijection satisfies all happens-before edges and mutex invariants simultaneously",
                    )
                )
        par = _compute_parallelism_metrics(dag, cands, best_sem, has_turns=has_turns)
        return ConcurrencyGradeResult(
            passed=False,
            score=0.0,
            violations=violations,
            matched_mapping=best_sem or {},
            world_state_ok=world_ok,
            return_value_ok=ret_ok,
            parallelism=par,
        )

    # Double-check mutex + edges explicitly on valid_map (defense in depth)
    violations.extend(_check_all_edges(dag, valid_map, cands, has_turns=has_turns, same_turn_ordered=same_turn_ordered))
    violations.extend(_check_mutex_exclusion(dag, valid_map, cands, has_turns=has_turns, same_turn_ordered=same_turn_ordered))

    # Optional linearizability oracle over the realized execution order
    if linearizability_checker is not None:
        ordered_events = [c.raw for c in cands]
        lin_ok, lin_diag = linearizability_checker(ordered_events)
        if not lin_ok:
            violations.append(
                CausalViolation(
                    code="LINEARIZABILITY_VIOLATION",
                    message=f"Linearizability invariant failed: {lin_diag}",
                    kind="linearizability",
                )
            )

    par = _compute_parallelism_metrics(dag, cands, valid_map, has_turns=has_turns)
    if require_parallel_calls and par["independent_pairs_in_dag"] > 0 and not par["used_parallel_tool_calls"]:
        violations.append(
            CausalViolation(
                code="MISSING_PARALLEL_TOOL_CALLS",
                message=(
                    f"Trace has {par['independent_pairs_in_dag']} independent concurrent pairs "
                    "but issued 0 parallel tool-call turns"
                ),
            )
        )

    passed = len(violations) == 0
    return ConcurrencyGradeResult(
        passed=passed,
        score=1.0 if passed else 0.0,
        violations=violations,
        matched_mapping=valid_map,
        world_state_ok=world_ok,
        return_value_ok=ret_ok,
        parallelism=par,
    )


def grade_messages_against_causal_dag(
    dag: CausalDAG,
    messages: Sequence[Mapping[str, Any]],
    *,
    expected_world_state: Any = _UNSET,
    actual_world_state: Any = _UNSET,
    expected_return: Any = _UNSET,
    actual_return: Any = _UNSET,
    require_parallel_calls: bool = False,
    linearizability_checker: Callable[[list[dict[str, Any]]], tuple[bool, str]] | None = None,
    ignore_exploratory_ops: bool = True,
) -> ConcurrencyGradeResult:
    """Convenience wrapper: extract parallel `<tool_call>` turns from LLM messages and grade."""
    dag_ops = {ev.operation for ev in dag.events.values()}
    ignored = (_DEFAULT_EXPLORATORY_OPS - dag_ops) if ignore_exploratory_ops else frozenset()
    turns = extract_parallel_trace_from_messages(messages, ignored_operations=ignored)
    return grade_concurrent_trace(
        dag,
        turns,
        expected_world_state=expected_world_state,
        actual_world_state=actual_world_state,
        expected_return=expected_return,
        actual_return=actual_return,
        same_turn_ordered=False,
        require_parallel_calls=require_parallel_calls,
        linearizability_checker=linearizability_checker,
    )


__all__ = [
    "CausalDAG",
    "CausalEdge",
    "CausalEvent",
    "CausalViolation",
    "ConcurrencyGradeResult",
    "CriticalSection",
    "build_causal_concurrency_dag",
    "canonicalize_op",
    "events_semantically_match",
    "extract_parallel_trace_from_messages",
    "grade_concurrent_trace",
    "grade_messages_against_causal_dag",
    "semantic_equal",
]
