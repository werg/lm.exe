"""Capture v3 Extensions — Actor Lifecycle, Explicit Sync Edges, Visibility Predicates, Durability Barriers, and Semantic Telemetry.

Builds directly on ``capture_v2`` and ``causal_dag`` to close the five observability gaps
for multi-actor, async, replicated, and crash-recovery systems workloads:

  1. Canonical logical actor & resource identities (``p0``, ``p1``, ``c0``, ``tx0``, ``req0``)
     plus process lifecycle (``proc.spawn``, ``proc.exit``, ``proc.wait``), pipe EOF,
     correlated TCP exchanges, and ``status="cancelled"`` distinct from ``"rejected"``/``"fulfilled"``.
  2. Explicit cross-actor synchronization edges (``sync_edges``) and visibility predicates
     (``grade_visibility_predicates``) for multi-session DB isolation & async event loops.
  3. Durability boundaries (``fs.fsync``, ``fs.fdatasync``, ``fs.sync_dir``) and two-stage
     crash/replication grading (``pre_crash_visible_world`` vs ``post_reopen_durable_world``
     vs ``replica_worlds``).
  4. Correlated semantic-boundary telemetry (``SemanticTelemetryChannel``) kept cleanly
     separate from the strict OS effect DAG so compiler/DB/solver/media diagnostics can be
     cross-checked against OS reality without introducing trace brittleness.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

from .causal_dag import build_causal_dag, grade_causal_effect_trace
from .effects_v2 import compare_db_snapshots


# ---------------------------------------------------------------------------
# 1. Deterministic Canonical Logical Identity Mapper (2x-Determinism Safe)
# ---------------------------------------------------------------------------


class LogicalActorMapper:
    """Maps volatile OS PIDs, FDs, connections, transactions, and requests to deterministic logical IDs.

    First-seen assignment guarantees that two runs of the same program receive identical
    logical IDs (``p0``, ``p1``, ``c0``, ``tx0``, ``req0``) regardless of kernel PID/FD values.
    """

    def __init__(self) -> None:
        self._maps: dict[str, dict[Any, str]] = {}

    def map_id(self, prefix: str, raw_id: Any) -> str:
        bucket = self._maps.setdefault(prefix, {})
        if raw_id not in bucket:
            bucket[raw_id] = f"{prefix}{len(bucket)}"
        return bucket[raw_id]

    def pid(self, raw_pid: int | str) -> str:
        return self.map_id("p", int(raw_pid))

    def conn(self, raw_conn: Any) -> str:
        return self.map_id("c", raw_conn)

    def tx(self, raw_tx: Any) -> str:
        return self.map_id("tx", raw_tx)

    def req(self, raw_req: Any) -> str:
        return self.map_id("req", raw_req)

    def snapshot(self) -> dict[str, dict[str, str]]:
        return {k: {str(rk): rv for rk, rv in v.items()} for k, v in self._maps.items()}


# ---------------------------------------------------------------------------
# 2. Strace Process Lifecycle & Durability Boundary Parser
# ---------------------------------------------------------------------------

_STRACE_PREFIX_RE = re.compile(
    r"^(?:\[pid\s+(?P<bpid>\d+)\]|(?P<pid>\d+))\s+(?P<ts>\d+\.\d+)\s+(?P<body>.*)$"
)
_STRACE_EXIT_RE = re.compile(r"^\+\+\+\s+exited with\s+(\d+)\s+\+\+\+$")
_STRACE_KILLED_RE = re.compile(r"^\+\+\+\s+killed by\s+([A-Z0-9_]+)(?:\s+\(core dumped\))?\s+\+\+\+$")
_STRACE_WAIT_RE = re.compile(
    r"^(?:wait4|waitpid)\([^)]*\)\s*=\s*(\d+)"
)
_STRACE_CLONE_RE = re.compile(
    r"^(?:clone|clone3|fork|vfork)\(.*\)\s*=\s*(\d+)"
)
_STRACE_FSYNC_RE = re.compile(
    r"^(fsync|fdatasync|sync_file_range)\((\d+)(?:<([^>]*)>)?[^)]*\)\s*=\s*(-?\d+)(?:\s+([A-Z][A-Z0-9_]+))?"
)


def _norm_ws_rel(raw_path: str, workspace_dir: Path) -> str | None:
    if not raw_path:
        return None
    try:
        ws_real = os.path.realpath(str(workspace_dir))
        p_real = os.path.realpath(raw_path)
        if p_real == ws_real:
            return "."
        prefix = ws_real.rstrip(os.sep) + os.sep
        if p_real.startswith(prefix):
            return p_real[len(prefix) :].replace(os.sep, "/")
    except OSError:
        pass
    return None


def parse_strace_process_lifecycle_and_durability(
    strace_log_text: str,
    workspace_dir: Path,
    *,
    mapper: LogicalActorMapper | None = None,
) -> dict[str, Any]:
    """Extract canonicalized process lifecycle, durability syncs, and explicit sync edges from `strace -f -y -ttt`.

    Returns:
      ``{
          "lifecycle_events": [...],   # proc.spawn, proc.exit, proc.wait with logical actor IDs
          "durability_events": [...],  # fs.fsync, fs.fdatasync, fs.sync_dir scoped to workspace
          "sync_edges": [(u, v), ...], # inferred child-exit -> parent-wait edges within lifecycle_events
          "actor_map": {...},
      }``
    """
    actor_map = mapper if mapper is not None else LogicalActorMapper()
    lifecycle_events: list[dict[str, Any]] = []
    durability_events: list[dict[str, Any]] = []
    exit_index_by_raw_pid: dict[int, int] = {}
    spawn_index_by_child_pid: dict[int, int] = {}
    sync_edges: list[tuple[int, int]] = []

    for raw_line in strace_log_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        mp = _STRACE_PREFIX_RE.match(line)
        if not mp:
            continue
        raw_pid = int(mp.group("bpid") or mp.group("pid"))
        ts = float(mp.group("ts"))
        body = mp.group("body").strip()
        actor = actor_map.pid(raw_pid)

        m_exit = _STRACE_EXIT_RE.match(body)
        if m_exit:
            code = int(m_exit.group(1))
            idx = len(lifecycle_events)
            ev: dict[str, Any] = {
                "ts": ts,
                "actor": actor,
                "operation": "proc.exit",
                "arguments": [],
                "status": "fulfilled" if code == 0 else "rejected",
                "result": {"exitCode": code},
            }
            if raw_pid in spawn_index_by_child_pid:
                sync_edges.append((spawn_index_by_child_pid[raw_pid], idx))
            lifecycle_events.append(ev)
            exit_index_by_raw_pid[raw_pid] = idx
            continue

        m_kill = _STRACE_KILLED_RE.match(body)
        if m_kill:
            sig = m_kill.group(1)
            idx = len(lifecycle_events)
            ev = {
                "ts": ts,
                "actor": actor,
                "operation": "proc.exit",
                "arguments": [],
                "status": "cancelled" if sig in ("SIGINT", "SIGTERM") else "rejected",
                "result": {"signal": sig},
            }
            if raw_pid in spawn_index_by_child_pid:
                sync_edges.append((spawn_index_by_child_pid[raw_pid], idx))
            lifecycle_events.append(ev)
            exit_index_by_raw_pid[raw_pid] = idx
            continue

        m_clone = _STRACE_CLONE_RE.match(body)
        if m_clone:
            child_raw_pid = int(m_clone.group(1))
            child_actor = actor_map.pid(child_raw_pid)
            idx = len(lifecycle_events)
            lifecycle_events.append(
                {
                    "ts": ts,
                    "actor": actor,
                    "handle": child_actor,
                    "operation": "proc.spawn",
                    "arguments": [{"childActor": child_actor}],
                    "status": "fulfilled",
                    "result": {"childActor": child_actor},
                }
            )
            spawn_index_by_child_pid[child_raw_pid] = idx
            continue

        m_wait = _STRACE_WAIT_RE.match(body)
        if m_wait:
            reaped_raw_pid = int(m_wait.group(1))
            if reaped_raw_pid > 0:
                child_actor = actor_map.pid(reaped_raw_pid)
                idx = len(lifecycle_events)
                lifecycle_events.append(
                    {
                        "ts": ts,
                        "actor": actor,
                        "handle": child_actor,
                        "operation": "proc.wait",
                        "arguments": [{"childActor": child_actor}],
                        "status": "fulfilled",
                        "result": {"reapedActor": child_actor},
                    }
                )
                if reaped_raw_pid in exit_index_by_raw_pid:
                    sync_edges.append((exit_index_by_raw_pid[reaped_raw_pid], idx))
            continue

        m_fsync = _STRACE_FSYNC_RE.match(body)
        if m_fsync:
            sc_name = m_fsync.group(1)
            raw_path = m_fsync.group(3) or ""
            ret = int(m_fsync.group(4))
            errno = m_fsync.group(5)
            rel = _norm_ws_rel(raw_path, workspace_dir)
            if rel is not None:
                is_dir = False
                try:
                    is_dir = Path(raw_path).is_dir()
                except OSError:
                    pass
                op = "fs.sync_dir" if is_dir else (
                    "fs.fdatasync" if sc_name == "fdatasync" else "fs.fsync"
                )
                d_ev: dict[str, Any] = {
                    "ts": ts,
                    "actor": actor,
                    "operation": op,
                    "arguments": [{"path": rel}],
                    "status": "fulfilled" if ret == 0 else "rejected",
                }
                if ret != 0 and errno:
                    d_ev["result"] = {"code": errno}
                else:
                    d_ev["result"] = {"synced": True}
                durability_events.append(d_ev)

    return {
        "lifecycle_events": lifecycle_events,
        "durability_events": durability_events,
        "sync_edges": sorted(set(sync_edges)),
        "actor_map": actor_map.snapshot(),
    }


def correlate_tcp_transcript_into_effects(
    tcp_transcript: Sequence[Mapping[str, Any]],
    *,
    actor: str = "p0",
    mapper: LogicalActorMapper | None = None,
) -> list[dict[str, Any]]:
    """Convert raw `LoopbackTcpProxy` transcript entries into canonical logical-handle `net.tcp.*` effects."""
    actor_map = mapper if mapper is not None else LogicalActorMapper()
    out: list[dict[str, Any]] = []
    for idx, entry in enumerate(tcp_transcript):
        raw_conn = entry.get("connId", entry.get("conn_id", 0))
        handle = actor_map.conn(raw_conn)
        ev_type = str(entry.get("event") or "exchange")
        recv_b64 = entry.get("receivedBase64")
        sent_b64 = entry.get("sentBase64")
        recv_bytes = base64.b64decode(recv_b64) if isinstance(recv_b64, str) else b""
        sent_bytes = base64.b64decode(sent_b64) if isinstance(sent_b64, str) else b""
        status = str(entry.get("status") or ("cancelled" if "cancel" in ev_type or "abort" in ev_type else "fulfilled"))
        out.append(
            {
                "actor": actor,
                "handle": handle,
                "operation": f"net.tcp.{ev_type}",
                "arguments": [
                    {
                        "step": int(entry.get("step", idx)),
                        "sentByteLength": len(recv_bytes),
                        "sentSha256": hashlib.sha256(recv_bytes).hexdigest()[:16],
                    }
                ],
                "status": status,
                "result": {
                    "receivedByteLength": len(sent_bytes),
                    "receivedSha256": hashlib.sha256(sent_bytes).hexdigest()[:16],
                },
            }
        )
    return out


# ---------------------------------------------------------------------------
# 3. Durability Barrier & Two-Stage Crash/Replication Grading
# ---------------------------------------------------------------------------


def check_durability_barrier(
    effects: Sequence[Mapping[str, Any]],
    target_path: str,
    *,
    temp_path: str | None = None,
    parent_dir: str = ".",
    require_file_sync: bool = True,
    require_rename: bool = False,
    require_dir_sync: bool = False,
) -> dict[str, Any]:
    """Verify durability barrier ordering (write -> fsync/fdatasync -> rename -> dir_fsync) without brittle call counts."""
    write_path = temp_path or target_path
    write_idx: int | None = None
    sync_idx: int | None = None
    rename_idx: int | None = None
    dir_sync_idx: int | None = None

    for i, eff in enumerate(effects):
        op = str(eff.get("operation") or "")
        status = str(eff.get("status") or "fulfilled")
        if status != "fulfilled":
            continue
        args = eff.get("arguments") or []
        a0 = args[0] if (args and isinstance(args[0], Mapping)) else {}
        p = str(a0.get("path") or "")

        if op in ("fs.writeText", "fs.writeBytes") and p == write_path:
            write_idx = i
        elif op in ("fs.fsync", "fs.fdatasync") and p in (write_path, target_path):
            if write_idx is not None and i > write_idx and sync_idx is None:
                sync_idx = i
        elif op == "fs.rename" and str(a0.get("dst") or "") == target_path:
            if temp_path is None or str(a0.get("src") or "") == temp_path:
                rename_idx = i
        elif op == "fs.sync_dir" and p == parent_dir:
            anchor = rename_idx if (require_rename and rename_idx is not None) else (sync_idx if sync_idx is not None else write_idx)
            if anchor is not None and i > anchor and dir_sync_idx is None:
                dir_sync_idx = i

    failures: list[str] = []
    if write_idx is None:
        failures.append(f"missing_write:{write_path}")
    if require_file_sync and sync_idx is None:
        failures.append(f"missing_file_sync_after_write:{write_path}")
    if require_rename:
        if rename_idx is None:
            failures.append(f"missing_atomic_rename_to:{target_path}")
        elif require_file_sync and sync_idx is not None and rename_idx < sync_idx:
            failures.append(f"rename_before_file_sync:{rename_idx}<{sync_idx}")
    if require_dir_sync and dir_sync_idx is None:
        failures.append(f"missing_dir_sync_after_barrier:{parent_dir}")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "indices": {
            "write": write_idx,
            "file_sync": sync_idx,
            "rename": rename_idx,
            "dir_sync": dir_sync_idx,
        },
    }


def grade_durability_episode(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    ignore_db_row_order: bool = True,
) -> dict[str, Any]:
    """Grade pre-crash visible state, post-reopen durable state, replica states, and durability barriers separately."""
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    failures: list[str] = []

    for stage_key in ("pre_crash_visible_world", "post_reopen_durable_world"):
        if stage_key not in expected:
            continue
        exp_w = expected[stage_key]
        act_w = actual.get(stage_key)
        if not isinstance(exp_w, Mapping) or not isinstance(act_w, Mapping):
            checks[stage_key] = False
            failures.append(f"missing_stage:{stage_key}")
            continue
        stage_ok = True
        stage_diffs: list[Any] = []
        if "db" in exp_w:
            db_cmp = compare_db_snapshots(
                act_w.get("db") or {},
                exp_w["db"],
                ignore_row_order=ignore_db_row_order,
            )
            if not db_cmp["passed"]:
                stage_ok = False
                stage_diffs.append({"db": db_cmp["diffs"]})
        if "fs" in exp_w and act_w.get("fs") != exp_w["fs"]:
            stage_ok = False
            stage_diffs.append({"fs": "mismatch"})
        checks[stage_key] = stage_ok
        details[stage_key] = {"passed": stage_ok, "diffs": stage_diffs}
        if not stage_ok:
            failures.append(f"{stage_key}:{stage_diffs}")

    if "replica_worlds" in expected:
        exp_reps = expected["replica_worlds"] or {}
        act_reps = actual.get("replica_worlds") or {}
        rep_ok = True
        rep_diffs: dict[str, Any] = {}
        for rep_id in sorted(set(exp_reps) | set(act_reps)):
            if rep_id not in act_reps:
                rep_ok = False
                rep_diffs[rep_id] = "missing_replica"
            elif rep_id not in exp_reps:
                rep_ok = False
                rep_diffs[rep_id] = "unexpected_replica"
            else:
                cmp_r = compare_db_snapshots(
                    act_reps[rep_id],
                    exp_reps[rep_id],
                    ignore_row_order=ignore_db_row_order,
                )
                if not cmp_r["passed"]:
                    rep_ok = False
                    rep_diffs[rep_id] = cmp_r["diffs"]
        checks["replica_worlds"] = rep_ok
        details["replica_worlds"] = {"passed": rep_ok, "diffs": rep_diffs}
        if not rep_ok:
            failures.append(f"replica_worlds:{rep_diffs}")

    if "durability_barriers" in expected:
        act_effects = list(actual.get("effects") or [])
        barrier_results: list[dict[str, Any]] = []
        barriers_ok = True
        for bspec in expected["durability_barriers"]:
            bres = check_durability_barrier(
                act_effects,
                str(bspec["target_path"]),
                temp_path=bspec.get("temp_path"),
                parent_dir=str(bspec.get("parent_dir", ".")),
                require_file_sync=bool(bspec.get("require_file_sync", True)),
                require_rename=bool(bspec.get("require_rename", False)),
                require_dir_sync=bool(bspec.get("require_dir_sync", False)),
            )
            barrier_results.append(bres)
            if not bres["passed"]:
                barriers_ok = False
                failures.append(f"durability_barrier:{bspec['target_path']}:{bres['failures']}")
        checks["durability_barriers"] = barriers_ok
        details["durability_barriers"] = barrier_results

    total = len(checks)
    passed_cnt = sum(1 for v in checks.values() if v)
    return {
        "passed": total > 0 and passed_cnt == total,
        "score": round(passed_cnt / total, 4) if total else 0.0,
        "checks": checks,
        "details": details,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# 4. Multi-Session Visibility Predicate Grader (Concurrency / DB Isolation)
# ---------------------------------------------------------------------------


def grade_visibility_predicates(
    observations: Sequence[Mapping[str, Any]],
    predicates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Grade multi-actor, multi-attempt visibility invariants ("who could see what, on which attempt, and when").

    Each observation is ``{
        "actor": str,
        "step": str,
        "value": Any,
        "error": str | None,
        "attempt_id": int | str,          # optional: preserves repeated attempts at the same (actor, step)!
        "logical_op_id": str,             # optional: stable logical operation ID across retries
        "ack_status": str,                # optional: e.g. "acked", "lost", "unacked", "nacked"
        "committed_evidence": Any,        # optional: independent evidence of durable commit
    }``.
    Each predicate is ``{
        "name": str,
        "actor": str,
        "step": str,
        "attempt_id": int | str,          # optional: grade a specific attempt (never erased by later retries!)
        "logical_op_id": str,             # optional: filter observations by logical_op_id
        "allowed_values": [...],          # optional: value must equal one of these legal outcomes
        "forbidden_values": [...],        # optional: value must NOT equal any of these (e.g. dirty read!)
        "expect_error_contains": str,     # optional: e.g. "could not serialize access" / "deadlock"
        "must_succeed": bool,             # optional: error must be None
        "expect_ack_status": str,         # optional: exact ack_status match
        "expect_committed_evidence": Any, # optional: bool or dict subset match on committed_evidence
        "min_attempts": int,              # optional: minimum recorded attempts at (actor, step)
        "max_attempts": int,              # optional: maximum recorded attempts at (actor, step)
    }``.
    """
    obs_history_by_key: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for obs in observations:
        k = (str(obs.get("actor") or ""), str(obs.get("step") or ""))
        obs_history_by_key.setdefault(k, []).append(obs)

    checks: dict[str, bool] = {}
    failures: list[str] = []
    for idx, pred in enumerate(predicates):
        name = str(pred.get("name") or f"pred_{idx}")
        key = (str(pred.get("actor") or ""), str(pred.get("step") or ""))
        history = list(obs_history_by_key.get(key) or [])
        if "logical_op_id" in pred and pred["logical_op_id"] is not None:
            want_op = str(pred["logical_op_id"])
            history = [o for o in history if str(o.get("logical_op_id") or "") == want_op]

        if not history:
            checks[name] = False
            failures.append(f"{name}:missing_observation:{key}")
            continue

        ok = True
        if "min_attempts" in pred and len(history) < int(pred["min_attempts"]):
            ok = False
            failures.append(f"{name}:attempts_{len(history)}_below_min_{pred['min_attempts']}")
        if "max_attempts" in pred and len(history) > int(pred["max_attempts"]):
            ok = False
            failures.append(f"{name}:attempts_{len(history)}_above_max_{pred['max_attempts']}")

        obs: Mapping[str, Any] | None = None
        if "attempt_id" in pred and pred["attempt_id"] is not None:
            want_att = str(pred["attempt_id"])
            for o in history:
                if str(o.get("attempt_id")) == want_att:
                    obs = o
                    break
            if obs is None:
                checks[name] = False
                failures.append(f"{name}:missing_attempt:{key}:attempt_id={want_att}")
                continue
        else:
            obs = history[-1]

        err_txt = obs.get("error")
        val = obs.get("value")

        if pred.get("must_succeed") and err_txt:
            ok = False
            failures.append(f"{name}:unexpected_error:{err_txt}")
        if "expect_error_contains" in pred:
            needle = str(pred["expect_error_contains"]).lower()
            if not err_txt or needle not in str(err_txt).lower():
                ok = False
                failures.append(f"{name}:expected_error_containing:{needle!r}:got:{err_txt!r}")
        if "allowed_values" in pred:
            allowed = list(pred["allowed_values"])
            if val not in allowed:
                ok = False
                failures.append(f"{name}:value_{val!r}_not_in_allowed_{allowed!r}")
        if "forbidden_values" in pred:
            forbidden = list(pred["forbidden_values"])
            if val in forbidden:
                ok = False
                failures.append(f"{name}:forbidden_value_observed:{val!r}")
        if "expect_ack_status" in pred:
            if str(obs.get("ack_status") or "") != str(pred["expect_ack_status"]):
                ok = False
                failures.append(
                    f"{name}:ack_status_{obs.get('ack_status')!r}_!=_{pred['expect_ack_status']!r}"
                )
        if "expect_committed_evidence" in pred:
            exp_ev = pred["expect_committed_evidence"]
            act_ev = obs.get("committed_evidence")
            if isinstance(exp_ev, Mapping):
                if not isinstance(act_ev, Mapping) or not all(act_ev.get(k) == v for k, v in exp_ev.items()):
                    ok = False
                    failures.append(f"{name}:committed_evidence_mismatch:{act_ev!r}")
            elif act_ev != exp_ev:
                ok = False
                failures.append(f"{name}:committed_evidence_{act_ev!r}_!=_{exp_ev!r}")
        checks[name] = ok

    total = len(checks)
    passed_cnt = sum(1 for v in checks.values() if v)
    return {
        "passed": total > 0 and passed_cnt == total,
        "score": round(passed_cnt / total, 4) if total else 0.0,
        "checks": checks,
        "failures": failures,
        "attempt_counts": {f"{a}:{s}": len(h) for (a, s), h in sorted(obs_history_by_key.items())},
    }


class AttemptLedger:
    """Separately tracks logical operations, individual attempts, ack status, and independent committed effects."""

    def __init__(self) -> None:
        self._attempts: list[dict[str, Any]] = []
        self._effects: list[dict[str, Any]] = []

    def record_attempt(
        self,
        *,
        logical_op_id: str,
        attempt_id: int | str,
        actor: str = "p0",
        status: str = "fulfilled",
        ack_status: str = "acked",
        committed_evidence: Any = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "seq": len(self._attempts),
            "logical_op_id": str(logical_op_id),
            "attempt_id": attempt_id,
            "actor": str(actor),
            "status": str(status),
            "ack_status": str(ack_status),
            "committed_evidence": copy.deepcopy(committed_evidence),
            "error": error,
        }
        self._attempts.append(rec)
        return rec

    def record_external_effect(
        self,
        *,
        logical_op_id: str,
        attempt_id: int | str,
        effect_key: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        eff: dict[str, Any] = {
            "seq": len(self._effects),
            "logical_op_id": str(logical_op_id),
            "attempt_id": attempt_id,
            "effect_key": str(effect_key),
            "payload": copy.deepcopy(dict(payload)) if payload is not None else {},
        }
        self._effects.append(eff)
        return eff

    @property
    def attempts(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._attempts)

    @property
    def external_effects(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._effects)


def grade_attempt_idempotency(
    attempts: Sequence[Mapping[str, Any]],
    external_effects: Sequence[Mapping[str, Any]],
    expected_ops: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Grade attempt histories separately from external effects (proving exactly-once effects across retries).

    Each item in ``expected_ops`` is ``{
        "logical_op_id": str,
        "expected_effect_count": int,        # e.g. 1 (exactly once!) or 0 (bounded stop)
        "min_attempts": int,                 # optional: e.g. 2 when attempt 1 timed out & attempt 2 reconciled
        "require_failed_attempt": bool,      # optional: assert an earlier failure/unacked attempt stayed visible
        "final_ack_status": str,             # optional: e.g. "acked" or "stopped"
        "require_committed_evidence": bool,  # optional: assert independent committed_evidence == True on final
    }``.
    """
    att_by_op: dict[str, list[Mapping[str, Any]]] = {}
    for a in attempts:
        att_by_op.setdefault(str(a.get("logical_op_id") or ""), []).append(a)
    eff_by_op: dict[str, list[Mapping[str, Any]]] = {}
    for e in external_effects:
        eff_by_op.setdefault(str(e.get("logical_op_id") or ""), []).append(e)

    checks: dict[str, bool] = {}
    failures: list[str] = []
    for spec in expected_ops:
        op_id = str(spec["logical_op_id"])
        atts = att_by_op.get(op_id) or []
        effs = eff_by_op.get(op_id) or []
        ok = True

        exp_eff_cnt = int(spec.get("expected_effect_count", 1))
        if len(effs) != exp_eff_cnt:
            ok = False
            failures.append(f"{op_id}:external_effect_count_{len(effs)}_!=_{exp_eff_cnt}")

        min_att = int(spec.get("min_attempts", 1))
        if len(atts) < min_att:
            ok = False
            failures.append(f"{op_id}:attempts_{len(atts)}_below_min_{min_att}")

        if spec.get("require_failed_attempt"):
            has_fail = any(
                str(a.get("status") or "") in ("rejected", "timeout", "cancelled", "failed")
                or str(a.get("ack_status") or "") in ("lost", "unacked", "nacked")
                or bool(a.get("error"))
                for a in atts
            )
            if not has_fail:
                ok = False
                failures.append(f"{op_id}:missing_preserved_failed_or_unacked_attempt")

        if "final_ack_status" in spec:
            final_ack = str(atts[-1].get("ack_status") or "") if atts else ""
            if final_ack != str(spec["final_ack_status"]):
                ok = False
                failures.append(f"{op_id}:final_ack_{final_ack!r}_!=_{spec['final_ack_status']!r}")

        if "require_committed_evidence" in spec:
            want_ce = bool(spec["require_committed_evidence"])
            final_ce = bool(atts[-1].get("committed_evidence")) if atts else False
            if final_ce != want_ce:
                ok = False
                failures.append(f"{op_id}:final_committed_evidence_{final_ce}_!=_{want_ce}")

        checks[op_id] = ok

    total = len(checks)
    passed_cnt = sum(1 for v in checks.values() if v)
    return {
        "passed": total > 0 and passed_cnt == total,
        "score": round(passed_cnt / total, 4) if total else 0.0,
        "checks": checks,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# 5. Semantic-Boundary Telemetry Channel (Correlated Alongside OS Capture)
# ---------------------------------------------------------------------------


class SemanticTelemetryChannel:
    """Structured tool-level semantic event log correlated by logical actor & barrier/timestamp.

    Kept separate from strict OS `recorded_effects` so compiler pass diagnostics, DB session
    events, solver convergence reasons, and media bus messages enrich verification without
    causing brittle OS-trace mismatches.
    """

    def __init__(self) -> None:
        self._events: list[dict[str, Any]] = []

    def emit(
        self,
        *,
        domain: str,
        kind: str,
        actor: str = "p0",
        barrier: str | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        ev: dict[str, Any] = {
            "seq": len(self._events),
            "domain": str(domain),
            "kind": str(kind),
            "actor": str(actor),
        }
        if barrier is not None:
            ev["barrier"] = str(barrier)
        if payload is not None:
            ev["payload"] = copy.deepcopy(dict(payload))
        self._events.append(ev)
        return ev

    @property
    def events(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._events)


def correlate_os_and_semantic_events(
    os_effects: Sequence[Mapping[str, Any]],
    semantic_events: Sequence[Mapping[str, Any]],
    *,
    required_semantic_claims: Sequence[Mapping[str, Any]] | None = None,
    sync_edges: Iterable[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Correlate OS-captured effects with tool-level semantic boundary events and verify claims."""
    full_preds, minimal_edges = build_causal_dag(list(os_effects), sync_edges=sync_edges)
    by_actor: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for eff in os_effects:
        a = str(eff.get("actor") or "p0")
        by_actor.setdefault(a, {"os": [], "semantic": []})["os"].append(dict(eff))
    for sev in semantic_events:
        a = str(sev.get("actor") or "p0")
        by_actor.setdefault(a, {"os": [], "semantic": []})["semantic"].append(dict(sev))

    claim_checks: dict[str, bool] = {}
    failures: list[str] = []
    for idx, claim in enumerate(required_semantic_claims or ()):
        name = str(claim.get("name") or f"claim_{idx}")
        domain = claim.get("domain")
        kind = claim.get("kind")
        actor = claim.get("actor")
        payload_subset = claim.get("payload_subset") or {}
        matched = False
        for sev in semantic_events:
            if domain is not None and sev.get("domain") != domain:
                continue
            if kind is not None and sev.get("kind") != kind:
                continue
            if actor is not None and sev.get("actor") != actor:
                continue
            sp = sev.get("payload") or {}
            if all(sp.get(k) == v for k, v in payload_subset.items()):
                matched = True
                break
        claim_checks[name] = matched
        if not matched:
            failures.append(f"missing_semantic_claim:{name}")

    return {
        "passed": len(failures) == 0,
        "os_effect_count": len(os_effects),
        "semantic_event_count": len(semantic_events),
        "causal_dag_edges": minimal_edges,
        "actors": sorted(by_actor.keys()),
        "by_actor": by_actor,
        "claim_checks": claim_checks,
        "failures": failures,
    }


__all__ = [
    "AttemptLedger",
    "LogicalActorMapper",
    "SemanticTelemetryChannel",
    "check_durability_barrier",
    "correlate_os_and_semantic_events",
    "correlate_tcp_transcript_into_effects",
    "grade_attempt_idempotency",
    "grade_causal_effect_trace",
    "grade_durability_episode",
    "grade_visibility_predicates",
    "parse_strace_process_lifecycle_and_durability",
]
