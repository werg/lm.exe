"""Multi-Turn Online Interactive Environment for Causal Concurrency DAG tasks (`CausalConcurrencyEnv`).

Executes concurrent / parallel-batched `<tool_call>` turns against a live causal
partial-order DAG built via `tinker_js.causal_concurrency_grader.build_causal_concurrency_dag`.

Design contract:
  - Accepts one OR multiple `<tool_call>...</tool_call>` blocks in a single assistant turn
    (parallel batching of independent operations).
  - Returns one `{"role": obs_role, "name": op, "content": json}` observation message per
    tool call, matching the exact wire format of `causal_concurrency_grader` and `teacher.jsonl`.
  - Allows ANY valid topological linearization of independent operations; rejects out-of-order
    causal dependencies or unmatched operations with clean runtime errors (never leaking future
    gold arguments or answers).
  - On final submission (no `<tool_call>` blocks), extracts `return_value` and
    `final_world_state` and grades the full multi-turn trace strictly with
    `grade_messages_against_causal_dag`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import re
from typing import Any, Mapping

from tinker_js.causal_concurrency_grader import (
    CausalDAG,
    CausalEvent,
    _UNSET,
    build_causal_concurrency_dag,
    canonicalize_op,
    events_semantically_match,
    grade_messages_against_causal_dag,
)

KIND = "causal_concurrency_dag"

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

_CONTRACT_FOOTER = (
    "\n\nIssue concurrent host operations using one or more `<tool_call>` blocks per turn:\n"
    "<tool_call>\n"
    '{"name": "<operation>", "arguments": [...]}\n'
    "</tool_call>\n"
    "Batch independent operations in parallel in the same turn while strictly obeying all causal "
    "happens-before edges, mutex exclusion, FIFO channel ordering, and barrier phases. "
    'When all phases complete, emit a compact JSON object `{"return_value": ..., "final_world_state": ...}` '
    "with NO `<tool_call>`."
)


@dataclass
class CausalConcurrencyStepResult:
    turn: int
    is_tool_call: bool
    done: bool
    passed: bool
    reward: float
    tool_name: str | None = None
    tool_result: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    observation_message: dict[str, Any] | None = None
    observation_messages: list[dict[str, Any]] = field(default_factory=list)


def _extract_final_json_payload(text: str) -> dict[str, Any] | None:
    s = str(text or "").strip()
    if not s:
        return None
    # 1. Direct JSON object
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # 2. Fenced ```json {...} ``` block (prefer last)
    fenced = list(_JSON_FENCE_RE.finditer(s))
    for m in reversed(fenced):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    # 3. Scan for last valid JSON dict containing return_value or final_world_state
    decoder = json.JSONDecoder()
    best: dict[str, Any] | None = None
    idx = 0
    while idx < len(s):
        pos = s.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end = decoder.raw_decode(s, pos)
            if isinstance(obj, dict):
                if "return_value" in obj or "final_world_state" in obj or "world_state" in obj:
                    best = obj
                elif best is None:
                    best = obj
            idx = max(pos + 1, end)
        except Exception:
            idx = pos + 1
    return best


def _parse_raw_tool_calls(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Extract all `<tool_call>...</tool_call>` blocks in order."""
    calls: list[dict[str, Any]] = []
    errors: list[str] = []
    for raw in _TOOL_CALL_RE.findall(str(text or "")):
        try:
            parsed = json.loads(raw)
        except Exception as exc:
            errors.append(f"invalid_tool_call_json:{exc}")
            continue
        if not isinstance(parsed, Mapping):
            errors.append("tool_call_payload_not_object")
            continue
        name = str(parsed.get("name") or "").strip()
        if not name:
            errors.append("missing_tool_call_name")
            continue
        args = parsed.get("arguments", parsed.get("args", []))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception as exc:
                errors.append(f"invalid_tool_arguments_json:{exc}")
                continue
        actor = None
        inner_args = args
        if (
            isinstance(args, Mapping)
            and "arguments" in args
            and set(args.keys()) <= {"arguments", "actor", "promise_id", "await_of", "lock", "barrier", "phase", "channel", "message_id"}
        ):
            if args.get("actor") is not None:
                actor = str(args["actor"])
            inner_args = args["arguments"]
        args_list = list(inner_args) if isinstance(inner_args, (list, tuple)) else ([inner_args] if inner_args is not None else [])
        if actor is None:
            if isinstance(args, Mapping) and args.get("actor") is not None:
                actor = str(args["actor"])
            elif args_list and isinstance(args_list[0], Mapping) and args_list[0].get("actor") is not None:
                actor = str(args_list[0]["actor"])
            elif parsed.get("actor") is not None:
                actor = str(parsed["actor"])
        calls.append({"operation": name, "arguments": args_list, "actor": actor})
    return calls, errors


class CausalConcurrencyEnv:
    """Multi-turn interactive execution environment for `causal_concurrency_dag` tasks."""

    tool_name: str = "causal_concurrency_tool"

    def __init__(
        self,
        row: dict[str, Any],
        *,
        max_turns: int = 12,
        obs_role: str = "tool",
    ) -> None:
        self.row = copy.deepcopy(row)
        self.verifier = dict(self.row.get("verifier") or {})
        if str(self.verifier.get("kind") or "") != KIND:
            raise ValueError(f"CausalConcurrencyEnv expects verifier.kind=={KIND!r}, got {self.verifier.get('kind')!r}")
        raw_dag = dict(self.verifier.get("causal_dag") or {})
        self.dag: CausalDAG = build_causal_concurrency_dag(
            raw_dag.get("events") or (),
            happens_before=raw_dag.get("happens_before", ()),
            critical_sections=raw_dag.get("critical_sections", ()),
            auto_infer=bool(raw_dag.get("auto_infer", True)),
            fifo_channels=bool(raw_dag.get("fifo_channels", True)),
        )
        self.expected_return = self.verifier.get("expected_return", _UNSET)
        self.expected_world_state = self.verifier.get("expected_world_state", _UNSET)
        self.require_parallel_calls = bool(self.verifier.get("require_parallel_calls", False))

        # Precompute direct + transitive predecessors for live causal readiness checks
        self._preds: dict[str, set[str]] = {eid: set(self.dag.predecessors.get(eid, ())) for eid in self.dag.events}
        for edge in self.dag.edges:
            if edge.dst in self._preds:
                self._preds[edge.dst].add(edge.src)
        for src, dsts in self.dag.reachable.items():
            for dst in dsts:
                if dst in self._preds:
                    self._preds[dst].add(src)

        self.max_turns = max(2, int(max_turns))
        self.obs_role = obs_role
        self.turn = 0
        self.done = False
        self.messages: list[dict[str, Any]] = []
        self.history: list[CausalConcurrencyStepResult] = []
        self._matched_ids: set[str] = set()
        self._matched_turn_of: dict[str, int] = {}
        self._active_locks: dict[str, str | None] = {}
        self._had_runtime_causal_violation: bool = False
        self.reset()

    def close(self) -> None:
        return None

    def _allowed_operations(self) -> list[str]:
        return sorted({ev.operation for ev in self.dag.events.values()})

    def _allowed_actors(self) -> list[str]:
        return sorted({ev.actor for ev in self.dag.events.values() if ev.actor})

    def _contract_footer(self) -> str:
        ops = self._allowed_operations()
        actors = self._allowed_actors()
        ops_str = ", ".join(f"`{op}`" for op in ops)
        if actors:
            actors_str = ", ".join(f"`{a}`" for a in actors)
            header = f"\n\nAvailable host operations: {ops_str}.\nActors: {actors_str} (include `\"actor\"` in every `<tool_call>`).\n"
            schema = '{"name": "<operation>", "actor": "<actor>", "arguments": [...]}\n'
        else:
            header = f"\n\nAvailable host operations: {ops_str}.\n"
            schema = '{"name": "<operation>", "arguments": [...]}\n'
        return (
            header
            + "Issue concurrent host operations using one or more `<tool_call>` blocks per turn:\n"
            + "<tool_call>\n"
            + schema
            + "</tool_call>\n"
            + "Batch independent operations in parallel in the same turn while strictly obeying all causal "
            + "happens-before edges, mutex exclusion, FIFO channel ordering, and barrier phases. "
            + 'When all phases complete, emit a compact JSON object `{"return_value": ..., "final_world_state": ...}` '
            + "with NO `<tool_call>`."
        )

    def reset(self) -> list[dict[str, Any]]:
        self.turn = 0
        self.done = False
        self.history = []
        self._matched_ids = set()
        self._matched_turn_of = {}
        self._active_locks = {}
        self._had_runtime_causal_violation = False

        raw_msgs = list(self.row.get("messages") or [])
        if raw_msgs:
            if raw_msgs[-1].get("role") == "assistant":
                raw_msgs = raw_msgs[:-1]
            base_msgs = copy.deepcopy(raw_msgs)
        else:
            prompt = str(self.row.get("prompt") or "").strip()
            base_msgs = [{"role": "user", "content": prompt}]

        if not any(m.get("role") == "system" for m in base_msgs):
            ops_str = ", ".join(self._allowed_operations())
            actors = self._allowed_actors()
            if actors:
                actors_clause = f' Actors: [{", ".join(actors)}]. Emit `<tool_call>\n{{"name": "<operation>", "actor": "<actor>", "arguments": [...]}}\n</tool_call>` '
            else:
                actors_clause = ' Emit `<tool_call>\n{"name": "<operation>", "arguments": [...]}\n</tool_call>` '
            base_msgs.insert(
                0,
                {
                    "role": "system",
                    "content": (
                        "You are a precise concurrent host-execution engine. "
                        f"Available host operations: [{ops_str}]."
                        f"{actors_clause}"
                        "(one or more parallel blocks per turn) obeying all causal happens-before, mutex, "
                        "barrier, and FIFO constraints, then emit final JSON "
                        '`{"return_value": ..., "final_world_state": ...}` with no `<tool_call>`.'
                    ),
                },
            )

        footer = self._contract_footer()
        for m in reversed(base_msgs):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    if "<tool_call>" not in c:
                        m["content"] = f"{c.rstrip()}{footer}"
                elif isinstance(c, list):
                    joined = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
                    if "<tool_call>" not in joined:
                        c.append({"type": "text", "text": footer})
                break

        self.messages = base_msgs
        return self.messages

    def _append_assistant(self, text: str, thinking: str | None = None) -> None:
        if thinking and thinking.strip():
            self.messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking.strip()},
                        {"type": "text", "text": text},
                    ],
                }
            )
        else:
            self.messages.append({"role": "assistant", "content": text})

    def _event_is_ready(self, ev: CausalEvent, *, current_turn: int, locks_taken_this_turn: set[str]) -> tuple[bool, str | None]:
        # All causal predecessors must have completed in strictly earlier turns
        for pred in self._preds.get(ev.id, ()):
            if pred not in self._matched_ids:
                return False, f"causal_predecessor_not_completed:{pred}"
            if self._matched_turn_of.get(pred, current_turn) >= current_turn:
                return False, f"causal_predecessor_same_turn:{pred}"
        # Mutex mutual-exclusion guard
        if ev.lock:
            if ev.lock_op == "acquire":
                if ev.lock in self._active_locks or ev.lock in locks_taken_this_turn:
                    return False, f"mutex_already_held:{ev.lock}"
            elif ev.lock_op == "release":
                if ev.lock not in self._active_locks:
                    return False, f"mutex_not_held:{ev.lock}"
                holder = self._active_locks.get(ev.lock)
                if holder is not None and ev.actor is not None and holder != ev.actor:
                    return False, f"mutex_wrong_actor_release:{ev.lock}"
            elif ev.lock_op == "inside":
                if ev.lock not in self._active_locks:
                    return False, f"mutex_not_held:{ev.lock}"
                holder = self._active_locks.get(ev.lock)
                if holder is not None and ev.actor is not None and holder != ev.actor:
                    return False, f"mutex_wrong_actor:{ev.lock}"
        return True, None

    def _dispatch_call(
        self,
        call: dict[str, Any],
        *,
        current_turn: int,
        locks_taken_this_turn: set[str],
        locks_released_this_turn: set[str],
    ) -> dict[str, Any]:
        cand_ev = {
            "operation": canonicalize_op(call["operation"]),
            "arguments": call["arguments"],
        }
        if call.get("actor") is not None:
            cand_ev["actor"] = call["actor"]

        ready_matches: list[CausalEvent] = []
        blocked_reasons: list[str] = []
        for eid, ev in self.dag.events.items():
            if eid in self._matched_ids:
                continue
            # Match incoming call `(operation, actor, arguments)` before env produces `ev.result`
            probe_ev = dict(cand_ev)
            probe_ev["status"] = ev.status
            if ev.result is not _UNSET:
                probe_ev["result"] = ev.result
            if not events_semantically_match(probe_ev, ev):
                continue
            ok, reason = self._event_is_ready(
                ev,
                current_turn=current_turn,
                locks_taken_this_turn=locks_taken_this_turn,
            )
            if ok:
                ready_matches.append(ev)
            elif reason:
                blocked_reasons.append(reason)

        if ready_matches:
            chosen = ready_matches[0]
            self._matched_ids.add(chosen.id)
            self._matched_turn_of[chosen.id] = current_turn
            if chosen.lock:
                if chosen.lock_op == "acquire":
                    self._active_locks[chosen.lock] = chosen.actor
                    locks_taken_this_turn.add(chosen.lock)
                elif chosen.lock_op == "release":
                    self._active_locks.pop(chosen.lock, None)
                    locks_released_this_turn.add(chosen.lock)
            result_val = {"ok": True} if chosen.result is _UNSET else copy.deepcopy(chosen.result)
            return {"status": chosen.status or "fulfilled", "result": result_val}

        if blocked_reasons:
            self._had_runtime_causal_violation = True
            return {
                "status": "rejected",
                "error": f"causal_ordering_violation: {blocked_reasons[0]}",
            }
        actors = self._allowed_actors()
        if actors and call.get("actor") is None:
            return {
                "status": "rejected",
                "error": 'missing_actor: include "actor" in the <tool_call> JSON',
                "allowed_actors": actors,
                "allowed_operations": self._allowed_operations(),
            }
        return {
            "status": "rejected",
            "error": f"unexpected_or_duplicate_operation: {cand_ev['operation']}",
            "allowed_operations": self._allowed_operations(),
            **({"allowed_actors": actors} if actors else {}),
        }

    def _executed_messages_for_grading(self) -> list[dict[str, Any]]:
        """Drop rejected non-executing no-op calls (syntax/missing-actor/unknown-op) so self-correction can pass.

        Real causal/mutex violations remain rejected AND fail via `self._had_runtime_causal_violation`.
        """
        out: list[dict[str, Any]] = []
        i = 0
        n = len(self.messages)
        while i < n:
            m = self.messages[i]
            if m.get("role") != "assistant":
                out.append(m)
                i += 1
                continue
            j = i + 1
            tool_msgs: list[dict[str, Any]] = []
            while j < n and self.messages[j].get("role") == self.obs_role:
                tool_msgs.append(self.messages[j])
                j += 1
            if not tool_msgs:
                out.append(m)
                i = j
                continue
            # Filter individual rejected no-op calls in this turn while preserving accepted calls
            content = m.get("content")
            if isinstance(content, list):
                text = "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
            else:
                text = str(content or "")
            raw_blocks = list(_TOOL_CALL_RE.finditer(text))
            if len(raw_blocks) != len(tool_msgs):
                out.append(m)
                out.extend(tool_msgs)
                i = j
                continue
            kept_blocks: list[str] = []
            kept_tools: list[dict[str, Any]] = []
            for blk, tm in zip(raw_blocks, tool_msgs):
                try:
                    payload = json.loads(str(tm.get("content") or ""))
                except Exception:
                    payload = {}
                is_noop_reject = (
                    isinstance(payload, dict)
                    and payload.get("status") == "rejected"
                    and not str(payload.get("error") or "").startswith("causal_ordering_violation:")
                )
                if not is_noop_reject:
                    kept_blocks.append(blk.group(0))
                    kept_tools.append(tm)
            if kept_blocks:
                out.append({"role": "assistant", "content": "\n".join(kept_blocks)})
                out.extend(kept_tools)
            i = j
        return out

    def _grade_final(self, assistant_text: str) -> dict[str, Any]:
        payload = _extract_final_json_payload(assistant_text)
        actual_return: Any = _UNSET
        actual_world_state: Any = _UNSET
        if isinstance(payload, dict):
            if "return_value" in payload:
                actual_return = payload["return_value"]
            elif "result" in payload:
                actual_return = payload["result"]
            if "final_world_state" in payload:
                actual_world_state = payload["final_world_state"]
            elif "world_state" in payload:
                actual_world_state = payload["world_state"]

        grade = grade_messages_against_causal_dag(
            self.dag,
            self._executed_messages_for_grading(),
            expected_world_state=self.expected_world_state,
            actual_world_state=actual_world_state,
            expected_return=self.expected_return,
            actual_return=actual_return,
            require_parallel_calls=self.require_parallel_calls,
        )
        n_total = max(1, len(self.dag.events))
        n_matched = len(self._matched_ids)
        has_causal_violation = self._had_runtime_causal_violation or any(
            v.code not in ("WORLD_STATE_MISMATCH", "RETURN_VALUE_MISMATCH", "EVENT_COUNT_MISMATCH", "MISSING_SEMANTIC_EVENT")
            for v in grade.violations
        )
        if grade.passed:
            score = 1.0
        elif has_causal_violation:
            score = 0.0
        else:
            frac = 0.4 * (n_matched / n_total)
            if grade.world_state_ok and self.expected_world_state is not _UNSET:
                frac += 0.15
            if grade.return_value_ok and self.expected_return is not _UNSET:
                frac += 0.15
            score = round(min(0.7, frac), 4)

        return {
            "passed": bool(grade.passed),
            "score": float(score),
            "submitted_final": True,
            "world_state_ok": bool(grade.world_state_ok),
            "return_value_ok": bool(grade.return_value_ok),
            "matched_events": n_matched,
            "total_events": len(self.dag.events),
            "parallelism": dict(grade.parallelism),
            "violations": [v.to_dict() for v in grade.violations],
            "interaction_surface": "concurrent_external_mutations",
            "payload_parsed": payload is not None,
        }

    def step(self, assistant_text: str, *, thinking: str | None = None, truncated: bool = False) -> CausalConcurrencyStepResult:
        if self.done:
            raise RuntimeError("CausalConcurrencyEnv episode is already done")
        self.turn += 1
        self._append_assistant(assistant_text, thinking=thinking)

        has_tag = "<tool_call>" in str(assistant_text or "")
        calls, parse_errors = _parse_raw_tool_calls(assistant_text)

        if has_tag and not calls:
            err = parse_errors[0] if parse_errors else "malformed_tool_call"
            obs_payload = {
                "status": "rejected",
                "error": err,
                "remaining_turns": max(0, self.max_turns - self.turn),
            }
            obs_msg = {"role": self.obs_role, "name": self.tool_name, "content": json.dumps(obs_payload)}
            self.messages.append(obs_msg)
            done = self.turn >= self.max_turns
            self.done = done
            n_total = max(1, len(self.dag.events))
            res = CausalConcurrencyStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=done,
                passed=False,
                reward=0.0,
                tool_name=self.tool_name,
                tool_result=obs_payload,
                metrics={
                    "passed": False,
                    "score": 0.0,
                    "submitted_final": False,
                    "matched_events": len(self._matched_ids),
                    "total_events": len(self.dag.events),
                    "progress": round(len(self._matched_ids) / n_total, 4),
                    "reason": err,
                },
                observation_message=obs_msg,
                observation_messages=[obs_msg],
            )
            self.history.append(res)
            return res

        if calls:
            locks_taken_this_turn: set[str] = set()
            locks_released_this_turn: set[str] = set()
            obs_msgs: list[dict[str, Any]] = []
            responses: list[dict[str, Any]] = []
            any_rejected = False
            for call in calls:
                resp = self._dispatch_call(
                    call,
                    current_turn=self.turn,
                    locks_taken_this_turn=locks_taken_this_turn,
                    locks_released_this_turn=locks_released_this_turn,
                )
                if resp.get("status") == "rejected":
                    any_rejected = True
                responses.append(resp)
                if len(responses) == len(calls):
                    rem_after = max(0, self.max_turns - self.turn)
                    if rem_after == 1:
                        resp = dict(resp)
                        resp["remaining_turns"] = 1
                        resp["hint"] = (
                            "FINAL TURN NEXT (1 turn left — DO NOT emit `<tool_call>`!): emit your final JSON "
                            "completion object now. Calling a tool on the final turn scores 0.0."
                        )
                obs_msg = {
                    "role": self.obs_role,
                    "name": str(call["operation"]),
                    "content": json.dumps(resp, ensure_ascii=False),
                }
                self.messages.append(obs_msg)
                obs_msgs.append(obs_msg)

            done = self.turn >= self.max_turns
            self.done = done
            n_total = max(1, len(self.dag.events))
            progress = len(self._matched_ids) / n_total
            # Intermediate tool turns are never passed=True; final JSON turn completes the episode.
            res = CausalConcurrencyStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=done,
                passed=False,
                reward=round(0.4 * progress, 4) if not any_rejected else 0.0,
                tool_name=str(calls[0]["operation"]),
                tool_result={
                    "calls": len(calls),
                    "parallel_batch": len(calls) > 1,
                    "any_rejected": any_rejected,
                    "responses": responses,
                    "matched_events": len(self._matched_ids),
                    "total_events": len(self.dag.events),
                    "remaining_turns": max(0, self.max_turns - self.turn),
                },
                metrics={
                    "passed": False,
                    "score": round(0.4 * progress, 4) if not any_rejected else 0.0,
                    "submitted_final": False,
                    "matched_events": len(self._matched_ids),
                    "total_events": len(self.dag.events),
                    "parallel_batch_size": len(calls),
                    "any_rejected": any_rejected,
                    "interaction_surface": "concurrent_external_mutations",
                },
                observation_message=obs_msgs[-1],
                observation_messages=obs_msgs,
            )
            self.history.append(res)
            return res

        # No `<tool_call>` -> final answer submission
        metrics = self._grade_final(assistant_text)
        self.done = True
        res = CausalConcurrencyStepResult(
            turn=self.turn,
            is_tool_call=False,
            done=True,
            passed=bool(metrics["passed"]),
            reward=float(metrics["score"]),
            tool_name=None,
            tool_result={},
            metrics=metrics,
            observation_message=None,
            observation_messages=[],
        )
        self.history.append(res)
        return res


__all__ = [
    "KIND",
    "CausalConcurrencyEnv",
    "CausalConcurrencyStepResult",
]
