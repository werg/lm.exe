"""Deterministic First-Class Coroutine Host (`coro.*`) for `lm.exe` Reactive Sessions.

Implements the 5-op resumable coroutine/subtask primitive mirroring Chunky's
`CoroutineRuntime` (`spawn`, `resume`, `yield`, `fork`, `close`):

  - `coro.spawn({role?, program?, entry?, init?, kbFamily?, coroId?})`
      -> `{coroId, role, status: "suspended", turnIndex: 0}`
  - `coro.resume({coroId, message?, maxSteps?})`
      -> `{coroId, status: "yielded"|"done", output, turnIndex}`
  - `coro.yield({value, coroId?})`
      -> `{ack: True, resumeMessage}`
  - `coro.fork({coroId, newCoroId?})`
      -> `{coroId, parentId, role, status: "suspended", turnIndex}`
  - `coro.close({coroId})`
      -> `{coroId, closed: True}`
"""

from __future__ import annotations

import copy
from typing import Any


class CoroutineHost:
    """Persistent, suspendable, forkable coroutine/subtask host for `ReactiveHost`."""

    def __init__(self, spec: dict[str, Any] | None = None) -> None:
        raw = copy.deepcopy(spec) if isinstance(spec, dict) else {}
        self.spec = raw
        # Optional deterministic scripted responses per coroId / program / role:
        # `scripts[key]` is a list of turn dicts: `{"output": ..., "done": bool, "matchMessage"?: ...}`
        self.scripts: dict[str, list[dict[str, Any]]] = copy.deepcopy(raw.get("scripts") or {})
        # Optional yield resume messages when the active actor calls `coro.yield`
        self.yield_messages: list[Any] = list(raw.get("yieldMessages") or [])
        self.yields_emitted: list[Any] = []
        self.frames: dict[str, dict[str, Any]] = {}
        self._counter = 0

        for cid, init_frame in (raw.get("initialFrames") or {}).items():
            if isinstance(init_frame, dict):
                self.frames[str(cid)] = {
                    "coroId": str(cid),
                    "role": str(init_frame.get("role") or "subagent"),
                    "program": init_frame.get("program"),
                    "kbFamily": init_frame.get("kbFamily"),
                    "status": str(init_frame.get("status") or "suspended"),
                    "turnIndex": int(init_frame.get("turnIndex", 0)),
                    "parentId": init_frame.get("parentId"),
                    "depth": int(init_frame.get("depth", 0)),
                    "children": list(init_frame.get("children") or []),
                    "init": copy.deepcopy(init_frame.get("init")),
                    "outputs": list(init_frame.get("outputs") or []),
                    "messages": list(init_frame.get("messages") or []),
                    "closed": bool(init_frame.get("closed", False)),
                }

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        cid = f"{prefix}_{self._counter}"
        while cid in self.frames:
            self._counter += 1
            cid = f"{prefix}_{self._counter}"
        return cid

    def _ancestor_ids(self, frame: dict[str, Any], *, max_hops: int = 16) -> list[str]:
        ancestors: list[str] = []
        seen: set[str] = {str(frame.get("coroId") or "")}
        cur_pid = frame.get("parentId")
        hops = 0
        while cur_pid and hops < max_hops:
            pid = str(cur_pid)
            if pid in seen:
                break
            seen.add(pid)
            ancestors.append(pid)
            parent = self.frames.get(pid)
            cur_pid = parent.get("parentId") if isinstance(parent, dict) else None
            hops += 1
        return ancestors

    def _resolve_turn_response(self, frame: dict[str, Any], message: Any) -> dict[str, Any]:
        cid = frame["coroId"]
        turn_idx = int(frame["turnIndex"])
        candidates = [
            cid,
            str(frame.get("program") or ""),
            str(frame.get("kbFamily") or ""),
            str(frame.get("role") or ""),
        ]
        candidates.extend(self._ancestor_ids(frame))
        seen_keys: set[str] = set()
        for key in candidates:
            if not key or key in seen_keys or key not in self.scripts:
                continue
            seen_keys.add(key)
            seq = self.scripts[key]
            if not isinstance(seq, list):
                continue
            # First try exact message-keyed entry at or after turn_idx
            for entry in seq:
                if isinstance(entry, dict) and "matchMessage" in entry and entry["matchMessage"] == message:
                    return copy.deepcopy(entry)
            if 0 <= turn_idx < len(seq):
                entry = seq[turn_idx]
                if isinstance(entry, dict):
                    return copy.deepcopy(entry)
        return {"output": {"received": message, "turn": turn_idx + 1}, "done": False}

    def call(self, op: str, p: dict[str, Any]) -> dict[str, Any]:
        if op == "coro.spawn":
            role = str(p.get("role") or "subagent")
            program = p.get("program") or p.get("entry")
            cid = str(p.get("coroId") or "").strip() or self._next_id(role)
            if cid in self.frames:
                raise ValueError(f"coroutine '{cid}' already exists")
            parent_id = p.get("parentId")
            depth = 0
            if parent_id is not None and str(parent_id) in self.frames:
                parent_frame = self.frames[str(parent_id)]
                depth = int(parent_frame.get("depth", 0)) + 1
                parent_frame.setdefault("children", []).append(cid)
            self.frames[cid] = {
                "coroId": cid,
                "role": role,
                "program": program,
                "kbFamily": p.get("kbFamily"),
                "status": "suspended",
                "turnIndex": 0,
                "parentId": parent_id,
                "depth": depth,
                "children": [],
                "init": copy.deepcopy(p.get("init")),
                "outputs": [],
                "messages": [],
                "closed": False,
            }
            return {"coroId": cid, "role": role, "status": "suspended", "turnIndex": 0, "depth": depth}

        if op == "coro.resume":
            cid = str(p["coroId"])
            frame = self.frames.get(cid)
            if frame is None:
                raise KeyError(f"unknown coroutine '{cid}'")
            if frame["closed"] or frame["status"] == "closed":
                raise ValueError(f"cannot resume closed coroutine '{cid}'")
            msg = copy.deepcopy(p.get("message"))
            resp = self._resolve_turn_response(frame, msg)
            frame["messages"].append(msg)
            frame["turnIndex"] = int(frame["turnIndex"]) + 1
            out_val = copy.deepcopy(resp.get("output"))
            frame["outputs"].append(out_val)
            is_done = bool(resp.get("done", False))
            frame["status"] = "done" if is_done else "suspended"
            return {
                "coroId": cid,
                "status": "done" if is_done else "yielded",
                "output": out_val,
                "turnIndex": frame["turnIndex"],
            }

        if op == "coro.fork":
            cid = str(p["coroId"])
            src = self.frames.get(cid)
            if src is None:
                raise KeyError(f"unknown coroutine '{cid}'")
            if src["closed"] or src["status"] == "closed":
                raise ValueError(f"cannot fork closed coroutine '{cid}'")
            new_cid = str(p.get("newCoroId") or "").strip() or self._next_id(f"{cid}_fork")
            if new_cid in self.frames:
                raise ValueError(f"coroutine '{new_cid}' already exists")
            cloned = copy.deepcopy(src)
            cloned["coroId"] = new_cid
            cloned["parentId"] = cid
            cloned["depth"] = int(src.get("depth", 0)) + 1
            cloned["children"] = []
            cloned["status"] = "suspended"
            src.setdefault("children", []).append(new_cid)
            self.frames[new_cid] = cloned
            return {
                "coroId": new_cid,
                "parentId": cid,
                "role": cloned["role"],
                "status": "suspended",
                "turnIndex": cloned["turnIndex"],
                "depth": cloned["depth"],
            }

        if op == "coro.yield":
            val = copy.deepcopy(p.get("value"))
            self.yields_emitted.append(val)
            next_msg = self.yield_messages.pop(0) if self.yield_messages else None
            return {"ack": True, "resumeMessage": next_msg}

        if op == "coro.close":
            cid = str(p["coroId"])
            frame = self.frames.get(cid)
            if frame is None:
                raise KeyError(f"unknown coroutine '{cid}'")
            frame["closed"] = True
            frame["status"] = "closed"
            return {"coroId": cid, "closed": True}

        if op == "coro.list":
            include_closed = bool(p.get("includeClosed", False))
            role_filter = p.get("role")
            items = []
            for cid, f in sorted(self.frames.items()):
                if not include_closed and f.get("closed"):
                    continue
                if role_filter is not None and f.get("role") != str(role_filter):
                    continue
                items.append(
                    {
                        "coroId": cid,
                        "role": f["role"],
                        "status": f["status"],
                        "turnIndex": f["turnIndex"],
                        "parentId": f["parentId"],
                        "depth": int(f.get("depth", 0)),
                        "kbFamily": f.get("kbFamily"),
                        "closed": bool(f.get("closed", False)),
                    }
                )
            return {"frames": items, "count": len(items)}

        raise ValueError(f"unsupported coroutine operation: {op}")

    def snapshot(self) -> dict[str, Any]:
        return {
            "frames": {
                cid: {
                    "role": f["role"],
                    "status": f["status"],
                    "turnIndex": f["turnIndex"],
                    "parentId": f["parentId"],
                    "closed": f["closed"],
                    "outputs": copy.deepcopy(f["outputs"]),
                }
                for cid, f in sorted(self.frames.items())
            },
            "yields": copy.deepcopy(self.yields_emitted),
        }
