"""Passive, untracked external scratch memory (`scratch.mem`) for large-state `lm.exe` tasks.

Design goals:
  1. Strictly passive storage (read/write/patch/append/delete/bytes_get/bytes_set/keys/search):
     ZERO hidden compute (no eval, sort, hash, or execution) so `lm.exe` always performs 100% of
     computational work itself.
  2. Batched operations (`ops: [...]`) mirroring `code.load` so models can execute multiple reads,
     writes, and byte-slice updates in a single turn.
  3. Built-in scan/search/slice access (`keys`, `search`, `get(path, start, end)`, `bytes_get`)
     so models keep large tables, lifted modules, binding-time maps, or linear-memory buffers out
     of `<thinking>` and retrieve only the exact slices they need across `context.handover` resets.
  4. Untracked / uncounted toward task achievements (excluded from Bridge `externalCalls` and
     `dst://` grading), with clean telemetry and 2-phase reward shaping (encourage early on
     passing large-state tasks, then charge resource cost once established).
"""
from __future__ import annotations

import json
import re
from typing import Any, Mapping


SCRATCH_MEM_TOOL_NAME = "scratch.mem"

SCRATCH_MEM_TOOL_DECLARATION: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": SCRATCH_MEM_TOOL_NAME,
        "description": (
            "Private, passive, per-episode external scratch memory (persists across context.handover; "
            "NOT graded as output or external effects). Pass {ops: [...]} to batch multiple operations:\n"
            "- {op:'set', key, value}: store JSON value/string/array/object\n"
            "- {op:'get', key, path?, start?, end?}: read value (optional dot/index path & slice)\n"
            "- {op:'patch', key, updates? | index?, value?}: O(1) dict merge or list element update\n"
            "- {op:'append', key, value}: append item to list or text to string\n"
            "- {op:'delete', key}: remove key\n"
            "- {op:'bytes_set', key, offset, hex}: write raw bytes at offset (auto zero-extends)\n"
            "- {op:'bytes_get', key, offset, length, encoding?:'hex'|'utf8'}: read raw byte slice\n"
            "- {op:'keys', prefix?}: list stored keys, types, and byte sizes\n"
            "- {op:'search', pattern, prefix?, max_hits?}: scan keys & values for regex/substring hits"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ops": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {
                                "type": "string",
                                "enum": [
                                    "set",
                                    "get",
                                    "patch",
                                    "append",
                                    "delete",
                                    "bytes_set",
                                    "bytes_get",
                                    "keys",
                                    "search",
                                ],
                            },
                            "key": {"type": "string"},
                            "value": {},
                            "updates": {"type": "object"},
                            "path": {"type": "string"},
                            "index": {"type": "integer"},
                            "start": {"type": "integer"},
                            "end": {"type": "integer"},
                            "offset": {"type": "integer"},
                            "length": {"type": "integer"},
                            "hex": {"type": "string"},
                            "encoding": {"type": "string", "enum": ["hex", "utf8"]},
                            "prefix": {"type": "string"},
                            "pattern": {"type": "string"},
                            "max_hits": {"type": "integer"},
                        },
                        "required": ["op"],
                    },
                }
            },
            "required": ["ops"],
        },
    },
}


def _estimate_size(val: Any) -> int:
    if isinstance(val, (bytes, bytearray)):
        return len(val)
    try:
        return len(json.dumps(val, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    except Exception:
        return len(str(val).encode("utf-8"))


def _resolve_path(val: Any, path: str) -> Any:
    cur = val
    for seg in path.split("."):
        if seg == "":
            continue
        if isinstance(cur, Mapping):
            if seg not in cur:
                raise KeyError(f"path_segment_not_found:{seg}")
            cur = cur[seg]
        elif isinstance(cur, list):
            try:
                idx = int(seg)
            except ValueError as exc:
                raise KeyError(f"list_index_required:{seg}") from exc
            cur = cur[idx]
        else:
            raise KeyError(f"cannot_index_{type(cur).__name__}_with:{seg}")
    return cur


def _clip_preview(val: Any, max_chars: int = 2400) -> tuple[Any, bool]:
    if isinstance(val, str):
        if len(val) > max_chars:
            return val[:max_chars] + f"...[+{len(val) - max_chars} chars]", True
        return val, False
    try:
        raw = json.dumps(val, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        raw = str(val)
    if len(raw) <= max_chars:
        return val, False
    return raw[:max_chars] + f"...[+{len(raw) - max_chars} chars]", True


class ScratchMemoryStore:
    """Bounded, passive, per-episode key-value + byte-buffer scratch memory."""

    def __init__(
        self,
        *,
        max_keys: int = 256,
        max_total_bytes: int = 2 * 1024 * 1024,
        max_ops_per_call: int = 32,
        max_get_chars: int = 4096,
    ) -> None:
        self.max_keys = int(max_keys)
        self.max_total_bytes = int(max_total_bytes)
        self.max_ops_per_call = int(max_ops_per_call)
        self.max_get_chars = int(max_get_chars)
        self._store: dict[str, Any] = {}
        self._sizes: dict[str, int] = {}
        self._total_bytes: int = 0
        self.calls: int = 0
        self.ops_executed: int = 0
        self.read_ops: int = 0
        self.write_ops: int = 0
        self.peak_bytes: int = 0

    def _put(self, key: str, value: Any) -> None:
        new_sz = _estimate_size(value)
        old_sz = self._sizes.get(key, 0)
        if key not in self._store and len(self._store) >= self.max_keys:
            raise ValueError(f"scratch_max_keys_exceeded:{self.max_keys}")
        projected = self._total_bytes - old_sz + new_sz
        if projected > self.max_total_bytes:
            raise ValueError(f"scratch_max_bytes_exceeded:{self.max_total_bytes}")
        self._store[key] = value
        self._sizes[key] = new_sz
        self._total_bytes = projected
        if self._total_bytes > self.peak_bytes:
            self.peak_bytes = self._total_bytes

    def _delete(self, key: str) -> bool:
        if key not in self._store:
            return False
        self._total_bytes -= self._sizes.pop(key, 0)
        del self._store[key]
        return True

    def _run_one(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        op = str(spec.get("op") or "").strip()
        if not op:
            return {"ok": False, "error": "missing_op"}

        if op == "keys":
            self.read_ops += 1
            prefix = str(spec.get("prefix") or "")
            items = []
            for k in sorted(self._store.keys()):
                if prefix and not k.startswith(prefix):
                    continue
                v = self._store[k]
                kind = "bytes" if isinstance(v, (bytes, bytearray)) else type(v).__name__
                entry: dict[str, Any] = {"key": k, "type": kind, "bytes": self._sizes.get(k, 0)}
                if isinstance(v, (list, dict, str, bytes, bytearray)):
                    entry["len"] = len(v)
                items.append(entry)
            return {"ok": True, "op": "keys", "count": len(items), "keys": items[:64]}

        if op == "search":
            self.read_ops += 1
            pattern = str(spec.get("pattern") or "")
            if not pattern:
                return {"ok": False, "op": "search", "error": "missing_pattern"}
            prefix = str(spec.get("prefix") or "")
            max_hits = max(1, min(32, int(spec.get("max_hits") or 10)))
            try:
                rx = re.compile(pattern, re.IGNORECASE)
            except re.error:
                rx = re.compile(re.escape(pattern), re.IGNORECASE)
            hits: list[dict[str, Any]] = []
            for k in sorted(self._store.keys()):
                if prefix and not k.startswith(prefix):
                    continue
                v = self._store[k]
                if isinstance(v, (bytes, bytearray)):
                    text = bytes(v).hex()
                elif isinstance(v, str):
                    text = v
                else:
                    text = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                m = rx.search(k) or rx.search(text)
                if m is not None:
                    start = max(0, m.start() - 60)
                    end = min(len(text), m.end() + 120)
                    hits.append({
                        "key": k,
                        "snippet": text[start:end],
                        "match_pos": m.start(),
                    })
                    if len(hits) >= max_hits:
                        break
            return {"ok": True, "op": "search", "count": len(hits), "hits": hits}

        explicit_key = spec.get("key")
        key = str(
            explicit_key
            or spec.get("path")
            or spec.get("name")
            or spec.get("id")
            or ""
        ).strip()
        if not key:
            return {"ok": False, "op": op, "error": "missing_key"}

        def _extract_value(d: Mapping[str, Any]) -> tuple[bool, Any]:
            for vk in ("value", "content", "text", "data", "body"):
                if vk in d:
                    return True, d[vk]
            return False, None

        if op == "set":
            self.write_ops += 1
            has_val, val = _extract_value(spec)
            if not has_val:
                return {"ok": False, "op": "set", "key": key, "error": "missing_value"}
            self._put(key, val)
            return {"ok": True, "op": "set", "key": key, "bytes": self._sizes[key]}

        if op == "delete":
            self.write_ops += 1
            existed = self._delete(key)
            return {"ok": True, "op": "delete", "key": key, "deleted": existed}

        if op == "get":
            self.read_ops += 1
            if key not in self._store:
                return {"ok": False, "op": "get", "key": key, "error": f"key_not_found:{key}"}
            val = self._store[key]
            if isinstance(val, (bytes, bytearray)):
                return {
                    "ok": False,
                    "op": "get",
                    "key": key,
                    "error": "binary_key_use_bytes_get",
                    "len": len(val),
                }
            # Only resolve nested dot-path when `key` was explicitly supplied (not when `path` was aliased as `key`)
            path = spec.get("path") if explicit_key else None
            if isinstance(path, str) and path.strip():
                val = _resolve_path(val, path.strip())
            start = spec.get("start")
            end = spec.get("end")
            total_len: int | None = None
            if isinstance(val, (list, str)) and (start is not None or end is not None):
                total_len = len(val)
                s_idx = int(start) if start is not None else 0
                e_idx = int(end) if end is not None else total_len
                val = val[s_idx:e_idx]
            clipped, was_clipped = _clip_preview(val, self.max_get_chars)
            out: dict[str, Any] = {"ok": True, "op": "get", "key": key, "value": clipped}
            if total_len is not None:
                out["total_len"] = total_len
            if was_clipped:
                out["truncated"] = True
                out["hint"] = "Use path or start/end slice to read specific parts."
            return out

        if op == "patch":
            self.write_ops += 1
            if key not in self._store:
                return {"ok": False, "op": "patch", "key": key, "error": f"key_not_found:{key}"}
            cur = self._store[key]
            if isinstance(cur, dict) and isinstance(spec.get("updates"), Mapping):
                merged = dict(cur)
                merged.update(spec["updates"])
                self._put(key, merged)
                return {"ok": True, "op": "patch", "key": key, "len": len(merged), "bytes": self._sizes[key]}
            has_val, patch_val = _extract_value(spec)
            if isinstance(cur, list) and spec.get("index") is not None and has_val:
                idx = int(spec["index"])
                updated = list(cur)
                if idx == len(updated):
                    updated.append(patch_val)
                else:
                    updated[idx] = patch_val
                self._put(key, updated)
                return {"ok": True, "op": "patch", "key": key, "len": len(updated), "bytes": self._sizes[key]}
            return {
                "ok": False,
                "op": "patch",
                "key": key,
                "error": "patch requires dict+updates or list+index+value",
            }

        if op == "append":
            self.write_ops += 1
            has_val, val = _extract_value(spec)
            if not has_val:
                return {"ok": False, "op": "append", "key": key, "error": "missing_value"}
            if key not in self._store:
                new_val: Any = val if isinstance(val, str) else [val]
                self._put(key, new_val)
                return {"ok": True, "op": "append", "key": key, "len": len(new_val)}
            cur = self._store[key]
            if isinstance(cur, list):
                updated = list(cur)
                updated.append(val)
                self._put(key, updated)
                return {"ok": True, "op": "append", "key": key, "len": len(updated)}
            if isinstance(cur, str) and isinstance(val, str):
                updated_s = cur + val
                self._put(key, updated_s)
                return {"ok": True, "op": "append", "key": key, "len": len(updated_s)}
            return {"ok": False, "op": "append", "key": key, "error": f"cannot_append_to_{type(cur).__name__}"}

        if op == "bytes_set":
            self.write_ops += 1
            offset = int(spec.get("offset") or 0)
            if offset < 0:
                return {"ok": False, "op": "bytes_set", "key": key, "error": "negative_offset"}
            hex_str = str(spec.get("hex") or "").strip().replace(" ", "")
            try:
                data = bytes.fromhex(hex_str)
            except ValueError as exc:
                return {"ok": False, "op": "bytes_set", "key": key, "error": f"invalid_hex:{exc}"}
            cur = self._store.get(key)
            if cur is None:
                buf = bytearray()
            elif isinstance(cur, bytearray):
                buf = bytearray(cur)
            elif isinstance(cur, bytes):
                buf = bytearray(cur)
            else:
                return {"ok": False, "op": "bytes_set", "key": key, "error": "key_is_not_bytes"}
            end = offset + len(data)
            if end > self.max_total_bytes:
                return {"ok": False, "op": "bytes_set", "key": key, "error": f"scratch_max_bytes_exceeded:{self.max_total_bytes}"}
            if end > len(buf):
                buf.extend(b"\x00" * (end - len(buf)))
            buf[offset:end] = data
            self._put(key, buf)
            return {"ok": True, "op": "bytes_set", "key": key, "offset": offset, "written": len(data), "len": len(buf)}

        if op == "bytes_get":
            self.read_ops += 1
            if key not in self._store:
                return {"ok": False, "op": "bytes_get", "key": key, "error": f"key_not_found:{key}"}
            cur = self._store[key]
            if not isinstance(cur, (bytes, bytearray)):
                return {"ok": False, "op": "bytes_get", "key": key, "error": "key_is_not_bytes"}
            offset = max(0, int(spec.get("offset") or 0))
            length = max(0, min(2048, int(spec.get("length") or 256)))
            chunk = bytes(cur[offset : offset + length])
            enc = str(spec.get("encoding") or "hex")
            payload: dict[str, Any] = {
                "ok": True,
                "op": "bytes_get",
                "key": key,
                "offset": offset,
                "length": len(chunk),
                "total_len": len(cur),
            }
            if enc == "utf8":
                payload["utf8"] = chunk.decode("utf-8", errors="replace")
            else:
                payload["hex"] = chunk.hex()
            return payload

        return {"ok": False, "op": op, "error": f"unknown_op:{op}"}

    def execute(self, args: Mapping[str, Any]) -> dict[str, Any]:
        """Execute a batched `{ops: [...]}` (or single-op shorthand) scratch request."""
        self.calls += 1
        raw_ops = args.get("ops") if isinstance(args, Mapping) else None
        if raw_ops is None and isinstance(args, Mapping) and args.get("op"):
            raw_ops = [dict(args)]
        if not isinstance(raw_ops, list) or not raw_ops:
            return {"ok": False, "error": "ops must be a non-empty list of scratch operations"}
        if len(raw_ops) > self.max_ops_per_call:
            return {"ok": False, "error": f"too_many_ops:{len(raw_ops)}>{self.max_ops_per_call}"}
        results: list[dict[str, Any]] = []
        all_ok = True
        for spec in raw_ops:
            self.ops_executed += 1
            if not isinstance(spec, Mapping):
                results.append({"ok": False, "error": "op_must_be_object"})
                all_ok = False
                continue
            try:
                res = self._run_one(spec)
            except Exception as exc:
                res = {"ok": False, "op": str(spec.get("op") or ""), "error": f"{type(exc).__name__}:{exc}"}
            if not res.get("ok"):
                all_ok = False
            results.append(res)
        return {
            "ok": all_ok,
            "results": results,
            "summary": {
                "keys": len(self._store),
                "bytes": self._total_bytes,
            },
        }

    def compact_manifest(self, max_keys: int = 32) -> list[dict[str, Any]]:
        """Compact key metadata list suitable for `context.handover` checkpoints."""
        out: list[dict[str, Any]] = []
        for k in sorted(self._store.keys())[:max_keys]:
            v = self._store[k]
            kind = "bytes" if isinstance(v, (bytes, bytearray)) else type(v).__name__
            out.append({"key": k, "type": kind, "bytes": self._sizes.get(k, 0)})
        return out

    def stats(self) -> dict[str, int]:
        return {
            "scratch_calls": self.calls,
            "scratch_ops": self.ops_executed,
            "scratch_read_ops": self.read_ops,
            "scratch_write_ops": self.write_ops,
            "scratch_keys": len(self._store),
            "scratch_bytes": self._total_bytes,
            "scratch_peak_bytes": self.peak_bytes,
        }


def compute_scratch_reward_delta(
    *,
    passed: bool,
    scratch_calls: int,
    encourage_bonus: float = 0.0,
    cost_per_call: float = 0.0,
    free_calls: int = 2,
    large_task: bool = True,
) -> float:
    """Two-phase RL reward shaping for untracked external scratch memory (mirrors `<state_note>`).

    - Phase 1 (familiarization): set `encourage_bonus > 0` (e.g. `0.05`), `cost_per_call = 0.0`.
      Only applies when `passed=True` and `large_task=True`, so failed episodes never reward-hack.
    - Phase 2 (established resource discipline): set `encourage_bonus = 0.0`, `cost_per_call > 0`
      (e.g. `0.015` beyond `free_calls=2`) so GRPO keeps scratch usage lean and batched.
    """
    calls = max(0, int(scratch_calls or 0))
    if calls == 0:
        return 0.0
    delta = 0.0
    if passed and large_task and encourage_bonus > 0.0:
        delta += float(encourage_bonus)
    if cost_per_call > 0.0 and calls > max(0, int(free_calls)):
        delta -= float(cost_per_call) * float(calls - max(0, int(free_calls)))
    return round(delta, 5)
