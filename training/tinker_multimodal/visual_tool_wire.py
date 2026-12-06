"""Shared tool wire format and artifact paths for visual environments."""

import json
from pathlib import Path
import re
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"


def format_tool_call(tool_name: str, arguments: dict[str, Any]) -> str:
    """Serialize a tool call in the canonical `<tool_call>...</tool_call>` wire format."""
    payload = json.dumps(
        {"name": tool_name, "arguments": arguments}, ensure_ascii=False
    )
    return f"{TOOL_CALL_OPEN}\n{payload}\n{TOOL_CALL_CLOSE}"


def _extract_text_from_message_or_str(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, list):
        parts = [
            str(blk.get("text", ""))
            for blk in item
            if isinstance(blk, dict) and blk.get("type") == "text"
        ]
        return "\n".join(parts)
    if isinstance(item, dict):
        if "content" in item:
            return _extract_text_from_message_or_str(item["content"])
        if "text" in item:
            return str(item["text"])
    return str(item)


_WRITE_FILE_RE = re.compile(
    r'<write_file\s+[^>]*path\s*=\s*"([^"]+)"([^>]*)>(.*?)</write_file>',
    flags=re.S | re.I,
)
_MODE_ATTR_RE = re.compile(r'mode\s*=\s*"([^"]+)"', flags=re.I)


def parse_write_file_blocks(tool_call_or_final: Any) -> list[dict[str, Any]]:
    """Parse one or more zero-escape `<write_file path="...">...</write_file>` blocks into `repo.edit` ops."""
    if isinstance(tool_call_or_final, dict):
        return []
    text = _extract_text_from_message_or_str(tool_call_or_final)
    edits: list[dict[str, Any]] = []
    for m in _WRITE_FILE_RE.finditer(text):
        path = m.group(1).strip()
        attrs = m.group(2) or ""
        body = m.group(3)
        if body.startswith("\r\n"):
            body = body[2:]
        elif body.startswith("\n"):
            body = body[1:]
        item: dict[str, Any] = {"file": path, "content": body}
        mm = _MODE_ATTR_RE.search(attrs)
        if mm:
            raw_m = mm.group(1).strip()
            try:
                item["file_mode"] = int(raw_m, 8) if raw_m.startswith("0") else int(raw_m, 0)
            except ValueError:
                pass
        edits.append(item)
    return edits


def parse_tool_call(tool_call_or_final: Any) -> tuple[str, dict[str, Any]] | None:
    """Parse a visual tool call from a dict, assistant message, or text string.

    Returns `(tool_name, arguments_dict)` if a tool call is present, or `None` if it is a final answer.
    """
    if isinstance(tool_call_or_final, dict):
        if "name" in tool_call_or_final and (
            "arguments" in tool_call_or_final or "args" in tool_call_or_final
        ):
            name = str(tool_call_or_final["name"]).strip()
            args = tool_call_or_final.get("arguments", tool_call_or_final.get("args"))
            if isinstance(args, str):
                args = json.loads(args)
            return name, dict(args or {})
        if "tool" in tool_call_or_final and (
            "arguments" in tool_call_or_final or "args" in tool_call_or_final
        ):
            name = str(tool_call_or_final["tool"]).strip()
            args = tool_call_or_final.get("arguments", tool_call_or_final.get("args"))
            if isinstance(args, str):
                args = json.loads(args)
            return name, dict(args or {})

    text = _extract_text_from_message_or_str(tool_call_or_final)
    m = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.S | re.I)
    if not m:
        m = re.search(r"<tool_call>\s*(\{.*\})\s*$", text, flags=re.S | re.I)
    if not m:
        return None
    raw = m.group(1).strip()
    raw = re.sub(r"^```(?:json)?\s*\n?", "", raw)
    raw = re.sub(r"\n?```\s*$", "", raw).strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        pos = max(0, int(exc.pos))
        snippet = raw[max(0, pos - 40) : pos + 40]
        raise ValueError(
            f"{exc.msg} at line {exc.lineno} col {exc.colno} near {snippet!r}. "
            'Tip: to write files without JSON escaping, use <write_file path="dst://...">...</write_file>.'
        ) from exc
    if not isinstance(parsed, dict) or "name" not in parsed:
        raise ValueError("Tool call JSON must be an object with a 'name' field")
    name = str(parsed["name"]).strip()
    args = parsed.get("arguments", parsed.get("args", {}))
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        raise ValueError("Tool call 'arguments' must be a JSON object")
    return name, args


def _to_repo_rel_or_abs(path: Path) -> str:
    resolved = path.resolve()
    root = REPO_ROOT.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.as_posix()
