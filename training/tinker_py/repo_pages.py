"""UTF-8 repository view paging. Budgets include the compact JSON result array."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable


def wire_bytes(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def view_revision(path: str, mode: str, source: str, content: str) -> str:
    digest = hashlib.sha256()
    for part in (path, mode, source, content):
        digest.update(part.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def page_view(item: dict, request: dict, source: str, budget: int) -> dict | None:
    content = item.get("content")
    if not isinstance(content, str):
        return item if wire_bytes(item) <= budget else None
    limit = request.get("maxBytes", 64_000)
    if type(limit) is not int or limit < 4:
        return {"error": "maxBytes must be an integer >= 4"}
    data = content.encode()
    cursor = request.get("cursor")
    if cursor is None and len(data) <= limit and wire_bytes(item) <= budget:
        return item

    # Bind the cursor to both the source revision and the rendered view. Imports
    # can resolve differently even when the importing file itself is unchanged.
    path = item["path"]
    mode = item.get("mode", "file")
    revision = view_revision(path, mode, source, content)
    offset = 0
    if cursor is not None:
        if not isinstance(cursor, dict) or cursor.get("revision") != revision:
            return {"error": "stale cursor; repeat original request without cursor"}
        offset = cursor.get("offset")
        if type(offset) is not int or not 0 <= offset < len(data) or data[offset] & 0xC0 == 0x80:
            return {"error": "invalid UTF-8 byte offset"}

    def chunk(size: int) -> dict:
        text = data[offset:offset + size].decode("utf-8", errors="ignore")
        count = len(text.encode())
        result = {"path": path, "mode": mode, "bytes": count, "content": text}
        if offset + count < len(data):
            result.update(truncated=True, nextCursor={"revision": revision, "offset": offset + count})
        return result

    # The final page drops the cursor, so test it before the monotone search.
    high = min(len(data) - offset, limit, budget)
    result = chunk(high)
    if wire_bytes(result) <= budget:
        return result if result["bytes"] or not data else None
    low = 0
    while low < high:
        mid = (low + high + 1) // 2
        if wire_bytes(chunk(mid)) <= budget:
            low = mid
        else:
            high = mid - 1
    result = chunk(low)
    return result if result["bytes"] else None


def bounded_load(files: dict, items: Iterable, count: int, budget: int) -> list:
    if budget < 2:
        raise ValueError("budget must fit a JSON array")
    result = []
    remaining = budget - 2
    for index, request, item in items:
        marker = {"retryFrom": index + 1}
        reserve = wire_bytes(marker) + 1 if index + 1 < count else 0
        available = remaining - bool(result) - reserve
        page = page_view(item, request, files.get(item.get("path"), ""), available) if available > 0 else None
        if page is None or wire_bytes(page) > available:
            marker = {"retryFrom": index} if result else {"error": "response budget too small"}
            if wire_bytes(marker) + bool(result) <= remaining:
                result.append(marker)
            return result
        remaining -= wire_bytes(page) + bool(result)
        result.append(page)
    return result
