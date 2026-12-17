"""Semantic browser world shared by recorded journeys and Bridge sessions."""

from __future__ import annotations

import base64
import copy
from hashlib import sha256
import json
import re
from urllib.parse import urljoin

from .causal_dag import effects_semantically_match


def playwright_event(event):
    """Keep terminal assertions and recorder synchronization private to Chromium."""
    return {
        key: event[key]
        for key in ("eventId", "kind", "name", "arguments")
        if key in event
    }


def idb_key(key):
    if type(key) in (int, float) and key == key:
        return (0, key)
    if isinstance(key, str):
        return (1, key.encode("utf-16-be", errors="surrogatepass"))
    if isinstance(key, list):
        return (2, tuple(map(idb_key, key)))
    raise ValueError("unsupported IndexedDB key")


def index_keys(value, definition):
    def extract(obj, path):
        if isinstance(path, list):
            return [extract(obj, part) for part in path]
        for field in path.split(".") if path else ():
            obj = obj[field]
        return obj

    try:
        candidate = extract(value, definition["keyPath"])
    except (KeyError, TypeError, IndexError):
        return []
    candidates = (
        candidate
        if definition.get("multiEntry") and isinstance(candidate, list)
        else [candidate]
    )
    keys = {}
    for key in candidates:
        try:
            keys[idb_key(key)] = key
        except ValueError:
            continue
    return list(keys.values())


class BrowserWorld:
    def __init__(self, initial, responses=(), dialogs=()):
        self.state = copy.deepcopy(initial)
        self.responses = list(responses)
        self.dialogs = list(dialogs)

    def call(self, op, p):
        s = self.state
        if op == "dom.commit":
            if "state" in p:
                s["dom"] = copy.deepcopy(p["state"])
            elif isinstance(p.get("html"), str):
                s["dom"] = _html_string_to_dom_snapshot(p["html"], title=p.get("title"))
            elif "body" in p:
                s["dom"] = copy.deepcopy({k: v for k, v in p.items() if k != "eventId"})
            else:
                s["dom"] = apply_dom_patch(s["dom"], p["patch"])
            return
        for area in ("local", "session"):
            prefix = "storage." + area
            if op.startswith(prefix):
                storage = s.setdefault(area, {})
                action = op[len(prefix) :]
                if action == "Set":
                    storage[str(p["key"])] = str(p["value"])
                elif action == "Remove":
                    storage.pop(str(p["key"]), None)
                elif action == "Clear":
                    storage.clear()
                elif action == "Get":
                    return storage.get(str(p["key"]))
                else:
                    raise ValueError(f"unknown storage operation {op}")
                return
        if op.startswith("storage.idb"):
            return self.indexed_db(op, p)
        if op == "storage.cookieSet":
            if p["name"].startswith(("__Host-", "__Secure-")) and not p.get("secure"):
                return
            if p["name"].startswith("__Host-") and (
                "domain" in p or p.get("path") != "/"
            ):
                return
            jar = s.setdefault("cookies", [])
            key = (p["name"], p.get("domain", ""), p.get("path", "/"))
            jar[:] = [
                c
                for c in jar
                if (c["name"], c.get("domain", ""), c.get("path", "/")) != key
            ]
            if int(p.get("maxAge", 1)) > 0:
                jar.append(
                    {
                        "name": p["name"],
                        "value": p["value"],
                        "path": key[2],
                        **({"domain": key[1]} if key[1] else {}),
                        "sameSite": p.get("sameSite", "lax").lower(),
                    }
                )
                jar.sort(key=lambda c: (c["name"], c["path"]))
            return
        if op == "storage.cacheOpen":
            s.setdefault("caches", {}).setdefault(p["cache"], {})
            return
        if op == "storage.cacheRemove":
            caches = s.get("caches", {})
            existed = p["cache"] in caches
            caches.pop(p["cache"], None)
            if not caches:
                s.pop("caches", None)
            return existed
        if op in ("storage.cacheMatch", "storage.cachePut", "storage.cacheDelete"):
            if op == "storage.cacheMatch":
                caches = s.get("caches", {})
                if "cache" in p:
                    return caches.get(p["cache"], {}).get(p["url"])
                return next(
                    (
                        entries[p["url"]]
                        for entries in caches.values()
                        if p["url"] in entries
                    ),
                    None,
                )
            cache = s.setdefault("caches", {}).setdefault(p["cache"], {})
            if op == "storage.cacheDelete":
                return cache.pop(p["url"], None) is not None
            cache[p["url"]] = p["response"]
            return
        if op in ("storage.opfsWrite", "storage.opfsDelete"):
            files = s.setdefault("opfs", {})
            if op.endswith("Delete"):
                files.pop(p["path"], None)
            else:
                files[p["path"]] = p["base64"]
            return
        if op == "http.request":
            for i, fixture in enumerate(self.responses):
                if effects_semantically_match(
                    {"operation": op, "arguments": [p]},
                    {"operation": op, "arguments": [fixture["request"]]},
                ):
                    self.responses.pop(i)
                    s.setdefault("requests", []).append(p)
                    return (
                        ("rejected", fixture["response"])
                        if fixture.get("status") == "rejected"
                        else fixture["response"]
                    )
            raise ValueError("no response fixture for request")
        if op.startswith(("worker.", "ws.", "sse.")):
            domain, action = op.split(".")
            handles = s.setdefault(domain, {})
            key = p[{"worker": "workerId", "ws": "socketId", "sse": "sourceId"}[domain]]
            if action in ("spawn", "connect"):
                if key in handles and not handles[key]["closed"]:
                    raise ValueError("handle already active")
                handles[key] = {"open": p, "messages": [], "closed": False}
            elif handles[key]["closed"]:
                raise ValueError("closed handle")
            elif action in ("postMessage", "send"):
                handles[key]["messages"].append(p)
            elif action in ("close", "terminate"):
                handles[key]["closed"] = True
                handles[key]["close"] = p
            else:
                raise ValueError(op)
            return
        if op in (
            "sw.register",
            "sw.respondWith",
            "sw.skipWaiting",
            "sw.clientsClaim",
            "channel.broadcast",
            "channel.portPost",
            "net.sendBeacon",
            "browser.console",
        ):
            s.setdefault(op, []).append(p)
            return
        if op in ("nav.pushState", "nav.replaceState", "nav.assign"):
            history = s.setdefault("history", [])
            index = s.get("historyIndex", len(history) - 1)
            item = {
                **p,
                "url": urljoin(history[index]["url"] if history else "/", p["url"]),
            }
            if op == "nav.replaceState" and history:
                history[index] = item
            else:
                history[index + 1 :] = [item]
                s["historyIndex"] = index + 1
            return
        if op == "browser.download":
            data = base64.b64decode(p["base64"], validate=True)
            s.setdefault("downloads", []).append(
                {
                    "filename": p["filename"],
                    "mime": p["mime"],
                    "sha256": sha256(data).hexdigest(),
                }
            )
            return
        if op == "browser.clipboardWrite":
            s["clipboard"] = p["text"]
            return
        if op == "browser.clipboardRead":
            return s.get("clipboard", "")
        if op == "browser.timerSchedule":
            s.setdefault("timers", {})[p["timerId"]] = p
            return
        if op == "browser.timerCancel":
            s.setdefault("timers", {}).pop(p["timerId"], None)
            return
        if op == "browser.dialog":
            answer = self.dialogs.pop(0)
            s.setdefault("dialogs", []).append({**p, "response": answer})
            return answer
        raise ValueError(f"unknown browser operation {op}")

    def indexed_db(self, op, p):
        if op == "storage.idbDelete":
            databases = self.state.get("indexedDB", {})
            databases.pop(p["db"], None)
            if not databases:
                self.state.pop("indexedDB", None)
            return
        databases = self.state.setdefault("indexedDB", {})
        db = databases.setdefault(p["db"], {"version": 1, "stores": {}})
        if op in ("storage.idbUpgrade", "storage.idbOpen"):
            version = p.get("version", db["version"])
            if version < db["version"]:
                return "rejected", {"code": "VersionError"}
            db["version"] = version
            for name, schema in p.get("schema", {}).items():
                db["stores"].setdefault(name, {"records": {}})["schema"] = schema
            return {"version": version}
        if op != "storage.idbTx":
            raise ValueError(op)
        stores = copy.deepcopy(db["stores"])
        results = []
        for command in p["operations"]:
            name, action = command["store"], command["op"]
            if name not in p["stores"] or name not in stores:
                return "rejected", {"code": "NotFoundError"}
            records = stores[name]["records"]
            key = json.dumps(
                command.get("key"), ensure_ascii=False, separators=(",", ":")
            )
            if action in ("get", "getKey", "count", "cursor"):
                entries = [
                    (json.loads(pk), json.loads(pk), value)
                    for pk, value in records.items()
                ]
                if "index" in command:
                    definition = next(
                        (
                            idx
                            for idx in stores[name]["schema"]["indexes"]
                            if idx["name"] == command["index"]
                        ),
                        None,
                    )
                    if definition is None:
                        return "rejected", {"code": "NotFoundError"}
                    entries = [
                        (index_key, pk, v)
                        for _, pk, v in entries
                        for index_key in index_keys(v, definition)
                    ]
                if "key" in command:
                    entries = [item for item in entries if item[0] == command["key"]]
                bounds = command.get("range", {})
                if "lower" in bounds:
                    entries = [
                        item
                        for item in entries
                        if idb_key(item[0]) > idb_key(bounds["lower"])
                        or not bounds.get("lowerOpen")
                        and item[0] == bounds["lower"]
                    ]
                if "upper" in bounds:
                    entries = [
                        item
                        for item in entries
                        if idb_key(item[0]) < idb_key(bounds["upper"])
                        or not bounds.get("upperOpen")
                        and item[0] == bounds["upper"]
                    ]
                entries.sort(
                    key=lambda t: (idb_key(t[0]), idb_key(t[1])),
                    reverse=command.get("direction", "next").startswith("prev"),
                )
                if command.get("direction", "").endswith("unique"):
                    entries = [
                        item
                        for i, item in enumerate(entries)
                        if i == 0 or item[0] != entries[i - 1][0]
                    ]
                if action == "cursor":
                    results.append([item[2] for item in entries])
                elif action == "count":
                    results.append(len(entries))
                else:
                    results.append(
                        entries[0][1 if action == "getKey" else 2] if entries else None
                    )
            elif p.get("mode", "readonly") == "readonly":
                return "rejected", {"code": "ReadOnlyError"}
            elif action in ("put", "add"):
                if key in records and action == "add":
                    return "rejected", {"code": "ConstraintError"}
                value = copy.deepcopy(command["value"])
                schema = stores[name].get("schema", {})
                path = schema.get("keyPath")
                if (
                    schema.get("autoIncrement")
                    and isinstance(path, str)
                    and path
                    and isinstance(value, dict)
                ):
                    parent = value
                    *parts, field = path.split(".")
                    for part in parts:
                        parent = parent.setdefault(part, {})
                    parent.setdefault(field, command["key"])
                for definition in stores[name].get("schema", {}).get("indexes", []):
                    if definition.get("unique"):
                        keys = set(map(idb_key, index_keys(value, definition)))
                        if any(
                            keys.intersection(
                                map(idb_key, index_keys(value, definition))
                            )
                            for pk, value in records.items()
                            if pk != key
                        ):
                            return "rejected", {"code": "ConstraintError"}
                records[key] = value
            elif action == "delete":
                records.pop(key, None)
            elif action == "clear":
                records.clear()
            else:
                raise ValueError(action)
        if p.get("abort"):
            return "rejected", {"code": "AbortError"}
        db["stores"] = stores
        return {"results": results}


def dom_patch(previous, current, path=()):
    """Compact semantic replacements. Arrays preserve user-visible ordering."""
    if type(previous) is type(current):
        if isinstance(current, dict) and previous.keys() == current.keys():
            return [
                change
                for k in sorted(current)
                for change in dom_patch(previous[k], current[k], (*path, k))
            ]
        if isinstance(current, list) and len(previous) == len(current):
            return [
                change
                for i, (a, b) in enumerate(zip(previous, current))
                for change in dom_patch(a, b, (*path, i))
            ]
        if current == previous:
            return []
    return [{"path": list(path), "value": current}]


def apply_dom_patch(state, patch):
    state = copy.deepcopy(state)
    for change in patch:
        path = change["path"]
        if not path:
            state = copy.deepcopy(change["value"])
            continue
        parent = state
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = copy.deepcopy(change["value"])
    return state


_VOID_HTML_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
)


def _html_string_to_dom_body(html_text: str) -> dict[str, Any]:
    """Parse an HTML fragment/body string into a canonical `{tag, attrs?, children?}` DOM tree."""
    from html.parser import HTMLParser

    _IGNORED_HTML_TAGS = frozenset({"script", "style", "noscript", "template"})

    class _DomBuilder(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.root: dict[str, Any] = {"tag": "body", "children": []}
            self.stack: list[dict[str, Any]] = [self.root]
            self.skip_depth: int = 0

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            t = tag.lower()
            if self.skip_depth > 0:
                if t not in _VOID_HTML_TAGS:
                    self.skip_depth += 1
                return
            if t in _IGNORED_HTML_TAGS:
                self.skip_depth = 1
                return
            if t == "body" and len(self.stack) == 1 and not self.root["children"]:
                if attrs:
                    self.root["attrs"] = {k: ("" if v is None else v) for k, v in attrs}
                return
            node_d: dict[str, Any] = {"tag": t}
            if attrs:
                node_d["attrs"] = {k: ("" if v is None else v) for k, v in attrs}
            if t not in _VOID_HTML_TAGS:
                node_d["children"] = []
            self.stack[-1].setdefault("children", []).append(node_d)
            if t not in _VOID_HTML_TAGS:
                self.stack.append(node_d)

        def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if self.skip_depth > 0:
                return
            t = tag.lower()
            if t in _IGNORED_HTML_TAGS:
                return
            node_d: dict[str, Any] = {"tag": t}
            if attrs:
                node_d["attrs"] = {k: ("" if v is None else v) for k, v in attrs}
            self.stack[-1].setdefault("children", []).append(node_d)

        def handle_endtag(self, tag: str) -> None:
            t = tag.lower()
            if self.skip_depth > 0:
                self.skip_depth -= 1
                return
            for i in range(len(self.stack) - 1, 0, -1):
                if self.stack[i].get("tag") == t:
                    del self.stack[i:]
                    break

        def handle_data(self, data: str) -> None:
            if self.skip_depth > 0 or not data:
                return
            parent = self.stack[-1]
            if parent.get("tag") in ("pre", "textarea") or data.strip():
                parent.setdefault("children", []).append(data)

    parser = _DomBuilder()
    parser.feed(html_text)
    parser.close()

    def _prune(n: Any) -> Any:
        if not isinstance(n, dict):
            return n
        out = dict(n)
        if "children" in out:
            kids = [_prune(c) for c in out["children"]]
            if kids:
                out["children"] = kids
            else:
                out.pop("children", None)
        return out

    return _prune(parser.root)


def _html_string_to_dom_snapshot(html_text: str, title: str | None = None) -> dict[str, Any]:
    """Convert an HTML fragment or full document string into `{title?, body}`."""
    extracted_title = title
    text = html_text
    if extracted_title is None:
        m_title = re.search(r"<title[^>]*>(.*?)</title>", text, flags=re.IGNORECASE | re.DOTALL)
        if m_title:
            extracted_title = re.sub(r"[ \t\n\r\f]+", " ", m_title.group(1)).strip()
    m_body = re.search(r"(<body\b[^>]*>.*?</body>)", text, flags=re.IGNORECASE | re.DOTALL)
    body_html = m_body.group(1) if m_body else re.sub(
        r"<head\b[^>]*>.*?</head>|<!DOCTYPE[^>]*>|</?html\b[^>]*>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    snap: dict[str, Any] = {"body": _html_string_to_dom_body(body_html)}
    if extracted_title is not None:
        snap["title"] = extracted_title
    return snap


def _normalize_inline_handler_attr(val: str) -> str:
    """Normalize trivial quote/whitespace differences in inline JS event handler attrs."""
    s = re.sub(r"[ \t\n\r\f]+", " ", val).strip().rstrip(";").strip()
    if "'" in s and '"' not in s:
        s = s.replace("'", '"')
    return s


def _normalize_inline_style_attr(val: str) -> str:
    """Normalize trivial whitespace/semicolon differences in inline CSS `style` attrs."""
    parts: list[str] = []
    for raw_decl in val.split(";"):
        decl = raw_decl.strip()
        if not decl:
            continue
        if ":" in decl:
            prop, prop_val = decl.split(":", 1)
            prop = prop.strip().lower()
            prop_val = re.sub(r"[ \t\n\r\f]+", " ", prop_val).strip()
            if prop:
                parts.append(f"{prop}: {prop_val}")
        else:
            parts.append(re.sub(r"[ \t\n\r\f]+", " ", decl))
    return "; ".join(parts)


_INERT_DOM_TAGS = frozenset({"script", "style", "noscript", "template"})


def _dom_tree_has_focused(node: Any) -> bool:
    if isinstance(node, dict):
        if "focused" in node:
            return True
        for group in ("children", "shadow"):
            if any(_dom_tree_has_focused(c) for c in (node.get(group) or [])):
                return True
    elif isinstance(node, list):
        return any(_dom_tree_has_focused(c) for c in node)
    return False


def normalized_dom(snapshot, *, drop_focus: bool = False):
    """Collapse layout whitespace in HTML text while retaining preformatted and form values."""
    if not isinstance(snapshot, dict) or "body" not in snapshot:
        return snapshot

    def node(value, inherited=False):
        if isinstance(value, str):
            return value if inherited else re.sub(r"[ \t\n\r\f]+", " ", value).strip()
        if not isinstance(value, dict):
            return value
        # Canonicalize explicit text-node objects `{"tag": "#text", "text": "..."}`
        # or `{"type": "text", "value"|"text": "..."}` -> plain string
        if value.get("tag") == "#text" and isinstance(value.get("text"), str):
            t_val = value["text"]
            return t_val if inherited else re.sub(r"[ \t\n\r\f]+", " ", t_val).strip()
        if value.get("type") == "text":
            t_val = value.get("value") if isinstance(value.get("value"), str) else value.get("text")
            if isinstance(t_val, str):
                return t_val if inherited else re.sub(r"[ \t\n\r\f]+", " ", t_val).strip()
        tag = value.get("tag")
        keep = (
            inherited
            or tag in ("pre", "textarea")
            or value.get("preserveWhitespace", False)
        )
        result = dict(value)
        attrs = result.get("attrs")
        if isinstance(attrs, dict):
            norm_attrs = {}
            for ak, av in attrs.items():
                if ak == "value" and tag in ("input", "textarea", "option", "select"):
                    if "value" not in result and isinstance(av, str) and av != "":
                        result["value"] = av
                    continue
                if ak == "checked" and tag == "input":
                    if "checked" not in result and av not in ("false", "0", False):
                        result["checked"] = True
                    continue
                if isinstance(ak, str) and ak.lower().startswith("on") and isinstance(av, str):
                    norm_attrs[ak] = _normalize_inline_handler_attr(av)
                elif isinstance(ak, str) and ak.lower() == "style" and isinstance(av, str):
                    norm_style = _normalize_inline_style_attr(av)
                    if norm_style:
                        norm_attrs[ak] = norm_style
                else:
                    norm_attrs[ak] = av
            if norm_attrs:
                result["attrs"] = norm_attrs
            else:
                result.pop("attrs", None)
        elif attrs == {}:
            result.pop("attrs", None)
        if tag in ("input", "textarea", "option", "button") and result.get("value") == "":
            result.pop("value", None)
        if tag == "input" and result.get("checked") is False:
            result.pop("checked", None)
        if drop_focus or (tag == "body" and result.get("focused") is True):
            result.pop("focused", None)
        # Canonicalize inline element `"text": "..."` shorthand into canonical `"children": [...]`
        shorthand_text = result.pop("text", None) if isinstance(result.get("text"), str) else None
        for group in ("children", "shadow"):
            if group in value:
                norm_kids = [
                    nk for nk in (
                        node(child, keep) for child in value[group]
                        if not (isinstance(child, dict) and str(child.get("tag", "")).lower() in _INERT_DOM_TAGS)
                    )
                    if not (isinstance(nk, str) and not keep and nk == "")
                ]
                if norm_kids:
                    result[group] = norm_kids
                else:
                    result.pop(group, None)
        if tag == "select" and "value" not in result and isinstance(result.get("children"), list):
            # HTML <select> defaults to its selected <option> (or first <option>) value.
            opts = [c for c in result["children"] if isinstance(c, dict) and c.get("tag") == "option"]
            if opts:
                chosen = next(
                    (o for o in opts if isinstance(o.get("attrs"), dict) and "selected" in o["attrs"]),
                    opts[0],
                )
                opt_val = chosen.get("value")
                if not opt_val and isinstance(chosen.get("children"), list) and chosen["children"]:
                    if isinstance(chosen["children"][0], str):
                        opt_val = chosen["children"][0]
                if isinstance(opt_val, str) and opt_val != "":
                    result["value"] = opt_val
        if shorthand_text is not None:
            norm_txt = node(shorthand_text, keep)
            if norm_txt != "":
                existing = result.get("children")
                if isinstance(existing, list):
                    result["children"] = existing + [norm_txt]
                else:
                    result["children"] = [norm_txt]
        return result

    body_val = snapshot["body"]
    if isinstance(body_val, str) and "<" in body_val and ">" in body_val:
        body_val = _html_string_to_dom_body(body_val)
    return {**snapshot, "body": node(body_val)}


def semantic_dom_effect(effect, previous):
    """Expand a recorded or predicted mutation batch against its preceding DOM."""
    if effect.get("operation") != "dom.commit":
        return effect
    (payload,) = effect["arguments"]
    if "state" in payload:
        state = payload["state"]
        out_payload = {k: v for k, v in payload.items() if k not in ("state", "patch", "html")}
    elif isinstance(payload.get("html"), str):
        state = _html_string_to_dom_snapshot(payload["html"], title=payload.get("title"))
        out_payload = {k: v for k, v in payload.items() if k not in ("state", "patch", "html", "title")}
    elif "patch" in payload:
        state = apply_dom_patch(previous, payload["patch"])
        out_payload = {k: v for k, v in payload.items() if k not in ("state", "patch", "html")}
    elif "body" in payload:
        state = {k: v for k, v in payload.items() if k != "eventId"}
        out_payload = {k: v for k, v in payload.items() if k == "eventId"}
    else:
        state = apply_dom_patch(previous, payload["patch"])
        out_payload = {k: v for k, v in payload.items() if k not in ("state", "patch", "html")}
    out_payload["state"] = state
    return {**effect, "arguments": [out_payload]}


def expand_dom_trace(effects):
    previous = None
    expanded = []
    for effect in effects:
        canonical = semantic_dom_effect(effect, previous)
        if canonical.get("operation") == "dom.commit":
            previous = canonical["arguments"][0]["state"]
        expanded.append(canonical)
    return expanded
