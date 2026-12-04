"""Semantic browser world shared by recorded journeys and Bridge sessions."""
from __future__ import annotations

import base64
import copy
from hashlib import sha256
import json
from urllib.parse import urljoin

from .causal_dag import effects_semantically_match


class BrowserWorld:
    def __init__(self, initial, responses=()):
        self.state = copy.deepcopy(initial)
        self.responses = list(responses)

    def call(self, op, p):
        s = self.state
        if op == "dom.commit":
            s["dom"] = copy.deepcopy(p["state"])
            return
        for area in ("local", "session"):
            prefix = "storage." + area
            if op.startswith(prefix):
                storage = s.setdefault(area, {})
                action = op[len(prefix):]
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
            jar = s.setdefault("cookies", [])
            key = (p["name"], p.get("domain", ""), p.get("path", "/"))
            jar[:] = [c for c in jar if (c["name"],c.get("domain",""),c.get("path","/")) != key]
            if int(p.get("maxAge", 1)) > 0:
                jar.append(copy.deepcopy(p))
            return
        if op in ("storage.cacheMatch", "storage.cachePut", "storage.cacheDelete"):
            cache = s.setdefault("caches", {}).setdefault(p["cache"], {})
            if op == "storage.cacheMatch":
                return cache.get(p["url"])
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
                if effects_semantically_match({"operation":op,"arguments":[p]},
                                              {"operation":op,"arguments":[fixture["request"]]}):
                    self.responses.pop(i)
                    s.setdefault("requests", []).append(p)
                    return fixture["response"]
            raise ValueError("no response fixture for request")
        if op.startswith(("worker.", "ws.", "sse.")):
            domain, action = op.split(".")
            handles = s.setdefault(domain, {})
            key = p[{"worker":"workerId","ws":"socketId","sse":"sourceId"}[domain]]
            if action in ("spawn","connect"):
                if key in handles and not handles[key]["closed"]:
                    raise ValueError("handle already active")
                handles[key] = {"open":p, "messages":[], "closed":False}
            elif handles[key]["closed"]:
                raise ValueError("closed handle")
            elif action in ("postMessage","send"):
                handles[key]["messages"].append(p)
            elif action in ("close","terminate"):
                handles[key]["closed"] = True
                handles[key]["close"] = p
            else:
                raise ValueError(op)
            return
        if op in ("sw.register","sw.respondWith","sw.skipWaiting","sw.clientsClaim",
                  "channel.broadcast","channel.portPost","net.sendBeacon","browser.console"):
            s.setdefault(op, []).append(p)
            return
        if op in ("nav.pushState","nav.replaceState","nav.assign"):
            history = s.setdefault("history", [])
            index = s.get("historyIndex",len(history)-1)
            item = {**p, "url":urljoin(history[index]["url"] if history else "/",p["url"])}
            if op == "nav.replaceState" and history:
                history[index] = item
            else:
                history[index+1:] = [item]
                s["historyIndex"] = index+1
            return
        if op == "browser.download":
            data = base64.b64decode(p["base64"], validate=True)
            s.setdefault("downloads", []).append({"filename":p["filename"],"mime":p["mime"],
                                                  "sha256":sha256(data).hexdigest()})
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
            s.setdefault("dialogs", []).append(p)
            return p.get("response")
        raise ValueError(f"unknown browser operation {op}")

    def indexed_db(self, op, p):
        databases = self.state.setdefault("indexedDB", {})
        db = databases.setdefault(p["db"], {"version":1,"stores":{}})
        if op in ("storage.idbUpgrade", "storage.idbOpen"):
            version = p.get("version", db["version"])
            if version < db["version"]:
                return "rejected", {"code":"VersionError"}
            db["version"] = version
            for name, schema in p.get("schema", {}).items():
                db["stores"].setdefault(name, {"records":{}})["schema"] = schema
            return {"version":version}
        if op != "storage.idbTx":
            raise ValueError(op)
        stores = copy.deepcopy(db["stores"])
        results = []
        for command in p["operations"]:
            name, action = command["store"], command["op"]
            if name not in p["stores"] or name not in stores:
                return "rejected", {"code":"NotFoundError"}
            records = stores[name]["records"]
            key = json.dumps(command.get("key"), ensure_ascii=False, separators=(",",":"))
            if action == "get":
                results.append(records.get(key))
            elif action == "cursor":
                results.append([records[k] for k in sorted(records)])
            elif p.get("mode", "readonly") == "readonly":
                return "rejected", {"code":"ReadOnlyError"}
            elif action in ("put", "add"):
                if key in records and action == "add":
                    return "rejected", {"code":"ConstraintError"}
                records[key] = command["value"]
            elif action == "delete":
                records.pop(key, None)
            elif action == "clear":
                records.clear()
            else:
                raise ValueError(action)
        if p.get("abort"):
            return "rejected", {"code":"AbortError"}
        db["stores"] = stores
        return {"results":results}
