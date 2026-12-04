"""Measure settled interaction calls in readable trajectories and their split lineage."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


GROUPS = {
    "static_pull": "fs.readText fs.writeText fs.unlink fs.exists fs.readdir fs.stat env.get kv.get kv.set kv.delete",
    "outbound_v2_effects": "proc.exec db.query db.exec net.connect net.read net.write net.close fs.readBytes fs.writeBytes fs.chmod fs.symlink fs.rename fs.lock fs.unlock time.now time.sleep rand.bytes http.request http.get",
    "interactive_streams_and_pipes": "io.readLine io.read io.write proc.spawn proc.write proc.read proc.wait",
    "reactive_push_and_signals": "event.recv event.reply",
    "concurrent_external_mutations": "",
    "browser_inverted_execution": "",
    "closed_loop_ui_and_physical": "",
}
SURFACES = {
    "dom_mutations": "dom.commit", "shadow_dom": "", "aria_focus": "",
    "local_storage": "storage.localSet storage.localRemove storage.localClear storage.localGet",
    "session_storage": "storage.sessionSet storage.sessionRemove storage.sessionClear storage.sessionGet",
    "indexeddb": "storage.idbOpen storage.idbUpgrade storage.idbTx", "cookies": "storage.cookieSet",
    "cache_api": "storage.cachePut storage.cacheDelete storage.cacheMatch",
    "opfs": "storage.opfsWrite storage.opfsDelete", "web_worker": "worker.spawn worker.postMessage worker.terminate",
    "shared_worker": "", "service_worker": "sw.register sw.respondWith sw.skipWaiting sw.clientsClaim",
    "broadcast_channel": "channel.broadcast", "post_message": "channel.portPost",
    "fetch_xhr": "http.request http.get", "websocket": "ws.connect ws.send ws.close",
    "sse": "sse.connect sse.close", "send_beacon": "net.sendBeacon",
    "history_nav": "nav.pushState nav.replaceState nav.assign",
    "downloads_blob": "browser.download", "clipboard": "browser.clipboardRead browser.clipboardWrite",
    "timers_raf": "browser.timerSchedule browser.timerCancel", "console_errors": "browser.console",
    "dialogs": "browser.dialog",
}
CLASS = {op: k for k, ops in GROUPS.items() for op in ops.split()}
SURFACE = {op: k for k, ops in SURFACES.items() for op in ops.split()}


def exchanges(messages):
    """Match observations only to calls in the immediately preceding assistant batch."""
    pending = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "assistant":
            pending = [(c.get("id"), c.get("function", {}).get("name"))
                       for c in msg.get("tool_calls", []) if isinstance(c, dict)]
            content = msg.get("content")
            if not pending and isinstance(content, str):
                for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", content, re.S):
                    try:
                        call = json.loads(block)
                    except ValueError:
                        continue
                    if isinstance(call, dict):
                        pending.append((None, call.get("name")))
        elif msg.get("role") == "tool":
            for i, (cid, op) in enumerate(pending):
                if op and msg.get("name", op) == op and msg.get("tool_call_id") == cid:
                    pending.pop(i)
                    yield op, msg.get("content")
                    break
        else:
            pending = []


def lineage(row):
    task = row.get("task") or {}
    meta = row.get("metadata") or {}
    repo = meta.get("oss_repo") or meta.get("repo") or row.get("repo")
    keys = set()
    if isinstance(repo, str) and repo:
        repo = re.sub(r"^(https?://github.com/|git@github.com:)", "", repo.lower()).rstrip("/").removesuffix(".git")
        keys.add(("repo", repo))
    for k, value in (("id", row.get("id")), ("commit", meta.get("oss_commit")),
                     ("source", row.get("sourceHash"))):
        if isinstance(value, str) and value:
            keys.add((k, value))
    if isinstance(task, dict):
        for value in (task.get("files") or {}).values() if isinstance(task.get("files"), dict) else ():
            if isinstance(value, str):
                keys.add(("file", sha256(value.encode()).hexdigest()))
    return keys


def summarize(paths):
    stats = defaultdict(lambda: defaultdict(set))
    counts = Counter()
    modes = Counter()
    splits = defaultdict(set)
    browser = Counter(dict.fromkeys(SURFACES, 0))
    errors = []
    inputs = []
    metric_records = []
    for path in sorted(set(map(Path, paths))):
        inputs.append(str(path))
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected an object")
                    if path.name == "metrics.jsonl":
                        if "interaction_surface" in row:
                            metric_records.append(row["interaction_surface"])
                        continue
                    if not isinstance(row.get("messages"), list) and not row.get("id"):
                        continue
                    keys = lineage(row)
                    uid = str(row.get("id") or f"{path}:{number}")
                    split = row.get("split") or path.stem
                    if split in ("val", "validation", "test", "holdout") or "bench" in path.parent.name:
                        split = "eval"
                    if split in ("train", "eval"):
                        splits[split].update(keys)
                    calls = list(exchanges(row.get("messages", [])))
                    ops = [op for op, _ in calls]
                    inverted = "event.recv" in ops and "dom.commit" in ops
                    classified = []
                    for op, result in calls:
                        group = CLASS.get(op)
                        if op in SURFACE and (inverted or op not in CLASS):
                            group = "browser_inverted_execution"
                            browser[SURFACE[op]] += 1
                        if op.startswith(("ui.", "desktop.", "scpi.", "visa.", "epics.", "mujoco.")):
                            group = "closed_loop_ui_and_physical"
                        if group:
                            classified.append((group, op))
                    groups = {g for g, _ in classified}
                    mode = ("live_reactive_push" if "event.recv" in ops else
                            "live_closed_loop_env" if "closed_loop_ui_and_physical" in groups else
                            "live_bridge_pull" if calls else "single_turn_static")
                    modes[mode] += 1
                    for group, op in classified:
                        for k in (("classes", group), ("operations", op)):
                            s = stats[k]
                            counts[k] += 1
                            s["rows"].add(uid)
                            s["keys"].update(keys)
                            s["repos"].update(v for t, v in keys if t == "repo")
                            lang = row.get("language") or (row.get("task") or {}).get("language")
                            if lang:
                                s["languages"].add(lang)
                            if (row.get("verifier") or {}).get("triggered_faults"):
                                s["faults"].add(uid)
                            if op == "event.recv":
                                s["pushes"].add((uid, counts[k]))
                except (ValueError, AttributeError, TypeError) as exc:
                    errors.append(f"{path}:{number}: {exc}")
    overlap = splits["train"] & splits["eval"]
    result = {"inputs": inputs, "interaction_modes": dict(modes), "classes": {}, "operations": {},
              "browser_surfaces": dict(browser), "lineage_overlap": sorted(overlap),
              "metric_summaries": metric_records, "errors": errors}
    for key in GROUPS:
        stats["classes", key]
    for (kind, name), s in sorted(stats.items()):
        result[kind][name] = dict(total_calls=counts[kind, name], distinct_rows=len(s["rows"]),
                                    distinct_oss_repos=len(s["repos"]), distinct_languages=len(s["languages"]),
                                    fault_injected_rows=len(s["faults"]), multi_turn_push_events=len(s["pushes"]),
                                    train_vs_eval_disjoint_ok=(not bool(s["keys"] & overlap)
                                    if s["repos"] and all(splits.values()) else None))
    return result


def compact(ledger):
    return {k: v["total_calls"] for k, v in ledger["classes"].items()}
