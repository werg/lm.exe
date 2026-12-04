#!/usr/bin/env python3
"""Replay pinned, licensed static web apps in Chromium and invert their interactions."""

import argparse
import base64
import time
from contextlib import contextmanager
import datetime
import functools
import http.client
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
from urllib.parse import unquote, urlsplit

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multilang.reactive import verified_messages
from tinker_multilang.browser_world import dom_patch, playwright_event
from tinker_multilang.browser_fixtures import BrowserFixtureServer

INIT = "\n".join(
    (ROOT / "training/tinker_multilang" / name).read_text()
    for name in ("browser_recorder.js", "browser_channels.js", "browser_storage.js")
)


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@contextmanager
def serve(directory):
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(QuietHandler, directory=directory)
    ) as server:
        thread = threading.Thread(
            target=lambda: server.serve_forever(poll_interval=0.02)
        )
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def effect(op, args, result=None):
    return {"operation": op, "arguments": [args], "result": result}


def drive(page, action):
    op, p = action["name"], action.get("arguments", {})
    if op in ("ui.click", "click"):
        page.locator(p["selector"]).click(timeout=2500, force=True)
    elif op in ("ui.type", "fill"):
        page.locator(p["selector"]).fill(p["text"], timeout=2500)
    elif op == "press":
        page.locator(p["selector"]).press(p["key"])
    elif op == "select":
        page.locator(p["selector"]).select_option(p["value"])
    elif op == "drag":
        page.drag_and_drop(p["source"], p["target"])
    elif op == "draw":
        rect = page.locator(p["selector"]).bounding_box()
        if not rect:
            raise ValueError("drawing surface missing")

        def move(point):
            page.mouse.move(
                rect["x"] + point[0] * rect["width"],
                rect["y"] + point[1] * rect["height"],
                steps=4,
            )

        move(p["from"])
        page.mouse.down()
        try:
            move(p["to"])
        finally:
            page.mouse.up()
    elif op == "scroll":
        page.mouse.wheel(p.get("dx", 0), p.get("dy", 0))
    elif op == "resize":
        page.set_viewport_size(p)
    elif op in ("online", "offline"):
        page.context.set_offline(op == "offline")
    elif op == "navigate":
        page.goto(
            page.url.split("/", 3)[0]
            + "//"
            + urlsplit(page.url).netloc
            + "/"
            + p["path"].lstrip("/"),
            wait_until="load",
        )
    elif op == "popstate":
        (page.go_forward if p.get("direction") == "forward" else page.go_back)()
    elif op == "check":
        page.locator(p["selector"]).check(force=True)
    elif op == "upload":
        page.locator(p["selector"]).set_input_files(
            {
                "name": p["name"],
                "mimeType": p["mime"],
                "buffer": base64.b64decode(p["base64"], validate=True),
            }
        )
    elif op == "storage_event":
        with page.context.new_page() as peer:
            peer.goto(page.url, wait_until="load")
            peer.evaluate(
                "p=>p.value===null?localStorage.removeItem(p.key):localStorage.setItem(p.key,p.value)",
                p,
            )
    elif op == "broadcast_msg":
        with page.context.new_page() as peer:
            peer.goto(page.url, wait_until="load")
            peer.evaluate(
                "p=>{const c=new BroadcastChannel(p.name);c.postMessage(p.data);c.close()}",
                p,
            )
    elif op == "peer_actions":
        steps = p["actions"]
        if not 1 <= len(steps) <= 6 or any(
            step["name"] not in {"click", "fill", "press"} for step in steps
        ):
            raise ValueError("invalid peer tab actions")
        with page.context.new_page() as peer:
            peer.goto(page.url, wait_until="load")
            for step in steps:
                drive(peer, step)
    elif op == "visibility":
        page.evaluate(
            "v=>{Object.defineProperty(document,'visibilityState',{configurable:true,get:()=>v});document.dispatchEvent(new Event('visibilitychange'))}",
            p["state"],
        )
    elif op == "timer":
        page.clock.run_for(p["ms"])
    else:
        raise ValueError(f"unsupported journey action {op}")


TEXT_ASSETS = {
    ".html",
    ".htm",
    ".js",
    ".css",
    ".json",
    ".mjs",
    ".cjs",
    ".svg",
    ".ts",
    ".tsx",
    ".jsx",
    ".webmanifest",
    ".map",
    ".txt",
    ".xml",
}


def loaded_files(folder, requests):
    """Mount only bytes actually served; include local source maps and their source files."""
    folder = folder.resolve()
    todo = {
        unquote(urlsplit(req["path"]).path).lstrip("/")
        for req in requests
        if req.get("method") in ("GET", "HEAD")
    }
    files = {}
    seen = set()
    total = 0
    while todo:
        rel = todo.pop()
        asset = (folder / rel).resolve()
        if asset.is_dir():
            asset = (asset / "index.html").resolve()
        if not asset.is_relative_to(folder) or not asset.is_file() or asset in seen:
            continue
        seen.add(asset)
        size = asset.stat().st_size
        total += size
        if size > 8 * 1024 * 1024 or total > 32 * 1024 * 1024:
            raise ValueError("loaded asset budget exceeded")
        key = asset.relative_to(folder).as_posix()
        raw = asset.read_bytes()
        if asset.suffix.lower() not in TEXT_ASSETS:
            files[key + ".base64"] = base64.b64encode(raw).decode()
            continue
        source = raw.decode()
        files[key] = source
        related = []
        if asset.suffix in (".js", ".css", ".mjs"):
            related = re.findall(r"sourceMappingURL=([^\s*]+)", source)
        if asset.suffix == ".map":
            desc = json.loads(source)
            related = [
                str(Path(desc.get("sourceRoot") or ".") / name)
                for name in desc.get("sources", [])
            ]
        for name in related:
            if not urlsplit(name).scheme:
                todo.add((Path(key).parent / unquote(urlsplit(name).path)).as_posix())
    return dict(sorted(files.items()))


@contextmanager
def chromium(executable="/usr/bin/google-chrome"):
    """Own Chromium, including orphaned renderer/crash-handler children, on Linux."""
    import ctypes
    import signal

    libc = ctypes.CDLL(None, use_errno=True)
    old = ctypes.c_int()
    if libc.prctl(37, ctypes.byref(old), 0, 0, 0) or libc.prctl(36, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "cannot establish browser subreaper")

    def children():
        return {
            int(pid)
            for task in Path("/proc/self/task").glob("*/children")
            if task.exists()
            for pid in task.read_text().split()
        }

    before = children()
    browser_group = None
    try:
        with sync_playwright() as pw, pw.chromium.launch(
            executable_path=executable
        ) as chrome:
            processes = chrome.new_browser_cdp_session().send(
                "SystemInfo.getProcessInfo"
            )
            pid = next(
                p["id"] for p in processes["processInfo"] if p["type"] == "browser"
            )
            browser_group = os.getpgid(pid)
            yield chrome
    finally:
        try:
            deadline = time.monotonic() + 3
            while True:
                adopted = []
                for pid in children() - before:
                    try:
                        name = Path(f"/proc/{pid}/comm").read_text().strip()
                        if (
                            name.startswith(("chrome", "chromium"))
                            or os.getpgid(pid) == browser_group != os.getpgrp()
                        ) and not os.waitpid(pid, os.WNOHANG)[0]:
                            adopted.append(pid)
                    except (ChildProcessError, ProcessLookupError, FileNotFoundError):
                        pass
                if not adopted:
                    break
                for pid in adopted:
                    try:
                        os.kill(
                            pid,
                            (
                                signal.SIGKILL
                                if time.monotonic() > deadline
                                else signal.SIGTERM
                            ),
                        )
                    except ProcessLookupError:
                        pass
                time.sleep(0.025)
        finally:
            libc.prctl(36, old.value, 0, 0, 0)


def capture(chrome, folder, spec):
    files, events, trace = {}, [], []
    with BrowserFixtureServer(folder, spec) as server, chrome.new_context(
        viewport={"width": 800, "height": 600}, timezone_id="UTC"
    ) as ctx:
        worker_script = (
            ROOT / "training/tinker_multilang/browser_service_worker.js"
        ).read_text()
        if spec.get("serviceWorker"):
            ctx.on("serviceworker", lambda worker: worker.evaluate(worker_script))
        previous_pages = []
        origin = server.origin
        page = ctx.new_page()
        page.set_default_timeout(6500)
        ctx.grant_permissions(["clipboard-read", "clipboard-write"])
        # A stable virtual time and local origin make independent captures comparable.
        epoch = datetime.datetime(2025, 1, 15, 12, tzinfo=datetime.timezone.utc)
        page.clock.install(time=epoch - datetime.timedelta(seconds=60))
        page.clock.pause_at(epoch + datetime.timedelta(seconds=1))
        aliases = spec.get("endpointAliases", {})
        if any(
            not path.startswith("/") or path.startswith("//")
            for path in aliases.values()
        ):
            raise ValueError("fixture aliases must be origin-relative")
        ctx.add_init_script(
            "window.__fixtureEndpointAliases = " + json.dumps(aliases) + ";\n" + INIT
        )
        if "randomSeed" in spec:
            seed = spec["randomSeed"]
            if not isinstance(seed, int) or not 1 <= seed <= 0xFFFFFFFF:
                raise ValueError("invalid browser random seed")
            ctx.add_init_script(
                f"(() => {{ let state = {seed}; Math.random = () => {{ "
                "state = (Math.imul(1664525, state) + 1013904223) >>> 0; "
                "return state / 4294967296; }; })();"
            )
        beacon_routes = spec.get("beaconRoutes", {})
        if any(
            not path.startswith("/beacons/") or "?" in path
            for path in beacon_routes.values()
        ):
            raise ValueError("invalid loopback beacon endpoint")
        if len(set(beacon_routes.values())) != len(beacon_routes):
            raise ValueError("beacon fixture paths must be unique")
        assets = {}
        served_aliases = set()
        for url, relative in spec.get("assetAliases", {}).items():
            path = (folder / relative).resolve()
            if (
                not path.is_relative_to(folder)
                or not path.is_file()
                or path.stat().st_size > 8 * 1024 * 1024
            ):
                raise ValueError(f"invalid pinned asset alias {relative}")
            assets[url] = path

        delivered_beacons = []

        def route_request(route):
            url = route.request.url
            local_url = (
                url.removeprefix(origin) if url.startswith(origin + "/") else url
            )
            if local_url in assets and route.request.method == "GET":
                path = assets[local_url]
                served_aliases.add(path.relative_to(folder).as_posix())
                route.fulfill(
                    path=path,
                    headers={
                        "Access-Control-Allow-Origin": "*",
                        "Content-Type": mimetypes.guess_type(path)[0]
                        or "application/octet-stream",
                    },
                )
            elif url.startswith(origin + "/"):
                route.continue_()
            elif (
                route.request.url in beacon_routes
                and route.request.method == "POST"
                and route.request.resource_type == "ping"
            ):
                # Keep the application URL intact and deliver the actual Chromium POST locally.
                path = beacon_routes[route.request.url]
                data = route.request.post_data_buffer or b""
                conn = http.client.HTTPConnection(urlsplit(origin).netloc, timeout=3)
                try:
                    conn.request(
                        "POST",
                        path,
                        data,
                        {
                            "Content-Type": route.request.headers.get(
                                "content-type", "application/octet-stream"
                            )
                        },
                    )
                    reply = conn.getresponse()
                    route.fulfill(status=reply.status, body=reply.read())
                finally:
                    conn.close()
                delivered_beacons.append(
                    {"url": route.request.url, "body": data.decode()}
                )
            else:
                route.abort()

        if spec.get("conformance"):
            ctx.add_init_script("""
              addEventListener('load', () => {
                if (typeof add_completion_callback === 'function')
                  add_completion_callback((tests,status) => {
                    window.__recordedConformancePassed = status.status === 0 &&
                      tests.length > 0 && tests.every(t => t.status === t.PASS);
                  });
              });
            """)
        ctx.route("**/*", route_request)
        ctx.route_web_socket(
            "**/*",
            lambda route: (
                route.connect_to_server()
                if urlsplit(route.url).netloc == urlsplit(origin).netloc
                and urlsplit(route.url).path in server.ws_paths
                else route.close(code=1000, reason="outside the episode")
            ),
        )
        cdp = ctx.new_cdp_session(page)
        cdp.send("Network.enable")
        cdp.send("Accessibility.enable")
        pending = []
        worker_network = []
        worker_requests = []
        dialogs = []
        downloads = []

        def dialog(d):
            answer = spec.get("dialogs", {}).get(d.message)
            if d.type == "confirm":
                answer = bool(answer)
            elif d.type == "alert":
                answer = None
            dialogs.append(
                effect(
                    "browser.dialog",
                    {"type": d.type, "message": d.message},
                    answer,
                )
            )
            if d.type == "prompt" and answer is not None:
                d.accept(str(answer))
            elif d.type == "alert" or d.type == "confirm" and answer:
                d.accept()
            else:
                d.dismiss()

        page.on("dialog", dialog)
        page.on("download", lambda item: downloads.append(item))
        cdp.send("Target.setDiscoverTargets", {"discover": True})
        cdp.send("Runtime.enable")

        def request(req):
            if req.url.startswith(origin + "/"):
                if req.resource_type in ("fetch", "xhr"):
                    (worker_network if req.service_worker else pending).append(req)

        ctx.on("request", request)
        entry_path = spec.get("entryPath", spec["entry"])
        if entry_path.startswith(("/", chr(92))) or ".." in urlsplit(
            entry_path
        ).path.split("/"):
            raise ValueError("invalid loopback entry path")
        actions = [
            {"name": "navigate", "arguments": {"path": entry_path}},
            *spec["actions"],
        ]
        prior_storage = {"local": {}, "session": {}}
        for i, action in enumerate(actions):
            beacon_start = len(delivered_beacons)
            event = playwright_event(
                {"eventId": f"e{i}", "kind": "playwright_action", **action}
            )
            events.append(event)
            trace.append(effect("event.recv", {"timeoutMs": 5000}, event))
            if action["name"] in ("ws_frame", "sse_event"):
                server.send(action["name"], action["arguments"])
            elif i:
                if action["name"] == "navigate":
                    previous_pages.append(
                        page.evaluate("window.__reactiveChannelState()")
                    )
                if action.get("download"):
                    with page.expect_download(timeout=6000):
                        drive(page, action)
                        page.clock.run_for(50)
                else:
                    drive(page, action)
            else:
                page.goto(origin + "/" + entry_path, wait_until="load", timeout=10000)
            if (
                spec.get("serviceWorker")
                and action["name"] == "navigate"
                and not spec.get("conformance")
            ):
                page.wait_for_function(
                    "() => !!navigator.serviceWorker.controller || window.__reactiveEffects.some(e=>e.operation==='sw.register')",
                    polling=20,
                    timeout=5000,
                )
                page.wait_for_function(
                    "() => navigator.serviceWorker.ready.then(()=>true)",
                    timeout=6000,
                )
                if spec.get("waitForWorkerControl"):
                    page.wait_for_function(
                        "() => !!navigator.serviceWorker.controller",
                        polling=20,
                        timeout=6000,
                    )
            if not i and spec.get("conformance"):
                if milliseconds := spec.get("conformanceAdvanceMs"):
                    if (
                        not isinstance(milliseconds, int)
                        or not 0 < milliseconds <= 2000
                    ):
                        raise ValueError("invalid conformance clock advance")
                    page.clock.run_for(milliseconds)
                page.wait_for_function(
                    "() => window.__recordedConformancePassed !== undefined",
                    polling=20,
                    timeout=5000,
                )
            wait_log = spec.get("readyConsole") if i == 0 else None
            if wait_log:
                page.wait_for_function(
                    "s=>window.__reactiveEffects.some(e=>e.operation==='browser.console'&&e.arguments[0].args.includes(s))",
                    arg=wait_log,
                    polling=15,
                    timeout=4000,
                )
            wait_selector = (
                action.get("waitSelector") if i else spec.get("readySelector")
            )
            wait_text = action.get("waitText")
            contains = action.get("waitContains") or (
                spec.get("readyContains") if not i else None
            )
            if wait_text or wait_selector or contains:
                target = (
                    page.get_by_text(wait_text, exact=True)
                    if wait_text
                    else page.locator(wait_selector or "body")
                ).first
                for _ in range(150):
                    if (
                        (contains in page.locator("body").inner_text())
                        if contains
                        else target.is_visible()
                    ):
                        break
                    page.clock.run_for(16)
                    page.wait_for_timeout(16)
                else:
                    raise ValueError(
                        f"browser did not reach {wait_text or wait_selector}"
                    )
            if check := action.get("expectLocatorText"):
                if check["text"] not in page.locator(check["selector"]).inner_text():
                    raise ValueError(
                        "terminal control text differs from expected value"
                    )
            page.clock.run_for(32)
            if spec.get("settleMs"):
                page.wait_for_timeout(min(2000, max(0, int(spec["settleMs"]))))
            page.evaluate("() => Promise.resolve()")

            if spec.get("serviceWorker"):
                page.evaluate(
                    "() => Promise.all(Array.from(document.images, img=>img.decode().catch(()=>null)))"
                )
            captured = page.evaluate(
                "JSON.parse(JSON.stringify(window.__takeReactiveEffects()))"
            )
            for req in sorted(worker_network, key=lambda r: r.url):
                res = req.response()
                if not res:
                    if req.failure:
                        arg = {
                            "method": req.method,
                            "url": req.url.removeprefix(origin),
                            "body": req.post_data,
                            "headers": {},
                        }
                        trace.append(
                            {
                                **effect("http.request", arg, {"code": "TypeError"}),
                                "status": "rejected",
                            }
                        )
                        worker_requests.append(arg)
                        continue
                    raise ValueError(
                        f"unsettled service-worker network request {req.method} {urlsplit(req.url).path}"
                    )
                url = req.url.removeprefix(origin)
                arg = {
                    "method": req.method,
                    "url": url,
                    "body": req.post_data,
                    "headers": {},
                }
                if (
                    req.method == "HEAD"
                    or res.status in (204, 304)
                    or res.headers.get("content-length") == "0"
                ):
                    raw = b""
                else:
                    url_path = unquote(urlsplit(req.url).path).lstrip("/")
                    asset = (folder / url_path).resolve()
                    if asset.is_dir():
                        asset = asset / "index.html"
                    raw = (
                        asset.read_bytes()
                        if (
                            res.status == 200
                            and asset.is_relative_to(folder)
                            and asset.is_file()
                        )
                        else res.body()
                    )
                try:
                    body = raw.decode()
                except UnicodeDecodeError:
                    body = {"base64": base64.b64encode(raw).decode()}
                response = {
                    "status": res.status,
                    "body": body,
                    "headers": {
                        k: v
                        for k, v in res.headers.items()
                        if k
                        not in (
                            "date",
                            "connection",
                            "server",
                            "last-modified",
                            "content-length",
                        )
                    },
                }
                trace.append(effect("http.request", arg, response))
                worker_requests.append(arg)
            worker_network.clear()
            if spec.get("serviceWorker"):
                for worker in ctx.service_workers:
                    captured.extend(
                        worker.evaluate(
                            "JSON.parse(JSON.stringify(self.__takeWorkerEffects?.() || []))"
                        )
                    )
            # A navigation discards the old realm's hook queue. Native POSTs survive that boundary.
            mapped = delivered_beacons[beacon_start:]
            if mapped:
                captured = [
                    e
                    for e in captured
                    if not (
                        e.get("operation") == "net.sendBeacon"
                        and e["arguments"][0]["url"] in beacon_routes
                    )
                ]
                captured.extend(effect("net.sendBeacon", item) for item in mapped)
            for change in captured:
                if "inbound" in change:
                    pushed = {"eventId": f"i{len(events)}", **change["inbound"]}
                    events.append(pushed)
                    trace.append(effect("event.recv", {"timeoutMs": 5000}, pushed))
                elif change["operation"] == "http.request":
                    args = change["arguments"][0]
                    req = next(
                        (
                            r
                            for r in pending
                            if r.url == origin + args["url"]
                            and r.method == args["method"]
                        ),
                        None,
                    )
                    if req is None:
                        if change.get("status") != "rejected":
                            raise ValueError(
                                "browser request missing from native network capture"
                            )
                    else:
                        pending.remove(req)
                        res = req.response()
                        if res:
                            # CDP omits a response-body handle for some zero-length error replies.
                            raw = (
                                b""
                                if res.headers.get("content-length") == "0"
                                or res.status in (204, 304)
                                or req.method == "HEAD"
                                else res.body()
                            )
                            try:
                                body = raw.decode()
                            except UnicodeDecodeError:
                                body = {"base64": base64.b64encode(raw).decode()}
                            change["result"] = {
                                "status": res.status,
                                "body": body,
                                "headers": {
                                    k: v
                                    for k, v in res.headers.items()
                                    if k
                                    not in (
                                        "date",
                                        "last-modified",
                                        "server",
                                        "content-length",
                                        "connection",
                                    )
                                },
                            }
                    trace.append(change)
                else:
                    trace.append(change)
            trace.extend(dialogs)
            dialogs.clear()
            for item in downloads:
                path = item.path()
                if path.stat().st_size > 8 * 1024 * 1024:
                    raise ValueError("download exceeds the episode asset budget")
                entry = {
                    "filename": item.suggested_filename,
                    "mime": spec.get("downloadMime", "application/octet-stream"),
                    "base64": base64.b64encode(path.read_bytes()).decode(),
                }
                check = action.get("download")
                if check and (
                    entry["filename"] != check["filename"]
                    or base64.b64decode(entry["base64"]) != check["text"].encode()
                ):
                    raise ValueError(
                        "download differs from submitted filename or bytes"
                    )
                trace.append(effect("browser.download", entry))
            downloads.clear()
            current = page.evaluate(
                "() => ({local:{...localStorage},session:{...sessionStorage}})"
            )
            for area, old in prior_storage.items():
                for change in captured:
                    if "inbound" in change:
                        incoming = change["inbound"]
                        if (
                            incoming.get("kind") == "storage_event"
                            and incoming.get("area") == area
                        ):
                            if incoming["key"] is None:
                                old.clear()
                            elif incoming["newValue"] is None:
                                old.pop(incoming["key"], None)
                            else:
                                old[incoming["key"]] = incoming["newValue"]
                        continue
                    op = change["operation"]
                    args = change["arguments"][0]
                    if op == f"storage.{area}Set":
                        old[args["key"]] = args["value"]
                    elif op == f"storage.{area}Remove":
                        old.pop(args["key"], None)
                    elif op == f"storage.{area}Clear":
                        old.clear()
                for key in sorted(old.keys() - current[area].keys()):
                    trace.append(effect(f"storage.{area}Remove", {"key": key}))
                for key, value in current[area].items():
                    if old.get(key) != value:
                        trace.append(
                            effect(f"storage.{area}Set", {"key": key, "value": value})
                        )
            prior_storage = current
            dom = page.evaluate("window.__semanticDocument()")
            ax = cdp.send("Accessibility.getFullAXTree")["nodes"]
            if spec.get("verifyCanvas"):
                dom["canvas"] = page.locator("canvas").evaluate_all(
                    """async nodes => Promise.all(nodes.map(async n=>{
                   const blob=await new Promise(r=>n.toBlob(r));
                   const bytes=await crypto.subtle.digest('SHA-256',await blob.arrayBuffer());
                   return Array.from(new Uint8Array(bytes),b=>b.toString(16).padStart(2,'0')).join('');
                }))"""
                )
            dom["aria"] = [
                {k: n[k]["value"] for k in ("name", "role", "value") if k in n}
                for n in ax
                if not n.get("ignored")
            ]
            for item, node in zip(dom["aria"], (n for n in ax if not n.get("ignored"))):
                if node.get("properties"):
                    item["properties"] = {
                        p["name"]: p.get("value", {}).get("value")
                        for p in node["properties"]
                        if "value" in p.get("value", {})
                    }
            trace.append(
                effect("dom.commit", {"eventId": event["eventId"], "state": dom})
            )
        if (
            spec.get("verifyCanvas")
            and len(
                {
                    tuple(e["arguments"][0]["state"]["canvas"])
                    for e in trace
                    if e["operation"] == "dom.commit"
                }
            )
            < 4
        ):
            raise ValueError(
                "drawing did not change canvas pixels after successive strokes"
            )
        if "formattedJson" in spec:
            texts = page.locator("textarea,pre,code,[contenteditable]").evaluate_all(
                "els=>els.map(e=>e.value??e.innerText)"
            )

            def formatted(t):
                try:
                    return "\n" in t and json.loads(t) == spec["formattedJson"]
                except ValueError:
                    return False

            if not any(map(formatted, texts)):
                raise ValueError("no formatted semantic JSON output")
        unused = [route for route in server.routes if not route.get("optional")]
        if pending or unused:
            raise ValueError(
                f"unaccounted browser network exchanges ({len(pending)} requests, {len(unused)} fixture replies)"
            )
        if "board" in spec:
            actual = [
                page.locator(selector).inner_text().strip().upper()
                for selector in spec["board"]
            ]
            expected = [""] * 9
            for idx, pos in enumerate(spec["moves"]):
                expected[pos] = "X" if idx % 2 == 0 else "O"
            if actual != expected:
                raise ValueError("terminal board does not match the played moves")
        if "markdownTitle" in spec:
            if (
                spec["markdownTitle"] not in page.locator("h1").all_inner_texts()
                or "Publish" not in page.locator("li").all_inner_texts()
            ):
                raise ValueError("Markdown preview failed semantic checks")
        if "expectedDisplay" in spec:
            actual = page.evaluate(
                """() => [...document.querySelectorAll('input,output,textarea,div,span,td,p')]
                .filter(e => e.getBoundingClientRect().width && !e.closest('button'))
                .map(e => (e.value ?? e.innerText ?? '').trim())"""
            )
            if spec["expectedDisplay"] not in actual:
                raise ValueError("arithmetic display assertion failed")
        if spec.get("conformance") and not page.evaluate(
            "window.__recordedConformancePassed === true"
        ):
            raise ValueError("upstream conformance tests did not all pass")
        if "expectedText" in spec and not all(
            t in page.locator("body").inner_text() for t in spec["expectedText"]
        ):
            raise ValueError("task list did not retain both entries")
        if (
            len(
                {
                    json.dumps(x["arguments"], sort_keys=True).split('"state":')[-1]
                    for x in trace
                    if x["operation"] == "dom.commit"
                }
            )
            < 3
        ):
            raise ValueError("journey had fewer than three observable states")
        final = page.evaluate(
            "() => ({local:{...localStorage},session:{...sessionStorage}})"
        )
        final.update(page.evaluate("window.__reactiveChannelState()"))
        if "clipboard" in final:
            observed = page.evaluate("navigator.clipboard.readText()")
            if observed != final["clipboard"]:
                raise ValueError("clipboard effect differs from native readback")
        if paths := set(spec.get("verifyBeaconPaths", ())):
            native = [
                {"url": r["path"], "body": r["body"].decode()}
                for r in server.requests
                if r.get("method") == "POST" and r["path"] in paths
            ]
            if not native or native != final.get("net.sendBeacon"):
                raise ValueError("beacon payloads differ from native loopback requests")
        if "verifyWebsocketFrames" in spec:
            actual = [r for r in server.requests if r.get("kind") == "ws.send"]
            if actual != spec["verifyWebsocketFrames"]:
                raise ValueError("WebSocket sends differ from native loopback frames")
        if beacon_routes:
            native = [
                {"url": url, "body": r["body"].decode()}
                for r in server.requests
                for url, path in beacon_routes.items()
                if r.get("method") == "POST" and r["path"] == path
            ]
            if not native or native != delivered_beacons:
                raise ValueError("beacon delivery disagrees with loopback capture")
            final["net.sendBeacon"] = native
        if worker_requests:
            final["requests"] = worker_requests + final.get("requests", [])
        if spec.get("serviceWorker"):
            registrations = [
                entry
                for prior in previous_pages
                for entry in prior.get("sw.register", [])
            ]
            if registrations:
                final["sw.register"] = registrations + final.get("sw.register", [])
            for worker in ctx.service_workers:
                final.update(worker.evaluate("self.__swHistory?.() || {}"))
        final.update(
            page.evaluate(
                "async () => JSON.parse(JSON.stringify(await window.__persistentState()))"
            )
        )
        final.update(page.evaluate("window.__recordedHistory()"))
        if any(e["operation"] == "storage.cookieSet" for e in trace):
            final["cookies"] = sorted(
                [
                    {
                        "name": c["name"],
                        "value": c["value"],
                        "path": c["path"],
                        "sameSite": c["sameSite"].lower(),
                    }
                    for c in ctx.cookies()
                ],
                key=lambda c: (c["name"], c["path"]),
            )
        for name, state_key in [
            ("browser.download", "downloads"),
            ("browser.dialog", "dialogs"),
        ]:
            payloads = [e["arguments"][0] for e in trace if e["operation"] == name]
            if payloads:
                final[state_key] = (
                    [
                        {
                            "filename": d["filename"],
                            "mime": d["mime"],
                            "sha256": sha256(base64.b64decode(d["base64"])).hexdigest(),
                        }
                        for d in payloads
                    ]
                    if name == "browser.download"
                    else [
                        {**e["arguments"][0], "response": e["result"]}
                        for e in trace
                        if e["operation"] == name
                    ]
                )
        files = loaded_files(
            folder,
            [
                *server.requests,
                *({"method": "GET", "path": asset} for asset in sorted(served_aliases)),
            ],
        )
        for source in spec.get("buildSources", ()):
            if source not in files:
                files.update(loaded_files(folder, [{"method": "GET", "path": source}]))
        final["dom"] = dom
        # Direct property writes (localStorage.theme = ...) bypass setItem.
        # Reconcile those against actual browser storage after each action below.
        eof = {"eventId": "e_end", "kind": "eof"}
        events.append(eof)
        trace.append(effect("event.recv", {"timeoutMs": 5000}, eof))
    # Chromium includes its bound ephemeral origin in accessibility and navigation records.
    events, trace, final = json.loads(
        json.dumps([events, trace, final])
        .replace(origin, "http://app.local")
        .replace("ws://" + urlsplit(origin).netloc, "ws://app.local")
    )
    return files, events, trace, final


def recording_digest(recording):
    digest = sha256()
    for chunk in json.JSONEncoder(sort_keys=True, separators=(",", ":")).iterencode(
        recording
    ):
        digest.update(chunk.encode())
    return digest.digest()


def checked_row(chrome, directory, spec):
    first_digest = recording_digest(capture(chrome, directory, spec))
    files, events, trace, final = capture(chrome, directory, spec)
    if recording_digest((files, events, trace, final)) != first_digest:
        raise ValueError("two Chromium recordings diverged")
    if missing := set(spec.get("requiredEffects", ())) - {
        e["operation"] for e in trace
    }:
        raise ValueError(
            "recording missing expected effects: " + ", ".join(sorted(missing))
        )
    previous = None
    for change in trace:
        if change["operation"] == "dom.commit":
            args = change["arguments"][0]
            current = args["state"]
            if previous is not None:
                patch = dom_patch(previous, current)
                if len(json.dumps(patch)) < len(json.dumps(current)):
                    del args["state"]
                    args["patch"] = patch
            previous = current
    task = {
        "id": spec["id"],
        "language": "javascript",
        "worldMode": "reactive",
        "files": files,
        "prompt": "Execute the application as browser events arrive. Commit the semantic DOM after each action and return null at EOF.",
        "declaredTools": sorted({e["operation"] for e in trace} | {"code.load"}),
        "visibleWorld": {
            "entry": spec["entry"],
            "viewport": [800, 600],
            **(
                {"endpointAliases": spec["endpointAliases"]}
                if spec.get("endpointAliases")
                else {}
            ),
        },
        "initialWorld": {
            "events": events,
            "browser": {"local": {}, "session": {}},
            "dialogs": [
                e["result"] for e in trace if e["operation"] == "browser.dialog"
            ],
            "responses": [
                {
                    "request": e["arguments"][0],
                    "response": e["result"],
                    "status": e.get("status", "fulfilled"),
                }
                for e in trace
                if e["operation"] == "http.request"
            ],
        },
        "expectedReturn": None,
        "expectedEffects": trace,
        "expectedFinalWorld": {"browser": final, "stdout": "", "stderr": ""},
    }
    messages = verified_messages(
        task, spec["entry"], teaching_sources=spec.get("teachingSources")
    )
    return {
        "id": spec["id"],
        "pair_id": spec.get("pair_id"),
        "track": spec.get("track", "browser_exec_reactive"),
        "split": spec["split"],
        "language": "javascript",
        "task": task,
        "messages": messages,
        "metadata": {
            "oss_repo": spec["repo"],
            "oss_commit": spec["commit"],
            "oss_license": spec["license"],
            "recorder_sha256": sha256(
                Path(__file__).read_bytes()
                + INIT.encode()
                + (
                    ROOT / "training/tinker_multilang/browser_service_worker.js"
                ).read_bytes()
                + Path(
                    sys.modules[BrowserFixtureServer.__module__].__file__
                ).read_bytes()
            ).hexdigest(),
            "deterministic_2x": True,
            "fault_injected": any(
                f.get("status", 200) >= 400 for f in spec.get("fixtures", [])
            ),
        },
    }


def checkout(spec, cache):
    slug, commit = spec["repo"], spec["commit"]
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", slug) or not re.fullmatch(
        "[a-f0-9]{40}", commit
    ):
        raise ValueError("invalid pinned upstream")
    git = cache / slug.replace("/", "__")
    git.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(git)], check=True)
    if subprocess.run(
        ["git", "-C", str(git), "cat-file", "-e", commit], capture_output=True
    ).returncode:
        subprocess.run(
            [
                "git",
                "-C",
                str(git),
                "fetch",
                "-q",
                "--depth=1",
                f"https://github.com/{slug}.git",
                commit,
            ],
            check=True,
            timeout=60,
        )
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        # Materialize regular Git blobs only. Symlinks may point outside the checkout.
        git_paths = spec.get("pinnedFiles", [])
        if git_paths and not all(
            re.fullmatch(r"[\w./-]+", path) and not path.startswith("/")
            for path in git_paths
        ):
            raise ValueError("invalid pinned Git paths")
        entries = subprocess.check_output(
            ["git", "-C", str(git), "ls-tree", "-rz", commit, "--", *git_paths]
        ).split(b"\0")
        for entry in filter(None, entries):
            meta, name = entry.split(b"\t", 1)
            mode, kind, oid = meta.split()
            if mode not in (b"100644", b"100755"):
                continue
            relative = Path(name.decode())
            if not (
                relative.is_relative_to(spec.get("subdir", "."))
                or len(relative.parts) == 1
                and relative.name.lower().startswith(("license", "copying", "readme"))
            ):
                continue
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as dest:
                subprocess.run(
                    ["git", "-C", str(git), "cat-file", "blob", oid],
                    stdout=dest,
                    check=True,
                )
        licenses = [
            p
            for p in target.iterdir()
            if p.name.lower().startswith(("license", "copying", "readme"))
            and p.is_file()
        ]
        patterns = {
            "MIT": "permission is hereby granted, free of charge",
            "ISC": "permission to use, copy, modify",
            "CC0-1.0": "cc0 1.0 universal",
            "Apache-2.0": "apache license",
            "BSD-3-Clause": "neither the name",
            "Unlicense": "free and unencumbered software",
        }
        if not any(
            patterns[spec["license"]]
            in re.sub(r"\s+", " ", p.read_text(errors="replace").lower())
            for p in licenses
        ):
            raise ValueError("pinned permissive license text missing")
        directory = (target / spec.get("subdir", ".")).resolve()
        if not directory.is_relative_to(target):
            raise ValueError("invalid app directory")
        if build := spec.get("typescript"):
            entries = [(directory / source).resolve() for source in build]
            if any(
                not entry.is_relative_to(directory) or entry.suffix != ".ts"
                for entry in entries
            ):
                raise ValueError("invalid TypeScript build input")
            tsc = ROOT / "node_modules/typescript/bin/tsc"
            subprocess.run(
                [
                    "node",
                    "--max-old-space-size=150",
                    tsc,
                    "--module",
                    "es2020",
                    "--target",
                    "es2020",
                    "--skipLibCheck",
                    "--sourceMap",
                    "--outDir",
                    "dist",
                    *entries,
                ],
                cwd=directory,
                check=True,
                timeout=30,
                capture_output=True,
            )
        for bundle in spec.get("bundles", ()):
            source = (directory / bundle["source"]).resolve()
            output = (directory / bundle["output"]).resolve()
            if (
                not source.is_relative_to(directory)
                or not source.is_file()
                or not output.is_relative_to(directory)
                or output.exists()
                or bundle["format"] not in ("esm", "iife")
            ):
                raise ValueError("invalid pinned browser bundle source or output")
            command = [
                "npm",
                "exec",
                "--yes",
                "--package=esbuild@0.25.0",
                "--",
                "esbuild",
                str(source),
                "--bundle",
                "--sourcemap",
                f"--format={bundle['format']}",
                f"--outfile={output}",
                "--log-level=error",
            ]
            if name := bundle.get("global"):
                if not re.fullmatch(r"[a-zA-Z_$][\w$]*", name):
                    raise ValueError("invalid browser bundle global name")
                command.append("--global-name=" + name)
            subprocess.run(
                command, cwd=directory, check=True, timeout=60, capture_output=True
            )
        if fixture := spec.get("fixtureEntry"):
            entry = (directory / spec["entry"]).resolve()
            if (
                not entry.is_relative_to(directory)
                or entry.exists()
                or entry.suffix != ".html"
                or not isinstance(fixture, str)
                or len(fixture.encode()) > 8192
            ):
                raise ValueError("invalid browser fixture entry")
            entry.parent.mkdir(parents=True, exist_ok=True)
            entry.write_text(fixture)
        if test := spec.get("conformanceScript"):
            import html

            original = (directory / test).resolve()
            if not original.is_relative_to(directory) or not original.is_file():
                raise ValueError("missing pinned conformance script")
            scripts = ["/resources/testharness.js"]
            for dependency in re.findall(
                r"^// META: script=(\S+)", original.read_text(), re.M
            ):
                scripts.append(dependency)
            scripts.append(Path(test).name)
            entry = directory / spec["entry"]
            if entry.exists() or entry.parent.resolve() != original.parent:
                raise ValueError("conformance wrapper must share the source directory")
            entry.write_text(
                '<!doctype html><meta charset="utf-8"><title>Web Platform Tests</title>'
                + "".join(
                    f'<script src="{html.escape(source, quote=True)}"></script>'
                    for source in scripts
                )
                + "<body><main>Web Platform Tests</main></body>"
            )
        yield directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "catalog",
        type=Path,
        help="JSONL journeys with id, repo, commit, license, split, subdir, entry, actions",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chrome", default="/usr/bin/google-chrome")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    existing_ids = {
        json.loads(line)["id"]
        for split in ("train", "eval")
        if (path := args.out / (split + ".jsonl")).is_file()
        for line in path.open()
    }
    catalog_path = args.out / "catalog.jsonl"
    catalog_ids = (
        {json.loads(line)["id"] for line in catalog_path.open()}
        if catalog_path.exists()
        else set()
    )
    with chromium(args.chrome) as chrome:
        for line in args.catalog.open():
            spec = {}
            try:
                spec = json.loads(line)
                if (
                    spec["split"] not in ("train", "eval")
                    or not 4 <= len(spec["actions"]) <= 15
                ):
                    raise ValueError("invalid split or journey length")
                path = args.out / (spec["split"] + ".jsonl")
                if spec["id"] in existing_ids:
                    if spec["id"] not in catalog_ids:
                        with catalog_path.open("a") as out:
                            print(json.dumps(spec, separators=(",", ":")), file=out)
                        catalog_ids.add(spec["id"])
                    continue
                with contextmanager(checkout)(spec, args.out / "clones") as directory:
                    row = checked_row(chrome, directory, spec)
                with path.open("a") as out:
                    print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
                existing_ids.add(spec["id"])
                if spec["id"] not in catalog_ids:
                    with catalog_path.open("a") as out:
                        print(json.dumps(spec, separators=(",", ":")), file=out)
                    catalog_ids.add(spec["id"])
            except Exception as exc:
                with (args.out / "errors.jsonl").open("a") as out:
                    print(
                        json.dumps(
                            {
                                "input_sha256": sha256(line.encode()).hexdigest(),
                                "error": str(exc),
                                "id": spec.get("id"),
                            }
                        ),
                        file=out,
                    )


if __name__ == "__main__":
    main()
