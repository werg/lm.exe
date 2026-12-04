"""Loopback HTTP, WebSocket and EventSource peers owned by one browser recording."""

import asyncio
from concurrent.futures import Future
from contextlib import contextmanager
from hashlib import sha256
import mimetypes
from pathlib import Path
import threading

from aiohttp import WSMsgType, web


class BrowserFixtureServer:
    def __init__(self, directory, spec):
        self.directory = Path(directory).resolve()
        self.routes = list(spec.get("fixtures", []))
        self.port = spec.get("port", 0)
        self.observe_worker = bool(spec.get("serviceWorker"))
        self.ws_paths = set(spec.get("websockets", []))
        self.echo_paths = set(spec.get("websocketEcho", []))
        self.sse_paths = set(spec.get("eventSources", []))
        self.sockets = {}
        self.streams = {}
        self.requests = []
        self.started = Future()
        self.thread = threading.Thread(target=self.run)

    async def handle(self, request):
        path = request.path
        if (
            path in self.ws_paths
            and request.headers.get("Upgrade", "").lower() == "websocket"
        ):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            self.sockets[path] = ws
            try:
                async for msg in ws:
                    self.requests.append(
                        {"kind": "ws.send", "path": path, "data": msg.data}
                    )
                    if path in self.echo_paths:
                        if msg.type == WSMsgType.TEXT:
                            await ws.send_str(msg.data)
                        elif msg.type == WSMsgType.BINARY:
                            await ws.send_bytes(msg.data)
            finally:
                self.sockets.pop(path, None)
            return ws
        if path in self.sse_paths:
            response = web.StreamResponse(
                headers={
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                }
            )
            await response.prepare(request)
            self.streams[path] = response
            try:
                await self.stop.wait()
            finally:
                self.streams.pop(path, None)
            return response
        body = await request.read()
        self.requests.append(
            {"method": request.method, "path": str(request.rel_url), "body": body}
        )
        for i, fx in enumerate(self.routes):
            if (
                fx["path"] == str(request.rel_url)
                and fx.get("method", "GET") == request.method
            ):
                self.routes.pop(i)
                return web.Response(
                    status=fx.get("status", 200),
                    headers=fx.get("headers", {}),
                    body=fx.get("body", "").encode(),
                )
        file = (self.directory / path.lstrip("/")).resolve()
        if file.is_dir():
            file = (file / "index.html").resolve()
        if (
            request.method not in ("GET", "HEAD")
            or not file.is_relative_to(self.directory)
            or not file.is_file()
        ):
            raise web.HTTPNotFound()
        if file.stat().st_size > 8 * 1024 * 1024:
            raise web.HTTPRequestEntityTooLarge(
                max_size=8 * 1024 * 1024, actual_size=file.stat().st_size
            )
        data = file.read_bytes()
        # Playwright page init scripts do not run in service workers. Serve the
        # observer as a separate script before importing the unchanged classic worker.
        if self.observe_worker and request.headers.get("Service-Worker") == "script":
            original = str(request.rel_url.with_query({"__upstream_worker": "1"}))
            import json

            observer = (
                (Path(__file__).parent / "browser_service_worker.js").read_bytes()
                + b"\n"
                + (Path(__file__).parent / "browser_storage.js").read_bytes()
            )
            data = (
                observer + b"\nimportScripts(" + json.dumps(original).encode() + b");\n"
            )
        etag = '"' + sha256(data).hexdigest() + '"'
        if request.headers.get("If-None-Match") == etag:
            return web.Response(status=304, headers={"ETag": etag})
        return web.Response(
            body=data,
            headers={
                "Content-Type": mimetypes.guess_type(file.name)[0]
                or "application/octet-stream",
                "ETag": etag,
            },
        )

    async def push(self, kind, p):
        connections = self.sockets if kind == "ws_frame" else self.streams
        for _ in range(100):
            if p["path"] in connections:
                break
            await asyncio.sleep(0.02)
        target = connections[p["path"]]
        if kind == "ws_frame":
            await target.send_str(p["data"])
        else:
            lines = []
            for key, field in (("id", "id"), ("event", "event")):
                if key in p:
                    value = str(p[key])
                    if any(ch in value for ch in "\r\n\0"):
                        raise ValueError(f"invalid SSE {key}")
                    lines.append(f"{field}: {value}\n")
            lines.extend(f"data: {line}\n" for line in p["data"].split("\n"))
            encoded = "".join(lines) + "\n"
            await target.write(encoded.encode())

    async def main(self):
        self.loop = asyncio.get_running_loop()
        self.stop = asyncio.Event()
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", self.handle)
        runner = web.AppRunner(app, shutdown_timeout=1)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", self.port)
            await site.start()
            self.started.set_result("http://127.0.0.1:" + str(runner.addresses[0][1]))
            await self.stop.wait()
            for ws in list(self.sockets.values()):
                await ws.close()
        finally:
            await runner.cleanup()

    def run(self):
        try:
            asyncio.run(self.main())
        except BaseException as exc:
            if not self.started.done():
                self.started.set_exception(exc)
            else:
                raise

    def send(self, kind, p):
        asyncio.run_coroutine_threadsafe(self.push(kind, p), self.loop).result(4)

    def __enter__(self):
        self.thread.start()
        self.origin = self.started.result(timeout=5)
        return self

    def __exit__(self, *args):
        self.loop.call_soon_threadsafe(self.stop.set)
        self.thread.join()
