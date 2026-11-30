#!/usr/bin/env python3
"""Wave 19 — Real-OSS Zig 0.14.0 Bottleneck Scaling Builder (`strace -f` + `_RecordingHttpProxy`).

7 brand-new disjoint GitHub OSS Zig 0.14.0 repos -> 32 verified tasks (16 divergent causal pairs,
7 live `context.handover` trajectories) exercising `std.http.Client` (GET/POST/retry/401-refresh),
`std.fs` (read/write/unlink), and `std.process.getEnvMap`:
  1. MasterQ32/zig-uri        (RFC-3986 URI parser & percent-encoder)             [2 pairs = 4 tasks]
  2. frmdstryr/zig-datetime   (ISO-8601 calendar & date arithmetic library)       [3 pairs = 6 tasks]
  3. mnemnion/mvzr            (zero-alloc regex compiler & matcher)               [3 pairs = 6 tasks]
  4. JakubSzark/zig-string    (UTF-8 dynamic String library)                      [2 pairs = 4 tasks]
  5. r4gus/uuid-zig           (UUID v5 SHA-1 namespace & URN serializer)          [2 pairs = 4 tasks]
  6. MasterQ32/zig-args       (ref zig-0.13.x — comptime CLI argument parser)     [2 pairs = 4 tasks]
  7. karlseguin/log.zig       (ref zig-0.14 — structured logger config & buffer)  [2 pairs = 4 tasks]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from wave19_oss_lib import (  # noqa: E402
    DEFAULT_SHARDS_DIR,
    WAVE19_NAME,
    clone_oss_repo,
    export_real_io_pair,
    read_oss_files,
    write_shard,
)

ZIG_HTTP = r'''const std = @import("std");

pub const HttpResp = struct {
    status: u16,
    body: []u8,
    tries: usize,
    token: []u8,
    refreshed: u8,
};

pub fn request(
    alloc: std.mem.Allocator,
    base_url: []const u8,
    method: std.http.Method,
    path: []const u8,
    token: []const u8,
    payload: ?[]const u8,
) !HttpResp {
    const url = try std.fmt.allocPrint(alloc, "{s}{s}", .{ base_url, path });
    defer alloc.free(url);

    var client = std.http.Client{ .allocator = alloc };
    defer client.deinit();

    var resp_buf = std.ArrayList(u8).init(alloc);
    errdefer resp_buf.deinit();

    var auth_val: ?[]u8 = null;
    defer if (auth_val) |av| alloc.free(av);

    var hdrs_buf: [2]std.http.Header = undefined;
    var hdr_len: usize = 0;
    if (token.len > 0) {
        auth_val = try std.fmt.allocPrint(alloc, "Bearer {s}", .{token});
        hdrs_buf[hdr_len] = .{ .name = "Authorization", .value = auth_val.? };
        hdr_len += 1;
    }
    if (payload != null) {
        hdrs_buf[hdr_len] = .{ .name = "Content-Type", .value = "text/plain" };
        hdr_len += 1;
    }

    const res = try client.fetch(.{
        .location = .{ .url = url },
        .method = method,
        .extra_headers = hdrs_buf[0..hdr_len],
        .payload = payload,
        .response_storage = .{ .dynamic = &resp_buf },
    });

    return HttpResp{
        .status = @intFromEnum(res.status),
        .body = try resp_buf.toOwnedSlice(),
        .tries = 1,
        .token = try alloc.dupe(u8, token),
        .refreshed = 0,
    };
}

pub fn getWithRetry(
    alloc: std.mem.Allocator,
    base_url: []const u8,
    path: []const u8,
    token: []const u8,
    max_attempts: usize,
) !HttpResp {
    const cap = @max(@as(usize, 1), max_attempts);
    var tries: usize = 0;
    while (tries < cap) {
        tries += 1;
        const r = try request(alloc, base_url, .GET, path, token, null);
        if ((r.status != 503 and r.status != 429) or tries >= cap) {
            return HttpResp{
                .status = r.status,
                .body = r.body,
                .tries = tries,
                .token = r.token,
                .refreshed = 0,
            };
        }
        alloc.free(r.body);
        alloc.free(r.token);
    }
    unreachable;
}

pub fn getWithRefresh(
    alloc: std.mem.Allocator,
    base_url: []const u8,
    path: []const u8,
    token_in: []const u8,
) !HttpResp {
    var r = try request(alloc, base_url, .GET, path, token_in, null);
    if (r.status == 401) {
        alloc.free(r.body);
        alloc.free(r.token);
        const rf_payload = try std.fmt.allocPrint(alloc, "token={s}", .{token_in});
        defer alloc.free(rf_payload);
        const rf = try request(alloc, base_url, .POST, "/v1/auth/refresh", "", rf_payload);
        defer alloc.free(rf.body);
        defer alloc.free(rf.token);
        const new_tok = std.mem.trim(u8, rf.body, " \r\n\t");
        r = try request(alloc, base_url, .GET, path, new_tok, null);
        r.refreshed = 1;
    }
    return r;
}
'''

ZIG_FS = r'''const std = @import("std");

pub fn readText(alloc: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.fs.cwd().readFileAlloc(alloc, path, 65536);
}

pub fn writeText(path: []const u8, content: []const u8) !void {
    if (std.fs.path.dirname(path)) |dir| {
        if (dir.len > 0) try std.fs.cwd().makePath(dir);
    }
    try std.fs.cwd().writeFile(.{ .sub_path = path, .data = content });
}

pub fn removeIfExists(path: []const u8) void {
    std.fs.cwd().deleteFile(path) catch {};
}

pub fn envOr(alloc: std.mem.Allocator, key: []const u8, fallback: []const u8) ![]u8 {
    var env_map = try std.process.getEnvMap(alloc);
    defer env_map.deinit();
    if (env_map.get(key)) |v| {
        return alloc.dupe(u8, v);
    }
    return alloc.dupe(u8, fallback);
}
'''


def _mk_zig_task(
    *,
    tid: str,
    family: str,
    files: dict[str, str],
    entry_file: str,
    argv: list[str],
    initial_world: dict[str, Any],
    http_fixtures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    task: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": "zig",
        "executionKind": "cli",
        "worldMode": "stateful",
        "realIo": True,
        "batchCommutativeReads": True,
        "files": files,
        "entryFile": entry_file,
        "argv": argv,
        "stdin": "",
        "initialWorld": initial_world,
    }
    if http_fixtures:
        task["httpFixtures"] = http_fixtures
    return task


def _zig014_compat_patch(src: str) -> str:
    """Minimal Zig 0.13 -> 0.14 syntax adaptation (`std.math.min` -> `@min`, lowercase `@typeInfo` tags)."""
    s = src.replace("std.math.min(", "@min(")
    for old, new in (
        (".Struct", '.@"struct"'),
        (".Enum", '.@"enum"'),
        (".Union", '.@"union"'),
        (".Pointer", ".pointer"),
        (".Optional", ".optional"),
        (".Int", ".int"),
        (".Float", ".float"),
        (".Bool", ".bool"),
        (".Array", ".array"),
        (".One", ".one"),
        (".Slice", ".slice"),
        (".Void", ".void"),
        (".ErrorSet", ".error_set"),
        (".ErrorUnion", ".error_union"),
    ):
        s = re.sub(rf"{re.escape(old)}\b", new, s)
    return s


def _run_repo_tasks(
    repo: str,
    file_map: dict[str, str],
    pair_specs: list[dict[str, Any]],
    *,
    ref: str | None = None,
    compat_patch: bool = False,
    rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> None:
    track = "wave19-zig-real-io"
    try:
        with clone_oss_repo(repo, ref=ref) as (rdir, oss_meta):
            vendored = read_oss_files(rdir, file_map)
            if compat_patch:
                vendored = {k: _zig014_compat_patch(v) for k, v in vendored.items()}
            oss_files = list(file_map.values())
            for spec in pair_specs:
                files = {
                    **vendored,
                    "w19_http.zig": ZIG_HTTP,
                    "w19_fs.zig": ZIG_FS,
                    spec["entry_file"]: spec["entry_src"],
                }
                ta = _mk_zig_task(
                    tid=spec["id_a"],
                    family=spec["family"],
                    files=files,
                    entry_file=spec["entry_file"],
                    argv=spec["argv_a"],
                    initial_world=spec["world_a"],
                    http_fixtures=spec.get("http_a"),
                )
                tb = _mk_zig_task(
                    tid=spec["id_b"],
                    family=spec["family"],
                    files=files,
                    entry_file=spec["entry_file"],
                    argv=spec["argv_b"],
                    initial_world=spec["world_b"],
                    http_fixtures=spec.get("http_b"),
                )
                try:
                    pair_rows = export_real_io_pair(
                        ta,
                        tb,
                        oss_meta=oss_meta,
                        oss_files=oss_files,
                        pair_id=spec["pair_id"],
                        wave=WAVE19_NAME,
                        track=track,
                        handover_a=spec.get("handover_a", False),
                        handover_b=spec.get("handover_b", False),
                    )
                    rows.extend(pair_rows)
                    print(f"[wave19/zig] OK {spec['pair_id']} ({repo})", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append({"repo": repo, "pair_id": spec["pair_id"], "error": str(exc)[:300]})
                    print(f"[wave19/zig] FAIL {spec['pair_id']}: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:300]})
        print(f"[wave19/zig] CLONE FAIL {repo}: {exc}", file=sys.stderr, flush=True)


def build_all() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    # 1. MasterQ32/zig-uri — RFC-3986 URI parser & percent-encoder + HTTP retry + FS write + unlink
    uri_main = r'''const std = @import("std");
const uri = @import("vendor/uri.zig");
const http = @import("w19_http.zig");
const fs = @import("w19_fs.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const base = try fs.envOr(alloc, "API_BASE_URL", "http://api.local");
    defer alloc.free(base);
    const tok = try fs.envOr(alloc, "API_TOKEN", "");
    defer alloc.free(tok);

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const cfg_path = if (args.len > 1) args[1] else "cfg/target.txt";
    const raw = try fs.readText(alloc, cfg_path);
    defer alloc.free(raw);
    const trimmed = std.mem.trim(u8, raw, " \r\n\t");

    const parsed = try uri.parse(trimmed);
    const r = try http.getWithRetry(alloc, base, "/v1/uri-tag", tok, 3);
    defer alloc.free(r.body);
    defer alloc.free(r.token);

    const tag_esc = try uri.escapeString(alloc, std.mem.trim(u8, r.body, " \r\n\t"));
    defer alloc.free(tag_esc);

    const host = parsed.host orelse "none";
    const port = parsed.port orelse 0;
    const out = try std.fmt.allocPrint(alloc, "host={s} port={d} path={s} tag={s} tries={d}\n", .{ host, port, parsed.path, tag_esc, r.tries });
    defer alloc.free(out);
    try fs.writeText("uri_out.txt", out);

    const ack = try http.request(alloc, base, .POST, "/v1/uri-ack", tok, out);
    defer alloc.free(ack.body);
    defer alloc.free(ack.token);
    fs.removeIfExists("uri.lock");
    try std.io.getStdOut().writer().print("ZIG_URI:{s}:{d}:{s}:{d}:{s}\n", .{ host, port, tag_esc, r.tries, ack.body });
}
'''
    _run_repo_tasks(
        "MasterQ32/zig-uri",
        {"vendor/uri.zig": "uri.zig"},
        [
            {
                "pair_id": "w19-zig-uri-p1",
                "family": "w19-zig-uri",
                "entry_file": "main.zig",
                "entry_src": uri_main,
                "id_a": "w19-zig-uri-p1a",
                "id_b": "w19-zig-uri-p1b",
                "argv_a": ["cfg/target.txt"],
                "argv_b": ["cfg/target.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "zu1"},
                    "fs": {"cfg/target.txt": "https://edge.example.org:8443/v1/health\n", "uri.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "zu1"},
                    "fs": {"cfg/target.txt": "http://internal.svc:9000/v2/metrics\n", "uri.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/uri-tag", "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "eu west"},
                    ]},
                    {"method": "POST", "path": "/v1/uri-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/uri-tag", "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "eu west"},
                    ]},
                    {"method": "POST", "path": "/v1/uri-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-zig-uri-p2",
                "family": "w19-zig-uri",
                "entry_file": "main.zig",
                "entry_src": uri_main,
                "id_a": "w19-zig-uri-p2a",
                "id_b": "w19-zig-uri-p2b",
                "argv_a": ["cfg/u2.txt"],
                "argv_b": ["cfg/u2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "zu2"},
                    "fs": {"cfg/u2.txt": "https://api.prod:443/items\n", "uri.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "zu2"},
                    "fs": {"cfg/u2.txt": "https://api.prod:443/items\n", "uri.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/uri-tag", "status": 200, "body": "v1/a"},
                    {"method": "POST", "path": "/v1/uri-ack", "status": 200, "body": "r1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/uri-tag", "status": 200, "body": "v2/b+c"},
                    {"method": "POST", "path": "/v1/uri-ack", "status": 200, "body": "r2"},
                ],
            },
        ],
        compat_patch=True,
        rows=rows,
        errors=errors,
    )

    # 2. frmdstryr/zig-datetime — ISO-8601 date parsing & day-shift scheduling + 401 refresh (3 pairs = 6 tasks)
    dt_main = r'''const std = @import("std");
const dt = @import("vendor/datetime.zig");
const http = @import("w19_http.zig");
const fs = @import("w19_fs.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const base = try fs.envOr(alloc, "API_BASE_URL", "http://api.local");
    defer alloc.free(base);
    const tok = try fs.envOr(alloc, "API_TOKEN", "");
    defer alloc.free(tok);

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const cfg_path = if (args.len > 1) args[1] else "cfg/date.txt";
    const raw = try fs.readText(alloc, cfg_path);
    defer alloc.free(raw);
    const start_date = try dt.Date.parseIso(std.mem.trim(u8, raw, " \r\n\t"));

    const r = try http.getWithRefresh(alloc, base, "/v1/shift-days", tok);
    defer alloc.free(r.body);
    defer alloc.free(r.token);
    const delta = try std.fmt.parseInt(i32, std.mem.trim(u8, r.body, " \r\n\t"), 10);

    const end_date = start_date.shiftDays(delta);
    var iso_buf: [16]u8 = undefined;
    const iso = try end_date.formatIsoBuf(&iso_buf);
    const leap: u8 = if (dt.isLeapYear(end_date.year)) 1 else 0;

    const out = try std.fmt.allocPrint(alloc, "end={s} leap={d} refreshed={d}\n", .{ iso, leap, r.refreshed });
    defer alloc.free(out);
    try fs.writeText("schedule_date.txt", out);

    const ack = try http.request(alloc, base, .POST, "/v1/date-ack", r.token, out);
    defer alloc.free(ack.body);
    defer alloc.free(ack.token);
    fs.removeIfExists("date.lock");
    try std.io.getStdOut().writer().print("ZIG_DT:{s}:{d}:{d}:{s}\n", .{ iso, leap, r.refreshed, ack.body });
}
'''
    _run_repo_tasks(
        "frmdstryr/zig-datetime",
        {
            "vendor/datetime.zig": "src/datetime.zig",
            "vendor/timezones.zig": "src/timezones.zig",
            "vendor/dst_factory.zig": "src/dst_factory.zig",
        },
        [
            {
                "pair_id": "w19-zig-datetime-p1",
                "family": "w19-zig-datetime",
                "entry_file": "main.zig",
                "entry_src": dt_main,
                "id_a": "w19-zig-datetime-p1a",
                "id_b": "w19-zig-datetime-p1b",
                "argv_a": ["cfg/date.txt"],
                "argv_b": ["cfg/date.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "dt-old"},
                    "fs": {"cfg/date.txt": "2026-02-20\n", "date.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "dt-old"},
                    "fs": {"cfg/date.txt": "2028-02-20\n", "date.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/shift-days", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "12"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "dt-new"},
                    {"method": "POST", "path": "/v1/date-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/shift-days", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "12"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "dt-new"},
                    {"method": "POST", "path": "/v1/date-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-zig-datetime-p2",
                "family": "w19-zig-datetime",
                "entry_file": "main.zig",
                "entry_src": dt_main,
                "id_a": "w19-zig-datetime-p2a",
                "id_b": "w19-zig-datetime-p2b",
                "argv_a": ["cfg/d2.txt"],
                "argv_b": ["cfg/d2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "dt-ok"},
                    "fs": {"cfg/d2.txt": "2026-12-28\n", "date.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "dt-ok"},
                    "fs": {"cfg/d2.txt": "2026-12-28\n", "date.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/shift-days", "status": 200, "body": "5"},
                    {"method": "POST", "path": "/v1/date-ack", "status": 200, "body": "yr-next"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/shift-days", "status": 200, "body": "-10"},
                    {"method": "POST", "path": "/v1/date-ack", "status": 200, "body": "yr-same"},
                ],
            },
            {
                "pair_id": "w19-zig-datetime-p3",
                "family": "w19-zig-datetime",
                "entry_file": "main.zig",
                "entry_src": dt_main,
                "id_a": "w19-zig-datetime-p3a",
                "id_b": "w19-zig-datetime-p3b",
                "argv_a": ["cfg/d3.txt"],
                "argv_b": ["cfg/d3.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "dt3"},
                    "fs": {"cfg/d3.txt": "2024-02-28\n", "date.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "dt3"},
                    "fs": {"cfg/d3.txt": "2025-02-28\n", "date.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/shift-days", "status": 200, "body": "1"},
                    {"method": "POST", "path": "/v1/date-ack", "status": 200, "body": "leap-day"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/shift-days", "status": 200, "body": "1"},
                    {"method": "POST", "path": "/v1/date-ack", "status": 200, "body": "mar-1"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 3. mnemnion/mvzr — zero-alloc Zig regex matcher on sandbox log + HTTP pattern (3 pairs = 6 tasks)
    mvzr_main = r'''const std = @import("std");
const mvzr = @import("vendor/mvzr.zig");
const http = @import("w19_http.zig");
const fs = @import("w19_fs.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const base = try fs.envOr(alloc, "API_BASE_URL", "http://api.local");
    defer alloc.free(base);
    const tok = try fs.envOr(alloc, "API_TOKEN", "");
    defer alloc.free(tok);

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const cfg_path = if (args.len > 1) args[1] else "cfg/events.log";
    const raw = try fs.readText(alloc, cfg_path);
    defer alloc.free(raw);

    const r = try http.getWithRetry(alloc, base, "/v1/mvzr-pat", tok, 2);
    defer alloc.free(r.body);
    defer alloc.free(r.token);
    const pat = std.mem.trim(u8, r.body, " \r\n\t");
    const rx = mvzr.compile(pat) orelse return error.InvalidRegex;

    var hits: usize = 0;
    var first_slice: []const u8 = "NONE";
    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |ln| {
        if (ln.len == 0) continue;
        if (rx.match(ln)) |m| {
            hits += 1;
            if (hits == 1) first_slice = m.slice;
        }
    }

    const out = try std.fmt.allocPrint(alloc, "hits={d} first={s} tries={d}\n", .{ hits, first_slice, r.tries });
    defer alloc.free(out);
    try fs.writeText("mvzr_out.txt", out);

    const ack = try http.request(alloc, base, .POST, "/v1/mvzr-ack", tok, out);
    defer alloc.free(ack.body);
    defer alloc.free(ack.token);
    fs.removeIfExists("mvzr.lock");
    try std.io.getStdOut().writer().print("ZIG_MVZR:{d}:{s}:{d}:{s}\n", .{ hits, first_slice, r.tries, ack.body });
}
'''
    _run_repo_tasks(
        "mnemnion/mvzr",
        {"vendor/mvzr.zig": "src/mvzr.zig"},
        [
            {
                "pair_id": "w19-zig-mvzr-p1",
                "family": "w19-zig-mvzr",
                "entry_file": "main.zig",
                "entry_src": mvzr_main,
                "id_a": "w19-zig-mvzr-p1a",
                "id_b": "w19-zig-mvzr-p1b",
                "argv_a": ["cfg/events.log"],
                "argv_b": ["cfg/events.log"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "mv1"},
                    "fs": {"cfg/events.log": "INFO boot\nERR code=503\nERR code=504\n", "mvzr.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "mv1"},
                    "fs": {"cfg/events.log": "INFO boot\nWARN code=429\nINFO ready\n", "mvzr.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/mvzr-pat", "responses": [
                        {"status": 503, "body": "wait"},
                        {"status": 200, "body": "ERR code=[0-9]+"},
                    ]},
                    {"method": "POST", "path": "/v1/mvzr-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/mvzr-pat", "responses": [
                        {"status": 503, "body": "wait"},
                        {"status": 200, "body": "ERR code=[0-9]+"},
                    ]},
                    {"method": "POST", "path": "/v1/mvzr-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-zig-mvzr-p2",
                "family": "w19-zig-mvzr",
                "entry_file": "main.zig",
                "entry_src": mvzr_main,
                "id_a": "w19-zig-mvzr-p2a",
                "id_b": "w19-zig-mvzr-p2b",
                "argv_a": ["cfg/e2.log"],
                "argv_b": ["cfg/e2.log"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "mv2"},
                    "fs": {"cfg/e2.log": "sku-101 ok\nsku-202 ok\njob-9 fail\n", "mvzr.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "mv2"},
                    "fs": {"cfg/e2.log": "sku-101 ok\nsku-202 ok\njob-9 fail\n", "mvzr.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/mvzr-pat", "status": 200, "body": "sku-[0-9]+"},
                    {"method": "POST", "path": "/v1/mvzr-ack", "status": 200, "body": "h2"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/mvzr-pat", "status": 200, "body": "job-[0-9]+"},
                    {"method": "POST", "path": "/v1/mvzr-ack", "status": 200, "body": "h1"},
                ],
            },
            {
                "pair_id": "w19-zig-mvzr-p3",
                "family": "w19-zig-mvzr",
                "entry_file": "main.zig",
                "entry_src": mvzr_main,
                "id_a": "w19-zig-mvzr-p3a",
                "id_b": "w19-zig-mvzr-p3b",
                "argv_a": ["cfg/e3.log"],
                "argv_b": ["cfg/e3.log"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "mv3"},
                    "fs": {"cfg/e3.log": "v1.2.3\nv2.0.0\n", "mvzr.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "mv3"},
                    "fs": {"cfg/e3.log": "v1.2.3\nalpha\n", "mvzr.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/mvzr-pat", "status": 200, "body": "v[0-9]+\\.[0-9]+\\.[0-9]+"},
                    {"method": "POST", "path": "/v1/mvzr-ack", "status": 200, "body": "ok-2"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/mvzr-pat", "status": 200, "body": "v[0-9]+\\.[0-9]+\\.[0-9]+"},
                    {"method": "POST", "path": "/v1/mvzr-ack", "status": 200, "body": "ok-1"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 4. JakubSzark/zig-string — UTF-8 String transform + HTTP suffix + FS write + unlink
    zstr_main = r'''const std = @import("std");
const String = @import("vendor/zig-string.zig").String;
const http = @import("w19_http.zig");
const fs = @import("w19_fs.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const base = try fs.envOr(alloc, "API_BASE_URL", "http://api.local");
    defer alloc.free(base);
    const tok = try fs.envOr(alloc, "API_TOKEN", "");
    defer alloc.free(tok);

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const cfg_path = if (args.len > 1) args[1] else "cfg/label.txt";
    const raw = try fs.readText(alloc, cfg_path);
    defer alloc.free(raw);

    var s = try String.init_with_contents(alloc, std.mem.trim(u8, raw, " \r\n\t"));
    defer s.deinit();
    s.toUppercase();

    const r = try http.getWithRefresh(alloc, base, "/v1/label-env", tok);
    defer alloc.free(r.body);
    defer alloc.free(r.token);
    try s.concat("-");
    try s.concat(std.mem.trim(u8, r.body, " \r\n\t"));

    const out = try std.fmt.allocPrint(alloc, "label={s} len={d} refreshed={d}\n", .{ s.str(), s.len(), r.refreshed });
    defer alloc.free(out);
    try fs.writeText("label_out.txt", out);

    const ack = try http.request(alloc, base, .POST, "/v1/label-ack", r.token, s.str());
    defer alloc.free(ack.body);
    defer alloc.free(ack.token);
    fs.removeIfExists("label.lock");
    try std.io.getStdOut().writer().print("ZIG_STR:{s}:{d}:{d}:{s}\n", .{ s.str(), s.len(), r.refreshed, ack.body });
}
'''
    _run_repo_tasks(
        "JakubSzark/zig-string",
        {"vendor/zig-string.zig": "zig-string.zig"},
        [
            {
                "pair_id": "w19-zig-string-p1",
                "family": "w19-zig-string",
                "entry_file": "main.zig",
                "entry_src": zstr_main,
                "id_a": "w19-zig-string-p1a",
                "id_b": "w19-zig-string-p1b",
                "argv_a": ["cfg/label.txt"],
                "argv_b": ["cfg/label.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "zs-old"},
                    "fs": {"cfg/label.txt": "  worker_eu  \n", "label.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "zs-old"},
                    "fs": {"cfg/label.txt": "  worker_us  \n", "label.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/label-env", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "PROD"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "zs-new"},
                    {"method": "POST", "path": "/v1/label-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/label-env", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "PROD"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "zs-new"},
                    {"method": "POST", "path": "/v1/label-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-zig-string-p2",
                "family": "w19-zig-string",
                "entry_file": "main.zig",
                "entry_src": zstr_main,
                "id_a": "w19-zig-string-p2a",
                "id_b": "w19-zig-string-p2b",
                "argv_a": ["cfg/l2.txt"],
                "argv_b": ["cfg/l2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "zs-ok"},
                    "fs": {"cfg/l2.txt": "cache\n", "label.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "zs-ok"},
                    "fs": {"cfg/l2.txt": "cache\n", "label.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/label-env", "status": 200, "body": "BLUE"},
                    {"method": "POST", "path": "/v1/label-ack", "status": 200, "body": "b1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/label-env", "status": 200, "body": "GREEN"},
                    {"method": "POST", "path": "/v1/label-ack", "status": 200, "body": "g1"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 5. r4gus/uuid-zig — deterministic UUID v5 (SHA-1 namespace) + URN serialization + HTTP retry (3 pairs = 6 tasks)
    uuid_main = r'''const std = @import("std");
const urn = @import("vendor/urn.zig");
const v5 = @import("vendor/v5.zig");
const http = @import("w19_http.zig");
const fs = @import("w19_fs.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const base = try fs.envOr(alloc, "API_BASE_URL", "http://api.local");
    defer alloc.free(base);
    const tok = try fs.envOr(alloc, "API_TOKEN", "");
    defer alloc.free(tok);

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const cfg_path = if (args.len > 1) args[1] else "cfg/ns.txt";
    const ns_raw = try fs.readText(alloc, cfg_path);
    defer alloc.free(ns_raw);
    const ns_uuid = try urn.deserialize(std.mem.trim(u8, ns_raw, " \r\n\t"));

    const r = try http.getWithRetry(alloc, base, "/v1/resource-name", tok, 2);
    defer alloc.free(r.body);
    defer alloc.free(r.token);
    const name = std.mem.trim(u8, r.body, " \r\n\t");

    const derived = v5.new(ns_uuid, name);
    const serialized = urn.serialize(derived);

    const out = try std.fmt.allocPrint(alloc, "uuid={s} name={s} tries={d}\n", .{ serialized, name, r.tries });
    defer alloc.free(out);
    try fs.writeText("uuid_out.txt", out);

    const ack = try http.request(alloc, base, .POST, "/v1/uuid-ack", tok, &serialized);
    defer alloc.free(ack.body);
    defer alloc.free(ack.token);
    fs.removeIfExists("uuid.lock");
    try std.io.getStdOut().writer().print("ZIG_UUID:{s}:{d}:{s}\n", .{ serialized, r.tries, ack.body });
}
'''
    _run_repo_tasks(
        "r4gus/uuid-zig",
        {
            "vendor/core.zig": "src/core.zig",
            "vendor/urn.zig": "src/urn.zig",
            "vendor/v5.zig": "src/v5.zig",
        },
        [
            {
                "pair_id": "w19-zig-uuid-p1",
                "family": "w19-zig-uuid",
                "entry_file": "main.zig",
                "entry_src": uuid_main,
                "id_a": "w19-zig-uuid-p1a",
                "id_b": "w19-zig-uuid-p1b",
                "argv_a": ["cfg/ns.txt"],
                "argv_b": ["cfg/ns.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "uu1"},
                    "fs": {"cfg/ns.txt": "6ba7b810-9dad-11d1-80b4-00c04fd430c8\n", "uuid.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "uu1"},
                    "fs": {"cfg/ns.txt": "6ba7b811-9dad-11d1-80b4-00c04fd430c8\n", "uuid.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/resource-name", "responses": [
                        {"status": 429, "body": "slow"},
                        {"status": 200, "body": "api.example.com"},
                    ]},
                    {"method": "POST", "path": "/v1/uuid-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/resource-name", "responses": [
                        {"status": 429, "body": "slow"},
                        {"status": 200, "body": "api.example.com"},
                    ]},
                    {"method": "POST", "path": "/v1/uuid-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-zig-uuid-p2",
                "family": "w19-zig-uuid",
                "entry_file": "main.zig",
                "entry_src": uuid_main,
                "id_a": "w19-zig-uuid-p2a",
                "id_b": "w19-zig-uuid-p2b",
                "argv_a": ["cfg/ns2.txt"],
                "argv_b": ["cfg/ns2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "uu2"},
                    "fs": {"cfg/ns2.txt": "6ba7b810-9dad-11d1-80b4-00c04fd430c8\n", "uuid.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "uu2"},
                    "fs": {"cfg/ns2.txt": "6ba7b810-9dad-11d1-80b4-00c04fd430c8\n", "uuid.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/resource-name", "status": 200, "body": "svc-alpha"},
                    {"method": "POST", "path": "/v1/uuid-ack", "status": 200, "body": "r1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/resource-name", "status": 200, "body": "svc-beta"},
                    {"method": "POST", "path": "/v1/uuid-ack", "status": 200, "body": "r2"},
                ],
            },
            {
                "pair_id": "w19-zig-uuid-p3",
                "family": "w19-zig-uuid",
                "entry_file": "main.zig",
                "entry_src": uuid_main,
                "id_a": "w19-zig-uuid-p3a",
                "id_b": "w19-zig-uuid-p3b",
                "argv_a": ["cfg/ns3.txt"],
                "argv_b": ["cfg/ns3.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "uu3"},
                    "fs": {"cfg/ns3.txt": "6ba7b812-9dad-11d1-80b4-00c04fd430c8\n", "uuid.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "uu3"},
                    "fs": {"cfg/ns3.txt": "6ba7b814-9dad-11d1-80b4-00c04fd430c8\n", "uuid.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/resource-name", "status": 200, "body": "node-1"},
                    {"method": "POST", "path": "/v1/uuid-ack", "status": 200, "body": "n1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/resource-name", "status": 200, "body": "node-1"},
                    {"method": "POST", "path": "/v1/uuid-ack", "status": 200, "body": "n2"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 6. MasterQ32/zig-args (zig-0.13.x) — typed CLI flags parser + FS read + HTTP 401 refresh + write
    zargs_main = r'''const std = @import("std");
const argsParser = @import("vendor/args.zig");
const http = @import("w19_http.zig");
const fs = @import("w19_fs.zig");

const CliOpts = struct {
    env: []const u8 = "dev",
    scale: i32 = 2,
    input: []const u8 = "cfg/val.txt",

    pub const shorthands = .{
        .e = "env",
        .s = "scale",
        .i = "input",
    };
};

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const parsed = try argsParser.parseForCurrentProcess(CliOpts, alloc, .print);
    defer parsed.deinit();

    const base = try fs.envOr(alloc, "API_BASE_URL", "http://api.local");
    defer alloc.free(base);
    const tok = try fs.envOr(alloc, "API_TOKEN", "");
    defer alloc.free(tok);

    const raw = try fs.readText(alloc, parsed.options.input);
    defer alloc.free(raw);
    const val = try std.fmt.parseInt(i32, std.mem.trim(u8, raw, " \r\n\t"), 10);

    const qpath = try std.fmt.allocPrint(alloc, "/v1/bias?env={s}", .{parsed.options.env});
    defer alloc.free(qpath);
    const r = try http.getWithRefresh(alloc, base, qpath, tok);
    defer alloc.free(r.body);
    defer alloc.free(r.token);
    const bias = try std.fmt.parseInt(i32, std.mem.trim(u8, r.body, " \r\n\t"), 10);

    const total = val * parsed.options.scale + bias;
    const out = try std.fmt.allocPrint(alloc, "env={s} total={d} refreshed={d}\n", .{ parsed.options.env, total, r.refreshed });
    defer alloc.free(out);
    try fs.writeText("args_out.txt", out);

    const ack = try http.request(alloc, base, .POST, "/v1/args-ack", r.token, out);
    defer alloc.free(ack.body);
    defer alloc.free(ack.token);
    fs.removeIfExists("args.lock");
    try std.io.getStdOut().writer().print("ZIG_ARGS:{s}:{d}:{d}:{s}\n", .{ parsed.options.env, total, r.refreshed, ack.body });
}
'''
    _run_repo_tasks(
        "MasterQ32/zig-args",
        {"vendor/args.zig": "args.zig"},
        [
            {
                "pair_id": "w19-zig-args-p1",
                "family": "w19-zig-args",
                "entry_file": "main.zig",
                "entry_src": zargs_main,
                "id_a": "w19-zig-args-p1a",
                "id_b": "w19-zig-args-p1b",
                "argv_a": ["--env", "prod", "--scale", "4", "--input", "cfg/val.txt"],
                "argv_b": ["--env", "stage", "--scale", "3", "--input", "cfg/val.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "za-old"},
                    "fs": {"cfg/val.txt": "12\n", "args.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "za-old"},
                    "fs": {"cfg/val.txt": "12\n", "args.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/bias", "query": {"env": "prod"}, "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "10"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "za-new"},
                    {"method": "POST", "path": "/v1/args-ack", "status": 200, "body": "ok-prod"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/bias", "query": {"env": "stage"}, "status": 200, "body": "5"},
                    {"method": "POST", "path": "/v1/args-ack", "status": 200, "body": "ok-stage"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-zig-args-p2",
                "family": "w19-zig-args",
                "entry_file": "main.zig",
                "entry_src": zargs_main,
                "id_a": "w19-zig-args-p2a",
                "id_b": "w19-zig-args-p2b",
                "argv_a": ["-e", "eu", "-s", "5", "-i", "cfg/v2.txt"],
                "argv_b": ["-e", "eu", "-s", "2", "-i", "cfg/v2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "za-ok"},
                    "fs": {"cfg/v2.txt": "20\n", "args.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "za-ok"},
                    "fs": {"cfg/v2.txt": "20\n", "args.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/bias", "query": {"env": "eu"}, "status": 200, "body": "7"},
                    {"method": "POST", "path": "/v1/args-ack", "status": 200, "body": "r1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/bias", "query": {"env": "eu"}, "status": 200, "body": "7"},
                    {"method": "POST", "path": "/v1/args-ack", "status": 200, "body": "r2"},
                ],
            },
        ],
        ref="zig-0.13.x",
        compat_patch=True,
        rows=rows,
        errors=errors,
    )

    # 7. karlseguin/log.zig (zig-0.14) — structured Config & Level parsing + HTTP override + FS write
    logzig_main = r'''const std = @import("std");
const logz = @import("vendor/logz.zig");
const http = @import("w19_http.zig");
const fs = @import("w19_fs.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const base = try fs.envOr(alloc, "API_BASE_URL", "http://api.local");
    defer alloc.free(base);
    const tok = try fs.envOr(alloc, "API_TOKEN", "");
    defer alloc.free(tok);

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const cfg_path = if (args.len > 1) args[1] else "cfg/log.txt";
    const raw = try fs.readText(alloc, cfg_path);
    defer alloc.free(raw);
    const lvl_s = std.mem.trim(u8, raw, " \r\n\t");
    const lvl = logz.Level.parse(lvl_s) orelse logz.Level.Info;

    const r = try http.getWithRetry(alloc, base, "/v1/log-buf", tok, 2);
    defer alloc.free(r.body);
    defer alloc.free(r.token);
    const buf_sz = try std.fmt.parseInt(usize, std.mem.trim(u8, r.body, " \r\n\t"), 10);

    const cfg = logz.Config{
        .pool_size = 16,
        .buffer_size = buf_sz,
        .level = lvl,
        .encoding = .logfmt,
    };
    const total_bytes = cfg.pool_size * cfg.buffer_size;

    const out = try std.fmt.allocPrint(alloc, "level={s} pool={d} buf={d} total={d} enc={s} tries={d}\n", .{
        @tagName(cfg.level),
        cfg.pool_size,
        cfg.buffer_size,
        total_bytes,
        @tagName(cfg.encoding),
        r.tries,
    });
    defer alloc.free(out);
    try fs.writeText("logcfg_out.txt", out);

    const ack = try http.request(alloc, base, .POST, "/v1/logcfg-ack", tok, out);
    defer alloc.free(ack.body);
    defer alloc.free(ack.token);
    fs.removeIfExists("logcfg.lock");
    try std.io.getStdOut().writer().print("ZIG_LOGCFG:{s}:{d}:{d}:{s}\n", .{ @tagName(cfg.level), total_bytes, r.tries, ack.body });
}
'''
    _run_repo_tasks(
        "karlseguin/log.zig",
        {
            "vendor/logz.zig": "src/logz.zig",
            "vendor/config.zig": "src/config.zig",
            "vendor/pool.zig": "src/pool.zig",
            "vendor/buffer.zig": "src/buffer.zig",
            "vendor/logfmt.zig": "src/logfmt.zig",
            "vendor/json.zig": "src/json.zig",
            "vendor/metrics.zig": "src/metrics.zig",
            "vendor/t.zig": "src/t.zig",
        },
        [
            {
                "pair_id": "w19-zig-logzig-p1",
                "family": "w19-zig-logzig",
                "entry_file": "main.zig",
                "entry_src": logzig_main,
                "id_a": "w19-zig-logzig-p1a",
                "id_b": "w19-zig-logzig-p1b",
                "argv_a": ["cfg/log.txt"],
                "argv_b": ["cfg/log.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lz1"},
                    "fs": {"cfg/log.txt": "warn\n", "logcfg.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lz1"},
                    "fs": {"cfg/log.txt": "debug\n", "logcfg.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/log-buf", "responses": [
                        {"status": 503, "body": "wait"},
                        {"status": 200, "body": "2048"},
                    ]},
                    {"method": "POST", "path": "/v1/logcfg-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/log-buf", "responses": [
                        {"status": 503, "body": "wait"},
                        {"status": 200, "body": "2048"},
                    ]},
                    {"method": "POST", "path": "/v1/logcfg-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-zig-logzig-p2",
                "family": "w19-zig-logzig",
                "entry_file": "main.zig",
                "entry_src": logzig_main,
                "id_a": "w19-zig-logzig-p2a",
                "id_b": "w19-zig-logzig-p2b",
                "argv_a": ["cfg/l2.txt"],
                "argv_b": ["cfg/l2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lz2"},
                    "fs": {"cfg/l2.txt": "err\n", "logcfg.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lz2"},
                    "fs": {"cfg/l2.txt": "err\n", "logcfg.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/log-buf", "status": 200, "body": "1024"},
                    {"method": "POST", "path": "/v1/logcfg-ack", "status": 200, "body": "b1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/log-buf", "status": 200, "body": "4096"},
                    {"method": "POST", "path": "/v1/logcfg-ack", "status": 200, "body": "b4"},
                ],
            },
        ],
        ref="zig-0.14",
        rows=rows,
        errors=errors,
    )

    return rows, errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "zig.jsonl")
    args = ap.parse_args()
    rows, errors = build_all()
    write_shard(rows, args.out)
    print(f"[wave19/zig] DONE rows={len(rows)} errors={len(errors)} -> {args.out}", file=sys.stderr, flush=True)
    if errors:
        for e in errors:
            print(f"  ERR: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
