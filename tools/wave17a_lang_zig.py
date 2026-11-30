"""Wave 17A & RealPolyglotBench v2 Part 1 — Real-OSS Zig 0.14.0 Messy Real-I/O Builder.

Wave 17A Training (6 real GitHub OSS repos x 4 tasks = 24 tasks, 12 causal pairs, 6 families):
  1. karlseguin/cache.zig      (ref zig-0.14 — segmented LRU/TTL cache)     [4 tasks, 2 pairs, handover on pair 2]
  2. karlseguin/metrics.zig    (ref zig-0.14 — Prometheus metrics registry) [4 tasks, 2 pairs, handover on pair 2]
  3. karlseguin/typed.zig      (Typed dynamic KV/JSON map)                  [4 tasks, 2 pairs]
  4. Hejsil/zig-clap           (ref 0.10.0 — comptime CLI argument parser)  [4 tasks, 2 pairs]
  5. sam701/zig-toml           (ref last-zig-0.14.1 — TOML parser)          [4 tasks, 2 pairs]
  6. karlseguin/zul            (ref zig-0.13 — StringBuilder/DateTime)      [4 tasks, 2 pairs]

RealPolyglotBench v2 Part 1 Held-Out (`zig-messy-io`, 3 DISJOINT real GitHub OSS repos -> 10 tasks, 5 pairs):
  1. kubkon/zig-yaml           (ref zig-0.14.0 — YAML parser/AST)           [4 tasks, 2 pairs, handover on pair 2]
  2. kristoff-it/ziggy         (ref zig-0.14.0-dev — Ziggy config parser)   [4 tasks, 2 pairs]
  3. karlseguin/http.zig       (ref zig-0.14 — StringKeyValue & Params)     [2 tasks, 1 pair]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from wave17a_oss_lib import (
    build_and_export_oss_task,
    clone_oss_repo,
    verify_pair_divergence,
)

ZIG_HTTP_CLIENT = r"""const std = @import("std");

pub const HttpResp = struct {
    status: u16,
    body: []u8,
    tries: usize,
};

pub fn request(
    alloc: std.mem.Allocator,
    base_url: []const u8,
    method: std.http.Method,
    path: []const u8,
    auth_header: []const u8,
    payload: ?[]const u8,
) !HttpResp {
    const url = try std.fmt.allocPrint(alloc, "{s}{s}", .{ base_url, path });
    defer alloc.free(url);

    var client = std.http.Client{ .allocator = alloc };
    defer client.deinit();

    var resp_buf = std.ArrayList(u8).init(alloc);
    errdefer resp_buf.deinit();

    var hdrs_buf: [2]std.http.Header = undefined;
    var hdr_len: usize = 0;
    if (auth_header.len > 0) {
        hdrs_buf[hdr_len] = .{ .name = "Authorization", .value = auth_header };
        hdr_len += 1;
    }
    if (payload != null) {
        hdrs_buf[hdr_len] = .{ .name = "Content-Type", .value = "application/json" };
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
    };
}

pub fn getWithRetry(
    alloc: std.mem.Allocator,
    base_url: []const u8,
    path: []const u8,
    auth_header: []const u8,
    max_attempts: usize,
) !HttpResp {
    const cap = @max(@as(usize, 1), max_attempts);
    var tries: usize = 0;
    while (tries < cap) {
        tries += 1;
        const r = try request(alloc, base_url, .GET, path, auth_header, null);
        if ((r.status != 503 and r.status != 429) or tries >= cap) {
            return HttpResp{ .status = r.status, .body = r.body, .tries = tries };
        }
        alloc.free(r.body);
    }
    unreachable;
}
"""

ZIG_FS_STORE = r"""const std = @import("std");

pub fn readText(alloc: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.fs.cwd().readFileAlloc(alloc, path, 65536);
}

pub fn writeAtomic(alloc: std.mem.Allocator, final_path: []const u8, content: []const u8) !void {
    if (std.fs.path.dirname(final_path)) |dir| {
        if (dir.len > 0) try std.fs.cwd().makePath(dir);
    }
    const tmp = try std.fmt.allocPrint(alloc, "{s}.tmp", .{final_path});
    defer alloc.free(tmp);
    try std.fs.cwd().writeFile(.{ .sub_path = tmp, .data = content });
    try std.fs.cwd().rename(tmp, final_path);
}

pub fn appendLine(alloc: std.mem.Allocator, path: []const u8, line: []const u8) !void {
    if (std.fs.path.dirname(path)) |dir| {
        if (dir.len > 0) try std.fs.cwd().makePath(dir);
    }
    const prev = std.fs.cwd().readFileAlloc(alloc, path, 65536) catch try alloc.dupe(u8, "");
    defer alloc.free(prev);
    const next = try std.fmt.allocPrint(alloc, "{s}{s}\n", .{ prev, line });
    defer alloc.free(next);
    try std.fs.cwd().writeFile(.{ .sub_path = path, .data = next });
}

pub fn removeIfExists(path: []const u8) void {
    std.fs.cwd().deleteFile(path) catch {};
}
"""

ZIG_POLICY = r"""const std = @import("std");

pub const RuntimePolicy = struct {
    api_base: []u8,
    app_env: []u8,
    api_token: []u8,
    max_retries: usize,
    strict_mode: bool,

    pub fn deinit(self: *RuntimePolicy, alloc: std.mem.Allocator) void {
        alloc.free(self.api_base);
        alloc.free(self.app_env);
        alloc.free(self.api_token);
    }
};

fn envOr(alloc: std.mem.Allocator, key: []const u8, fallback: []const u8) ![]u8 {
    return std.process.getEnvVarOwned(alloc, key) catch try alloc.dupe(u8, fallback);
}

pub fn load(alloc: std.mem.Allocator) !RuntimePolicy {
    const base = try envOr(alloc, "API_BASE_URL", "http://127.0.0.1:80");
    const env = try envOr(alloc, "APP_ENV", "dev");
    const tok = try envOr(alloc, "API_TOKEN", "");
    const ret_s = try envOr(alloc, "MAX_RETRIES", "2");
    defer alloc.free(ret_s);
    const strict_s = try envOr(alloc, "STRICT_MODE", "0");
    defer alloc.free(strict_s);

    const ret = @max(@as(usize, 1), std.fmt.parseInt(usize, ret_s, 10) catch 2);
    const strict = std.mem.eql(u8, strict_s, "1") or std.mem.eql(u8, strict_s, "true");
    return RuntimePolicy{
        .api_base = base,
        .app_env = env,
        .api_token = tok,
        .max_retries = ret,
        .strict_mode = strict,
    };
}
"""

ZIG_REPORT = r"""const std = @import("std");

pub fn formatKv(alloc: std.mem.Allocator, key: []const u8, val: []const u8) ![]u8 {
    return std.fmt.allocPrint(alloc, "{s}={s}\n", .{ key, val });
}
"""


def _sanitize_zig_oss(text: str, *, stub_test_import: bool = False) -> str:
    # Zig 0.14 rejects literal tab bytes inside // comments (e.g., older 0.12 branches).
    text = re.sub(r"//[^\n]*", lambda m: m.group(0).replace("\t", "    "), text)
    if stub_test_import:
        text = text.replace('const t = @import("t.zig");', "const t = struct {};")
    return text


def _collect_zig_files(
    repo_dir: Path,
    src_root: str,
    *,
    include_rels: list[str] | None = None,
) -> dict[str, str]:
    root = repo_dir / src_root if src_root else repo_dir
    out: dict[str, str] = {}
    if include_rels is not None:
        stub_t = "t.zig" not in include_rels
        for rel in include_rels:
            p = root / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing Zig OSS file: {p}")
            out[f"src/vendor/{rel}"] = _sanitize_zig_oss(
                p.read_text(encoding="utf-8", errors="replace"),
                stub_test_import=stub_t,
            )
        return out
    for p in sorted(root.rglob("*.zig")):
        if not p.is_file() or p.name == "build.zig":
            continue
        rel = p.relative_to(root).as_posix()
        out[f"src/vendor/{rel}"] = _sanitize_zig_oss(p.read_text(encoding="utf-8", errors="replace"))
    return out


def _run_zig_repo_specs(
    repo: str,
    src_root: str,
    family: str,
    main_zig: str,
    pairs: list[dict[str, Any]],
    *,
    split: str,
    split_prefix: str,
    ref: str | None = None,
    include_rels: list[str] | None = None,
    track: str | None = None,
    benchmark: str | None = None,
    features: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with clone_oss_repo(repo, ref=ref) as (repo_dir, oss_meta):
        oss_texts = _collect_zig_files(repo_dir, src_root, include_rels=include_rels)
        files = {
            **oss_texts,
            "src/http_client.zig": ZIG_HTTP_CLIENT,
            "src/fs_store.zig": ZIG_FS_STORE,
            "src/policy.zig": ZIG_POLICY,
            "src/report.zig": ZIG_REPORT,
            "src/main.zig": main_zig,
        }
        oss_file_list = sorted(oss_texts.keys())
        for pair in pairs:
            pair_rows: list[dict[str, Any]] = []
            for role, item in (("base", pair["a"]), ("counterfactual", pair["b"])):
                task: dict[str, Any] = {
                    "id": item["id"],
                    "family": family,
                    "language": "zig",
                    "executionKind": "cli",
                    "worldMode": "stateful",
                    "realIo": True,
                    "batchCommutativeReads": True,
                    "files": files,
                    "entryFile": "src/main.zig",
                    "entry": "main",
                    "argv": item.get("argv", []),
                    "stdin": item.get("stdin", ""),
                    "initialWorld": item["initialWorld"],
                    "httpFixtures": item.get("httpFixtures", []),
                    "timeoutMs": 30000,
                }
                row = build_and_export_oss_task(
                    task,
                    oss_meta=oss_meta,
                    oss_files=oss_file_list,
                    split=split,
                    split_component=f"{split_prefix}:zig:{family}",
                    pair_id=pair["pair_id"],
                    pair_role=role,
                    features=[*(features or []), *(pair.get("features") or [])],
                    tier=5,
                    track=track,
                    benchmark=benchmark,
                    enable_handover=bool(pair.get("enable_handover", False)),
                    handover_summary=pair.get("handover_summary", ""),
                )
                pair_rows.append(row)
            verify_pair_divergence(pair_rows[0], pair_rows[1])
            rows.extend(pair_rows)
    return rows


# ---------------------------------------------------------------------------
# Wave 17A Zig Training Builder (6 real OSS repos -> 24 tasks, 12 pairs)
# ---------------------------------------------------------------------------

def build_wave17a_zig_tasks() -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. karlseguin/cache.zig (zig-0.14) — Segmented LRU cache hydrated from sandbox + HTTP
    cache_main = r"""const std = @import("std");
const http_client = @import("http_client.zig");
const fs_store = @import("fs_store.zig");
const policy = @import("policy.zig");
const cache = @import("vendor/cache.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var pol = try policy.load(alloc);
    defer pol.deinit(alloc);

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const probe_key = if (args.len > 1) args[1] else "k1";

    var c = try cache.Cache(i64).init(alloc, .{ .max_size = 64, .segment_count = 2 });
    defer c.deinit();

    const seed = try fs_store.readText(alloc, "data/cache_seed.txt");
    defer alloc.free(seed);
    var lit = std.mem.splitScalar(u8, seed, '\n');
    while (lit.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \r\t");
        if (trimmed.len == 0) continue;
        if (std.mem.indexOfScalar(u8, trimmed, '=')) |eq| {
            const k = trimmed[0..eq];
            const v = std.fmt.parseInt(i64, trimmed[eq + 1 ..], 10) catch 0;
            try c.put(k, v, .{ .ttl = 300 });
        }
    }

    const path = try std.fmt.allocPrint(alloc, "/v1/cache-patch?key={s}", .{probe_key});
    defer alloc.free(path);
    const resp = try http_client.getWithRetry(alloc, pol.api_base, path, "", pol.max_retries);
    defer alloc.free(resp.body);

    if (resp.status == 200) {
        var rit = std.mem.splitScalar(u8, resp.body, '\n');
        while (rit.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \r\t");
            if (trimmed.len == 0) continue;
            if (std.mem.startsWith(u8, trimmed, "DEL ")) {
                _ = c.del(trimmed[4..]);
            } else if (std.mem.indexOfScalar(u8, trimmed, '=')) |eq| {
                const k = trimmed[0..eq];
                const v = std.fmt.parseInt(i64, trimmed[eq + 1 ..], 10) catch 0;
                try c.put(k, v, .{ .ttl = 300 });
            }
        }
    }

    var found: bool = false;
    var val: i64 = -1;
    if (c.get(probe_key)) |entry| {
        defer entry.release();
        found = true;
        val = entry.value;
    }

    const out = try std.fmt.allocPrint(alloc, "key={s}\nfound={}\nval={d}\ntries={d}\n", .{ probe_key, found, val, resp.tries });
    defer alloc.free(out);
    try fs_store.writeAtomic(alloc, "out/cache_probe.txt", out);
    fs_store.removeIfExists("locks/cache.lock");

    const stdout = std.io.getStdOut().writer();
    try stdout.print("ZIG_CACHE key={s} found={} val={d} tries={d}\n", .{ probe_key, found, val, resp.tries });
}
"""
    try:
        all_rows.extend(_run_zig_repo_specs(
            "karlseguin/cache.zig",
            "src",
            "w17a-zig-cache-segmented",
            cache_main,
            [
                {
                    "pair_id": "w17a-zig-cache-pair-patch-del",
                    "features": ["cache-zig", "http-retry", "lock-unlink"],
                    "a": {
                        "id": "w17a-zig-cache-update-a",
                        "argv": ["sessionA"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/cache_seed.txt": "sessionA=10\nsessionB=20\n", "locks/cache.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/cache-patch", "query": {"key": "sessionA"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "sessionA=99\n"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-zig-cache-evict-b",
                        "argv": ["sessionA"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/cache_seed.txt": "sessionA=10\nsessionB=20\n", "locks/cache.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/cache-patch", "query": {"key": "sessionA"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "DEL sessionA\n"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-zig-cache-pair-handover",
                    "enable_handover": True,
                    "handover_summary": "Hydrated karlseguin/cache.zig segmented LRU from cache_seed.txt and HTTP patch; write cache_probe.txt.",
                    "features": ["cache-zig"],
                    "a": {
                        "id": "w17a-zig-cache-hit-c",
                        "argv": ["sessionB"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/cache_seed.txt": "sessionB=42\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/cache-patch", "query": {"key": "sessionB"}, "status": 404, "body": "none"},
                        ],
                    },
                    "b": {
                        "id": "w17a-zig-cache-miss-d",
                        "argv": ["sessionC"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/cache_seed.txt": "sessionB=42\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/cache-patch", "query": {"key": "sessionC"}, "status": 404, "body": "none"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            ref="zig-0.14",
            features=["karlseguin-cache-zig"],
        ))
    except Exception as exc:
        errors.append(f"zig/cache.zig: {exc}")

    # 2. karlseguin/metrics.zig (zig-0.14) — Prometheus metrics registry exporting exposition format
    metrics_main = r"""const std = @import("std");
const http_client = @import("http_client.zig");
const fs_store = @import("fs_store.zig");
const policy = @import("policy.zig");
const m = @import("vendor/metrics.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var pol = try policy.load(alloc);
    defer pol.deinit(alloc);

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const svc = if (args.len > 1) args[1] else "api";

    var req_counter = m.Counter(u64).init("http_requests_total", .{ .help = "Total requests" }, .{});
    var err_gauge = m.Gauge(i64).init("active_errors", .{ .help = "Active errors" }, .{});

    const seed = try fs_store.readText(alloc, "data/base_metrics.txt");
    defer alloc.free(seed);
    var it = std.mem.splitScalar(u8, seed, '\n');
    while (it.next()) |line| {
        const t = std.mem.trim(u8, line, " \r\t");
        if (std.mem.startsWith(u8, t, "req=")) {
            req_counter.incrBy(std.fmt.parseInt(u64, t[4..], 10) catch 0);
        } else if (std.mem.startsWith(u8, t, "err=")) {
            err_gauge.set(std.fmt.parseInt(i64, t[4..], 10) catch 0);
        }
    }

    const path = try std.fmt.allocPrint(alloc, "/v1/metric-delta?svc={s}", .{svc});
    defer alloc.free(path);
    const resp = try http_client.getWithRetry(alloc, pol.api_base, path, "", pol.max_retries);
    defer alloc.free(resp.body);
    if (resp.status == 200) {
        var rit = std.mem.splitScalar(u8, resp.body, '\n');
        while (rit.next()) |line| {
            const t = std.mem.trim(u8, line, " \r\t");
            if (std.mem.startsWith(u8, t, "req=")) {
                req_counter.incrBy(std.fmt.parseInt(u64, t[4..], 10) catch 0);
            } else if (std.mem.startsWith(u8, t, "err=")) {
                err_gauge.set(std.fmt.parseInt(i64, t[4..], 10) catch 0);
            }
        }
    }

    var prom = std.ArrayList(u8).init(alloc);
    defer prom.deinit();
    try req_counter.write(prom.writer());
    try err_gauge.write(prom.writer());

    try fs_store.writeAtomic(alloc, "out/metrics.prom", prom.items);
    const ack = try http_client.request(alloc, pol.api_base, .POST, "/v1/metrics/push", "", prom.items);
    defer alloc.free(ack.body);

    const stdout = std.io.getStdOut().writer();
    try stdout.print("ZIG_METRICS svc={s} bytes={d} tries={d} ack={d}\n", .{ svc, prom.items.len, resp.tries, ack.status });
}
"""
    try:
        all_rows.extend(_run_zig_repo_specs(
            "karlseguin/metrics.zig",
            "src",
            "w17a-zig-metrics-prom",
            metrics_main,
            [
                {
                    "pair_id": "w17a-zig-metrics-pair-delta",
                    "features": ["metrics-zig", "prometheus", "http-post"],
                    "a": {
                        "id": "w17a-zig-metrics-spike-a",
                        "argv": ["gateway"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/base_metrics.txt": "req=100\nerr=1\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/metric-delta", "query": {"svc": "gateway"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "req=45\nerr=5\n"}],
                            },
                            {"method": "POST", "path": "/v1/metrics/push", "status": 200, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-zig-metrics-calm-b",
                        "argv": ["gateway"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/base_metrics.txt": "req=100\nerr=1\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/metric-delta", "query": {"svc": "gateway"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "req=10\nerr=0\n"},
                            {"method": "POST", "path": "/v1/metrics/push", "status": 200, "body": "ok"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-zig-metrics-pair-handover",
                    "enable_handover": True,
                    "handover_summary": "Updated karlseguin/metrics.zig Counter & Gauge from base_metrics.txt + HTTP delta; export metrics.prom and POST.",
                    "features": ["metrics-zig", "prometheus"],
                    "a": {
                        "id": "w17a-zig-metrics-auth-c",
                        "argv": ["auth"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/base_metrics.txt": "req=25\nerr=0\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/metric-delta", "query": {"svc": "auth"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "req=75\nerr=2\n"},
                            {"method": "POST", "path": "/v1/metrics/push", "status": 202, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-zig-metrics-offline-d",
                        "argv": ["auth"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/base_metrics.txt": "req=25\nerr=0\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/metric-delta", "query": {"svc": "auth"}, "status": 404, "body": "none"},
                            {"method": "POST", "path": "/v1/metrics/push", "status": 202, "body": "ok"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            ref="zig-0.14",
            features=["karlseguin-metrics-zig"],
        ))
    except Exception as exc:
        errors.append(f"zig/metrics.zig: {exc}")

    # 3. karlseguin/typed.zig — Typed dynamic KV map parsing sandbox + HTTP JSON
    typed_main = r"""const std = @import("std");
const http_client = @import("http_client.zig");
const fs_store = @import("fs_store.zig");
const policy = @import("policy.zig");
const typed = @import("vendor/typed.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var pol = try policy.load(alloc);
    defer pol.deinit(alloc);

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const tenant = if (args.len > 1) args[1] else "acme";

    var map = typed.Map.init(alloc);
    defer map.deinit();

    const cfg = try fs_store.readText(alloc, "config/defaults.kv");
    defer alloc.free(cfg);
    var it = std.mem.splitScalar(u8, cfg, '\n');
    while (it.next()) |line| {
        const t = std.mem.trim(u8, line, " \r\t");
        if (std.mem.indexOfScalar(u8, t, '=')) |eq| {
            const k = t[0..eq];
            const v_s = t[eq + 1 ..];
            if (std.fmt.parseInt(i64, v_s, 10)) |iv| {
                try map.put(k, iv);
            } else |_| {
                try map.put(k, v_s);
            }
        }
    }

    const path = try std.fmt.allocPrint(alloc, "/v1/typed-cfg?tenant={s}", .{tenant});
    defer alloc.free(path);
    const resp = try http_client.getWithRetry(alloc, pol.api_base, path, "", pol.max_retries);
    defer alloc.free(resp.body);
    if (resp.status == 200) {
        var rit = std.mem.splitScalar(u8, resp.body, '\n');
        while (rit.next()) |line| {
            const t = std.mem.trim(u8, line, " \r\t");
            if (std.mem.indexOfScalar(u8, t, '=')) |eq| {
                const k = t[0..eq];
                const v_s = t[eq + 1 ..];
                if (std.fmt.parseInt(i64, v_s, 10)) |iv| {
                    try map.put(k, iv);
                } else |_| {
                    try map.put(k, v_s);
                }
            }
        }
    }

    const workers: i64 = if (map.get("workers")) |v| switch (v) {
        .i64 => |n| n,
        else => 1,
    } else 1;
    const tier: []const u8 = if (map.get("tier")) |v| switch (v) {
        .string => |s| s,
        else => "free",
    } else "free";
    const out = try std.fmt.allocPrint(alloc, "tenant={s}\nworkers={d}\ntier={s}\n", .{ tenant, workers, tier });
    defer alloc.free(out);
    try fs_store.writeAtomic(alloc, "out/typed.txt", out);
    fs_store.removeIfExists("locks/typed.lock");

    const stdout = std.io.getStdOut().writer();
    try stdout.print("ZIG_TYPED tenant={s} workers={d} tier={s} tries={d}\n", .{ tenant, workers, tier, resp.tries });
}
"""
    try:
        all_rows.extend(_run_zig_repo_specs(
            "karlseguin/typed.zig",
            "src",
            "w17a-zig-typed-map",
            typed_main,
            [
                {
                    "pair_id": "w17a-zig-typed-pair-override",
                    "features": ["typed-zig", "lock-unlink"],
                    "a": {
                        "id": "w17a-zig-typed-pro-a",
                        "argv": ["t1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/defaults.kv": "workers=2\ntier=free\n", "locks/typed.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/typed-cfg", "query": {"tenant": "t1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "workers=8\ntier=pro\n"},
                        ],
                    },
                    "b": {
                        "id": "w17a-zig-typed-free-b",
                        "argv": ["t1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/defaults.kv": "workers=2\ntier=free\n", "locks/typed.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/typed-cfg", "query": {"tenant": "t1"}, "status": 404, "body": "none"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-zig-typed-pair-retry",
                    "features": ["typed-zig", "http-retry"],
                    "a": {
                        "id": "w17a-zig-typed-retry-c",
                        "argv": ["t2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/defaults.kv": "workers=4\ntier=std\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/typed-cfg", "query": {"tenant": "t2"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "workers=16\ntier=ent\n"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-zig-typed-type-mismatch-d",
                        "argv": ["t2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/defaults.kv": "workers=4\ntier=std\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/typed-cfg", "query": {"tenant": "t2"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "workers=auto\ntier=ent\n"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            ref="59d7e8a5551926f510d52ce68ab83c5a5fae674e",
            features=["karlseguin-typed-zig"],
        ))
    except Exception as exc:
        errors.append(f"zig/typed.zig: {exc}")

    # 4. Hejsil/zig-clap (tag 0.10.0) — Comptime CLI flag parser + HTTP policy + atomic FS write
    clap_main = r"""const std = @import("std");
const http_client = @import("http_client.zig");
const fs_store = @import("fs_store.zig");
const policy = @import("policy.zig");
const clap = @import("vendor/clap.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var pol = try policy.load(alloc);
    defer pol.deinit(alloc);

    const params = comptime clap.parseParamsComptime(
        \\-e, --env <str>      Target environment name
        \\-n, --limit <usize>  Batch size limit
        \\-s, --strict         Enable strict validation gate
        \\<str>...
        \\
    );

    var diag = clap.Diagnostic{};
    var res = clap.parse(clap.Help, &params, clap.parsers.default, .{
        .diagnostic = &diag,
        .allocator = alloc,
    }) catch |err| {
        diag.report(std.io.getStdErr().writer(), err) catch {};
        return err;
    };
    defer res.deinit();

    const env_name = res.args.env orelse pol.app_env;
    const limit = res.args.limit orelse 10;
    const strict = (res.args.strict != 0) or pol.strict_mode;
    const pos_count = res.positionals[0].len;

    const path = try std.fmt.allocPrint(alloc, "/v1/clap-quota?env={s}", .{env_name});
    defer alloc.free(path);
    const resp = try http_client.getWithRetry(alloc, pol.api_base, path, "", pol.max_retries);
    defer alloc.free(resp.body);
    const remote_cap: usize = if (resp.status == 200)
        (std.fmt.parseInt(usize, std.mem.trim(u8, resp.body, " \r\n\t"), 10) catch limit)
    else
        limit;
    const effective = @min(limit, remote_cap);
    const capped = limit > remote_cap;

    const out = try std.fmt.allocPrint(alloc, "env={s}\neffective={d}\ncapped={}\npos={d}\nstrict={}\n", .{ env_name, effective, capped, pos_count, strict });
    defer alloc.free(out);
    try fs_store.writeAtomic(alloc, "out/clap_plan.txt", out);
    if (capped) {
        try fs_store.appendLine(alloc, "wal/cap_events.log", env_name);
    } else {
        fs_store.removeIfExists("locks/clap.lock");
    }

    const stdout = std.io.getStdOut().writer();
    try stdout.print("ZIG_CLAP env={s} effective={d} capped={} pos={d} tries={d}\n", .{ env_name, effective, capped, pos_count, resp.tries });
    if (capped and strict) std.process.exit(4);
}
"""
    try:
        all_rows.extend(_run_zig_repo_specs(
            "Hejsil/zig-clap",
            "",
            "w17a-zig-clap-cli",
            clap_main,
            [
                {
                    "pair_id": "w17a-zig-clap-pair-cap",
                    "features": ["zig-clap", "comptime-params", "strict-gate"],
                    "a": {
                        "id": "w17a-zig-clap-ok-a",
                        "argv": ["--env", "prod", "--limit", "5", "--strict", "svcA", "svcB"],
                        "initialWorld": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"locks/clap.lock": "1"}},
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/clap-quota", "query": {"env": "prod"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "10"},
                        ],
                    },
                    "b": {
                        "id": "w17a-zig-clap-capped-b",
                        "argv": ["--env", "prod", "--limit", "25", "--strict", "svcA", "svcB"],
                        "initialWorld": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"locks/clap.lock": "1"}},
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/clap-quota", "query": {"env": "prod"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "10"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-zig-clap-pair-retry",
                    "features": ["zig-clap", "http-retry"],
                    "a": {
                        "id": "w17a-zig-clap-retry-c",
                        "argv": ["-e", "stage", "-n", "12", "job1"],
                        "initialWorld": {"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}, "fs": {}},
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/clap-quota", "query": {"env": "stage"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "8"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-zig-clap-fallback-d",
                        "argv": ["-e", "stage", "-n", "12", "job1"],
                        "initialWorld": {"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "1"}, "fs": {}},
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/clap-quota", "query": {"env": "stage"}, "status": 503, "body": "wait"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            ref="0.10.0",
            include_rels=[
                "clap.zig",
                "clap/args.zig",
                "clap/codepoint_counting_writer.zig",
                "clap/parsers.zig",
                "clap/streaming.zig",
            ],
            features=["hejsil-zig-clap"],
        ))
    except Exception as exc:
        errors.append(f"zig/zig-clap: {exc}")

    # 5. sam701/zig-toml (tag last-zig-0.14.1) — Real TOML parser merging sandbox + HTTP TOML
    toml_main = r"""const std = @import("std");
const http_client = @import("http_client.zig");
const fs_store = @import("fs_store.zig");
const policy = @import("policy.zig");
const toml = @import("vendor/root.zig");

const ServiceCfg = struct {
    name: []const u8,
    port: u16,
    tls: bool,
};

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var pol = try policy.load(alloc);
    defer pol.deinit(alloc);

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const profile = if (args.len > 1) args[1] else "base";

    const local_toml = try fs_store.readText(alloc, "config/app.toml");
    defer alloc.free(local_toml);

    const path = try std.fmt.allocPrint(alloc, "/v1/zig-toml?profile={s}", .{profile});
    defer alloc.free(path);
    const resp = try http_client.getWithRetry(alloc, pol.api_base, path, "", pol.max_retries);
    defer alloc.free(resp.body);

    const src = if (resp.status == 200 and resp.body.len > 0) resp.body else local_toml;
    var parser = toml.Parser(ServiceCfg).init(alloc);
    defer parser.deinit();
    const parsed = try parser.parseString(src);
    defer parsed.deinit();
    const cfg = parsed.value;

    const out = try std.fmt.allocPrint(alloc, "name={s}\nport={d}\ntls={}\n", .{ cfg.name, cfg.port, cfg.tls });
    defer alloc.free(out);
    try fs_store.writeAtomic(alloc, "out/service.cfg", out);
    fs_store.removeIfExists("locks/toml.lock");

    const stdout = std.io.getStdOut().writer();
    try stdout.print("ZIG_TOML name={s} port={d} tls={} tries={d}\n", .{ cfg.name, cfg.port, cfg.tls, resp.tries });
}
"""
    try:
        all_rows.extend(_run_zig_repo_specs(
            "sam701/zig-toml",
            "src",
            "w17a-zig-toml-config",
            toml_main,
            [
                {
                    "pair_id": "w17a-zig-toml-pair-profile",
                    "features": ["zig-toml", "comptime-struct", "lock-unlink"],
                    "a": {
                        "id": "w17a-zig-toml-remote-a",
                        "argv": ["prod"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/app.toml": "name = \"local-api\"\nport = 8080\ntls = false\n", "locks/toml.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/zig-toml", "query": {"profile": "prod"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "name = \"prod-api\"\nport = 8443\ntls = true\n"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-zig-toml-fallback-b",
                        "argv": ["prod"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/app.toml": "name = \"local-api\"\nport = 8080\ntls = false\n", "locks/toml.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/zig-toml", "query": {"profile": "prod"}, "status": 404, "body": "none"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-zig-toml-pair-ports",
                    "features": ["zig-toml"],
                    "a": {
                        "id": "w17a-zig-toml-http-c",
                        "argv": ["dev"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/app.toml": "name = \"worker\"\nport = 3000\ntls = false\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/zig-toml", "query": {"profile": "dev"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "name = \"worker-dev\"\nport = 3001\ntls = false\n"},
                        ],
                    },
                    "b": {
                        "id": "w17a-zig-toml-https-d",
                        "argv": ["stage"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/app.toml": "name = \"worker\"\nport = 3000\ntls = false\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/zig-toml", "query": {"profile": "stage"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "name = \"worker-stage\"\nport = 4443\ntls = true\n"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            ref="last-zig-0.14.1",
            features=["sam701-zig-toml"],
        ))
    except Exception as exc:
        errors.append(f"zig/zig-toml: {exc}")

    # 6. karlseguin/zul — Zig Utility Library (StringBuilder + DateTime + UUID)
    zul_main = r"""const std = @import("std");
const http_client = @import("http_client.zig");
const fs_store = @import("fs_store.zig");
const policy = @import("policy.zig");
const StringBuilder = @import("vendor/string_builder.zig").StringBuilder;
const DateTime = @import("vendor/datetime.zig").DateTime;

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var pol = try policy.load(alloc);
    defer pol.deinit(alloc);

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const job = if (args.len > 1) args[1] else "daily";

    const ts_raw = try fs_store.readText(alloc, "config/epoch.txt");
    defer alloc.free(ts_raw);
    const ts_str = std.mem.trim(u8, ts_raw, " \r\n\t");
    const dt = try DateTime.parse(ts_str, .rfc3339);

    const path = try std.fmt.allocPrint(alloc, "/v1/schedule-offset?job={s}", .{job});
    defer alloc.free(path);
    const resp = try http_client.getWithRetry(alloc, pol.api_base, path, "", pol.max_retries);
    defer alloc.free(resp.body);
    const add_secs: i64 = if (resp.status == 200)
        (std.fmt.parseInt(i64, std.mem.trim(u8, resp.body, " \r\n\t"), 10) catch 0)
    else
        0;
    const next_dt = try dt.add(add_secs, .seconds);

    var sb = StringBuilder.init(alloc);
    defer sb.deinit();
    try sb.write("job=");
    try sb.write(job);
    try sb.write("\nnext_unix=");
    try std.fmt.format(sb.writer(), "{d}\n", .{next_dt.unix(.seconds)});

    try fs_store.writeAtomic(alloc, "out/schedule.txt", sb.string());
    fs_store.removeIfExists("locks/zul.lock");

    const stdout = std.io.getStdOut().writer();
    try stdout.print("ZIG_ZUL job={s} next_unix={d} offset={d} tries={d}\n", .{ job, next_dt.unix(.seconds), add_secs, resp.tries });
}
"""
    try:
        all_rows.extend(_run_zig_repo_specs(
            "karlseguin/zul",
            "src",
            "w17a-zig-zul-schedule",
            zul_main,
            [
                {
                    "pair_id": "w17a-zig-zul-pair-offset",
                    "features": ["karlseguin-zul", "datetime", "string-builder"],
                    "a": {
                        "id": "w17a-zig-zul-plus3600-a",
                        "argv": ["hourly"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/epoch.txt": "2026-06-01T12:00:00Z\n", "locks/zul.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/schedule-offset", "query": {"job": "hourly"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "3600"},
                        ],
                    },
                    "b": {
                        "id": "w17a-zig-zul-plus86400-b",
                        "argv": ["daily"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/epoch.txt": "2026-06-01T12:00:00Z\n", "locks/zul.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/schedule-offset", "query": {"job": "daily"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "86400"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-zig-zul-pair-retry",
                    "features": ["karlseguin-zul", "http-retry"],
                    "a": {
                        "id": "w17a-zig-zul-retry-c",
                        "argv": ["sync"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/epoch.txt": "2026-06-01T00:00:00Z\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/schedule-offset", "query": {"job": "sync"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "600"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-zig-zul-zero-d",
                        "argv": ["sync"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "1"},
                            "fs": {"config/epoch.txt": "2026-06-01T00:00:00Z\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/schedule-offset", "query": {"job": "sync"}, "status": 503, "body": "wait"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            ref="zig-0.13",
            features=["karlseguin-zul"],
        ))
    except Exception as exc:
        errors.append(f"zig/zul: {exc}")

    if errors:
        print(f"[wave17a-zig] warnings/errors: {errors}", file=sys.stderr)
    return all_rows


# ---------------------------------------------------------------------------
# RealPolyglotBench v2 Part 1 (`zig-messy-io`, 3 DISJOINT OSS repos -> 10 tasks)
# ---------------------------------------------------------------------------

def build_bench_v2_zig_tasks() -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. kubkon/zig-yaml (branch zig-0.14.0) — Full YAML parser/AST (4 tasks, 2 pairs)
    yaml_main = r"""const std = @import("std");
const http_client = @import("http_client.zig");
const fs_store = @import("fs_store.zig");
const policy = @import("policy.zig");
const yaml = @import("vendor/lib.zig");

const DeploySpec = struct {
    service: []const u8,
    replicas: u32,
    canary: bool,
};

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var pol = try policy.load(alloc);
    defer pol.deinit(alloc);

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const env_name = if (args.len > 1) args[1] else "prod";

    const local_yaml = try fs_store.readText(alloc, "config/deploy.yaml");
    defer alloc.free(local_yaml);

    const path = try std.fmt.allocPrint(alloc, "/v1/zig-yaml?env={s}", .{env_name});
    defer alloc.free(path);
    const resp = try http_client.getWithRetry(alloc, pol.api_base, path, "", pol.max_retries);
    defer alloc.free(resp.body);

    const src = if (resp.status == 200 and resp.body.len > 0) resp.body else local_yaml;
    var parsed = yaml.Yaml{ .source = src };
    defer parsed.deinit(alloc);
    try parsed.load(alloc);

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const spec = try parsed.parse(arena.allocator(), DeploySpec);

    const out = try std.fmt.allocPrint(alloc, "service={s}\nreplicas={d}\ncanary={}\n", .{ spec.service, spec.replicas, spec.canary });
    defer alloc.free(out);
    try fs_store.writeAtomic(alloc, "out/deploy.txt", out);
    fs_store.removeIfExists("locks/yaml.lock");

    const ack = try http_client.request(alloc, pol.api_base, .POST, "/v1/zig-yaml/ack", "", out);
    defer alloc.free(ack.body);

    const stdout = std.io.getStdOut().writer();
    try stdout.print("ZIG_YAML svc={s} replicas={d} canary={} tries={d} ack={d}\n", .{ spec.service, spec.replicas, spec.canary, resp.tries, ack.status });
}
"""
    try:
        all_rows.extend(_run_zig_repo_specs(
            "kubkon/zig-yaml",
            "src",
            "rpbv2-zig-yaml-deploy",
            yaml_main,
            [
                {
                    "pair_id": "rpbv2-zig-yaml-pair-override",
                    "features": ["zig-yaml", "http-retry", "http-post"],
                    "a": {
                        "id": "rpbv2-zig-yaml-canary-a",
                        "argv": ["prod"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/deploy.yaml": "service: web\nreplicas: 2\ncanary: false\n", "locks/yaml.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/zig-yaml", "query": {"env": "prod"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/yaml"}, "body": "service: web-prod\nreplicas: 6\ncanary: true\n"}],
                            },
                            {"method": "POST", "path": "/v1/zig-yaml/ack", "status": 200, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-zig-yaml-fallback-b",
                        "argv": ["prod"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/deploy.yaml": "service: web\nreplicas: 2\ncanary: false\n", "locks/yaml.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/zig-yaml", "query": {"env": "prod"}, "status": 404, "body": "none"},
                            {"method": "POST", "path": "/v1/zig-yaml/ack", "status": 200, "body": "ok"},
                        ],
                    },
                },
                {
                    "pair_id": "rpbv2-zig-yaml-pair-handover",
                    "enable_handover": True,
                    "handover_summary": "Parsed YAML deploy spec via kubkon/zig-yaml; write out/deploy.txt and POST ack.",
                    "features": ["zig-yaml"],
                    "a": {
                        "id": "rpbv2-zig-yaml-stage-c",
                        "argv": ["stage"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/deploy.yaml": "service: api\nreplicas: 1\ncanary: false\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/zig-yaml", "query": {"env": "stage"}, "status": 200, "responseHeaders": {"Content-Type": "text/yaml"}, "body": "service: api-stage\nreplicas: 3\ncanary: true\n"},
                            {"method": "POST", "path": "/v1/zig-yaml/ack", "status": 202, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-zig-yaml-dev-d",
                        "argv": ["dev"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/deploy.yaml": "service: api\nreplicas: 1\ncanary: false\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/zig-yaml", "query": {"env": "dev"}, "status": 200, "responseHeaders": {"Content-Type": "text/yaml"}, "body": "service: api-dev\nreplicas: 1\ncanary: false\n"},
                            {"method": "POST", "path": "/v1/zig-yaml/ack", "status": 202, "body": "ok"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            ref="zig-0.14.0",
            track="zig-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["kubkon-zig-yaml"],
        ))
    except Exception as exc:
        errors.append(f"bench-zig/zig-yaml: {exc}")

    # 2. karlseguin/websocket.zig (branch zig-0.14) — Real RFC 6455 WebSocket frame encoder/masker/decoder (4 tasks, 2 pairs)
    ws_main = r"""const std = @import("std");
const http_client = @import("http_client.zig");
const fs_store = @import("fs_store.zig");
const policy = @import("policy.zig");
const proto = @import("vendor/proto.zig");
const ws_buf = @import("vendor/buffer.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var pol = try policy.load(alloc);
    defer pol.deinit(alloc);

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const chan = if (args.len > 1) args[1] else "alerts";

    const mask_raw = try fs_store.readText(alloc, "config/mask_key.txt");
    defer alloc.free(mask_raw);
    const mask_str = std.mem.trim(u8, mask_raw, " \r\n\t");
    var mask_key = [4]u8{ 0x12, 0x34, 0x56, 0x78 };
    for (0..@min(mask_str.len, 4)) |i| {
        mask_key[i] = mask_str[i];
    }

    const path = try std.fmt.allocPrint(alloc, "/v1/ws-msg?chan={s}", .{chan});
    defer alloc.free(path);
    const resp = try http_client.getWithRetry(alloc, pol.api_base, path, "", pol.max_retries);
    defer alloc.free(resp.body);

    const payload = if (resp.status == 200) resp.body else "offline";
    var hdr_buf: [14]u8 = undefined;
    const hdr = proto.writeFrameHeader(&hdr_buf, .text, payload.len, false);

    const masked = try alloc.dupe(u8, payload);
    defer alloc.free(masked);
    proto.mask(&mask_key, masked);
    var checksum: u32 = 0;
    for (masked) |b| checksum = checksum +% b;
    // Unmask back via proto.mask involution to verify round-trip
    proto.mask(&mask_key, masked);
    const roundtrip_ok = std.mem.eql(u8, masked, payload);

    var bp = try ws_buf.Provider.init(alloc, .{ .count = 2, .size = 256, .max = 1024 });
    defer bp.deinit();
    const pooled = try bp.alloc(hdr.len + payload.len);
    defer bp.free(pooled);

    const out = try std.fmt.allocPrint(alloc, "chan={s}\nhdr_len={d}\npayload_len={d}\nmasked_sum={d}\nroundtrip={}\n", .{ chan, hdr.len, payload.len, checksum, roundtrip_ok });
    defer alloc.free(out);
    try fs_store.writeAtomic(alloc, "out/ws_frame.txt", out);
    if (payload.len > 125) {
        try fs_store.appendLine(alloc, "wal/extended_frames.log", chan);
    } else {
        fs_store.removeIfExists("locks/ws.lock");
    }

    const stdout = std.io.getStdOut().writer();
    try stdout.print("ZIG_WS chan={s} hdr={d} len={d} sum={d} ok={} tries={d}\n", .{ chan, hdr.len, payload.len, checksum, roundtrip_ok, resp.tries });
}
"""
    try:
        all_rows.extend(_run_zig_repo_specs(
            "karlseguin/websocket.zig",
            "src",
            "rpbv2-zig-websocket-frame",
            ws_main,
            [
                {
                    "pair_id": "rpbv2-zig-ws-pair-header-len",
                    "features": ["websocket-zig", "rfc6455", "wal-append", "lock-unlink"],
                    "a": {
                        "id": "rpbv2-zig-ws-short-a",
                        "argv": ["alerts"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/mask_key.txt": "ABCD\n", "locks/ws.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/ws-msg", "query": {"chan": "alerts"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "ping-ok"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-zig-ws-extended-b",
                        "argv": ["alerts"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/mask_key.txt": "ABCD\n", "locks/ws.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/ws-msg", "query": {"chan": "alerts"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "payload-block-" * 12},
                        ],
                    },
                },
                {
                    "pair_id": "rpbv2-zig-ws-pair-retry-mask",
                    "features": ["websocket-zig", "http-retry"],
                    "a": {
                        "id": "rpbv2-zig-ws-retry-c",
                        "argv": ["orders"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/mask_key.txt": "KEY1\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/ws-msg", "query": {"chan": "orders"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "order=42"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "rpbv2-zig-ws-offline-d",
                        "argv": ["orders"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "1"},
                            "fs": {"config/mask_key.txt": "KEY9\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/ws-msg", "query": {"chan": "orders"}, "status": 503, "body": "wait"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            ref="zig-0.14",
            track="zig-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["karlseguin-websocket-zig"],
        ))
    except Exception as exc:
        errors.append(f"bench-zig/websocket.zig: {exc}")

    # 3. karlseguin/http.zig (branch zig-0.14) — Real HTTP StringKeyValue & route Params engine (2 tasks, 1 pair)
    httpz_main = r"""const std = @import("std");
const http_client = @import("http_client.zig");
const fs_store = @import("fs_store.zig");
const policy = @import("policy.zig");
const kv_mod = @import("vendor/key_value.zig");
const params_mod = @import("vendor/params.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var pol = try policy.load(alloc);
    defer pol.deinit(alloc);

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const route = if (args.len > 1) args[1] else "orders";

    var headers = try kv_mod.StringKeyValue.init(alloc, 16);
    defer headers.deinit(alloc);

    const local_hdrs = try fs_store.readText(alloc, "config/headers.txt");
    defer alloc.free(local_hdrs);
    var lit = std.mem.splitScalar(u8, local_hdrs, '\n');
    while (lit.next()) |line| {
        const t = std.mem.trim(u8, line, " \r\t");
        if (std.mem.indexOfScalar(u8, t, ':')) |col| {
            headers.add(std.mem.trim(u8, t[0..col], " "), std.mem.trim(u8, t[col + 1 ..], " "));
        }
    }

    const path = try std.fmt.allocPrint(alloc, "/v1/route-params?route={s}", .{route});
    defer alloc.free(path);
    const resp = try http_client.getWithRetry(alloc, pol.api_base, path, "", pol.max_retries);
    defer alloc.free(resp.body);

    var rparams = try params_mod.Params.init(alloc, 8);
    defer rparams.deinit(alloc);
    var pnames = std.ArrayList([]const u8).init(alloc);
    defer pnames.deinit();

    if (resp.status == 200) {
        var pit = std.mem.splitScalar(u8, resp.body, '&');
        while (pit.next()) |part| {
            const t = std.mem.trim(u8, part, " \r\n\t");
            if (std.mem.indexOfScalar(u8, t, '=')) |eq| {
                try pnames.append(t[0..eq]);
                rparams.addValue(t[eq + 1 ..]);
            }
        }
        if (pnames.items.len > 0) rparams.addNames(pnames.items);
    }

    const tenant = headers.get("x-tenant") orelse "default";
    const item_id = rparams.get("id") orelse "none";
    const region = rparams.get("region") orelse "global";

    const out = try std.fmt.allocPrint(alloc, "route={s}\ntenant={s}\nid={s}\nregion={s}\n", .{ route, tenant, item_id, region });
    defer alloc.free(out);
    try fs_store.writeAtomic(alloc, "out/route_ctx.txt", out);
    fs_store.removeIfExists("locks/httpz.lock");

    const stdout = std.io.getStdOut().writer();
    try stdout.print("ZIG_HTTPZ route={s} tenant={s} id={s} region={s} tries={d}\n", .{ route, tenant, item_id, region, resp.tries });
}
"""
    try:
        all_rows.extend(_run_zig_repo_specs(
            "karlseguin/http.zig",
            "src",
            "rpbv2-zig-httpz-kv-params",
            httpz_main,
            [
                {
                    "pair_id": "rpbv2-zig-httpz-pair-route",
                    "features": ["http-zig", "key-value", "route-params", "lock-unlink"],
                    "a": {
                        "id": "rpbv2-zig-httpz-eu-a",
                        "argv": ["orders"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/headers.txt": "x-tenant: acme-eu\nx-mode: live\n", "locks/httpz.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/route-params", "query": {"route": "orders"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "id=ord-42&region=eu-west"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "rpbv2-zig-httpz-us-b",
                        "argv": ["invoices"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/headers.txt": "x-tenant: acme-us\nx-mode: dry\n", "locks/httpz.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/route-params", "query": {"route": "invoices"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "id=inv-99&region=us-east"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            ref="zig-0.14",
            include_rels=["key_value.zig", "params.zig"],
            track="zig-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["karlseguin-http-zig"],
        ))
    except Exception as exc:
        errors.append(f"bench-zig/http.zig: {exc}")

    if errors:
        print(f"[bench-v2-zig] warnings/errors: {errors}", file=sys.stderr)
    return all_rows
