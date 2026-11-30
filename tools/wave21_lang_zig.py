#!/usr/bin/env python3
"""Wave 21 — Real-OSS Zig 0.14.0 Targeted Bottleneck Builder (`strace -f` + `_RecordingHttpProxy`).

2 brand-new disjoint GitHub OSS Zig 0.14.0 repos x 4 tasks = 8 verified tasks (4 divergent pairs, 4 handovers)
targeting binary framing, bitwise XOR checksums, HTTP 503->200 retries, lockfiles, and clean `\n` FS writes
(uses `std.process.Child` + `curl` so `-O ReleaseSafe` compiles in ~2s without TLS bloat):
  1. berdon/zig-json         (Buffer byte/stream reader + XOR frame)  [4 tasks, 2 pairs, handover on pair 1]
  2. matthewtolman/zig_csv   (Zero-alloc CSV slice parser)            [4 tasks, 2 pairs, handover on pair 1]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
_TRAINING_DIR = str(_REPO_ROOT / "training")
for _p in (_TOOLS_DIR, _TRAINING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wave19_lang_zig import ZIG_FS  # noqa: E402
from wave21_oss_lib import (  # noqa: E402
    DEFAULT_SHARDS_DIR,
    WAVE21_NAME,
    clone_oss_repo,
    export_real_io_pair,
    read_oss_files,
    write_shard,
)

TRACK = "zig-messy-io"

ZIG_CURL_HTTP = r'''const std = @import("std");

pub const HttpResp = struct {
    status: u16,
    body: []u8,
    tries: usize,
};

pub fn request(
    alloc: std.mem.Allocator,
    base_url: []const u8,
    method: []const u8,
    path: []const u8,
    payload: ?[]const u8,
) !HttpResp {
    const url = try std.fmt.allocPrint(alloc, "{s}{s}", .{ base_url, path });
    defer alloc.free(url);

    var argv = std.ArrayList([]const u8).init(alloc);
    defer argv.deinit();
    try argv.appendSlice(&.{ "curl", "-sS", "-X", method });
    if (payload) |p| {
        try argv.appendSlice(&.{ "-H", "Content-Type: text/plain", "--data-raw", p });
    }
    try argv.appendSlice(&.{ "-w", "\n%{http_code}", url });

    const res = try std.process.Child.run(.{
        .allocator = alloc,
        .argv = argv.items,
    });
    defer alloc.free(res.stderr);
    defer alloc.free(res.stdout);

    const out = res.stdout;
    const nl = std.mem.lastIndexOfScalar(u8, out, '\n') orelse out.len;
    const body_slice = out[0..nl];
    const code_slice = if (nl < out.len) std.mem.trim(u8, out[nl + 1 ..], " \r\n\t") else "0";
    const status = std.fmt.parseInt(u16, code_slice, 10) catch 0;

    return HttpResp{
        .status = status,
        .body = try alloc.dupe(u8, body_slice),
        .tries = 1,
    };
}

pub fn getWithRetry(
    alloc: std.mem.Allocator,
    base_url: []const u8,
    path: []const u8,
    max_attempts: usize,
) !HttpResp {
    const cap = @max(@as(usize, 1), max_attempts);
    var tries: usize = 0;
    while (tries < cap) {
        tries += 1;
        const r = try request(alloc, base_url, "GET", path, null);
        if ((r.status != 503 and r.status != 429) or tries >= cap) {
            return HttpResp{ .status = r.status, .body = r.body, .tries = tries };
        }
        alloc.free(r.body);
    }
    unreachable;
}
'''


def _mk_zig_task(
    *,
    tid: str,
    family: str,
    files: dict[str, str],
    argv: list[str],
    initial_world: dict[str, Any],
    http_fixtures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    t: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": "zig",
        "executionKind": "cli",
        "worldMode": "stateful",
        "realIo": True,
        "batchCommutativeReads": True,
        "files": files,
        "entryFile": "src/main.zig",
        "argv": argv,
        "stdin": "",
        "initialWorld": initial_world,
    }
    if http_fixtures:
        t["httpFixtures"] = http_fixtures
    return t


MAIN_BUFFER = r'''const std = @import("std");
const http = @import("http_client.zig");
const fs = @import("fs_store.zig");
const bufmod = @import("vendor/buffer.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const stream_id = if (args.len > 1) args[1] else "s1";

    var env = try std.process.getEnvMap(alloc);
    defer env.deinit();
    const base_url = env.get("API_BASE_URL") orelse "http://api.local";

    const key_raw = try fs.readText(alloc, "config/xor.key");
    defer alloc.free(key_raw);
    const xkey = std.mem.trim(u8, key_raw, " \r\n\t");

    const path = try std.fmt.allocPrint(alloc, "/v1/frame-data?id={s}", .{stream_id});
    defer alloc.free(path);
    const resp = try http.getWithRetry(alloc, base_url, path, 3);
    defer alloc.free(resp.body);
    const trimmed = std.mem.trim(u8, resp.body, " \r\n\t");

    var b = bufmod.Buffer{ .buffer = .{ .jsonString = trimmed } };
    const end_pos = try b.getEndPos();
    var xor_sum: usize = 0;
    var count: usize = 0;
    while ((try b.getPos()) < end_pos) {
        const ch = try b.readByte();
        xor_sum += (ch ^ xkey[count % xkey.len]);
        count += 1;
    }

    const out_txt = try std.fmt.allocPrint(
        alloc,
        "stream={s}\nbytes={d}\nxor_sum={d}\n",
        .{ stream_id, count, xor_sum },
    );
    defer alloc.free(out_txt);
    try fs.writeText("out/frame_sum.txt", out_txt);

    const post_body = try std.fmt.allocPrint(alloc, "id={s}&bytes={d}&sum={d}", .{ stream_id, count, xor_sum });
    defer alloc.free(post_body);
    const ack = try http.request(alloc, base_url, "POST", "/v1/frame-ack", post_body);
    defer alloc.free(ack.body);
    fs.removeIfExists("locks/frame.lock");

    const stdout = std.io.getStdOut().writer();
    try stdout.print("ZIG_BUF id={s} bytes={d} sum={d} tries={d} ack={s}\n", .{ stream_id, count, xor_sum, resp.tries, std.mem.trim(u8, ack.body, " \r\n\t") });
}
'''

MAIN_ZCSV = r'''const std = @import("std");
const http = @import("http_client.zig");
const fs = @import("fs_store.zig");
const slice_csv = @import("vendor/zero_allocs/slice.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var env = try std.process.getEnvMap(alloc);
    defer env.deinit();
    const base_url = env.get("API_BASE_URL") orelse "http://api.local";

    const local_csv = try fs.readText(alloc, "config/metrics.csv");
    defer alloc.free(local_csv);

    const resp = try http.getWithRetry(alloc, base_url, "/v1/csv-extra", 2);
    defer alloc.free(resp.body);

    var combined = std.ArrayList(u8).init(alloc);
    defer combined.deinit();
    try combined.appendSlice(local_csv);
    if (local_csv.len > 0 and local_csv[local_csv.len - 1] != '\n') try combined.append('\n');
    try combined.appendSlice(resp.body);

    var parser = slice_csv.init(combined.items, .{});
    var rows: usize = 0;
    var sum_val: i64 = 0;
    while (parser.next()) |row| {
        rows += 1;
        var iter = row.iter();
        _ = iter.next();
        if (iter.next()) |val_field| {
            const v = std.fmt.parseInt(i64, std.mem.trim(u8, val_field.raw(), " \r\n\t"), 10) catch 0;
            sum_val += v;
        }
    }

    const out_txt = try std.fmt.allocPrint(alloc, "rows={d}\nsum={d}\n", .{ rows, sum_val });
    defer alloc.free(out_txt);
    try fs.writeText("out/csv_totals.txt", out_txt);

    const post_body = try std.fmt.allocPrint(alloc, "rows={d}&sum={d}", .{ rows, sum_val });
    defer alloc.free(post_body);
    const ack = try http.request(alloc, base_url, "POST", "/v1/csv-ack", post_body);
    defer alloc.free(ack.body);
    fs.removeIfExists("locks/csv.lock");

    const stdout = std.io.getStdOut().writer();
    try stdout.print("ZIG_CSV rows={d} sum={d} ack={s}\n", .{ rows, sum_val, std.mem.trim(u8, ack.body, " \r\n\t") });
}
'''


REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo": "berdon/zig-json",
        "file_map": {"src/vendor/buffer.zig": "src/buffer.zig"},
        "main_src": MAIN_BUFFER,
        "pairs": [
            {
                "pair_id": "w21-zig-buf-p1",
                "family": "w21-zig-buffer",
                "id_a": "w21-zig-buf-01a",
                "id_b": "w21-zig-buf-01b",
                "argv_a": ["s1"],
                "argv_b": ["s2"],
                "handover_a": True,
                "handover_b": True,
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"config/xor.key": "A1\n", "locks/frame.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"config/xor.key": "B2\n", "locks/frame.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/frame-data", "query": {"id": "s1"}, "responses": [{"status": 503, "body": "busy"}, {"status": 200, "body": "hello"}]},
                    {"method": "POST", "path": "/v1/frame-ack", "status": 200, "body": "ack-s1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/frame-data", "query": {"id": "s2"}, "status": 200, "body": "world!"},
                    {"method": "POST", "path": "/v1/frame-ack", "status": 200, "body": "ack-s2"},
                ],
            },
            {
                "pair_id": "w21-zig-buf-p2",
                "family": "w21-zig-buffer",
                "id_a": "w21-zig-buf-02a",
                "id_b": "w21-zig-buf-02b",
                "argv_a": ["f1"],
                "argv_b": ["f2"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"config/xor.key": "K9\n", "locks/frame.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"config/xor.key": "Z0\n", "locks/frame.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/frame-data", "query": {"id": "f1"}, "status": 200, "body": "abc"},
                    {"method": "POST", "path": "/v1/frame-ack", "status": 200, "body": "ok-f1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/frame-data", "query": {"id": "f2"}, "status": 200, "body": "defg"},
                    {"method": "POST", "path": "/v1/frame-ack", "status": 200, "body": "ok-f2"},
                ],
            },
        ],
    },
    {
        "repo": "matthewtolman/zig_csv",
        "file_map": {
            "src/vendor/common.zig": "src/common.zig",
            "src/vendor/decode.zig": "src/decode.zig",
            "src/vendor/internal/decode_writer.zig": "src/internal/decode_writer.zig",
            "src/vendor/zero_allocs/slice.zig": "src/zero_allocs/slice.zig",
        },
        "main_src": MAIN_ZCSV,
        "pairs": [
            {
                "pair_id": "w21-zig-csv-p1",
                "family": "w21-zig-csv",
                "id_a": "w21-zig-csv-01a",
                "id_b": "w21-zig-csv-01b",
                "handover_a": True,
                "handover_b": True,
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"config/metrics.csv": "cpu,12\nmem,8\n", "locks/csv.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"config/metrics.csv": "cpu,20\nmem,15\n", "locks/csv.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/csv-extra", "status": 200, "body": "io,5\n"},
                    {"method": "POST", "path": "/v1/csv-ack", "status": 200, "body": "ack-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/csv-extra", "status": 200, "body": "io,10\nnet,7\n"},
                    {"method": "POST", "path": "/v1/csv-ack", "status": 200, "body": "ack-b"},
                ],
            },
            {
                "pair_id": "w21-zig-csv-p2",
                "family": "w21-zig-csv",
                "id_a": "w21-zig-csv-02a",
                "id_b": "w21-zig-csv-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"config/metrics.csv": "lat,3\n", "locks/csv.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"config/metrics.csv": "lat,9\nerr,2\n", "locks/csv.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/csv-extra", "status": 200, "body": "qps,4\n"},
                    {"method": "POST", "path": "/v1/csv-ack", "status": 200, "body": "ok-1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/csv-extra", "status": 200, "body": "qps,11\n"},
                    {"method": "POST", "path": "/v1/csv-ack", "status": 200, "body": "ok-2"},
                ],
            },
        ],
    },
]


def build_zig_shard(out_path: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for rspec in REPO_SPECS:
        repo = rspec["repo"]
        try:
            with clone_oss_repo(repo) as (rdir, oss_meta):
                vendored = read_oss_files(rdir, rspec["file_map"])
                oss_files = list(rspec["file_map"].values())
                base_files = {
                    **vendored,
                    "src/http_client.zig": ZIG_CURL_HTTP,
                    "src/fs_store.zig": ZIG_FS,
                    "src/main.zig": rspec["main_src"],
                }
                for p in rspec["pairs"]:
                    ta = _mk_zig_task(
                        tid=p["id_a"],
                        family=p["family"],
                        files=base_files,
                        argv=p.get("argv_a", []),
                        initial_world=p["world_a"],
                        http_fixtures=p.get("http_a"),
                    )
                    tb = _mk_zig_task(
                        tid=p["id_b"],
                        family=p["family"],
                        files=base_files,
                        argv=p.get("argv_b", []),
                        initial_world=p["world_b"],
                        http_fixtures=p.get("http_b"),
                    )
                    try:
                        pair_rows = export_real_io_pair(
                            ta,
                            tb,
                            oss_meta=oss_meta,
                            oss_files=oss_files,
                            pair_id=p["pair_id"],
                            track=TRACK,
                            wave=WAVE21_NAME,
                            handover_a=bool(p.get("handover_a", False)),
                            handover_b=bool(p.get("handover_b", False)),
                        )
                        rows.extend(pair_rows)
                        print(f"[w21/zig] OK {p['pair_id']} ({repo})", file=sys.stderr, flush=True)
                    except Exception as exc:
                        errors.append({"repo": repo, "pair_id": p["pair_id"], "error": str(exc)[:400]})
                        print(f"[w21/zig] FAIL {p['pair_id']}: {exc}", file=sys.stderr, flush=True)
        except Exception as exc:
            errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:400]})
            print(f"[w21/zig] REPO FAIL {repo}: {exc}", file=sys.stderr, flush=True)

    write_shard(rows, out_path)
    return {"language": "zig", "rows": len(rows), "errors": errors, "out": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "zig.jsonl")
    args = ap.parse_args()
    res = build_zig_shard(args.out)
    print(f"[w21/zig] DONE rows={res['rows']} errors={len(res['errors'])} -> {res['out']}")
    if res["errors"]:
        for e in res["errors"]:
            print("  ERR:", e)


if __name__ == "__main__":
    main()
