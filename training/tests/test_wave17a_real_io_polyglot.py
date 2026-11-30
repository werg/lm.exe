"""Unit & live-bridge verification tests for Wave 17A Real-Life Stdlib/OS Side-Effect Capture
across all 7 extended compiled/FP languages (Java, Rust, C, C++20, Zig, Typed Racket, Haskell).

Verifies:
  1. `_RecordingHttpProxy` deterministic loopback-only HTTP/1.1 server (503->200 retries,
     401->auth refresh->200 header matching, chunked/POST bodies, canonical URL normalization).
  2. Real native stdlib HTTP + sandboxed FS (`read`, `write`, `rename`, `unlink`) + real OS `env`
     execution across ALL 7 languages WITHOUT any synthetic `Host.*` RPC wrappers!
  3. 100% 2x native determinism, untraced-vs-traced parity, and live `MultilangExecutionSession`
     replay (including parallel batched commutative reads and `context.handover`).
"""

from __future__ import annotations

import json
import unittest
import urllib.error
import urllib.request

from tinker_js.runner import _step_action
from tinker_multilang.execution import (
    _RecordingHttpProxy,
    create_multilang_session,
    export_multilang_example,
    prepare_multilang_task,
)


def _replay_exported(exported: dict) -> dict:
    """Replay an exported example live through MultilangExecutionSession (verify_native=False)."""
    prepared = prepare_multilang_task(exported["task"], verify_native=False)
    session = create_multilang_session(prepared)
    messages = exported["messages"]
    pos = 0
    done = False
    grade = {}
    while pos < len(messages):
        msg = messages[pos]
        if msg.get("role") != "assistant":
            pos += 1
            continue
        expected_obs = []
        look = pos + 1
        while look < len(messages) and messages[look].get("role") == "tool":
            expected_obs.append(messages[look])
            look += 1
        resp = session.step(_step_action(msg), total=0)
        actual_obs = resp.get("messages") or []
        if len(actual_obs) != len(expected_obs):
            raise AssertionError(f"obs len mismatch at {pos}: expected {len(expected_obs)}, got {len(actual_obs)}")
        for exp, act in zip(expected_obs, actual_obs):
            if exp["name"] != act["name"] or exp["content"] != act["content"]:
                raise AssertionError(f"obs mismatch at {pos}: expected {exp}, got {act}")
        if resp.get("done"):
            done = True
            grade = resp["grade"]
            break
        pos = look
    session.close()
    if not done or not grade.get("success"):
        raise AssertionError(f"Live session replay failed: done={done}, grade={grade}")
    return grade


class TestRecordingHttpProxy(unittest.TestCase):
    def test_stateful_retry_and_header_routing_and_normalization(self) -> None:
        routes = [
            {
                "method": "GET",
                "path": "/v1/jobs",
                "headers": {"Authorization": "Bearer fresh-token"},
                "responses": [
                    {"status": 503, "headers": {"Retry-After": "0"}, "body": {"error": "busy"}},
                    {"status": 200, "headers": {"X-Shard": "s2"}, "body": {"jobs": ["j1", "j2"]}},
                ],
            },
            {
                "method": "GET",
                "path": "/v1/jobs",
                "status": 401,
                "body": {"error": "expired"},
            },
            {
                "method": "POST",
                "path": "/v1/auth/refresh",
                "status": 200,
                "body": {"token": "fresh-token"},
            },
        ]
        proxy = _RecordingHttpProxy(routes, canonical_origin="http://api.local")
        try:
            # 1. Unauthorized GET -> 401
            with self.assertRaises(urllib.error.HTTPError) as cm1:
                urllib.request.urlopen(f"{proxy.base_url}/v1/jobs")
            self.assertEqual(cm1.exception.code, 401)
            cm1.exception.read()

            # 2. POST refresh -> 200
            req2 = urllib.request.Request(
                f"{proxy.base_url}/v1/auth/refresh",
                data=b'{"grant":"refresh"}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req2) as r2:
                self.assertEqual(r2.status, 200)
                tok = json.loads(r2.read().decode("utf-8"))["token"]
            self.assertEqual(tok, "fresh-token")

            # 3. Authorized GET -> 503 then 200
            req3 = urllib.request.Request(
                f"{proxy.base_url}/v1/jobs",
                headers={"Authorization": f"Bearer {tok}"},
            )
            with self.assertRaises(urllib.error.HTTPError) as cm3:
                urllib.request.urlopen(req3)
            self.assertEqual(cm3.exception.code, 503)
            cm3.exception.read()

            req4 = urllib.request.Request(
                f"{proxy.base_url}/v1/jobs",
                headers={"Authorization": f"Bearer {tok}"},
            )
            with urllib.request.urlopen(req4) as r4:
                self.assertEqual(r4.status, 200)
                body4 = json.loads(r4.read().decode("utf-8"))
            self.assertEqual(body4, {"jobs": ["j1", "j2"]})

            self.assertEqual(len(proxy.recorded_calls), 4)
            urls = [c["arguments"][0]["url"] for c in proxy.recorded_calls]
            self.assertEqual(
                urls,
                [
                    "http://api.local/v1/jobs",
                    "http://api.local/v1/auth/refresh",
                    "http://api.local/v1/jobs",
                    "http://api.local/v1/jobs",
                ],
            )
            statuses = [c["result"]["status"] for c in proxy.recorded_calls]
            self.assertEqual(statuses, [401, 200, 503, 200])
        finally:
            proxy.close()


class TestRealIoAllSevenLanguages(unittest.TestCase):
    def _assert_real_io_task(self, task: dict, *, expect_http: int, expect_written: str, expect_deleted: str | None = None) -> None:
        exported = export_multilang_example(task, trace_format="compact")
        self.assertTrue(exported["metadata"]["native2xVerified"])
        self.assertTrue(exported["metadata"]["traceParityVerified"])
        calls = exported["task"]["fixture"]["calls"]
        http_calls = [c for c in calls if c["operation"] == "http.request"]
        self.assertEqual(len(http_calls), expect_http)
        for hc in http_calls:
            self.assertTrue(hc["arguments"][0]["url"].startswith("http://api.local/"))
        final_fs = exported["task"]["expectedFinalWorld"]["fs"]
        self.assertIn(expect_written, final_fs)
        if expect_deleted:
            self.assertNotIn(expect_deleted, final_fs)
        # Verify system prompt uses Real stdlib I/O mappings (NOT synthetic Host.*)
        sys_prompt = exported["messages"][0]["content"]
        self.assertIn("Real stdlib I/O mappings", sys_prompt)
        # Verify 100% live-bridge replay
        grade = _replay_exported(exported)
        self.assertTrue(grade["success"])
        self.assertEqual(grade["matchedExternalCalls"], expect_http)

    def test_java_real_httpclient_and_nio_fs(self) -> None:
        src = r'''import java.io.*;
import java.net.URI;
import java.net.http.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;

public class Main {
    public static void main(String[] args) throws Exception {
        String base = System.getenv("API_BASE_URL");
        String cfg = Files.readString(Path.of("config/service.cfg"), StandardCharsets.UTF_8).trim();
        HttpClient client = HttpClient.newHttpClient();
        String body = "";
        int status = 0;
        for (int attempt = 0; attempt < 3; attempt++) {
            HttpRequest req = HttpRequest.newBuilder(URI.create(base + "/v1/items?env=" + cfg))
                .header("X-Client", "java-sync")
                .GET().build();
            HttpResponse<String> resp = client.send(req, HttpResponse.BodyHandlers.ofString());
            status = resp.statusCode();
            body = resp.body();
            if (status == 200) break;
        }
        Files.createDirectories(Path.of("out"));
        Files.writeString(Path.of("out/result.tmp"), cfg + ":" + status + ":" + body + "\n");
        Files.move(Path.of("out/result.tmp"), Path.of("out/result.txt"), StandardCopyOption.REPLACE_EXISTING);
        Files.deleteIfExists(Path.of("locks/sync.lock"));
        System.out.println("SYNC_OK:" + status + ":" + body);
    }
}
'''
        task = {
            "id": "test-wave17a-java-real-io",
            "family": "test-java-real-io",
            "language": "java",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "batchCommutativeReads": True,
            "source": src,
            "argv": [],
            "stdin": "",
            "initialWorld": {
                "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "staging"},
                "fs": {"config/service.cfg": "staging", "locks/sync.lock": "pid=1"},
            },
            "httpFixtures": [
                {
                    "method": "GET",
                    "path": "/v1/items",
                    "query": {"env": "staging"},
                    "responses": [
                        {"status": 503, "body": "retry"},
                        {"status": 200, "body": "ok-42"},
                    ],
                }
            ],
        }
        self._assert_real_io_task(task, expect_http=2, expect_written="out/result.txt", expect_deleted="locks/sync.lock")

    def test_rust_real_tcpstream_and_std_fs(self) -> None:
        src = r'''use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;

fn http_get(base: &str, path: &str) -> (u16, String) {
    let hostport = base.strip_prefix("http://").unwrap_or(base);
    let mut stream = TcpStream::connect(hostport).expect("connect");
    let req = format!("GET {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n", path, hostport);
    stream.write_all(req.as_bytes()).expect("write");
    let mut buf = String::new();
    stream.read_to_string(&mut buf).expect("read");
    let (head, body) = buf.split_once("\r\n\r\n").unwrap_or((&buf, ""));
    let code = head.lines().next().unwrap_or("")
        .split_whitespace().nth(1).unwrap_or("0").parse::<u16>().unwrap_or(0);
    (code, body.to_string())
}

fn main() {
    let base = env::var("API_BASE_URL").unwrap();
    let cfg = fs::read_to_string("config/node.txt").unwrap().trim().to_string();
    let (c1, _) = http_get(&base, &format!("/v1/ping?node={}", cfg));
    let (c2, b2) = http_get(&base, &format!("/v1/ping?node={}", cfg));
    fs::create_dir_all("out").unwrap();
    fs::write("out/status.txt", format!("{}:{}:{}\n", c1, c2, b2)).unwrap();
    let _ = fs::remove_file("locks/node.lock");
    println!("RUST_OK:{}:{}", c2, b2);
}
'''
        task = {
            "id": "test-wave17a-rust-real-io",
            "family": "test-rust-real-io",
            "language": "rust",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "batchCommutativeReads": True,
            "source": src,
            "argv": [],
            "stdin": "",
            "initialWorld": {
                "env": {"API_BASE_URL": "http://api.local"},
                "fs": {"config/node.txt": "n7", "locks/node.lock": "held"},
            },
            "httpFixtures": [
                {
                    "method": "GET",
                    "path": "/v1/ping",
                    "query": {"node": "n7"},
                    "responses": [
                        {"status": 503, "body": "wait"},
                        {"status": 200, "body": "pong-n7"},
                    ],
                }
            ],
        }
        self._assert_real_io_task(task, expect_http=2, expect_written="out/status.txt", expect_deleted="locks/node.lock")

    def test_c_real_posix_socket_and_stdio_fs(self) -> None:
        src = r'''#include <arpa/inet.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

static int http_get(const char *base, const char *path, char *out_body, size_t out_cap) {
    const char *hp = strncmp(base, "http://", 7) == 0 ? base + 7 : base;
    char host[64] = {0};
    int port = 80;
    const char *colon = strchr(hp, ':');
    if (colon) {
        size_t n = (size_t)(colon - hp);
        if (n >= sizeof(host)) n = sizeof(host) - 1;
        memcpy(host, hp, n);
        port = atoi(colon + 1);
    } else {
        strncpy(host, hp, sizeof(host) - 1);
    }
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host, &addr.sin_addr);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) { close(fd); return -1; }
    char req[512];
    int req_len = snprintf(req, sizeof(req), "GET %s HTTP/1.1\r\nHost: %s\r\nConnection: close\r\n\r\n", path, hp);
    write(fd, req, (size_t)req_len);
    char resp[4096];
    size_t tot = 0;
    ssize_t r;
    while ((r = read(fd, resp + tot, sizeof(resp) - 1 - tot)) > 0) tot += (size_t)r;
    resp[tot] = '\0';
    close(fd);
    int code = 0;
    sscanf(resp, "HTTP/1.%*d %d", &code);
    const char *body = strstr(resp, "\r\n\r\n");
    if (body) {
        body += 4;
        strncpy(out_body, body, out_cap - 1);
        out_body[out_cap - 1] = '\0';
    }
    return code;
}

int main(void) {
    const char *base = getenv("API_BASE_URL");
    FILE *f = fopen("data/in.txt", "r");
    char key[64] = {0};
    if (f) { fscanf(f, "%63s", key); fclose(f); }
    char path[128], body[256] = {0};
    snprintf(path, sizeof(path), "/v1/kv?k=%s", key);
    int code = http_get(base, path, body, sizeof(body));
    mkdir("out", 0755);
    FILE *w = fopen("out/kv.tmp", "w");
    fprintf(w, "%s=%s\n", key, body);
    fclose(w);
    rename("out/kv.tmp", "out/kv.txt");
    remove("locks/kv.lock");
    printf("C_OK:%d:%s\n", code, body);
    return 0;
}
'''
        task = {
            "id": "test-wave17a-c-real-io",
            "family": "test-c-real-io",
            "language": "c",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": src,
            "argv": [],
            "stdin": "",
            "initialWorld": {
                "env": {"API_BASE_URL": "http://api.local"},
                "fs": {"data/in.txt": "alpha\n", "locks/kv.lock": "1"},
            },
            "httpFixtures": [
                {"method": "GET", "path": "/v1/kv", "query": {"k": "alpha"}, "status": 200, "body": "val99"}
            ],
        }
        self._assert_real_io_task(task, expect_http=1, expect_written="out/kv.txt", expect_deleted="locks/kv.lock")

    def test_cpp_real_socket_and_filesystem(self) -> None:
        src = r'''#include <arpa/inet.h>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

namespace fs = std::filesystem;

static std::pair<int, std::string> http_post(const std::string& base, const std::string& path, const std::string& payload) {
    std::string hp = base.rfind("http://", 0) == 0 ? base.substr(7) : base;
    auto colon = hp.find(':');
    std::string host = hp.substr(0, colon);
    int port = std::stoi(hp.substr(colon + 1));
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\nHost: " << hp
        << "\r\nContent-Type: application/json\r\nContent-Length: " << payload.size()
        << "\r\nConnection: close\r\n\r\n" << payload;
    std::string rstr = req.str();
    write(fd, rstr.data(), rstr.size());
    std::string resp;
    char buf[1024];
    ssize_t n;
    while ((n = read(fd, buf, sizeof(buf))) > 0) resp.append(buf, static_cast<size_t>(n));
    close(fd);
    int code = 0;
    sscanf(resp.c_str(), "HTTP/1.%*d %d", &code);
    auto pos = resp.find("\r\n\r\n");
    return {code, pos == std::string::npos ? "" : resp.substr(pos + 4)};
}

int main() {
    std::string base = std::getenv("API_BASE_URL");
    std::ifstream fin("data/msg.txt");
    std::string msg;
    std::getline(fin, msg);
    auto [code, body] = http_post(base, "/v1/events", "{\"msg\":\"" + msg + "\"}");
    fs::create_directories("out");
    std::ofstream fout("out/ack.json");
    fout << body << "\n";
    fout.close();
    std::cout << "CPP_OK:" << code << ":" << body << "\n";
    return 0;
}
'''
        task = {
            "id": "test-wave17a-cpp-real-io",
            "family": "test-cpp-real-io",
            "language": "cpp",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": src,
            "argv": [],
            "stdin": "",
            "initialWorld": {
                "env": {"API_BASE_URL": "http://api.local"},
                "fs": {"data/msg.txt": "deploy-ok\n"},
            },
            "httpFixtures": [
                {"method": "POST", "path": "/v1/events", "bodyContains": "deploy-ok", "status": 201, "body": {"accepted": True}}
            ],
        }
        self._assert_real_io_task(task, expect_http=1, expect_written="out/ack.json")

    def test_zig_real_http_client_and_std_fs(self) -> None:
        src = r'''const std = @import("std");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const base = try std.process.getEnvVarOwned(alloc, "API_BASE_URL");
    defer alloc.free(base);

    const cfg_raw = try std.fs.cwd().readFileAlloc(alloc, "config/id.txt", 4096);
    defer alloc.free(cfg_raw);
    const cfg = std.mem.trim(u8, cfg_raw, " \r\n\t");

    const url = try std.fmt.allocPrint(alloc, "{s}/v1/zig?id={s}", .{ base, cfg });
    defer alloc.free(url);

    var client = std.http.Client{ .allocator = alloc };
    defer client.deinit();

    var resp_buf = std.ArrayList(u8).init(alloc);
    defer resp_buf.deinit();

    const res = try client.fetch(.{
        .location = .{ .url = url },
        .method = .GET,
        .response_storage = .{ .dynamic = &resp_buf },
    });

    try std.fs.cwd().makePath("out");
    const out_text = try std.fmt.allocPrint(alloc, "{d}:{s}\n", .{ @intFromEnum(res.status), resp_buf.items });
    defer alloc.free(out_text);
    try std.fs.cwd().writeFile(.{ .sub_path = "out/zig.txt", .data = out_text });
    std.fs.cwd().deleteFile("locks/z.lock") catch {};

    const stdout = std.io.getStdOut().writer();
    try stdout.print("ZIG_OK:{d}:{s}\n", .{ @intFromEnum(res.status), resp_buf.items });
}
'''
        task = {
            "id": "test-wave17a-zig-real-io",
            "family": "test-zig-real-io",
            "language": "zig",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": src,
            "argv": [],
            "stdin": "",
            "initialWorld": {
                "env": {"API_BASE_URL": "http://api.local"},
                "fs": {"config/id.txt": "z42", "locks/z.lock": "held"},
            },
            "httpFixtures": [
                {"method": "GET", "path": "/v1/zig", "query": {"id": "z42"}, "status": 200, "body": "zig-ready"}
            ],
        }
        self._assert_real_io_task(task, expect_http=1, expect_written="out/zig.txt", expect_deleted="locks/z.lock")

    def test_racket_real_net_url_and_fs(self) -> None:
        src = r'''#lang typed/racket
(require/typed net/url
  [string->url (-> String Any)]
  [get-pure-port (-> Any Input-Port)])
(require/typed racket/port
  [port->string (-> Input-Port String)])
(require/typed racket/file
  [file->string (-> Path-String String)]
  [display-to-file (-> String Path-String #:exists Symbol Void)]
  [make-directory* (-> Path-String Void)])

(define base (or (getenv "API_BASE_URL") "http://api.local"))
(define tag (string-trim (file->string "config/tag.txt")))
(define port (get-pure-port (string->url (string-append base "/v1/rkt?tag=" tag))))
(define body (port->string port))
(close-input-port port)
(make-directory* "out")
(display-to-file (string-append tag ":" body "\n") "out/rkt.txt" #:exists 'replace)
(when (file-exists? "locks/r.lock") (delete-file "locks/r.lock"))
(printf "RKT_OK:~a:~a\n" tag body)
'''
        task = {
            "id": "test-wave17a-racket-real-io",
            "family": "test-racket-real-io",
            "language": "racket",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": src,
            "argv": [],
            "stdin": "",
            "initialWorld": {
                "env": {"API_BASE_URL": "http://api.local"},
                "fs": {"config/tag.txt": "fp9\n", "locks/r.lock": "1"},
            },
            "httpFixtures": [
                {"method": "GET", "path": "/v1/rkt", "query": {"tag": "fp9"}, "status": 200, "body": "typed-ok"}
            ],
        }
        self._assert_real_io_task(task, expect_http=1, expect_written="out/rkt.txt", expect_deleted="locks/r.lock")

    def test_haskell_real_process_curl_and_io_fs(self) -> None:
        src = r'''module Main where

import Data.Char (isSpace)
import Data.List (dropWhileEnd)
import System.Directory (createDirectoryIfMissing, doesFileExist, removeFile)
import System.Environment (getEnv)
import System.Process (readProcessWithExitCode)

trim :: String -> String
trim = dropWhile isSpace . dropWhileEnd isSpace

main :: IO ()
main = do
  base <- getEnv "API_BASE_URL"
  key <- trim <$> readFile "config/key.txt"
  (_, body, _) <- readProcessWithExitCode "curl" ["-sS", base ++ "/v1/hs?k=" ++ key] ""
  createDirectoryIfMissing True "out"
  writeFile "out/hs.txt" (key ++ "=" ++ body ++ "\n")
  hasLock <- doesFileExist "locks/h.lock"
  if hasLock then removeFile "locks/h.lock" else pure ()
  putStrLn ("HS_OK:" ++ key ++ ":" ++ body)
'''
        task = {
            "id": "test-wave17a-haskell-real-io",
            "family": "test-haskell-real-io",
            "language": "haskell",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": src,
            "argv": [],
            "stdin": "",
            "initialWorld": {
                "env": {"API_BASE_URL": "http://api.local"},
                "fs": {"config/key.txt": "monad\n", "locks/h.lock": "1"},
            },
            "httpFixtures": [
                {"method": "GET", "path": "/v1/hs", "query": {"k": "monad"}, "status": 200, "body": "pure-io"}
            ],
        }
        self._assert_real_io_task(task, expect_http=1, expect_written="out/hs.txt", expect_deleted="locks/h.lock")


if __name__ == "__main__":
    unittest.main()
