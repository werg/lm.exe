"""Unit & live-bridge verification tests for chronological `strace -f` + `_RecordingHttpProxy`
OS-level side-effect capture across compiled & scripting languages (C, Rust, Bash, Perl, Lua, Tcl, AWK, jq).

Verifies:
  1. EXACT chronological interleaving:
       env.get -> fs.readText -> http.request (GET) -> fs.writeText -> http.request (POST) -> fs.unlink
     in C, Rust, Bash, and Perl (NOT all-reads-first / all-writes-last!).
  2. Untouched distractor files in `initialWorld.fs` are NEVER emitted as spurious `fs.readText`.
  3. Unreferenced distractor env keys in `initialWorld.env` are NEVER emitted as spurious `env.get`.
  4. `fs.readdir` capture on sandbox subdirectories via `O_DIRECTORY` + `getdents64`.
  5. Real stdlib I/O capture for Lua, Tcl, AWK, and jq via `_RealIoRunContext` + `strace -f`.
  6. 100% 2x native determinism, instrumented trace parity, and live `MultilangExecutionSession`
     replay under the flat semantic verifier.
"""

from __future__ import annotations

import unittest

from tinker_js.runner import _step_action
from tinker_multilang.execution import (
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


def _is_optional_curl_probe(call: dict) -> bool:
    return (
        call["status"] == "rejected"
        and call["operation"] in ("fs.readText", "fs.stat")
        and call["arguments"] in ([".curlrc"], [".config/curlrc"], [".ssh/known_hosts"])
    )


class TestStraceChronologicalInterleaving(unittest.TestCase):
    """Prove exact chronological interleaving: FS read -> HTTP GET -> FS write -> HTTP POST -> FS unlink."""

    def _assert_interleaved_sequence(self, task: dict, *, expected_written_path: str = "out/stage.txt") -> None:
        exported = export_multilang_example(task, trace_format="compact")
        self.assertTrue(exported["metadata"]["native2xVerified"])
        self.assertTrue(exported["metadata"]["traceParityVerified"])

        calls = exported["task"]["fixture"]["calls"]
        sig = [
            (
                c["operation"],
                c["arguments"][0].get("method")
                if c["operation"] == "http.request"
                else c["arguments"][0],
            )
            for c in calls if not _is_optional_curl_probe(c)
        ]
        # Exact chronological order (NOT all reads first, all writes last!)
        self.assertEqual(
            sig,
            [
                ("env.get", "API_BASE_URL"),
                ("fs.readText", "data/input.txt"),
                ("http.request", "GET"),
                ("fs.writeText", expected_written_path),
                ("http.request", "POST"),
                ("fs.unlink", "locks/job.lock"),
            ],
            f"Chronological order violated! Got: {sig}",
        )
        # Distractor file and distractor env var MUST NOT appear in recorded calls!
        read_paths = [c["arguments"][0] for c in calls if c["operation"] == "fs.readText"]
        self.assertNotIn("distractor/unused.txt", read_paths)
        env_keys = [c["arguments"][0] for c in calls if c["operation"] == "env.get"]
        self.assertNotIn("UNUSED_DISTRACTOR_VAR", env_keys)

        # Verify distractor file remains untouched in expectedFinalWorld, target written, lock unlinked
        final_fs = exported["task"]["expectedFinalWorld"]["fs"]
        self.assertIn("distractor/unused.txt", final_fs)
        self.assertIn(expected_written_path, final_fs)
        self.assertNotIn("locks/job.lock", final_fs)

        # Verify 100% live-bridge replay under flat semantic verifier
        grade = _replay_exported(exported)
        self.assertTrue(grade["success"])
        self.assertEqual(grade["matchedExternalCalls"], 2)

    def _common_world_and_http(self) -> tuple[dict, list[dict]]:
        initial_world = {
            "env": {
                "API_BASE_URL": "http://api.local",
                "UNUSED_DISTRACTOR_VAR": "should-never-be-emitted",
            },
            "fs": {
                "data/input.txt": "alpha-42\n",
                "locks/job.lock": "held-by-worker\n",
                "distractor/unused.txt": "do-not-read-me\n",
            },
        }
        http_fixtures = [
            {
                "method": "GET",
                "path": "/v1/fetch",
                "query": {"item": "alpha-42"},
                "status": 200,
                "body": "remote-payload-99",
            },
            {
                "method": "POST",
                "path": "/v1/commit",
                "status": 200,
                "body": "committed-ok",
            },
        ]
        return initial_world, http_fixtures

    def test_c_interleaved_fs_read_http_get_fs_write_http_post_fs_unlink(self) -> None:
        src = r'''#include <arpa/inet.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

static int do_http(const char *base, const char *method, const char *path, const char *body, char *out, size_t cap) {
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
    char req[1024];
    int n = 0;
    if (body && body[0]) {
        n = snprintf(req, sizeof(req),
            "%s %s HTTP/1.1\r\nHost: %s:%d\r\nContent-Type: text/plain\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n%s",
            method, path, host, port, strlen(body), body);
    } else {
        n = snprintf(req, sizeof(req),
            "%s %s HTTP/1.1\r\nHost: %s:%d\r\nConnection: close\r\n\r\n",
            method, path, host, port);
    }
    (void)write(fd, req, (size_t)n);
    char resp[4096];
    size_t total = 0;
    ssize_t r;
    while ((r = read(fd, resp + total, sizeof(resp) - 1 - total)) > 0) total += (size_t)r;
    resp[total] = '\0';
    close(fd);
    int code = 0;
    sscanf(resp, "HTTP/%*s %d", &code);
    const char *sep = strstr(resp, "\r\n\r\n");
    if (sep && out && cap > 0) {
        strncpy(out, sep + 4, cap - 1);
        out[cap - 1] = '\0';
    }
    return code;
}

int main(void) {
    const char *base = getenv("API_BASE_URL");
    FILE *fi = fopen("data/input.txt", "r");
    char item[128] = {0};
    if (fi) {
        if (fgets(item, sizeof(item), fi)) {
            item[strcspn(item, "\r\n")] = '\0';
        }
        fclose(fi);
    }
    char path[256];
    snprintf(path, sizeof(path), "/v1/fetch?item=%s", item);
    char fetched[256] = {0};
    int c1 = do_http(base, "GET", path, NULL, fetched, sizeof(fetched));

    mkdir("out", 0755);
    FILE *fo = fopen("out/stage.txt", "w");
    fprintf(fo, "staged=%s:%s\n", item, fetched);
    fclose(fo);

    char commit_body[256];
    snprintf(commit_body, sizeof(commit_body), "item=%s&payload=%s", item, fetched);
    char committed[256] = {0};
    int c2 = do_http(base, "POST", "/v1/commit", commit_body, committed, sizeof(committed));

    unlink("locks/job.lock");
    printf("C_INTERLEAVED:%d:%d:%s\n", c1, c2, committed);
    return 0;
}
'''
        iw, hf = self._common_world_and_http()
        task = {
            "id": "test-strace-c-interleaved",
            "family": "test-strace-c",
            "language": "c",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": src,
            "argv": [],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": hf,
        }
        self._assert_interleaved_sequence(task)

    def test_rust_interleaved_fs_read_http_get_fs_write_http_post_fs_unlink(self) -> None:
        src = r'''use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;

fn do_http(base: &str, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let hostport = base.strip_prefix("http://").unwrap_or(base);
    let mut stream = TcpStream::connect(hostport).expect("connect");
    let req = match body {
        Some(b) => format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            method, path, hostport, b.len(), b
        ),
        None => format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            method, path, hostport
        ),
    };
    stream.write_all(req.as_bytes()).expect("write");
    let mut buf = String::new();
    stream.read_to_string(&mut buf).expect("read");
    let (head, resp_body) = buf.split_once("\r\n\r\n").unwrap_or((&buf, ""));
    let code = head.lines().next().unwrap_or("")
        .split_whitespace().nth(1).unwrap_or("0").parse::<u16>().unwrap_or(0);
    (code, resp_body.to_string())
}

fn main() {
    let base = env::var("API_BASE_URL").unwrap();
    let item = fs::read_to_string("data/input.txt").unwrap().trim().to_string();
    let (c1, fetched) = do_http(&base, "GET", &format!("/v1/fetch?item={}", item), None);

    fs::create_dir_all("out").unwrap();
    fs::write("out/stage.txt", format!("staged={}:{}\n", item, fetched)).unwrap();

    let body = format!("item={}&payload={}", item, fetched);
    let (c2, committed) = do_http(&base, "POST", "/v1/commit", Some(&body));

    fs::remove_file("locks/job.lock").unwrap();
    println!("RUST_INTERLEAVED:{}:{}:{}", c1, c2, committed);
}
'''
        iw, hf = self._common_world_and_http()
        task = {
            "id": "test-strace-rust-interleaved",
            "family": "test-strace-rust",
            "language": "rust",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": src,
            "argv": [],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": hf,
        }
        self._assert_interleaved_sequence(task)

    def test_bash_interleaved_fs_read_http_get_fs_write_http_post_fs_unlink(self) -> None:
        src = r'''#!/usr/bin/env bash
set -euo pipefail
item="$(tr -d '\r\n' < data/input.txt)"
fetched="$(curl -sS "${API_BASE_URL}/v1/fetch?item=${item}")"
mkdir -p out
printf 'staged=%s:%s\n' "$item" "$fetched" > out/stage.txt
committed="$(curl -sS -X POST -H 'Content-Type: text/plain' --data "item=${item}&payload=${fetched}" "${API_BASE_URL}/v1/commit")"
rm -f locks/job.lock
printf 'BASH_INTERLEAVED:%s\n' "$committed"
'''
        iw, hf = self._common_world_and_http()
        iw["fs"]["out/.keep"] = ""
        task = {
            "id": "test-strace-bash-interleaved",
            "family": "test-strace-bash",
            "language": "bash",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": src,
            "argv": [],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": hf,
        }
        self._assert_interleaved_sequence(task)

    def test_perl_interleaved_fs_read_http_get_fs_write_http_post_fs_unlink(self) -> None:
        src = r'''use strict;
use warnings;
use HTTP::Tiny;
use File::Path qw(make_path);

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
open my $fi, '<', 'data/input.txt' or die "open input: $!";
my $item = <$fi>;
close $fi;
$item =~ s/[\r\n]+$//;

my $http = HTTP::Tiny->new;
my $r1 = $http->get("$base/v1/fetch?item=$item");
die "get failed" unless $r1->{success};
my $fetched = $r1->{content};

make_path('out');
open my $fo, '>', 'out/stage.txt' or die "open stage: $!";
print {$fo} "staged=$item:$fetched\n";
close $fo;

my $r2 = $http->post("$base/v1/commit", {
    headers => { 'Content-Type' => 'text/plain' },
    content => "item=$item&payload=$fetched",
});
die "post failed" unless $r2->{success};

unlink 'locks/job.lock' or die "unlink lock: $!";
print "PERL_INTERLEAVED:$r1->{status}:$r2->{status}:$r2->{content}\n";
'''
        iw, hf = self._common_world_and_http()
        task = {
            "id": "test-strace-perl-interleaved",
            "family": "test-strace-perl",
            "language": "perl",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": src,
            "argv": [],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": hf,
        }
        self._assert_interleaved_sequence(task)


class TestStraceScriptingLanguagesAndReaddir(unittest.TestCase):
    """Verify Lua, Tcl, AWK, jq real-IO strace capture and fs.readdir capture."""

    def test_lua_real_io_fs_and_http(self) -> None:
        src = r'''local base = os.getenv("API_BASE_URL")
local fh = assert(io.open("cfg/target.txt", "r"))
local target = fh:read("*a"):gsub("%s+$", "")
fh:close()

local p = assert(io.popen("curl -sS '" .. base .. "/v1/lua?t=" .. target .. "'", "r"))
local body = p:read("*a")
p:close()

local out = assert(io.open("result.txt", "w"))
out:write(target .. "=>" .. body .. "\n")
out:close()
os.remove("tmp.flag")
print("LUA_OK:" .. body)
'''
        task = {
            "id": "test-strace-lua-real-io",
            "family": "test-strace-lua",
            "language": "lua",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": src,
            "argv": [],
            "stdin": "",
            "initialWorld": {
                "env": {"API_BASE_URL": "http://api.local"},
                "fs": {
                    "cfg/target.txt": "moon\n",
                    "tmp.flag": "1",
                    "unused.txt": "ignored",
                },
            },
            "httpFixtures": [
                {"method": "GET", "path": "/v1/lua", "query": {"t": "moon"}, "status": 200, "body": "orbit-54"},
            ],
        }
        exported = export_multilang_example(task, trace_format="compact")
        calls = [
            (c["operation"], c["arguments"][0] if c["operation"] != "http.request" else "GET")
            for c in exported["task"]["fixture"]["calls"] if not _is_optional_curl_probe(c)
        ]
        self.assertEqual(
            calls,
            [
                ("env.get", "API_BASE_URL"),
                ("fs.readText", "cfg/target.txt"),
                ("http.request", "GET"),
                ("fs.writeText", "result.txt"),
                ("fs.unlink", "tmp.flag"),
            ],
        )
        grade = _replay_exported(exported)
        self.assertTrue(grade["success"])

    def test_tcl_real_io_http_package_and_fs(self) -> None:
        src = r'''package require http
set base $::env(API_BASE_URL)
set fh [open "cfg/id.txt" r]
set id [string trim [read $fh]]
close $fh

set tok [::http::geturl "$base/v1/tcl?id=$id"]
set body [::http::data $tok]
::http::cleanup $tok

set fo [open "out.txt" w]
puts $fo "$id:$body"
close $fo
file delete "old.lock"
puts "TCL_OK:$body"
'''
        task = {
            "id": "test-strace-tcl-real-io",
            "family": "test-strace-tcl",
            "language": "tcl",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": src,
            "argv": [],
            "stdin": "",
            "initialWorld": {
                "env": {"API_BASE_URL": "http://api.local"},
                "fs": {
                    "cfg/id.txt": "t86\n",
                    "old.lock": "lock",
                    "unused.txt": "skip",
                },
            },
            "httpFixtures": [
                {"method": "GET", "path": "/v1/tcl", "query": {"id": "t86"}, "status": 200, "body": "tcl-ok"},
            ],
        }
        exported = export_multilang_example(task, trace_format="compact")
        calls = [(c["operation"], c["arguments"][0] if c["operation"] != "http.request" else "GET") for c in exported["task"]["fixture"]["calls"]]
        self.assertEqual(
            calls,
            [
                ("env.get", "API_BASE_URL"),
                ("fs.readText", "cfg/id.txt"),
                ("http.request", "GET"),
                ("fs.writeText", "out.txt"),
                ("fs.unlink", "old.lock"),
            ],
        )
        grade = _replay_exported(exported)
        self.assertTrue(grade["success"])

    def test_awk_and_jq_strace_ignore_distractors(self) -> None:
        awk_task = {
            "id": "test-strace-awk-real-io",
            "family": "test-strace-awk",
            "language": "awk",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": 'BEGIN { FS="," } { sum += $2 } END { printf("total=%d\\n", sum) > "summary.txt"; print sum }',
            "argv": ["data/sales.csv"],
            "stdin": "",
            "initialWorld": {
                "fs": {
                    "data/sales.csv": "a,10\nb,25\n",
                    "data/distractor.csv": "z,999\n",
                },
            },
        }
        exp_awk = export_multilang_example(awk_task, trace_format="compact")
        awk_calls = [(c["operation"], c["arguments"][0]) for c in exp_awk["task"]["fixture"]["calls"]]
        self.assertEqual(awk_calls, [("fs.readText", "data/sales.csv"), ("fs.writeText", "summary.txt")])
        self.assertTrue(_replay_exported(exp_awk)["success"])

        jq_task = {
            "id": "test-strace-jq-real-io",
            "family": "test-strace-jq",
            "language": "jq",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": '[.items[] | select(.active) | .name]',
            "argv": ["-c", "payload.json"],
            "stdin": "",
            "initialWorld": {
                "fs": {
                    "payload.json": '{"items":[{"name":"a","active":true},{"name":"b","active":false}]}\n',
                    "ignored.json": '{"items":[]}\n',
                },
            },
        }
        exp_jq = export_multilang_example(jq_task, trace_format="compact")
        jq_calls = [(c["operation"], c["arguments"][0]) for c in exp_jq["task"]["fixture"]["calls"]]
        self.assertEqual(jq_calls, [("fs.readText", "payload.json")])
        self.assertTrue(_replay_exported(exp_jq)["success"])

    def test_bash_readdir_capture_on_subdir(self) -> None:
        src = r'''#!/usr/bin/env bash
set -euo pipefail
list="$(LC_ALL=C ls inbox | tr '\n' ',')"
first="$(cat inbox/a.txt)"
printf 'LIST=%s FIRST=%s\n' "$list" "$first"
'''
        task = {
            "id": "test-strace-bash-readdir",
            "family": "test-strace-bash-readdir",
            "language": "bash",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": src,
            "argv": [],
            "stdin": "",
            "initialWorld": {
                "fs": {
                    "inbox/a.txt": "hello\n",
                    "inbox/b.txt": "world\n",
                    "other/skip.txt": "nope\n",
                },
            },
        }
        exported = export_multilang_example(task, trace_format="compact")
        calls = [(c["operation"], c["arguments"][0]) for c in exported["task"]["fixture"]["calls"]]
        self.assertEqual(calls, [("fs.readdir", "inbox"), ("fs.readText", "inbox/a.txt")])
        self.assertTrue(_replay_exported(exported)["success"])

    def test_bash_intermediate_overwrite_and_binary_snapshot_fidelity(self) -> None:
        import tempfile
        from pathlib import Path
        from tinker_multilang.execution import _snapshot_sandbox_fs

        task = {
            "id": "test-strace-bash-overwrite",
            "family": "test-strace-bash-overwrite",
            "language": "bash",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": "printf first > a.txt\ncat a.txt\nprintf final > a.txt\ncat a.txt\n",
            "argv": [],
            "stdin": "",
            "initialWorld": {"fs": {}},
        }
        exported = export_multilang_example(task, trace_format="compact")
        self.assertEqual(exported["task"]["expectedCli"]["stdout"], "firstfinal")
        calls = [(c["operation"], c["arguments"], c["result"]) for c in exported["task"]["fixture"]["calls"]]
        self.assertEqual(
            calls,
            [
                ("fs.writeText", ["a.txt", "first"], None),
                ("fs.readText", ["a.txt"], "first"),
                ("fs.writeText", ["a.txt", "final"], None),
                ("fs.readText", ["a.txt"], "final"),
            ],
        )
        self.assertTrue(_replay_exported(exported)["success"])

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "b1.bin").write_bytes(b"\x80\xff")
            (p / "b2.bin").write_bytes(b"\x81\xfe")
            snap = _snapshot_sandbox_fs(p, set())
            self.assertNotEqual(snap["b1.bin"], snap["b2.bin"])
            self.assertTrue(snap["b1.bin"].startswith("base64:"))


    def test_bash_append_checkpoints_and_failed_read_replay(self) -> None:
        task = {
            "id": "test-strace-bash-append",
            "family": "test-strace-bash",
            "language": "bash",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "source": (
                "exec {append_fd}>>a.txt\n"
                'printf first >&"$append_fd"\n'
                "cat a.txt\n"
                "head -c 1 missing.txt 2>/dev/null || printf handled\n"
                'printf final >&"$append_fd"\n'
                "cat a.txt\n"
            ),
            "initialWorld": {"fs": {"a.txt": "start"}},
        }
        exported = export_multilang_example(task, trace_format="compact")
        self.assertEqual(exported["task"]["expectedCli"]["stdout"], "startfirsthandledstartfirstfinal")
        calls = exported["task"]["fixture"]["calls"]
        self.assertEqual(
            [(c["operation"], c["arguments"], c["status"]) for c in calls],
            [
                ("fs.writeText", ["a.txt", "startfirst"], "fulfilled"),
                ("fs.readText", ["a.txt"], "fulfilled"),
                ("fs.readText", ["missing.txt"], "rejected"),
                ("fs.writeText", ["a.txt", "startfirstfinal"], "fulfilled"),
                ("fs.readText", ["a.txt"], "fulfilled"),
            ],
        )
        self.assertEqual(calls[-1]["result"], "startfirstfinal")
        self.assertTrue(_replay_exported(exported)["success"])


if __name__ == "__main__":
    unittest.main()
