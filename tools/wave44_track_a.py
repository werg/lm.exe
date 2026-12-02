#!/usr/bin/env python3
"""Track 44A — libuv Native Async / Socket / Process Lifecycle Harvest & Live Verifier.

Harvests real upstream `libuv/libuv` (`test/*.c`) async callback patterns, compiles & executes
real C programs against system `libuv 1.51.0` (`gcc ... $(pkg-config --cflags --libs libuv)`),
and grades settled operations, arrived bytes, closed resources, `UV_ECANCELED` (`status="cancelled"`),
and legal schedule variations via `capture_v3` + `causal_dag.grade_causal_effect_trace(..., sync_edges=...)`.

Family-level holdout (strictly disjoint between train and eval):
  - Train (6 families, 20 rows):
      1. `tcp_queued_writes_and_backpressure` (4 rows)
      2. `tcp_close_and_reset_abort` (3 rows)
      3. `timer_idle_loop_lifecycle` (4 rows)
      4. `threadpool_work_and_cancel` (3 rows)
      5. `pipe_stream_lifecycle` (3 rows)
      6. `udp_and_async_fs_lifecycle` (3 rows)
  - Eval (2 COMPLETELY HELD-OUT families, 5 rows):
      7. `tcp_half_closed_shutdown` (3 rows)
      8. `spawn_child_pipe_eof` (2 rows)
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from typing import Any

from tinker_multilang.causal_dag import grade_causal_effect_trace
from wave44_common import (
    TRACK_44A,
    base_env,
    ensure_repo_cloned_in,
    extract_json_block,
    format_json_gold,
    get_gold_text,
    make_base_row,
)

VERIFIER_KIND_44A = "wave44a_libuv_live_c"
LIBUV_REPO = "libuv/libuv"
LIBUV_LICENSE = "MIT"

_SYSTEM_PROMPT = (
    "You are an expert systems programmer specializing in libuv event-loop concurrency, "
    "asynchronous socket/pipe/process lifecycles, and causal effect verification.\n"
    "Given an upstream libuv test pattern and task specification, output a single ```json ... ``` "
    "object containing:\n"
    "  - `c_source`: complete, self-contained C11 source compiling cleanly with `gcc -O1 -Wall $(pkg-config --cflags --libs libuv)` "
    "that emits structured JSON lines (`EV {...}`) for each settled callback/handle lifecycle event and a final `SUMMARY {...}` line.\n"
    "  - `expected_summary`: object with exact `loop_close_rc` (0), `closed_handles`, `arrived_bytes`, `cancelled_count`, and `exit_status`.\n"
    "  - `expected_effects`: ordered list of canonical capture_v3 effects (`actor`, `handle`, `operation`, `arguments`, `status`, `result`).\n"
    "  - `sync_edges`: list of `[u, v]` causal synchronization edges between dependent events."
)

# Shared lightweight C macro header prepended or inlined in each task's C program so every
# program is 100% standalone and compiles directly with gcc + libuv.
_C_PREAMBLE = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <uv.h>

static void emit_ev(const char* actor, const char* handle, const char* op,
                    const char* status, const char* arg_json, const char* res_json) {
    printf("EV {\"actor\":\"%s\",\"handle\":\"%s\",\"operation\":\"%s\","
           "\"arguments\":[%s],\"status\":\"%s\",\"result\":%s}\n",
           actor, handle, op, arg_json, status, res_json);
    fflush(stdout);
}

static void emit_summary(int loop_close_rc, int closed_handles, int arrived_bytes,
                         int cancelled_count, int exit_status) {
    printf("SUMMARY {\"loop_close_rc\":%d,\"closed_handles\":%d,\"arrived_bytes\":%d,"
           "\"cancelled_count\":%d,\"exit_status\":%d}\n",
           loop_close_rc, closed_handles, arrived_bytes, cancelled_count, exit_status);
    fflush(stdout);
}
""".lstrip()


def _pkg_config_libuv_flags() -> list[str]:
    out = subprocess.check_output(
        ["pkg-config", "--cflags", "--libs", "libuv"],
        env=base_env(),
        text=True,
        timeout=10,
    ).strip()
    return shlex.split(out)


def _compile_and_run_libuv_c(
    c_source: str,
    *,
    extra_env: dict[str, str] | None = None,
    timeout: int = 5,
) -> dict[str, Any]:
    """Compile and execute a self-contained C program against system libuv 1.51.0."""
    flags = _pkg_config_libuv_flags()
    with tempfile.TemporaryDirectory(prefix="w44a_uv_") as td:
        td_path = Path(td)
        src_p = td_path / "prog.c"
        bin_p = td_path / "prog"
        src_p.write_text(c_source, encoding="utf-8")

        comp = subprocess.run(
            ["gcc", "-O1", "-std=gnu11", "-Wall", str(src_p), "-o", str(bin_p), *flags],
            cwd=td,
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=20,
        )
        if comp.returncode != 0:
            return {
                "compiled": False,
                "returncode": comp.returncode,
                "error": f"compile_failed: {comp.stderr.strip()[:400]}",
                "events": [],
                "summary": None,
            }

        run_env = base_env(extra_env)
        try:
            run = subprocess.run(
                [str(bin_p)],
                cwd=td,
                env=run_env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {
                "compiled": True,
                "returncode": -1,
                "error": "execution_timeout",
                "events": [],
                "summary": None,
            }

        events: list[dict[str, Any]] = []
        summary: dict[str, Any] | None = None
        for line in run.stdout.splitlines():
            s = line.strip()
            if s.startswith("EV "):
                try:
                    events.append(json.loads(s[3:]))
                except Exception:
                    pass
            elif s.startswith("SUMMARY "):
                try:
                    summary = json.loads(s[8:])
                except Exception:
                    pass
        return {
            "compiled": True,
            "returncode": run.returncode,
            "stdout": run.stdout,
            "stderr": run.stderr,
            "events": events,
            "summary": summary,
            "error": "" if run.returncode == 0 else f"nonzero_exit:{run.returncode}:{run.stderr.strip()[:200]}",
        }


# ---------------------------------------------------------------------------
# Real libuv C task templates (all compiled & executed live against libuv 1.51)
# ---------------------------------------------------------------------------

def _c_tcp_queued_writes(chunks: list[str], use_try_write: bool = False, read_stop_ms: int = 0) -> str:
    n = len(chunks)
    total_len = sum(len(c) for c in chunks)
    arr_items = ", ".join(json.dumps(c) for c in chunks)
    return _C_PREAMBLE + f"""
static uv_loop_t loop;
static uv_tcp_t server, peer, client;
static uv_connect_t conn_req;
static uv_write_t write_reqs[{n}];
static uv_timer_t resume_timer;
static const char* CHUNKS[{n}] = {{{arr_items}}};
static const int TOTAL_EXPECTED = {total_len};
static const int USE_TRY_WRITE = {1 if use_try_write else 0};
static const int READ_STOP_MS = {read_stop_ms};
static char recv_buf[4096];
static int recv_len = 0;
static int closed_handles = 0;
static int writes_done = 0;
static int paused_once = 0;

static void on_close(uv_handle_t* h) {{
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{{\\"closed\\":true}}", "{{\\"ok\\":true}}");
}}

static void alloc_cb(uv_handle_t* h, size_t suggested, uv_buf_t* buf) {{
    (void)h;
    buf->base = (char*)malloc(suggested);
    buf->len = suggested;
}}

static void on_resume_timer(uv_timer_t* t) {{
    emit_ev("p0", "c0_srv", "net.tcp.read_resume", "fulfilled", "{{\\"ms\\":{read_stop_ms}}}", "{{\\"ok\\":true}}");
    uv_read_start((uv_stream_t*)&peer, alloc_cb, NULL);
    (void)t;
}}

static void on_peer_read(uv_stream_t* stream, ssize_t nread, const uv_buf_t* buf);

static void on_resume_timer_real(uv_timer_t* t) {{
    emit_ev("p0", "c0_srv", "net.tcp.read_resume", "fulfilled", "{{\\"ms\\":{read_stop_ms}}}", "{{\\"ok\\":true}}");
    uv_read_start((uv_stream_t*)&peer, alloc_cb, on_peer_read);
    uv_close((uv_handle_t*)t, on_close);
}}

static void on_peer_read(uv_stream_t* stream, ssize_t nread, const uv_buf_t* buf) {{
    if (nread > 0) {{
        if (recv_len + (int)nread < (int)sizeof(recv_buf)) {{
            memcpy(recv_buf + recv_len, buf->base, (size_t)nread);
        }}
        recv_len += (int)nread;
        if (READ_STOP_MS > 0 && !paused_once && recv_len < TOTAL_EXPECTED) {{
            paused_once = 1;
            uv_read_stop(stream);
            emit_ev("p0", "c0_srv", "net.tcp.read_stop", "fulfilled", "{{\\"paused\\":true}}", "{{\\"ok\\":true}}");
            uv_timer_init(&loop, &resume_timer);
            resume_timer.data = (void*)"t_resume";
            uv_timer_start(&resume_timer, on_resume_timer_real, (uint64_t)READ_STOP_MS, 0);
        }}
        if (recv_len >= TOTAL_EXPECTED) {{
            char res_j[128];
            snprintf(res_j, sizeof(res_j), "{{\\"arrivedBytes\\":%d}}", recv_len);
            emit_ev("p0", "c0_srv", "net.tcp.recv_complete", "fulfilled", "{{\\"expectedBytes\\":{total_len}}}", res_j);
            uv_close((uv_handle_t*)&peer, on_close);
            uv_close((uv_handle_t*)&client, on_close);
            uv_close((uv_handle_t*)&server, on_close);
        }}
    }} else if (nread < 0) {{
        if (!uv_is_closing((uv_handle_t*)stream)) uv_close((uv_handle_t*)stream, on_close);
    }}
    if (buf->base) free(buf->base);
}}

static void on_write(uv_write_t* req, int status) {{
    int idx = (int)(req - write_reqs);
    writes_done++;
    char arg_j[64], res_j[64];
    snprintf(arg_j, sizeof(arg_j), "{{\\"chunkIndex\\":%d}}", idx);
    snprintf(res_j, sizeof(res_j), "{{\\"status\\":%d}}", status);
    emit_ev("p0", "c0_cli", "net.tcp.write", status == 0 ? "fulfilled" : "rejected", arg_j, res_j);
}}

static void on_connect(uv_connect_t* req, int status) {{
    (void)req;
    emit_ev("p0", "c0_cli", "net.tcp.connect", status == 0 ? "fulfilled" : "rejected", "{{\\"loopback\\":true}}", "{{\\"status\\":0}}");
    for (int i = 0; i < {n}; i++) {{
        uv_buf_t b = uv_buf_init((char*)CHUNKS[i], (unsigned int)strlen(CHUNKS[i]));
        if (USE_TRY_WRITE && i == 0) {{
            int r = uv_try_write((uv_stream_t*)&client, &b, 1);
            if (r == (int)b.len) {{
                emit_ev("p0", "c0_cli", "net.tcp.try_write", "fulfilled", "{{\\"chunkIndex\\":0}}", "{{\\"written\\":true}}");
                continue;
            }}
        }}
        uv_write(&write_reqs[i], (uv_stream_t*)&client, &b, 1, on_write);
    }}
}}

static void on_connection(uv_stream_t* s, int status) {{
    (void)s;
    if (status < 0) return;
    uv_tcp_init(&loop, &peer);
    peer.data = (void*)"c0_srv";
    if (uv_accept((uv_stream_t*)&server, (uv_stream_t*)&peer) == 0) {{
        emit_ev("p0", "c0_srv", "net.tcp.accept", "fulfilled", "{{\\"accepted\\":true}}", "{{\\"status\\":0}}");
        uv_read_start((uv_stream_t*)&peer, alloc_cb, on_peer_read);
    }}
}}

int main(void) {{
    (void)on_resume_timer;
    uv_loop_init(&loop);
    uv_tcp_init(&loop, &server);
    server.data = (void*)"srv0";
    struct sockaddr_in addr;
    uv_ip4_addr("127.0.0.1", 0, &addr);
    uv_tcp_bind(&server, (const struct sockaddr*)&addr, 0);
    uv_listen((uv_stream_t*)&server, 16, on_connection);

    struct sockaddr_storage bound;
    int namelen = sizeof(bound);
    uv_tcp_getsockname(&server, (struct sockaddr*)&bound, &namelen);

    uv_tcp_init(&loop, &client);
    client.data = (void*)"c0_cli";
    uv_tcp_connect(&conn_req, &client, (const struct sockaddr*)&bound, on_connect);

    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, recv_len, 0, 0);
    return rc == 0 ? 0 : 1;
}}
"""


def _c_tcp_close_during_connect(mode: str) -> str:
    """mode in ('close_while_connecting', 'close_reset', 'connect_error_after_write')."""
    if mode == "close_reset":
        return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_tcp_t server, peer, client;
static uv_connect_t conn_req;
static int closed_handles = 0;
static int peer_saw_err = 0;

static void on_close(uv_handle_t* h) {
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{\"closed\":true}", "{\"ok\":true}");
}
static void alloc_cb(uv_handle_t* h, size_t s, uv_buf_t* b) { (void)h; b->base = (char*)malloc(s); b->len = s; }

static void on_peer_read(uv_stream_t* st, ssize_t nread, const uv_buf_t* buf) {
    if (buf->base) free(buf->base);
    if (nread < 0) {
        peer_saw_err = 1;
        emit_ev("p0", "c0_srv", "net.tcp.peer_rst_or_eof", "rejected", "{\"reset\":true}", "{\"closed\":true}");
        uv_close((uv_handle_t*)st, on_close);
        uv_close((uv_handle_t*)&server, on_close);
    }
}

static void on_connect(uv_connect_t* req, int status) {
    (void)req;
    emit_ev("p0", "c0_cli", "net.tcp.connect", status == 0 ? "fulfilled" : "rejected", "{\"loopback\":true}", "{\"status\":0}");
    uv_tcp_close_reset(&client, on_close);
    emit_ev("p0", "c0_cli", "net.tcp.close_reset", "cancelled", "{\"rst\":true}", "{\"code\":\"RST\"}");
}

static void on_connection(uv_stream_t* s, int status) {
    (void)s;
    if (status < 0) return;
    uv_tcp_init(&loop, &peer);
    peer.data = (void*)"c0_srv";
    if (uv_accept((uv_stream_t*)&server, (uv_stream_t*)&peer) == 0) {
        emit_ev("p0", "c0_srv", "net.tcp.accept", "fulfilled", "{\"accepted\":true}", "{\"status\":0}");
        uv_read_start((uv_stream_t*)&peer, alloc_cb, on_peer_read);
    }
}

int main(void) {
    uv_loop_init(&loop);
    uv_tcp_init(&loop, &server);
    server.data = (void*)"srv0";
    struct sockaddr_in addr;
    uv_ip4_addr("127.0.0.1", 0, &addr);
    uv_tcp_bind(&server, (const struct sockaddr*)&addr, 0);
    uv_listen((uv_stream_t*)&server, 8, on_connection);
    struct sockaddr_storage bound;
    int namelen = sizeof(bound);
    uv_tcp_getsockname(&server, (struct sockaddr*)&bound, &namelen);
    uv_tcp_init(&loop, &client);
    client.data = (void*)"c0_cli";
    uv_tcp_connect(&conn_req, &client, (const struct sockaddr*)&bound, on_connect);
    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, 0, 1, 0);
    return (rc == 0 && peer_saw_err) ? 0 : 1;
}
"""
    queue_write = 1 if mode == "connect_error_after_write" else 0
    return _C_PREAMBLE + f"""
static uv_loop_t loop;
static uv_tcp_t server, client;
static uv_connect_t conn_req;
static uv_write_t write_req;
static int closed_handles = 0;
static int cancelled_count = 0;

static void on_close(uv_handle_t* h) {{
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{{\\"closed\\":true}}", "{{\\"ok\\":true}}");
}}

static void on_write(uv_write_t* req, int status) {{
    (void)req;
    if (status == UV_ECANCELED) cancelled_count++;
    emit_ev("p0", "c0_cli", "net.tcp.write", status == UV_ECANCELED ? "cancelled" : "rejected",
            "{{\\"aborted\\":true}}", status == UV_ECANCELED ? "{{\\"code\\":\\"UV_ECANCELED\\"}}" : "{{\\"code\\":\\"ERR\\"}}");
}}

static void on_connect(uv_connect_t* req, int status) {{
    (void)req;
    if (status == UV_ECANCELED) cancelled_count++;
    emit_ev("p0", "c0_cli", "net.tcp.connect", status == UV_ECANCELED ? "cancelled" : "rejected",
            "{{\\"closeDuringConnect\\":true}}", status == UV_ECANCELED ? "{{\\"code\\":\\"UV_ECANCELED\\"}}" : "{{\\"code\\":\\"ERR\\"}}");
    uv_close((uv_handle_t*)&server, on_close);
}}

static void on_connection(uv_stream_t* s, int status) {{ (void)s; (void)status; }}

int main(void) {{
    uv_loop_init(&loop);
    uv_tcp_init(&loop, &server);
    server.data = (void*)"srv0";
    struct sockaddr_in addr;
    uv_ip4_addr("127.0.0.1", 0, &addr);
    uv_tcp_bind(&server, (const struct sockaddr*)&addr, 0);
    uv_listen((uv_stream_t*)&server, 8, on_connection);

    struct sockaddr_storage bound;
    int namelen = sizeof(bound);
    uv_tcp_getsockname(&server, (struct sockaddr*)&bound, &namelen);

    uv_tcp_init(&loop, &client);
    client.data = (void*)"c0_cli";
    uv_tcp_connect(&conn_req, &client, (const struct sockaddr*)&bound, on_connect);
    if ({queue_write}) {{
        static char payload[] = "queued-before-cancel";
        uv_buf_t b = uv_buf_init(payload, (unsigned int)strlen(payload));
        uv_write(&write_req, (uv_stream_t*)&client, &b, 1, on_write);
    }}
    uv_close((uv_handle_t*)&client, on_close);

    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, 0, cancelled_count, 0);
    return (rc == 0 && cancelled_count >= {1 + queue_write}) ? 0 : 1;
}}
"""


def _c_timer_loop_family(mode: str) -> str:
    if mode == "multi_timer":
        return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_timer_t t0, t1, t2;
static int closed_handles = 0;

static void on_close(uv_handle_t* h) {
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{\"closed\":true}", "{\"ok\":true}");
}
static void on_timer(uv_timer_t* t) {
    emit_ev("p0", (const char*)t->data, "uv.timer.fire", "fulfilled", "{\"fired\":true}", "{\"ok\":true}");
    uv_close((uv_handle_t*)t, on_close);
}

int main(void) {
    uv_loop_init(&loop);
    uv_timer_init(&loop, &t0); t0.data = (void*)"t0";
    uv_timer_init(&loop, &t1); t1.data = (void*)"t1";
    uv_timer_init(&loop, &t2); t2.data = (void*)"t2";
    uv_timer_start(&t0, on_timer, 5, 0);
    uv_timer_start(&t1, on_timer, 15, 0);
    uv_timer_start(&t2, on_timer, 25, 0);
    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, 0, 0, 0);
    return rc == 0 ? 0 : 1;
}
"""
    if mode == "timer_again":
        return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_timer_t t0;
static int ticks = 0;
static int closed_handles = 0;

static void on_close(uv_handle_t* h) {
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{\"closed\":true}", "{\"ok\":true}");
}
static void on_timer(uv_timer_t* t) {
    ticks++;
    char aj[64];
    snprintf(aj, sizeof(aj), "{\"tick\":%d}", ticks);
    emit_ev("p0", "t0", "uv.timer.tick", "fulfilled", aj, "{\"ok\":true}");
    if (ticks < 3) {
        uv_timer_again(t);
    } else {
        uv_timer_stop(t);
        uv_close((uv_handle_t*)t, on_close);
    }
}

int main(void) {
    uv_loop_init(&loop);
    uv_timer_init(&loop, &t0); t0.data = (void*)"t0";
    uv_timer_start(&t0, on_timer, 5, 5);
    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, 0, 0, 0);
    return (rc == 0 && ticks == 3) ? 0 : 1;
}
"""
    if mode == "idle_prepare_check":
        return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_idle_t idle_h;
static uv_prepare_t prep_h;
static uv_check_t check_h;
static int closed_handles = 0;

static void on_close(uv_handle_t* h) {
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{\"closed\":true}", "{\"ok\":true}");
}
static void on_idle(uv_idle_t* h) {
    emit_ev("p0", "idle0", "uv.idle.cb", "fulfilled", "{\"phase\":\"idle\"}", "{\"ok\":true}");
    uv_idle_stop(h);
    uv_close((uv_handle_t*)h, on_close);
}
static void on_prepare(uv_prepare_t* h) {
    emit_ev("p0", "prep0", "uv.prepare.cb", "fulfilled", "{\"phase\":\"prepare\"}", "{\"ok\":true}");
    uv_prepare_stop(h);
    uv_close((uv_handle_t*)h, on_close);
}
static void on_check(uv_check_t* h) {
    emit_ev("p0", "check0", "uv.check.cb", "fulfilled", "{\"phase\":\"check\"}", "{\"ok\":true}");
    uv_check_stop(h);
    uv_close((uv_handle_t*)h, on_close);
}

int main(void) {
    uv_loop_init(&loop);
    uv_idle_init(&loop, &idle_h); idle_h.data = (void*)"idle0";
    uv_prepare_init(&loop, &prep_h); prep_h.data = (void*)"prep0";
    uv_check_init(&loop, &check_h); check_h.data = (void*)"check0";
    uv_idle_start(&idle_h, on_idle);
    uv_prepare_start(&prep_h, on_prepare);
    uv_check_start(&check_h, on_check);
    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, 0, 0, 0);
    return rc == 0 ? 0 : 1;
}
"""
    # loop_close_ebusy_repair
    return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_timer_t t0, t1;
static int closed_handles = 0;

static void on_close(uv_handle_t* h) {
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{\"closed\":true}", "{\"ok\":true}");
}
static void on_t0(uv_timer_t* t) {
    emit_ev("p0", "t0", "uv.timer.fire", "fulfilled", "{\"stopPeer\":true}", "{\"ok\":true}");
    uv_timer_stop(&t1);
    emit_ev("p0", "t1", "uv.timer.cancel", "cancelled", "{\"stopped\":true}", "{\"code\":\"STOPPED\"}");
    uv_close((uv_handle_t*)t, on_close);
    uv_close((uv_handle_t*)&t1, on_close);
}
static void on_t1(uv_timer_t* t) { (void)t; }

int main(void) {
    uv_loop_init(&loop);
    uv_timer_init(&loop, &t0); t0.data = (void*)"t0";
    uv_timer_init(&loop, &t1); t1.data = (void*)"t1";
    uv_timer_start(&t0, on_t0, 5, 0);
    uv_timer_start(&t1, on_t1, 5000, 0);
    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, 0, 1, 0);
    return rc == 0 ? 0 : 1;
}
"""


def _c_threadpool_family(mode: str) -> str:
    if mode == "work_cancel":
        return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_work_t w0, w1, w2;
static int cancelled_count = 0;

static void work_cb(uv_work_t* req) {
    if (req == &w0) uv_sleep(40);
}
static void after_work_cb(uv_work_t* req, int status) {
    const char* hid = (req == &w0) ? "w0" : ((req == &w1) ? "w1" : "w2");
    if (status == UV_ECANCELED) cancelled_count++;
    emit_ev("p0", hid, "uv.work.after",
            status == UV_ECANCELED ? "cancelled" : "fulfilled",
            "{\"pool\":true}",
            status == UV_ECANCELED ? "{\"code\":\"UV_ECANCELED\"}" : "{\"status\":0}");
}

int main(void) {
    setenv("UV_THREADPOOL_SIZE", "1", 1);
    uv_loop_init(&loop);
    uv_queue_work(&loop, &w0, work_cb, after_work_cb);
    uv_queue_work(&loop, &w1, work_cb, after_work_cb);
    uv_queue_work(&loop, &w2, work_cb, after_work_cb);
    uv_cancel((uv_req_t*)&w1);
    uv_cancel((uv_req_t*)&w2);
    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, 0, 0, cancelled_count, 0);
    return (rc == 0 && cancelled_count == 2) ? 0 : 1;
}
"""
    if mode == "work_parallel":
        return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_work_t reqs[3];
static int results[3];

static void work_cb(uv_work_t* req) {
    int idx = (int)(req - reqs);
    int acc = 17;
    for (int i = 1; i <= 100 + idx * 10; i++) acc = (acc * 31 + i) & 0xffff;
    results[idx] = acc;
}
static void after_cb(uv_work_t* req, int status) {
    int idx = (int)(req - reqs);
    char hid[16], aj[64], rj[64];
    snprintf(hid, sizeof(hid), "w%d", idx);
    snprintf(aj, sizeof(aj), "{\"job\":%d}", idx);
    snprintf(rj, sizeof(rj), "{\"checksum\":%d}", results[idx]);
    emit_ev("p0", hid, "uv.work.after", status == 0 ? "fulfilled" : "rejected", aj, rj);
}

int main(void) {
    uv_loop_init(&loop);
    for (int i = 0; i < 3; i++) uv_queue_work(&loop, &reqs[i], work_cb, after_cb);
    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, 0, 0, 0, 0);
    return rc == 0 ? 0 : 1;
}
"""
    # async_wakeup
    return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_async_t async_h;
static uv_thread_t worker_tid;
static int closed_handles = 0;

static void on_close(uv_handle_t* h) {
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{\"closed\":true}", "{\"ok\":true}");
}
static void worker_fn(void* arg) {
    (void)arg;
    uv_sleep(10);
    emit_ev("p1", "async0", "uv.async.send", "fulfilled", "{\"fromWorker\":true}", "{\"sent\":true}");
    uv_async_send(&async_h);
}
static void on_async(uv_async_t* h) {
    emit_ev("p0", "async0", "uv.async.cb", "fulfilled", "{\"woken\":true}", "{\"ok\":true}");
    uv_close((uv_handle_t*)h, on_close);
}

int main(void) {
    uv_loop_init(&loop);
    uv_async_init(&loop, &async_h, on_async);
    async_h.data = (void*)"async0";
    uv_thread_create(&worker_tid, worker_fn, NULL);
    uv_run(&loop, UV_RUN_DEFAULT);
    uv_thread_join(&worker_tid);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, 0, 0, 0);
    return rc == 0 ? 0 : 1;
}
"""


def _c_pipe_family(mode: str) -> str:
    if mode == "pipe_connect_error":
        return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_pipe_t cli;
static uv_connect_t req;
static int closed_handles = 0;

static void on_close(uv_handle_t* h) {
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{\"closed\":true}", "{\"ok\":true}");
}
static void on_connect(uv_connect_t* r, int status) {
    (void)r;
    emit_ev("p0", "pipe0", "net.pipe.connect", status == UV_ENOENT ? "rejected" : "fulfilled",
            "{\"missingPath\":true}", status == UV_ENOENT ? "{\"code\":\"UV_ENOENT\"}" : "{\"code\":\"OTHER\"}");
    uv_close((uv_handle_t*)&cli, on_close);
}

int main(void) {
    uv_loop_init(&loop);
    uv_pipe_init(&loop, &cli, 0);
    cli.data = (void*)"pipe0";
    uv_pipe_connect(&req, &cli, "./definitely_missing_uv_sock_44a.sock", on_connect);
    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, 0, 0, 0);
    return rc == 0 ? 0 : 1;
}
"""
    n_clients = 2 if mode == "pipe_multi" else 1
    msg = "pipe-frame-data"
    expected_total = len(msg) * n_clients
    return _C_PREAMBLE + f"""
static uv_loop_t loop;
static uv_pipe_t server, peers[{n_clients}], clients[{n_clients}];
static uv_connect_t creqs[{n_clients}];
static uv_write_t wreqs[{n_clients}];
static const char* SOCK_PATH = "./w44a_uv.sock";
static const char* MSG = "{msg}";
static int accepted = 0;
static int arrived = 0;
static int closed_handles = 0;

static void on_close(uv_handle_t* h) {{
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{{\\"closed\\":true}}", "{{\\"ok\\":true}}");
}}
static void alloc_cb(uv_handle_t* h, size_t s, uv_buf_t* b) {{ (void)h; b->base = (char*)malloc(s); b->len = s; }}

static void on_read(uv_stream_t* st, ssize_t nread, const uv_buf_t* buf) {{
    if (nread > 0) {{
        arrived += (int)nread;
        if (arrived >= {expected_total}) {{
            char rj[64];
            snprintf(rj, sizeof(rj), "{{\\"arrivedBytes\\":%d}}", arrived);
            emit_ev("p0", "srv0", "net.pipe.recv_complete", "fulfilled", "{{\\"clients\\":{n_clients}}}", rj);
            for (int i = 0; i < {n_clients}; i++) {{
                if (!uv_is_closing((uv_handle_t*)&peers[i])) uv_close((uv_handle_t*)&peers[i], on_close);
                if (!uv_is_closing((uv_handle_t*)&clients[i])) uv_close((uv_handle_t*)&clients[i], on_close);
            }}
            if (!uv_is_closing((uv_handle_t*)&server)) uv_close((uv_handle_t*)&server, on_close);
        }}
    }} else if (nread < 0) {{
        if (!uv_is_closing((uv_handle_t*)st)) uv_close((uv_handle_t*)st, on_close);
    }}
    if (buf->base) free(buf->base);
}}

static void on_write(uv_write_t* r, int status) {{
    int idx = (int)(r - wreqs);
    char hid[16]; snprintf(hid, sizeof(hid), "c%d", idx);
    emit_ev("p0", hid, "net.pipe.write", status == 0 ? "fulfilled" : "rejected", "{{\\"len\\":{len(msg)}}}", "{{\\"status\\":0}}");
}}

static void on_connect(uv_connect_t* r, int status) {{
    int idx = (int)(r - creqs);
    char hid[16]; snprintf(hid, sizeof(hid), "c%d", idx);
    emit_ev("p0", hid, "net.pipe.connect", status == 0 ? "fulfilled" : "rejected", "{{\\"unix\\":true}}", "{{\\"status\\":0}}");
    uv_buf_t b = uv_buf_init((char*)MSG, (unsigned int)strlen(MSG));
    uv_write(&wreqs[idx], (uv_stream_t*)&clients[idx], &b, 1, on_write);
}}

static void on_conn(uv_stream_t* s, int status) {{
    (void)s;
    if (status < 0 || accepted >= {n_clients}) return;
    int idx = accepted++;
    uv_pipe_init(&loop, &peers[idx], 0);
    static const char* PNAMES[2] = {{"p_srv0", "p_srv1"}};
    peers[idx].data = (void*)PNAMES[idx];
    if (uv_accept((uv_stream_t*)&server, (uv_stream_t*)&peers[idx]) == 0) {{
        emit_ev("p0", PNAMES[idx], "net.pipe.accept", "fulfilled", "{{\\"accepted\\":true}}", "{{\\"status\\":0}}");
        uv_read_start((uv_stream_t*)&peers[idx], alloc_cb, on_read);
    }}
}}

int main(void) {{
    unlink(SOCK_PATH);
    uv_loop_init(&loop);
    uv_pipe_init(&loop, &server, 0); server.data = (void*)"srv0";
    uv_pipe_bind(&server, SOCK_PATH);
    uv_listen((uv_stream_t*)&server, 8, on_conn);
    static const char* CNAMES[2] = {{"c0", "c1"}};
    for (int i = 0; i < {n_clients}; i++) {{
        uv_pipe_init(&loop, &clients[i], 0);
        clients[i].data = (void*)CNAMES[i];
        uv_pipe_connect(&creqs[i], &clients[i], SOCK_PATH, on_connect);
    }}
    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    unlink(SOCK_PATH);
    emit_summary(rc, closed_handles, arrived, 0, 0);
    return rc == 0 ? 0 : 1;
}}
"""


def _c_udp_and_fs_family(mode: str) -> str:
    if mode == "async_fs":
        return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_fs_t open_req, write_req, read_req, close_req, unlink_req;
static uv_file fd_handle;
static const char* PAYLOAD = "libuv-async-fs-payload-44a";
static char read_buf[128];
static int arrived = 0;

static void on_unlink(uv_fs_t* req) {
    emit_ev("p0", "fs0", "fs.unlink", req->result == 0 ? "fulfilled" : "rejected", "{\"path\":\"uv_test.dat\"}", "{\"ok\":true}");
    uv_fs_req_cleanup(req);
}
static void on_close(uv_fs_t* req) {
    emit_ev("p0", "fs0", "fs.close", req->result == 0 ? "fulfilled" : "rejected", "{\"path\":\"uv_test.dat\"}", "{\"ok\":true}");
    uv_fs_req_cleanup(req);
    uv_fs_unlink(&loop, &unlink_req, "uv_test.dat", on_unlink);
}
static void on_read(uv_fs_t* req) {
    arrived = (int)req->result;
    char rj[64]; snprintf(rj, sizeof(rj), "{\"bytesRead\":%d}", arrived);
    emit_ev("p0", "fs0", "fs.read", arrived > 0 ? "fulfilled" : "rejected", "{\"path\":\"uv_test.dat\"}", rj);
    uv_fs_req_cleanup(req);
    uv_fs_close(&loop, &close_req, fd_handle, on_close);
}
static void on_write(uv_fs_t* req) {
    char rj[64]; snprintf(rj, sizeof(rj), "{\"bytesWritten\":%d}", (int)req->result);
    emit_ev("p0", "fs0", "fs.write", req->result > 0 ? "fulfilled" : "rejected", "{\"path\":\"uv_test.dat\"}", rj);
    uv_fs_req_cleanup(req);
    uv_buf_t b = uv_buf_init(read_buf, (unsigned int)sizeof(read_buf));
    uv_fs_read(&loop, &read_req, fd_handle, &b, 1, 0, on_read);
}
static void on_open(uv_fs_t* req) {
    fd_handle = (uv_file)req->result;
    emit_ev("p0", "fs0", "fs.open", fd_handle >= 0 ? "fulfilled" : "rejected", "{\"path\":\"uv_test.dat\"}", "{\"opened\":true}");
    uv_fs_req_cleanup(req);
    uv_buf_t b = uv_buf_init((char*)PAYLOAD, (unsigned int)strlen(PAYLOAD));
    uv_fs_write(&loop, &write_req, fd_handle, &b, 1, 0, on_write);
}

int main(void) {
    uv_loop_init(&loop);
    uv_fs_open(&loop, &open_req, "uv_test.dat", UV_FS_O_CREAT | UV_FS_O_RDWR | UV_FS_O_TRUNC, 0644, on_open);
    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, 0, arrived, 0, 0);
    return (rc == 0 && arrived == (int)strlen(PAYLOAD)) ? 0 : 1;
}
"""
    use_try = 1 if mode == "udp_try_send" else 0
    n_dgrams = 1 if use_try else 3
    dgram = "udp-pkt-44a"
    total_b = len(dgram) * n_dgrams
    return _C_PREAMBLE + f"""
static uv_loop_t loop;
static uv_udp_t recv_h, send_h;
static uv_udp_send_t sreqs[{n_dgrams}];
static const char* DGRAM = "{dgram}";
static int arrived = 0;
static int closed_handles = 0;

static void on_close(uv_handle_t* h) {{
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{{\\"closed\\":true}}", "{{\\"ok\\":true}}");
}}
static void alloc_cb(uv_handle_t* h, size_t s, uv_buf_t* b) {{ (void)h; b->base = (char*)malloc(s); b->len = s; }}
static void on_send(uv_udp_send_t* r, int status) {{
    (void)r;
    emit_ev("p0", "udp_tx", "net.udp.send", status == 0 ? "fulfilled" : "rejected", "{{\\"len\\":{len(dgram)}}}", "{{\\"status\\":0}}");
}}
static void on_recv(uv_udp_t* h, ssize_t nread, const uv_buf_t* buf, const struct sockaddr* addr, unsigned flags) {{
    (void)h; (void)addr; (void)flags;
    if (nread > 0) {{
        arrived += (int)nread;
        if (arrived >= {total_b}) {{
            char rj[64]; snprintf(rj, sizeof(rj), "{{\\"arrivedBytes\\":%d}}", arrived);
            emit_ev("p0", "udp_rx", "net.udp.recv_complete", "fulfilled", "{{\\"datagrams\\":{n_dgrams}}}", rj);
            uv_udp_recv_stop(&recv_h);
            uv_close((uv_handle_t*)&recv_h, on_close);
            uv_close((uv_handle_t*)&send_h, on_close);
        }}
    }}
    if (buf->base) free(buf->base);
}}

int main(void) {{
    uv_loop_init(&loop);
    uv_udp_init(&loop, &recv_h); recv_h.data = (void*)"udp_rx";
    uv_udp_init(&loop, &send_h); send_h.data = (void*)"udp_tx";
    struct sockaddr_in addr;
    uv_ip4_addr("127.0.0.1", 0, &addr);
    uv_udp_bind(&recv_h, (const struct sockaddr*)&addr, 0);
    uv_udp_recv_start(&recv_h, alloc_cb, on_recv);
    struct sockaddr_storage dst;
    int namelen = sizeof(dst);
    uv_udp_getsockname(&recv_h, (struct sockaddr*)&dst, &namelen);
    for (int i = 0; i < {n_dgrams}; i++) {{
        uv_buf_t b = uv_buf_init((char*)DGRAM, (unsigned int)strlen(DGRAM));
        if ({use_try}) {{
            int r = uv_udp_try_send(&send_h, &b, 1, (const struct sockaddr*)&dst);
            if (r > 0) {{
                emit_ev("p0", "udp_tx", "net.udp.try_send", "fulfilled", "{{\\"len\\":{len(dgram)}}}", "{{\\"sent\\":true}}");
                continue;
            }}
        }}
        uv_udp_send(&sreqs[i], &send_h, &b, 1, (const struct sockaddr*)&dst, on_send);
    }}
    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, arrived, 0, 0);
    return rc == 0 ? 0 : 1;
}}
"""


# ---------------------------------------------------------------------------
# EVAL HELD-OUT FAMILY 7: tcp_half_closed_shutdown (3 tasks)
# ---------------------------------------------------------------------------

def _c_tcp_half_closed_shutdown(mode: str) -> str:
    if mode == "shutdown_eof":
        return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_tcp_t server, peer, client;
static uv_connect_t conn_req;
static uv_write_t cli_wreq, srv_wreq;
static uv_shutdown_t cli_sreq, srv_sreq;
static const char* REQ_MSG = "HALF-CLOSE-REQ";
static const char* REP_MSG = "HALF-CLOSE-REPLY-AFTER-FIN";
static int srv_bytes = 0, cli_bytes = 0, closed_handles = 0;

static void on_close(uv_handle_t* h) {
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{\"closed\":true}", "{\"ok\":true}");
}
static void alloc_cb(uv_handle_t* h, size_t s, uv_buf_t* b) { (void)h; b->base = (char*)malloc(s); b->len = s; }

static void on_srv_shutdown(uv_shutdown_t* r, int status) {
    (void)r;
    emit_ev("p0", "c0_srv", "net.tcp.shutdown", status == 0 ? "fulfilled" : "rejected", "{\"half\":\"server_tx\"}", "{\"status\":0}");
    uv_close((uv_handle_t*)&peer, on_close);
    uv_close((uv_handle_t*)&server, on_close);
}
static void on_srv_write(uv_write_t* r, int status) {
    (void)r;
    emit_ev("p0", "c0_srv", "net.tcp.write_after_peer_eof", status == 0 ? "fulfilled" : "rejected", "{\"len\":26}", "{\"status\":0}");
    uv_shutdown(&srv_sreq, (uv_stream_t*)&peer, on_srv_shutdown);
}
static void on_peer_read(uv_stream_t* st, ssize_t nread, const uv_buf_t* buf) {
    (void)st;
    if (nread > 0) {
        srv_bytes += (int)nread;
    } else if (nread == UV_EOF) {
        char rj[64]; snprintf(rj, sizeof(rj), "{\"reqBytes\":%d}", srv_bytes);
        emit_ev("p0", "c0_srv", "net.tcp.eof", "fulfilled", "{\"peerFin\":true}", rj);
        uv_buf_t b = uv_buf_init((char*)REP_MSG, (unsigned int)strlen(REP_MSG));
        uv_write(&srv_wreq, (uv_stream_t*)&peer, &b, 1, on_srv_write);
    }
    if (buf->base) free(buf->base);
}
static void on_cli_read(uv_stream_t* st, ssize_t nread, const uv_buf_t* buf) {
    (void)st;
    if (nread > 0) {
        cli_bytes += (int)nread;
    } else if (nread == UV_EOF) {
        char rj[64]; snprintf(rj, sizeof(rj), "{\"replyBytes\":%d}", cli_bytes);
        emit_ev("p0", "c0_cli", "net.tcp.eof", "fulfilled", "{\"serverFin\":true}", rj);
        uv_close((uv_handle_t*)&client, on_close);
    }
    if (buf->base) free(buf->base);
}
static void on_cli_shutdown(uv_shutdown_t* r, int status) {
    (void)r;
    emit_ev("p0", "c0_cli", "net.tcp.shutdown", status == 0 ? "fulfilled" : "rejected", "{\"half\":\"client_tx\"}", "{\"status\":0}");
}
static void on_cli_write(uv_write_t* r, int status) {
    (void)r;
    emit_ev("p0", "c0_cli", "net.tcp.write", status == 0 ? "fulfilled" : "rejected", "{\"len\":14}", "{\"status\":0}");
    uv_shutdown(&cli_sreq, (uv_stream_t*)&client, on_cli_shutdown);
}
static void on_connect(uv_connect_t* r, int status) {
    (void)r;
    emit_ev("p0", "c0_cli", "net.tcp.connect", status == 0 ? "fulfilled" : "rejected", "{\"loopback\":true}", "{\"status\":0}");
    uv_read_start((uv_stream_t*)&client, alloc_cb, on_cli_read);
    uv_buf_t b = uv_buf_init((char*)REQ_MSG, (unsigned int)strlen(REQ_MSG));
    uv_write(&cli_wreq, (uv_stream_t*)&client, &b, 1, on_cli_write);
}
static void on_conn(uv_stream_t* s, int status) {
    (void)s;
    if (status < 0) return;
    uv_tcp_init(&loop, &peer); peer.data = (void*)"c0_srv";
    if (uv_accept((uv_stream_t*)&server, (uv_stream_t*)&peer) == 0) {
        emit_ev("p0", "c0_srv", "net.tcp.accept", "fulfilled", "{\"accepted\":true}", "{\"status\":0}");
        uv_read_start((uv_stream_t*)&peer, alloc_cb, on_peer_read);
    }
}

int main(void) {
    uv_loop_init(&loop);
    uv_tcp_init(&loop, &server); server.data = (void*)"srv0";
    struct sockaddr_in addr;
    uv_ip4_addr("127.0.0.1", 0, &addr);
    uv_tcp_bind(&server, (const struct sockaddr*)&addr, 0);
    uv_listen((uv_stream_t*)&server, 8, on_conn);
    struct sockaddr_storage bound; int namelen = sizeof(bound);
    uv_tcp_getsockname(&server, (struct sockaddr*)&bound, &namelen);
    uv_tcp_init(&loop, &client); client.data = (void*)"c0_cli";
    uv_tcp_connect(&conn_req, &client, (const struct sockaddr*)&bound, on_connect);
    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, srv_bytes + cli_bytes, 0, 0);
    return (rc == 0 && srv_bytes == 14 && cli_bytes == 26) ? 0 : 1;
}
"""
    if mode == "shutdown_after_write":
        return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_tcp_t server, peer, client;
static uv_connect_t conn_req;
static uv_write_t wreqs[3];
static uv_shutdown_t sreq;
static const char* PARTS[3] = {"part-one|", "part-two|", "part-three"};
static int arrived = 0, closed_handles = 0;

static void on_close(uv_handle_t* h) {
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{\"closed\":true}", "{\"ok\":true}");
}
static void alloc_cb(uv_handle_t* h, size_t s, uv_buf_t* b) { (void)h; b->base = (char*)malloc(s); b->len = s; }

static void on_peer_read(uv_stream_t* st, ssize_t nread, const uv_buf_t* buf) {
    if (nread > 0) arrived += (int)nread;
    else if (nread == UV_EOF) {
        char rj[64]; snprintf(rj, sizeof(rj), "{\"arrivedBytes\":%d}", arrived);
        emit_ev("p0", "c0_srv", "net.tcp.eof", "fulfilled", "{\"afterQueuedWrites\":true}", rj);
        uv_close((uv_handle_t*)st, on_close);
        uv_close((uv_handle_t*)&server, on_close);
    }
    if (buf->base) free(buf->base);
}
static void on_write(uv_write_t* r, int status) {
    int idx = (int)(r - wreqs);
    char aj[48]; snprintf(aj, sizeof(aj), "{\"chunk\":%d}", idx);
    emit_ev("p0", "c0_cli", "net.tcp.write", status == 0 ? "fulfilled" : "rejected", aj, "{\"status\":0}");
}
static void on_shutdown(uv_shutdown_t* r, int status) {
    (void)r;
    emit_ev("p0", "c0_cli", "net.tcp.shutdown", status == 0 ? "fulfilled" : "rejected", "{\"afterAllWrites\":true}", "{\"status\":0}");
    uv_close((uv_handle_t*)&client, on_close);
}
static void on_connect(uv_connect_t* r, int status) {
    (void)r;
    emit_ev("p0", "c0_cli", "net.tcp.connect", status == 0 ? "fulfilled" : "rejected", "{\"loopback\":true}", "{\"status\":0}");
    for (int i = 0; i < 3; i++) {
        uv_buf_t b = uv_buf_init((char*)PARTS[i], (unsigned int)strlen(PARTS[i]));
        uv_write(&wreqs[i], (uv_stream_t*)&client, &b, 1, on_write);
    }
    uv_shutdown(&sreq, (uv_stream_t*)&client, on_shutdown);
}
static void on_conn(uv_stream_t* s, int status) {
    (void)s; if (status < 0) return;
    uv_tcp_init(&loop, &peer); peer.data = (void*)"c0_srv";
    if (uv_accept((uv_stream_t*)&server, (uv_stream_t*)&peer) == 0) {
        emit_ev("p0", "c0_srv", "net.tcp.accept", "fulfilled", "{\"accepted\":true}", "{\"status\":0}");
        uv_read_start((uv_stream_t*)&peer, alloc_cb, on_peer_read);
    }
}

int main(void) {
    uv_loop_init(&loop);
    uv_tcp_init(&loop, &server); server.data = (void*)"srv0";
    struct sockaddr_in addr; uv_ip4_addr("127.0.0.1", 0, &addr);
    uv_tcp_bind(&server, (const struct sockaddr*)&addr, 0);
    uv_listen((uv_stream_t*)&server, 8, on_conn);
    struct sockaddr_storage bound; int namelen = sizeof(bound);
    uv_tcp_getsockname(&server, (struct sockaddr*)&bound, &namelen);
    uv_tcp_init(&loop, &client); client.data = (void*)"c0_cli";
    uv_tcp_connect(&conn_req, &client, (const struct sockaddr*)&bound, on_connect);
    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, arrived, 0, 0);
    return (rc == 0 && arrived == 28) ? 0 : 1;
}
"""
    # not_writable_after_shutdown
    return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_tcp_t server, peer, client;
static uv_connect_t conn_req;
static uv_shutdown_t sreq;
static uv_write_t bad_wreq;
static int closed_handles = 0;

static void on_close(uv_handle_t* h) {
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{\"closed\":true}", "{\"ok\":true}");
}
static void alloc_cb(uv_handle_t* h, size_t s, uv_buf_t* b) { (void)h; b->base = (char*)malloc(s); b->len = s; }
static void on_peer_read(uv_stream_t* st, ssize_t nread, const uv_buf_t* buf) {
    if (nread == UV_EOF) {
        emit_ev("p0", "c0_srv", "net.tcp.eof", "fulfilled", "{\"peerFin\":true}", "{\"ok\":true}");
        uv_close((uv_handle_t*)st, on_close);
        uv_close((uv_handle_t*)&server, on_close);
    }
    if (buf->base) free(buf->base);
}
static void on_bad_write(uv_write_t* r, int status) { (void)r; (void)status; }
static void on_shutdown(uv_shutdown_t* r, int status) {
    (void)r;
    emit_ev("p0", "c0_cli", "net.tcp.shutdown", status == 0 ? "fulfilled" : "rejected", "{\"half\":\"tx\"}", "{\"status\":0}");
    static char msg[] = "illegal-after-shutdown";
    uv_buf_t b = uv_buf_init(msg, (unsigned int)strlen(msg));
    int wrc = uv_write(&bad_wreq, (uv_stream_t*)&client, &b, 1, on_bad_write);
    emit_ev("p0", "c0_cli", "net.tcp.write_after_shutdown",
            wrc != 0 ? "rejected" : "fulfilled",
            "{\"writable\":false}",
            wrc != 0 ? "{\"code\":\"UV_EPIPE\"}" : "{\"code\":\"UNEXPECTED_OK\"}");
    uv_close((uv_handle_t*)&client, on_close);
}
static void on_connect(uv_connect_t* r, int status) {
    (void)r;
    emit_ev("p0", "c0_cli", "net.tcp.connect", status == 0 ? "fulfilled" : "rejected", "{\"loopback\":true}", "{\"status\":0}");
    uv_shutdown(&sreq, (uv_stream_t*)&client, on_shutdown);
}
static void on_conn(uv_stream_t* s, int status) {
    (void)s; if (status < 0) return;
    uv_tcp_init(&loop, &peer); peer.data = (void*)"c0_srv";
    if (uv_accept((uv_stream_t*)&server, (uv_stream_t*)&peer) == 0) {
        emit_ev("p0", "c0_srv", "net.tcp.accept", "fulfilled", "{\"accepted\":true}", "{\"status\":0}");
        uv_read_start((uv_stream_t*)&peer, alloc_cb, on_peer_read);
    }
}

int main(void) {
    uv_loop_init(&loop);
    uv_tcp_init(&loop, &server); server.data = (void*)"srv0";
    struct sockaddr_in addr; uv_ip4_addr("127.0.0.1", 0, &addr);
    uv_tcp_bind(&server, (const struct sockaddr*)&addr, 0);
    uv_listen((uv_stream_t*)&server, 8, on_conn);
    struct sockaddr_storage bound; int namelen = sizeof(bound);
    uv_tcp_getsockname(&server, (struct sockaddr*)&bound, &namelen);
    uv_tcp_init(&loop, &client); client.data = (void*)"c0_cli";
    uv_tcp_connect(&conn_req, &client, (const struct sockaddr*)&bound, on_connect);
    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, 0, 0, 0);
    return rc == 0 ? 0 : 1;
}
"""


# ---------------------------------------------------------------------------
# EVAL HELD-OUT FAMILY 8: spawn_child_pipe_eof (2 tasks)
# ---------------------------------------------------------------------------

def _c_spawn_child_pipe(mode: str) -> str:
    if mode == "spawn_stdout_eof":
        return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_process_t child_proc;
static uv_pipe_t stdout_pipe;
static int arrived = 0, closed_handles = 0, child_exit = -1;

static void on_close(uv_handle_t* h) {
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{\"closed\":true}", "{\"ok\":true}");
}
static void alloc_cb(uv_handle_t* h, size_t s, uv_buf_t* b) { (void)h; b->base = (char*)malloc(s); b->len = s; }
static void on_read(uv_stream_t* st, ssize_t nread, const uv_buf_t* buf) {
    if (nread > 0) arrived += (int)nread;
    else if (nread == UV_EOF) {
        char rj[64]; snprintf(rj, sizeof(rj), "{\"arrivedBytes\":%d}", arrived);
        emit_ev("p0", "pipe_out", "proc.pipe.eof", "fulfilled", "{\"stream\":\"stdout\"}", rj);
        uv_close((uv_handle_t*)st, on_close);
    }
    if (buf->base) free(buf->base);
}
static void on_child_exit(uv_process_t* proc, int64_t exit_status, int term_signal) {
    child_exit = (int)exit_status;
    char rj[64]; snprintf(rj, sizeof(rj), "{\"exitCode\":%lld,\"signal\":%d}", (long long)exit_status, term_signal);
    emit_ev("p1", "proc1", "proc.exit", exit_status == 0 ? "fulfilled" : "rejected", "{\"child\":\"p1\"}", rj);
    uv_close((uv_handle_t*)proc, on_close);
}

int main(void) {
    uv_loop_init(&loop);
    uv_pipe_init(&loop, &stdout_pipe, 0); stdout_pipe.data = (void*)"pipe_out";
    uv_stdio_container_t stdio[3];
    stdio[0].flags = UV_IGNORE;
    stdio[1].flags = UV_CREATE_PIPE | UV_WRITABLE_PIPE;
    stdio[1].data.stream = (uv_stream_t*)&stdout_pipe;
    stdio[2].flags = UV_IGNORE;

    char* args[] = {"/bin/sh", "-c", "printf 'alpha-line\\nbeta-line\\n'", NULL};
    uv_process_options_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.file = args[0];
    opts.args = args;
    opts.exit_cb = on_child_exit;
    opts.stdio_count = 3;
    opts.stdio = stdio;

    child_proc.data = (void*)"proc1";
    int s = uv_spawn(&loop, &child_proc, &opts);
    emit_ev("p0", "proc1", "proc.spawn", s == 0 ? "fulfilled" : "rejected", "{\"child\":\"p1\"}", "{\"spawned\":true}");
    uv_read_start((uv_stream_t*)&stdout_pipe, alloc_cb, on_read);

    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, arrived, 0, child_exit);
    return (rc == 0 && child_exit == 0 && arrived == 21) ? 0 : 1;
}
"""
    # stdio_over_pipes (bidirectional stdin shutdown -> cat stdout echo -> EOF -> exit)
    return _C_PREAMBLE + r"""
static uv_loop_t loop;
static uv_process_t child_proc;
static uv_pipe_t stdin_pipe, stdout_pipe;
static uv_write_t wreq;
static uv_shutdown_t sreq;
static const char* MSG = "uv-stdio-pipe-roundtrip-44a\n";
static int arrived = 0, closed_handles = 0, child_exit = -1;

static void on_close(uv_handle_t* h) {
    closed_handles++;
    emit_ev("p0", (const char*)h->data, "uv.handle.close", "fulfilled", "{\"closed\":true}", "{\"ok\":true}");
}
static void alloc_cb(uv_handle_t* h, size_t s, uv_buf_t* b) { (void)h; b->base = (char*)malloc(s); b->len = s; }
static void on_stdin_shutdown(uv_shutdown_t* r, int status) {
    (void)r;
    emit_ev("p0", "pipe_in", "proc.pipe.shutdown", status == 0 ? "fulfilled" : "rejected", "{\"stream\":\"stdin\"}", "{\"status\":0}");
    uv_close((uv_handle_t*)&stdin_pipe, on_close);
}
static void on_stdin_write(uv_write_t* r, int status) {
    (void)r;
    emit_ev("p0", "pipe_in", "proc.pipe.write", status == 0 ? "fulfilled" : "rejected", "{\"len\":28}", "{\"status\":0}");
    uv_shutdown(&sreq, (uv_stream_t*)&stdin_pipe, on_stdin_shutdown);
}
static void on_stdout_read(uv_stream_t* st, ssize_t nread, const uv_buf_t* buf) {
    if (nread > 0) arrived += (int)nread;
    else if (nread == UV_EOF) {
        char rj[64]; snprintf(rj, sizeof(rj), "{\"arrivedBytes\":%d}", arrived);
        emit_ev("p0", "pipe_out", "proc.pipe.eof", "fulfilled", "{\"stream\":\"stdout\"}", rj);
        uv_close((uv_handle_t*)st, on_close);
    }
    if (buf->base) free(buf->base);
}
static void on_child_exit(uv_process_t* proc, int64_t exit_status, int term_signal) {
    child_exit = (int)exit_status;
    char rj[64]; snprintf(rj, sizeof(rj), "{\"exitCode\":%lld,\"signal\":%d}", (long long)exit_status, term_signal);
    emit_ev("p1", "proc1", "proc.exit", exit_status == 0 ? "fulfilled" : "rejected", "{\"child\":\"p1\"}", rj);
    uv_close((uv_handle_t*)proc, on_close);
}

int main(void) {
    uv_loop_init(&loop);
    uv_pipe_init(&loop, &stdin_pipe, 0); stdin_pipe.data = (void*)"pipe_in";
    uv_pipe_init(&loop, &stdout_pipe, 0); stdout_pipe.data = (void*)"pipe_out";
    uv_stdio_container_t stdio[3];
    stdio[0].flags = UV_CREATE_PIPE | UV_READABLE_PIPE;
    stdio[0].data.stream = (uv_stream_t*)&stdin_pipe;
    stdio[1].flags = UV_CREATE_PIPE | UV_WRITABLE_PIPE;
    stdio[1].data.stream = (uv_stream_t*)&stdout_pipe;
    stdio[2].flags = UV_IGNORE;

    char* args[] = {"/bin/cat", NULL};
    uv_process_options_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.file = args[0];
    opts.args = args;
    opts.exit_cb = on_child_exit;
    opts.stdio_count = 3;
    opts.stdio = stdio;

    child_proc.data = (void*)"proc1";
    int s = uv_spawn(&loop, &child_proc, &opts);
    emit_ev("p0", "proc1", "proc.spawn", s == 0 ? "fulfilled" : "rejected", "{\"child\":\"p1\"}", "{\"spawned\":true}");
    uv_read_start((uv_stream_t*)&stdout_pipe, alloc_cb, on_stdout_read);
    uv_buf_t b = uv_buf_init((char*)MSG, (unsigned int)strlen(MSG));
    uv_write(&wreq, (uv_stream_t*)&stdin_pipe, &b, 1, on_stdin_write);

    uv_run(&loop, UV_RUN_DEFAULT);
    int rc = uv_loop_close(&loop);
    emit_summary(rc, closed_handles, arrived, 0, child_exit);
    return (rc == 0 && child_exit == 0 && arrived == 28) ? 0 : 1;
}
"""


# ---------------------------------------------------------------------------
# Task catalog: 20 train (6 families) + 5 eval (2 completely held-out families)
# ---------------------------------------------------------------------------

def _specs_44a() -> list[dict[str, Any]]:
    return [
        # ---- TRAIN FAMILY 1: tcp_queued_writes_and_backpressure (4) ----
        {
            "id": "w44a_tr_tcp_write_queue_order",
            "split": "train",
            "family": "tcp_queued_writes_and_backpressure",
            "upstream_test": "test/test-tcp-write-queue-order.c",
            "title": "Ordered multi-chunk loopback TCP write queue",
            "goal": "Establish a loopback TCP connection and queue 4 ordered chunks ('chunk0:', 'chunk1:', 'chunk2:', 'chunk3'), verifying all writes settle, all 27 bytes arrive, and all 3 handles close so uv_loop_close returns 0.",
            "c_source": _c_tcp_queued_writes(["chunk0:", "chunk1:", "chunk2:", "chunk3"]),
            "sync_rules": [("net.tcp.connect", "net.tcp.write"), ("net.tcp.accept", "net.tcp.recv_complete")],
        },
        {
            "id": "w44a_tr_tcp_write_in_a_row",
            "split": "train",
            "family": "tcp_queued_writes_and_backpressure",
            "upstream_test": "test/test-tcp-write-in-a-row.c",
            "title": "Back-to-back burst TCP writes on loopback stream",
            "goal": "Send 6 consecutive queued uv_write buffers on a loopback TCP stream and verify complete 36-byte arrival and clean resource teardown.",
            "c_source": _c_tcp_queued_writes(["row01|", "row02|", "row03|", "row04|", "row05|", "row06|"]),
            "sync_rules": [("net.tcp.connect", "net.tcp.write"), ("net.tcp.accept", "net.tcp.recv_complete")],
        },
        {
            "id": "w44a_tr_tcp_read_stop_start",
            "split": "train",
            "family": "tcp_queued_writes_and_backpressure",
            "upstream_test": "test/test-tcp-read-stop-start.c",
            "title": "TCP read_stop / timer-driven read_start backpressure",
            "goal": "Pause server reads via uv_read_stop after initial bytes, resume via a 10ms uv_timer_t, and verify all queued bytes arrive intact with clean close.",
            "c_source": _c_tcp_queued_writes(["alpha-block-" * 4, "beta-block-" * 4, "gamma-block-" * 4], read_stop_ms=10),
            "sync_rules": [("net.tcp.connect", "net.tcp.write"), ("net.tcp.accept", "net.tcp.recv_complete")],
        },
        {
            "id": "w44a_tr_tcp_try_write",
            "split": "train",
            "family": "tcp_queued_writes_and_backpressure",
            "upstream_test": "test/test-tcp-try-write.c",
            "title": "Synchronous uv_try_write fast-path plus queued uv_write fallback",
            "goal": "Use uv_try_write for the first frame and uv_write for two subsequent frames on a loopback TCP stream, verifying exact byte arrival and clean loop close.",
            "c_source": _c_tcp_queued_writes(["fast-head|", "queued-mid|", "queued-tail"], use_try_write=True),
            "sync_rules": [("net.tcp.accept", "net.tcp.recv_complete")],
        },
        # ---- TRAIN FAMILY 2: tcp_close_and_reset_abort (3) ----
        {
            "id": "w44a_tr_tcp_close_while_connecting",
            "split": "train",
            "family": "tcp_close_and_reset_abort",
            "upstream_test": "test/test-tcp-close-while-connecting.c",
            "title": "Close TCP handle during in-flight uv_tcp_connect (UV_ECANCELED)",
            "goal": "Start uv_tcp_connect and immediately close the client handle; verify connect_cb reports UV_ECANCELED (status='cancelled') and all handles close cleanly.",
            "c_source": _c_tcp_close_during_connect("close_while_connecting"),
            "sync_rules": [],
        },
        {
            "id": "w44a_tr_tcp_close_reset",
            "split": "train",
            "family": "tcp_close_and_reset_abort",
            "upstream_test": "test/test-tcp-close-reset.c",
            "title": "Abortive TCP RST via uv_tcp_close_reset",
            "goal": "After loopback TCP connection establishes, abort the client with uv_tcp_close_reset; verify peer read detects reset/EOF and all handles close cleanly.",
            "c_source": _c_tcp_close_during_connect("close_reset"),
            "sync_rules": [("net.tcp.connect", "net.tcp.close_reset"), ("net.tcp.accept", "net.tcp.peer_rst_or_eof")],
        },
        {
            "id": "w44a_tr_tcp_connect_err_after_write",
            "split": "train",
            "family": "tcp_close_and_reset_abort",
            "upstream_test": "test/test-tcp-connect-error-after-write.c",
            "title": "Cancel both in-flight connect and queued write via handle close",
            "goal": "Queue a uv_write while uv_tcp_connect is pending, then close the client handle; verify both connect and write settle with UV_ECANCELED (status='cancelled').",
            "c_source": _c_tcp_close_during_connect("connect_error_after_write"),
            "sync_rules": [],
        },
        # ---- TRAIN FAMILY 3: timer_idle_loop_lifecycle (4) ----
        {
            "id": "w44a_tr_timer_ordered_fires",
            "split": "train",
            "family": "timer_idle_loop_lifecycle",
            "upstream_test": "test/test-timer.c",
            "title": "Multi-timer ordered firing and handle teardown",
            "goal": "Schedule 3 timers (5ms, 15ms, 25ms) on a libuv loop, close each in its callback, and verify clean uv_loop_close == 0.",
            "c_source": _c_timer_loop_family("multi_timer"),
            "sync_rules": [],
        },
        {
            "id": "w44a_tr_timer_again_repeat",
            "split": "train",
            "family": "timer_idle_loop_lifecycle",
            "upstream_test": "test/test-timer-again.c",
            "title": "Repeating uv_timer_again stopped after 3 ticks",
            "goal": "Use uv_timer_again to drive 3 ticks on a repeating timer, then call uv_timer_stop and uv_close.",
            "c_source": _c_timer_loop_family("timer_again"),
            "sync_rules": [],
        },
        {
            "id": "w44a_tr_idle_prepare_check",
            "split": "train",
            "family": "timer_idle_loop_lifecycle",
            "upstream_test": "test/test-idle.c",
            "title": "Event-loop idle, prepare, and check phase ordering",
            "goal": "Register uv_idle_t, uv_prepare_t, and uv_check_t handles, verify they fire in canonical libuv phase order (idle -> prepare -> check) and close cleanly.",
            "c_source": _c_timer_loop_family("idle_prepare_check"),
            "sync_rules": [("uv.idle.cb", "uv.prepare.cb"), ("uv.prepare.cb", "uv.check.cb")],
        },
        {
            "id": "w44a_tr_loop_close_ebusy_repair",
            "split": "train",
            "family": "timer_idle_loop_lifecycle",
            "upstream_test": "test/test-loop-close.c",
            "title": "Cancel long-lived timer before uv_loop_close to prevent UV_EBUSY",
            "goal": "Short timer t0 cancels long timer t1 via uv_timer_stop and closes both handles so uv_loop_close returns 0 instead of UV_EBUSY.",
            "c_source": _c_timer_loop_family("loop_close_ebusy"),
            "sync_rules": [("uv.timer.fire", "uv.timer.cancel")],
        },
        # ---- TRAIN FAMILY 4: threadpool_work_and_cancel (3) ----
        {
            "id": "w44a_tr_threadpool_cancel",
            "split": "train",
            "family": "threadpool_work_and_cancel",
            "upstream_test": "test/test-threadpool-cancel.c",
            "title": "Cancel queued uv_work_t requests with UV_ECANCELED",
            "goal": "With UV_THREADPOOL_SIZE=1, queue 3 uv_work_t items (w0 occupies thread), cancel w1 and w2 via uv_cancel, and verify w0 fulfills while w1/w2 report UV_ECANCELED (status='cancelled').",
            "c_source": _c_threadpool_family("work_cancel"),
            "sync_rules": [],
        },
        {
            "id": "w44a_tr_threadpool_parallel",
            "split": "train",
            "family": "threadpool_work_and_cancel",
            "upstream_test": "test/test-threadpool.c",
            "title": "Parallel threadpool work completion with legal schedule variation",
            "goal": "Dispatch 3 independent deterministic checksum jobs via uv_queue_work and verify all 3 settle in after_work_cb regardless of worker completion order.",
            "c_source": _c_threadpool_family("work_parallel"),
            "sync_rules": [],
        },
        {
            "id": "w44a_tr_async_cross_thread",
            "split": "train",
            "family": "threadpool_work_and_cancel",
            "upstream_test": "test/test-async.c",
            "title": "Cross-thread uv_async_send waking the main event loop",
            "goal": "Spawn a worker thread p1 that calls uv_async_send on async0; main actor p0 handles the wakeup, closes async0, joins p1, and closes the loop cleanly.",
            "c_source": _c_threadpool_family("async_wakeup"),
            "sync_rules": [("uv.async.send", "uv.async.cb")],
        },
        # ---- TRAIN FAMILY 5: pipe_stream_lifecycle (3) ----
        {
            "id": "w44a_tr_pipe_single_write",
            "split": "train",
            "family": "pipe_stream_lifecycle",
            "upstream_test": "test/test-pipe-write.c",
            "title": "Unix domain socket uv_pipe_t write and receive lifecycle",
            "goal": "Bind a local Unix socket server with uv_pipe_t, connect one client, send 15-byte frame, verify arrival and clean close of all 3 handles.",
            "c_source": _c_pipe_family("pipe_single"),
            "sync_rules": [("net.pipe.connect", "net.pipe.write"), ("net.pipe.accept", "net.pipe.recv_complete")],
        },
        {
            "id": "w44a_tr_pipe_connect_multiple",
            "split": "train",
            "family": "pipe_stream_lifecycle",
            "upstream_test": "test/test-pipe-connect-multiple.c",
            "title": "Concurrent multi-client uv_pipe_t connections",
            "goal": "Connect 2 concurrent uv_pipe_t clients to a single Unix socket server, verify all 30 bytes arrive (allowing independent client interleaving), and close all 5 handles.",
            "c_source": _c_pipe_family("pipe_multi"),
            "sync_rules": [],
        },
        {
            "id": "w44a_tr_pipe_connect_error",
            "split": "train",
            "family": "pipe_stream_lifecycle",
            "upstream_test": "test/test-pipe-connect-error.c",
            "title": "Handle UV_ENOENT on missing Unix pipe path",
            "goal": "Attempt uv_pipe_connect to a non-existent path; verify connect callback receives UV_ENOENT (status='rejected') and closes handle cleanly.",
            "c_source": _c_pipe_family("pipe_connect_error"),
            "sync_rules": [],
        },
        # ---- TRAIN FAMILY 6: udp_and_async_fs_lifecycle (3) ----
        {
            "id": "w44a_tr_udp_send_and_recv",
            "split": "train",
            "family": "udp_and_async_fs_lifecycle",
            "upstream_test": "test/test-udp-send-and-recv.c",
            "title": "Loopback UDP multi-datagram send and receive",
            "goal": "Send 3 loopback UDP datagrams via uv_udp_send, verify 33 total bytes arrive on receiver, stop recv, and close both UDP handles.",
            "c_source": _c_udp_and_fs_family("udp_send_recv"),
            "sync_rules": [],
        },
        {
            "id": "w44a_tr_udp_try_send",
            "split": "train",
            "family": "udp_and_async_fs_lifecycle",
            "upstream_test": "test/test-udp-try-send.c",
            "title": "Synchronous uv_udp_try_send loopback datagram exchange",
            "goal": "Deliver a loopback datagram using uv_udp_try_send, verify arrival on uv_udp_recv_start, and close both handles cleanly.",
            "c_source": _c_udp_and_fs_family("udp_try_send"),
            "sync_rules": [],
        },
        {
            "id": "w44a_tr_async_fs_chain",
            "split": "train",
            "family": "udp_and_async_fs_lifecycle",
            "upstream_test": "test/test-fs.c",
            "title": "Chained async uv_fs open/write/read/close/unlink lifecycle",
            "goal": "Chain async uv_fs_open -> uv_fs_write -> uv_fs_read -> uv_fs_close -> uv_fs_unlink with uv_fs_req_cleanup on every request, verifying 26 bytes round-tripped.",
            "c_source": _c_udp_and_fs_family("async_fs"),
            "sync_rules": [
                ("fs.open", "fs.write"),
                ("fs.write", "fs.read"),
                ("fs.read", "fs.close"),
                ("fs.close", "fs.unlink"),
            ],
        },
        # ---- EVAL HELD-OUT FAMILY 7: tcp_half_closed_shutdown (3) ----
        {
            "id": "w44a_ev_shutdown_eof_bidirectional",
            "split": "eval",
            "family": "tcp_half_closed_shutdown",
            "upstream_test": "test/test-shutdown-eof.c",
            "title": "Half-closed TCP shutdown: peer writes reply after client FIN",
            "goal": "Client sends 14-byte request and calls uv_shutdown (FIN); server observes UV_EOF, writes 26-byte reply on its open write half, then shuts down; client reads full reply + UV_EOF and all 3 handles close cleanly.",
            "c_source": _c_tcp_half_closed_shutdown("shutdown_eof"),
            "sync_rules": [
                ("net.tcp.connect", "net.tcp.write"),
                ("net.tcp.write", "net.tcp.shutdown"),
                ("net.tcp.eof", "net.tcp.write_after_peer_eof"),
            ],
        },
        {
            "id": "w44a_ev_tcp_shutdown_after_write",
            "split": "eval",
            "family": "tcp_half_closed_shutdown",
            "upstream_test": "test/test-tcp-shutdown-after-write.c",
            "title": "Flush queued TCP writes strictly before uv_shutdown settles",
            "goal": "Queue 3 uv_write chunks (28 bytes) followed immediately by uv_shutdown; verify all 3 write callbacks settle before shutdown_cb and server observes all 28 bytes prior to UV_EOF.",
            "c_source": _c_tcp_half_closed_shutdown("shutdown_after_write"),
            "sync_rules": [
                ("net.tcp.connect", "net.tcp.write"),
                ("net.tcp.write", "net.tcp.shutdown"),
                ("net.tcp.accept", "net.tcp.eof"),
            ],
        },
        {
            "id": "w44a_ev_not_writable_after_shutdown",
            "split": "eval",
            "family": "tcp_half_closed_shutdown",
            "upstream_test": "test/test-not-writable-after-shutdown.c",
            "title": "Reject uv_write after stream half-close shutdown",
            "goal": "Call uv_shutdown on a connected TCP client, then verify a subsequent uv_write fails (rejected/UV_EPIPE) while server receives UV_EOF and all handles close cleanly.",
            "c_source": _c_tcp_half_closed_shutdown("not_writable_after_shutdown"),
            "sync_rules": [
                ("net.tcp.connect", "net.tcp.shutdown"),
                ("net.tcp.shutdown", "net.tcp.write_after_shutdown"),
            ],
        },
        # ---- EVAL HELD-OUT FAMILY 8: spawn_child_pipe_eof (2) ----
        {
            "id": "w44a_ev_spawn_stdout_pipe_eof",
            "split": "eval",
            "family": "spawn_child_pipe_eof",
            "upstream_test": "test/test-spawn.c",
            "title": "uv_spawn child process with stdout pipe EOF and exit status",
            "goal": "Spawn /bin/sh writing two lines (21 bytes) to a uv_pipe_t stdout pipe; verify proc.spawn -> pipe UV_EOF -> proc.exit(0) and clean handle close.",
            "c_source": _c_spawn_child_pipe("spawn_stdout_eof"),
            "sync_rules": [
                ("proc.spawn", "proc.pipe.eof"),
                ("proc.spawn", "proc.exit"),
            ],
        },
        {
            "id": "w44a_ev_stdio_over_pipes_roundtrip",
            "split": "eval",
            "family": "spawn_child_pipe_eof",
            "upstream_test": "test/test-stdio-over-pipes.c",
            "title": "Bidirectional stdin/stdout uv_spawn pipe roundtrip with stdin EOF",
            "goal": "Spawn /bin/cat with piped stdin and stdout; write 28 bytes to stdin, uv_shutdown stdin to deliver EOF, read 28 echoed bytes + UV_EOF from stdout, observe proc.exit(0), and close all 3 handles.",
            "c_source": _c_spawn_child_pipe("stdio_over_pipes"),
            "sync_rules": [
                ("proc.spawn", "proc.pipe.write"),
                ("proc.pipe.write", "proc.pipe.shutdown"),
                ("proc.pipe.shutdown", "proc.pipe.eof"),
                ("proc.spawn", "proc.exit"),
            ],
        },
    ]


def _derive_sync_edges(events: list[dict[str, Any]], rules: list[tuple[str, str]]) -> list[list[int]]:
    edges: list[list[int]] = []
    for op_u, op_v in rules:
        u_idxs = [i for i, e in enumerate(events) if e.get("operation") == op_u]
        v_idxs = [i for i, e in enumerate(events) if e.get("operation") == op_v]
        for u in u_idxs:
            for v in v_idxs:
                if u < v:
                    edges.append([u, v])
    # Also enforce per-handle close happens after all other operations on that same handle
    for v, ev in enumerate(events):
        if ev.get("operation") == "uv.handle.close":
            h = ev.get("handle")
            for u in range(v):
                if events[u].get("handle") == h and events[u].get("operation") != "uv.handle.close":
                    edges.append([u, v])
    return sorted({(u, v) for u, v in edges})


def build_track_44a_rows(run_tmp: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest upstream libuv/libuv tests, compile & execute all 25 tasks live, return (train, eval, errors)."""
    repo_dir, commit_sha = ensure_repo_cloned_in(
        run_tmp,
        LIBUV_REPO,
        sparse_paths=("test/*.c", "LICENSE"),
    )
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for spec in _specs_44a():
        tid = spec["id"]
        try:
            up_path = repo_dir / spec["upstream_test"]
            if not up_path.is_file():
                raise FileNotFoundError(f"Missing upstream libuv test: {spec['upstream_test']}")
            up_text = up_path.read_text(encoding="utf-8", errors="replace")
            up_excerpt = "\n".join(up_text.splitlines()[:48])

            run_res = _compile_and_run_libuv_c(spec["c_source"])
            if not run_res["compiled"] or run_res["returncode"] != 0 or not run_res["summary"]:
                raise RuntimeError(f"Gold libuv run failed for {tid}: {run_res.get('error')}")

            events = run_res["events"]
            summary = run_res["summary"]
            if summary.get("loop_close_rc") != 0:
                raise RuntimeError(f"Gold libuv loop_close_rc != 0 for {tid}: {summary}")

            sync_edges = [list(e) for e in _derive_sync_edges(events, spec["sync_rules"])]
            gold_obj = {
                "c_source": spec["c_source"],
                "expected_summary": summary,
                "expected_effects": events,
                "sync_edges": sync_edges,
            }

            user_prompt = (
                f"### Task: {spec['title']}\n"
                f"- Upstream source: `{LIBUV_REPO}` (`{spec['upstream_test']}`, commit `{commit_sha[:12]}`, license `{LIBUV_LICENSE}`)\n"
                f"- Callback-lifecycle family: `{spec['family']}`\n"
                f"- Requirement: {spec['goal']}\n\n"
                f"#### Upstream `libuv` test excerpt (`{spec['upstream_test']}`)\n"
                f"```c\n{up_excerpt}\n```\n\n"
                f"Produce a self-contained C11 program using system `libuv 1.51.0` that exercises this lifecycle, "
                f"emits `EV <json>` capture_v3 events (`actor`, `handle`, `operation`, `arguments`, `status`, `result`) "
                f"plus a final `SUMMARY <json>` line, and passes `uv_loop_close(&loop) == 0`."
            )

            verifier = {
                "kind": VERIFIER_KIND_44A,
                "expected_summary": summary,
                "expected_effects": events,
                "sync_edges": sync_edges,
            }
            metadata = {
                "oss_repo": LIBUV_REPO,
                "oss_commit": commit_sha,
                "oss_subpath": spec["upstream_test"],
                "oss_license": LIBUV_LICENSE,
                "callback_family": spec["family"],
                "event_count": len(events),
                "sync_edge_count": len(sync_edges),
                "has_cancelled_event": any(e.get("status") == "cancelled" for e in events),
            }
            row = make_base_row(
                task_id=tid,
                split=spec["split"],
                track=TRACK_44A,
                family=spec["family"],
                language="c",
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier=verifier,
                metadata=metadata,
            )
            if spec["split"] == "train":
                train_rows.append(row)
            else:
                eval_rows.append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors


def _to_dag_effects(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project libuv lifecycle events into per-handle commutative `causal_dag` effects.

    Same-handle events share key `handle` (strictly ordered per handle); disjoint-handle events
    commute freely except where constrained by explicit `sync_edges`.
    """
    projected: list[dict[str, Any]] = []
    for ev in events:
        handle = str(ev.get("handle") or "loop")
        projected.append(
            {
                "actor": str(ev.get("actor") or "p0"),
                "handle": handle,
                "operation": "kv.set",
                "arguments": [
                    handle,
                    {
                        "uv_op": str(ev.get("operation") or ""),
                        "args": ev.get("arguments") or [],
                        "result": ev.get("result") or {},
                    },
                ],
                "status": str(ev.get("status") or "fulfilled"),
                "result": ev.get("result") or {},
            }
        )
    return projected


def verify_track_44a_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Compile & run predicted libuv C program live and grade via capture_v3 causal DAG + summary."""
    raw = pred_text if pred_text is not None else get_gold_text(row)
    try:
        pred = extract_json_block(raw)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_error:{exc}"}
    if not isinstance(pred, dict) or not isinstance(pred.get("c_source"), str):
        return {"passed": False, "error": "missing_c_source"}

    ver = row["verifier"]
    exp_summary = ver["expected_summary"]
    exp_effects = ver["expected_effects"]
    exp_dag_effects = _to_dag_effects(exp_effects)
    sync_edges = [tuple(e) for e in (ver.get("sync_edges") or [])]

    # 1. Check predicted summary matches authoritative target
    pred_summary = pred.get("expected_summary")
    if not isinstance(pred_summary, dict):
        return {"passed": False, "error": "missing_expected_summary"}
    for k in ("loop_close_rc", "closed_handles", "arrived_bytes", "cancelled_count", "exit_status"):
        if pred_summary.get(k) != exp_summary.get(k):
            return {"passed": False, "error": f"predicted_summary_mismatch:{k}:{pred_summary.get(k)}!={exp_summary.get(k)}"}

    # 2. Check predicted effects themselves satisfy the causal DAG (rejects swapped/corrupted predictions)
    pred_effects = pred.get("expected_effects")
    if not isinstance(pred_effects, list):
        return {"passed": False, "error": "missing_expected_effects"}
    pred_dag = grade_causal_effect_trace(_to_dag_effects(pred_effects), exp_dag_effects, sync_edges=sync_edges)
    if not pred_dag["passed"]:
        return {"passed": False, "error": f"predicted_effects_dag_violation:{pred_dag.get('first_violation')}"}

    # 3. Compile & execute predicted C source live against libuv 1.51.0
    run = _compile_and_run_libuv_c(pred["c_source"])
    if not run["compiled"]:
        return {"passed": False, "error": run["error"]}
    if run["returncode"] != 0 or not isinstance(run["summary"], dict):
        return {"passed": False, "error": f"live_run_failed:{run.get('error')}"}

    act_summary = run["summary"]
    for k in ("loop_close_rc", "closed_handles", "arrived_bytes", "cancelled_count", "exit_status"):
        if act_summary.get(k) != exp_summary.get(k):
            return {"passed": False, "error": f"live_summary_mismatch:{k}:{act_summary.get(k)}!={exp_summary.get(k)}"}

    # 4. Grade live runtime trace with capture_v3 causal DAG (permits legal schedule variations!)
    live_dag = grade_causal_effect_trace(_to_dag_effects(run["events"]), exp_dag_effects, sync_edges=sync_edges)
    if not live_dag["passed"]:
        return {"passed": False, "error": f"live_dag_violation:{live_dag.get('first_violation')}"}

    return {
        "passed": True,
        "live_event_count": len(run["events"]),
        "causal_edges": len(live_dag["causal_dag_edges"]),
    }


def make_track_44a_negatives(row: dict[str, Any]) -> dict[str, str]:
    gold = extract_json_block(get_gold_text(row))
    negs: dict[str, str] = {}

    # 1. Corrupt arrived_bytes / closed_handles in predicted summary
    n1 = copy.deepcopy(gold)
    n1["expected_summary"]["closed_handles"] = int(n1["expected_summary"]["closed_handles"]) + 7
    negs["wrong_closed_handles"] = format_json_gold(n1)

    # 2. Live C code bug: omitting uv_run causes immediate UV_EBUSY & unsettled callbacks
    n2 = copy.deepcopy(gold)
    c_src = str(n2["c_source"])
    if "uv_run(&loop, UV_RUN_DEFAULT);" in c_src:
        n2["c_source"] = c_src.replace("uv_run(&loop, UV_RUN_DEFAULT);", "/* bug: forgot uv_run */", 1)
    else:
        n2["c_source"] = c_src.replace("emit_ev(", "// dropped: emit_ev(", 1)
    negs["live_c_unsettled_loop"] = format_json_gold(n2)

    # 3. Causal / status corruption in expected_effects
    n3 = copy.deepcopy(gold)
    effs = n3["expected_effects"]
    if effs:
        first_status = effs[0].get("status", "fulfilled")
        effs[0]["status"] = "cancelled" if first_status != "cancelled" else "fulfilled"
    negs["wrong_effect_status"] = format_json_gold(n3)

    return negs
