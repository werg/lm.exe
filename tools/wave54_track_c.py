#!/usr/bin/env python3
"""Wave 54 — Track 1 (`c_hard_bridge`): Real-OSS Hard C11 pointers, structs,
bitfields, string/buffer parsers, and stateful file/stdio/HTTP I/O.

5 brand-new disjoint permissive-licensed GitHub OSS C repos x 6 tasks (3 divergent pairs) = 30 rows:
  Train (4 repos, 24 rows):
    1. rafagafe/json-maker  (MIT)       - pointer-cursor JSON serializer with bounds & escaping
    2. rxi/dmt              (MIT)       - intrusive linked-list dynamic memory tracker
    3. rxi/fe               (MIT)       - tagged-union embeddable Lisp interpreter with C callbacks
    4. DavidLeeds/hashmap   (MIT)       - open-addressing hash map with linear probing & iterators
  Eval (1 repo, 6 rows):
    5. skeeto/growable-buf  (Unlicense) - negative-offset hidden-header generic dynamic buffer macros
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from wave54_common import (  # noqa: E402
    ensure_oss_repo,
    export_wave54_c_or_bash_row,
    normalize_http_fixtures,
    read_oss_files,
    verify_pair_divergence,
)

W54_HTTP_H = r'''#ifndef W54_HTTP_H
#define W54_HTTP_H

typedef struct {
    int status;
    char body[4096];
} HttpResp;

int w54_http_request(
    const char *base_url,
    const char *method,
    const char *path,
    const char *token,
    const char *req_body,
    HttpResp *out
);

int w54_http_get_retry(
    const char *base_url,
    const char *path,
    const char *token,
    int max_attempts,
    HttpResp *out,
    int *tries_out
);

int w54_http_get_refresh(
    const char *base_url,
    const char *path,
    const char *token_in,
    char *token_out,
    int token_cap,
    HttpResp *out,
    int *refreshed_out
);

#endif
'''

W54_HTTP_C = r'''#include "w54_http.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static void parse_hp(const char *base_url, char *host, size_t hcap, int *port) {
    const char *p = base_url;
    if (strncmp(p, "http://", 7) == 0) p += 7;
    const char *sl = strchr(p, '/');
    size_t len = sl ? (size_t)(sl - p) : strlen(p);
    const char *col = memchr(p, ':', len);
    if (col) {
        size_t hl = (size_t)(col - p);
        if (hl >= hcap) hl = hcap - 1;
        memcpy(host, p, hl);
        host[hl] = '\0';
        *port = atoi(col + 1);
    } else {
        size_t hl = len < hcap - 1 ? len : hcap - 1;
        memcpy(host, p, hl);
        host[hl] = '\0';
        *port = 80;
    }
}

int w54_http_request(
    const char *base_url,
    const char *method,
    const char *path,
    const char *token,
    const char *req_body,
    HttpResp *out
) {
    memset(out, 0, sizeof(*out));
    char host[64];
    int port = 80;
    parse_hp(base_url, host, sizeof(host), &port);

    struct addrinfo hints, *res = NULL, *rp = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%d", port);
    if (getaddrinfo(host, port_str, &hints, &res) != 0 || !res) {
        return -2;
    }
    int fd = -1;
    for (rp = res; rp != NULL; rp = rp->ai_next) {
        fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) continue;
        if (connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) return -2;

    char req[4096];
    size_t blen = req_body ? strlen(req_body) : 0;
    int pos = snprintf(req, sizeof(req), "%s %s HTTP/1.1\r\nHost: %s:%d\r\n", method, path, host, port);
    if (token && token[0]) {
        pos += snprintf(req + pos, sizeof(req) - (size_t)pos, "Authorization: Bearer %s\r\n", token);
    }
    if (blen > 0) {
        pos += snprintf(req + pos, sizeof(req) - (size_t)pos,
            "Content-Type: text/plain\r\nContent-Length: %zu\r\n", blen);
    }
    pos += snprintf(req + pos, sizeof(req) - (size_t)pos, "Connection: close\r\n\r\n");
    if (blen > 0 && (size_t)pos + blen < sizeof(req)) {
        memcpy(req + pos, req_body, blen);
        pos += (int)blen;
    }

    size_t sent = 0;
    while (sent < (size_t)pos) {
        ssize_t w = write(fd, req + sent, (size_t)pos - sent);
        if (w <= 0) { close(fd); return -3; }
        sent += (size_t)w;
    }

    char raw[8192];
    size_t got = 0;
    while (got + 1 < sizeof(raw)) {
        ssize_t n = read(fd, raw + got, sizeof(raw) - 1 - got);
        if (n <= 0) break;
        got += (size_t)n;
    }
    close(fd);
    raw[got] = '\0';

    char *hdr_end = strstr(raw, "\r\n\r\n");
    if (!hdr_end) return -4;
    int status = 0;
    sscanf(raw, "HTTP/%*d.%*d %d", &status);
    out->status = status;
    const char *body_start = hdr_end + 4;
    size_t body_len = got - (size_t)(body_start - raw);
    if (body_len >= sizeof(out->body)) body_len = sizeof(out->body) - 1;
    memcpy(out->body, body_start, body_len);
    out->body[body_len] = '\0';
    return status;
}

int w54_http_get_retry(
    const char *base_url,
    const char *path,
    const char *token,
    int max_attempts,
    HttpResp *out,
    int *tries_out
) {
    int tries = 0;
    int st = -1;
    while (tries < max_attempts) {
        tries++;
        st = w54_http_request(base_url, "GET", path, token, NULL, out);
        if (st != 503 && st != 429) break;
    }
    if (tries_out) *tries_out = tries;
    return st;
}

int w54_http_get_refresh(
    const char *base_url,
    const char *path,
    const char *token_in,
    char *token_out,
    int token_cap,
    HttpResp *out,
    int *refreshed_out
) {
    int refreshed = 0;
    snprintf(token_out, (size_t)token_cap, "%s", token_in ? token_in : "");
    int st = w54_http_request(base_url, "GET", path, token_out, NULL, out);
    if (st == 401) {
        HttpResp rf;
        char body[128];
        snprintf(body, sizeof(body), "token=%s", token_out);
        int rst = w54_http_request(base_url, "POST", "/v1/auth/refresh", NULL, body, &rf);
        if (rst == 200) {
            size_t n = strlen(rf.body);
            while (n > 0 && (rf.body[n - 1] == '\n' || rf.body[n - 1] == '\r')) rf.body[--n] = '\0';
            snprintf(token_out, (size_t)token_cap, "%s", rf.body);
            refreshed = 1;
            st = w54_http_request(base_url, "GET", path, token_out, NULL, out);
        }
    }
    if (refreshed_out) *refreshed_out = refreshed;
    return st;
}
'''


def _mk_c_task(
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
        "language": "c",
        "executionKind": "cli",
        "worldMode": "stateful",
        "realIo": True,
        "entry": "main",
        "entryFile": entry_file,
        "files": files,
        "argv": argv,
        "stdin": "",
        "initialWorld": initial_world,
        "timeoutMs": 15000,
    }
    if http_fixtures:
        task["httpFixtures"] = normalize_http_fixtures(http_fixtures)
    return task


# =============================================================================
# 1. Train Repo 1: rafagafe/json-maker (MIT)
# =============================================================================

JSON_MAKER_DRIVER = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "json-maker/json-maker.h"
#include "w54_http.h"

typedef struct {
    unsigned include_meta : 1;
    unsigned post_remote  : 1;
    unsigned use_refresh  : 1;
    unsigned reserved     : 5;
} PackFlags;

static int read_text_file(const char *path, char *buf, size_t cap) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    size_t n = fread(buf, 1, cap - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    return (int)n;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *in_path = argv[1];
    size_t buf_cap = (size_t)atoi(argv[2]);
    if (buf_cap < 32) buf_cap = 32;
    if (buf_cap > 1024) buf_cap = 1024;

    const char *base_url = getenv("API_BASE_URL");
    const char *tok_env = getenv("API_TOKEN");
    const char *flags_env = getenv("PACK_FLAGS");
    unsigned raw_flags = flags_env ? (unsigned)atoi(flags_env) : 3u;
    PackFlags pf;
    pf.include_meta = (raw_flags & 1u) != 0;
    pf.post_remote  = (raw_flags & 2u) != 0;
    pf.use_refresh  = (raw_flags & 4u) != 0;
    pf.reserved     = 0;

    char input[2048];
    if (read_text_file(in_path, input, sizeof(input)) < 0) {
        fprintf(stderr, "missing:%s\n", in_path);
        return 3;
    }

    char active_tok[64] = {0};
    if (tok_env) snprintf(active_tok, sizeof(active_tok), "%s", tok_env);
    char meta_tag[64] = "local";
    int tries = 0, refreshed = 0;

    if (pf.include_meta && base_url && base_url[0]) {
        HttpResp resp;
        int st = -1;
        if (pf.use_refresh) {
            st = w54_http_get_refresh(base_url, "/v1/meta/tag", active_tok, active_tok, sizeof(active_tok), &resp, &refreshed);
            tries = refreshed ? 2 : 1;
        } else {
            st = w54_http_get_retry(base_url, "/v1/meta/tag", active_tok, 2, &resp, &tries);
        }
        if (st == 200) {
            size_t len = strlen(resp.body);
            while (len > 0 && (resp.body[len - 1] == '\n' || resp.body[len - 1] == '\r')) resp.body[--len] = '\0';
            snprintf(meta_tag, sizeof(meta_tag), "%s", resp.body);
        } else {
            snprintf(meta_tag, sizeof(meta_tag), "fallback_%d", st);
        }
    }

    char outbuf[1024];
    size_t rem = buf_cap;
    char *p = json_objOpen(outbuf, NULL, &rem);
    p = json_str(p, "tag", meta_tag, &rem);
    p = json_arrOpen(p, "items", &rem);

    int item_count = 0;
    int score_sum = 0;
    char *line = input;
    while (line && *line) {
        char *nl = strchr(line, '\n');
        if (nl) *nl = '\0';
        if (line[0] && line[0] != '#') {
            char *sep = strchr(line, '|');
            if (sep) {
                *sep = '\0';
                char *sep2 = strchr(sep + 1, '|');
                if (sep2) {
                    *sep2 = '\0';
                    const char *name = line;
                    int val = atoi(sep + 1);
                    int active = atoi(sep2 + 1);
                    p = json_objOpen(p, NULL, &rem);
                    p = json_str(p, "k", name, &rem);
                    p = json_int(p, "v", val, &rem);
                    p = json_bool(p, "on", active != 0, &rem);
                    p = json_objClose(p, &rem);
                    item_count++;
                    if (active) score_sum += val;
                }
            }
        }
        line = nl ? nl + 1 : NULL;
    }

    p = json_arrClose(p, &rem);
    p = json_int(p, "sum", score_sum, &rem);
    p = json_objClose(p, &rem);
    p = json_end(p, &rem);

    int overflow = (rem <= 1);
    if (overflow) {
        if (access("out/payload.json", F_OK) == 0) unlink("out/payload.json");
        FILE *ef = fopen("out/overflow.txt", "w");
        if (ef) {
            fprintf(ef, "overflow=1 cap=%zu items=%d tag=%s\n", buf_cap, item_count, meta_tag);
            fclose(ef);
        }
        printf("status=overflow cap=%zu items=%d sum=%d tries=%d refreshed=%d\n",
               buf_cap, item_count, score_sum, tries, refreshed);
        return 1;
    }

    if (access("out/overflow.txt", F_OK) == 0) unlink("out/overflow.txt");
    FILE *of = fopen("out/payload.json", "w");
    if (of) {
        fprintf(of, "%s\n", outbuf);
        fclose(of);
    }

    int post_st = 0;
    if (pf.post_remote && base_url && base_url[0]) {
        HttpResp presp;
        post_st = w54_http_request(base_url, "POST", "/v1/ingest", active_tok, outbuf, &presp);
    }
    printf("status=ok bytes=%zu rem=%zu items=%d sum=%d tag=%s post=%d tries=%d refreshed=%d\n",
           strlen(outbuf), rem, item_count, score_sum, meta_tag, post_st, tries, refreshed);
    return 0;
}
'''


def _build_json_maker_rows() -> list[dict[str, Any]]:
    repo = "rafagafe/json-maker"
    repo_dir, meta = ensure_oss_repo("c", repo)
    vendored = read_oss_files(repo_dir, {
        "include/json-maker/json-maker.h": "src/include/json-maker/json-maker.h",
        "src/json-maker.c": "src/json-maker.c",
    })
    files = {
        **vendored,
        "w54_http.h": W54_HTTP_H,
        "w54_http.c": W54_HTTP_C,
        "main.c": JSON_MAKER_DRIVER,
    }
    oss_files = ["src/include/json-maker/json-maker.h", "src/json-maker.c"]
    family = "w54-c-json-maker-cursor-bounds"
    feats = ["pointers", "bitfields", "buffer-bounds", "json-escaping"]

    records_esc = 'alpha"x|14|1\nbeta\\y|9|0\ngamma|21|1\n'
    pairs = [
        # Pair 1: Sufficient capacity vs tight capacity overflow + unlink
        (
            "w54-c-jsonmaker-p1",
            _mk_c_task(
                tid="w54-c-jsonmaker-p1a", family=family, files=files, entry_file="main.c",
                argv=["in/records.txt", "512"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "tok-jm-1", "PACK_FLAGS": "3"},
                    "fs": {"in/records.txt": records_esc, "out/overflow.txt": "stale\n"},
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/meta/tag", "status": 200, "body": "prod-eu"},
                    {"method": "POST", "url": "http://api.local/v1/ingest", "status": 201, "body": "stored"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-jsonmaker-p1b", family=family, files=files, entry_file="main.c",
                argv=["in/records.txt", "48"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "tok-jm-1", "PACK_FLAGS": "3"},
                    "fs": {"in/records.txt": records_esc, "out/payload.json": "{\"stale\":true}\n"},
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/meta/tag", "status": 200, "body": "prod-eu"},
                ],
            ),
        ),
        # Pair 2: HTTP 503 retry -> 200 vs persistent 503 fallback
        (
            "w54-c-jsonmaker-p2",
            _mk_c_task(
                tid="w54-c-jsonmaker-p2a", family=family, files=files, entry_file="main.c",
                argv=["in/records.txt", "512"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "tok-jm-2", "PACK_FLAGS": "3"},
                    "fs": {"in/records.txt": "node-a|12|1\nnode-b|5|1\n"},
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/meta/tag", "status": 503, "body": "busy"},
                    {"method": "GET", "url": "http://api.local/v1/meta/tag", "status": 200, "body": "canary-v2"},
                    {"method": "POST", "url": "http://api.local/v1/ingest", "status": 200, "body": "ok"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-jsonmaker-p2b", family=family, files=files, entry_file="main.c",
                argv=["in/records.txt", "512"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "tok-jm-2", "PACK_FLAGS": "3"},
                    "fs": {"in/records.txt": "node-a|12|1\nnode-b|5|1\n"},
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/meta/tag", "status": 503, "body": "busy"},
                    {"method": "GET", "url": "http://api.local/v1/meta/tag", "status": 503, "body": "still-busy"},
                    {"method": "POST", "url": "http://api.local/v1/ingest", "status": 202, "body": "queued"},
                ],
            ),
        ),
        # Pair 3: 401 token refresh vs direct 200 without remote post bitflag
        (
            "w54-c-jsonmaker-p3",
            _mk_c_task(
                tid="w54-c-jsonmaker-p3a", family=family, files=files, entry_file="main.c",
                argv=["in/records.txt", "512"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "old-tok", "PACK_FLAGS": "7"},
                    "fs": {"in/records.txt": "q1|30|1\nq2|7|0\n"},
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/meta/tag", "status": 401, "body": "expired"},
                    {"method": "POST", "url": "http://api.local/v1/auth/refresh", "status": 200, "body": "fresh-tok-9"},
                    {"method": "GET", "url": "http://api.local/v1/meta/tag", "status": 200, "body": "refreshed-tag"},
                    {"method": "POST", "url": "http://api.local/v1/ingest", "status": 200, "body": "ok"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-jsonmaker-p3b", family=family, files=files, entry_file="main.c",
                argv=["in/records.txt", "512"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "old-tok", "PACK_FLAGS": "5"},
                    "fs": {"in/records.txt": "q1|30|1\nq2|7|0\n"},
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/meta/tag", "status": 200, "body": "direct-tag"},
                ],
            ),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for pid, ta, tb in pairs:
        ra = export_wave54_c_or_bash_row(ta, oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="train", tier=4, features=feats)
        rb = export_wave54_c_or_bash_row(tb, oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="train", tier=4, features=feats)
        verify_pair_divergence(ra, rb)
        rows.extend([ra, rb])
    return rows


# =============================================================================
# 2. Train Repo 2: rxi/dmt (MIT)
# =============================================================================

DMT_DRIVER = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "dmt.h"
#include "w54_http.h"

#define MAX_SLOTS 16

typedef struct {
    void *ptr;
    unsigned in_use   : 1;
    unsigned resized  : 1;
    unsigned freed    : 1;
    unsigned tag      : 5;
} Slot;

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const char *ops_path = argv[1];
    const char *lim_env = getenv("LEAK_LIMIT");
    size_t leak_limit = lim_env ? (size_t)atoi(lim_env) : 64u;
    const char *base_url = getenv("API_BASE_URL");
    const char *tok_env = getenv("API_TOKEN");

    FILE *fp = fopen(ops_path, "r");
    if (!fp) return 3;

    Slot slots[MAX_SLOTS];
    memset(slots, 0, sizeof(slots));
    int alloc_ops = 0, realloc_ops = 0, free_ops = 0, has_hits = 0;

    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        char cmd[32];
        int id = 0, arg = 0;
        int n = sscanf(line, "%31s %d %d", cmd, &id, &arg);
        if (n < 2 || id < 0 || id >= MAX_SLOTS) continue;
        if (strcmp(cmd, "ALLOC") == 0 && n >= 3 && arg > 0) {
            if (slots[id].ptr) dmt_free(slots[id].ptr);
            slots[id].ptr = dmt_calloc(1, (size_t)arg);
            slots[id].in_use = 1;
            slots[id].freed = 0;
            slots[id].tag = (unsigned)(id & 31);
            alloc_ops++;
        } else if (strcmp(cmd, "REALLOC") == 0 && n >= 3 && arg > 0 && slots[id].ptr) {
            slots[id].ptr = dmt_realloc(slots[id].ptr, (size_t)arg);
            slots[id].resized = 1;
            realloc_ops++;
        } else if (strcmp(cmd, "FREE") == 0 && slots[id].ptr) {
            dmt_free(slots[id].ptr);
            slots[id].ptr = NULL;
            slots[id].in_use = 0;
            slots[id].freed = 1;
            free_ops++;
        } else if (strcmp(cmd, "CHECK") == 0) {
            if (slots[id].ptr && dmt_has(slots[id].ptr)) has_hits++;
        }
    }
    fclose(fp);

    size_t usage = dmt_usage();
    int live_count = 0;
    size_t live_sum = 0;
    for (int i = 0; i < MAX_SLOTS; i++) {
        if (slots[i].ptr && dmt_has(slots[i].ptr)) {
            live_count++;
            live_sum += dmt_size(slots[i].ptr);
        }
    }

    int over_limit = (usage > leak_limit);
    char report[512];
    snprintf(report, sizeof(report),
        "usage=%zu limit=%zu live=%d live_sum=%zu alloc=%d realloc=%d free=%d checks=%d over=%d\n",
        usage, leak_limit, live_count, live_sum, alloc_ops, realloc_ops, free_ops, has_hits, over_limit);

    FILE *of = fopen("out/mem_audit.txt", "w");
    if (of) { fputs(report, of); fclose(of); }

    if (over_limit) {
        if (access("out/clean.ok", F_OK) == 0) unlink("out/clean.ok");
    } else {
        FILE *cf = fopen("out/clean.ok", "w");
        if (cf) { fprintf(cf, "ok usage=%zu\n", usage); fclose(cf); }
    }

    int post_st = 0;
    if (base_url && base_url[0]) {
        HttpResp resp;
        char tok[64] = {0};
        if (tok_env) snprintf(tok, sizeof(tok), "%s", tok_env);
        post_st = w54_http_request(base_url, "POST", "/v1/mem/audit", tok, report, &resp);
        if (post_st == 401) {
            HttpResp rf;
            char body[128];
            snprintf(body, sizeof(body), "token=%s", tok);
            if (w54_http_request(base_url, "POST", "/v1/auth/refresh", NULL, body, &rf) == 200) {
                size_t l = strlen(rf.body);
                while (l > 0 && (rf.body[l - 1] == '\n' || rf.body[l - 1] == '\r')) rf.body[--l] = '\0';
                post_st = w54_http_request(base_url, "POST", "/v1/mem/audit", rf.body, report, &resp);
            }
        }
    }

    for (int i = 0; i < MAX_SLOTS; i++) {
        if (slots[i].ptr) dmt_free(slots[i].ptr);
    }

    printf("usage=%zu live=%d over=%d post=%d final_usage=%zu\n",
           usage, live_count, over_limit, post_st, dmt_usage());
    return over_limit ? 1 : 0;
}
'''


def _build_dmt_rows() -> list[dict[str, Any]]:
    repo = "rxi/dmt"
    repo_dir, meta = ensure_oss_repo("c", repo)
    vendored = read_oss_files(repo_dir, {
        "src/dmt.h": "src/dmt.h",
        "src/dmt.c": "src/dmt.c",
    })
    files = {
        **vendored,
        "w54_http.h": W54_HTTP_H,
        "w54_http.c": W54_HTTP_C,
        "main.c": DMT_DRIVER,
    }
    oss_files = ["src/dmt.h", "src/dmt.c"]
    family = "w54-c-dmt-heap-tracker"
    feats = ["pointers", "structs", "bitfields", "heap-tracking"]

    pairs = [
        # Pair 1: Clean free vs leak exceeding threshold (unlinks out/clean.ok)
        (
            "w54-c-dmt-p1",
            _mk_c_task(
                tid="w54-c-dmt-p1a", family=family, files=files, entry_file="main.c",
                argv=["in/ops.txt"],
                initial_world={
                    "env": {"LEAK_LIMIT": "64", "API_BASE_URL": "http://api.local", "API_TOKEN": "dmt-tok-1"},
                    "fs": {"in/ops.txt": "ALLOC 0 48\nALLOC 1 32\nCHECK 0\nFREE 0\nFREE 1\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/mem/audit", "status": 200, "body": "clean"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-dmt-p1b", family=family, files=files, entry_file="main.c",
                argv=["in/ops.txt"],
                initial_world={
                    "env": {"LEAK_LIMIT": "64", "API_BASE_URL": "http://api.local", "API_TOKEN": "dmt-tok-1"},
                    "fs": {"in/ops.txt": "ALLOC 0 48\nALLOC 1 96\nCHECK 0\nCHECK 1\nFREE 0\n", "out/clean.ok": "prev\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/mem/audit", "status": 200, "body": "alert"},
                ],
            ),
        ),
        # Pair 2: Realloc shrink below limit vs realloc grow above limit
        (
            "w54-c-dmt-p2",
            _mk_c_task(
                tid="w54-c-dmt-p2a", family=family, files=files, entry_file="main.c",
                argv=["in/ops.txt"],
                initial_world={
                    "env": {"LEAK_LIMIT": "80", "API_BASE_URL": "http://api.local", "API_TOKEN": "dmt-tok-2"},
                    "fs": {"in/ops.txt": "ALLOC 2 128\nREALLOC 2 40\nCHECK 2\nALLOC 3 24\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/mem/audit", "status": 200, "body": "ok"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-dmt-p2b", family=family, files=files, entry_file="main.c",
                argv=["in/ops.txt"],
                initial_world={
                    "env": {"LEAK_LIMIT": "80", "API_BASE_URL": "http://api.local", "API_TOKEN": "dmt-tok-2"},
                    "fs": {"in/ops.txt": "ALLOC 2 40\nREALLOC 2 160\nCHECK 2\nALLOC 3 24\n", "out/clean.ok": "stale\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/mem/audit", "status": 200, "body": "alert"},
                ],
            ),
        ),
        # Pair 3: HTTP 401 refresh vs direct 201 + slot replacement leak check
        (
            "w54-c-dmt-p3",
            _mk_c_task(
                tid="w54-c-dmt-p3a", family=family, files=files, entry_file="main.c",
                argv=["in/ops.txt"],
                initial_world={
                    "env": {"LEAK_LIMIT": "100", "API_BASE_URL": "http://api.local", "API_TOKEN": "exp-tok"},
                    "fs": {"in/ops.txt": "ALLOC 0 32\nALLOC 0 64\nCHECK 0\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/mem/audit", "status": 401, "body": "expired"},
                    {"method": "POST", "url": "http://api.local/v1/auth/refresh", "status": 200, "body": "new-dmt-tok"},
                    {"method": "POST", "url": "http://api.local/v1/mem/audit", "status": 201, "body": "saved"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-dmt-p3b", family=family, files=files, entry_file="main.c",
                argv=["in/ops.txt"],
                initial_world={
                    "env": {"LEAK_LIMIT": "100", "API_BASE_URL": "http://api.local", "API_TOKEN": "exp-tok"},
                    "fs": {"in/ops.txt": "ALLOC 0 32\nALLOC 1 88\nCHECK 0\nCHECK 1\n", "out/clean.ok": "old\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/mem/audit", "status": 201, "body": "saved"},
                ],
            ),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for pid, ta, tb in pairs:
        ra = export_wave54_c_or_bash_row(ta, oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="train", tier=4, features=feats)
        rb = export_wave54_c_or_bash_row(tb, oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="train", tier=4, features=feats)
        verify_pair_divergence(ra, rb)
        rows.extend([ra, rb])
    return rows


# =============================================================================
# 3. Train Repo 3: rxi/fe (MIT)
# =============================================================================

FE_DRIVER = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "fe.h"
#include "w54_http.h"

static unsigned char g_arena[65536];

static fe_Object *c_bitmask_score(fe_Context *ctx, fe_Object *arg) {
    int a = (int)fe_tonumber(ctx, fe_nextarg(ctx, &arg));
    int b = (int)fe_tonumber(ctx, fe_nextarg(ctx, &arg));
    int mixed = ((a & 0x0f) << 4) | (b & 0x0f);
    return fe_number(ctx, (fe_Number)mixed);
}

static fe_Object *c_read_metric(fe_Context *ctx, fe_Object *arg) {
    char path[128];
    fe_tostring(ctx, fe_nextarg(ctx, &arg), path, (int)sizeof(path));
    FILE *fp = fopen(path, "r");
    if (!fp) return fe_number(ctx, -1);
    int v = 0;
    if (fscanf(fp, "%d", &v) != 1) v = -1;
    fclose(fp);
    return fe_number(ctx, (fe_Number)v);
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const char *script_path = argv[1];
    const char *base_url = getenv("API_BASE_URL");
    const char *tok_env = getenv("API_TOKEN");
    const char *fetch_remote = getenv("FETCH_REMOTE");

    char active_tok[64] = {0};
    if (tok_env) snprintf(active_tok, sizeof(active_tok), "%s", tok_env);
    int refreshed = 0;

    if (fetch_remote && strcmp(fetch_remote, "1") == 0 && base_url && base_url[0]) {
        HttpResp resp;
        int st = w54_http_get_refresh(base_url, "/v1/policy/script", active_tok, active_tok, sizeof(active_tok), &resp, &refreshed);
        if (st == 200) {
            FILE *wf = fopen(script_path, "w");
            if (wf) { fputs(resp.body, wf); fclose(wf); }
        }
    }

    FILE *fp = fopen(script_path, "r");
    if (!fp) return 3;

    fe_Context *ctx = fe_open(g_arena, (int)sizeof(g_arena));
    fe_set(ctx, fe_symbol(ctx, "bitmix"), fe_cfunc(ctx, c_bitmask_score));
    fe_set(ctx, fe_symbol(ctx, "read-metric"), fe_cfunc(ctx, c_read_metric));

    int gc = fe_savegc(ctx);
    fe_Object *last = NULL;
    int expr_count = 0;
    for (;;) {
        fe_Object *obj = fe_readfp(ctx, fp);
        if (!obj) break;
        last = fe_eval(ctx, obj);
        expr_count++;
        if (expr_count > 16) break;
    }
    fclose(fp);

    int verdict = 0;
    if (last && fe_type(ctx, last) == FE_TNUMBER) {
        verdict = (int)fe_tonumber(ctx, last);
    }

    FILE *of = fopen("out/fe_result.txt", "w");
    if (of) {
        fprintf(of, "exprs=%d verdict=%d raw=", expr_count, verdict);
        if (last) fe_writefp(ctx, last, of);
        fprintf(of, "\n");
        fclose(of);
    }

    int approved = (verdict >= 100);
    if (approved) {
        if (access("out/pending.flag", F_OK) == 0) unlink("out/pending.flag");
    } else {
        FILE *pf = fopen("out/pending.flag", "w");
        if (pf) { fprintf(pf, "hold=%d\n", verdict); fclose(pf); }
    }

    int post_st = 0;
    if (base_url && base_url[0]) {
        char body[128];
        snprintf(body, sizeof(body), "verdict=%d&approved=%d&exprs=%d", verdict, approved, expr_count);
        HttpResp presp;
        post_st = w54_http_request(base_url, "POST", "/v1/policy/verdict", active_tok, body, &presp);
    }

    fe_restoregc(ctx, gc);
    fe_close(ctx);
    printf("exprs=%d verdict=%d approved=%d refreshed=%d post=%d\n",
           expr_count, verdict, approved, refreshed, post_st);
    return approved ? 0 : 1;
}
'''


def _build_fe_rows() -> list[dict[str, Any]]:
    repo = "rxi/fe"
    repo_dir, meta = ensure_oss_repo("c", repo)
    vendored = read_oss_files(repo_dir, {
        "src/fe.h": "src/fe.h",
        "src/fe.c": "src/fe.c",
    })
    files = {
        **vendored,
        "w54_http.h": W54_HTTP_H,
        "w54_http.c": W54_HTTP_C,
        "main.c": FE_DRIVER,
    }
    oss_files = ["src/fe.h", "src/fe.c"]
    family = "w54-c-fe-lisp-policy"
    feats = ["tagged-unions", "c-callbacks", "interpreter", "gc-arena"]

    policy_script = (
        "(= base (read-metric \"in/load.num\"))\n"
        "(= bonus (bitmix 7 5))\n"
        "(= calc (fn (x y) (if (< x 10) (+ x 20) (+ x y))))\n"
        "(calc base bonus)\n"
    )
    pairs = [
        # Pair 1: Metric triggers approved branch (unlinks pending.flag) vs hold branch
        (
            "w54-c-fe-p1",
            _mk_c_task(
                tid="w54-c-fe-p1a", family=family, files=files, entry_file="main.c",
                argv=["in/policy.fe"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "fe-tok-1", "FETCH_REMOTE": "0"},
                    "fs": {"in/policy.fe": policy_script, "in/load.num": "15\n", "out/pending.flag": "waiting\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/policy/verdict", "status": 200, "body": "ack"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-fe-p1b", family=family, files=files, entry_file="main.c",
                argv=["in/policy.fe"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "fe-tok-1", "FETCH_REMOTE": "0"},
                    "fs": {"in/policy.fe": policy_script, "in/load.num": "4\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/policy/verdict", "status": 200, "body": "held"},
                ],
            ),
        ),
        # Pair 2: Recursive Lisp loop summing weights (bitmix) -> >= 100 vs < 100
        (
            "w54-c-fe-p2",
            _mk_c_task(
                tid="w54-c-fe-p2a", family=family, files=files, entry_file="main.c",
                argv=["in/policy.fe"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "fe-tok-2", "FETCH_REMOTE": "0"},
                    "fs": {
                        "in/policy.fe": "(= n (read-metric \"in/load.num\"))\n(= acc 0)\n(while (< 0 n) (= acc (+ acc n)) (= n (- n 1)))\n(+ acc (bitmix 6 3))\n",
                        "in/load.num": "8\n",
                        "out/pending.flag": "old\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/policy/verdict", "status": 200, "body": "ok"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-fe-p2b", family=family, files=files, entry_file="main.c",
                argv=["in/policy.fe"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "fe-tok-2", "FETCH_REMOTE": "0"},
                    "fs": {
                        "in/policy.fe": "(= n (read-metric \"in/load.num\"))\n(= acc 0)\n(while (< 0 n) (= acc (+ acc n)) (= n (- n 1)))\n(+ acc (bitmix 2 3))\n",
                        "in/load.num": "5\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/policy/verdict", "status": 200, "body": "ok"},
                ],
            ),
        ),
        # Pair 3: Remote Lisp script fetch with 401 refresh vs local fallback
        (
            "w54-c-fe-p3",
            _mk_c_task(
                tid="w54-c-fe-p3a", family=family, files=files, entry_file="main.c",
                argv=["in/policy.fe"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "fe-stale", "FETCH_REMOTE": "1"},
                    "fs": {"in/policy.fe": "(+ 1 1)\n", "in/load.num": "20\n", "out/pending.flag": "x\n"},
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/policy/script", "status": 401, "body": "expired"},
                    {"method": "POST", "url": "http://api.local/v1/auth/refresh", "status": 200, "body": "fe-fresh-8"},
                    {"method": "GET", "url": "http://api.local/v1/policy/script", "status": 200, "body": "(+ (bitmix 9 2) (read-metric \"in/load.num\"))\n"},
                    {"method": "POST", "url": "http://api.local/v1/policy/verdict", "status": 200, "body": "ok"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-fe-p3b", family=family, files=files, entry_file="main.c",
                argv=["in/policy.fe"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "fe-stale", "FETCH_REMOTE": "0"},
                    "fs": {"in/policy.fe": "(+ 12 (read-metric \"in/load.num\"))\n", "in/load.num": "20\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/policy/verdict", "status": 200, "body": "ok"},
                ],
            ),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for pid, ta, tb in pairs:
        ra = export_wave54_c_or_bash_row(ta, oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="train", tier=4, features=feats)
        rb = export_wave54_c_or_bash_row(tb, oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="train", tier=4, features=feats)
        verify_pair_divergence(ra, rb)
        rows.extend([ra, rb])
    return rows


# =============================================================================
# 4. Train Repo 4: DavidLeeds/hashmap (MIT)
# =============================================================================

HASHMAP_DRIVER = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "hashmap_base.h"
#include "w54_http.h"

static size_t str_hash(const void *k) { return hashmap_hash_string((const char *)k); }
static int str_cmp(const void *a, const void *b) { return strcmp((const char *)a, (const char *)b); }

static int cmp_str_ptr(const void *a, const void *b) {
    const char *sa = *(const char * const *)a;
    const char *sb = *(const char * const *)b;
    return strcmp(sa, sb);
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const char *ops_path = argv[1];
    const char *base_url = getenv("API_BASE_URL");
    const char *tok_env = getenv("API_TOKEN");

    FILE *fp = fopen(ops_path, "r");
    if (!fp) return 3;

    struct hashmap_base map;
    hashmap_base_init(&map, str_hash, str_cmp);
    hashmap_base_reserve(&map, 16);

    char keys_pool[32][48];
    char vals_pool[32][64];
    int pool_n = 0;
    int puts = 0, updates = 0, dels = 0, misses = 0;

    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        char cmd[16], k[48], v[64];
        int n = sscanf(line, "%15s %47s %63s", cmd, k, v);
        if (n < 2) continue;
        if (strcmp(cmd, "PUT") == 0 && n == 3 && pool_n < 32) {
            snprintf(keys_pool[pool_n], sizeof(keys_pool[pool_n]), "%s", k);
            snprintf(vals_pool[pool_n], sizeof(vals_pool[pool_n]), "%s", v);
            int idx = pool_n++;
            if (hashmap_base_put(&map, keys_pool[idx], vals_pool[idx]) == 0) {
                puts++;
            } else {
                void *old = NULL;
                hashmap_base_insert(&map, keys_pool[idx], vals_pool[idx], &old);
                updates++;
            }
        } else if (strcmp(cmd, "DEL") == 0) {
            if (hashmap_base_remove(&map, k) != NULL) dels++;
            else misses++;
        } else if (strcmp(cmd, "GET") == 0) {
            if (hashmap_base_get(&map, k) == NULL) misses++;
        }
    }
    fclose(fp);

    const char *sorted_keys[32];
    int sk_n = 0;
    struct hashmap_entry *it = hashmap_base_iter(&map, NULL);
    while (hashmap_base_iter_valid(&map, it) && sk_n < 32) {
        sorted_keys[sk_n++] = (const char *)hashmap_base_iter_get_key(it);
        hashmap_base_iter_next(&map, &it);
    }
    qsort(sorted_keys, (size_t)sk_n, sizeof(sorted_keys[0]), cmp_str_ptr);

    char payload[1024];
    int pos = 0;
    for (int i = 0; i < sk_n; i++) {
        const char *val = (const char *)hashmap_base_get(&map, sorted_keys[i]);
        pos += snprintf(payload + pos, sizeof(payload) - (size_t)pos, "%s=%s\n", sorted_keys[i], val ? val : "");
    }

    FILE *of = fopen("out/state.kv", "w");
    if (of) { fputs(payload, of); fclose(of); }

    int sync_st = 0, tries = 0;
    if (base_url && base_url[0]) {
        HttpResp resp;
        char tok[64] = {0};
        if (tok_env) snprintf(tok, sizeof(tok), "%s", tok_env);
        for (int attempt = 1; attempt <= 2; attempt++) {
            tries = attempt;
            sync_st = w54_http_request(base_url, "POST", "/v1/kv/sync", tok, payload, &resp);
            if (sync_st != 503) break;
        }
        if (sync_st == 200) {
            if (access("out/dirty.lock", F_OK) == 0) unlink("out/dirty.lock");
        } else {
            FILE *df = fopen("out/dirty.lock", "w");
            if (df) { fprintf(df, "sync_failed=%d\n", sync_st); fclose(df); }
        }
    }

    size_t final_size = map.size;
    hashmap_base_cleanup(&map);
    printf("size=%zu puts=%d updates=%d dels=%d misses=%d sync=%d tries=%d\n",
           final_size, puts, updates, dels, misses, sync_st, tries);
    return (sync_st == 0 || sync_st == 200) ? 0 : 1;
}
'''


def _build_hashmap_rows() -> list[dict[str, Any]]:
    repo = "DavidLeeds/hashmap"
    repo_dir, meta = ensure_oss_repo("c", repo)
    vendored = read_oss_files(repo_dir, {
        "include/hashmap_base.h": "include/hashmap_base.h",
        "src/hashmap.c": "src/hashmap.c",
    })
    files = {
        **vendored,
        "w54_http.h": W54_HTTP_H,
        "w54_http.c": W54_HTTP_C,
        "main.c": HASHMAP_DRIVER,
    }
    oss_files = ["include/hashmap_base.h", "src/hashmap.c"]
    family = "w54-c-davidleeds-hashmap-kv"
    feats = ["pointers", "structs", "open-addressing", "hash-iterator"]

    pairs = [
        # Pair 1: Upsert overwrite + delete vs fresh inserts only
        (
            "w54-c-dlhash-p1",
            _mk_c_task(
                tid="w54-c-dlhash-p1a", family=family, files=files, entry_file="main.c",
                argv=["in/ledger.ops"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "hm-tok-1"},
                    "fs": {
                        "in/ledger.ops": "PUT region us-east\nPUT replicas 3\nPUT replicas 5\nDEL region\nGET region\n",
                        "out/dirty.lock": "pending\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/kv/sync", "status": 200, "body": "synced"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-dlhash-p1b", family=family, files=files, entry_file="main.c",
                argv=["in/ledger.ops"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "hm-tok-1"},
                    "fs": {
                        "in/ledger.ops": "PUT region eu-west\nPUT replicas 3\nPUT tier gold\nGET region\n",
                        "out/dirty.lock": "pending\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/kv/sync", "status": 200, "body": "synced"},
                ],
            ),
        ),
        # Pair 2: Sync HTTP 503 retry -> 200 (unlinks dirty.lock) vs persistent 503 (writes dirty.lock)
        (
            "w54-c-dlhash-p2",
            _mk_c_task(
                tid="w54-c-dlhash-p2a", family=family, files=files, entry_file="main.c",
                argv=["in/ledger.ops"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "hm-tok-2"},
                    "fs": {
                        "in/ledger.ops": "PUT alpha 10\nPUT beta 20\nDEL missing\n",
                        "out/dirty.lock": "stale\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/kv/sync", "status": 503, "body": "busy"},
                    {"method": "POST", "url": "http://api.local/v1/kv/sync", "status": 200, "body": "ok"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-dlhash-p2b", family=family, files=files, entry_file="main.c",
                argv=["in/ledger.ops"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "hm-tok-2"},
                    "fs": {"in/ledger.ops": "PUT alpha 10\nPUT beta 20\nDEL missing\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/kv/sync", "status": 503, "body": "busy"},
                    {"method": "POST", "url": "http://api.local/v1/kv/sync", "status": 503, "body": "down"},
                ],
            ),
        ),
        # Pair 3: Multi-key rehash + delete vs overwrite chain
        (
            "w54-c-dlhash-p3",
            _mk_c_task(
                tid="w54-c-dlhash-p3a", family=family, files=files, entry_file="main.c",
                argv=["in/ledger.ops"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "hm-tok-3"},
                    "fs": {
                        "in/ledger.ops": "PUT k1 v1\nPUT k2 v2\nPUT k3 v3\nPUT k4 v4\nDEL k2\nPUT k2 v2b\n",
                        "out/dirty.lock": "x\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/kv/sync", "status": 200, "body": "ok"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-dlhash-p3b", family=family, files=files, entry_file="main.c",
                argv=["in/ledger.ops"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "hm-tok-3"},
                    "fs": {
                        "in/ledger.ops": "PUT k1 v1\nPUT k2 v2\nPUT k3 v3\nDEL k1\nDEL k3\nGET k1\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/kv/sync", "status": 500, "body": "err"},
                ],
            ),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for pid, ta, tb in pairs:
        ra = export_wave54_c_or_bash_row(ta, oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="train", tier=4, features=feats)
        rb = export_wave54_c_or_bash_row(tb, oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="train", tier=4, features=feats)
        verify_pair_divergence(ra, rb)
        rows.extend([ra, rb])
    return rows


# =============================================================================
# 5. Eval Repo 5: skeeto/growable-buf (Unlicense) — Strictly Disjoint Held-Out Eval
# =============================================================================

GROWABLE_BUF_DRIVER = r'''#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "buf.h"
#include "w54_http.h"

typedef struct {
    int32_t id;
    int32_t val;
    unsigned active   : 1;
    unsigned priority : 3;
    unsigned flags    : 4;
} EventRec;

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const char *in_path = argv[1];
    const char *trunc_env = getenv("TRUNC_CAP");
    int trunc_cap = trunc_env ? atoi(trunc_env) : 0;
    const char *base_url = getenv("API_BASE_URL");
    const char *tok_env = getenv("API_TOKEN");

    FILE *fp = fopen(in_path, "r");
    if (!fp) return 3;

    EventRec *arr = NULL;
    int pops = 0, clears = 0;
    int32_t popped_sum = 0;

    char line[128];
    while (fgets(line, sizeof(line), fp)) {
        char cmd[16];
        int id = 0, val = 0, act = 0, prio = 0;
        int n = sscanf(line, "%15s %d %d %d %d", cmd, &id, &val, &act, &prio);
        if (n < 1) continue;
        if (strcmp(cmd, "PUSH") == 0 && n == 5) {
            EventRec e;
            e.id = id;
            e.val = val;
            e.active = (unsigned)(act != 0);
            e.priority = (unsigned)(prio & 7);
            e.flags = (unsigned)((id + prio) & 15);
            buf_push(arr, e);
        } else if (strcmp(cmd, "POP") == 0) {
            if (buf_size(arr) > 0) {
                EventRec e = buf_pop(arr);
                popped_sum += e.val;
                pops++;
            }
        } else if (strcmp(cmd, "CLEAR") == 0) {
            buf_clear(arr);
            clears++;
        }
    }
    fclose(fp);

    if (trunc_cap > 0 && arr != NULL) {
        buf_trunc(arr, (ptrdiff_t)trunc_cap);
    }

    size_t sz = buf_size(arr);
    size_t cap = buf_capacity(arr);
    int32_t active_sum = 0;
    unsigned prio_xor = 0;
    for (size_t i = 0; i < sz; i++) {
        if (arr[i].active) active_sum += arr[i].val;
        prio_xor ^= arr[i].priority;
    }

    char report[512];
    snprintf(report, sizeof(report),
        "size=%zu cap=%zu active_sum=%d prio_xor=%u pops=%d popped_sum=%d clears=%d\n",
        sz, cap, active_sum, prio_xor, pops, popped_sum, clears);

    FILE *of = fopen("out/buffer_report.txt", "w");
    if (of) { fputs(report, of); fclose(of); }

    int over_cap = (sz > 8);
    if (over_cap) {
        FILE *ff = fopen("out/overflow.flag", "w");
        if (ff) { fprintf(ff, "sz=%zu cap=%zu\n", sz, cap); fclose(ff); }
    } else {
        if (access("out/overflow.flag", F_OK) == 0) unlink("out/overflow.flag");
    }

    int post_st = 0, refreshed = 0;
    if (base_url && base_url[0]) {
        HttpResp resp;
        char tok[64] = {0};
        if (tok_env) snprintf(tok, sizeof(tok), "%s", tok_env);
        post_st = w54_http_request(base_url, "POST", "/v1/buf/report", tok, report, &resp);
        if (post_st == 401) {
            HttpResp rf;
            char body[128];
            snprintf(body, sizeof(body), "token=%s", tok);
            if (w54_http_request(base_url, "POST", "/v1/auth/refresh", NULL, body, &rf) == 200) {
                size_t l = strlen(rf.body);
                while (l > 0 && (rf.body[l - 1] == '\n' || rf.body[l - 1] == '\r')) rf.body[--l] = '\0';
                refreshed = 1;
                post_st = w54_http_request(base_url, "POST", "/v1/buf/report", rf.body, report, &resp);
            }
        }
    }

    buf_free(arr);
    printf("size=%zu cap=%zu active_sum=%d prio_xor=%u pops=%d over=%d post=%d refreshed=%d\n",
           sz, cap, active_sum, prio_xor, pops, over_cap, post_st, refreshed);
    return over_cap ? 1 : 0;
}
'''


def _build_growable_buf_rows() -> list[dict[str, Any]]:
    repo = "skeeto/growable-buf"
    repo_dir, meta = ensure_oss_repo("c", repo)
    vendored = read_oss_files(repo_dir, {"buf.h": "buf.h"})
    files = {
        **vendored,
        "w54_http.h": W54_HTTP_H,
        "w54_http.c": W54_HTTP_C,
        "main.c": GROWABLE_BUF_DRIVER,
    }
    oss_files = ["buf.h"]
    family = "w54-c-growable-buf-hidden-hdr"
    feats = ["pointers", "hidden-header-macros", "bitfields", "capacity-doubling"]

    nine_pushes = "\n".join(f"PUSH {i} {10 * i} {i % 2} {(i % 5) + 1}" for i in range(1, 10)) + "\n"
    pairs = [
        # Pair 1: Capacity doubles from 8 -> 16 (over_cap=1) vs TRUNC_CAP=5 (unlinks overflow.flag)
        (
            "w54-c-gbuf-p1",
            _mk_c_task(
                tid="w54-c-gbuf-p1a", family=family, files=files, entry_file="main.c",
                argv=["in/events.txt"],
                initial_world={
                    "env": {"TRUNC_CAP": "0", "API_BASE_URL": "http://api.local", "API_TOKEN": "gb-tok-1"},
                    "fs": {"in/events.txt": nine_pushes},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/buf/report", "status": 200, "body": "ok"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-gbuf-p1b", family=family, files=files, entry_file="main.c",
                argv=["in/events.txt"],
                initial_world={
                    "env": {"TRUNC_CAP": "5", "API_BASE_URL": "http://api.local", "API_TOKEN": "gb-tok-1"},
                    "fs": {"in/events.txt": nine_pushes, "out/overflow.flag": "old\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/buf/report", "status": 200, "body": "ok"},
                ],
            ),
        ),
        # Pair 2: POP sequence vs CLEAR + PUSH
        (
            "w54-c-gbuf-p2",
            _mk_c_task(
                tid="w54-c-gbuf-p2a", family=family, files=files, entry_file="main.c",
                argv=["in/events.txt"],
                initial_world={
                    "env": {"TRUNC_CAP": "0", "API_BASE_URL": "http://api.local", "API_TOKEN": "gb-tok-2"},
                    "fs": {
                        "in/events.txt": "PUSH 1 25 1 3\nPUSH 2 40 1 6\nPUSH 3 15 0 2\nPOP\nPUSH 4 30 1 5\n",
                        "out/overflow.flag": "stale\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/buf/report", "status": 200, "body": "ok"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-gbuf-p2b", family=family, files=files, entry_file="main.c",
                argv=["in/events.txt"],
                initial_world={
                    "env": {"TRUNC_CAP": "0", "API_BASE_URL": "http://api.local", "API_TOKEN": "gb-tok-2"},
                    "fs": {
                        "in/events.txt": "PUSH 1 25 1 3\nPUSH 2 40 1 6\nCLEAR\nPUSH 4 30 1 5\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/buf/report", "status": 200, "body": "ok"},
                ],
            ),
        ),
        # Pair 3: 401 token refresh vs direct 201 + bitfield mask check
        (
            "w54-c-gbuf-p3",
            _mk_c_task(
                tid="w54-c-gbuf-p3a", family=family, files=files, entry_file="main.c",
                argv=["in/events.txt"],
                initial_world={
                    "env": {"TRUNC_CAP": "4", "API_BASE_URL": "http://api.local", "API_TOKEN": "gb-old"},
                    "fs": {
                        "in/events.txt": "PUSH 1 11 1 7\nPUSH 2 22 0 4\nPUSH 3 33 1 2\nPUSH 4 44 1 1\nPUSH 5 55 1 6\n",
                        "out/overflow.flag": "stale\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/buf/report", "status": 401, "body": "expired"},
                    {"method": "POST", "url": "http://api.local/v1/auth/refresh", "status": 200, "body": "gb-new-7"},
                    {"method": "POST", "url": "http://api.local/v1/buf/report", "status": 201, "body": "ok"},
                ],
            ),
            _mk_c_task(
                tid="w54-c-gbuf-p3b", family=family, files=files, entry_file="main.c",
                argv=["in/events.txt"],
                initial_world={
                    "env": {"TRUNC_CAP": "0", "API_BASE_URL": "http://api.local", "API_TOKEN": "gb-old"},
                    "fs": {
                        "in/events.txt": "PUSH 1 11 1 7\nPUSH 2 22 0 4\nPUSH 3 33 1 2\nPOP\nPOP\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/buf/report", "status": 201, "body": "ok"},
                ],
            ),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for pid, ta, tb in pairs:
        ra = export_wave54_c_or_bash_row(ta, oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="eval", tier=4, features=feats)
        rb = export_wave54_c_or_bash_row(tb, oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="eval", tier=4, features=feats)
        verify_pair_divergence(ra, rb)
        rows.extend([ra, rb])
    return rows


def build_track_c_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for builder in (
        _build_json_maker_rows,
        _build_dmt_rows,
        _build_fe_rows,
        _build_hashmap_rows,
        _build_growable_buf_rows,
    ):
        rows.extend(builder())
    return rows


if __name__ == "__main__":
    out = build_track_c_rows()
    print(f"Track 1 (c_hard_bridge): {len(out)} rows built")
