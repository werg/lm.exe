#!/usr/bin/env python3
"""Wave 55 — Track 1 (`c_syscall_stateful`): Real-OSS C early lock/config/fd/HTTP
syscall ordering, errno/ENOENT file-exists branching, and stateful FS/env/HTTP mutations.

5 brand-new disjoint permissive-licensed GitHub OSS C repos x 6 tasks (3 divergent pairs) = 30 rows:
  Train (4 repos, 24 rows):
    1. jacketizer/libyuarel        (MIT) - zero-copy C URL & query parser (`yuarel.c`, `yuarel.h`)
    2. iafonov/multipart-parser-c  (MIT) - streaming multipart/form-data parser (`multipart_parser.c`, `multipart_parser.h`)
    3. littlstar/b64.c             (MIT) - C Base64 encoder/decoder (`b64.h`, `encode.c`, `decode.c`, `buffer.c`)
    4. clibs/hash                  (MIT) - khash-based string->ptr hash table (`hash.c`, `hash.h`, `khash.h`)
  Eval (1 repo, 6 rows):
    5. likle/cargs                 (MIT) - cross-platform C CLI option parser (`include/cargs.h`, `src/cargs.c`)
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from wave55_common import (  # noqa: E402
    ensure_oss_repo,
    export_wave55_c_or_bash_row,
    normalize_http_fixtures,
    read_oss_files,
    verify_pair_divergence,
)

W55_HTTP_H = r'''#ifndef W55_HTTP_H
#define W55_HTTP_H

typedef struct {
    int status;
    char body[4096];
} HttpResp;

int w55_http_request(
    const char *base_url,
    const char *method,
    const char *path,
    const char *token,
    const char *req_body,
    HttpResp *out
);

int w55_http_get_retry(
    const char *base_url,
    const char *path,
    const char *token,
    int max_attempts,
    HttpResp *out,
    int *tries_out
);

int w55_http_get_refresh(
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

W55_HTTP_C = r'''#include "w55_http.h"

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

int w55_http_request(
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

int w55_http_get_retry(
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
        st = w55_http_request(base_url, "GET", path, token, NULL, out);
        if (st != 503 && st != 429) break;
    }
    if (tries_out) *tries_out = tries;
    return st;
}

int w55_http_get_refresh(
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
    int st = w55_http_request(base_url, "GET", path, token_out, NULL, out);
    if (st == 401) {
        HttpResp rf;
        char body[128];
        snprintf(body, sizeof(body), "token=%s", token_out);
        int rst = w55_http_request(base_url, "POST", "/v1/auth/refresh", NULL, body, &rf);
        if (rst == 200) {
            size_t n = strlen(rf.body);
            while (n > 0 && (rf.body[n - 1] == '\n' || rf.body[n - 1] == '\r')) rf.body[--n] = '\0';
            snprintf(token_out, (size_t)token_cap, "%s", rf.body);
            refreshed = 1;
            st = w55_http_request(base_url, "GET", path, token_out, NULL, out);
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
# 1. Train Repo 1: jacketizer/libyuarel (MIT)
# =============================================================================

YUAREL_DRIVER = r'''#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "yuarel.h"
#include "w55_http.h"

static void trim_nl(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = '\0';
}

static int read_file_opt(const char *path, char *buf, size_t cap, int *err_out) {
    errno = 0;
    FILE *fp = fopen(path, "r");
    if (!fp) {
        if (err_out) *err_out = errno;
        return -1;
    }
    size_t n = fread(buf, 1, cap - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    trim_nl(buf);
    return (int)n;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    mkdir("out", 0755);
    const char *route_file = argv[1];
    const char *base_url = getenv("API_BASE_URL");
    const char *token_env = getenv("API_TOKEN");
    const char *force_env = getenv("FORCE_UNLOCK");
    int force_unlock = (force_env && strcmp(force_env, "1") == 0);

    /* Step 1: Check lockfile BEFORE reading route config or making any HTTP call. */
    char lock_holder[128] = {0};
    int lock_err = 0;
    int locked = read_file_opt("locks/route.lock", lock_holder, sizeof(lock_holder), &lock_err) >= 0;
    if (locked && !force_unlock) {
        FILE *df = fopen("out/deferred.log", "w");
        if (df) {
            fprintf(df, "blocked_by=%s file=%s\n", lock_holder, route_file);
            fclose(df);
        }
        int post_st = 0;
        if (base_url && base_url[0]) {
            HttpResp pr;
            char body[256];
            snprintf(body, sizeof(body), "status=locked holder=%s", lock_holder);
            post_st = w55_http_request(base_url, "POST", "/v1/routes/audit", token_env, body, &pr);
        }
        printf("state=locked holder=%s post=%d\n", lock_holder, post_st);
        return 10;
    }
    if (locked && force_unlock) {
        unlink("locks/route.lock");
    }

    /* Step 2: Read route URL file; on ENOENT fetch fallback URL over HTTP. */
    char url_buf[512] = {0};
    int cfg_err = 0;
    int from_remote = 0;
    char active_tok[64] = {0};
    if (token_env) snprintf(active_tok, sizeof(active_tok), "%s", token_env);
    int refreshed = 0;

    if (read_file_opt(route_file, url_buf, sizeof(url_buf), &cfg_err) < 0) {
        if (cfg_err != ENOENT || !base_url || !base_url[0]) {
            fprintf(stderr, "route_missing errno=%d\n", cfg_err);
            return 3;
        }
        HttpResp gr;
        int st = w55_http_get_refresh(
            base_url, "/v1/routes/default", active_tok, active_tok, sizeof(active_tok), &gr, &refreshed
        );
        if (st != 200) {
            fprintf(stderr, "remote_default_failed status=%d\n", st);
            return 4;
        }
        snprintf(url_buf, sizeof(url_buf), "%s", gr.body);
        trim_nl(url_buf);
        from_remote = 1;
        FILE *cf = fopen("out/cached_route.url", "w");
        if (cf) {
            fprintf(cf, "%s\n", url_buf);
            fclose(cf);
        }
    }

    /* Step 3: Parse URL & query string in-place using real OSS libyuarel. */
    char work[512];
    snprintf(work, sizeof(work), "%s", url_buf);
    struct yuarel u;
    if (yuarel_parse(&u, work) != 0) {
        FILE *ef = fopen("out/invalid.log", "w");
        if (ef) {
            fprintf(ef, "invalid_url=%s\n", url_buf);
            fclose(ef);
        }
        printf("state=invalid_url\n");
        return 5;
    }

    char *parts[8];
    int nparts = u.path ? yuarel_split_path(u.path, parts, 8) : 0;
    struct yuarel_param params[8];
    int nparams = u.query ? yuarel_parse_query(u.query, '&', params, 8) : 0;

    const char *region = "global";
    int weight = 1;
    for (int i = 0; i < nparams; i++) {
        if (params[i].val) yuarel_url_decode(params[i].val);
        if (params[i].key && strcmp(params[i].key, "region") == 0 && params[i].val) {
            region = params[i].val;
        } else if (params[i].key && strcmp(params[i].key, "weight") == 0 && params[i].val) {
            weight = atoi(params[i].val);
        }
    }

    /* Step 4: Write resolved route table & remove stale deferred.log if present. */
    if (access("out/deferred.log", F_OK) == 0) {
        unlink("out/deferred.log");
    }
    FILE *rf = fopen("out/resolved.route", "w");
    if (rf) {
        fprintf(
            rf,
            "scheme=%s host=%s port=%d segs=%d first=%s region=%s weight=%d remote=%d\n",
            u.scheme ? u.scheme : "none",
            u.host ? u.host : "none",
            u.port,
            nparts,
            (nparts > 0 && parts[0]) ? parts[0] : "root",
            region,
            weight,
            from_remote
        );
        fclose(rf);
    }

    int post_st = 0;
    if (base_url && base_url[0]) {
        HttpResp pr;
        char body[256];
        snprintf(
            body, sizeof(body),
            "host=%s port=%d segs=%d region=%s weight=%d forced=%d",
            u.host ? u.host : "none", u.port, nparts, region, weight, force_unlock
        );
        post_st = w55_http_request(base_url, "POST", "/v1/routes/apply", active_tok, body, &pr);
    }

    printf(
        "state=applied host=%s port=%d segs=%d region=%s weight=%d remote=%d refreshed=%d forced=%d post=%d\n",
        u.host ? u.host : "none",
        u.port,
        nparts,
        region,
        weight,
        from_remote,
        refreshed,
        force_unlock,
        post_st
    );
    return 0;
}
'''


def _build_yuarel_rows() -> list[dict[str, Any]]:
    repo = "jacketizer/libyuarel"
    repo_dir, meta = ensure_oss_repo("c", repo)
    vendored = read_oss_files(repo_dir, {"yuarel.c": "yuarel.c", "yuarel.h": "yuarel.h"})
    files = {**vendored, "w55_http.h": W55_HTTP_H, "w55_http.c": W55_HTTP_C, "main.c": YUAREL_DRIVER}
    oss_files = ["yuarel.c", "yuarel.h"]
    family = "w55-c-yuarel-lock-route"
    feats = ["lockfile-branch", "errno-enoent", "url-parser", "http-refresh"]

    pairs = [
        # Pair 1: Lock absent (applies & unlinks stale deferred.log) vs Lock present (early Step-1 abort rc=10)
        (
            "w55-c-yuarel-p1",
            {
                "id": "w55-c-yuarel-p1a",
                "argv": ["cfg/route.url"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rt_ok"},
                    "fs": {
                        "cfg/route.url": "https://edge.prod.internal:8443/v2/ingest/events?region=us%2Deast&weight=7\n",
                        "out/deferred.log": "stale\n",
                    },
                },
                "http": [{"method": "POST", "path": "/v1/routes/apply", "status": 200, "body": "ok"}],
            },
            {
                "id": "w55-c-yuarel-p1b",
                "argv": ["cfg/route.url"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rt_ok"},
                    "fs": {
                        "locks/route.lock": "deployer-pid-4412\n",
                        "cfg/route.url": "https://edge.prod.internal:8443/v2/ingest/events?region=us%2Deast&weight=7\n",
                    },
                },
                "http": [{"method": "POST", "path": "/v1/routes/audit", "status": 202, "body": "noted"}],
            },
        ),
        # Pair 2: Lock present with FORCE_UNLOCK=1 (unlinks lock, applies) vs missing route ENOENT -> HTTP 401 refresh fallback
        (
            "w55-c-yuarel-p2",
            {
                "id": "w55-c-yuarel-p2a",
                "argv": ["cfg/route.url"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rt_adm", "FORCE_UNLOCK": "1"},
                    "fs": {
                        "locks/route.lock": "stale-worker-7\n",
                        "cfg/route.url": "http://cache.eu.local:9000/api/shards?region=eu%2Bwest&weight=3\n",
                    },
                },
                "http": [{"method": "POST", "path": "/v1/routes/apply", "status": 201, "body": "created"}],
            },
            {
                "id": "w55-c-yuarel-p2b",
                "argv": ["cfg/missing.url"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rt_expired"},
                    "fs": {"out/placeholder.txt": "init\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/routes/default", "status": 401, "body": "expired"},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "rt_fresh_99\n"},
                    {"method": "GET", "path": "/v1/routes/default", "status": 200, "body": "https://fallback.net:443/v1/relay?region=ap%2Dsouth&weight=5\n"},
                    {"method": "POST", "path": "/v1/routes/apply", "status": 200, "body": "applied"},
                ],
            },
        ),
        # Pair 3: Valid percent-encoded URL vs malformed URL (rc=5)
        (
            "w55-c-yuarel-p3",
            {
                "id": "w55-c-yuarel-p3a",
                "argv": ["cfg/route.url"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rt_v3"},
                    "fs": {"cfg/route.url": "https://gw.mesh.io:7443/a/b/c?region=ca%2Dcentral&weight=12#frag\n"},
                },
                "http": [{"method": "POST", "path": "/v1/routes/apply", "status": 200, "body": "ok"}],
            },
            {
                "id": "w55-c-yuarel-p3b",
                "argv": ["cfg/route.url"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rt_v3"},
                    "fs": {"cfg/route.url": "://broken-no-scheme\n"},
                },
                "http": [],
            },
        ),
    ]

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = export_wave55_c_or_bash_row(
            _mk_c_task(tid=a["id"], family=family, files=files, entry_file="main.c", argv=a["argv"], initial_world=a["world"], http_fixtures=a["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="train", tier=4, features=feats,
        )
        rb = export_wave55_c_or_bash_row(
            _mk_c_task(tid=b["id"], family=family, files=files, entry_file="main.c", argv=b["argv"], initial_world=b["world"], http_fixtures=b["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="train", tier=4, features=feats,
        )
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


# =============================================================================
# 2. Train Repo 2: iafonov/multipart-parser-c (MIT)
# =============================================================================

MULTIPART_DRIVER = r'''#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "multipart_parser.h"
#include "w55_http.h"

typedef struct {
    int parts;
    int headers;
    int body_done;
    size_t total_bytes;
    char last_hdr[64];
    char names[128];
    char data_summary[256];
} MpAcc;

static int on_hdr_field(multipart_parser *p, const char *at, size_t len) {
    MpAcc *a = (MpAcc *)multipart_parser_get_data(p);
    size_t n = len < sizeof(a->last_hdr) - 1 ? len : sizeof(a->last_hdr) - 1;
    memcpy(a->last_hdr, at, n);
    a->last_hdr[n] = '\0';
    a->headers++;
    return 0;
}

static int on_hdr_val(multipart_parser *p, const char *at, size_t len) {
    MpAcc *a = (MpAcc *)multipart_parser_get_data(p);
    if (strstr(a->last_hdr, "Disposition") != NULL) {
        const char *nm = strstr(at, "name=\"");
        if (nm && (size_t)(nm - at) < len) {
            nm += 6;
            const char *end = memchr(nm, '"', len - (size_t)(nm - at));
            if (end) {
                size_t nl = (size_t)(end - nm);
                size_t cur = strlen(a->names);
                if (cur > 0 && cur + 1 < sizeof(a->names)) a->names[cur++] = ',';
                if (cur + nl < sizeof(a->names) - 1) {
                    memcpy(a->names + cur, nm, nl);
                    a->names[cur + nl] = '\0';
                }
            }
        }
    }
    return 0;
}

static int on_part_begin(multipart_parser *p) {
    MpAcc *a = (MpAcc *)multipart_parser_get_data(p);
    a->parts++;
    return 0;
}

static int on_part_data(multipart_parser *p, const char *at, size_t len) {
    MpAcc *a = (MpAcc *)multipart_parser_get_data(p);
    a->total_bytes += len;
    size_t cur = strlen(a->data_summary);
    if (cur > 0 && cur + 1 < sizeof(a->data_summary)) a->data_summary[cur++] = '|';
    for (size_t i = 0; i < len && cur + 1 < sizeof(a->data_summary); i++) {
        char c = at[i];
        if (c == '\r' || c == '\n') continue;
        a->data_summary[cur++] = c;
    }
    a->data_summary[cur] = '\0';
    return 0;
}

static int on_body_end(multipart_parser *p) {
    MpAcc *a = (MpAcc *)multipart_parser_get_data(p);
    a->body_done = 1;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    mkdir("out", 0755);
    const char *boundary = argv[1];
    const char *body_path = argv[2];

    const char *base_url = getenv("API_BASE_URL");
    const char *tok = getenv("API_TOKEN");

    /* Step 1: Check freeze flag before reading upload payload. */
    FILE *ff = fopen("state/ingest.frozen", "r");
    if (ff) {
        char reason[64] = {0};
        size_t rn = fread(reason, 1, sizeof(reason) - 1, ff);
        fclose(ff);
        while (rn > 0 && (reason[rn - 1] == '\n' || reason[rn - 1] == '\r')) reason[--rn] = '\0';
        FILE *of = fopen("out/rejected.txt", "w");
        if (of) {
            fprintf(of, "frozen=%s\n", reason);
            fclose(of);
        }
        printf("status=frozen reason=%s\n", reason);
        return 12;
    }

    /* Step 2: Open multipart payload; handle ENOENT cleanly. */
    errno = 0;
    FILE *bf = fopen(body_path, "r");
    if (!bf) {
        int e = errno;
        FILE *ef = fopen("out/missing.txt", "w");
        if (ef) {
            fprintf(ef, "missing=%s enoent=%d\n", body_path, e == ENOENT ? 1 : 0);
            fclose(ef);
        }
        printf("status=missing enoent=%d\n", e == ENOENT ? 1 : 0);
        return 3;
    }
    char raw[4096];
    size_t raw_len = fread(raw, 1, sizeof(raw) - 1, bf);
    fclose(bf);
    raw[raw_len] = '\0';

    /* Step 3: Parse multipart stream using real OSS multipart_parser. */
    multipart_parser_settings st;
    memset(&st, 0, sizeof(st));
    st.on_header_field = on_hdr_field;
    st.on_header_value = on_hdr_val;
    st.on_part_data_begin = on_part_begin;
    st.on_part_data = on_part_data;
    st.on_body_end = on_body_end;

    MpAcc acc;
    memset(&acc, 0, sizeof(acc));
    multipart_parser *mp = multipart_parser_init(boundary, &st);
    multipart_parser_set_data(mp, &acc);
    size_t parsed = multipart_parser_execute(mp, raw, raw_len);
    multipart_parser_free(mp);

    int tries = 0;
    int policy_st = 0;
    char policy_tag[64] = "local";
    if (base_url && base_url[0]) {
        HttpResp gr;
        policy_st = w55_http_get_retry(base_url, "/v1/upload/policy", tok, 3, &gr, &tries);
        if (policy_st == 200) {
            size_t gl = strlen(gr.body);
            while (gl > 0 && (gr.body[gl - 1] == '\n' || gr.body[gl - 1] == '\r')) gr.body[--gl] = '\0';
            snprintf(policy_tag, sizeof(policy_tag), "%s", gr.body);
        }
    }

    if (access("out/rejected.txt", F_OK) == 0) unlink("out/rejected.txt");
    FILE *outf = fopen("out/parts.manifest", "w");
    if (outf) {
        fprintf(
            outf,
            "parts=%d headers=%d bytes=%zu done=%d names=%s data=%s policy=%s\n",
            acc.parts, acc.headers, acc.total_bytes, acc.body_done, acc.names, acc.data_summary, policy_tag
        );
        fclose(outf);
    }

    int post_st = 0;
    if (base_url && base_url[0]) {
        HttpResp pr;
        char pbody[256];
        snprintf(
            pbody, sizeof(pbody),
            "parts=%d bytes=%zu names=%s policy=%s",
            acc.parts, acc.total_bytes, acc.names, policy_tag
        );
        post_st = w55_http_request(base_url, "POST", "/v1/upload/commit", tok, pbody, &pr);
    }

    printf(
        "status=ok parsed=%zu parts=%d headers=%d bytes=%zu done=%d names=%s tries=%d policy=%s post=%d\n",
        parsed, acc.parts, acc.headers, acc.total_bytes, acc.body_done, acc.names, tries, policy_tag, post_st
    );
    return acc.body_done ? 0 : 6;
}
'''


def _build_multipart_rows() -> list[dict[str, Any]]:
    repo = "iafonov/multipart-parser-c"
    repo_dir, meta = ensure_oss_repo("c", repo)
    vendored = read_oss_files(
        repo_dir,
        {"multipart_parser.c": "multipart_parser.c", "multipart_parser.h": "multipart_parser.h"},
    )
    files = {**vendored, "w55_http.h": W55_HTTP_H, "w55_http.c": W55_HTTP_C, "main.c": MULTIPART_DRIVER}
    oss_files = ["multipart_parser.c", "multipart_parser.h"]
    family = "w55-c-multipart-freeze-stream"
    feats = ["freeze-flag-branch", "errno-enoent", "streaming-parser", "http-retry"]

    mp_two = (
        "--BND42\r\n"
        "Content-Disposition: form-data; name=\"meta\"\r\n\r\n"
        "env=prod\r\n"
        "--BND42\r\n"
        "Content-Disposition: form-data; name=\"blob\"\r\n\r\n"
        "alpha123\r\n"
        "--BND42--\r\n"
    )
    mp_one = (
        "--BND42\r\n"
        "Content-Disposition: form-data; name=\"note\"\r\n\r\n"
        "single-part\r\n"
        "--BND42--\r\n"
    )

    pairs = [
        # Pair 1: Unfrozen (parses 2 parts, HTTP GET 503->200 retry + POST, unlinks stale rejected.txt) vs Frozen (Step-1 abort rc=12)
        (
            "w55-c-mp-p1",
            {
                "id": "w55-c-mp-p1a",
                "argv": ["--BND42", "in/upload.mime"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "mp_tok1"},
                    "fs": {"in/upload.mime": mp_two, "out/rejected.txt": "old\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/upload/policy", "status": 503, "body": "busy"},
                    {"method": "GET", "path": "/v1/upload/policy", "status": 200, "body": "strict-v2\n"},
                    {"method": "POST", "path": "/v1/upload/commit", "status": 200, "body": "committed"},
                ],
            },
            {
                "id": "w55-c-mp-p1b",
                "argv": ["--BND42", "in/upload.mime"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "mp_tok1"},
                    "fs": {"state/ingest.frozen": "maintenance-window\n", "in/upload.mime": mp_two},
                },
                "http": [],
            },
        ),
        # Pair 2: Valid 1-part upload vs ENOENT missing payload (rc=3)
        (
            "w55-c-mp-p2",
            {
                "id": "w55-c-mp-p2a",
                "argv": ["--BND42", "in/one.mime"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "mp_tok2"},
                    "fs": {"in/one.mime": mp_one},
                },
                "http": [
                    {"method": "GET", "path": "/v1/upload/policy", "status": 200, "body": "fast-v1\n"},
                    {"method": "POST", "path": "/v1/upload/commit", "status": 201, "body": "ok"},
                ],
            },
            {
                "id": "w55-c-mp-p2b",
                "argv": ["--BND42", "in/absent.mime"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "mp_tok2"},
                    "fs": {"in/one.mime": mp_one},
                },
                "http": [],
            },
        ),
        # Pair 3: Complete multipart (done=1, rc=0) vs truncated multipart missing closing boundary (done=0, rc=6)
        (
            "w55-c-mp-p3",
            {
                "id": "w55-c-mp-p3a",
                "argv": ["--BND42", "in/full.mime"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "mp_tok3"},
                    "fs": {"in/full.mime": mp_two},
                },
                "http": [
                    {"method": "GET", "path": "/v1/upload/policy", "status": 200, "body": "audit\n"},
                    {"method": "POST", "path": "/v1/upload/commit", "status": 200, "body": "ok"},
                ],
            },
            {
                "id": "w55-c-mp-p3b",
                "argv": ["--BND42", "in/trunc.mime"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "mp_tok3"},
                    "fs": {
                        "in/trunc.mime": "--BND42\r\nContent-Disposition: form-data; name=\"cut\"\r\n\r\npartial-no-end",
                    },
                },
                "http": [
                    {"method": "GET", "path": "/v1/upload/policy", "status": 200, "body": "audit\n"},
                    {"method": "POST", "path": "/v1/upload/commit", "status": 202, "body": "partial"},
                ],
            },
        ),
    ]

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = export_wave55_c_or_bash_row(
            _mk_c_task(tid=a["id"], family=family, files=files, entry_file="main.c", argv=a["argv"], initial_world=a["world"], http_fixtures=a["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="train", tier=4, features=feats,
        )
        rb = export_wave55_c_or_bash_row(
            _mk_c_task(tid=b["id"], family=family, files=files, entry_file="main.c", argv=b["argv"], initial_world=b["world"], http_fixtures=b["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="train", tier=4, features=feats,
        )
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


# =============================================================================
# 3. Train Repo 3: littlstar/b64.c (MIT)
# =============================================================================

B64_DRIVER = r'''#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "b64.h"
#include "w55_http.h"

static void chomp(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = '\0';
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    mkdir("out", 0755);
    const char *mode = argv[1]; /* "encode" or "decode" */
    const char *src_path = argv[2];

    const char *base_url = getenv("API_BASE_URL");
    const char *tok_env = getenv("API_TOKEN");
    char active_tok[64] = {0};
    if (tok_env) snprintf(active_tok, sizeof(active_tok), "%s", tok_env);

    /* Step 1: Check optional local override token file before any HTTP request. */
    int tok_from_file = 0;
    FILE *tf = fopen("secrets/token.override", "r");
    if (tf) {
        size_t tn = fread(active_tok, 1, sizeof(active_tok) - 1, tf);
        fclose(tf);
        active_tok[tn] = '\0';
        chomp(active_tok);
        tok_from_file = 1;
    }

    /* Step 2: Check payload file existence; on ENOENT fetch seed from remote HTTP with refresh. */
    char input[1024] = {0};
    int from_http = 0, refreshed = 0;
    errno = 0;
    FILE *sf = fopen(src_path, "r");
    if (sf) {
        size_t n = fread(input, 1, sizeof(input) - 1, sf);
        fclose(sf);
        input[n] = '\0';
        chomp(input);
    } else if (errno == ENOENT && base_url && base_url[0]) {
        HttpResp gr;
        int st = w55_http_get_refresh(
            base_url, "/v1/vault/seed", active_tok, active_tok, sizeof(active_tok), &gr, &refreshed
        );
        if (st != 200) {
            fprintf(stderr, "vault_err=%d\n", st);
            return 4;
        }
        snprintf(input, sizeof(input), "%s", gr.body);
        chomp(input);
        from_http = 1;
    } else {
        fprintf(stderr, "open_err=%d\n", errno);
        return 3;
    }

    /* Step 3: Execute real OSS littlstar/b64.c encode or decode. */
    char result[1024] = {0};
    size_t out_len = 0;
    if (strcmp(mode, "encode") == 0) {
        char *enc = b64_encode((const unsigned char *)input, strlen(input));
        if (!enc) return 5;
        snprintf(result, sizeof(result), "%s", enc);
        out_len = strlen(result);
        free(enc);
    } else {
        unsigned char *dec = b64_decode_ex(input, strlen(input), &out_len);
        if (!dec) return 6;
        size_t copy_n = out_len < sizeof(result) - 1 ? out_len : sizeof(result) - 1;
        memcpy(result, dec, copy_n);
        result[copy_n] = '\0';
        free(dec);
    }

    /* Step 4: Write transformed payload and unlink consumed one-shot override token. */
    FILE *of = fopen("out/b64_result.txt", "w");
    if (of) {
        fprintf(of, "%s\n", result);
        fclose(of);
    }
    if (tok_from_file) {
        unlink("secrets/token.override");
    }

    int post_st = 0;
    if (base_url && base_url[0]) {
        HttpResp pr;
        char body[256];
        snprintf(body, sizeof(body), "mode=%s len=%zu out=%s", mode, out_len, result);
        post_st = w55_http_request(base_url, "POST", "/v1/vault/record", active_tok, body, &pr);
    }

    printf(
        "mode=%s out=%s len=%zu tok_file=%d from_http=%d refreshed=%d post=%d\n",
        mode, result, out_len, tok_from_file, from_http, refreshed, post_st
    );
    return 0;
}
'''


def _build_b64_rows() -> list[dict[str, Any]]:
    repo = "littlstar/b64.c"
    repo_dir, meta = ensure_oss_repo("c", repo)
    vendored = read_oss_files(
        repo_dir,
        {"b64.h": "b64.h", "encode.c": "encode.c", "decode.c": "decode.c", "buffer.c": "buffer.c"},
    )
    files = {**vendored, "w55_http.h": W55_HTTP_H, "w55_http.c": W55_HTTP_C, "main.c": B64_DRIVER}
    oss_files = ["b64.h", "encode.c", "decode.c", "buffer.c"]
    family = "w55-c-b64-vault-syscall"
    feats = ["override-token-unlink", "errno-enoent", "base64-codec", "http-refresh"]

    pairs = [
        # Pair 1: Local override token present (consumed & unlinked!) vs no override token (env token used)
        (
            "w55-c-b64-p1",
            {
                "id": "w55-c-b64-p1a",
                "argv": ["encode", "in/msg.txt"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "env_old"},
                    "fs": {"secrets/token.override": "ovr_live_77\n", "in/msg.txt": "hello-w55\n"},
                },
                "http": [{"method": "POST", "path": "/v1/vault/record", "status": 200, "body": "ok"}],
            },
            {
                "id": "w55-c-b64-p1b",
                "argv": ["encode", "in/msg.txt"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "env_live"},
                    "fs": {"in/msg.txt": "hello-w55\n"},
                },
                "http": [{"method": "POST", "path": "/v1/vault/record", "status": 200, "body": "ok"}],
            },
        ),
        # Pair 2: Decode local file vs ENOENT triggers HTTP 401->refresh->200 seed fetch then decode
        (
            "w55-c-b64-p2",
            {
                "id": "w55-c-b64-p2a",
                "argv": ["decode", "in/blob.b64"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "tok_dec"},
                    "fs": {"in/blob.b64": "c3lzY2FsbC1vaw==\n"},
                },
                "http": [{"method": "POST", "path": "/v1/vault/record", "status": 200, "body": "ok"}],
            },
            {
                "id": "w55-c-b64-p2b",
                "argv": ["decode", "in/missing.b64"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "tok_stale"},
                    "fs": {"in/other.txt": "noop\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/vault/seed", "status": 401, "body": "denied"},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "tok_new_8\n"},
                    {"method": "GET", "path": "/v1/vault/seed", "status": 200, "body": "cmVtb3RlLXNlZWQ=\n"},
                    {"method": "POST", "path": "/v1/vault/record", "status": 201, "body": "saved"},
                ],
            },
        ),
        # Pair 3: Encode vs decode on distinct strings with override unlink vs remote failure rc=4
        (
            "w55-c-b64-p3",
            {
                "id": "w55-c-b64-p3a",
                "argv": ["encode", "in/tok.txt"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "tok_e"},
                    "fs": {"in/tok.txt": "k=42;v=ok\n"},
                },
                "http": [{"method": "POST", "path": "/v1/vault/record", "status": 200, "body": "ok"}],
            },
            {
                "id": "w55-c-b64-p3b",
                "argv": ["decode", "in/absent.b64"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "tok_e"},
                    "fs": {"in/tok.txt": "k=42;v=ok\n"},
                },
                "http": [{"method": "GET", "path": "/v1/vault/seed", "status": 500, "body": "down"}],
            },
        ),
    ]

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = export_wave55_c_or_bash_row(
            _mk_c_task(tid=a["id"], family=family, files=files, entry_file="main.c", argv=a["argv"], initial_world=a["world"], http_fixtures=a["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="train", tier=4, features=feats,
        )
        rb = export_wave55_c_or_bash_row(
            _mk_c_task(tid=b["id"], family=family, files=files, entry_file="main.c", argv=b["argv"], initial_world=b["world"], http_fixtures=b["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="train", tier=4, features=feats,
        )
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


# =============================================================================
# 4. Train Repo 4: clibs/hash (MIT)
# =============================================================================

CLIBS_HASH_DRIVER = r'''#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "hash.h"
#include "w55_http.h"

typedef struct {
    char key[48];
    int val;
} Entry;

static int cmp_entry(const void *a, const void *b) {
    return strcmp(((const Entry *)a)->key, ((const Entry *)b)->key);
}

static int load_kv_text(hash_t *h, char *text, Entry *pool, int *pool_n, int max_pool) {
    int applied = 0;
    char *line = text;
    while (line && *line) {
        char *nl = strchr(line, '\n');
        if (nl) *nl = '\0';
        size_t l = strlen(line);
        while (l > 0 && line[l - 1] == '\r') line[--l] = '\0';
        if (line[0] && line[0] != '#') {
            char *eq = strchr(line, '=');
            if (eq) {
                *eq = '\0';
                const char *k = line;
                const char *vs = eq + 1;
                if (strcmp(vs, "DELETE") == 0) {
                    if (hash_has(h, (char *)k)) hash_del(h, (char *)k);
                    applied++;
                } else {
                    int v = atoi(vs);
                    Entry *ex = (Entry *)hash_get(h, (char *)k);
                    if (ex) {
                        ex->val = v;
                    } else if (*pool_n < max_pool) {
                        Entry *ne = &pool[(*pool_n)++];
                        snprintf(ne->key, sizeof(ne->key), "%s", k);
                        ne->val = v;
                        hash_set(h, ne->key, ne);
                    }
                    applied++;
                }
            }
        }
        line = nl ? nl + 1 : NULL;
    }
    return applied;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    mkdir("out", 0755);
    const char *base_path = argv[1];
    const char *base_url = getenv("API_BASE_URL");
    const char *tok = getenv("API_TOKEN");

    /* Step 1: Guard on maintenance lock before reading ledger. */
    FILE *lf = fopen("locks/ledger.lock", "r");
    if (lf) {
        char who[64] = {0};
        size_t wn = fread(who, 1, sizeof(who) - 1, lf);
        fclose(lf);
        while (wn > 0 && (who[wn - 1] == '\n' || who[wn - 1] == '\r')) who[--wn] = '\0';
        FILE *df = fopen("out/lock_skip.txt", "w");
        if (df) {
            fprintf(df, "locked=%s\n", who);
            fclose(df);
        }
        printf("state=locked owner=%s\n", who);
        return 11;
    }

    hash_t *map = hash_new();
    Entry pool[32];
    int pool_n = 0;

    /* Step 2: Load base ledger file into real OSS clibs/hash table. */
    FILE *bf = fopen(base_path, "r");
    if (!bf) {
        hash_free(map);
        fprintf(stderr, "missing_base=%s\n", base_path);
        return 3;
    }
    char base_buf[2048];
    size_t bn = fread(base_buf, 1, sizeof(base_buf) - 1, bf);
    fclose(bf);
    base_buf[bn] = '\0';
    int base_ops = load_kv_text(map, base_buf, pool, &pool_n, 32);

    /* Step 3: Optionally fetch remote delta (with retry on 503) & merge into hash_t. */
    int tries = 0, delta_ops = 0;
    if (base_url && base_url[0]) {
        HttpResp gr;
        int st = w55_http_get_retry(base_url, "/v1/ledger/delta", tok, 3, &gr, &tries);
        if (st == 200) {
            delta_ops = load_kv_text(map, gr.body, pool, &pool_n, 32);
        }
    }

    /* Step 4: Collect active keys deterministically sorted, write snapshot, unlink stale delta. */
    Entry active[32];
    int n_active = 0;
    int sum = 0;
    hash_each(map, {
        Entry *e = (Entry *)val;
        if (e && n_active < 32) {
            active[n_active++] = *e;
            sum += e->val;
        }
    });
    qsort(active, (size_t)n_active, sizeof(Entry), cmp_entry);

    FILE *sf = fopen("out/ledger.snap", "w");
    if (sf) {
        for (int i = 0; i < n_active; i++) {
            fprintf(sf, "%s=%d\n", active[i].key, active[i].val);
        }
        fclose(sf);
    }
    if (access("in/pending.delta", F_OK) == 0) {
        unlink("in/pending.delta");
    }

    int post_st = 0;
    if (base_url && base_url[0]) {
        HttpResp pr;
        char body[128];
        snprintf(body, sizeof(body), "keys=%d sum=%d delta=%d", n_active, sum, delta_ops);
        post_st = w55_http_request(base_url, "POST", "/v1/ledger/ack", tok, body, &pr);
    }

    printf(
        "state=synced base_ops=%d delta_ops=%d keys=%d sum=%d tries=%d post=%d\n",
        base_ops, delta_ops, n_active, sum, tries, post_st
    );
    hash_free(map);
    return 0;
}
'''


def _build_clibs_hash_rows() -> list[dict[str, Any]]:
    repo = "clibs/hash"
    repo_dir, meta = ensure_oss_repo("c", repo)
    vendored = read_oss_files(repo_dir, {"hash.c": "hash.c", "hash.h": "hash.h", "khash.h": "khash.h"})
    files = {**vendored, "w55_http.h": W55_HTTP_H, "w55_http.c": W55_HTTP_C, "main.c": CLIBS_HASH_DRIVER}
    oss_files = ["hash.c", "hash.h", "khash.h"]
    family = "w55-c-clibs-hash-ledger"
    feats = ["lockfile-branch", "hash-table-merge", "http-retry", "fs-unlink"]

    base_ledger = "alpha=10\nbeta=20\ngamma=5\n"
    pairs = [
        # Pair 1: Unlocked (503->200 delta updates & deletes key, unlinks pending.delta) vs Locked (Step-1 abort rc=11)
        (
            "w55-c-hash-p1",
            {
                "id": "w55-c-hash-p1a",
                "argv": ["in/base.kv"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "h_tok1"},
                    "fs": {"in/base.kv": base_ledger, "in/pending.delta": "stale\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/ledger/delta", "status": 503, "body": "retry"},
                    {"method": "GET", "path": "/v1/ledger/delta", "status": 200, "body": "beta=35\ngamma=DELETE\ndelta=9\n"},
                    {"method": "POST", "path": "/v1/ledger/ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "id": "w55-c-hash-p1b",
                "argv": ["in/base.kv"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "h_tok1"},
                    "fs": {"locks/ledger.lock": "compactor-3\n", "in/base.kv": base_ledger},
                },
                "http": [],
            },
        ),
        # Pair 2: Remote delta 200 adds keys vs Remote delta 204 no-op (only base keys survive)
        (
            "w55-c-hash-p2",
            {
                "id": "w55-c-hash-p2a",
                "argv": ["in/base.kv"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "h_tok2"},
                    "fs": {"in/base.kv": "cpu=4\nmem=16\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/ledger/delta", "status": 200, "body": "cpu=8\ndisk=100\n"},
                    {"method": "POST", "path": "/v1/ledger/ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "id": "w55-c-hash-p2b",
                "argv": ["in/base.kv"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "h_tok2"},
                    "fs": {"in/base.kv": "cpu=4\nmem=16\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/ledger/delta", "status": 204, "body": ""},
                    {"method": "POST", "path": "/v1/ledger/ack", "status": 200, "body": "ok"},
                ],
            },
        ),
        # Pair 3: Valid base ledger vs missing base ledger ENOENT (rc=3)
        (
            "w55-c-hash-p3",
            {
                "id": "w55-c-hash-p3a",
                "argv": ["in/base.kv"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "h_tok3"},
                    "fs": {"in/base.kv": "x=7\ny=3\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/ledger/delta", "status": 200, "body": "x=DELETE\nz=50\n"},
                    {"method": "POST", "path": "/v1/ledger/ack", "status": 201, "body": "ok"},
                ],
            },
            {
                "id": "w55-c-hash-p3b",
                "argv": ["in/no_such.kv"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "h_tok3"},
                    "fs": {"in/base.kv": "x=7\ny=3\n"},
                },
                "http": [],
            },
        ),
    ]

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = export_wave55_c_or_bash_row(
            _mk_c_task(tid=a["id"], family=family, files=files, entry_file="main.c", argv=a["argv"], initial_world=a["world"], http_fixtures=a["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="train", tier=4, features=feats,
        )
        rb = export_wave55_c_or_bash_row(
            _mk_c_task(tid=b["id"], family=family, files=files, entry_file="main.c", argv=b["argv"], initial_world=b["world"], http_fixtures=b["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="train", tier=4, features=feats,
        )
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


# =============================================================================
# 5. Eval Repo 5: likle/cargs (MIT)
# =============================================================================

CARGS_DRIVER = r'''#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "cargs.h"
#include "w55_http.h"

static struct cag_option OPTIONS[] = {
    {'c', "c", "config", "PATH", "Config file path"},
    {'l', "l", "lock",   "PATH", "Lock file path"},
    {'m', "m", "mode",   "MODE", "Execution mode"},
    {'s', "s", "strict", NULL,   "Strict mode flag"},
};

static void strip_eol(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = '\0';
}

int main(int argc, char **argv) {
    mkdir("out", 0755);
    const char *cfg_path = "cfg/app.conf";
    const char *lock_path = "locks/app.lock";
    const char *mode = "apply";
    bool strict = false;

    cag_option_context ctx;
    cag_option_init(&ctx, OPTIONS, CAG_ARRAY_SIZE(OPTIONS), argc, argv);
    while (cag_option_fetch(&ctx)) {
        char id = cag_option_get_identifier(&ctx);
        switch (id) {
            case 'c': cfg_path = cag_option_get_value(&ctx); break;
            case 'l': lock_path = cag_option_get_value(&ctx); break;
            case 'm': mode = cag_option_get_value(&ctx); break;
            case 's': strict = true; break;
            default:
                fprintf(stderr, "bad_opt\n");
                return 2;
        }
    }

    const char *base_url = getenv("API_BASE_URL");
    const char *tok_env = getenv("API_TOKEN");
    char active_tok[64] = {0};
    if (tok_env) snprintf(active_tok, sizeof(active_tok), "%s", tok_env);

    /* Step 1: Check lock file before reading config or invoking HTTP. */
    FILE *lf = fopen(lock_path, "r");
    if (lf) {
        char holder[64] = {0};
        size_t n = fread(holder, 1, sizeof(holder) - 1, lf);
        fclose(lf);
        holder[n] = '\0';
        strip_eol(holder);
        FILE *bf = fopen("out/blocked.state", "w");
        if (bf) {
            fprintf(bf, "mode=%s holder=%s strict=%d\n", mode, holder, strict ? 1 : 0);
            fclose(bf);
        }
        printf("result=blocked mode=%s holder=%s strict=%d\n", mode, holder, strict ? 1 : 0);
        return strict ? 13 : 0;
    }

    /* Step 2: Read config file; on ENOENT fetch remote config if non-strict, else abort. */
    char cfg_val[256] = {0};
    int from_remote = 0, refreshed = 0;
    errno = 0;
    FILE *cf = fopen(cfg_path, "r");
    if (cf) {
        size_t n = fread(cfg_val, 1, sizeof(cfg_val) - 1, cf);
        fclose(cf);
        cfg_val[n] = '\0';
        strip_eol(cfg_val);
    } else if (errno == ENOENT && !strict && base_url && base_url[0]) {
        HttpResp gr;
        int st = w55_http_get_refresh(
            base_url, "/v1/cargs/default", active_tok, active_tok, sizeof(active_tok), &gr, &refreshed
        );
        if (st != 200) {
            fprintf(stderr, "remote_cfg_err=%d\n", st);
            return 4;
        }
        snprintf(cfg_val, sizeof(cfg_val), "%s", gr.body);
        strip_eol(cfg_val);
        from_remote = 1;
    } else {
        FILE *ef = fopen("out/config_missing.err", "w");
        if (ef) {
            fprintf(ef, "missing=%s strict=%d\n", cfg_path, strict ? 1 : 0);
            fclose(ef);
        }
        printf("result=missing strict=%d\n", strict ? 1 : 0);
        return 3;
    }

    if (access("out/blocked.state", F_OK) == 0) unlink("out/blocked.state");
    FILE *of = fopen("out/applied.state", "w");
    if (of) {
        fprintf(of, "mode=%s cfg=%s remote=%d\n", mode, cfg_val, from_remote);
        fclose(of);
    }

    int post_st = 0;
    if (base_url && base_url[0]) {
        HttpResp pr;
        char pbody[256];
        snprintf(pbody, sizeof(pbody), "mode=%s cfg=%s remote=%d", mode, cfg_val, from_remote);
        post_st = w55_http_request(base_url, "POST", "/v1/cargs/report", active_tok, pbody, &pr);
    }

    printf(
        "result=applied mode=%s cfg=%s remote=%d refreshed=%d strict=%d post=%d\n",
        mode, cfg_val, from_remote, refreshed, strict ? 1 : 0, post_st
    );
    return 0;
}
'''


def _build_cargs_eval_rows() -> list[dict[str, Any]]:
    repo = "likle/cargs"
    repo_dir, meta = ensure_oss_repo("c", repo)
    vendored = read_oss_files(repo_dir, {"cargs.h": "include/cargs.h", "cargs.c": "src/cargs.c"})
    files = {**vendored, "w55_http.h": W55_HTTP_H, "w55_http.c": W55_HTTP_C, "main.c": CARGS_DRIVER}
    oss_files = ["include/cargs.h", "src/cargs.c"]
    family = "w55-c-cargs-cli-lock"
    feats = ["cli-option-parser", "lockfile-branch", "errno-enoent", "http-refresh"]

    pairs = [
        # Pair 1: Unlocked apply (unlinks stale blocked.state + POST) vs Locked with --strict (rc=13)
        (
            "w55-c-cargs-p1",
            {
                "id": "w55-c-cargs-p1a",
                "argv": ["--config=cfg/svc.conf", "--lock=locks/svc.lock", "--mode=sync", "-s"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ca_tok1"},
                    "fs": {"cfg/svc.conf": "tier=gold;replicas=3\n", "out/blocked.state": "old\n"},
                },
                "http": [{"method": "POST", "path": "/v1/cargs/report", "status": 200, "body": "ok"}],
            },
            {
                "id": "w55-c-cargs-p1b",
                "argv": ["--config=cfg/svc.conf", "--lock=locks/svc.lock", "--mode=sync", "-s"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ca_tok1"},
                    "fs": {"locks/svc.lock": "cron-job-88\n", "cfg/svc.conf": "tier=gold;replicas=3\n"},
                },
                "http": [],
            },
        ),
        # Pair 2: Missing config non-strict -> HTTP 401 refresh fallback vs Missing config --strict -> ENOENT rc=3
        (
            "w55-c-cargs-p2",
            {
                "id": "w55-c-cargs-p2a",
                "argv": ["-c", "cfg/missing.conf", "-m", "bootstrap"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ca_old"},
                    "fs": {"cfg/other.conf": "noop\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/cargs/default", "status": 401, "body": "expired"},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "ca_fresh\n"},
                    {"method": "GET", "path": "/v1/cargs/default", "status": 200, "body": "tier=default;replicas=2\n"},
                    {"method": "POST", "path": "/v1/cargs/report", "status": 201, "body": "ok"},
                ],
            },
            {
                "id": "w55-c-cargs-p2b",
                "argv": ["-c", "cfg/missing.conf", "-m", "bootstrap", "--strict"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ca_old"},
                    "fs": {"cfg/other.conf": "noop\n"},
                },
                "http": [],
            },
        ),
        # Pair 3: Locked non-strict (graceful rc=0) vs Unlocked with custom mode
        (
            "w55-c-cargs-p3",
            {
                "id": "w55-c-cargs-p3a",
                "argv": ["--lock=locks/drain.lock", "--mode=drain"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ca_tok3"},
                    "fs": {"locks/drain.lock": "peer-node-2\n", "cfg/app.conf": "drain=yes\n"},
                },
                "http": [],
            },
            {
                "id": "w55-c-cargs-p3b",
                "argv": ["--lock=locks/drain.lock", "--mode=drain"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ca_tok3"},
                    "fs": {"cfg/app.conf": "drain=yes\n"},
                },
                "http": [{"method": "POST", "path": "/v1/cargs/report", "status": 200, "body": "drained"}],
            },
        ),
    ]

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = export_wave55_c_or_bash_row(
            _mk_c_task(tid=a["id"], family=family, files=files, entry_file="main.c", argv=a["argv"], initial_world=a["world"], http_fixtures=a["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="eval", tier=4, features=feats,
        )
        rb = export_wave55_c_or_bash_row(
            _mk_c_task(tid=b["id"], family=family, files=files, entry_file="main.c", argv=b["argv"], initial_world=b["world"], http_fixtures=b["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="eval", tier=4, features=feats,
        )
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


def build_track_c_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fn in (
        _build_yuarel_rows,
        _build_multipart_rows,
        _build_b64_rows,
        _build_clibs_hash_rows,
        _build_cargs_eval_rows,
    ):
        rows.extend(fn())
    return rows


if __name__ == "__main__":
    rs = build_track_c_rows()
    print(f"Track 1 (c_syscall_stateful): {len(rs)} rows built OK")
