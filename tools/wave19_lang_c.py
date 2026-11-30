#!/usr/bin/env python3
"""Wave 19 — Real-OSS C11 Bottleneck Scaling Builder (`strace -f` + `_RecordingHttpProxy`).

8 brand-new disjoint GitHub OSS pure-C repos x 4 tasks (2 divergent causal pairs) = 32 tasks,
16 divergent pairs, 8 live `context.handover` trajectories:
  1. benhoyt/inih          (embedded INI parser)
  2. DaveGamble/cJSON      (JSON DOM parser & serializer)
  3. tidwall/hashmap.c     (Robin Hood open-addressing hash map)
  4. clibs/buffer          (dynamic string/byte buffer library)
  5. cesanta/slre          (Super Light Regular Expression engine)
  6. rgamble/libcsv        (RFC-4180 streaming CSV parser)
  7. codeplea/tinyexpr     (recursive-descent math expression evaluator)
  8. antirez/sds           (Redis Simple Dynamic Strings library)
"""

from __future__ import annotations

import argparse
from pathlib import Path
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

C_HTTP_H = r'''#ifndef W19_HTTP_H
#define W19_HTTP_H

typedef struct {
    int status;
    char body[4096];
} HttpResp;

int w19_http_request(
    const char *base_url,
    const char *method,
    const char *path,
    const char *token,
    const char *req_body,
    HttpResp *out
);

int w19_http_get_retry(
    const char *base_url,
    const char *path,
    const char *token,
    int max_attempts,
    HttpResp *out,
    int *tries_out
);

int w19_http_get_refresh(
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

C_HTTP_C = r'''#include "w19_http.h"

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

int w19_http_request(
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
    size_t tot = 0;
    ssize_t r;
    while (tot < sizeof(raw) - 1 && (r = read(fd, raw + tot, sizeof(raw) - 1 - tot)) > 0) {
        tot += (size_t)r;
    }
    raw[tot] = '\0';
    close(fd);

    int code = 0;
    sscanf(raw, "HTTP/1.%*d %d", &code);
    out->status = code;
    const char *sep = strstr(raw, "\r\n\r\n");
    if (sep) {
        sep += 4;
        size_t n = strlen(sep);
        if (n >= sizeof(out->body)) n = sizeof(out->body) - 1;
        memcpy(out->body, sep, n);
        out->body[n] = '\0';
    }
    return 0;
}

int w19_http_get_retry(
    const char *base_url,
    const char *path,
    const char *token,
    int max_attempts,
    HttpResp *out,
    int *tries_out
) {
    if (max_attempts < 1) max_attempts = 1;
    int tries = 0;
    int rc = 0;
    while (tries < max_attempts) {
        tries++;
        rc = w19_http_request(base_url, "GET", path, token, NULL, out);
        if (rc != 0 || (out->status != 503 && out->status != 429)) break;
    }
    if (tries_out) *tries_out = tries;
    return rc;
}

int w19_http_get_refresh(
    const char *base_url,
    const char *path,
    const char *token_in,
    char *token_out,
    int token_cap,
    HttpResp *out,
    int *refreshed_out
) {
    snprintf(token_out, (size_t)token_cap, "%s", token_in ? token_in : "");
    *refreshed_out = 0;
    int rc = w19_http_request(base_url, "GET", path, token_out, NULL, out);
    if (rc == 0 && out->status == 401) {
        HttpResp rf;
        char body[128];
        snprintf(body, sizeof(body), "token=%s", token_out);
        if (w19_http_request(base_url, "POST", "/v1/auth/refresh", NULL, body, &rf) == 0 && rf.status == 200) {
            size_t n = strlen(rf.body);
            while (n > 0 && (rf.body[n - 1] == '\n' || rf.body[n - 1] == '\r')) rf.body[--n] = '\0';
            snprintf(token_out, (size_t)token_cap, "%s", rf.body);
            *refreshed_out = 1;
            rc = w19_http_request(base_url, "GET", path, token_out, NULL, out);
        }
    }
    return rc;
}
'''

C_FS_H = r'''#ifndef W19_FS_H
#define W19_FS_H
#include <stddef.h>

int w19_read_file(const char *path, char *buf, size_t cap);
int w19_write_file(const char *path, const char *content);
void w19_unlink_if(const char *path);

#endif
'''

C_FS_C = r'''#include "w19_fs.h"
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int w19_read_file(const char *path, char *buf, size_t cap) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    size_t n = fread(buf, 1, cap - 1, f);
    buf[n] = '\0';
    fclose(f);
    return (int)n;
}

int w19_write_file(const char *path, const char *content) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite(content, 1, strlen(content), f);
    fclose(f);
    return 0;
}

void w19_unlink_if(const char *path) {
    unlink(path);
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


def _run_repo_tasks(
    repo: str,
    file_map: dict[str, str],
    pair_specs: list[dict[str, Any]],
    *,
    rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> None:
    track = "wave19-c-real-io"
    try:
        with clone_oss_repo(repo) as (rdir, oss_meta):
            vendored = read_oss_files(rdir, file_map)
            oss_files = list(file_map.values())
            for spec in pair_specs:
                files = {
                    **vendored,
                    "w19_http.h": C_HTTP_H,
                    "w19_http.c": C_HTTP_C,
                    "w19_fs.h": C_FS_H,
                    "w19_fs.c": C_FS_C,
                    spec["entry_file"]: spec["entry_src"],
                }
                ta = _mk_c_task(
                    tid=spec["id_a"],
                    family=spec["family"],
                    files=files,
                    entry_file=spec["entry_file"],
                    argv=spec["argv_a"],
                    initial_world=spec["world_a"],
                    http_fixtures=spec.get("http_a"),
                )
                tb = _mk_c_task(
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
                    print(f"[wave19/c] OK {spec['pair_id']} ({repo})", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append({"repo": repo, "pair_id": spec["pair_id"], "error": str(exc)[:300]})
                    print(f"[wave19/c] FAIL {spec['pair_id']}: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:300]})
        print(f"[wave19/c] CLONE FAIL {repo}: {exc}", file=sys.stderr, flush=True)


def build_all() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    # 1. benhoyt/inih — parse INI config + HTTP retry override + write report + unlink
    inih_entry = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vendor/ini.h"
#include "w19_http.h"
#include "w19_fs.h"

typedef struct {
    char name[64];
    int workers;
    int port;
} SvcCfg;

static int on_ini(void *user, const char *section, const char *name, const char *value) {
    SvcCfg *c = (SvcCfg *)user;
    if (strcmp(section, "service") == 0) {
        if (strcmp(name, "name") == 0) snprintf(c->name, sizeof(c->name), "%s", value);
        else if (strcmp(name, "workers") == 0) c->workers = atoi(value);
        else if (strcmp(name, "port") == 0) c->port = atoi(value);
    }
    return 1;
}

int main(int argc, char **argv) {
    const char *base = getenv("API_BASE_URL");
    const char *tok = getenv("API_TOKEN");
    const char *cfg_path = argc > 1 ? argv[1] : "cfg/svc.ini";
    SvcCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    if (ini_parse(cfg_path, on_ini, &cfg) < 0) return 2;

    char qpath[128];
    snprintf(qpath, sizeof(qpath), "/v1/workers-delta?svc=%s", cfg.name);
    HttpResp r;
    int tries = 0;
    w19_http_get_retry(base, qpath, tok, 3, &r, &tries);
    int eff = cfg.workers + atoi(r.body);

    char out[256];
    snprintf(out, sizeof(out), "svc=%s port=%d workers=%d tries=%d\n", cfg.name, cfg.port, eff, tries);
    w19_write_file("svc_out.txt", out);
    HttpResp ack;
    w19_http_request(base, "POST", "/v1/svc-apply", tok, out, &ack);
    w19_unlink_if("svc.lock");
    printf("INIH:%s:%d:%d:%s\n", cfg.name, eff, tries, ack.body);
    return 0;
}
'''
    _run_repo_tasks(
        "benhoyt/inih",
        {"vendor/ini.c": "ini.c", "vendor/ini.h": "ini.h"},
        [
            {
                "pair_id": "w19-c-inih-p1",
                "family": "w19-c-inih",
                "entry_file": "main.c",
                "entry_src": inih_entry,
                "id_a": "w19-c-inih-p1a",
                "id_b": "w19-c-inih-p1b",
                "argv_a": ["cfg/svc.ini"],
                "argv_b": ["cfg/svc.ini"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ih1"},
                    "fs": {"cfg/svc.ini": "[service]\nname = proxy\nport = 8080\nworkers = 4\n", "svc.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ih1"},
                    "fs": {"cfg/svc.ini": "[service]\nname = proxy\nport = 8080\nworkers = 10\n", "svc.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/workers-delta", "query": {"svc": "proxy"}, "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "2"},
                    ]},
                    {"method": "POST", "path": "/v1/svc-apply", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/workers-delta", "query": {"svc": "proxy"}, "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "2"},
                    ]},
                    {"method": "POST", "path": "/v1/svc-apply", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-c-inih-p2",
                "family": "w19-c-inih",
                "entry_file": "main.c",
                "entry_src": inih_entry,
                "id_a": "w19-c-inih-p2a",
                "id_b": "w19-c-inih-p2b",
                "argv_a": ["cfg/s2.ini"],
                "argv_b": ["cfg/s2.ini"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ih2"},
                    "fs": {"cfg/s2.ini": "[service]\nname = indexer\nport = 9100\nworkers = 6\n", "svc.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ih2"},
                    "fs": {"cfg/s2.ini": "[service]\nname = indexer\nport = 9100\nworkers = 6\n", "svc.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/workers-delta", "query": {"svc": "indexer"}, "status": 200, "body": "3"},
                    {"method": "POST", "path": "/v1/svc-apply", "status": 200, "body": "applied-9"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/workers-delta", "query": {"svc": "indexer"}, "status": 200, "body": "-2"},
                    {"method": "POST", "path": "/v1/svc-apply", "status": 200, "body": "applied-4"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 2. DaveGamble/cJSON — parse sandbox JSON + HTTP 401 refresh pricing + write JSON invoice + POST
    cjson_entry = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vendor/cJSON.h"
#include "w19_http.h"
#include "w19_fs.h"

int main(int argc, char **argv) {
    const char *base = getenv("API_BASE_URL");
    const char *tok = getenv("API_TOKEN");
    char raw[2048];
    if (w19_read_file(argc > 1 ? argv[1] : "cfg/order.json", raw, sizeof(raw)) < 0) return 2;

    cJSON *root = cJSON_Parse(raw);
    const char *sku = cJSON_GetObjectItemCaseSensitive(root, "sku")->valuestring;
    int qty = cJSON_GetObjectItemCaseSensitive(root, "qty")->valueint;

    char qpath[128], tok2[64];
    snprintf(qpath, sizeof(qpath), "/v1/unit-price?sku=%s", sku);
    HttpResp r;
    int refreshed = 0;
    w19_http_get_refresh(base, qpath, tok, tok2, sizeof(tok2), &r, &refreshed);
    cJSON *pr = cJSON_Parse(r.body);
    int unit = cJSON_GetObjectItemCaseSensitive(pr, "unit")->valueint;
    int total = qty * unit;

    cJSON *out = cJSON_CreateObject();
    cJSON_AddStringToObject(out, "sku", sku);
    cJSON_AddNumberToObject(out, "total", total);
    cJSON_AddNumberToObject(out, "refreshed", refreshed);
    char *enc = cJSON_PrintUnformatted(out);

    w19_write_file("order_out.json", enc);
    HttpResp ack;
    w19_http_request(base, "POST", "/v1/order-commit", tok2, enc, &ack);
    w19_unlink_if("order.lock");
    printf("CJSON:%s:%d:%d:%s\n", sku, total, refreshed, ack.body);

    free(enc);
    cJSON_Delete(out);
    cJSON_Delete(pr);
    cJSON_Delete(root);
    return 0;
}
'''
    _run_repo_tasks(
        "DaveGamble/cJSON",
        {"vendor/cJSON.c": "cJSON.c", "vendor/cJSON.h": "cJSON.h"},
        [
            {
                "pair_id": "w19-c-cjson-p1",
                "family": "w19-c-cjson",
                "entry_file": "main.c",
                "entry_src": cjson_entry,
                "id_a": "w19-c-cjson-p1a",
                "id_b": "w19-c-cjson-p1b",
                "argv_a": ["cfg/order.json"],
                "argv_b": ["cfg/order.json"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "cj-old"},
                    "fs": {"cfg/order.json": "{\"sku\":\"sensor-a\",\"qty\":3}\n", "order.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "cj-old"},
                    "fs": {"cfg/order.json": "{\"sku\":\"sensor-a\",\"qty\":7}\n", "order.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/unit-price", "query": {"sku": "sensor-a"}, "responses": [
                        {"status": 401, "body": "exp"},
                        {"status": 200, "body": "{\"unit\":120}"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "cj-new"},
                    {"method": "POST", "path": "/v1/order-commit", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/unit-price", "query": {"sku": "sensor-a"}, "responses": [
                        {"status": 401, "body": "exp"},
                        {"status": 200, "body": "{\"unit\":120}"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "cj-new"},
                    {"method": "POST", "path": "/v1/order-commit", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-c-cjson-p2",
                "family": "w19-c-cjson",
                "entry_file": "main.c",
                "entry_src": cjson_entry,
                "id_a": "w19-c-cjson-p2a",
                "id_b": "w19-c-cjson-p2b",
                "argv_a": ["cfg/o2.json"],
                "argv_b": ["cfg/o2.json"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "cj-ok"},
                    "fs": {"cfg/o2.json": "{\"sku\":\"relay-2\",\"qty\":5}\n", "order.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "cj-ok"},
                    "fs": {"cfg/o2.json": "{\"sku\":\"relay-2\",\"qty\":5}\n", "order.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/unit-price", "query": {"sku": "relay-2"}, "status": 200, "body": "{\"unit\":40}"},
                    {"method": "POST", "path": "/v1/order-commit", "status": 200, "body": "paid-200"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/unit-price", "query": {"sku": "relay-2"}, "status": 200, "body": "{\"unit\":90}"},
                    {"method": "POST", "path": "/v1/order-commit", "status": 200, "body": "paid-450"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 3. tidwall/hashmap.c — Robin Hood hash table lookup + HTTP query key + FS write + unlink
    hmap_entry = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vendor/hashmap.h"
#include "w19_http.h"
#include "w19_fs.h"

typedef struct {
    char key[32];
    int score;
} Entry;

static int entry_cmp(const void *a, const void *b, void *udata) {
    (void)udata;
    return strcmp(((const Entry *)a)->key, ((const Entry *)b)->key);
}

static uint64_t entry_hash(const void *item, uint64_t s0, uint64_t s1) {
    const Entry *e = (const Entry *)item;
    return hashmap_sip(e->key, strlen(e->key), s0, s1);
}

int main(int argc, char **argv) {
    const char *base = getenv("API_BASE_URL");
    const char *tok = getenv("API_TOKEN");
    char raw[2048];
    if (w19_read_file(argc > 1 ? argv[1] : "cfg/scores.txt", raw, sizeof(raw)) < 0) return 2;

    struct hashmap *map = hashmap_new(sizeof(Entry), 0, 0, 0, entry_hash, entry_cmp, NULL, NULL);
    char *line = strtok(raw, "\r\n");
    while (line) {
        char k[32];
        int v = 0;
        if (sscanf(line, "%31[^=]=%d", k, &v) == 2) {
            Entry e;
            memset(&e, 0, sizeof(e));
            snprintf(e.key, sizeof(e.key), "%s", k);
            e.score = v;
            hashmap_set(map, &e);
        }
        line = strtok(NULL, "\r\n");
    }

    HttpResp r;
    int tries = 0;
    w19_http_get_retry(base, "/v1/lookup-key", tok, 2, &r, &tries);
    size_t bl = strlen(r.body);
    while (bl > 0 && (r.body[bl - 1] == '\n' || r.body[bl - 1] == '\r')) r.body[--bl] = '\0';

    Entry probe;
    memset(&probe, 0, sizeof(probe));
    snprintf(probe.key, sizeof(probe.key), "%s", r.body);
    const Entry *hit = (const Entry *)hashmap_get(map, &probe);
    int val = hit ? hit->score : -1;

    char out[128];
    snprintf(out, sizeof(out), "key=%s val=%d count=%zu tries=%d\n", probe.key, val, hashmap_count(map), tries);
    w19_write_file("lookup_out.txt", out);
    HttpResp ack;
    w19_http_request(base, "POST", "/v1/lookup-ack", tok, out, &ack);
    w19_unlink_if("map.lock");
    printf("HASHMAP:%s:%d:%zu:%s\n", probe.key, val, hashmap_count(map), ack.body);
    hashmap_free(map);
    return 0;
}
'''
    _run_repo_tasks(
        "tidwall/hashmap.c",
        {"vendor/hashmap.c": "hashmap.c", "vendor/hashmap.h": "hashmap.h"},
        [
            {
                "pair_id": "w19-c-hashmap-p1",
                "family": "w19-c-hashmap",
                "entry_file": "main.c",
                "entry_src": hmap_entry,
                "id_a": "w19-c-hashmap-p1a",
                "id_b": "w19-c-hashmap-p1b",
                "argv_a": ["cfg/scores.txt"],
                "argv_b": ["cfg/scores.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "hm1"},
                    "fs": {"cfg/scores.txt": "alpha=42\nbeta=19\ngamma=88\n", "map.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "hm1"},
                    "fs": {"cfg/scores.txt": "alpha=42\nbeta=19\ngamma=88\n", "map.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/lookup-key", "responses": [
                        {"status": 429, "body": "slow"},
                        {"status": 200, "body": "gamma"},
                    ]},
                    {"method": "POST", "path": "/v1/lookup-ack", "status": 200, "body": "hit"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/lookup-key", "status": 200, "body": "missing"},
                    {"method": "POST", "path": "/v1/lookup-ack", "status": 200, "body": "miss"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-c-hashmap-p2",
                "family": "w19-c-hashmap",
                "entry_file": "main.c",
                "entry_src": hmap_entry,
                "id_a": "w19-c-hashmap-p2a",
                "id_b": "w19-c-hashmap-p2b",
                "argv_a": ["cfg/s2.txt"],
                "argv_b": ["cfg/s2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "hm2"},
                    "fs": {"cfg/s2.txt": "eu=100\nus=200\n", "map.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "hm2"},
                    "fs": {"cfg/s2.txt": "eu=100\nus=200\napac=300\n", "map.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/lookup-key", "status": 200, "body": "eu"},
                    {"method": "POST", "path": "/v1/lookup-ack", "status": 200, "body": "ok-2"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/lookup-key", "status": 200, "body": "apac"},
                    {"method": "POST", "path": "/v1/lookup-ack", "status": 200, "body": "ok-3"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 4. clibs/buffer — dynamic byte/string buffer assembly + HTTP suffix + trim + write
    buf_entry = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vendor/buffer.h"
#include "w19_http.h"
#include "w19_fs.h"

int main(int argc, char **argv) {
    const char *base = getenv("API_BASE_URL");
    const char *tok = getenv("API_TOKEN");
    char raw[1024];
    if (w19_read_file(argc > 1 ? argv[1] : "cfg/banner.txt", raw, sizeof(raw)) < 0) return 2;

    buffer_t *b = buffer_new_with_copy(raw);
    buffer_trim(b);

    char tok2[64];
    HttpResp r;
    int refreshed = 0;
    w19_http_get_refresh(base, "/v1/suffix", tok, tok2, sizeof(tok2), &r, &refreshed);
    buffer_append(b, "::");
    buffer_append(b, r.body);
    buffer_trim(b);

    w19_write_file("composed.txt", buffer_string(b));
    HttpResp ack;
    w19_http_request(base, "POST", "/v1/compose-ack", tok2, buffer_string(b), &ack);
    w19_unlink_if("buf.lock");
    printf("BUFFER:%s:%zu:%d:%s\n", buffer_string(b), buffer_length(b), refreshed, ack.body);
    buffer_free(b);
    return 0;
}
'''
    _run_repo_tasks(
        "clibs/buffer",
        {"vendor/buffer.c": "buffer.c", "vendor/buffer.h": "buffer.h"},
        [
            {
                "pair_id": "w19-c-buffer-p1",
                "family": "w19-c-buffer",
                "entry_file": "main.c",
                "entry_src": buf_entry,
                "id_a": "w19-c-buffer-p1a",
                "id_b": "w19-c-buffer-p1b",
                "argv_a": ["cfg/banner.txt"],
                "argv_b": ["cfg/banner.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bf-old"},
                    "fs": {"cfg/banner.txt": "   cluster-prod   \n", "buf.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bf-old"},
                    "fs": {"cfg/banner.txt": "   cluster-dev   \n", "buf.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/suffix", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "v4.2"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "bf-new"},
                    {"method": "POST", "path": "/v1/compose-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/suffix", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "v4.2"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "bf-new"},
                    {"method": "POST", "path": "/v1/compose-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-c-buffer-p2",
                "family": "w19-c-buffer",
                "entry_file": "main.c",
                "entry_src": buf_entry,
                "id_a": "w19-c-buffer-p2a",
                "id_b": "w19-c-buffer-p2b",
                "argv_a": ["cfg/b2.txt"],
                "argv_b": ["cfg/b2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bf-ok"},
                    "fs": {"cfg/b2.txt": "  edge-node  \n", "buf.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bf-ok"},
                    "fs": {"cfg/b2.txt": "  edge-node  \n", "buf.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/suffix", "status": 200, "body": "active"},
                    {"method": "POST", "path": "/v1/compose-ack", "status": 200, "body": "st-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/suffix", "status": 200, "body": "draining"},
                    {"method": "POST", "path": "/v1/compose-ack", "status": 200, "body": "st-b"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 5. cesanta/slre — regex capture on sandbox log line using HTTP pattern + FS write + unlink
    slre_entry = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vendor/slre.h"
#include "w19_http.h"
#include "w19_fs.h"

int main(int argc, char **argv) {
    const char *base = getenv("API_BASE_URL");
    const char *tok = getenv("API_TOKEN");
    char raw[1024];
    if (w19_read_file(argc > 1 ? argv[1] : "cfg/log.txt", raw, sizeof(raw)) < 0) return 2;

    HttpResp r;
    int tries = 0;
    w19_http_get_retry(base, "/v1/regex-rule", tok, 2, &r, &tries);
    size_t rl = strlen(r.body);
    while (rl > 0 && (r.body[rl - 1] == '\n' || r.body[rl - 1] == '\r')) r.body[--rl] = '\0';

    struct slre_cap caps[2];
    memset(caps, 0, sizeof(caps));
    int m = slre_match(r.body, raw, (int)strlen(raw), caps, 2, 0);
    char out[256];
    if (m > 0) {
        snprintf(out, sizeof(out), "MATCH:%.*s:%.*s\n", caps[0].len, caps[0].ptr, caps[1].len, caps[1].ptr);
    } else {
        snprintf(out, sizeof(out), "NOMATCH:%d\n", m);
    }
    w19_write_file("match_out.txt", out);
    HttpResp ack;
    w19_http_request(base, "POST", "/v1/regex-ack", tok, out, &ack);
    w19_unlink_if("regex.lock");
    printf("SLRE:%d:%d:%s:%s", m > 0 ? 1 : 0, tries, ack.body, out);
    return 0;
}
'''
    _run_repo_tasks(
        "cesanta/slre",
        {"vendor/slre.c": "slre.c", "vendor/slre.h": "slre.h"},
        [
            {
                "pair_id": "w19-c-slre-p1",
                "family": "w19-c-slre",
                "entry_file": "main.c",
                "entry_src": slre_entry,
                "id_a": "w19-c-slre-p1a",
                "id_b": "w19-c-slre-p1b",
                "argv_a": ["cfg/log.txt"],
                "argv_b": ["cfg/log.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sl1"},
                    "fs": {"cfg/log.txt": "REQ GET /v1/orders 200", "regex.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sl1"},
                    "fs": {"cfg/log.txt": "REQ POST /v1/orders 500", "regex.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/regex-rule", "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "REQ ([A-Z]+) \\S+ (\\d+)"},
                    ]},
                    {"method": "POST", "path": "/v1/regex-ack", "status": 200, "body": "logged-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/regex-rule", "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "REQ ([A-Z]+) \\S+ (\\d+)"},
                    ]},
                    {"method": "POST", "path": "/v1/regex-ack", "status": 200, "body": "logged-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-c-slre-p2",
                "family": "w19-c-slre",
                "entry_file": "main.c",
                "entry_src": slre_entry,
                "id_a": "w19-c-slre-p2a",
                "id_b": "w19-c-slre-p2b",
                "argv_a": ["cfg/l2.txt"],
                "argv_b": ["cfg/l2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sl2"},
                    "fs": {"cfg/l2.txt": "USER=alice ROLE=admin", "regex.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sl2"},
                    "fs": {"cfg/l2.txt": "PING ok", "regex.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/regex-rule", "status": 200, "body": "USER=([a-z]+) ROLE=([a-z]+)"},
                    {"method": "POST", "path": "/v1/regex-ack", "status": 200, "body": "ok-hit"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/regex-rule", "status": 200, "body": "USER=([a-z]+) ROLE=([a-z]+)"},
                    {"method": "POST", "path": "/v1/regex-ack", "status": 200, "body": "ok-miss"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 6. rgamble/libcsv — RFC-4180 streaming CSV parser + HTTP tax rate + write summary + unlink
    libcsv_entry = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vendor/csv.h"
#include "w19_http.h"
#include "w19_fs.h"

typedef struct {
    int row;
    int col;
    int sum;
    int items;
} CsvAcc;

static void on_field(void *s, size_t len, void *data) {
    CsvAcc *a = (CsvAcc *)data;
    if (a->row > 0 && a->col == 1) {
        char tmp[32];
        size_t n = len < sizeof(tmp) - 1 ? len : sizeof(tmp) - 1;
        memcpy(tmp, s, n);
        tmp[n] = '\0';
        a->sum += atoi(tmp);
        a->items++;
    }
    a->col++;
}

static void on_row(int c, void *data) {
    (void)c;
    CsvAcc *a = (CsvAcc *)data;
    a->row++;
    a->col = 0;
}

int main(int argc, char **argv) {
    const char *base = getenv("API_BASE_URL");
    const char *tok = getenv("API_TOKEN");
    char raw[2048];
    int n = w19_read_file(argc > 1 ? argv[1] : "cfg/ledger.csv", raw, sizeof(raw));
    if (n < 0) return 2;

    struct csv_parser p;
    csv_init(&p, 0);
    CsvAcc acc = {0, 0, 0, 0};
    csv_parse(&p, raw, (size_t)n, on_field, on_row, &acc);
    csv_fini(&p, on_field, on_row, &acc);
    csv_free(&p);

    char tok2[64];
    HttpResp r;
    int refreshed = 0;
    w19_http_get_refresh(base, "/v1/tax-pct", tok, tok2, sizeof(tok2), &r, &refreshed);
    int pct = atoi(r.body);
    int gross = acc.sum + (acc.sum * pct) / 100;

    char out[128];
    snprintf(out, sizeof(out), "items=%d net=%d pct=%d gross=%d refreshed=%d\n", acc.items, acc.sum, pct, gross, refreshed);
    w19_write_file("ledger_out.txt", out);
    HttpResp ack;
    w19_http_request(base, "POST", "/v1/ledger-ack", tok2, out, &ack);
    w19_unlink_if("ledger.lock");
    printf("LIBCSV:%d:%d:%d:%s\n", acc.items, gross, refreshed, ack.body);
    return 0;
}
'''
    _run_repo_tasks(
        "rgamble/libcsv",
        {"vendor/libcsv.c": "libcsv.c", "vendor/csv.h": "csv.h"},
        [
            {
                "pair_id": "w19-c-libcsv-p1",
                "family": "w19-c-libcsv",
                "entry_file": "main.c",
                "entry_src": libcsv_entry,
                "id_a": "w19-c-libcsv-p1a",
                "id_b": "w19-c-libcsv-p1b",
                "argv_a": ["cfg/ledger.csv"],
                "argv_b": ["cfg/ledger.csv"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lc-old"},
                    "fs": {"cfg/ledger.csv": "item,cents\n\"Cable, Cat6\",400\nSwitch,600\n", "ledger.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lc-old"},
                    "fs": {"cfg/ledger.csv": "item,cents\n\"Cable, Cat6\",400\nSwitch,1600\n", "ledger.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/tax-pct", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "10"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "lc-new"},
                    {"method": "POST", "path": "/v1/ledger-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/tax-pct", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "10"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "lc-new"},
                    {"method": "POST", "path": "/v1/ledger-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-c-libcsv-p2",
                "family": "w19-c-libcsv",
                "entry_file": "main.c",
                "entry_src": libcsv_entry,
                "id_a": "w19-c-libcsv-p2a",
                "id_b": "w19-c-libcsv-p2b",
                "argv_a": ["cfg/l2.csv"],
                "argv_b": ["cfg/l2.csv"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lc-ok"},
                    "fs": {"cfg/l2.csv": "item,cents\nRack,500\nFan,500\n", "ledger.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lc-ok"},
                    "fs": {"cfg/l2.csv": "item,cents\nRack,500\nFan,500\n", "ledger.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/tax-pct", "status": 200, "body": "5"},
                    {"method": "POST", "path": "/v1/ledger-ack", "status": 200, "body": "t-5"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/tax-pct", "status": 200, "body": "20"},
                    {"method": "POST", "path": "/v1/ledger-ack", "status": 200, "body": "t-20"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 7. codeplea/tinyexpr — evaluate math formula from sandbox FS with HTTP variable bindings
    tinyexpr_entry = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vendor/tinyexpr.h"
#include "w19_http.h"
#include "w19_fs.h"

int main(int argc, char **argv) {
    const char *base = getenv("API_BASE_URL");
    const char *tok = getenv("API_TOKEN");
    char formula[256];
    if (w19_read_file(argc > 1 ? argv[1] : "cfg/formula.txt", formula, sizeof(formula)) < 0) return 2;
    size_t fl = strlen(formula);
    while (fl > 0 && (formula[fl - 1] == '\n' || formula[fl - 1] == '\r')) formula[--fl] = '\0';

    HttpResp r;
    int tries = 0;
    w19_http_get_retry(base, "/v1/vars", tok, 2, &r, &tries);
    double x = 0.0, y = 0.0;
    sscanf(r.body, "%lf,%lf", &x, &y);

    te_variable vars[] = { {"x", &x, 0, NULL}, {"y", &y, 0, NULL} };
    int err = 0;
    te_expr *expr = te_compile(formula, vars, 2, &err);
    if (!expr) return 3;
    int val = (int)(te_eval(expr) + 0.5);
    te_free(expr);

    char out[128];
    snprintf(out, sizeof(out), "val=%d tries=%d\n", val, tries);
    w19_write_file("eval_out.txt", out);
    HttpResp ack;
    w19_http_request(base, "POST", "/v1/eval-ack", tok, out, &ack);
    w19_unlink_if("eval.lock");
    printf("TINYEXPR:%d:%d:%s\n", val, tries, ack.body);
    return 0;
}
'''
    _run_repo_tasks(
        "codeplea/tinyexpr",
        {"vendor/tinyexpr.c": "tinyexpr.c", "vendor/tinyexpr.h": "tinyexpr.h"},
        [
            {
                "pair_id": "w19-c-tinyexpr-p1",
                "family": "w19-c-tinyexpr",
                "entry_file": "main.c",
                "entry_src": tinyexpr_entry,
                "id_a": "w19-c-tinyexpr-p1a",
                "id_b": "w19-c-tinyexpr-p1b",
                "argv_a": ["cfg/formula.txt"],
                "argv_b": ["cfg/formula.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "te1"},
                    "fs": {"cfg/formula.txt": "x * 3 + y * 2\n", "eval.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "te1"},
                    "fs": {"cfg/formula.txt": "(x + y) * 4\n", "eval.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/vars", "responses": [
                        {"status": 503, "body": "wait"},
                        {"status": 200, "body": "10,5"},
                    ]},
                    {"method": "POST", "path": "/v1/eval-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/vars", "responses": [
                        {"status": 503, "body": "wait"},
                        {"status": 200, "body": "10,5"},
                    ]},
                    {"method": "POST", "path": "/v1/eval-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-c-tinyexpr-p2",
                "family": "w19-c-tinyexpr",
                "entry_file": "main.c",
                "entry_src": tinyexpr_entry,
                "id_a": "w19-c-tinyexpr-p2a",
                "id_b": "w19-c-tinyexpr-p2b",
                "argv_a": ["cfg/f2.txt"],
                "argv_b": ["cfg/f2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "te2"},
                    "fs": {"cfg/f2.txt": "x * x + y\n", "eval.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "te2"},
                    "fs": {"cfg/f2.txt": "x * x + y\n", "eval.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/vars", "status": 200, "body": "4,3"},
                    {"method": "POST", "path": "/v1/eval-ack", "status": 200, "body": "v19"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/vars", "status": 200, "body": "6,1"},
                    {"method": "POST", "path": "/v1/eval-ack", "status": 200, "body": "v37"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 8. antirez/sds — Redis SDS dynamic string manipulation + HTTP tag + FS write + unlink
    sds_entry = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vendor/sds.h"
#include "w19_http.h"
#include "w19_fs.h"

int main(int argc, char **argv) {
    const char *base = getenv("API_BASE_URL");
    const char *tok = getenv("API_TOKEN");
    char raw[512];
    if (w19_read_file(argc > 1 ? argv[1] : "cfg/key.txt", raw, sizeof(raw)) < 0) return 2;

    sds s = sdsnew(raw);
    sdstrim(s, " \t\r\n");
    sdstolower(s);

    char tok2[64];
    HttpResp r;
    int refreshed = 0;
    w19_http_get_refresh(base, "/v1/ns", tok, tok2, sizeof(tok2), &r, &refreshed);
    sds ns = sdsnew(r.body);
    sdstrim(ns, " \t\r\n");

    sds full = sdscatprintf(sdsempty(), "%s:%s:%zu", ns, s, sdslen(s));
    w19_write_file("sds_key.txt", full);
    HttpResp ack;
    w19_http_request(base, "POST", "/v1/sds-put", tok2, full, &ack);
    w19_unlink_if("sds.lock");
    printf("SDS:%s:%d:%s\n", full, refreshed, ack.body);
    sdsfree(full);
    sdsfree(ns);
    sdsfree(s);
    return 0;
}
'''
    _run_repo_tasks(
        "antirez/sds",
        {"vendor/sds.c": "sds.c", "vendor/sds.h": "sds.h", "vendor/sdsalloc.h": "sdsalloc.h"},
        [
            {
                "pair_id": "w19-c-sds-p1",
                "family": "w19-c-sds",
                "entry_file": "main.c",
                "entry_src": sds_entry,
                "id_a": "w19-c-sds-p1a",
                "id_b": "w19-c-sds-p1b",
                "argv_a": ["cfg/key.txt"],
                "argv_b": ["cfg/key.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sd-old"},
                    "fs": {"cfg/key.txt": "  Session_Token  \n", "sds.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sd-old"},
                    "fs": {"cfg/key.txt": "  Api_Key_V2  \n", "sds.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/ns", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "cache"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "sd-new"},
                    {"method": "POST", "path": "/v1/sds-put", "status": 200, "body": "put-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/ns", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "cache"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "sd-new"},
                    {"method": "POST", "path": "/v1/sds-put", "status": 200, "body": "put-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-c-sds-p2",
                "family": "w19-c-sds",
                "entry_file": "main.c",
                "entry_src": sds_entry,
                "id_a": "w19-c-sds-p2a",
                "id_b": "w19-c-sds-p2b",
                "argv_a": ["cfg/k2.txt"],
                "argv_b": ["cfg/k2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sd-ok"},
                    "fs": {"cfg/k2.txt": "  RateLimit  \n", "sds.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sd-ok"},
                    "fs": {"cfg/k2.txt": "  RateLimit  \n", "sds.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/ns", "status": 200, "body": "prod"},
                    {"method": "POST", "path": "/v1/sds-put", "status": 200, "body": "ok-p"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/ns", "status": 200, "body": "stage"},
                    {"method": "POST", "path": "/v1/sds-put", "status": 200, "body": "ok-s"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    return rows, errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "c.jsonl")
    args = ap.parse_args()
    rows, errors = build_all()
    write_shard(rows, args.out)
    print(f"[wave19/c] DONE rows={len(rows)} errors={len(errors)} -> {args.out}", file=sys.stderr, flush=True)
    if errors:
        for e in errors:
            print(f"  ERR: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
