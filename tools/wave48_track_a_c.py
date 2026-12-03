#!/usr/bin/env python3
"""Wave 48 — Track A: Real-OSS C11 POSIX / stdio / pointer / file-system messy I/O.

5 brand-new disjoint permissive-licensed GitHub OSS C repos x 6 tasks (3 divergent pairs) = 30 rows:
  Train (4 repos, 24 rows):
    1. rxi/log.c           (MIT)       - callback-based logger with FILE* sinks, lock fn, level filters
    2. sheredom/hashmap.h  (Unlicense) - open-addressing pointer hash map with iteration & removal
    3. tidwall/rtree.c     (MIT)       - 2D bounding-box R-tree spatial index with callbacks & deletes
    4. zserge/expr         (MIT)       - recursive-descent math/policy expression evaluator
  Eval (1 repo, 6 rows):
    5. jibsen/parg         (MIT)       - POSIX getopt/getopt_long CLI parser with parg_state pointers
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from wave48_common import (  # noqa: E402
    ensure_oss_repo,
    export_wave48_c_or_bash_row,
    read_oss_files,
    verify_pair_divergence,
)

W48_HTTP_H = r'''#ifndef W48_HTTP_H
#define W48_HTTP_H

typedef struct {
    int status;
    char body[4096];
} HttpResp;

int w48_http_request(
    const char *base_url,
    const char *method,
    const char *path,
    const char *token,
    const char *req_body,
    HttpResp *out
);

int w48_http_get_retry(
    const char *base_url,
    const char *path,
    const char *token,
    int max_attempts,
    HttpResp *out,
    int *tries_out
);

int w48_http_get_refresh(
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

W48_HTTP_C = r'''#include "w48_http.h"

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

int w48_http_request(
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

int w48_http_get_retry(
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
        st = w48_http_request(base_url, "GET", path, token, NULL, out);
        if (st != 503 && st != 429) break;
    }
    if (tries_out) *tries_out = tries;
    return st;
}

int w48_http_get_refresh(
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
    int st = w48_http_request(base_url, "GET", path, token_out, NULL, out);
    if (st == 401) {
        HttpResp rf;
        char body[256];
        snprintf(body, sizeof(body), "token=%s", token_out);
        int rf_st = w48_http_request(base_url, "POST", "/v1/auth/refresh", NULL, body, &rf);
        if (rf_st == 200) {
            size_t n = strlen(rf.body);
            while (n > 0 && (rf.body[n - 1] == '\n' || rf.body[n - 1] == '\r')) rf.body[--n] = '\0';
            snprintf(token_out, (size_t)token_cap, "%s", rf.body);
            refreshed = 1;
            st = w48_http_request(base_url, "GET", path, token_out, NULL, out);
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


# ===========================================================================
# Repo 1 (Train): rxi/log.c (MIT)
# ===========================================================================

C_LOG_MAIN = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "../vendor/log.h"
#include "w48_http.h"

typedef struct {
    FILE *fp;
    int emitted;
    int warn_or_higher;
    int locks;
} SinkState;

static void det_lock_fn(bool lock, void *udata) {
    SinkState *st = (SinkState *)udata;
    if (lock && st) st->locks++;
}

static void det_sink_fn(log_Event *ev) {
    SinkState *st = (SinkState *)ev->udata;
    if (!st || !st->fp) return;
    st->emitted++;
    if (ev->level >= LOG_WARN) st->warn_or_higher++;
    fprintf(st->fp, "[%s] ", log_level_string(ev->level));
    vfprintf(st->fp, ev->fmt, ev->ap);
    fprintf(st->fp, "\n");
}

static int parse_level(const char *s) {
    if (!s) return LOG_INFO;
    if (strcmp(s, "TRACE") == 0) return LOG_TRACE;
    if (strcmp(s, "DEBUG") == 0) return LOG_DEBUG;
    if (strcmp(s, "INFO") == 0) return LOG_INFO;
    if (strcmp(s, "WARN") == 0) return LOG_WARN;
    if (strcmp(s, "ERROR") == 0) return LOG_ERROR;
    return LOG_FATAL;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: log_router <events_file>\n");
        return 2;
    }
    const char *in_path = argv[1];
    mkdir("out", 0755);
    mkdir("state", 0755);
    const char *lvl_env = getenv("LOG_LEVEL");
    const char *base_url = getenv("API_BASE_URL");
    const char *token = getenv("API_TOKEN");

    FILE *lck = fopen("state/router.lock", "r");
    if (lck) {
        char buf[32] = {0};
        fgets(buf, sizeof(buf), lck);
        fclose(lck);
        if (strncmp(buf, "HOLD", 4) == 0) {
            fprintf(stderr, "locked: router busy\n");
            FILE *er = fopen("out/status.txt", "w");
            if (er) { fprintf(er, "BLOCKED\n"); fclose(er); }
            return 3;
        }
        remove("state/router.lock");
    }

    int min_lvl = parse_level(lvl_env);
    FILE *in = fopen(in_path, "r");
    if (!in) {
        fprintf(stderr, "missing input: %s\n", in_path);
        return 1;
    }
    FILE *sink = fopen("out/filtered.log", "w");
    if (!sink) { fclose(in); return 1; }

    SinkState state = { sink, 0, 0, 0 };
    log_set_quiet(true);
    log_set_level(min_lvl);
    log_set_lock(det_lock_fn, &state);
    log_add_callback(det_sink_fn, &state, min_lvl);

    char line[256];
    int total_in = 0;
    while (fgets(line, sizeof(line), in)) {
        size_t n = strlen(line);
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (n == 0) continue;
        char *sep = strchr(line, '|');
        if (!sep) continue;
        *sep = '\0';
        int lv = parse_level(line);
        const char *msg = sep + 1;
        total_in++;
        log_log(lv, "events", total_in, "%s", msg);
    }
    fclose(in);
    fclose(sink);

    int alert_status = 0;
    int tries = 0;
    if (base_url && base_url[0] && state.warn_or_higher > 0) {
        HttpResp r;
        char payload[128];
        snprintf(payload, sizeof(payload), "emitted=%d&alerts=%d", state.emitted, state.warn_or_higher);
        alert_status = w48_http_request(base_url, "POST", "/v1/alerts", token, payload, &r);
        tries = 1;
    } else if (base_url && base_url[0]) {
        HttpResp r;
        alert_status = w48_http_get_retry(base_url, "/v1/health", token, 2, &r, &tries);
    }

    FILE *sum = fopen("out/status.txt", "w");
    if (sum) {
        fprintf(sum, "in=%d emitted=%d alerts=%d locks=%d http=%d tries=%d\n",
                total_in, state.emitted, state.warn_or_higher, state.locks, alert_status, tries);
        fclose(sum);
    }
    printf("in=%d emitted=%d alerts=%d locks=%d http=%d\n",
           total_in, state.emitted, state.warn_or_higher, state.locks, alert_status);
    return state.warn_or_higher >= 3 ? 4 : 0;
}
'''


# ===========================================================================
# Repo 2 (Train): sheredom/hashmap.h (Unlicense)
# ===========================================================================

C_HASHMAP_MAIN = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "../vendor/hashmap.h"
#include "w48_http.h"

typedef struct {
    char sku[32];
    int qty;
    int unit_price;
} Item;

typedef struct {
    Item *items[32];
    int count;
} CollectCtx;

static int collect_cb(void *const ctx, void *const val) {
    CollectCtx *c = (CollectCtx *)ctx;
    if (c->count < 32) c->items[c->count++] = (Item *)val;
    return 0;
}

static int cmp_item_ptr(const void *a, const void *b) {
    const Item *ia = *(const Item *const *)a;
    const Item *ib = *(const Item *const *)b;
    return strcmp(ia->sku, ib->sku);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: inv_ledger <ops_file>\n");
        return 2;
    }
    const char *base_url = getenv("API_BASE_URL");
    mkdir("out", 0755);
    mkdir("state", 0755);
    const char *token_in = getenv("API_TOKEN");
    const char *mode = getenv("SYNC_MODE");

    struct hashmap_s map;
    if (hashmap_create(16, &map) != 0) return 1;

    Item pool[32];
    int pool_n = 0;

    FILE *f = fopen(argv[1], "r");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", argv[1]);
        hashmap_destroy(&map);
        return 1;
    }
    char line[128];
    int removed = 0;
    while (fgets(line, sizeof(line), f)) {
        char op[16], sku[32];
        int val = 0, price = 0;
        if (sscanf(line, "%15s %31s %d %d", op, sku, &val, &price) >= 2) {
            if (strcmp(op, "PUT") == 0) {
                Item *ex = (Item *)hashmap_get(&map, sku, (unsigned)strlen(sku));
                if (ex) {
                    ex->qty += val;
                    if (price > 0) ex->unit_price = price;
                } else if (pool_n < 32) {
                    Item *it = &pool[pool_n++];
                    snprintf(it->sku, sizeof(it->sku), "%s", sku);
                    it->qty = val;
                    it->unit_price = price;
                    hashmap_put(&map, it->sku, (unsigned)strlen(it->sku), it);
                }
            } else if (strcmp(op, "DEL") == 0) {
                if (hashmap_remove(&map, sku, (unsigned)strlen(sku)) == 0) removed++;
            }
        }
    }
    fclose(f);

    int tax_pct = 0;
    int refreshed = 0;
    char tok_out[128] = {0};
    int http_st = 0;
    if (base_url && base_url[0]) {
        HttpResp r;
        http_st = w48_http_get_refresh(base_url, "/v1/tax", token_in, tok_out, sizeof(tok_out), &r, &refreshed);
        if (http_st == 200) tax_pct = atoi(r.body);
    }

    CollectCtx cctx = { {0}, 0 };
    hashmap_iterate(&map, collect_cb, &cctx);
    qsort(cctx.items, (size_t)cctx.count, sizeof(Item *), cmp_item_ptr);

    int subtotal = 0;
    FILE *out = fopen("out/inventory.tsv", "w");
    if (!out) { hashmap_destroy(&map); return 1; }
    for (int i = 0; i < cctx.count; i++) {
        int line_tot = cctx.items[i]->qty * cctx.items[i]->unit_price;
        subtotal += line_tot;
        fprintf(out, "%s\t%d\t%d\t%d\n",
                cctx.items[i]->sku, cctx.items[i]->qty, cctx.items[i]->unit_price, line_tot);
    }
    fclose(out);

    int grand = subtotal + (subtotal * tax_pct) / 100;
    if (mode && strcmp(mode, "commit") == 0 && base_url && base_url[0]) {
        HttpResp pr;
        char body[128];
        snprintf(body, sizeof(body), "count=%d&grand=%d", cctx.count, grand);
        w48_http_request(base_url, "POST", "/v1/ledger/commit", tok_out[0] ? tok_out : token_in, body, &pr);
        remove("state/dirty.flag");
    } else {
        FILE *df = fopen("state/dirty.flag", "w");
        if (df) { fprintf(df, "pending=%d\n", grand); fclose(df); }
    }

    printf("entries=%d removed=%d subtotal=%d tax=%d grand=%d refreshed=%d\n",
           cctx.count, removed, subtotal, tax_pct, grand, refreshed);
    hashmap_destroy(&map);
    return http_st == 200 ? 0 : 1;
}
'''


# ===========================================================================
# Repo 3 (Train): tidwall/rtree.c (MIT)
# ===========================================================================

C_RTREE_MAIN = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "../vendor/rtree.h"
#include "w48_http.h"

typedef struct {
    char id[24];
    double x0, y0, x1, y1;
    int priority;
} Zone;

typedef struct {
    const Zone *hits[32];
    int count;
    int prio_sum;
} SearchCtx;

static bool hit_iter(const double *min, const double *max, const void *data, void *udata) {
    (void)min; (void)max;
    SearchCtx *ctx = (SearchCtx *)udata;
    const Zone *z = (const Zone *)data;
    if (ctx->count < 32) {
        ctx->hits[ctx->count++] = z;
        ctx->prio_sum += z->priority;
    }
    return true;
}

static int cmp_zone_ptr(const void *a, const void *b) {
    const Zone *za = *(const Zone *const *)a;
    const Zone *zb = *(const Zone *const *)b;
    return strcmp(za->id, zb->id);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: geo_index <zones_file> [delete_id]\n");
        return 2;
    }
    const char *base_url = getenv("API_BASE_URL");
    mkdir("out", 0755);
    mkdir("state", 0755);
    const char *token = getenv("API_TOKEN");

    struct rtree *tr = rtree_new();
    if (!tr) return 1;

    Zone zones[32];
    int zn = 0;
    FILE *zf = fopen(argv[1], "r");
    if (!zf) { rtree_free(tr); return 1; }
    char line[128];
    while (fgets(line, sizeof(line), zf) && zn < 32) {
        Zone *z = &zones[zn];
        if (sscanf(line, "%23s %lf %lf %lf %lf %d", z->id, &z->x0, &z->y0, &z->x1, &z->y1, &z->priority) == 6) {
            double mn[2] = { z->x0, z->y0 };
            double mx[2] = { z->x1, z->y1 };
            rtree_insert(tr, mn, mx, z);
            zn++;
        }
    }
    fclose(zf);

    int deleted = 0;
    if (argc >= 3 && argv[2][0] && strcmp(argv[2], "-") != 0) {
        for (int i = 0; i < zn; i++) {
            if (strcmp(zones[i].id, argv[2]) == 0) {
                double mn[2] = { zones[i].x0, zones[i].y0 };
                double mx[2] = { zones[i].x1, zones[i].y1 };
                if (rtree_delete(tr, mn, mx, &zones[i])) deleted++;
                break;
            }
        }
    }

    double qmin[2] = {0, 0}, qmax[2] = {10, 10};
    int tries = 0;
    int st = 0;
    if (base_url && base_url[0]) {
        HttpResp r;
        st = w48_http_get_retry(base_url, "/v1/query-bbox", token, 3, &r, &tries);
        if (st == 200) {
            sscanf(r.body, "%lf %lf %lf %lf", &qmin[0], &qmin[1], &qmax[0], &qmax[1]);
        }
    }

    SearchCtx sctx = { {0}, 0, 0 };
    rtree_search(tr, qmin, qmax, hit_iter, &sctx);
    qsort(sctx.hits, (size_t)sctx.count, sizeof(const Zone *), cmp_zone_ptr);

    FILE *out = fopen("out/matches.txt", "w");
    if (out) {
        for (int i = 0; i < sctx.count; i++) {
            fprintf(out, "%s:%d\n", sctx.hits[i]->id, sctx.hits[i]->priority);
        }
        fclose(out);
    }

    if (sctx.prio_sum >= 10 && base_url && base_url[0]) {
        HttpResp ar;
        char body[128];
        snprintf(body, sizeof(body), "hits=%d&prio=%d", sctx.count, sctx.prio_sum);
        w48_http_request(base_url, "POST", "/v1/dispatch", token, body, &ar);
        remove("state/idle.marker");
    } else {
        FILE *im = fopen("state/idle.marker", "w");
        if (im) { fprintf(im, "prio=%d\n", sctx.prio_sum); fclose(im); }
    }

    printf("indexed=%zu deleted=%d hits=%d prio=%d tries=%d\n",
           rtree_count(tr), deleted, sctx.count, sctx.prio_sum, tries);
    rtree_free(tr);
    return st == 200 ? 0 : 1;
}
'''


# ===========================================================================
# Repo 4 (Train): zserge/expr (MIT)
# ===========================================================================

C_EXPR_MAIN = r'''#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "../vendor/expr.h"
#include "w48_http.h"

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: rule_eval <formula_file>\n");
        return 2;
    }
    const char *base_url = getenv("API_BASE_URL");
    mkdir("out", 0755);
    mkdir("state", 0755);
    const char *token_in = getenv("API_TOKEN");
    const char *base_env = getenv("BASE_UNITS");
    const char *cap_env = getenv("MAX_CAP");

    FILE *ff = fopen(argv[1], "r");
    if (!ff) {
        fprintf(stderr, "missing formula %s\n", argv[1]);
        return 1;
    }
    char formula[256] = {0};
    if (!fgets(formula, sizeof(formula), ff)) {
        fclose(ff);
        fprintf(stderr, "empty formula\n");
        return 1;
    }
    fclose(ff);
    size_t flen = strlen(formula);
    while (flen > 0 && (formula[flen - 1] == '\n' || formula[flen - 1] == '\r')) formula[--flen] = '\0';

    float rate = 1.0f;
    float bonus = 0.0f;
    int refreshed = 0;
    char tok_out[128] = {0};
    int st = 200;
    if (base_url && base_url[0]) {
        HttpResp r;
        st = w48_http_get_refresh(base_url, "/v1/rates", token_in, tok_out, sizeof(tok_out), &r, &refreshed);
        if (st == 200) sscanf(r.body, "%f %f", &rate, &bonus);
    }

    struct expr_var_list vars = {0};
    struct expr_var *v_u = expr_var(&vars, "u", 1);
    struct expr_var *v_r = expr_var(&vars, "r", 1);
    struct expr_var *v_b = expr_var(&vars, "b", 1);
    v_u->value = base_env ? (float)atof(base_env) : 10.0f;
    v_r->value = rate;
    v_b->value = bonus;

    struct expr *e = expr_create(formula, flen, &vars, NULL);
    if (!e) {
        expr_destroy(NULL, &vars);
        fprintf(stderr, "syntax error in formula\n");
        FILE *ef = fopen("out/eval.err", "w");
        if (ef) { fprintf(ef, "PARSE_ERROR\n"); fclose(ef); }
        return 3;
    }
    float raw_val = expr_eval(e);
    expr_destroy(e, &vars);

    int val_int = (int)llroundf(raw_val);
    int cap = cap_env ? atoi(cap_env) : 1000;
    int capped = 0;
    if (val_int > cap) {
        val_int = cap;
        capped = 1;
    }

    FILE *out = fopen("out/quote.txt", "w");
    if (out) {
        fprintf(out, "val=%d capped=%d refreshed=%d\n", val_int, capped, refreshed);
        fclose(out);
    }
    if (capped) {
        if (base_url && base_url[0]) {
            HttpResp pr;
            char payload[96];
            snprintf(payload, sizeof(payload), "capped=%d&cap=%d", val_int, cap);
            w48_http_request(base_url, "POST", "/v1/cap-audit", tok_out[0] ? tok_out : token_in, payload, &pr);
        }
        remove("state/uncapped.ok");
    } else {
        FILE *okf = fopen("state/uncapped.ok", "w");
        if (okf) { fprintf(okf, "%d\n", val_int); fclose(okf); }
    }

    printf("val=%d capped=%d refreshed=%d http=%d\n", val_int, capped, refreshed, st);
    return capped ? 5 : 0;
}
'''


# ===========================================================================
# Repo 5 (Eval): jibsen/parg (MIT)
# ===========================================================================

C_PARG_MAIN = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "../vendor/parg.h"
#include "w48_http.h"

int main(int argc, char **argv) {
    struct parg_state ps;
    mkdir("out", 0755);
    mkdir("state", 0755);
    parg_init(&ps);

    const struct parg_option longopts[] = {
        { "mode",   PARG_REQARG, NULL, 'm' },
        { "strict", PARG_NOARG,  NULL, 's' },
        { "limit",  PARG_REQARG, NULL, 'l' },
        { NULL,     0,           NULL,  0  }
    };

    const char *mode = "sum";
    int strict = 0;
    int limit = 100;
    const char *files_in[8];
    int nfiles = 0;

    int c;
    while ((c = parg_getopt_long(&ps, argc, argv, ":m:sl:", longopts, NULL)) != -1) {
        if (c == 'm') {
            mode = ps.optarg;
        } else if (c == 's') {
            strict = 1;
        } else if (c == 'l') {
            limit = atoi(ps.optarg);
        } else if (c == 1) {
            if (nfiles < 8) files_in[nfiles++] = ps.optarg;
        } else {
            fprintf(stderr, "bad option: -%c\n", ps.optopt ? ps.optopt : '?');
            FILE *ef = fopen("out/cli.err", "w");
            if (ef) { fprintf(ef, "BAD_OPT:%c\n", ps.optopt ? ps.optopt : '?'); fclose(ef); }
            return 2;
        }
    }

    const char *base_url = getenv("API_BASE_URL");
    const char *token = getenv("API_TOKEN");

    int total = 0;
    int max_v = -999999;
    int bad_lines = 0;
    int valid = 0;
    for (int i = 0; i < nfiles; i++) {
        FILE *fp = fopen(files_in[i], "r");
        if (!fp) {
            bad_lines++;
            continue;
        }
        char buf[64];
        while (fgets(buf, sizeof(buf), fp)) {
            char *endp = NULL;
            long v = strtol(buf, &endp, 10);
            if (endp == buf) {
                bad_lines++;
            } else {
                valid++;
                total += (int)v;
                if ((int)v > max_v) max_v = (int)v;
            }
        }
        fclose(fp);
    }

    if (strict && bad_lines > 0) {
        fprintf(stderr, "strict failure: bad=%d\n", bad_lines);
        remove("state/last_ok.txt");
        FILE *ef = fopen("out/cli.err", "w");
        if (ef) { fprintf(ef, "STRICT_BAD:%d\n", bad_lines); fclose(ef); }
        return 3;
    }

    int metric = (strcmp(mode, "max") == 0) ? (valid > 0 ? max_v : 0) : total;
    int over = metric > limit ? 1 : 0;
    int http_st = 0;
    int tries = 0;
    if (base_url && base_url[0]) {
        HttpResp r;
        if (over) {
            char body[128];
            snprintf(body, sizeof(body), "mode=%s&metric=%d&limit=%d", mode, metric, limit);
            http_st = w48_http_request(base_url, "POST", "/v1/over-limit", token, body, &r);
            tries = 1;
        } else {
            http_st = w48_http_get_retry(base_url, "/v1/ack", token, 2, &r, &tries);
        }
    }

    FILE *ok = fopen("state/last_ok.txt", "w");
    if (ok) {
        fprintf(ok, "mode=%s metric=%d over=%d valid=%d\n", mode, metric, over, valid);
        fclose(ok);
    }
    printf("mode=%s metric=%d over=%d valid=%d bad=%d http=%d tries=%d\n",
           mode, metric, over, valid, bad_lines, http_st, tries);
    return over ? 4 : 0;
}
'''


def build_track_a_c_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    repo_specs: list[dict[str, Any]] = [
        # ---- Train 1: rxi/log.c ----
        {
            "repo": "rxi/log.c",
            "split": "train",
            "file_map": {"vendor/log.c": "src/log.c", "vendor/log.h": "src/log.h"},
            "entry_src": C_LOG_MAIN,
            "family": "w48-c-log-router",
            "pairs": [
                {
                    "pair_id": "w48-c-logc-p1",
                    "id_a": "w48-c-logc-p1a",
                    "id_b": "w48-c-logc-p1b",
                    "argv_a": ["data/events.log"],
                    "argv_b": ["data/events.log"],
                    "world_a": {
                        "env": {"LOG_LEVEL": "INFO", "API_BASE_URL": "http://api.local", "API_TOKEN": "tok-log"},
                        "fs": {
                            "data/events.log": "DEBUG|skip me\nINFO|boot ok\nWARN|disk 85%\nERROR|timeout db\n",
                            "state/router.lock": "STALE\n",
                        },
                    },
                    "world_b": {
                        "env": {"LOG_LEVEL": "ERROR", "API_BASE_URL": "http://api.local", "API_TOKEN": "tok-log"},
                        "fs": {
                            "data/events.log": "DEBUG|skip me\nINFO|boot ok\nWARN|disk 85%\nINFO|steady\n",
                            "state/router.lock": "STALE\n",
                        },
                    },
                    "http_a": [
                        {"method": "POST", "url": "http://api.local/v1/alerts", "status": 201, "body": "recorded"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/health", "status": 503, "body": "busy"},
                        {"method": "GET", "url": "http://api.local/v1/health", "status": 200, "body": "ok"},
                    ],
                    "features": ["rxi-logc", "callback-udata", "lock-fn", "fs-unlink"],
                },
                {
                    "pair_id": "w48-c-logc-p2",
                    "id_a": "w48-c-logc-p2a",
                    "id_b": "w48-c-logc-p2b",
                    "argv_a": ["data/events.log"],
                    "argv_b": ["data/events.log"],
                    "world_a": {
                        "env": {"LOG_LEVEL": "WARN", "API_BASE_URL": "http://api.local", "API_TOKEN": "tok-2"},
                        "fs": {
                            "data/events.log": "WARN|w1\nERROR|e1\nFATAL|f1\n",
                            "state/router.lock": "HOLD\n",
                        },
                    },
                    "world_b": {
                        "env": {"LOG_LEVEL": "WARN", "API_BASE_URL": "http://api.local", "API_TOKEN": "tok-2"},
                        "fs": {
                            "data/events.log": "WARN|w1\nERROR|e1\nFATAL|f1\n",
                            "state/router.lock": "STALE\n",
                        },
                    },
                    "http_a": [],
                    "http_b": [
                        {"method": "POST", "url": "http://api.local/v1/alerts", "status": 200, "body": "paged"},
                    ],
                    "features": ["rxi-logc", "lockfile-contention", "nonzero-exit"],
                },
                {
                    "pair_id": "w48-c-logc-p3",
                    "id_a": "w48-c-logc-p3a",
                    "id_b": "w48-c-logc-p3b",
                    "argv_a": ["data/batch.log"],
                    "argv_b": ["data/batch.log"],
                    "world_a": {
                        "env": {"LOG_LEVEL": "DEBUG", "API_BASE_URL": "http://api.local", "API_TOKEN": "tok-3"},
                        "fs": {"data/batch.log": "TRACE|t0\nDEBUG|d1\nINFO|i1\n"},
                    },
                    "world_b": {
                        "env": {"LOG_LEVEL": "TRACE", "API_BASE_URL": "http://api.local", "API_TOKEN": "tok-3"},
                        "fs": {"data/batch.log": "TRACE|t0\nDEBUG|d1\nWARN|w1\n"},
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/health", "status": 200, "body": "green"},
                    ],
                    "http_b": [
                        {"method": "POST", "url": "http://api.local/v1/alerts", "status": 202, "body": "queued"},
                    ],
                    "features": ["rxi-logc", "level-threshold", "file-sink"],
                },
            ],
        },
        # ---- Train 2: sheredom/hashmap.h ----
        {
            "repo": "sheredom/hashmap.h",
            "split": "train",
            "file_map": {"vendor/hashmap.h": "hashmap.h"},
            "entry_src": C_HASHMAP_MAIN,
            "family": "w48-c-hashmap-ledger",
            "pairs": [
                {
                    "pair_id": "w48-c-hmap-p1",
                    "id_a": "w48-c-hmap-p1a",
                    "id_b": "w48-c-hmap-p1b",
                    "argv_a": ["data/ops.txt"],
                    "argv_b": ["data/ops.txt"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "old-tok", "SYNC_MODE": "commit"},
                        "fs": {
                            "data/ops.txt": "PUT bolt 4 10\nPUT nut 5 6\nPUT bolt 2 10\nDEL nut\n",
                            "state/dirty.flag": "pending=1\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "good-tok", "SYNC_MODE": "dry"},
                        "fs": {
                            "data/ops.txt": "PUT bolt 4 10\nPUT nut 5 6\nPUT bolt 2 10\n",
                            "state/dirty.flag": "pending=1\n",
                        },
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/tax", "status": 401, "body": "expired"},
                        {"method": "POST", "url": "http://api.local/v1/auth/refresh", "status": 200, "body": "fresh-tok\n"},
                        {"method": "GET", "url": "http://api.local/v1/tax", "status": 200, "body": "10"},
                        {"method": "POST", "url": "http://api.local/v1/ledger/commit", "status": 200, "body": "committed"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/tax", "status": 200, "body": "10"},
                    ],
                    "features": ["sheredom-hashmap", "auth-refresh", "pointer-iterate", "fs-unlink"],
                },
                {
                    "pair_id": "w48-c-hmap-p2",
                    "id_a": "w48-c-hmap-p2a",
                    "id_b": "w48-c-hmap-p2b",
                    "argv_a": ["data/ops.txt"],
                    "argv_b": ["data/ops.txt"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t-a", "SYNC_MODE": "commit"},
                        "fs": {
                            "data/ops.txt": "PUT cap 3 20\nPUT res 10 5\nDEL missing\n",
                            "state/dirty.flag": "old\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t-a", "SYNC_MODE": "dry"},
                        "fs": {
                            "data/ops.txt": "PUT cap 3 20\nPUT res 10 5\nDEL cap\n",
                        },
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/tax", "status": 200, "body": "5"},
                        {"method": "POST", "url": "http://api.local/v1/ledger/commit", "status": 200, "body": "ok"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/tax", "status": 200, "body": "20"},
                    ],
                    "features": ["sheredom-hashmap", "remove-key", "tsv-report"],
                },
                {
                    "pair_id": "w48-c-hmap-p3",
                    "id_a": "w48-c-hmap-p3a",
                    "id_b": "w48-c-hmap-p3b",
                    "argv_a": ["data/ops.txt"],
                    "argv_b": ["data/ops.txt"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t-3", "SYNC_MODE": "dry"},
                        "fs": {"data/ops.txt": "PUT wire 2 50\nPUT fuse 4 25\n"},
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t-3", "SYNC_MODE": "commit"},
                        "fs": {"data/ops.txt": "PUT wire 2 50\nPUT fuse 4 25\n", "state/dirty.flag": "1\n"},
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/tax", "status": 500, "body": "err"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/tax", "status": 200, "body": "0"},
                        {"method": "POST", "url": "http://api.local/v1/ledger/commit", "status": 200, "body": "ok"},
                    ],
                    "features": ["sheredom-hashmap", "http-error-exit", "state-flag"],
                },
            ],
        },
        # ---- Train 3: tidwall/rtree.c ----
        {
            "repo": "tidwall/rtree.c",
            "split": "train",
            "file_map": {"vendor/rtree.c": "rtree.c", "vendor/rtree.h": "rtree.h"},
            "entry_src": C_RTREE_MAIN,
            "family": "w48-c-rtree-spatial",
            "pairs": [
                {
                    "pair_id": "w48-c-rtree-p1",
                    "id_a": "w48-c-rtree-p1a",
                    "id_b": "w48-c-rtree-p1b",
                    "argv_a": ["data/zones.txt", "-"],
                    "argv_b": ["data/zones.txt", "z2"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "geo-1"},
                        "fs": {
                            "data/zones.txt": "z1 0 0 5 5 6\nz2 3 3 8 8 7\nz3 20 20 25 25 9\n",
                            "state/idle.marker": "init\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "geo-1"},
                        "fs": {
                            "data/zones.txt": "z1 0 0 5 5 6\nz2 3 3 8 8 7\nz3 20 20 25 25 9\n",
                            "state/idle.marker": "init\n",
                        },
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/query-bbox", "status": 503, "body": "retry"},
                        {"method": "GET", "url": "http://api.local/v1/query-bbox", "status": 200, "body": "2 2 6 6"},
                        {"method": "POST", "url": "http://api.local/v1/dispatch", "status": 200, "body": "sent"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/query-bbox", "status": 200, "body": "2 2 6 6"},
                    ],
                    "features": ["tidwall-rtree", "spatial-search", "retry-503", "rtree-delete"],
                },
                {
                    "pair_id": "w48-c-rtree-p2",
                    "id_a": "w48-c-rtree-p2a",
                    "id_b": "w48-c-rtree-p2b",
                    "argv_a": ["data/zones.txt", "-"],
                    "argv_b": ["data/zones.txt", "-"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "geo-2"},
                        "fs": {
                            "data/zones.txt": "alpha 0 0 4 4 4\nbeta 10 10 15 15 12\ngamma 12 12 18 18 5\n",
                            "state/idle.marker": "old\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "geo-2"},
                        "fs": {
                            "data/zones.txt": "alpha 0 0 4 4 4\nbeta 10 10 15 15 12\ngamma 12 12 18 18 5\n",
                            "state/idle.marker": "old\n",
                        },
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/query-bbox", "status": 200, "body": "11 11 16 16"},
                        {"method": "POST", "url": "http://api.local/v1/dispatch", "status": 201, "body": "dispatched"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/query-bbox", "status": 200, "body": "0 0 3 3"},
                    ],
                    "features": ["tidwall-rtree", "bbox-branch", "dispatch-post"],
                },
                {
                    "pair_id": "w48-c-rtree-p3",
                    "id_a": "w48-c-rtree-p3a",
                    "id_b": "w48-c-rtree-p3b",
                    "argv_a": ["data/zones.txt", "north"],
                    "argv_b": ["data/zones.txt", "-"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "geo-3"},
                        "fs": {"data/zones.txt": "north 1 1 9 9 11\nsouth 1 1 9 9 3\n"},
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "geo-3"},
                        "fs": {"data/zones.txt": "north 1 1 9 9 11\nsouth 1 1 9 9 3\n", "state/idle.marker": "x\n"},
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/query-bbox", "status": 200, "body": "2 2 8 8"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/query-bbox", "status": 429, "body": "slow"},
                        {"method": "GET", "url": "http://api.local/v1/query-bbox", "status": 200, "body": "2 2 8 8"},
                        {"method": "POST", "url": "http://api.local/v1/dispatch", "status": 200, "body": "ok"},
                    ],
                    "features": ["tidwall-rtree", "retry-429", "fs-unlink"],
                },
            ],
        },
        # ---- Train 4: zserge/expr ----
        {
            "repo": "zserge/expr",
            "split": "train",
            "file_map": {"vendor/expr.h": "expr.h"},
            "entry_src": C_EXPR_MAIN,
            "family": "w48-c-expr-policy",
            "pairs": [
                {
                    "pair_id": "w48-c-expr-p1",
                    "id_a": "w48-c-expr-p1a",
                    "id_b": "w48-c-expr-p1b",
                    "argv_a": ["rules/price.expr"],
                    "argv_b": ["rules/price.expr"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "stale-e1", "BASE_UNITS": "20", "MAX_CAP": "100"},
                        "fs": {
                            "rules/price.expr": "u * r + b\n",
                            "state/uncapped.ok": "prev\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "live-e1", "BASE_UNITS": "10", "MAX_CAP": "100"},
                        "fs": {
                            "rules/price.expr": "u * r + b\n",
                        },
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/rates", "status": 401, "body": "no"},
                        {"method": "POST", "url": "http://api.local/v1/auth/refresh", "status": 200, "body": "new-e1\n"},
                        {"method": "GET", "url": "http://api.local/v1/rates", "status": 200, "body": "6 15"},
                        {"method": "POST", "url": "http://api.local/v1/cap-audit", "status": 200, "body": "audited"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/rates", "status": 200, "body": "6 15"},
                    ],
                    "features": ["zserge-expr", "auth-refresh", "cap-audit", "nonzero-exit"],
                },
                {
                    "pair_id": "w48-c-expr-p2",
                    "id_a": "w48-c-expr-p2a",
                    "id_b": "w48-c-expr-p2b",
                    "argv_a": ["rules/tier.expr"],
                    "argv_b": ["rules/tier.expr"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t2", "BASE_UNITS": "12", "MAX_CAP": "200"},
                        "fs": {"rules/tier.expr": "(u > 10) * (u * r) + b\n"},
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t2", "BASE_UNITS": "8", "MAX_CAP": "200"},
                        "fs": {"rules/tier.expr": "(u > 10) * (u * r) + b\n"},
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/rates", "status": 200, "body": "5 10"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/rates", "status": 200, "body": "5 10"},
                    ],
                    "features": ["zserge-expr", "conditional-expr", "pointer-vars"],
                },
                {
                    "pair_id": "w48-c-expr-p3",
                    "id_a": "w48-c-expr-p3a",
                    "id_b": "w48-c-expr-p3b",
                    "argv_a": ["rules/bad.expr"],
                    "argv_b": ["rules/good.expr"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t3", "BASE_UNITS": "4", "MAX_CAP": "50"},
                        "fs": {"rules/bad.expr": "u * (r +\n"},
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t3", "BASE_UNITS": "4", "MAX_CAP": "50"},
                        "fs": {"rules/good.expr": "u * r + b * 2\n"},
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/rates", "status": 200, "body": "3 4"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/rates", "status": 200, "body": "3 4"},
                    ],
                    "features": ["zserge-expr", "parse-error-exit", "stderr-error"],
                },
            ],
        },
        # ---- Eval 5: jibsen/parg ----
        {
            "repo": "jibsen/parg",
            "split": "eval",
            "file_map": {"vendor/parg.c": "parg.c", "vendor/parg.h": "parg.h"},
            "entry_src": C_PARG_MAIN,
            "family": "w48-c-parg-cli",
            "pairs": [
                {
                    "pair_id": "w48-c-parg-p1",
                    "id_a": "w48-c-parg-p1a",
                    "id_b": "w48-c-parg-p1b",
                    "argv_a": ["--mode=sum", "-l", "50", "data/a.txt", "data/b.txt"],
                    "argv_b": ["--mode=max", "-l", "50", "data/a.txt", "data/b.txt"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "pg-1"},
                        "fs": {"data/a.txt": "20\n15\n", "data/b.txt": "25\n"},
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "pg-1"},
                        "fs": {"data/a.txt": "20\n15\n", "data/b.txt": "25\n"},
                    },
                    "http_a": [
                        {"method": "POST", "url": "http://api.local/v1/over-limit", "status": 200, "body": "flagged"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/ack", "status": 503, "body": "wait"},
                        {"method": "GET", "url": "http://api.local/v1/ack", "status": 200, "body": "acked"},
                    ],
                    "features": ["jibsen-parg", "getopt-long", "over-limit-post", "retry-503"],
                },
                {
                    "pair_id": "w48-c-parg-p2",
                    "id_a": "w48-c-parg-p2a",
                    "id_b": "w48-c-parg-p2b",
                    "argv_a": ["--strict", "-l", "80", "data/mixed.txt"],
                    "argv_b": ["-l", "80", "data/mixed.txt"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "pg-2"},
                        "fs": {"data/mixed.txt": "12\nbad_row\n18\n", "state/last_ok.txt": "old\n"},
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "pg-2"},
                        "fs": {"data/mixed.txt": "12\nbad_row\n18\n", "state/last_ok.txt": "old\n"},
                    },
                    "http_a": [],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/ack", "status": 200, "body": "ok"},
                    ],
                    "features": ["jibsen-parg", "strict-flag", "fs-unlink", "nonzero-exit"],
                },
                {
                    "pair_id": "w48-c-parg-p3",
                    "id_a": "w48-c-parg-p3a",
                    "id_b": "w48-c-parg-p3b",
                    "argv_a": ["-z", "data/nums.txt"],
                    "argv_b": ["-m", "sum", "-l", "30", "data/nums.txt"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "pg-3"},
                        "fs": {"data/nums.txt": "10\n15\n"},
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "pg-3"},
                        "fs": {"data/nums.txt": "10\n15\n"},
                    },
                    "http_a": [],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/ack", "status": 200, "body": "ok"},
                    ],
                    "features": ["jibsen-parg", "invalid-option", "stderr-error"],
                },
            ],
        },
    ]

    for rspec in repo_specs:
        repo = rspec["repo"]
        rdir, oss_meta = ensure_oss_repo("c", repo)
        vendored = read_oss_files(rdir, rspec["file_map"])
        oss_files = list(rspec["file_map"].values())
        files = {
            **vendored,
            "src/w48_http.h": W48_HTTP_H,
            "src/w48_http.c": W48_HTTP_C,
            "src/main.c": rspec["entry_src"],
        }
        for pair in rspec["pairs"]:
            ta = _mk_c_task(
                tid=pair["id_a"],
                family=rspec["family"],
                files=files,
                entry_file="src/main.c",
                argv=pair["argv_a"],
                initial_world=pair["world_a"],
                http_fixtures=pair.get("http_a") or None,
            )
            tb = _mk_c_task(
                tid=pair["id_b"],
                family=rspec["family"],
                files=files,
                entry_file="src/main.c",
                argv=pair["argv_b"],
                initial_world=pair["world_b"],
                http_fixtures=pair.get("http_b") or None,
            )
            ra = export_wave48_c_or_bash_row(
                ta,
                oss_meta=oss_meta,
                oss_files=oss_files,
                pair_id=pair["pair_id"],
                pair_role="a",
                split=rspec["split"],
                tier=4,
                features=pair["features"],
            )
            rb = export_wave48_c_or_bash_row(
                tb,
                oss_meta=oss_meta,
                oss_files=oss_files,
                pair_id=pair["pair_id"],
                pair_role="b",
                split=rspec["split"],
                tier=4,
                features=pair["features"],
            )
            verify_pair_divergence(ra, rb)
            rows.extend([ra, rb])
            print(f"[wave48-c] OK pair {pair['pair_id']} ({repo})", file=sys.stderr, flush=True)

    return rows


if __name__ == "__main__":
    out = build_track_a_c_rows()
    print(f"Built {len(out)} Track A C rows")
