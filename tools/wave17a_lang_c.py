"""Wave 17A & RealPolyglotBench v2 Part 1 — Real-OSS C11 Messy Real-I/O Builder.

Wave 17A Training (6 real GitHub OSS repos x 4 tasks = 24 tasks, 12 causal pairs, 6 families):
  1. kgabis/parson        (JSON DOM parser/serializer)        [4 tasks, 2 pairs, handover on pair 2]
  2. cktan/tomlc99        (TOML v0.5 config parser)           [4 tasks, 2 pairs, handover on pair 2]
  3. cesanta/mjson        (JSON/JSON-RPC embedded parser)     [4 tasks, 2 pairs]
  4. rxi/ini              (INI config parser)                 [4 tasks, 2 pairs]
  5. tidwall/btree.c      (In-memory B-tree engine)           [4 tasks, 2 pairs]
  6. benhoyt/ht           (FNV-1a open-addressed hash table)  [4 tasks, 2 pairs]

RealPolyglotBench v2 Part 1 Held-Out (`c-messy-io`, 3 DISJOINT real GitHub OSS repos -> 10 tasks, 5 pairs):
  1. cesanta/frozen       (Zero-alloc JSON scanf/printf)      [4 tasks, 2 pairs, handover on pair 2]
  2. zserge/partcl        (Embedded Tcl interpreter in C)     [4 tasks, 2 pairs]
  3. tidwall/json.c       (Zero-copy JSON token navigator)    [2 tasks, 1 pair]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from wave17a_oss_lib import (
    build_and_export_oss_task,
    clone_oss_repo,
    read_oss_files,
    verify_pair_divergence,
)

# ---------------------------------------------------------------------------
# Shared Modular Real-Stdlib C11 I/O Support Files (POSIX sockets + stdio FS)
# ---------------------------------------------------------------------------

C_HTTP_CLIENT_H = r"""#ifndef TINKER_HTTP_CLIENT_H
#define TINKER_HTTP_CLIENT_H

#include <stddef.h>

typedef struct {
    int status;
    char body[8192];
    char retry_after[32];
} HttpResp;

int http_request_simple(
    const char *base_url,
    const char *method,
    const char *path,
    const char *auth_header,
    const char *req_body,
    HttpResp *out
);

int http_get_with_retry(
    const char *base_url,
    const char *path,
    const char *auth_header,
    int max_attempts,
    HttpResp *out,
    int *attempts_used
);

#endif
"""

C_HTTP_CLIENT_C = r"""#include "http_client.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int parse_host_port(const char *base_url, char *host_out, size_t host_cap, int *port_out) {
    const char *hp = base_url;
    if (strncmp(hp, "http://", 7) == 0) {
        hp += 7;
    }
    const char *slash = strchr(hp, '/');
    size_t len = slash ? (size_t)(slash - hp) : strlen(hp);
    const char *colon = memchr(hp, ':', len);
    if (colon) {
        size_t hlen = (size_t)(colon - hp);
        if (hlen >= host_cap) hlen = host_cap - 1;
        memcpy(host_out, hp, hlen);
        host_out[hlen] = '\0';
        *port_out = atoi(colon + 1);
    } else {
        size_t hlen = len < host_cap - 1 ? len : host_cap - 1;
        memcpy(host_out, hp, hlen);
        host_out[hlen] = '\0';
        *port_out = 80;
    }
    return 0;
}

int http_request_simple(
    const char *base_url,
    const char *method,
    const char *path,
    const char *auth_header,
    const char *req_body,
    HttpResp *out
) {
    memset(out, 0, sizeof(*out));
    char host[64];
    int port = 80;
    parse_host_port(base_url, host, sizeof(host), &port);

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
    if (fd < 0) return -3;

    char req[8192];
    size_t body_len = req_body ? strlen(req_body) : 0;
    int pos = snprintf(req, sizeof(req), "%s %s HTTP/1.1\r\nHost: %s:%d\r\n", method, path, host, port);
    if (auth_header && auth_header[0]) {
        pos += snprintf(req + pos, sizeof(req) - (size_t)pos, "Authorization: %s\r\n", auth_header);
    }
    if (body_len > 0) {
        pos += snprintf(req + pos, sizeof(req) - (size_t)pos,
            "Content-Type: application/json\r\nContent-Length: %zu\r\n", body_len);
    }
    pos += snprintf(req + pos, sizeof(req) - (size_t)pos, "Connection: close\r\n\r\n");
    if (body_len > 0 && (size_t)pos + body_len < sizeof(req)) {
        memcpy(req + pos, req_body, body_len);
        pos += (int)body_len;
    }

    size_t sent = 0;
    while (sent < (size_t)pos) {
        ssize_t w = write(fd, req + sent, (size_t)pos - sent);
        if (w <= 0) { close(fd); return -4; }
        sent += (size_t)w;
    }

    char raw[12288];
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

    const char *ra = strstr(raw, "Retry-After:");
    if (!ra) ra = strstr(raw, "retry-after:");
    if (ra) {
        ra += 12;
        while (*ra == ' ' || *ra == '\t') ra++;
        size_t i = 0;
        while (ra[i] && ra[i] != '\r' && ra[i] != '\n' && i + 1 < sizeof(out->retry_after)) {
            out->retry_after[i] = ra[i];
            i++;
        }
        out->retry_after[i] = '\0';
    }

    const char *body = strstr(raw, "\r\n\r\n");
    if (body) {
        body += 4;
        size_t blen = strlen(body);
        if (blen >= sizeof(out->body)) blen = sizeof(out->body) - 1;
        memcpy(out->body, body, blen);
        out->body[blen] = '\0';
    }
    return 0;
}

int http_get_with_retry(
    const char *base_url,
    const char *path,
    const char *auth_header,
    int max_attempts,
    HttpResp *out,
    int *attempts_used
) {
    if (max_attempts < 1) max_attempts = 1;
    int tries = 0;
    for (int i = 0; i < max_attempts; i++) {
        tries++;
        int rc = http_request_simple(base_url, "GET", path, auth_header, NULL, out);
        if (rc != 0) {
            if (attempts_used) *attempts_used = tries;
            return rc;
        }
        if (out->status != 503 && out->status != 429) {
            break;
        }
    }
    if (attempts_used) *attempts_used = tries;
    return 0;
}
"""

C_FS_STORE_H = r"""#ifndef TINKER_FS_STORE_H
#define TINKER_FS_STORE_H

#include <stddef.h>

int fs_read_all(const char *path, char *buf, size_t cap);
int fs_write_atomic(const char *dir, const char *final_path, const char *content);
int fs_append_line(const char *dir, const char *path, const char *line);
int fs_remove_if_present(const char *path);

#endif
"""

C_FS_STORE_C = r"""#include "fs_store.h"

#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void ensure_dir_chain(const char *dir) {
    if (!dir || !dir[0]) return;
    char tmp[256];
    strncpy(tmp, dir, sizeof(tmp) - 1);
    tmp[sizeof(tmp) - 1] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
    mkdir(tmp, 0755);
}

int fs_read_all(const char *path, char *buf, size_t cap) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    size_t n = fread(buf, 1, cap - 1, f);
    buf[n] = '\0';
    fclose(f);
    return (int)n;
}

int fs_write_atomic(const char *dir, const char *final_path, const char *content) {
    ensure_dir_chain(dir);
    char tmp_path[300];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", final_path);
    FILE *f = fopen(tmp_path, "w");
    if (!f) return -1;
    fputs(content, f);
    fclose(f);
    return rename(tmp_path, final_path);
}

int fs_append_line(const char *dir, const char *path, const char *line) {
    ensure_dir_chain(dir);
    FILE *f = fopen(path, "a");
    if (!f) return -1;
    fputs(line, f);
    fputc('\n', f);
    fclose(f);
    return 0;
}

int fs_remove_if_present(const char *path) {
    if (access(path, F_OK) == 0) {
        return remove(path);
    }
    return 0;
}
"""

C_POLICY_H = r"""#ifndef TINKER_POLICY_H
#define TINKER_POLICY_H

typedef struct {
    const char *api_base;
    const char *app_env;
    int max_retries;
    int strict_mode;
} RuntimePolicy;

RuntimePolicy load_runtime_policy(void);

#endif
"""

C_POLICY_C = r"""#include "policy.h"

#include <stdlib.h>
#include <string.h>

RuntimePolicy load_runtime_policy(void) {
    RuntimePolicy p;
    const char *base = getenv("API_BASE_URL");
    const char *env = getenv("APP_ENV");
    const char *ret = getenv("MAX_RETRIES");
    const char *strict = getenv("STRICT_MODE");
    p.api_base = (base && base[0]) ? base : "http://127.0.0.1:80";
    p.app_env = (env && env[0]) ? env : "dev";
    p.max_retries = (ret && ret[0]) ? atoi(ret) : 2;
    if (p.max_retries < 1) p.max_retries = 1;
    p.strict_mode = (strict && (strcmp(strict, "1") == 0 || strcmp(strict, "true") == 0)) ? 1 : 0;
    return p;
}
"""


def _c_base_files(oss_files: dict[str, str], main_c: str) -> dict[str, str]:
    return {
        **oss_files,
        "src/http_client.h": C_HTTP_CLIENT_H,
        "src/http_client.c": C_HTTP_CLIENT_C,
        "src/fs_store.h": C_FS_STORE_H,
        "src/fs_store.c": C_FS_STORE_C,
        "src/policy.h": C_POLICY_H,
        "src/policy.c": C_POLICY_C,
        "src/main.c": main_c,
    }


def _run_c_repo_specs(
    repo: str,
    oss_map: dict[str, str],
    family: str,
    main_c: str,
    pairs: list[dict[str, Any]],
    *,
    split: str,
    split_prefix: str,
    track: str | None = None,
    benchmark: str | None = None,
    features: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with clone_oss_repo(repo) as (repo_dir, oss_meta):
        oss_texts = read_oss_files(repo_dir, oss_map)
        files = _c_base_files(oss_texts, main_c)
        oss_file_list = sorted(oss_texts.keys())
        for pair in pairs:
            pair_rows: list[dict[str, Any]] = []
            for role, item in (("base", pair["a"]), ("counterfactual", pair["b"])):
                task: dict[str, Any] = {
                    "id": item["id"],
                    "family": family,
                    "language": "c",
                    "executionKind": "cli",
                    "worldMode": "stateful",
                    "realIo": True,
                    "batchCommutativeReads": True,
                    "files": files,
                    "entryFile": "src/main.c",
                    "entry": "main",
                    "argv": item.get("argv", []),
                    "stdin": item.get("stdin", ""),
                    "initialWorld": item["initialWorld"],
                    "httpFixtures": item.get("httpFixtures", []),
                    "timeoutMs": 20000,
                }
                row = build_and_export_oss_task(
                    task,
                    oss_meta=oss_meta,
                    oss_files=oss_file_list,
                    split=split,
                    split_component=f"{split_prefix}:c:{family}",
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
# Wave 17A C Training Builder (6 real OSS repos -> 24 tasks, 12 causal pairs)
# ---------------------------------------------------------------------------

def build_wave17a_c_tasks() -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. kgabis/parson — JSON API ingestion, retry/auth, schema validation & atomic report write
    parson_main = r"""#include "http_client.h"
#include "fs_store.h"
#include "policy.h"
#include "vendor/parson.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    RuntimePolicy pol = load_runtime_policy();
    const char *region = (argc > 1) ? argv[1] : "us-east";

    char local_buf[4096];
    if (fs_read_all("config/defaults.json", local_buf, sizeof(local_buf)) < 0) {
        fprintf(stderr, "missing config/defaults.json\n");
        return 2;
    }
    JSON_Value *def_val = json_parse_string(local_buf);
    if (!def_val) {
        fprintf(stderr, "invalid defaults.json\n");
        return 3;
    }
    JSON_Object *def_obj = json_value_get_object(def_val);
    double min_score = json_object_get_number(def_obj, "min_score");

    char path[256];
    snprintf(path, sizeof(path), "/v1/deployments?region=%s&env=%s", region, pol.app_env);

    HttpResp resp;
    int attempts = 0;
    const char *token = getenv("API_TOKEN");
    char auth[128] = {0};
    if (token && token[0]) snprintf(auth, sizeof(auth), "Bearer %s", token);

    http_get_with_retry(pol.api_base, path, auth, pol.max_retries, &resp, &attempts);
    if (resp.status == 401) {
        HttpResp tok_resp;
        http_request_simple(pol.api_base, "POST", "/v1/auth/refresh", NULL, "{\"scope\":\"deploy\"}", &tok_resp);
        JSON_Value *tv = json_parse_string(tok_resp.body);
        const char *fresh = tv ? json_object_get_string(json_value_get_object(tv), "token") : NULL;
        if (fresh) {
            snprintf(auth, sizeof(auth), "Bearer %s", fresh);
            int a2 = 0;
            http_get_with_retry(pol.api_base, path, auth, pol.max_retries, &resp, &a2);
            attempts += a2;
        }
        if (tv) json_value_free(tv);
    }

    if (resp.status != 200) {
        fs_append_line("wal", "wal/events.log", "FETCH_FAILED");
        fprintf(stderr, "upstream status=%d attempts=%d\n", resp.status, attempts);
        json_value_free(def_val);
        return 4;
    }

    JSON_Value *root = json_parse_string(resp.body);
    if (!root) {
        fprintf(stderr, "malformed upstream json\n");
        json_value_free(def_val);
        return 5;
    }
    JSON_Array *items = json_object_get_array(json_value_get_object(root), "services");
    size_t count = items ? json_array_get_count(items) : 0;
    int healthy = 0;
    double total_score = 0.0;
    char names[512] = {0};
    for (size_t i = 0; i < count; i++) {
        JSON_Object *svc = json_array_get_object(items, i);
        const char *name = json_object_get_string(svc, "name");
        double score = json_object_get_number(svc, "score");
        int enabled = json_object_get_boolean(svc, "enabled");
        if (enabled == 1 && score >= min_score) {
            healthy++;
            total_score += score;
            if (names[0]) strncat(names, ",", sizeof(names) - strlen(names) - 1);
            if (name) strncat(names, name, sizeof(names) - strlen(names) - 1);
        }
    }

    if (pol.strict_mode && healthy < (int)count) {
        fs_append_line("wal", "wal/events.log", "STRICT_REJECT");
        fprintf(stderr, "strict check failed: %d/%zu healthy\n", healthy, count);
        json_value_free(root);
        json_value_free(def_val);
        return 6;
    }

    char out_json[1024];
    snprintf(out_json, sizeof(out_json),
        "{\"region\":\"%s\",\"healthy\":%d,\"total\":%zu,\"score\":%.1f,\"attempts\":%d,\"services\":\"%s\"}\n",
        region, healthy, count, total_score, attempts, names);
    fs_write_atomic("out", "out/report.json", out_json);
    fs_append_line("wal", "wal/events.log", "REPORT_COMMITTED");
    fs_remove_if_present("locks/deploy.lock");

    HttpResp ack;
    http_request_simple(pol.api_base, "POST", "/v1/audit/commit", auth, out_json, &ack);
    printf("PARSON_SYNC region=%s healthy=%d/%zu ack=%d\n", region, healthy, count, ack.status);

    json_value_free(root);
    json_value_free(def_val);
    return 0;
}
"""

    try:
        all_rows.extend(_run_c_repo_specs(
            "kgabis/parson",
            {"vendor/parson.h": "parson.h", "vendor/parson.c": "parson.c"},
            "w17a-c-parson-deploy-sync",
            parson_main,
            [
                {
                    "pair_id": "w17a-c-parson-pair-retry-vs-auth",
                    "features": ["http-retry", "auth-refresh", "atomic-rename", "lock-unlink"],
                    "a": {
                        "id": "w17a-c-parson-retry-ok-a",
                        "argv": ["eu-west"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "prod", "MAX_RETRIES": "3", "API_TOKEN": "tok-valid"},
                            "fs": {"config/defaults.json": "{\"min_score\":80.0}\n", "locks/deploy.lock": "held\n", "wal/events.log": "BOOT\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/deployments", "query": {"region": "eu-west", "env": "prod"},
                                "headers": {"Authorization": "Bearer tok-valid"},
                                "responses": [
                                    {"status": 503, "headers": {"Retry-After": "0"}, "body": {"error": "overload"}},
                                    {"status": 200, "body": {"services": [{"name": "api", "score": 92.5, "enabled": True}, {"name": "worker", "score": 70.0, "enabled": True}, {"name": "edge", "score": 88.0, "enabled": True}]}},
                                ],
                            },
                            {"method": "POST", "path": "/v1/audit/commit", "status": 202, "body": {"recorded": True}},
                        ],
                    },
                    "b": {
                        "id": "w17a-c-parson-auth-refresh-b",
                        "argv": ["eu-west"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "prod", "MAX_RETRIES": "2", "API_TOKEN": "tok-stale"},
                            "fs": {"config/defaults.json": "{\"min_score\":80.0}\n", "locks/deploy.lock": "held\n", "wal/events.log": "BOOT\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/deployments", "query": {"region": "eu-west", "env": "prod"},
                                "headers": {"Authorization": "Bearer tok-stale"},
                                "status": 401, "body": {"error": "expired"},
                            },
                            {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": {"token": "tok-fresh"}},
                            {
                                "method": "GET", "path": "/v1/deployments", "query": {"region": "eu-west", "env": "prod"},
                                "headers": {"Authorization": "Bearer tok-fresh"},
                                "status": 200, "body": {"services": [{"name": "api", "score": 95.0, "enabled": True}, {"name": "edge", "score": 81.5, "enabled": False}]},
                            },
                            {"method": "POST", "path": "/v1/audit/commit", "status": 201, "body": {"recorded": True}},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-c-parson-pair-strict-gate",
                    "enable_handover": True,
                    "handover_summary": "Parsed defaults.json and received upstream deployments JSON via Parson DOM; evaluate strict_mode gate and finalize WAL/report.",
                    "features": ["strict-gate", "wal-append"],
                    "a": {
                        "id": "w17a-c-parson-strict-pass-c",
                        "argv": ["ap-south"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "staging", "STRICT_MODE": "1", "MAX_RETRIES": "2"},
                            "fs": {"config/defaults.json": "{\"min_score\":75.0}\n", "locks/deploy.lock": "pid=7\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/deployments", "query": {"region": "ap-south", "env": "staging"}, "status": 200, "body": {"services": [{"name": "auth", "score": 90.0, "enabled": True}, {"name": "billing", "score": 82.0, "enabled": True}]}},
                            {"method": "POST", "path": "/v1/audit/commit", "status": 200, "body": {"ok": True}},
                        ],
                    },
                    "b": {
                        "id": "w17a-c-parson-strict-fail-d",
                        "argv": ["ap-south"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "staging", "STRICT_MODE": "1", "MAX_RETRIES": "2"},
                            "fs": {"config/defaults.json": "{\"min_score\":85.0}\n", "locks/deploy.lock": "pid=7\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/deployments", "query": {"region": "ap-south", "env": "staging"}, "status": 200, "body": {"services": [{"name": "auth", "score": 90.0, "enabled": True}, {"name": "billing", "score": 82.0, "enabled": True}]}},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["parson", "json-dom"],
        ))
    except Exception as exc:
        errors.append(f"c/parson: {exc}")

    # 2. cktan/tomlc99 — TOML service manifest overlay + HTTP sync + atomic manifest write
    toml_main = r"""#include "http_client.h"
#include "fs_store.h"
#include "policy.h"
#include "vendor/toml.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    RuntimePolicy pol = load_runtime_policy();
    const char *profile = (argc > 1) ? argv[1] : "default";

    char cfg_buf[4096];
    if (fs_read_all("config/service.toml", cfg_buf, sizeof(cfg_buf)) < 0) {
        fprintf(stderr, "missing config/service.toml\n");
        return 2;
    }
    char errbuf[200];
    toml_table_t *conf = toml_parse(cfg_buf, errbuf, sizeof(errbuf));
    if (!conf) {
        fprintf(stderr, "toml parse error: %s\n", errbuf);
        return 3;
    }
    toml_table_t *svc = toml_table_in(conf, "service");
    toml_datum_t name = svc ? toml_string_in(svc, "name") : (toml_datum_t){0};
    toml_datum_t replicas = svc ? toml_int_in(svc, "replicas") : (toml_datum_t){0};
    toml_datum_t canary = svc ? toml_bool_in(svc, "canary") : (toml_datum_t){0};

    char path[256];
    snprintf(path, sizeof(path), "/v1/toml-overlay?profile=%s&svc=%s", profile, name.ok ? name.u.s : "unknown");
    HttpResp resp;
    int tries = 0;
    http_get_with_retry(pol.api_base, path, NULL, pol.max_retries, &resp, &tries);

    long long final_replicas = replicas.ok ? replicas.u.i : 1;
    int final_canary = canary.ok ? canary.u.b : 0;
    if (resp.status == 200) {
        toml_table_t *ov = toml_parse(resp.body, errbuf, sizeof(errbuf));
        if (ov) {
            toml_datum_t ov_rep = toml_int_in(ov, "replicas");
            toml_datum_t ov_can = toml_bool_in(ov, "canary");
            if (ov_rep.ok) final_replicas = ov_rep.u.i;
            if (ov_can.ok) final_canary = ov_can.u.b;
            toml_free(ov);
        }
    } else if (pol.strict_mode) {
        fs_append_line("wal", "wal/toml.log", "OVERLAY_ERROR");
        fprintf(stderr, "overlay failed status=%d\n", resp.status);
        if (name.ok) free(name.u.s);
        toml_free(conf);
        return 5;
    }

    char out[512];
    snprintf(out, sizeof(out), "service=%s\nprofile=%s\nreplicas=%lld\ncanary=%d\ntries=%d\n",
        name.ok ? name.u.s : "unknown", profile, final_replicas, final_canary, tries);
    fs_write_atomic("out", "out/resolved.cfg", out);
    fs_remove_if_present("locks/toml.lock");
    printf("TOML_RESOLVED svc=%s replicas=%lld canary=%d tries=%d\n",
        name.ok ? name.u.s : "unknown", final_replicas, final_canary, tries);

    if (name.ok) free(name.u.s);
    toml_free(conf);
    return 0;
}
"""

    try:
        all_rows.extend(_run_c_repo_specs(
            "cktan/tomlc99",
            {"vendor/toml.h": "toml.h", "vendor/toml.c": "toml.c"},
            "w17a-c-tomlc99-overlay",
            toml_main,
            [
                {
                    "pair_id": "w17a-c-tomlc99-pair-override",
                    "features": ["toml-parse", "http-retry", "atomic-rename"],
                    "a": {
                        "id": "w17a-c-tomlc99-override-a",
                        "argv": ["blue"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/service.toml": "[service]\nname = \"checkout\"\nreplicas = 2\ncanary = false\n", "locks/toml.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/toml-overlay", "query": {"profile": "blue", "svc": "checkout"},
                                "responses": [
                                    {"status": 429, "headers": {"Retry-After": "0"}, "body": "rate-limited"},
                                    {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "replicas = 6\ncanary = true\n"},
                                ],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-c-tomlc99-fallback-b",
                        "argv": ["blue"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"},
                            "fs": {"config/service.toml": "[service]\nname = \"checkout\"\nreplicas = 2\ncanary = false\n", "locks/toml.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/toml-overlay", "query": {"profile": "blue", "svc": "checkout"}, "status": 404, "body": "none"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-c-tomlc99-pair-strict",
                    "enable_handover": True,
                    "handover_summary": "Parsed local service.toml via tomlc99 and evaluated HTTP overlay response under strict vs non-strict policy.",
                    "features": ["strict-gate"],
                    "a": {
                        "id": "w17a-c-tomlc99-strict-ok-c",
                        "argv": ["green"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "STRICT_MODE": "1"},
                            "fs": {"config/service.toml": "[service]\nname = \"search\"\nreplicas = 3\ncanary = true\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/toml-overlay", "query": {"profile": "green", "svc": "search"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "replicas = 5\n"},
                        ],
                    },
                    "b": {
                        "id": "w17a-c-tomlc99-strict-fail-d",
                        "argv": ["green"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "STRICT_MODE": "1"},
                            "fs": {"config/service.toml": "[service]\nname = \"search\"\nreplicas = 3\ncanary = true\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/toml-overlay", "query": {"profile": "green", "svc": "search"}, "status": 500, "body": "err"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["tomlc99", "toml"],
        ))
    except Exception as exc:
        errors.append(f"c/tomlc99: {exc}")

    # 3. cesanta/mjson — JSON-path extraction + webhook emitter + WAL compaction
    mjson_main = r"""#include "http_client.h"
#include "fs_store.h"
#include "policy.h"
#include "vendor/mjson.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    RuntimePolicy pol = load_runtime_policy();
    const char *tenant = (argc > 1) ? argv[1] : "acme";

    char local_cfg[2048];
    if (fs_read_all("config/quota.json", local_cfg, sizeof(local_cfg)) < 0) return 2;
    double cap = 0.0;
    mjson_get_number(local_cfg, (int)strlen(local_cfg), "$.max_budget", &cap);

    char path[256];
    snprintf(path, sizeof(path), "/v1/usage?tenant=%s", tenant);
    HttpResp resp;
    int tries = 0;
    http_get_with_retry(pol.api_base, path, NULL, pol.max_retries, &resp, &tries);
    if (resp.status != 200) {
        fprintf(stderr, "usage fetch failed %d\n", resp.status);
        return 4;
    }

    double spent = 0.0;
    int frozen = 0;
    char plan[64] = "free";
    mjson_get_number(resp.body, (int)strlen(resp.body), "$.usage.spent", &spent);
    mjson_get_bool(resp.body, (int)strlen(resp.body), "$.usage.frozen", &frozen);
    mjson_get_string(resp.body, (int)strlen(resp.body), "$.plan", plan, sizeof(plan));

    const char *decision = (frozen || spent > cap) ? "THROTTLE" : "ALLOW";
    char payload[512];
    mjson_snprintf(payload, sizeof(payload), "{%Q:%Q,%Q:%Q,%Q:%.2f,%Q:%.2f}",
        "tenant", tenant, "decision", decision, "spent", spent, "cap", cap);

    HttpResp hook;
    http_request_simple(pol.api_base, "POST", "/v1/policy/decision", NULL, payload, &hook);
    fs_write_atomic("out", "out/decision.json", payload);
    fs_append_line("wal", "wal/quota.log", decision);
    printf("MJSON_DECISION tenant=%s plan=%s decision=%s hook=%d\n", tenant, plan, decision, hook.status);
    return (strcmp(decision, "THROTTLE") == 0 && pol.strict_mode) ? 10 : 0;
}
"""

    try:
        all_rows.extend(_run_c_repo_specs(
            "cesanta/mjson",
            {"vendor/mjson.h": "src/mjson.h", "vendor/mjson.c": "src/mjson.c"},
            "w17a-c-mjson-quota-gate",
            mjson_main,
            [
                {
                    "pair_id": "w17a-c-mjson-pair-budget",
                    "features": ["json-path", "http-post", "wal-append"],
                    "a": {
                        "id": "w17a-c-mjson-allow-a",
                        "argv": ["omega"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"},
                            "fs": {"config/quota.json": "{\"max_budget\":500.0}\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/usage", "query": {"tenant": "omega"}, "status": 200, "body": {"plan": "pro", "usage": {"spent": 320.5, "frozen": False}}},
                            {"method": "POST", "path": "/v1/policy/decision", "status": 200, "body": {"ok": True}},
                        ],
                    },
                    "b": {
                        "id": "w17a-c-mjson-throttle-b",
                        "argv": ["omega"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2", "STRICT_MODE": "1"},
                            "fs": {"config/quota.json": "{\"max_budget\":250.0}\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/usage", "query": {"tenant": "omega"}, "status": 200, "body": {"plan": "pro", "usage": {"spent": 320.5, "frozen": False}}},
                            {"method": "POST", "path": "/v1/policy/decision", "status": 200, "body": {"ok": True}},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-c-mjson-pair-frozen",
                    "features": ["http-retry", "boolean-flag"],
                    "a": {
                        "id": "w17a-c-mjson-frozen-c",
                        "argv": ["beta"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/quota.json": "{\"max_budget\":1000.0}\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/usage", "query": {"tenant": "beta"},
                                "responses": [
                                    {"status": 503, "body": "retry"},
                                    {"status": 200, "body": {"plan": "enterprise", "usage": {"spent": 40.0, "frozen": True}}},
                                ],
                            },
                            {"method": "POST", "path": "/v1/policy/decision", "status": 202, "body": {"ok": True}},
                        ],
                    },
                    "b": {
                        "id": "w17a-c-mjson-active-d",
                        "argv": ["beta"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/quota.json": "{\"max_budget\":1000.0}\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/usage", "query": {"tenant": "beta"}, "status": 200, "body": {"plan": "enterprise", "usage": {"spent": 40.0, "frozen": False}}},
                            {"method": "POST", "path": "/v1/policy/decision", "status": 202, "body": {"ok": True}},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["mjson"],
        ))
    except Exception as exc:
        errors.append(f"c/mjson: {exc}")

    # 4. rxi/ini — INI config + HTTP feature flags + lockfile cleanup
    ini_main = r"""#include "http_client.h"
#include "fs_store.h"
#include "policy.h"
#include "vendor/ini.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    RuntimePolicy pol = load_runtime_policy();
    const char *section = (argc > 1) ? argv[1] : "worker";
    ini_t *cfg = ini_load("config/app.ini");
    if (!cfg) {
        fprintf(stderr, "failed to load config/app.ini\n");
        return 2;
    }
    const char *queue = ini_get(cfg, section, "queue");
    int concurrency = 1;
    ini_sget(cfg, section, "concurrency", "%d", &concurrency);
    if (!queue) queue = "default";

    char path[256];
    snprintf(path, sizeof(path), "/v1/flags?queue=%s&env=%s", queue, pol.app_env);
    HttpResp resp;
    int tries = 0;
    http_get_with_retry(pol.api_base, path, NULL, pol.max_retries, &resp, &tries);

    int multiplier = 1;
    if (resp.status == 200 && strstr(resp.body, "boost=2")) multiplier = 2;
    else if (resp.status == 200 && strstr(resp.body, "drain=1")) multiplier = 0;

    int effective = concurrency * multiplier;
    char out[256];
    snprintf(out, sizeof(out), "section=%s\nqueue=%s\neffective=%d\nstatus=%d\n", section, queue, effective, resp.status);
    fs_write_atomic("out", "out/worker.state", out);
    if (effective == 0) {
        fs_append_line("wal", "wal/drain.log", queue);
    } else {
        fs_remove_if_present("locks/drain.lock");
    }
    printf("INI_WORKER queue=%s effective=%d tries=%d\n", queue, effective, tries);
    ini_free(cfg);
    return 0;
}
"""

    try:
        all_rows.extend(_run_c_repo_specs(
            "rxi/ini",
            {"vendor/ini.h": "src/ini.h", "vendor/ini.c": "src/ini.c"},
            "w17a-c-rxi-ini-worker",
            ini_main,
            [
                {
                    "pair_id": "w17a-c-ini-pair-boost-drain",
                    "features": ["ini-parse", "http-get", "lock-unlink"],
                    "a": {
                        "id": "w17a-c-ini-boost-a",
                        "argv": ["ingest"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "prod"},
                            "fs": {"config/app.ini": "[ingest]\nqueue = events\nconcurrency = 4\n", "locks/drain.lock": "active\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/flags", "query": {"queue": "events", "env": "prod"}, "status": 200, "body": "boost=2"},
                        ],
                    },
                    "b": {
                        "id": "w17a-c-ini-drain-b",
                        "argv": ["ingest"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "prod"},
                            "fs": {"config/app.ini": "[ingest]\nqueue = events\nconcurrency = 4\n", "locks/drain.lock": "active\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/flags", "query": {"queue": "events", "env": "prod"}, "status": 200, "body": "drain=1"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-c-ini-pair-sections",
                    "features": ["cli-argv", "http-retry"],
                    "a": {
                        "id": "w17a-c-ini-sec-worker-c",
                        "argv": ["worker"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "dev", "MAX_RETRIES": "3"},
                            "fs": {"config/app.ini": "[worker]\nqueue = jobs\nconcurrency = 3\n[billing]\nqueue = invoices\nconcurrency = 5\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/flags", "query": {"queue": "jobs", "env": "dev"},
                                "responses": [{"status": 503, "body": "busy"}, {"status": 200, "body": "normal=1"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-c-ini-sec-billing-d",
                        "argv": ["billing"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "dev", "MAX_RETRIES": "3"},
                            "fs": {"config/app.ini": "[worker]\nqueue = jobs\nconcurrency = 3\n[billing]\nqueue = invoices\nconcurrency = 5\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/flags", "query": {"queue": "invoices", "env": "dev"}, "status": 200, "body": "boost=2"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["rxi-ini"],
        ))
    except Exception as exc:
        errors.append(f"c/rxi-ini: {exc}")

    # 5. tidwall/btree.c — Sorted ledger compaction from sandbox WAL + HTTP deltas
    btree_main = r"""#include "http_client.h"
#include "fs_store.h"
#include "policy.h"
#include "vendor/btree.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char key[32];
    int val;
} Entry;

static int entry_compare(const void *a, const void *b, void *udata) {
    (void)udata;
    const Entry *ea = (const Entry *)a;
    const Entry *eb = (const Entry *)b;
    return strcmp(ea->key, eb->key);
}

static void apply_lines(struct btree *tr, const char *text) {
    char buf[4096];
    strncpy(buf, text, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    char *save = NULL;
    for (char *line = strtok_r(buf, "\r\n", &save); line; line = strtok_r(NULL, "\r\n", &save)) {
        if (!line[0] || line[0] == '#') continue;
        char op[16] = {0}, k[32] = {0};
        int v = 0;
        if (sscanf(line, "%15s %31s %d", op, k, &v) >= 2) {
            Entry probe;
            memset(&probe, 0, sizeof(probe));
            strncpy(probe.key, k, sizeof(probe.key) - 1);
            if (strcmp(op, "DEL") == 0) {
                btree_delete(tr, &probe);
            } else if (strcmp(op, "SET") == 0) {
                probe.val = v;
                btree_set(tr, &probe);
            } else if (strcmp(op, "ADD") == 0) {
                const Entry *cur = (const Entry *)btree_get(tr, &probe);
                probe.val = (cur ? cur->val : 0) + v;
                btree_set(tr, &probe);
            }
        }
    }
}

typedef struct {
    char out[4096];
    size_t pos;
    int sum;
} DumpCtx;

static bool dump_iter(const void *item, void *udata) {
    const Entry *e = (const Entry *)item;
    DumpCtx *ctx = (DumpCtx *)udata;
    ctx->pos += (size_t)snprintf(ctx->out + ctx->pos, sizeof(ctx->out) - ctx->pos, "%s=%d\n", e->key, e->val);
    ctx->sum += e->val;
    return true;
}

int main(int argc, char **argv) {
    RuntimePolicy pol = load_runtime_policy();
    const char *shard = (argc > 1) ? argv[1] : "s0";

    struct btree *tr = btree_new(sizeof(Entry), 0, entry_compare, NULL);
    char wal[4096] = {0};
    if (fs_read_all("wal/ledger.ops", wal, sizeof(wal)) > 0) {
        apply_lines(tr, wal);
    }

    char path[128];
    snprintf(path, sizeof(path), "/v1/deltas?shard=%s", shard);
    HttpResp resp;
    int tries = 0;
    http_get_with_retry(pol.api_base, path, NULL, pol.max_retries, &resp, &tries);
    if (resp.status == 200) {
        apply_lines(tr, resp.body);
    }

    DumpCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    btree_ascend(tr, NULL, dump_iter, &ctx);

    fs_write_atomic("out", "out/snapshot.kv", ctx.out);
    fs_remove_if_present("locks/compact.lock");
    printf("BTREE_COMPACT shard=%s keys=%zu sum=%d\n", shard, btree_count(tr), ctx.sum);
    btree_free(tr);
    return 0;
}
"""

    try:
        all_rows.extend(_run_c_repo_specs(
            "tidwall/btree.c",
            {"vendor/btree.h": "btree.h", "vendor/btree.c": "btree.c"},
            "w17a-c-btree-ledger-compact",
            btree_main,
            [
                {
                    "pair_id": "w17a-c-btree-pair-delta-del",
                    "features": ["btree", "wal-compaction", "http-get"],
                    "a": {
                        "id": "w17a-c-btree-add-a",
                        "argv": ["s1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"wal/ledger.ops": "SET acctA 100\nSET acctB 250\nADD acctA 25\n", "locks/compact.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/deltas", "query": {"shard": "s1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "ADD acctB 50\nSET acctC 75\n"},
                        ],
                    },
                    "b": {
                        "id": "w17a-c-btree-del-b",
                        "argv": ["s1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"wal/ledger.ops": "SET acctA 100\nSET acctB 250\nADD acctA 25\n", "locks/compact.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/deltas", "query": {"shard": "s1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "DEL acctB\nSET acctC 75\n"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-c-btree-pair-retry-empty",
                    "features": ["http-retry"],
                    "a": {
                        "id": "w17a-c-btree-retry-c",
                        "argv": ["s2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"wal/ledger.ops": "SET x 10\nSET y 20\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/deltas", "query": {"shard": "s2"},
                                "responses": [
                                    {"status": 503, "body": "wait"},
                                    {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "ADD x 90\n"},
                                ],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-c-btree-offline-d",
                        "argv": ["s2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "1"},
                            "fs": {"wal/ledger.ops": "SET x 10\nSET y 20\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/deltas", "query": {"shard": "s2"}, "status": 503, "body": "wait"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["tidwall-btree"],
        ))
    except Exception as exc:
        errors.append(f"c/btree: {exc}")

    # 6. benhoyt/ht — Word/event frequency aggregator with HTTP stopword filter & sorted report
    ht_main = r"""#include "http_client.h"
#include "fs_store.h"
#include "policy.h"
#include "vendor/ht.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *key;
    int count;
} Pair;

static int cmp_pair(const void *a, const void *b) {
    const Pair *pa = (const Pair *)a;
    const Pair *pb = (const Pair *)b;
    if (pb->count != pa->count) return pb->count - pa->count;
    return strcmp(pa->key, pb->key);
}

int main(int argc, char **argv) {
    RuntimePolicy pol = load_runtime_policy();
    const char *stream = (argc > 1) ? argv[1] : "access";

    char raw[4096] = {0};
    if (fs_read_all("data/events.txt", raw, sizeof(raw)) < 0) return 2;

    char path[128];
    snprintf(path, sizeof(path), "/v1/ignore?stream=%s", stream);
    HttpResp resp;
    int tries = 0;
    http_get_with_retry(pol.api_base, path, NULL, pol.max_retries, &resp, &tries);

    ht *ignore = ht_create();
    if (resp.status == 200) {
        char ibuf[1024];
        strncpy(ibuf, resp.body, sizeof(ibuf) - 1);
        ibuf[sizeof(ibuf) - 1] = '\0';
        char *sv = NULL;
        for (char *tok = strtok_r(ibuf, ", \r\n", &sv); tok; tok = strtok_r(NULL, ", \r\n", &sv)) {
            ht_set(ignore, tok, (void *)1);
        }
    }

    ht *counts = ht_create();
    char *sv2 = NULL;
    for (char *tok = strtok_r(raw, " \t\r\n", &sv2); tok; tok = strtok_r(NULL, " \t\r\n", &sv2)) {
        if (ht_get(ignore, tok) != NULL) continue;
        int *p = (int *)ht_get(counts, tok);
        if (p) {
            (*p)++;
        } else {
            int *np = (int *)malloc(sizeof(int));
            *np = 1;
            ht_set(counts, tok, np);
        }
    }

    Pair pairs[128];
    size_t n = 0;
    hti it = ht_iterator(counts);
    while (ht_next(&it) && n < 128) {
        pairs[n].key = it.key;
        pairs[n].count = *(int *)it.value;
        n++;
    }
    qsort(pairs, n, sizeof(Pair), cmp_pair);

    char out[2048] = {0};
    size_t pos = 0;
    for (size_t i = 0; i < n; i++) {
        pos += (size_t)snprintf(out + pos, sizeof(out) - pos, "%s:%d\n", pairs[i].key, pairs[i].count);
    }
    fs_write_atomic("out", "out/freq.txt", out);
    printf("HT_FREQ stream=%s unique=%zu top=%s:%d\n",
        stream, n, n > 0 ? pairs[0].key : "none", n > 0 ? pairs[0].count : 0);

    hti it2 = ht_iterator(counts);
    while (ht_next(&it2)) free(it2.value);
    ht_destroy(counts);
    ht_destroy(ignore);
    return 0;
}
"""

    try:
        all_rows.extend(_run_c_repo_specs(
            "benhoyt/ht",
            {"vendor/ht.h": "ht.h", "vendor/ht.c": "ht.c"},
            "w17a-c-benhoyt-ht-freq",
            ht_main,
            [
                {
                    "pair_id": "w17a-c-ht-pair-filter",
                    "features": ["hash-table", "http-filter"],
                    "a": {
                        "id": "w17a-c-ht-filter-noise-a",
                        "argv": ["edge"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/events.txt": "health err timeout err health err ok ok\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/ignore", "query": {"stream": "edge"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "health,ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-c-ht-filter-err-b",
                        "argv": ["edge"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/events.txt": "health err timeout err health err ok ok\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/ignore", "query": {"stream": "edge"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "err"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-c-ht-pair-stream",
                    "features": ["cli-argv"],
                    "a": {
                        "id": "w17a-c-ht-stream-a-c",
                        "argv": ["auth"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/events.txt": "login login deny deny deny refresh\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/ignore", "query": {"stream": "auth"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "refresh"},
                        ],
                    },
                    "b": {
                        "id": "w17a-c-ht-stream-b-d",
                        "argv": ["auth"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/events.txt": "login login deny deny deny refresh\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/ignore", "query": {"stream": "auth"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "deny"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["benhoyt-ht"],
        ))
    except Exception as exc:
        errors.append(f"c/ht: {exc}")

    if errors:
        print(f"[wave17a-c] warnings/errors: {errors}", file=sys.stderr)
    return all_rows


# ---------------------------------------------------------------------------
# RealPolyglotBench v2 Part 1 (`c-messy-io`, 3 DISJOINT real OSS repos -> 10 tasks)
# ---------------------------------------------------------------------------

def build_bench_v2_c_tasks() -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. cesanta/frozen — JSON scanf/printf ingestion & reconciliation (4 tasks, 2 pairs)
    frozen_main = r"""#include "http_client.h"
#include "fs_store.h"
#include "policy.h"
#include "vendor/frozen.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    RuntimePolicy pol = load_runtime_policy();
    const char *acct = (argc > 1) ? argv[1] : "acct-1";

    char local[2048] = {0};
    if (fs_read_all("config/account.json", local, sizeof(local)) < 0) return 2;
    int local_bal = 0;
    char *tier = NULL;
    json_scanf(local, (int)strlen(local), "{balance: %d, tier: %Q}", &local_bal, &tier);

    char path[128];
    snprintf(path, sizeof(path), "/v1/reconcile?acct=%s", acct);
    HttpResp resp;
    int tries = 0;
    http_get_with_retry(pol.api_base, path, NULL, pol.max_retries, &resp, &tries);
    if (resp.status != 200) {
        free(tier);
        fprintf(stderr, "reconcile status=%d\n", resp.status);
        return 4;
    }

    int remote_delta = 0;
    int locked = 0;
    json_scanf(resp.body, (int)strlen(resp.body), "{delta: %d, locked: %B}", &remote_delta, &locked);

    int final_bal = locked ? local_bal : (local_bal + remote_delta);
    char out_buf[512];
    struct json_out jout = JSON_OUT_BUF(out_buf, sizeof(out_buf));
    json_printf(&jout, "{acct: %Q, tier: %Q, balance: %d, locked: %B, tries: %d}\n",
        acct, tier ? tier : "std", final_bal, locked, tries);

    fs_write_atomic("out", "out/reconciled.json", out_buf);
    if (!locked) {
        fs_remove_if_present("locks/reconcile.lock");
    } else {
        fs_append_line("wal", "wal/holds.log", acct);
    }
    HttpResp ack;
    http_request_simple(pol.api_base, "POST", "/v1/reconcile/ack", NULL, out_buf, &ack);
    printf("FROZEN_RECON acct=%s bal=%d locked=%d ack=%d\n", acct, final_bal, locked, ack.status);
    free(tier);
    return 0;
}
"""

    try:
        all_rows.extend(_run_c_repo_specs(
            "cesanta/frozen",
            {"vendor/frozen.h": "frozen.h", "vendor/frozen.c": "frozen.c"},
            "rpbv2-c-frozen-reconcile",
            frozen_main,
            [
                {
                    "pair_id": "rpbv2-c-frozen-pair-lock",
                    "features": ["frozen-json", "http-retry", "http-post", "lock-unlink"],
                    "a": {
                        "id": "rpbv2-c-frozen-apply-a",
                        "argv": ["acct-42"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/account.json": "{\"balance\":400,\"tier\":\"gold\"}\n", "locks/reconcile.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/reconcile", "query": {"acct": "acct-42"},
                                "responses": [
                                    {"status": 503, "body": "busy"},
                                    {"status": 200, "body": {"delta": 125, "locked": False}},
                                ],
                            },
                            {"method": "POST", "path": "/v1/reconcile/ack", "status": 200, "body": {"ok": True}},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-c-frozen-locked-b",
                        "argv": ["acct-42"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/account.json": "{\"balance\":400,\"tier\":\"gold\"}\n", "locks/reconcile.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/reconcile", "query": {"acct": "acct-42"}, "status": 200, "body": {"delta": 125, "locked": True}},
                            {"method": "POST", "path": "/v1/reconcile/ack", "status": 200, "body": {"ok": True}},
                        ],
                    },
                },
                {
                    "pair_id": "rpbv2-c-frozen-pair-debit",
                    "enable_handover": True,
                    "handover_summary": "Parsed account.json via cesanta/frozen json_scanf and received reconcile delta; emit reconciled.json and ack.",
                    "features": ["frozen-json", "negative-delta"],
                    "a": {
                        "id": "rpbv2-c-frozen-credit-c",
                        "argv": ["acct-9"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/account.json": "{\"balance\":150,\"tier\":\"silver\"}\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/reconcile", "query": {"acct": "acct-9"}, "status": 200, "body": {"delta": 60, "locked": False}},
                            {"method": "POST", "path": "/v1/reconcile/ack", "status": 201, "body": {"ok": True}},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-c-frozen-debit-d",
                        "argv": ["acct-9"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/account.json": "{\"balance\":150,\"tier\":\"silver\"}\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/reconcile", "query": {"acct": "acct-9"}, "status": 200, "body": {"delta": -45, "locked": False}},
                            {"method": "POST", "path": "/v1/reconcile/ack", "status": 201, "body": {"ok": True}},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            track="c-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["cesanta-frozen"],
        ))
    except Exception as exc:
        errors.append(f"bench-c/frozen: {exc}")

    # 2. zserge/partcl — Embedded Tcl script engine evaluating sandbox + HTTP rule scripts (4 tasks, 2 pairs)
    partcl_main = r"""#include "http_client.h"
#include "fs_store.h"
#include "policy.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define main partcl_demo_main
#include "vendor/tcl_impl.h"
#undef main

int main(int argc, char **argv) {
    RuntimePolicy pol = load_runtime_policy();
    const char *rule_id = (argc > 1) ? argv[1] : "r1";

    char prelude[2048] = {0};
    if (fs_read_all("config/prelude.tcl", prelude, sizeof(prelude)) < 0) return 2;

    char path[128];
    snprintf(path, sizeof(path), "/v1/rules?id=%s", rule_id);
    HttpResp resp;
    int tries = 0;
    http_get_with_retry(pol.api_base, path, NULL, pol.max_retries, &resp, &tries);
    if (resp.status != 200) {
        fprintf(stderr, "rule fetch failed %d\n", resp.status);
        return 4;
    }

    struct tcl tcl;
    tcl_init(&tcl);
    tcl_eval(&tcl, prelude, strlen(prelude) + 1);
    int rc = tcl_eval(&tcl, resp.body, strlen(resp.body) + 1);
    const char *res = tcl_string(tcl.result);

    char out[512];
    snprintf(out, sizeof(out), "rule=%s\nrc=%d\nresult=%s\n", rule_id, rc, res ? res : "");
    fs_write_atomic("out", "out/eval.txt", out);
    fs_remove_if_present("locks/rule.lock");
    printf("PARTCL_EVAL rule=%s rc=%d result=%s\n", rule_id, rc, res ? res : "");
    tcl_destroy(&tcl);
    return rc == FNORMAL ? 0 : 7;
}
"""

    try:
        all_rows.extend(_run_c_repo_specs(
            "zserge/partcl",
            {"vendor/tcl_impl.h": "tcl.c"},
            "rpbv2-c-partcl-rules",
            partcl_main,
            [
                {
                    "pair_id": "rpbv2-c-partcl-pair-math",
                    "features": ["partcl", "embedded-interpreter", "http-get"],
                    "a": {
                        "id": "rpbv2-c-partcl-discount-a",
                        "argv": ["pricing"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/prelude.tcl": "set base 120\nset tax 15\n", "locks/rule.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/rules", "query": {"id": "pricing"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "set total [+ $base $tax]; - $total 20"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-c-partcl-surcharge-b",
                        "argv": ["pricing"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/prelude.tcl": "set base 120\nset tax 15\n", "locks/rule.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/rules", "query": {"id": "pricing"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "set total [+ $base $tax]; + $total 35"},
                        ],
                    },
                },
                {
                    "pair_id": "rpbv2-c-partcl-pair-proc",
                    "features": ["partcl", "http-retry"],
                    "a": {
                        "id": "rpbv2-c-partcl-loop-a-c",
                        "argv": ["quota"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/prelude.tcl": "proc double {x} { * $x 2 }\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/rules", "query": {"id": "quota"},
                                "responses": [
                                    {"status": 503, "body": "wait"},
                                    {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "double [+ 14 6]"},
                                ],
                            }
                        ],
                    },
                    "b": {
                        "id": "rpbv2-c-partcl-loop-b-d",
                        "argv": ["quota"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/prelude.tcl": "proc double {x} { * $x 3 }\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/rules", "query": {"id": "quota"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "double [+ 14 6]"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            track="c-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["zserge-partcl"],
        ))
    except Exception as exc:
        errors.append(f"bench-c/partcl: {exc}")

    # 3. tidwall/json.c — Zero-copy JSON path navigator & webhook sync (2 tasks, 1 pair)
    tidjson_main = r"""#include "http_client.h"
#include "fs_store.h"
#include "policy.h"
#include "vendor/json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    RuntimePolicy pol = load_runtime_policy();
    const char *cluster = (argc > 1) ? argv[1] : "c1";

    char cfg[1024] = {0};
    if (fs_read_all("config/cluster.json", cfg, sizeof(cfg)) < 0) return 2;
    struct json max_lat_j = json_get(cfg, "max_latency_ms");
    int64_t max_lat = json_int(max_lat_j);

    char path[128];
    snprintf(path, sizeof(path), "/v1/telemetry?cluster=%s", cluster);
    HttpResp resp;
    int tries = 0;
    http_get_with_retry(pol.api_base, path, NULL, pol.max_retries, &resp, &tries);
    if (resp.status != 200 || !json_valid(resp.body)) {
        fprintf(stderr, "invalid telemetry status=%d\n", resp.status);
        return 4;
    }

    int64_t p99 = json_int(json_get(resp.body, "metrics.p99_ms"));
    char leader[64] = {0};
    json_string_copy(json_get(resp.body, "leader"), leader, sizeof(leader));
    const char *state = (p99 > max_lat) ? "DEGRADED" : "HEALTHY";

    char out[256];
    snprintf(out, sizeof(out), "cluster=%s\nleader=%s\np99=%lld\nstate=%s\n",
        cluster, leader, (long long)p99, state);
    fs_write_atomic("out", "out/health.txt", out);
    fs_append_line("wal", "wal/health.log", state);
    printf("TIDJSON_HEALTH cluster=%s leader=%s state=%s p99=%lld\n", cluster, leader, state, (long long)p99);
    return (strcmp(state, "DEGRADED") == 0 && pol.strict_mode) ? 9 : 0;
}
"""

    try:
        all_rows.extend(_run_c_repo_specs(
            "tidwall/json.c",
            {"vendor/json.h": "json.h", "vendor/json.c": "json.c"},
            "rpbv2-c-tidjson-telemetry",
            tidjson_main,
            [
                {
                    "pair_id": "rpbv2-c-tidjson-pair-sla",
                    "features": ["tidwall-json", "wal-append", "strict-gate"],
                    "a": {
                        "id": "rpbv2-c-tidjson-healthy-a",
                        "argv": ["west-1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "STRICT_MODE": "1"},
                            "fs": {"config/cluster.json": "{\"max_latency_ms\":120}\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/telemetry", "query": {"cluster": "west-1"}, "status": 200, "body": {"leader": "node-a", "metrics": {"p99_ms": 84}}},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-c-tidjson-degraded-b",
                        "argv": ["west-1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "STRICT_MODE": "1"},
                            "fs": {"config/cluster.json": "{\"max_latency_ms\":120}\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/telemetry", "query": {"cluster": "west-1"}, "status": 200, "body": {"leader": "node-b", "metrics": {"p99_ms": 215}}},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            track="c-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["tidwall-json"],
        ))
    except Exception as exc:
        errors.append(f"bench-c/tidwall-json: {exc}")

    if errors:
        print(f"[bench-v2-c] warnings/errors: {errors}", file=sys.stderr)
    return all_rows
