"""Mode 1 (`spec_to_live_bridge`): Direct Spec / Executable Pseudocode -> Live Bridge Execution.

16 train + 4 strictly disjoint dev = 20 rows (10 counterfactual pairs across 6 brand-new
permissive OSS repositories):
  Train (4 repos, 16 rows = 8 pairs):
    1. benhoyt/inih          (BSD-3-Clause, C)   - INI config loader + env + HTTP sync + FS manifest
    2. tidwall/match.c       (MIT, C)            - wildcard/glob file filter + env + HTTP webhook + FS report
    3. ko1nksm/getoptions    (CC0-1.0, Bash)     - POSIX CLI option parser + env + HTTP + FS workflow
    4. patrickmn/go-cache    (MIT, Go + SQLite)  - TTL cache reconciled against live SQLite + FS snapshots
  Dev (2 wholly held-out repos, 4 rows = 2 pairs):
    5. rxi/ini               (MIT, C)            - section-lookup INI CLI + env + HTTP + FS report
    6. tidwall/match         (MIT, Go + SQLite)  - wildcard policy router backed by live SQLite + FS audit

Student sees ONLY the clean man-page / RFC / concise executable pseudocode specification
(ZERO source code, ZERO `code.load` tools declared). Graded 100% semantically via live `Bridge`
against the real upstream OSS binary/program's native OS/FS/Env/HTTP/SQLite execution capture!
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

from tinker_js.spec_to_exec import (
    SPEC_TO_EXEC_SYSTEM_PROMPT,
    build_spec_to_exec_prompt_messages,
    spec_hash,
)
from tinker_multilang.effects_v2 import SqliteDbHost
from tinker_multilang.execution import (
    _tool_declaration,
    export_multilang_example,
    prepare_multilang_task,
)
from tinker_multilang.reactive import ReactiveHost
from tinker_multimodal.free_pseudo_spec_env import (
    audit_pair_spec_invariance,
    audit_spec_bridge_row,
)
from wave55_common import (
    build_authentic_multilang_mechanistic_trace,
    normalize_http_fixtures,
)
from wave55_track_bash import BASH_HTTP_HELPER
from wave55_track_c import W55_HTTP_C, W55_HTTP_H

from .common import (
    ensure_oss_repo,
    json_compact,
    sha256_text,
)

MODE_NAME = "spec_to_live_bridge"
WAVE_NAME = "frontier-s2-executable-pseudocode"
EMPTY_REACTIVE_FINAL = {"browser": {}, "stdout": "", "stderr": ""}

REACTIVE_SPEC_SYSTEM_PROMPT = (
    "Execute the task described in the Specification / Executable Pseudocode directly against the live host tools.\n"
    "- You are NOT given source code; rely strictly on the specification, initial world state, and declared host tools.\n"
    "- Invoke all required external side-effect tools (SQLite `db.exec`/`db.query`, filesystem `fs.readText`/`fs.writeText`) "
    "in valid causal order using only declared tools.\n"
    "- When execution finishes, end with exactly one JSON completion object: "
    '{"type":"complete","kind":"return","value":<semantic return value>}.'
)


def _strip_code_browse_from_exported_c_bash(
    exported: Mapping[str, Any],
    *,
    spec_body: str,
    pseudocode_plan: str,
    oss_meta: Mapping[str, Any],
    oss_files: Sequence[str],
    mech_trace: str,
    pair_id: str,
    pair_role: str,
    split: str,
    features: Sequence[str],
) -> dict[str, Any]:
    """Convert a real-OSS captured C/Bash Bridge export into a zero-source `spec_to_live_bridge` row."""
    canonical_task = copy.deepcopy(exported["task"])
    orig_msgs = list(exported["messages"])

    # Extract declared non-code-browse tools from exported messages
    orig_tools: list[dict[str, Any]] = []
    for m in orig_msgs:
        if m.get("role") == "tool_declare":
            raw = m.get("content")
            orig_tools = json.loads(raw) if isinstance(raw, str) else list(raw or [])
            break

    prompt_prefix = build_spec_to_exec_prompt_messages(spec_body, canonical_task, orig_tools)

    # Walk exported conversation after initial user turn, dropping all code.load/search/list turns
    start_idx = next((i + 1 for i, m in enumerate(orig_msgs) if m.get("role") == "user"), 0)
    tail: list[dict[str, Any]] = []
    skipped_ids: set[str] = set()
    asst_idx = 0
    for msg in orig_msgs[start_idx:]:
        role = msg.get("role")
        if role == "tool":
            tc_id = msg.get("tool_call_id")
            if (tc_id and tc_id in skipped_ids) or str(msg.get("name") or "").startswith("code."):
                continue
            tail.append(copy.deepcopy(msg))
            continue
        if role != "assistant":
            continue
        tcs = msg.get("tool_calls") or []
        tc_names = [str((tc.get("function") or {}).get("name") or "") for tc in tcs]
        if tcs and all(n.startswith("code.") or n == "context.handover" for n in tc_names):
            for tc in tcs:
                if tc.get("id"):
                    skipped_ids.add(str(tc["id"]))
            continue
        if tcs:
            thought = (
                f"### Pseudocode Plan\n{pseudocode_plan}\n\n### Execution\nInvoke {', '.join(tc_names)} per specification."
                if asst_idx == 0
                else f"### Execution\nInvoke {', '.join(tc_names)} based on prior host observation."
            )
            tail.append({
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": thought}],
                "tool_calls": copy.deepcopy(tcs),
            })
            asst_idx += 1
        else:
            # Final CLI completion message
            content = msg.get("content")
            if isinstance(content, list):
                vis = "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text").strip()
            else:
                vis = str(content or "").strip()
            thought = (
                f"### Pseudocode Plan\n{pseudocode_plan}\n\n### Execution\nEmit final verified CLI outcome."
                if asst_idx == 0
                else "### Execution\nAll side effects completed; emit exact final CLI JSON outcome."
            )
            tail.append({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thought},
                    {"type": "text", "text": vis},
                ],
            })
            asst_idx += 1

    messages = prompt_prefix + tail
    sp_hash = spec_hash(spec_body)
    lang = str(canonical_task["language"])
    repo = str(oss_meta["oss_repo"])
    feat_list = sorted(set([
        lang,
        "real-oss",
        "real-io",
        "bridge-rl",
        "spec-to-exec",
        "spec-to-live-bridge",
        "stateful-world",
        "opsd-mechanistic-trace",
        *features,
    ]))

    meta = dict(exported.get("metadata") or {})
    meta.update({
        "oss_repo": repo,
        "oss_url": oss_meta["repo"],
        "oss_commit": oss_meta["revision"],
        "oss_license": oss_meta["license"],
        "oss_files": list(oss_files),
        "realOss": True,
        "realIo": True,
        "taskMode": "spec_to_exec",
        "specToExec": True,
        "specHash": sp_hash,
        "specSource": "curated_real_oss_spec",
        "frontier_s2_mode": MODE_NAME,
        "pairId": pair_id,
        "pair_id": pair_id,
        "pairRole": pair_role,
        "split": split,
        "wave": WAVE_NAME,
        "track": MODE_NAME,
        "features": feat_list,
    })
    tmeta = dict(canonical_task.get("metadata") or {})
    for k in (
        "oss_repo", "oss_url", "oss_commit", "oss_license", "oss_files",
        "realOss", "realIo", "taskMode", "specToExec", "specHash",
        "frontier_s2_mode", "pairId", "pair_id", "pairRole", "split", "wave", "track",
    ):
        tmeta[k] = copy.deepcopy(meta[k])
    canonical_task["metadata"] = tmeta
    canonical_task["pairId"] = pair_id

    row = {
        "schema": exported["schema"],
        "id": exported["id"],
        "family": exported["family"],
        "language": lang,
        "sourceHash": exported["sourceHash"],
        "taskHash": sha256_text(json_compact(canonical_task)),
        "task": canonical_task,
        "messages": messages,
        "mechanistic_trace": mech_trace,
        "metadata": meta,
        "provenance": [{"repo": oss_meta["repo"], "revision": oss_meta["revision"], "license": oss_meta["license"]}],
        "split": split,
        "split_component": f"fs2::{MODE_NAME}::{repo.lower()}",
        "pairId": pair_id,
        "pair_id": pair_id,
        "pairRole": pair_role,
        "wave": WAVE_NAME,
        "track": MODE_NAME,
        "frontier_s2_mode": MODE_NAME,
        "features": feat_list,
    }
    audit = audit_spec_bridge_row(row)
    if not audit["passed"]:
        raise RuntimeError(f"{row['id']} failed spec_bridge audit: {audit}")
    return row


def _export_c_or_bash_spec_row(
    task: Mapping[str, Any],
    *,
    spec_body: str,
    pseudocode_plan: str,
    oss_meta: Mapping[str, Any],
    oss_files: Sequence[str],
    pair_id: str,
    pair_role: str,
    split: str,
    features: Sequence[str],
) -> dict[str, Any]:
    task_in = copy.deepcopy(dict(task))
    task_in["realIo"] = True
    task_in["worldMode"] = "stateful"
    task_in.setdefault("batchCommutativeReads", True)

    prepared = prepare_multilang_task(task_in, trace_format="compact", verify_native=True)
    trace_turns = prepared.get("traceTurns") if isinstance(prepared.get("traceTurns"), list) else []
    exported = export_multilang_example(task_in, trace_format="actions-only")

    canonical_task = exported["task"]
    calls = (canonical_task.get("fixture") or {}).get("calls") or []
    if not calls:
        raise RuntimeError(f"Task {task_in['id']} captured ZERO real OS side effects!")

    mech_trace = build_authentic_multilang_mechanistic_trace(
        lang=str(canonical_task["language"]),
        oss_repo=str(oss_meta["oss_repo"]),
        entry_file=str(canonical_task.get("entryFile") or ""),
        argv=canonical_task.get("argv") or [],
        trace_turns=trace_turns,
        recorded_calls=calls,
        initial_world=canonical_task.get("initialWorld") or {},
        final_world=canonical_task.get("expectedFinalWorld") or {},
        expected_cli=canonical_task.get("expectedCli"),
    )
    return _strip_code_browse_from_exported_c_bash(
        exported,
        spec_body=spec_body,
        pseudocode_plan=pseudocode_plan,
        oss_meta=oss_meta,
        oss_files=oss_files,
        mech_trace=mech_trace,
        pair_id=pair_id,
        pair_role=pair_role,
        split=split,
        features=features,
    )


# ---------------------------------------------------------------------------
# Repo 1 (Train, C): benhoyt/inih (BSD-3-Clause)
# ---------------------------------------------------------------------------

INIH_DRIVER_C = r'''#include "ini.h"
#include "w55_http.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char mode[64];
    char endpoint[128];
    int retries;
    char region[64];
    int entries;
} Cfg;

static int on_entry(void *user, const char *sec, const char *name, const char *val) {
    Cfg *c = (Cfg *)user;
    c->entries++;
    if (strcmp(sec, "service") == 0 && strcmp(name, "mode") == 0) {
        snprintf(c->mode, sizeof(c->mode), "%s", val);
    } else if (strcmp(sec, "service") == 0 && strcmp(name, "region") == 0) {
        snprintf(c->region, sizeof(c->region), "%s", val);
    } else if (strcmp(sec, "sync") == 0 && strcmp(name, "path") == 0) {
        snprintf(c->endpoint, sizeof(c->endpoint), "%s", val);
    } else if (strcmp(sec, "sync") == 0 && strcmp(name, "retries") == 0) {
        c->retries = atoi(val);
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: inih_sync <ini_path> <out_path>\n");
        return 2;
    }
    const char *ini_path = argv[1];
    const char *out_path = argv[2];
    Cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    snprintf(cfg.mode, sizeof(cfg.mode), "standard");
    snprintf(cfg.region, sizeof(cfg.region), "us-east");
    snprintf(cfg.endpoint, sizeof(cfg.endpoint), "/v1/policy");
    cfg.retries = 2;

    if (ini_parse(ini_path, on_entry, &cfg) < 0) {
        fprintf(stderr, "ERR: cannot open %s\n", ini_path);
        return 3;
    }
    const char *env_region = getenv("DEPLOY_REGION");
    if (env_region && env_region[0]) {
        snprintf(cfg.region, sizeof(cfg.region), "%s", env_region);
    }
    const char *base_url = getenv("API_BASE_URL");
    if (!base_url || !base_url[0]) base_url = "http://api.local";
    const char *token = getenv("API_TOKEN");

    HttpResp resp;
    int tries = 0;
    int rc = w55_http_get_retry(base_url, cfg.endpoint, token, cfg.retries > 0 ? cfg.retries : 1, &resp, &tries);
    if (rc < 0 || resp.status != 200) {
        fprintf(stderr, "ERR: sync status=%d tries=%d\n", resp.status, tries);
        return 4;
    }

    FILE *out = fopen(out_path, "w");
    if (!out) {
        fprintf(stderr, "ERR: cannot write %s\n", out_path);
        return 5;
    }
    fprintf(out, "mode=%s\nregion=%s\nentries=%d\ntries=%d\npolicy=%s\n",
            cfg.mode, cfg.region, cfg.entries, tries, resp.body);
    fclose(out);
    printf("SYNC_OK mode=%s region=%s entries=%d tries=%d\n",
           cfg.mode, cfg.region, cfg.entries, tries);
    return 0;
}
'''

INIH_SPEC = """### Executable Pseudocode Spec (INI Policy Sync CLI)
NAME
  inih_sync <ini_path> <out_path>

CONTRACT
  Parses an INI configuration file with standard `[section]` headers and `key = value`
  entries (ignoring `;` and `#` comment lines and surrounding whitespace), applies optional
  environment overrides, fetches remote policy over HTTP with retry on 503/429, and writes
  a normalized key=value manifest file.

PROCEDURE run(ini_path, out_path):
  1. Defaults: mode="standard", region="us-east", endpoint="/v1/policy", retries=2, entries=0.
  2. Read text from `ini_path` (if missing -> stderr "ERR: cannot open <ini_path>\\n", exit 3).
  3. Parse INI sections and key/value pairs, incrementing `entries` for every parsed key=value pair:
     - [service].mode -> mode
     - [service].region -> region
     - [sync].path -> endpoint
     - [sync].retries -> integer retries
  4. Read environment variables in order:
     - DEPLOY_REGION: if non-empty, override `region`.
     - API_BASE_URL: if missing/empty, default to "http://api.local".
     - API_TOKEN: bearer token if non-empty.
  5. Issue HTTP GET to `{API_BASE_URL}{endpoint}` with header `Authorization: Bearer {API_TOKEN}`
     (when token is non-empty). Retry up to `max(1, retries)` attempts while status is 503 or 429;
     record `tries`.
  6. If final HTTP status != 200: emit stderr `"ERR: sync status=<status> tries=<tries>\\n"` and exit 4.
  7. Write `out_path` with exact lines:
       mode=<mode>
       region=<region>
       entries=<entries>
       tries=<tries>
       policy=<http_body>
  8. Emit stdout `"SYNC_OK mode=<mode> region=<region> entries=<entries> tries=<tries>\\n"` and exit 0.
"""

INIH_PLAN = (
    "1. Read INI file at argv[1] and extract [service] mode/region, [sync] path/retries, and entry count.\n"
    "2. Read env DEPLOY_REGION, API_BASE_URL, API_TOKEN and apply overrides.\n"
    "3. Call http.request GET {API_BASE_URL}{endpoint} with retry on 503/429.\n"
    "4. If status==200 write manifest to argv[2] and print SYNC_OK; else exit 4 with stderr."
)


def _build_inih_rows() -> list[dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("benhoyt/inih")
    files = {
        "ini.h": (repo_dir / "ini.h").read_text(encoding="utf-8"),
        "ini.c": (repo_dir / "ini.c").read_text(encoding="utf-8"),
        "w55_http.h": W55_HTTP_H,
        "w55_http.c": W55_HTTP_C,
        "main.c": INIH_DRIVER_C,
    }
    oss_files = ["ini.h", "ini.c"]

    scenarios = [
        # Pair 1: 1-try success vs 503->200 retry + env region override
        (
            "fs2-s1-inih-p1-a", "fs2-s1-inih-p1", "A",
            "config/app.ini", "manifest.txt",
            "[service]\nmode = canary\nregion = eu-west\n[sync]\npath = /v1/policy/canary\nretries = 3\n",
            {"DEPLOY_REGION": "", "API_BASE_URL": "http://api.local", "API_TOKEN": "tok-alpha"},
            [{"method": "GET", "path": "/v1/policy/canary", "status": 200, "body": "allow:canary:v2"}],
        ),
        (
            "fs2-s1-inih-p1-b", "fs2-s1-inih-p1", "B",
            "config/app.ini", "manifest.txt",
            "[service]\nmode = canary\nregion = eu-west\n[sync]\npath = /v1/policy/canary\nretries = 3\n",
            {"DEPLOY_REGION": "ap-south", "API_BASE_URL": "http://api.local", "API_TOKEN": "tok-beta"},
            [
                {"method": "GET", "path": "/v1/policy/canary", "status": 503, "body": "busy"},
                {"method": "GET", "path": "/v1/policy/canary", "status": 200, "body": "allow:ap:v3"},
            ],
        ),
        # Pair 2: prod config success vs retry-exhausted 503 failure (exit 4)
        (
            "fs2-s1-inih-p2-a", "fs2-s1-inih-p2", "A",
            "config/prod.ini", "prod.txt",
            "; production ini\n[service]\nmode = strict\n[sync]\npath = /v1/policy/prod\nretries = 2\n",
            {"DEPLOY_REGION": "us-west", "API_BASE_URL": "http://api.local", "API_TOKEN": "tok-prod"},
            [{"method": "GET", "path": "/v1/policy/prod", "status": 200, "body": "enforce:tls13"}],
        ),
        (
            "fs2-s1-inih-p2-b", "fs2-s1-inih-p2", "B",
            "config/prod.ini", "prod.txt",
            "; production ini\n[service]\nmode = strict\n[sync]\npath = /v1/policy/prod\nretries = 2\n",
            {"DEPLOY_REGION": "us-west", "API_BASE_URL": "http://api.local", "API_TOKEN": "tok-prod"},
            [
                {"method": "GET", "path": "/v1/policy/prod", "status": 503, "body": "down"},
                {"method": "GET", "path": "/v1/policy/prod", "status": 503, "body": "down"},
            ],
        ),
    ]
    rows: list[dict[str, Any]] = []
    for tid, pid, role, ini_p, out_p, ini_txt, env_map, http_fx in scenarios:
        task = {
            "id": tid,
            "family": "frontier-s2/spec-bridge/benhoyt-inih",
            "language": "c",
            "executionKind": "cli",
            "entryFile": "main.c",
            "files": files,
            "compileSources": ["main.c", "ini.c", "w55_http.c"],
            "argv": [ini_p, out_p],
            "initialWorld": {"fs": {ini_p: ini_txt}, "env": env_map},
            "httpFixtures": normalize_http_fixtures(http_fx),
        }
        rows.append(_export_c_or_bash_spec_row(
            task,
            spec_body=INIH_SPEC,
            pseudocode_plan=INIH_PLAN,
            oss_meta=prov,
            oss_files=oss_files,
            pair_id=pid,
            pair_role=role,
            split="train",
            features=("ini-parser", "http-retry", "env-override", "sandbox-fs"),
        ))
    return rows


# ---------------------------------------------------------------------------
# Repo 2 (Train, C): tidwall/match.c (MIT)
# ---------------------------------------------------------------------------

MATCHC_DRIVER_C = r'''#include "match.h"
#include "w55_http.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: glob_audit <list_path> <pattern> <report_path>\n");
        return 2;
    }
    const char *list_path = argv[1];
    const char *pat = argv[2];
    const char *report_path = argv[3];

    const char *override = getenv("PATTERN_OVERRIDE");
    if (override && override[0]) pat = override;
    const char *base_url = getenv("API_BASE_URL");
    if (!base_url || !base_url[0]) base_url = "http://api.local";
    const char *token = getenv("AUDIT_TOKEN");

    FILE *fp = fopen(list_path, "r");
    if (!fp) {
        fprintf(stderr, "ERR: missing %s\n", list_path);
        return 3;
    }
    char line[512];
    char matched_buf[2048];
    matched_buf[0] = '\0';
    int total = 0, hits = 0;
    size_t plen = strlen(pat);
    while (fgets(line, sizeof(line), fp)) {
        size_t n = strlen(line);
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (n == 0) continue;
        total++;
        if (match(pat, (long)plen, line, (long)n)) {
            hits++;
            if (strlen(matched_buf) + n + 2 < sizeof(matched_buf)) {
                if (matched_buf[0]) strcat(matched_buf, ",");
                strcat(matched_buf, line);
            }
        }
    }
    fclose(fp);

    char payload[2560];
    snprintf(payload, sizeof(payload), "pattern=%s;hits=%d;total=%d;items=%s", pat, hits, total, matched_buf);

    HttpResp resp;
    int rc = w55_http_request(base_url, "POST", "/v1/glob-audit", token, payload, &resp);
    if (rc < 0 || resp.status != 200) {
        fprintf(stderr, "ERR: webhook status=%d\n", resp.status);
        return 4;
    }

    FILE *out = fopen(report_path, "w");
    if (!out) return 5;
    fprintf(out, "%s\nack=%s\n", payload, resp.body);
    fclose(out);
    printf("AUDIT_OK hits=%d/%d ack=%s\n", hits, total, resp.body);
    return 0;
}
'''

MATCHC_SPEC = """### Executable Pseudocode Spec (Wildcard Glob Audit CLI)
NAME
  glob_audit <list_path> <pattern> <report_path>

CONTRACT
  Filters newline-delimited candidate paths using wildcard matching (`*` matches any sequence
  of zero or more characters; `?` matches any single character), posts a summary payload to an
  audit webhook over HTTP POST, and writes the acknowledged report to disk.

PROCEDURE run(list_path, pattern, report_path):
  1. Read environment variables:
     - PATTERN_OVERRIDE: if non-empty, replace `pattern` with this value.
     - API_BASE_URL: default "http://api.local" if unset/empty.
     - AUDIT_TOKEN: optional Bearer token.
  2. Read `list_path` (if missing -> stderr `"ERR: missing <list_path>\\n"`, exit 3).
  3. Split into non-empty trimmed lines (strip trailing `\\r`/`\\n`). Count `total`.
     For each line matching `pattern` under `*`/`?` wildcard rules, increment `hits` and
     append to comma-joined `matched_items`.
  4. Build payload: `"pattern=<pat>;hits=<hits>;total=<total>;items=<matched_items>"`.
  5. Issue HTTP POST to `{API_BASE_URL}/v1/glob-audit` with `Content-Type: text/plain`, optional
     `Authorization: Bearer {AUDIT_TOKEN}`, and body = payload.
     If status != 200: emit stderr `"ERR: webhook status=<status>\\n"` and exit 4.
  6. Write `report_path` containing:
       <payload>
       ack=<response_body>
  7. Emit stdout `"AUDIT_OK hits=<hits>/<total> ack=<response_body>\\n"` and exit 0.
"""

MATCHC_PLAN = (
    "1. Read env PATTERN_OVERRIDE, API_BASE_URL, AUDIT_TOKEN.\n"
    "2. Read candidate lines from argv[1], match each with */? wildcard rules, build summary payload.\n"
    "3. POST payload to {API_BASE_URL}/v1/glob-audit; if 200 write report to argv[3] and print AUDIT_OK."
)


def _build_matchc_rows() -> list[dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("tidwall/match.c")
    files = {
        "match.h": (repo_dir / "match.h").read_text(encoding="utf-8"),
        "match.c": (repo_dir / "match.c").read_text(encoding="utf-8"),
        "w55_http.h": W55_HTTP_H,
        "w55_http.c": W55_HTTP_C,
        "main.c": MATCHC_DRIVER_C,
    }
    oss_files = ["match.h", "match.c"]
    listing = "src/app.c\nsrc/util.h\ndocs/readme.md\nsrc/net.c\ntests/a.c\n"
    scenarios = [
        # Pair 1: *.c vs env override src/*.?
        (
            "fs2-s1-matchc-p1-a", "fs2-s1-matchc-p1", "A",
            "lists/files.txt", "src/*.c", "report.txt", listing,
            {"PATTERN_OVERRIDE": "", "API_BASE_URL": "http://api.local", "AUDIT_TOKEN": "t1"},
            [{"method": "POST", "path": "/v1/glob-audit", "status": 200, "body": "id-101"}],
        ),
        (
            "fs2-s1-matchc-p1-b", "fs2-s1-matchc-p1", "B",
            "lists/files.txt", "src/*.c", "report.txt", listing,
            {"PATTERN_OVERRIDE": "src/*.?", "API_BASE_URL": "http://api.local", "AUDIT_TOKEN": "t1"},
            [{"method": "POST", "path": "/v1/glob-audit", "status": 200, "body": "id-102"}],
        ),
        # Pair 2: *.md match vs webhook 500 error (exit 4)
        (
            "fs2-s1-matchc-p2-a", "fs2-s1-matchc-p2", "A",
            "lists/files.txt", "docs/*.md", "docs.txt", listing,
            {"PATTERN_OVERRIDE": "", "API_BASE_URL": "http://api.local", "AUDIT_TOKEN": "t2"},
            [{"method": "POST", "path": "/v1/glob-audit", "status": 200, "body": "doc-ok"}],
        ),
        (
            "fs2-s1-matchc-p2-b", "fs2-s1-matchc-p2", "B",
            "lists/files.txt", "tests/?.c", "docs.txt", listing,
            {"PATTERN_OVERRIDE": "", "API_BASE_URL": "http://api.local", "AUDIT_TOKEN": "t2"},
            [{"method": "POST", "path": "/v1/glob-audit", "status": 500, "body": "err"}],
        ),
    ]
    rows: list[dict[str, Any]] = []
    for tid, pid, role, lst_p, pat, out_p, lst_txt, env_map, http_fx in scenarios:
        task = {
            "id": tid,
            "family": "frontier-s2/spec-bridge/tidwall-match-c",
            "language": "c",
            "executionKind": "cli",
            "entryFile": "main.c",
            "files": files,
            "compileSources": ["main.c", "match.c", "w55_http.c"],
            "argv": [lst_p, pat, out_p],
            "initialWorld": {"fs": {lst_p: lst_txt}, "env": env_map},
            "httpFixtures": normalize_http_fixtures(http_fx),
        }
        rows.append(_export_c_or_bash_spec_row(
            task,
            spec_body=MATCHC_SPEC,
            pseudocode_plan=MATCHC_PLAN,
            oss_meta=prov,
            oss_files=oss_files,
            pair_id=pid,
            pair_role=role,
            split="train",
            features=("wildcard-glob", "http-post", "env-override", "sandbox-fs"),
        ))
    return rows


# ---------------------------------------------------------------------------
# Repo 3 (Train, Bash): ko1nksm/getoptions (CC0-1.0)
# ---------------------------------------------------------------------------

GETOPTIONS_DRIVER_SH = r'''#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/getoptions_base.sh"
source "${SCRIPT_DIR}/http_helper.sh"

parser_definition() {
  setup   REST -- "Usage: deployctl [options] <manifest_in> <summary_out>"
  flag    DRY_RUN  -n --dry-run    init:=0 on:1 -- "dry run without remote POST"
  param   ENV_NAME -e --env        init:="staging" -- "target environment"
  param   RETRIES  -r --retries    init:="2" -- "max HTTP retries"
}

eval "$(getoptions parser_definition parse)"
parse "$@"
eval "set -- $REST"

if [ "$#" -lt 2 ]; then
  echo "ERR: missing paths" >&2
  exit 2
fi
IN_FILE="$1"
OUT_FILE="$2"

if [ ! -f "$IN_FILE" ]; then
  echo "ERR: not found $IN_FILE" >&2
  exit 3
fi

BODY="$(cat "$IN_FILE")"
LINES="$(printf '%s\n' "$BODY" | grep -c '[^[:space:]]' || true)"
BASE_URL="${API_BASE_URL:-http://api.local}"
TOKEN="${DEPLOY_TOKEN:-}"
mkdir -p "$(dirname "$OUT_FILE")"

if [ "$DRY_RUN" = "1" ]; then
  printf 'env=%s\nlines=%s\nstatus=DRY_RUN\n' "$ENV_NAME" "$LINES" > "$OUT_FILE"
  echo "DEPLOY_DRY env=${ENV_NAME} lines=${LINES}"
  exit 0
fi

http_get_retry "$BASE_URL" "/v1/deploy/${ENV_NAME}" "$TOKEN" "$RETRIES"
if [ "$HTTP_CODE" != "200" ]; then
  echo "ERR: deploy api status=${HTTP_CODE} tries=${HTTP_TRIES}" >&2
  exit 4
fi

printf 'env=%s\nlines=%s\ntries=%s\nrelease=%s\n' "$ENV_NAME" "$LINES" "$HTTP_TRIES" "$HTTP_BODY" > "$OUT_FILE"
echo "DEPLOY_OK env=${ENV_NAME} lines=${LINES} tries=${HTTP_TRIES} release=${HTTP_BODY}"
'''

GETOPTIONS_SPEC = """### Executable Pseudocode Spec (POSIX Option-Driven Deploy CLI)
NAME
  deployctl [-n|--dry-run] [-e|--env <name>] [-r|--retries <n>] <manifest_in> <summary_out>

CONTRACT
  Parses POSIX/GNU CLI options (`-n`/`--dry-run`, `-e`/`--env`, `-r`/`--retries`), reads a
  deployment manifest file, optionally queries the release API with retry on 503/429, and
  writes a structured deployment summary.

PROCEDURE run(argv):
  1. Defaults: DRY_RUN=0, ENV_NAME="staging", RETRIES=2.
  2. Parse flags and option arguments; collect remaining positional arguments `<manifest_in>`
     and `<summary_out>`. If fewer than 2 positional args -> stderr `"ERR: missing paths\\n"`, exit 2.
  3. Read `<manifest_in>` (if missing -> stderr `"ERR: not found <manifest_in>\\n"`, exit 3).
     Count `LINES` = number of non-whitespace lines in `<manifest_in>`.
  4. Read env `API_BASE_URL` (default `"http://api.local"`) and `DEPLOY_TOKEN` (default `""`).
  5. IF DRY_RUN == 1:
       Write `<summary_out>` = `"env=<ENV_NAME>\\nlines=<LINES>\\nstatus=DRY_RUN\\n"`.
       Print stdout `"DEPLOY_DRY env=<ENV_NAME> lines=<LINES>\\n"` and exit 0.
  6. ELSE:
       HTTP GET `{API_BASE_URL}/v1/deploy/{ENV_NAME}` (Bearer token if non-empty), retrying on
       status 503 or 429 up to `RETRIES` total attempts; track `HTTP_TRIES`.
       If final status != 200: stderr `"ERR: deploy api status=<code > tries=<tries>\\n"`, exit 4.
       Write `<summary_out>` = `"env=<ENV_NAME>\\nlines=<LINES>\\ntries=<HTTP_TRIES>\\nrelease=<HTTP_BODY>\\n"`.
       Print stdout `"DEPLOY_OK env=<ENV_NAME> lines=<LINES> tries=<HTTP_TRIES> release=<HTTP_BODY>\\n"`, exit 0.
"""

GETOPTIONS_PLAN = (
    "1. Parse -n/--dry-run, -e/--env, -r/--retries and positional paths.\n"
    "2. Read manifest file and count non-blank lines; inspect API_BASE_URL and DEPLOY_TOKEN.\n"
    "3. If dry-run, write DRY_RUN summary and exit 0; else GET /v1/deploy/{env} with retries and write summary."
)


def _build_getoptions_rows() -> list[dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("ko1nksm/getoptions")
    files = {
        "getoptions_base.sh": (repo_dir / "lib/getoptions_base.sh").read_text(encoding="utf-8"),
        "http_helper.sh": BASH_HTTP_HELPER,
        "deployctl.sh": GETOPTIONS_DRIVER_SH,
    }
    oss_files = ["lib/getoptions_base.sh"]
    manifest_txt = "web=1.4.2\nworker=1.4.2\ncache=2.0.1\n"
    scenarios = [
        # Pair 1: dry-run vs live API call
        (
            "fs2-s1-getopts-p1-a", "fs2-s1-getopts-p1", "A",
            ["-n", "-e", "qa", "in/manifest.txt", "out/sum.txt"],
            {"in/manifest.txt": manifest_txt},
            {"API_BASE_URL": "http://api.local", "DEPLOY_TOKEN": "tok-q"},
            [],
        ),
        (
            "fs2-s1-getopts-p1-b", "fs2-s1-getopts-p1", "B",
            ["--env", "qa", "--retries", "3", "in/manifest.txt", "out/sum.txt"],
            {"in/manifest.txt": manifest_txt},
            {"API_BASE_URL": "http://api.local", "DEPLOY_TOKEN": "tok-q"},
            [
                {"method": "GET", "path": "/v1/deploy/qa", "status": 503, "body": "retry"},
                {"method": "GET", "path": "/v1/deploy/qa", "status": 200, "body": "rel-qa-88"},
            ],
        ),
        # Pair 2: prod success vs prod 403 error
        (
            "fs2-s1-getopts-p2-a", "fs2-s1-getopts-p2", "A",
            ["-e", "prod", "-r", "2", "in/manifest.txt", "out/prod.txt"],
            {"in/manifest.txt": "api=3.1.0\ndb=15.4\n"},
            {"API_BASE_URL": "http://api.local", "DEPLOY_TOKEN": "tok-live"},
            [{"method": "GET", "path": "/v1/deploy/prod", "status": 200, "body": "rel-prod-99"}],
        ),
        (
            "fs2-s1-getopts-p2-b", "fs2-s1-getopts-p2", "B",
            ["-e", "prod", "-r", "2", "in/manifest.txt", "out/prod.txt"],
            {"in/manifest.txt": "api=3.1.0\ndb=15.4\n"},
            {"API_BASE_URL": "http://api.local", "DEPLOY_TOKEN": "tok-bad"},
            [{"method": "GET", "path": "/v1/deploy/prod", "status": 403, "body": "forbidden"}],
        ),
    ]
    rows: list[dict[str, Any]] = []
    for tid, pid, role, argv, fs_map, env_map, http_fx in scenarios:
        task = {
            "id": tid,
            "family": "frontier-s2/spec-bridge/ko1nksm-getoptions",
            "language": "bash",
            "executionKind": "cli",
            "entryFile": "deployctl.sh",
            "files": files,
            "argv": argv,
            "initialWorld": {"fs": fs_map, "env": env_map},
            "httpFixtures": normalize_http_fixtures(http_fx),
        }
        rows.append(_export_c_or_bash_spec_row(
            task,
            spec_body=GETOPTIONS_SPEC,
            pseudocode_plan=GETOPTIONS_PLAN,
            oss_meta=prov,
            oss_files=oss_files,
            pair_id=pid,
            pair_role=role,
            split="train",
            features=("posix-getoptions", "http-retry", "exit-propagation", "sandbox-fs"),
        ))
    return rows


# ---------------------------------------------------------------------------
# Repo 5 (Held-out Dev, C): rxi/ini (MIT)
# ---------------------------------------------------------------------------

RXI_INI_DRIVER_C = r'''#include "ini.h"
#include "w55_http.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: rxi_lookup <ini_path> <section> <out_path>\n");
        return 2;
    }
    const char *ini_path = argv[1];
    const char *section = argv[2];
    const char *out_path = argv[3];

    ini_t *cfg = ini_load(ini_path);
    if (!cfg) {
        fprintf(stderr, "ERR: load failed %s\n", ini_path);
        return 3;
    }
    const char *host = ini_get(cfg, section, "host");
    const char *route = ini_get(cfg, section, "route");
    int port = 0;
    ini_sget(cfg, section, "port", "%d", &port);

    if (!host) host = "default-host";
    if (!route) route = "/v1/health";

    const char *env_host = getenv("HOST_OVERRIDE");
    if (env_host && env_host[0]) host = env_host;
    const char *base_url = getenv("API_BASE_URL");
    if (!base_url || !base_url[0]) base_url = "http://api.local";
    const char *token = getenv("PROBE_TOKEN");

    HttpResp resp;
    int rc = w55_http_request(base_url, "GET", route, token, NULL, &resp);
    if (rc < 0 || resp.status != 200) {
        ini_free(cfg);
        fprintf(stderr, "ERR: probe status=%d\n", resp.status);
        return 4;
    }

    FILE *out = fopen(out_path, "w");
    if (!out) {
        ini_free(cfg);
        return 5;
    }
    fprintf(out, "section=%s\nhost=%s\nport=%d\nprobe=%s\n", section, host, port, resp.body);
    fclose(out);
    printf("PROBE_OK section=%s host=%s port=%d\n", section, host, port);
    ini_free(cfg);
    return 0;
}
'''

RXI_INI_SPEC = """### Executable Pseudocode Spec (INI Section Probe CLI)
NAME
  rxi_lookup <ini_path> <section> <out_path>

CONTRACT
  Loads an INI file (case-insensitive section/key lookup, optional quoted values), reads
  `host`, `route`, and integer `port` under `<section>`, applies `HOST_OVERRIDE` if set,
  probes `{PROBE_API}{route}` via HTTP GET, and writes the probe summary file.

PROCEDURE run(ini_path, section, out_path):
  1. Load `ini_path` (if missing -> stderr `"ERR: load failed <ini_path>\\n"`, exit 3).
  2. Look up in `[section]`:
     - `host` (default `"default-host"` if absent)
     - `route` (default `"/v1/health"` if absent)
     - `port` as integer (default `0` if absent)
  3. Read environment variables:
     - `HOST_OVERRIDE`: if non-empty, override `host`.
     - `API_BASE_URL`: default `"http://api.local"`.
     - `PROBE_TOKEN`: optional Bearer token.
  4. Issue HTTP GET to `{API_BASE_URL}{route}` (with Bearer token if set).
     If status != 200 -> stderr `"ERR: probe status=<status>\\n"`, exit 4.
  5. Write `out_path` with lines:
       section=<section>
       host=<host>
       port=<port>
       probe=<http_body>
  6. Print stdout `"PROBE_OK section=<section> host=<host> port=<port>\\n"` and exit 0.
"""

RXI_INI_PLAN = (
    "1. Load INI from argv[1], look up section argv[2] keys host, route, port.\n"
    "2. Apply HOST_OVERRIDE env, read API_BASE_URL and PROBE_TOKEN, GET {API_BASE_URL}{route}.\n"
    "3. If 200 write probe summary to argv[3] and print PROBE_OK; else exit 4."
)


def _build_rxi_ini_dev_rows() -> list[dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("rxi/ini")
    files = {
        "ini.h": (repo_dir / "src/ini.h").read_text(encoding="utf-8"),
        "ini.c": (repo_dir / "src/ini.c").read_text(encoding="utf-8"),
        "w55_http.h": W55_HTTP_H,
        "w55_http.c": W55_HTTP_C,
        "main.c": RXI_INI_DRIVER_C,
    }
    oss_files = ["src/ini.h", "src/ini.c"]
    ini_content = "[edge]\nhost = edge-01.internal\nport = 8443\nroute = /v1/edge\n\n[core]\nhost = core-02.internal\nport = 9000\nroute = /v1/core\n"
    scenarios = [
        (
            "fs2-s1-rxi-ini-dev-a", "fs2-s1-rxi-ini-dev", "A",
            "etc/nodes.ini", "edge", "probe.txt",
            {"HOST_OVERRIDE": "", "API_BASE_URL": "http://api.local", "PROBE_TOKEN": "prb-1"},
            [{"method": "GET", "path": "/v1/edge", "status": 200, "body": "healthy:12ms"}],
        ),
        (
            "fs2-s1-rxi-ini-dev-b", "fs2-s1-rxi-ini-dev", "B",
            "etc/nodes.ini", "core", "probe.txt",
            {"HOST_OVERRIDE": "core-override.internal", "API_BASE_URL": "http://api.local", "PROBE_TOKEN": "prb-2"},
            [{"method": "GET", "path": "/v1/core", "status": 200, "body": "degraded:88ms"}],
        ),
    ]
    rows: list[dict[str, Any]] = []
    for tid, pid, role, ini_p, sec, out_p, env_map, http_fx in scenarios:
        task = {
            "id": tid,
            "family": "frontier-s2/spec-bridge/rxi-ini-dev",
            "language": "c",
            "executionKind": "cli",
            "entryFile": "main.c",
            "files": files,
            "compileSources": ["main.c", "ini.c", "w55_http.c"],
            "argv": [ini_p, sec, out_p],
            "initialWorld": {"fs": {ini_p: ini_content}, "env": env_map},
            "httpFixtures": normalize_http_fixtures(http_fx),
        }
        rows.append(_export_c_or_bash_spec_row(
            task,
            spec_body=RXI_INI_SPEC,
            pseudocode_plan=RXI_INI_PLAN,
            oss_meta=prov,
            oss_files=oss_files,
            pair_id=pid,
            pair_role=role,
            split="eval",
            features=("ini-lookup", "http-get", "env-override", "sandbox-fs"),
        ))
    return rows


# ---------------------------------------------------------------------------
# SQLite + FS Reactive Bridge Builder (Go Real-OSS Native Execution Capture)
# ---------------------------------------------------------------------------

def _build_sqlite_reactive_spec_row(
    *,
    tid: str,
    family: str,
    lang: str,
    entry: str,
    files: dict[str, str],
    oss_meta: Mapping[str, Any],
    oss_files: Sequence[str],
    spec_body: str,
    pseudocode_plan: str,
    task_inputs_summary: str,
    initial_world: dict[str, Any],
    visible_world: dict[str, Any],
    calls: list[tuple[str, dict[str, Any]]],
    expected_return: Any,
    pair_id: str,
    pair_role: str,
    split: str,
    features: Sequence[str],
) -> dict[str, Any]:
    """Execute calls against a real live `ReactiveHost` (real SQLite + FS) and build a zero-source spec Bridge row."""
    host = ReactiveHost(initial_world)
    try:
        trace: list[dict[str, Any]] = []
        for op, arg in calls:
            resp = host.call(op, arg)
            status, value = resp if isinstance(resp, tuple) else ("fulfilled", resp)
            entry_ev: dict[str, Any] = {"operation": op, "arguments": [arg], "result": value}
            if status != "fulfilled":
                entry_ev["status"] = status
            trace.append(entry_ev)
        final_world = {**EMPTY_REACTIVE_FINAL, **host.snapshot()}
    finally:
        host.close()

    declared = sorted({e["operation"] for e in trace})
    user_prompt = (
        f"### Task Specification\n{spec_body.strip()}\n\n"
        f"### Task Inputs & Initial World\n{task_inputs_summary.strip()}\n"
        f"Visible world: `{json_compact(visible_world)}`\n"
        f'Finish with exactly one JSON completion object: `{{"type":"complete","kind":"return","value":...}}`.'
    )

    task: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": lang,
        "worldMode": "reactive",
        "prompt": user_prompt,
        "visibleWorld": visible_world,
        "files": files,
        "declaredTools": declared,
        "initialWorld": initial_world,
        "expectedFinalWorld": final_world,
        "expectedEffects": trace,
        "expectedReturn": expected_return,
        "pairId": pair_id,
    }

    # Build clean spec-only conversation (NO code.load!)
    tool_decls = [_tool_declaration(op, lang) for op in declared]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": REACTIVE_SPEC_SYSTEM_PROMPT},
        {"role": "tool_declare", "content": json_compact(tool_decls)},
        {"role": "user", "content": user_prompt},
    ]
    for idx, ev in enumerate(trace, 1):
        op = ev["operation"]
        arg_obj = ev["arguments"][0]
        tc_id = f"call_{idx}"
        thought = (
            f"### Pseudocode Plan\n{pseudocode_plan}\n\n### Execution\nExecute {op} per specification."
            if idx == 1
            else f"### Execution\nExecute step #{idx}: {op}."
        )
        messages.append({
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": thought}],
            "tool_calls": [{
                "id": tc_id,
                "type": "function",
                "function": {"name": op, "arguments": json_compact({"arguments": [arg_obj]})},
            }],
        })
        obs = {
            "tool": op,
            "status": ev.get("status", "fulfilled"),
            "value": ev["result"],
        }
        messages.append({
            "role": "tool",
            "tool_call_id": tc_id,
            "name": op,
            "content": json_compact(obs),
        })

    completion_obj = {"type": "complete", "kind": "return", "value": expected_return}
    messages.append({
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "### Execution\nAll SQLite and FS side effects are verified; emit final return value."},
            {"type": "text", "text": json_compact(completion_obj)},
        ],
    })

    # Authentic mechanistic trace for OPSD
    mech_lines = [
        f"exec reactive {lang} entry={entry} repo={oss_meta['oss_repo']} effects={len(trace)}",
        "[REACTIVE_TRACE]",
    ]
    for i, ev in enumerate(trace, 1):
        mech_lines.append(f"  #{i} {ev['operation']}({json_compact(ev['arguments'])[:100]}) -> {json_compact(ev['result'])[:100]}")
    fs_keys = sorted((final_world.get("fs") or {}).keys())
    mech_lines.append(f"[STATE_NOTE] fs_files={fs_keys} has_db={'db' in final_world}")
    mech_lines.append(f"[OUTCOME] return={json_compact(expected_return)[:200]}")
    mech_trace = "\n".join(mech_lines)

    sp_hash = spec_hash(spec_body)
    repo = str(oss_meta["oss_repo"])
    feat_list = sorted(set([
        lang,
        "real-oss",
        "real-io",
        "bridge-rl",
        "spec-to-exec",
        "spec-to-live-bridge",
        "reactive-world",
        "sqlite-world",
        "opsd-mechanistic-trace",
        *features,
    ]))
    meta = {
        "oss_repo": repo,
        "oss_url": oss_meta["repo"],
        "oss_commit": oss_meta["revision"],
        "oss_license": oss_meta["license"],
        "oss_files": list(oss_files),
        "realOss": True,
        "realIo": True,
        "taskMode": "spec_to_exec",
        "specToExec": True,
        "specHash": sp_hash,
        "specSource": "curated_real_oss_spec",
        "frontier_s2_mode": MODE_NAME,
        "effectCount": len(trace),
        "hasRealSideEffects": True,
        "pairId": pair_id,
        "pair_id": pair_id,
        "pairRole": pair_role,
        "split": split,
        "wave": WAVE_NAME,
        "track": MODE_NAME,
        "features": feat_list,
    }
    task["metadata"] = copy.deepcopy(meta)

    row = {
        "schema": "reactive-bridge-execution/1",
        "id": tid,
        "family": family,
        "language": lang,
        "sourceHash": sha256_text(json_compact([[k, files[k]] for k in sorted(files)])),
        "taskHash": sha256_text(json_compact(task)),
        "task": task,
        "messages": messages,
        "mechanistic_trace": mech_trace,
        "metadata": meta,
        "provenance": [{"repo": oss_meta["repo"], "revision": oss_meta["revision"], "license": oss_meta["license"]}],
        "split": split,
        "split_component": f"fs2::{MODE_NAME}::{repo.lower()}",
        "pairId": pair_id,
        "pair_id": pair_id,
        "pairRole": pair_role,
        "wave": WAVE_NAME,
        "track": MODE_NAME,
        "frontier_s2_mode": MODE_NAME,
        "features": feat_list,
    }
    audit = audit_spec_bridge_row(row)
    if not audit["passed"]:
        raise RuntimeError(f"{tid} failed spec_bridge audit: {audit}")
    return row


# ---------------------------------------------------------------------------
# Repo 4 (Train, Go + SQLite): patrickmn/go-cache (MIT)
# ---------------------------------------------------------------------------

GOCACHE_ORACLE_GO = r'''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"time"
)

type Op struct {
	Kind string `json:"kind"` // set, replace, delete, inc
	Key  string `json:"key"`
	Val  int    `json:"val"`
	TtlS int    `json:"ttl_s"` // 0 = no expiration, -1 = already expired (negative)
}

type Input struct {
	Initial map[string]int `json:"initial"`
	Ops     []Op           `json:"ops"`
}

func main() {
	var inp Input
	if err := json.NewDecoder(os.Stdin).Decode(&inp); err != nil {
		panic(err)
	}
	c := New(NoExpiration, 0)
	for k, v := range inp.Initial {
		c.Set(k, v, NoExpiration)
	}
	applied := 0
	rejected := 0
	for _, op := range inp.Ops {
		switch op.Kind {
		case "set":
			if op.TtlS < 0 {
				c.Set(op.Key, op.Val, 1*time.Nanosecond)
				time.Sleep(2 * time.Millisecond)
			} else {
				c.Set(op.Key, op.Val, NoExpiration)
			}
			applied++
		case "replace":
			if err := c.Replace(op.Key, op.Val, NoExpiration); err == nil {
				applied++
			} else {
				rejected++
			}
		case "inc":
			if err := c.Increment(op.Key, int64(op.Val)); err == nil {
				applied++
			} else {
				rejected++
			}
		case "delete":
			c.Delete(op.Key)
			applied++
		}
	}
	c.DeleteExpired()
	items := c.Items()
	keys := make([]string, 0, len(items))
	for k := range items {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	outItems := map[string]int{}
	for _, k := range keys {
		outItems[k] = items[k].Object.(int)
	}
	res := map[string]any{"items": outItems, "applied": applied, "rejected": rejected, "count": len(outItems)}
	b, _ := json.Marshal(res)
	fmt.Println(string(b))
}
'''

GOCACHE_SPEC = """### Executable Pseudocode Spec (TTL Cache -> SQLite & Snapshot Reconciler)
MODULE: go_cache_reconciler
CONTRACT:
  Loads an initial integer cache state from SQLite table `cache_entries(k TEXT PRIMARY KEY, v INTEGER)`,
  reads a JSON batch of cache operations from `work/ops.json`, applies in-memory TTL cache semantics,
  persists surviving entries back to SQLite, writes a sorted JSON snapshot to `work/snapshot.json`,
  and returns summary statistics.

PROCEDURE reconcile():
  1. Query SQLite: `SELECT k, v FROM cache_entries ORDER BY k`.
  2. Read `work/ops.json` containing `{"ops": [...]}`.
  3. Apply each op in order on the in-memory integer map:
     - `set(key, val, ttl_s)`: insert/overwrite `key -> val`; if `ttl_s < 0`, item expires immediately
       (evicted during expiration sweep). Increment `applied`.
     - `replace(key, val)`: ONLY if `key` exists and is unexpired, overwrite `key -> val` and increment `applied`;
       otherwise increment `rejected`.
     - `inc(key, val)`: ONLY if `key` exists and is unexpired, add `val` to current value and increment `applied`;
       otherwise increment `rejected`.
     - `delete(key)`: remove `key` if present and increment `applied`.
  4. Sweep expired entries (`ttl_s < 0`).
  5. Update SQLite `cache_entries`: `DELETE FROM cache_entries`, then `INSERT INTO cache_entries(k, v) VALUES (...)`
     for every surviving key in sorted key order.
  6. Write `work/snapshot.json` with `{"count":<n>,"items":{...sorted keys...}}`.
  7. Return `{"applied":<int>,"count":<int>,"rejected":<int>}`.
"""

GOCACHE_PLAN = (
    "1. Query cache_entries from SQLite and read work/ops.json.\n"
    "2. Apply set/replace/inc/delete with TTL expiration semantics.\n"
    "3. Rewrite cache_entries in SQLite in sorted key order, write work/snapshot.json, return counts."
)


def _run_gocache_native(repo_dir: Path, initial: dict[str, int], ops: list[dict[str, Any]]) -> dict[str, Any]:
    cache_go = (repo_dir / "cache.go").read_text(encoding="utf-8").replace("package cache", "package main", 1)
    with tempfile.TemporaryDirectory(prefix="fs2_gocache_") as td:
        root = Path(td)
        (root / "cache.go").write_text(cache_go, encoding="utf-8")
        (root / "main.go").write_text(GOCACHE_ORACLE_GO, encoding="utf-8")
        bin_p = root / "gocache_oracle"
        env = {**os.environ, "CGO_ENABLED": "0", "GO111MODULE": "off"}
        subprocess.run(["go", "build", "-o", str(bin_p), "cache.go", "main.go"], cwd=str(root), env=env, check=True, timeout=60)
        proc = subprocess.run(
            [str(bin_p)],
            input=json.dumps({"initial": initial, "ops": ops}),
            text=True, capture_output=True, check=True, timeout=15,
        )
        return json.loads(proc.stdout)


def _build_gocache_sqlite_rows() -> list[dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("patrickmn/go-cache")
    cache_src = (repo_dir / "cache.go").read_text(encoding="utf-8")
    files = {"cache.go": cache_src, "main.go": GOCACHE_ORACLE_GO}
    oss_files = ["cache.go"]

    scenarios = [
        # Pair 1: replace hits + inc vs replace miss + expired set
        (
            "fs2-s1-gocache-p1-a", "fs2-s1-gocache-p1", "A",
            {"alpha": 10, "beta": 20},
            [
                {"kind": "inc", "key": "alpha", "val": 5, "ttl_s": 0},
                {"kind": "replace", "key": "beta", "val": 99, "ttl_s": 0},
                {"kind": "set", "key": "gamma", "val": 7, "ttl_s": 0},
            ],
        ),
        (
            "fs2-s1-gocache-p1-b", "fs2-s1-gocache-p1", "B",
            {"alpha": 10, "beta": 20},
            [
                {"kind": "replace", "key": "missing", "val": 50, "ttl_s": 0},
                {"kind": "set", "key": "ephemeral", "val": 1, "ttl_s": -1},
                {"kind": "delete", "key": "beta", "val": 0, "ttl_s": 0},
            ],
        ),
        # Pair 2: quota counter updates vs eviction + missing inc
        (
            "fs2-s1-gocache-p2-a", "fs2-s1-gocache-p2", "A",
            {"quota_a": 100, "quota_b": 40},
            [
                {"kind": "inc", "key": "quota_a", "val": -25, "ttl_s": 0},
                {"kind": "inc", "key": "quota_b", "val": 10, "ttl_s": 0},
            ],
        ),
        (
            "fs2-s1-gocache-p2-b", "fs2-s1-gocache-p2", "B",
            {"quota_a": 100, "quota_b": 40},
            [
                {"kind": "delete", "key": "quota_a", "val": 0, "ttl_s": 0},
                {"kind": "inc", "key": "quota_a", "val": 10, "ttl_s": 0},
                {"kind": "set", "key": "quota_c", "val": 300, "ttl_s": 0},
            ],
        ),
    ]
    rows: list[dict[str, Any]] = []
    for tid, pid, role, init_map, ops in scenarios:
        native = _run_gocache_native(repo_dir, init_map, ops)
        init_sql = [
            "CREATE TABLE cache_entries (k TEXT PRIMARY KEY, v INTEGER NOT NULL);",
            *[f"INSERT INTO cache_entries (k, v) VALUES ('{k}', {v});" for k, v in sorted(init_map.items())],
        ]
        ops_json = json_compact({"ops": ops})
        initial_world = {
            "fs": {"work/ops.json": ops_json},
            "db": {"schema": init_sql},
        }
        visible_world = {"fs": ["work/ops.json"], "db": "sqlite:cache_entries"}

        surviving = dict(sorted(native["items"].items()))
        sql_writes = ["DELETE FROM cache_entries;"] + [
            f"INSERT INTO cache_entries (k, v) VALUES ('{k}', {v});" for k, v in surviving.items()
        ]
        snap_text = json_compact({"count": native["count"], "items": surviving})
        calls: list[tuple[str, dict[str, Any]]] = [
            ("db.query", {"sql": "SELECT k, v FROM cache_entries ORDER BY k"}),
            ("fs.readText", {"path": "work/ops.json"}),
            ("db.exec", {"sql": "\n".join(sql_writes)}),
            ("fs.writeText", {"path": "work/snapshot.json", "content": snap_text}),
        ]
        expected_return = {
            "applied": native["applied"],
            "count": native["count"],
            "rejected": native["rejected"],
        }
        rows.append(_build_sqlite_reactive_spec_row(
            tid=tid,
            family="frontier-s2/spec-bridge/patrickmn-go-cache",
            lang="go",
            entry="main.go",
            files=files,
            oss_meta=prov,
            oss_files=oss_files,
            spec_body=GOCACHE_SPEC,
            pseudocode_plan=GOCACHE_PLAN,
            task_inputs_summary="Reconcile SQLite table `cache_entries` with operations in `work/ops.json` and persist `work/snapshot.json`.",
            initial_world=initial_world,
            visible_world=visible_world,
            calls=calls,
            expected_return=expected_return,
            pair_id=pid,
            pair_role=role,
            split="train",
            features=("go-cache", "sqlite-db", "ttl-eviction", "sandbox-fs"),
        ))
    return rows


# ---------------------------------------------------------------------------
# Repo 6 (Held-out Dev, Go + SQLite): tidwall/match (MIT)
# ---------------------------------------------------------------------------

TIDWALL_MATCH_ORACLE_GO = r'''package main

import (
	"encoding/json"
	"fmt"
	"os"
)

type Rule struct {
	ID      int    `json:"id"`
	Pattern string `json:"pattern"`
	Action  string `json:"action"`
	NoCase  bool   `json:"nocase"`
}

type Input struct {
	Rules []Rule   `json:"rules"`
	Paths []string `json:"paths"`
}

func main() {
	var inp Input
	if err := json.NewDecoder(os.Stdin).Decode(&inp); err != nil {
		panic(err)
	}
	decisions := map[string]string{}
	allowed := 0
	denied := 0
	for _, p := range inp.Paths {
		act := "deny"
		for _, r := range inp.Rules {
			ok := false
			if r.NoCase {
				ok = MatchNoCase(p, r.Pattern)
			} else {
				ok = Match(p, r.Pattern)
			}
			if ok {
				act = r.Action
				break
			}
		}
		decisions[p] = act
		if act == "allow" {
			allowed++
		} else {
			denied++
		}
	}
	res := map[string]any{"decisions": decisions, "allowed": allowed, "denied": denied}
	b, _ := json.Marshal(res)
	fmt.Println(string(b))
}
'''

TIDWALL_MATCH_SPEC = """### Executable Pseudocode Spec (SQLite-Backed Wildcard Policy Router)
MODULE: wildcard_policy_router
CONTRACT:
  Loads ordered wildcard routing rules from SQLite table `rules(id INTEGER PRIMARY KEY, pattern TEXT, action TEXT, nocase INTEGER)`,
  reads candidate paths from `work/requests.json`, evaluates first-match wildcard routing (`*` matches any sequence, `?` matches
  one character; case-insensitive when `nocase=1`, default action `"deny"`), records every decision into SQLite table
  `audit_log(path TEXT PRIMARY KEY, action TEXT)`, writes `work/audit.json`, and returns allow/deny counts.

PROCEDURE route():
  1. Query SQLite: `SELECT id, pattern, action, nocase FROM rules ORDER BY id`.
  2. Read `work/requests.json` containing `{"paths": [...]}`.
  3. For each path in order:
     - Find first rule where `path` matches `pattern` (case-insensitive if `nocase == 1`, else exact).
     - Set `decision = rule.action` if matched, else `"deny"`.
     - Tally `allowed` (when `"allow"`) and `denied` (otherwise).
  4. Insert all `(path, decision)` pairs into SQLite `audit_log`.
  5. Write `work/audit.json` = `{"allowed":<n>,"decisions":{...sorted paths...},"denied":<n>}`.
  6. Return `{"allowed":<int>,"denied":<int>}`.
"""

TIDWALL_MATCH_PLAN = (
    "1. Query ordered wildcard rules from SQLite `rules` and read `work/requests.json`.\n"
    "2. Evaluate first-match wildcard routing (respecting nocase flag) with default deny.\n"
    "3. Insert decisions into SQLite `audit_log`, write `work/audit.json`, and return counts."
)


def _run_tidwall_match_native(repo_dir: Path, rules: list[dict[str, Any]], paths: list[str]) -> dict[str, Any]:
    match_go = (repo_dir / "match.go").read_text(encoding="utf-8").replace("package match", "package main", 1)
    with tempfile.TemporaryDirectory(prefix="fs2_tmatch_") as td:
        root = Path(td)
        (root / "match.go").write_text(match_go, encoding="utf-8")
        (root / "main.go").write_text(TIDWALL_MATCH_ORACLE_GO, encoding="utf-8")
        bin_p = root / "match_oracle"
        env = {**os.environ, "CGO_ENABLED": "0", "GO111MODULE": "off"}
        subprocess.run(["go", "build", "-o", str(bin_p), "match.go", "main.go"], cwd=str(root), env=env, check=True, timeout=60)
        proc = subprocess.run(
            [str(bin_p)],
            input=json.dumps({"rules": rules, "paths": paths}),
            text=True, capture_output=True, check=True, timeout=15,
        )
        return json.loads(proc.stdout)


def _build_tidwall_match_dev_rows() -> list[dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("tidwall/match")
    files = {
        "match.go": (repo_dir / "match.go").read_text(encoding="utf-8"),
        "main.go": TIDWALL_MATCH_ORACLE_GO,
    }
    oss_files = ["match.go"]
    rules = [
        {"id": 1, "pattern": "/api/v?/admin/*", "action": "deny", "nocase": True},
        {"id": 2, "pattern": "/api/v?/*", "action": "allow", "nocase": False},
        {"id": 3, "pattern": "/health*", "action": "allow", "nocase": True},
    ]
    scenarios = [
        (
            "fs2-s1-tmatch-dev-a", "fs2-s1-tmatch-dev", "A",
            ["/api/v1/users", "/api/v2/ADMIN/keys", "/HEALTHZ"],
        ),
        (
            "fs2-s1-tmatch-dev-b", "fs2-s1-tmatch-dev", "B",
            ["/api/v10/users", "/api/v1/admin/panel", "/static/logo.png"],
        ),
    ]
    rows: list[dict[str, Any]] = []
    for tid, pid, role, paths in scenarios:
        native = _run_tidwall_match_native(repo_dir, rules, paths)
        init_sql = [
            "CREATE TABLE rules (id INTEGER PRIMARY KEY, pattern TEXT NOT NULL, action TEXT NOT NULL, nocase INTEGER NOT NULL);",
            "CREATE TABLE audit_log (path TEXT PRIMARY KEY, action TEXT NOT NULL);",
            *[
                f"INSERT INTO rules (id, pattern, action, nocase) VALUES ({r['id']}, '{r['pattern']}', '{r['action']}', {1 if r['nocase'] else 0});"
                for r in rules
            ],
        ]
        initial_world = {
            "fs": {"work/requests.json": json_compact({"paths": paths})},
            "db": {"schema": init_sql},
        }
        visible_world = {"fs": ["work/requests.json"], "db": "sqlite:rules,audit_log"}
        decs = dict(sorted(native["decisions"].items()))
        ins_sql = [f"INSERT INTO audit_log (path, action) VALUES ('{p}', '{act}');" for p, act in decs.items()]
        audit_json = json_compact({"allowed": native["allowed"], "decisions": decs, "denied": native["denied"]})
        calls: list[tuple[str, dict[str, Any]]] = [
            ("db.query", {"sql": "SELECT id, pattern, action, nocase FROM rules ORDER BY id"}),
            ("fs.readText", {"path": "work/requests.json"}),
            ("db.exec", {"sql": "\n".join(ins_sql)}),
            ("fs.writeText", {"path": "work/audit.json", "content": audit_json}),
        ]
        expected_return = {"allowed": native["allowed"], "denied": native["denied"]}
        rows.append(_build_sqlite_reactive_spec_row(
            tid=tid,
            family="frontier-s2/spec-bridge/tidwall-match-dev",
            lang="go",
            entry="main.go",
            files=files,
            oss_meta=prov,
            oss_files=oss_files,
            spec_body=TIDWALL_MATCH_SPEC,
            pseudocode_plan=TIDWALL_MATCH_PLAN,
            task_inputs_summary="Route candidate paths in `work/requests.json` using SQLite table `rules`, log decisions into `audit_log`, and write `work/audit.json`.",
            initial_world=initial_world,
            visible_world=visible_world,
            calls=calls,
            expected_return=expected_return,
            pair_id=pid,
            pair_role=role,
            split="eval",
            features=("wildcard-router", "sqlite-db", "sandbox-fs"),
        ))
    return rows


def build_mode1_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build all Mode 1 (`spec_to_live_bridge`) tasks: 16 train + 4 strictly disjoint dev."""
    train_rows = [
        *_build_inih_rows(),
        *_build_matchc_rows(),
        *_build_getoptions_rows(),
        *_build_gocache_sqlite_rows(),
    ]
    dev_rows = [
        *_build_rxi_ini_dev_rows(),
        *_build_tidwall_match_dev_rows(),
    ]

    # Verify pair spec invariance & strict divergence across ALL 10 pairs
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for r in [*train_rows, *dev_rows]:
        by_pair.setdefault(r["pairId"], []).append(r)
    for pid, pair in sorted(by_pair.items()):
        assert len(pair) == 2, f"Pair {pid} expected 2 rows, got {len(pair)}"
        inv = audit_pair_spec_invariance(pair[0], pair[1])
        if not inv["passed"]:
            raise RuntimeError(f"Pair {pid} failed spec invariance/divergence audit: {inv}")

    return train_rows, dev_rows
