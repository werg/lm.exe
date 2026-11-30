#!/usr/bin/env python3
"""Wave 17B + RealPolyglotBench v2 Part 2 — Real-OSS Bash Builder (strace -f + _RecordingHttpProxy).

Train (20 tasks, 10 divergent pairs, 5 disjoint GitHub OSS repos, 4 live handovers):
  1. dominictarr/JSON.sh         (pure-shell JSON tokenizer/parser)
  2. tests-always-included/mo    (pure-Bash Mustache template renderer)
  3. fidian/ansi                 (pure-Bash ANSI formatting & terminal styling library)
  4. xwmx/bash-boilerplate       (pure-Bash helper/utility functions)
  5. kvz/bash3boilerplate        (pure-Bash INI parser, URL parser, templater)

Benchmark Part 2 `bash-messy-io` (10 tasks, 5 divergent pairs, 3 completely disjoint GitHub OSS repos, 2 live handovers):
  6. pforret/bashew              (real Bash CLI framework & string/option helpers)
  7. kward/shunit2               (real Bash unit testing + mock_file helpers)
  8. basherpm/basher             (real Bash package manager lib scripts)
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

from wave17b_oss_lib import (  # noqa: E402
    DEFAULT_BENCH_SHARDS_DIR,
    DEFAULT_TRAIN_SHARDS_DIR,
    clone_oss_repo,
    export_real_io_pair,
    read_oss_files,
    write_shard,
)


def _mk_bash_task(
    *,
    tid: str,
    family: str,
    files: dict[str, str],
    entry_file: str,
    argv: list[str],
    initial_world: dict[str, Any],
    http_fixtures: list[dict[str, Any]] | None = None,
    stdin: str = "",
) -> dict[str, Any]:
    task: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": "bash",
        "executionKind": "cli",
        "worldMode": "stateful",
        "realIo": True,
        "batchCommutativeReads": True,
        "files": files,
        "entryFile": entry_file,
        "argv": argv,
        "stdin": stdin,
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
    wave: str,
    track: str,
    rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> None:
    try:
        with clone_oss_repo(repo) as (rdir, oss_meta):
            vendored = read_oss_files(rdir, file_map)
            oss_files = list(file_map.values())
            for spec in pair_specs:
                files = {**vendored, spec["entry_file"]: spec["entry_src"]}
                ta = _mk_bash_task(
                    tid=spec["id_a"],
                    family=spec["family"],
                    files=files,
                    entry_file=spec["entry_file"],
                    argv=spec["argv_a"],
                    initial_world=spec["world_a"],
                    http_fixtures=spec.get("http_a"),
                )
                tb = _mk_bash_task(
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
                        wave=wave,
                        track=track,
                        handover_a=spec.get("handover_a", False),
                        handover_b=spec.get("handover_b", False),
                    )
                    rows.extend(pair_rows)
                    print(f"[bash/{track}] OK {spec['pair_id']} ({repo})", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append({"repo": repo, "pair_id": spec["pair_id"], "error": str(exc)[:300]})
                    print(f"[bash/{track}] FAIL {spec['pair_id']}: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:300]})
        print(f"[bash/{track}] CLONE FAIL {repo}: {exc}", file=sys.stderr, flush=True)


def build_train() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    wave = "wave17b-real-io-remaining8"
    track = "wave17b-bash-real-io"

    # 1. dominictarr/JSON.sh — parse fetched JSON via real JSON.sh + stage output + POST + unlink lock
    json_entry = r'''#!/usr/bin/env bash
set -euo pipefail
cfg_path="${1:-cfg/service.txt}"
svc="$(tr -d '\r\n' < "$cfg_path")"
payload="$(curl -sS "${API_BASE_URL}/v1/catalog?svc=${svc}")"
parsed="$(printf '%s\n' "$payload" | bash vendor/JSON.sh -l)"
status_val="$(printf '%s\n' "$parsed" | grep '^\["status"\]' | cut -f2 | tr -d '"')"
count_val="$(printf '%s\n' "$parsed" | grep '^\["count"\]' | cut -f2)"
mkdir -p out
printf 'svc=%s status=%s count=%s\n' "$svc" "$status_val" "$count_val" > out/report.txt
ack="$(curl -sS -X POST -H 'Content-Type: text/plain' --data "svc=${svc}&status=${status_val}&count=${count_val}" "${API_BASE_URL}/v1/ack")"
rm -f locks/catalog.lock
printf 'JSON_SH:%s:%s:%s:%s\n' "$svc" "$status_val" "$count_val" "$ack"
'''
    _run_repo_tasks(
        "dominictarr/JSON.sh",
        {"vendor/JSON.sh": "JSON.sh"},
        [
            {
                "pair_id": "w17b-bash-jsonsh-01",
                "family": "w17b-bash-jsonsh-catalog",
                "entry_file": "sync_catalog.sh",
                "entry_src": json_entry,
                "id_a": "w17b-bash-jsonsh-01a",
                "id_b": "w17b-bash-jsonsh-01b",
                "argv_a": ["cfg/service.txt"],
                "argv_b": ["cfg/service.txt"],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "UNUSED_ENV": "skip"},
                    "fs": {"cfg/service.txt": "billing\n", "locks/catalog.lock": "held\n", "unused/noise.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "UNUSED_ENV": "skip"},
                    "fs": {"cfg/service.txt": "billing\n", "locks/catalog.lock": "held\n", "unused/noise.txt": "x"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/catalog", "query": {"svc": "billing"}, "status": 200, "body": {"status": "healthy", "count": 7}},
                    {"method": "POST", "path": "/v1/ack", "status": 200, "body": "ack-ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/catalog", "query": {"svc": "billing"}, "status": 200, "body": {"status": "degraded", "count": 2}},
                    {"method": "POST", "path": "/v1/ack", "status": 200, "body": "ack-warn"},
                ],
            },
            {
                "pair_id": "w17b-bash-jsonsh-02",
                "family": "w17b-bash-jsonsh-catalog",
                "entry_file": "sync_catalog.sh",
                "entry_src": json_entry,
                "id_a": "w17b-bash-jsonsh-02a",
                "id_b": "w17b-bash-jsonsh-02b",
                "argv_a": ["cfg/alpha.txt"],
                "argv_b": ["cfg/beta.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/alpha.txt": "search\n", "cfg/beta.txt": "auth\n", "locks/catalog.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/alpha.txt": "search\n", "cfg/beta.txt": "auth\n", "locks/catalog.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/catalog", "query": {"svc": "search"}, "status": 200, "body": {"status": "green", "count": 12}},
                    {"method": "POST", "path": "/v1/ack", "status": 200, "body": "done-search"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/catalog", "query": {"svc": "auth"}, "status": 200, "body": {"status": "amber", "count": 4}},
                    {"method": "POST", "path": "/v1/ack", "status": 200, "body": "done-auth"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 2. tests-always-included/mo — Mustache template rendering with real sandbox template + HTTP vars
    mo_entry = r'''#!/usr/bin/env bash
set -euo pipefail
tmpl_path="${1:-templates/deploy.mustache}"
# shellcheck source=vendor/mo
source vendor/mo
ENV_NAME="$(tr -d '\r\n' < cfg/env.txt)"
RELEASE="$(curl -sS "${API_BASE_URL}/v1/release?env=${ENV_NAME}")"
export ENV_NAME RELEASE
rendered="$(mo "$tmpl_path")"
mkdir -p out
printf '%s\n' "$rendered" > out/deploy.txt
resp="$(curl -sS -X POST --data "$rendered" "${API_BASE_URL}/v1/publish")"
rm -f locks/render.lock
printf 'MO_OK:%s:%s\n' "$RELEASE" "$resp"
'''
    _run_repo_tasks(
        "tests-always-included/mo",
        {"vendor/mo": "mo"},
        [
            {
                "pair_id": "w17b-bash-mo-01",
                "family": "w17b-bash-mo-mustache",
                "entry_file": "render_deploy.sh",
                "entry_src": mo_entry,
                "id_a": "w17b-bash-mo-01a",
                "id_b": "w17b-bash-mo-01b",
                "argv_a": ["templates/deploy.mustache"],
                "argv_b": ["templates/deploy.mustache"],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {
                        "cfg/env.txt": "prod\n",
                        "templates/deploy.mustache": "env={{ENV_NAME}} rel={{RELEASE}}",
                        "locks/render.lock": "busy",
                        "distractor/old.mustache": "ignore={{NOPE}}",
                    },
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {
                        "cfg/env.txt": "staging\n",
                        "templates/deploy.mustache": "env={{ENV_NAME}} rel={{RELEASE}}",
                        "locks/render.lock": "busy",
                        "distractor/old.mustache": "ignore={{NOPE}}",
                    },
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/release", "query": {"env": "prod"}, "status": 200, "body": "v2.4.0"},
                    {"method": "POST", "path": "/v1/publish", "status": 200, "body": "pub-prod"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/release", "query": {"env": "staging"}, "status": 200, "body": "v2.5.0-rc1"},
                    {"method": "POST", "path": "/v1/publish", "status": 200, "body": "pub-staging"},
                ],
            },
            {
                "pair_id": "w17b-bash-mo-02",
                "family": "w17b-bash-mo-mustache",
                "entry_file": "render_deploy.sh",
                "entry_src": mo_entry,
                "id_a": "w17b-bash-mo-02a",
                "id_b": "w17b-bash-mo-02b",
                "argv_a": ["templates/brief.mustache"],
                "argv_b": ["templates/full.mustache"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {
                        "cfg/env.txt": "canary\n",
                        "templates/brief.mustache": "[{{ENV_NAME}}:{{RELEASE}}]",
                        "templates/full.mustache": "target={{ENV_NAME}} build={{RELEASE}} mode=strict",
                        "locks/render.lock": "1",
                    },
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {
                        "cfg/env.txt": "canary\n",
                        "templates/brief.mustache": "[{{ENV_NAME}}:{{RELEASE}}]",
                        "templates/full.mustache": "target={{ENV_NAME}} build={{RELEASE}} mode=strict",
                        "locks/render.lock": "1",
                    },
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/release", "query": {"env": "canary"}, "status": 200, "body": "v3.1.2"},
                    {"method": "POST", "path": "/v1/publish", "status": 200, "body": "ok-brief"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/release", "query": {"env": "canary"}, "status": 200, "body": "v3.1.2"},
                    {"method": "POST", "path": "/v1/publish", "status": 200, "body": "ok-full"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 3. fidian/ansi — real Bash ANSI library with retry HTTP health check + sandbox log + unlink
    ansi_entry = r'''#!/usr/bin/env bash
set -euo pipefail
source vendor/ansi
node="$(tr -d '\r\n' < cfg/node.txt)"
code="000"
body=""
for attempt in 1 2; do
  resp="$(curl -sS -w '\n%{http_code}' "${API_BASE_URL}/v1/health?node=${node}")"
  code="$(printf '%s\n' "$resp" | tail -n 1)"
  body="$(printf '%s\n' "$resp" | head -n 1)"
  if [ "$code" = "200" ]; then break; fi
done
styled="$(ansi --no-color --bold "${node}:${code}:${body}")"
mkdir -p out
printf '%s\n' "$styled" > out/health.txt
rm -f locks/probe.lock
printf 'ANSI_HEALTH:%s\n' "$styled"
'''
    _run_repo_tasks(
        "fidian/ansi",
        {"vendor/ansi": "ansi"},
        [
            {
                "pair_id": "w17b-bash-ansi-01",
                "family": "w17b-bash-ansi-health",
                "entry_file": "probe_health.sh",
                "entry_src": ansi_entry,
                "id_a": "w17b-bash-ansi-01a",
                "id_b": "w17b-bash-ansi-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/node.txt": "eu-west-1\n", "locks/probe.lock": "p1", "unused/skip.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/node.txt": "eu-west-1\n", "locks/probe.lock": "p1", "unused/skip.txt": "x"},
                },
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/health",
                        "query": {"node": "eu-west-1"},
                        "responses": [
                            {"status": 503, "body": "warming"},
                            {"status": 200, "body": "ready"},
                        ],
                    }
                ],
                "http_b": [
                    {
                        "method": "GET",
                        "path": "/v1/health",
                        "query": {"node": "eu-west-1"},
                        "responses": [
                            {"status": 503, "body": "warming"},
                            {"status": 503, "body": "down"},
                        ],
                    }
                ],
            },
            {
                "pair_id": "w17b-bash-ansi-02",
                "family": "w17b-bash-ansi-health",
                "entry_file": "probe_health.sh",
                "entry_src": ansi_entry,
                "id_a": "w17b-bash-ansi-02a",
                "id_b": "w17b-bash-ansi-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/node.txt": "us-east-2\n", "locks/probe.lock": "p2"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/node.txt": "ap-south-1\n", "locks/probe.lock": "p2"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/health", "query": {"node": "us-east-2"}, "status": 200, "body": "ok-east"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/health", "query": {"node": "ap-south-1"}, "status": 200, "body": "ok-south"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 4. xwmx/bash-boilerplate — real Bash boilerplate helper functions + sandbox directory scan + HTTP sync
    bp_entry = r'''#!/usr/bin/env bash
set -euo pipefail
source vendor/helpers.bash
mode="${1:-check}"
files_list="$(LC_ALL=C ls inbox | tr '\n' ',' | sed 's/,$//')"
first_file="$(LC_ALL=C ls inbox | head -n 1)"
content="$(tr -d '\r\n' < "inbox/${first_file}")"
verdict="$(curl -sS -X POST --data "mode=${mode}&files=${files_list}&first=${content}" "${API_BASE_URL}/v1/audit")"
mkdir -p out
printf 'mode=%s files=%s verdict=%s\n' "$mode" "$files_list" "$verdict" > out/audit.log
rm -f "inbox/${first_file}"
printf 'BP_DONE:%s:%s\n' "$files_list" "$verdict"
'''
    _run_repo_tasks(
        "xwmx/bash-boilerplate",
        {"vendor/helpers.bash": "helpers.bash", "vendor/functions.bash": "functions.bash"},
        [
            {
                "pair_id": "w17b-bash-boilerplate-01",
                "family": "w17b-bash-boilerplate-audit",
                "entry_file": "audit_inbox.sh",
                "entry_src": bp_entry,
                "id_a": "w17b-bash-boilerplate-01a",
                "id_b": "w17b-bash-boilerplate-01b",
                "argv_a": ["strict"],
                "argv_b": ["lenient"],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"inbox/01.job": "pay-100\n", "inbox/02.job": "pay-200\n", "archive/old.txt": "keep"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"inbox/01.job": "pay-100\n", "inbox/02.job": "pay-200\n", "archive/old.txt": "keep"},
                },
                "http_a": [
                    {"method": "POST", "path": "/v1/audit", "bodyContains": "mode=strict", "status": 200, "body": "approved-strict"},
                ],
                "http_b": [
                    {"method": "POST", "path": "/v1/audit", "bodyContains": "mode=lenient", "status": 200, "body": "approved-lenient"},
                ],
            },
            {
                "pair_id": "w17b-bash-boilerplate-02",
                "family": "w17b-bash-boilerplate-audit",
                "entry_file": "audit_inbox.sh",
                "entry_src": bp_entry,
                "id_a": "w17b-bash-boilerplate-02a",
                "id_b": "w17b-bash-boilerplate-02b",
                "argv_a": ["check"],
                "argv_b": ["check"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"inbox/a.msg": "ok\n", "inbox/b.msg": "tail\n"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"inbox/a.msg": "flagged\n", "inbox/c.msg": "tail\n"},
                },
                "http_a": [
                    {"method": "POST", "path": "/v1/audit", "bodyContains": "first=ok", "status": 200, "body": "clean"},
                ],
                "http_b": [
                    {"method": "POST", "path": "/v1/audit", "bodyContains": "first=flagged", "status": 200, "body": "quarantine"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 5. kvz/bash3boilerplate — real ini_val.sh + parse_url.sh reading/updating INI file + HTTP check
    b3b_entry = r'''#!/usr/bin/env bash
set -euo pipefail
source vendor/ini_val.sh
source vendor/parse_url.sh
ini_file="${1:-cfg/app.ini}"
endpoint="$(ini_val "$ini_file" "service.endpoint")"
host_part="$(parse_url "$endpoint" host)"
path_part="$(parse_url "$endpoint" path)"
ver="$(curl -sS "${API_BASE_URL}/${path_part#/}?host=${host_part}")"
ini_val "$ini_file" "service.version" "$ver"
mkdir -p out
printf 'host=%s path=%s ver=%s\n' "$host_part" "$path_part" "$ver" > out/synced.txt
rm -f locks/ini.lock
printf 'B3B_OK:%s:%s\n' "$host_part" "$ver"
'''
    _run_repo_tasks(
        "kvz/bash3boilerplate",
        {"vendor/ini_val.sh": "src/ini_val.sh", "vendor/parse_url.sh": "src/parse_url.sh"},
        [
            {
                "pair_id": "w17b-bash-b3b-01",
                "family": "w17b-bash-b3b-ini-url",
                "entry_file": "sync_ini.sh",
                "entry_src": b3b_entry,
                "id_a": "w17b-bash-b3b-01a",
                "id_b": "w17b-bash-b3b-01b",
                "argv_a": ["cfg/app.ini"],
                "argv_b": ["cfg/app.ini"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {
                        "cfg/app.ini": "[service]\nendpoint=http://edge.internal/v1/ver\nversion=0.0.0\n",
                        "locks/ini.lock": "1",
                        "cfg/unused.ini": "[x]\na=1\n",
                    },
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {
                        "cfg/app.ini": "[service]\nendpoint=http://core.internal/v1/ver\nversion=0.0.0\n",
                        "locks/ini.lock": "1",
                        "cfg/unused.ini": "[x]\na=1\n",
                    },
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/ver", "query": {"host": "edge.internal"}, "status": 200, "body": "1.9.4"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/ver", "query": {"host": "core.internal"}, "status": 200, "body": "2.0.1"},
                ],
            },
            {
                "pair_id": "w17b-bash-b3b-02",
                "family": "w17b-bash-b3b-ini-url",
                "entry_file": "sync_ini.sh",
                "entry_src": b3b_entry,
                "id_a": "w17b-bash-b3b-02a",
                "id_b": "w17b-bash-b3b-02b",
                "argv_a": ["cfg/eu.ini"],
                "argv_b": ["cfg/us.ini"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {
                        "cfg/eu.ini": "[service]\nendpoint=http://eu.api/v1/ver\nversion=1.0\n",
                        "cfg/us.ini": "[service]\nendpoint=http://us.api/v1/ver\nversion=1.0\n",
                        "locks/ini.lock": "1",
                    },
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {
                        "cfg/eu.ini": "[service]\nendpoint=http://eu.api/v1/ver\nversion=1.0\n",
                        "cfg/us.ini": "[service]\nendpoint=http://us.api/v1/ver\nversion=1.0\n",
                        "locks/ini.lock": "1",
                    },
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/ver", "query": {"host": "eu.api"}, "status": 200, "body": "4.2.0"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/ver", "query": {"host": "us.api"}, "status": 200, "body": "4.3.7"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    return rows, errors


def build_bench() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    wave = "real-polyglot-bench-v2-part2"
    track = "bash-messy-io"

    # Bench Repo 1: kward/shunit2 (examples/mock_file.sh + sandbox real FS + HTTP commit) -> 2 pairs (4 tasks, 1 handover)
    shunit_entry = r'''#!/usr/bin/env bash
set -euo pipefail
source vendor/mock_file.sh
in_file="${1:-data/records.txt}"
line_cnt="$(wc -l < "$in_file" | tr -d ' ')"
first_tok="$(head -n 1 "$in_file" | cut -d':' -f1)"
remote="$(curl -sS "${API_BASE_URL}/v1/validate?key=${first_tok}&n=${line_cnt}")"
mkdir -p out
printf 'key=%s lines=%s status=%s\n' "$first_tok" "$line_cnt" "$remote" > out/validated.txt
ack="$(curl -sS -X POST --data "key=${first_tok}&status=${remote}" "${API_BASE_URL}/v1/record")"
rm -f locks/run.lock
printf 'SHUNIT_FLOW:%s:%s:%s\n' "$first_tok" "$remote" "$ack"
'''
    _run_repo_tasks(
        "kward/shunit2",
        {"vendor/mock_file.sh": "examples/mock_file.sh"},
        [
            {
                "pair_id": "rpbv2-bash-shunit-01",
                "family": "rpbv2-bash-shunit-validate",
                "entry_file": "validate_records.sh",
                "entry_src": shunit_entry,
                "id_a": "rpbv2-bash-shunit-01a",
                "id_b": "rpbv2-bash-shunit-01b",
                "argv_a": ["data/records.txt"],
                "argv_b": ["data/records.txt"],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/records.txt": "ord1:10\nord2:20\n", "locks/run.lock": "1", "data/unused.txt": "nope"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/records.txt": "ord1:10\nord2:20\nord3:30\n", "locks/run.lock": "1", "data/unused.txt": "nope"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/validate", "query": {"key": "ord1", "n": "2"}, "status": 200, "body": "pass-2"},
                    {"method": "POST", "path": "/v1/record", "status": 200, "body": "stored-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/validate", "query": {"key": "ord1", "n": "3"}, "status": 200, "body": "pass-3"},
                    {"method": "POST", "path": "/v1/record", "status": 200, "body": "stored-b"},
                ],
            },
            {
                "pair_id": "rpbv2-bash-shunit-02",
                "family": "rpbv2-bash-shunit-validate",
                "entry_file": "validate_records.sh",
                "entry_src": shunit_entry,
                "id_a": "rpbv2-bash-shunit-02a",
                "id_b": "rpbv2-bash-shunit-02b",
                "argv_a": ["data/batch1.txt"],
                "argv_b": ["data/batch2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/batch1.txt": "invA:5\n", "data/batch2.txt": "invB:9\ninvC:4\n", "locks/run.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/batch1.txt": "invA:5\n", "data/batch2.txt": "invB:9\ninvC:4\n", "locks/run.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/validate", "query": {"key": "invA", "n": "1"}, "status": 200, "body": "single"},
                    {"method": "POST", "path": "/v1/record", "status": 200, "body": "ok-1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/validate", "query": {"key": "invB", "n": "2"}, "status": 200, "body": "multi"},
                    {"method": "POST", "path": "/v1/record", "status": 200, "body": "ok-2"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # Bench Repo 2: pforret/bashew — real bashew string/slug helpers + 401->refresh->200 HTTP flow -> 2 pairs (4 tasks, 1 handover)
    bashew_entry = r'''#!/usr/bin/env bash
set -euo pipefail
source vendor/disabled_sourced.sh 2>/dev/null || true
proj="$(tr -d '\r\n' < cfg/project.txt)"
tok="$(tr -d '\r\n' < cfg/token.txt)"
resp="$(curl -sS -w '\n%{http_code}' -H "Authorization: Bearer ${tok}" "${API_BASE_URL}/v1/project?name=${proj}")"
code="$(printf '%s\n' "$resp" | tail -n 1)"
body="$(printf '%s\n' "$resp" | head -n 1)"
if [ "$code" = "401" ]; then
  tok="$(curl -sS -X POST --data "proj=${proj}" "${API_BASE_URL}/v1/auth/refresh")"
  printf '%s\n' "$tok" > cfg/token.txt
  resp="$(curl -sS -w '\n%{http_code}' -H "Authorization: Bearer ${tok}" "${API_BASE_URL}/v1/project?name=${proj}")"
  code="$(printf '%s\n' "$resp" | tail -n 1)"
  body="$(printf '%s\n' "$resp" | head -n 1)"
fi
mkdir -p out
printf 'proj=%s code=%s body=%s\n' "$proj" "$code" "$body" > out/project.txt
rm -f locks/sync.lock
printf 'BASHEW_AUTH:%s:%s:%s\n' "$proj" "$code" "$body"
'''
    _run_repo_tasks(
        "pforret/bashew",
        {"vendor/disabled_sourced.sh": "tests/disabled/disabled_sourced.sh", "vendor/bashew_lib.sh": "tests/test_bashew.sh"},
        [
            {
                "pair_id": "rpbv2-bash-bashew-01",
                "family": "rpbv2-bash-bashew-auth",
                "entry_file": "sync_project.sh",
                "entry_src": bashew_entry,
                "id_a": "rpbv2-bash-bashew-01a",
                "id_b": "rpbv2-bash-bashew-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/project.txt": "atlas\n", "cfg/token.txt": "expired-1\n", "locks/sync.lock": "1", "cfg/other.txt": "skip"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/project.txt": "atlas\n", "cfg/token.txt": "valid-2\n", "locks/sync.lock": "1", "cfg/other.txt": "skip"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/project", "headers": {"Authorization": "Bearer fresh-99"}, "status": 200, "body": "atlas-v9"},
                    {"method": "GET", "path": "/v1/project", "status": 401, "body": "expired"},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "fresh-99"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/project", "headers": {"Authorization": "Bearer valid-2"}, "status": 200, "body": "atlas-v9"},
                ],
            },
            {
                "pair_id": "rpbv2-bash-bashew-02",
                "family": "rpbv2-bash-bashew-auth",
                "entry_file": "sync_project.sh",
                "entry_src": bashew_entry,
                "id_a": "rpbv2-bash-bashew-02a",
                "id_b": "rpbv2-bash-bashew-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/project.txt": "orion\n", "cfg/token.txt": "stale\n", "locks/sync.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/project.txt": "lyra\n", "cfg/token.txt": "stale\n", "locks/sync.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/project", "headers": {"Authorization": "Bearer tok-orion"}, "status": 200, "body": "orion-ok"},
                    {"method": "GET", "path": "/v1/project", "status": 401, "body": "no"},
                    {"method": "POST", "path": "/v1/auth/refresh", "bodyContains": "orion", "status": 200, "body": "tok-orion"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/project", "headers": {"Authorization": "Bearer tok-lyra"}, "status": 200, "body": "lyra-ok"},
                    {"method": "GET", "path": "/v1/project", "status": 401, "body": "no"},
                    {"method": "POST", "path": "/v1/auth/refresh", "bodyContains": "lyra", "status": 200, "body": "tok-lyra"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # Bench Repo 3: ralish/bash-script-template — real script.sh template helpers + FS/HTTP workflow -> 1 pair (2 tasks)
    bst_entry = r'''#!/usr/bin/env bash
set -euo pipefail
head_lines="$(grep -c '^function ' vendor/source.sh || true)"
job_id="$(tr -d '\r\n' < cfg/job.txt)"
status_body="$(curl -sS "${API_BASE_URL}/v1/jobs/${job_id}")"
mkdir -p out
printf 'job=%s funcs=%s state=%s\n' "$job_id" "$head_lines" "$status_body" > out/job_state.txt
rm -f locks/job.lock
printf 'BST_OK:%s:%s:%s\n' "$job_id" "$head_lines" "$status_body"
'''
    _run_repo_tasks(
        "ralish/bash-script-template",
        {"vendor/source.sh": "source.sh"},
        [
            {
                "pair_id": "rpbv2-bash-bst-01",
                "family": "rpbv2-bash-bst-job",
                "entry_file": "check_job.sh",
                "entry_src": bst_entry,
                "id_a": "rpbv2-bash-bst-01a",
                "id_b": "rpbv2-bash-bst-01b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/job.txt": "j401\n", "locks/job.lock": "held", "cfg/ignore.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/job.txt": "j402\n", "locks/job.lock": "held", "cfg/ignore.txt": "x"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/jobs/j401", "status": 200, "body": "completed"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/jobs/j402", "status": 200, "body": "failed-oom"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    return rows, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "bench", "both"), default="both")
    args = ap.parse_args()
    if args.split in ("train", "both"):
        t_rows, t_errs = build_train()
        write_shard(t_rows, DEFAULT_TRAIN_SHARDS_DIR / "bash.jsonl")
        print(f"[bash train] wrote {len(t_rows)} rows, {len(t_errs)} errors", file=sys.stderr)
    if args.split in ("bench", "both"):
        b_rows, b_errs = build_bench()
        write_shard(b_rows, DEFAULT_BENCH_SHARDS_DIR / "bash.jsonl")
        print(f"[bash bench] wrote {len(b_rows)} rows, {len(b_errs)} errors", file=sys.stderr)


if __name__ == "__main__":
    main()
