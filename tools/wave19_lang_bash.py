#!/usr/bin/env python3
"""Wave 19 — Real-OSS Bash Bottleneck Scaling Builder (`strace -f` + `_RecordingHttpProxy`).

8 brand-new disjoint GitHub OSS Bash repos x 4 tasks (2 divergent causal pairs) = 32 tasks,
16 divergent pairs, 8 live `context.handover` trajectories:
  1. fsaintjacques/semver-tool   (Bash SemVer 2.0 CLI comparator & bumper)
  2. jasperes/bash-yaml          (pure-Bash YAML config parser)
  3. rudimeier/bash_ini_parser   (pure-Bash INI config parser)
  4. bats-core/bats-support      (multi-file Bash KV/output formatting & error library)
  5. labbots/bash-utility        (multi-file Bash array/file/check utility library)
  6. cloudflare/semver_bash      (Cloudflare pure-Bash SemVer parser & comparator)
  7. kward/shflags               (pure-Bash command-line flags parser library)
  8. mrbaseman/parse_yaml        (pure-Bash hierarchical YAML parser)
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

BASH_HTTP_HELPER = r'''#!/usr/bin/env bash
http_get_retry() {
  local base="$1" path="$2" token="$3" max_tries="${4:-2}"
  local tries=0 code="000" body="" raw=""
  while [ "$tries" -lt "$max_tries" ]; do
    tries=$((tries + 1))
    if [ -n "$token" ]; then
      raw="$(curl -sS -w $'\n%{http_code}' -H "Authorization: Bearer ${token}" "${base}${path}")"
    else
      raw="$(curl -sS -w $'\n%{http_code}' "${base}${path}")"
    fi
    code="${raw##*$'\n'}"
    body="${raw%$'\n'*}"
    if [ "$code" != "503" ] && [ "$code" != "429" ]; then
      break
    fi
  done
  HTTP_CODE="$code"
  HTTP_BODY="$body"
  HTTP_TRIES="$tries"
}

http_get_refresh() {
  local base="$1" path="$2" token="$3"
  local raw code body rf_raw rf_code rf_body refreshed=0
  raw="$(curl -sS -w $'\n%{http_code}' -H "Authorization: Bearer ${token}" "${base}${path}")"
  code="${raw##*$'\n'}"
  body="${raw%$'\n'*}"
  if [ "$code" = "401" ]; then
    rf_raw="$(curl -sS -w $'\n%{http_code}' -X POST -H 'Content-Type: text/plain' --data "token=${token}" "${base}/v1/auth/refresh")"
    rf_code="${rf_raw##*$'\n'}"
    rf_body="${rf_raw%$'\n'*}"
    if [ "$rf_code" = "200" ]; then
      token="$(printf '%s' "$rf_body" | tr -d '\r\n')"
      refreshed=1
      raw="$(curl -sS -w $'\n%{http_code}' -H "Authorization: Bearer ${token}" "${base}${path}")"
      code="${raw##*$'\n'}"
      body="${raw%$'\n'*}"
    fi
  fi
  HTTP_CODE="$code"
  HTTP_BODY="$body"
  HTTP_TOKEN="$token"
  HTTP_REFRESHED="$refreshed"
}

http_post_text() {
  local base="$1" path="$2" token="$3" payload="$4"
  if [ -n "$token" ]; then
    curl -sS -X POST -H 'Content-Type: text/plain' -H "Authorization: Bearer ${token}" --data "$payload" "${base}${path}"
  else
    curl -sS -X POST -H 'Content-Type: text/plain' --data "$payload" "${base}${path}"
  fi
}
'''


def _mk_bash_task(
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
        "language": "bash",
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
    track = "wave19-bash-real-io"
    try:
        with clone_oss_repo(repo) as (rdir, oss_meta):
            vendored = read_oss_files(rdir, file_map)
            oss_files = list(file_map.values())
            for spec in pair_specs:
                files = {
                    **vendored,
                    "lib/http.sh": BASH_HTTP_HELPER,
                    spec["entry_file"]: spec["entry_src"],
                }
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
                        wave=WAVE19_NAME,
                        track=track,
                        handover_a=spec.get("handover_a", False),
                        handover_b=spec.get("handover_b", False),
                    )
                    rows.extend(pair_rows)
                    print(f"[wave19/bash] OK {spec['pair_id']} ({repo})", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append({"repo": repo, "pair_id": spec["pair_id"], "error": str(exc)[:300]})
                    print(f"[wave19/bash] FAIL {spec['pair_id']}: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:300]})
        print(f"[wave19/bash] CLONE FAIL {repo}: {exc}", file=sys.stderr, flush=True)


def build_all() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    # 1. fsaintjacques/semver-tool — SemVer bump & compare against HTTP min version + retry + unlink
    semver_tool_entry = r'''#!/usr/bin/env bash
set -euo pipefail
source lib/http.sh
cfg_path="${1:-cfg/ver.txt}"
bump_part="${2:-minor}"
cur_ver="$(tr -d '\r\n' < "$cfg_path")"
next_ver="$(bash vendor/semver bump "$bump_part" "$cur_ver")"

http_get_retry "$API_BASE_URL" "/v1/min-version" "${API_TOKEN:-sv}" 3
min_ver="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"
cmp_res="$(bash vendor/semver compare "$next_ver" "$min_ver")"
status="OK"
if [ "$cmp_res" = "-1" ]; then
  status="TOO_OLD"
fi

printf 'cur=%s next=%s min=%s status=%s tries=%s\n' "$cur_ver" "$next_ver" "$min_ver" "$status" "$HTTP_TRIES" > release_ver.txt
ack="$(http_post_text "$API_BASE_URL" "/v1/release-check" "${API_TOKEN:-sv}" "next=${next_ver}&status=${status}")"
rm -f ver.lock
printf 'SEMVER_TOOL:%s:%s:%s:%s\n' "$next_ver" "$status" "$HTTP_TRIES" "$ack"
'''
    _run_repo_tasks(
        "fsaintjacques/semver-tool",
        {"vendor/semver": "src/semver"},
        [
            {
                "pair_id": "w19-bash-semvertool-p1",
                "family": "w19-bash-semvertool",
                "entry_file": "main.sh",
                "entry_src": semver_tool_entry,
                "id_a": "w19-bash-semvertool-p1a",
                "id_b": "w19-bash-semvertool-p1b",
                "argv_a": ["cfg/ver.txt", "minor"],
                "argv_b": ["cfg/ver.txt", "patch"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "st1"},
                    "fs": {"cfg/ver.txt": "1.4.2\n", "ver.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "st1"},
                    "fs": {"cfg/ver.txt": "1.4.2\n", "ver.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/min-version", "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "1.5.0"},
                    ]},
                    {"method": "POST", "path": "/v1/release-check", "status": 200, "body": "approved"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/min-version", "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "1.5.0"},
                    ]},
                    {"method": "POST", "path": "/v1/release-check", "status": 200, "body": "blocked"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-bash-semvertool-p2",
                "family": "w19-bash-semvertool",
                "entry_file": "main.sh",
                "entry_src": semver_tool_entry,
                "id_a": "w19-bash-semvertool-p2a",
                "id_b": "w19-bash-semvertool-p2b",
                "argv_a": ["cfg/v2.txt", "major"],
                "argv_b": ["cfg/v2.txt", "minor"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "st2"},
                    "fs": {"cfg/v2.txt": "2.1.0\n", "ver.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "st2"},
                    "fs": {"cfg/v2.txt": "2.1.0\n", "ver.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/min-version", "status": 200, "body": "3.0.0"},
                    {"method": "POST", "path": "/v1/release-check", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/min-version", "status": 200, "body": "3.0.0"},
                    {"method": "POST", "path": "/v1/release-check", "status": 200, "body": "ok-b"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 2. jasperes/bash-yaml — parse sandbox YAML + HTTP 401 refresh + write env report + POST
    bash_yaml_entry = r'''#!/usr/bin/env bash
set -eo pipefail
source lib/http.sh
source vendor/yaml.sh
cfg_path="${1:-cfg/deploy.yml}"
eval "$(parse_yaml "$cfg_path" "cfg_")"

http_get_refresh "$API_BASE_URL" "/v1/replicas?app=${cfg_app_name}" "${API_TOKEN:-by}"
rep="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"
total_mem=$(( cfg_app_mem_mb * rep ))

printf 'app=%s rep=%s total_mem=%s refreshed=%s\n' "$cfg_app_name" "$rep" "$total_mem" "$HTTP_REFRESHED" > deploy_plan.txt
ack="$(http_post_text "$API_BASE_URL" "/v1/deploy-plan" "$HTTP_TOKEN" "app=${cfg_app_name}&mem=${total_mem}")"
rm -f deploy.lock
printf 'BASH_YAML:%s:%s:%s:%s\n' "$cfg_app_name" "$total_mem" "$HTTP_REFRESHED" "$ack"
'''
    _run_repo_tasks(
        "jasperes/bash-yaml",
        {"vendor/yaml.sh": "script/yaml.sh"},
        [
            {
                "pair_id": "w19-bash-yaml-p1",
                "family": "w19-bash-yaml",
                "entry_file": "main.sh",
                "entry_src": bash_yaml_entry,
                "id_a": "w19-bash-yaml-p1a",
                "id_b": "w19-bash-yaml-p1b",
                "argv_a": ["cfg/deploy.yml"],
                "argv_b": ["cfg/deploy.yml"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "y-old"},
                    "fs": {"cfg/deploy.yml": "app:\n  name: billing\n  mem_mb: 256\n", "deploy.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "y-old"},
                    "fs": {"cfg/deploy.yml": "app:\n  name: billing\n  mem_mb: 512\n", "deploy.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/replicas", "query": {"app": "billing"}, "responses": [
                        {"status": 401, "body": "expired"},
                        {"status": 200, "body": "3"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "y-new"},
                    {"method": "POST", "path": "/v1/deploy-plan", "status": 200, "body": "queued"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/replicas", "query": {"app": "billing"}, "responses": [
                        {"status": 401, "body": "expired"},
                        {"status": 200, "body": "3"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "y-new"},
                    {"method": "POST", "path": "/v1/deploy-plan", "status": 200, "body": "queued"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-bash-yaml-p2",
                "family": "w19-bash-yaml",
                "entry_file": "main.sh",
                "entry_src": bash_yaml_entry,
                "id_a": "w19-bash-yaml-p2a",
                "id_b": "w19-bash-yaml-p2b",
                "argv_a": ["cfg/d2.yml"],
                "argv_b": ["cfg/d2.yml"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "y-ok"},
                    "fs": {"cfg/d2.yml": "app:\n  name: search\n  mem_mb: 128\n", "deploy.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "y-ok"},
                    "fs": {"cfg/d2.yml": "app:\n  name: search\n  mem_mb: 128\n", "deploy.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/replicas", "query": {"app": "search"}, "status": 200, "body": "2"},
                    {"method": "POST", "path": "/v1/deploy-plan", "status": 200, "body": "ok-2"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/replicas", "query": {"app": "search"}, "status": 200, "body": "5"},
                    {"method": "POST", "path": "/v1/deploy-plan", "status": 200, "body": "ok-5"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 3. rudimeier/bash_ini_parser — parse INI section + HTTP retry + write summary + unlink
    ini_entry = r'''#!/usr/bin/env bash
set -eo pipefail
source lib/http.sh
source vendor/read_ini.sh
cfg_path="${1:-cfg/db.ini}"
set +e
read_ini "$cfg_path" database
set -e

http_get_retry "$API_BASE_URL" "/v1/db-pool?host=${INI__database__host}" "${API_TOKEN:-ini}" 2
bonus="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"
pool=$(( INI__database__pool + bonus ))

printf 'host=%s port=%s pool=%s tries=%s\n' "$INI__database__host" "$INI__database__port" "$pool" "$HTTP_TRIES" > db_resolved.txt
ack="$(http_post_text "$API_BASE_URL" "/v1/db-apply" "${API_TOKEN:-ini}" "host=${INI__database__host}&pool=${pool}")"
rm -f db.lock
printf 'BASH_INI:%s:%s:%s:%s\n' "$INI__database__host" "$pool" "$HTTP_TRIES" "$ack"
'''
    _run_repo_tasks(
        "rudimeier/bash_ini_parser",
        {"vendor/read_ini.sh": "read_ini.sh"},
        [
            {
                "pair_id": "w19-bash-ini-p1",
                "family": "w19-bash-ini",
                "entry_file": "main.sh",
                "entry_src": ini_entry,
                "id_a": "w19-bash-ini-p1a",
                "id_b": "w19-bash-ini-p1b",
                "argv_a": ["cfg/db.ini"],
                "argv_b": ["cfg/db.ini"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "i1"},
                    "fs": {"cfg/db.ini": "[database]\nhost=pg-primary\nport=5432\npool=10\n", "db.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "i1"},
                    "fs": {"cfg/db.ini": "[database]\nhost=pg-primary\nport=5432\npool=25\n", "db.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/db-pool", "query": {"host": "pg-primary"}, "responses": [
                        {"status": 429, "body": "slow"},
                        {"status": 200, "body": "5"},
                    ]},
                    {"method": "POST", "path": "/v1/db-apply", "status": 200, "body": "applied"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/db-pool", "query": {"host": "pg-primary"}, "responses": [
                        {"status": 429, "body": "slow"},
                        {"status": 200, "body": "5"},
                    ]},
                    {"method": "POST", "path": "/v1/db-apply", "status": 200, "body": "applied"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-bash-ini-p2",
                "family": "w19-bash-ini",
                "entry_file": "main.sh",
                "entry_src": ini_entry,
                "id_a": "w19-bash-ini-p2a",
                "id_b": "w19-bash-ini-p2b",
                "argv_a": ["cfg/db2.ini"],
                "argv_b": ["cfg/db2.ini"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "i2"},
                    "fs": {"cfg/db2.ini": "[database]\nhost=pg-replica\nport=5433\npool=8\n", "db.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "i2"},
                    "fs": {"cfg/db2.ini": "[database]\nhost=pg-replica\nport=5433\npool=8\n", "db.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/db-pool", "query": {"host": "pg-replica"}, "status": 200, "body": "4"},
                    {"method": "POST", "path": "/v1/db-apply", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/db-pool", "query": {"host": "pg-replica"}, "status": 200, "body": "12"},
                    {"method": "POST", "path": "/v1/db-apply", "status": 200, "body": "ok-b"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 4. bats-core/bats-support — multi-file Bash KV formatter + HTTP health check + FS write
    bats_entry = r'''#!/usr/bin/env bash
set -eo pipefail
source lib/http.sh
source vendor/output.bash
source vendor/lang.bash
source vendor/error.bash

cfg_path="${1:-cfg/check.txt}"
svc="$(tr -d '\r\n' < "$cfg_path")"
http_get_refresh "$API_BASE_URL" "/v1/health?svc=${svc}" "${API_TOKEN:-bt}"
state="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"

width="$(batslib_get_max_single_line_key_width service "$svc" status "$state")"
formatted="$(batslib_print_kv_single "$width" service "$svc" status "$state" | batslib_decorate "AUDIT")"
printf '%s\n' "$formatted" > audit_box.txt
lines="$(batslib_count_lines "$formatted")"
ack="$(http_post_text "$API_BASE_URL" "/v1/audit-box" "$HTTP_TOKEN" "svc=${svc}&lines=${lines}&refreshed=${HTTP_REFRESHED}")"
rm -f audit.lock
printf 'BATS_SUPPORT:%s:%s:%s:%s\n' "$svc" "$state" "$lines" "$ack"
'''
    _run_repo_tasks(
        "bats-core/bats-support",
        {
            "vendor/output.bash": "src/output.bash",
            "vendor/lang.bash": "src/lang.bash",
            "vendor/error.bash": "src/error.bash",
        },
        [
            {
                "pair_id": "w19-bash-batssupport-p1",
                "family": "w19-bash-batssupport",
                "entry_file": "main.sh",
                "entry_src": bats_entry,
                "id_a": "w19-bash-batssupport-p1a",
                "id_b": "w19-bash-batssupport-p1b",
                "argv_a": ["cfg/check.txt"],
                "argv_b": ["cfg/check.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "b-old"},
                    "fs": {"cfg/check.txt": "payments\n", "audit.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "b-old"},
                    "fs": {"cfg/check.txt": "ledger\n", "audit.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/health", "query": {"svc": "payments"}, "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "GREEN"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "b-new"},
                    {"method": "POST", "path": "/v1/audit-box", "status": 200, "body": "stored-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/health", "query": {"svc": "ledger"}, "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "AMBER"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "b-new"},
                    {"method": "POST", "path": "/v1/audit-box", "status": 200, "body": "stored-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-bash-batssupport-p2",
                "family": "w19-bash-batssupport",
                "entry_file": "main.sh",
                "entry_src": bats_entry,
                "id_a": "w19-bash-batssupport-p2a",
                "id_b": "w19-bash-batssupport-p2b",
                "argv_a": ["cfg/c2.txt"],
                "argv_b": ["cfg/c2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "b-ok"},
                    "fs": {"cfg/c2.txt": "gateway\n", "audit.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "b-ok"},
                    "fs": {"cfg/c2.txt": "gateway\n", "audit.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/health", "query": {"svc": "gateway"}, "status": 200, "body": "UP"},
                    {"method": "POST", "path": "/v1/audit-box", "status": 200, "body": "ok-up"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/health", "query": {"svc": "gateway"}, "status": 200, "body": "DEGRADED"},
                    {"method": "POST", "path": "/v1/audit-box", "status": 200, "body": "ok-deg"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 5. labbots/bash-utility — multi-file array dedupe/sort/join + file helpers + HTTP sync
    butil_entry = r'''#!/usr/bin/env bash
set -euo pipefail
source lib/http.sh
source vendor/array.sh
source vendor/file.sh

in_path="${1:-cfg/tags.txt}"
ext="$(file::extension "$in_path")"
mapfile -t raw_tags < "$in_path"

http_get_retry "$API_BASE_URL" "/v1/extra-tag" "${API_TOKEN:-bu}" 2
extra="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"
raw_tags+=("$extra")

mapfile -t unique_tags < <(array::dedupe "${raw_tags[@]}")
mapfile -t sorted_tags < <(array::sort "${unique_tags[@]}")
joined="$(array::join "," "${sorted_tags[@]}")"

printf 'ext=%s count=%s tags=%s\n' "$ext" "${#sorted_tags[@]}" "$joined" > tags_out.txt
ack="$(http_post_text "$API_BASE_URL" "/v1/tags-sync" "${API_TOKEN:-bu}" "tags=${joined}")"
rm -f tags.lock
printf 'BASH_UTIL:%s:%s:%s:%s\n' "$ext" "${#sorted_tags[@]}" "$joined" "$ack"
'''
    _run_repo_tasks(
        "labbots/bash-utility",
        {
            "vendor/array.sh": "src/array.sh",
            "vendor/file.sh": "src/file.sh",
            "vendor/check.sh": "src/check.sh",
        },
        [
            {
                "pair_id": "w19-bash-utility-p1",
                "family": "w19-bash-utility",
                "entry_file": "main.sh",
                "entry_src": butil_entry,
                "id_a": "w19-bash-utility-p1a",
                "id_b": "w19-bash-utility-p1b",
                "argv_a": ["cfg/tags.txt"],
                "argv_b": ["cfg/tags.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "u1"},
                    "fs": {"cfg/tags.txt": "zeta\nalpha\nalpha\n", "tags.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "u1"},
                    "fs": {"cfg/tags.txt": "zeta\nalpha\nbeta\n", "tags.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/extra-tag", "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "gamma"},
                    ]},
                    {"method": "POST", "path": "/v1/tags-sync", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/extra-tag", "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "gamma"},
                    ]},
                    {"method": "POST", "path": "/v1/tags-sync", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-bash-utility-p2",
                "family": "w19-bash-utility",
                "entry_file": "main.sh",
                "entry_src": butil_entry,
                "id_a": "w19-bash-utility-p2a",
                "id_b": "w19-bash-utility-p2b",
                "argv_a": ["cfg/t2.list"],
                "argv_b": ["cfg/t2.list"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "u2"},
                    "fs": {"cfg/t2.list": "core\nedge\n", "tags.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "u2"},
                    "fs": {"cfg/t2.list": "core\nedge\n", "tags.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/extra-tag", "status": 200, "body": "edge"},
                    {"method": "POST", "path": "/v1/tags-sync", "status": 200, "body": "s-2"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/extra-tag", "status": 200, "body": "mesh"},
                    {"method": "POST", "path": "/v1/tags-sync", "status": 200, "body": "s-3"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 6. cloudflare/semver_bash — parse & compare local vs HTTP target version
    cf_semver_entry = r'''#!/usr/bin/env bash
set -euo pipefail
source lib/http.sh
source vendor/semver.sh

cfg_path="${1:-cfg/current.txt}"
cur="$(tr -d '\r\n' < "$cfg_path")"
http_get_refresh "$API_BASE_URL" "/v1/target-ver" "${API_TOKEN:-cf}"
tgt="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"

MAJOR=0; MINOR=0; PATCH=0; SPECIAL=""
semverParseInto "$cur" MAJOR MINOR PATCH SPECIAL

verdict="EQUAL"
if semverLT "$cur" "$tgt"; then
  verdict="UPGRADE"
elif semverGT "$cur" "$tgt"; then
  verdict="AHEAD"
fi

printf 'cur=%s tgt=%s major=%s verdict=%s refreshed=%s\n' "$cur" "$tgt" "$MAJOR" "$verdict" "$HTTP_REFRESHED" > upgrade.txt
ack="$(http_post_text "$API_BASE_URL" "/v1/upgrade-plan" "$HTTP_TOKEN" "verdict=${verdict}&major=${MAJOR}")"
rm -f upgrade.lock
printf 'CF_SEMVER:%s:%s:%s:%s\n' "$verdict" "$MAJOR" "$HTTP_REFRESHED" "$ack"
'''
    _run_repo_tasks(
        "cloudflare/semver_bash",
        {"vendor/semver.sh": "semver.sh"},
        [
            {
                "pair_id": "w19-bash-cfsemver-p1",
                "family": "w19-bash-cfsemver",
                "entry_file": "main.sh",
                "entry_src": cf_semver_entry,
                "id_a": "w19-bash-cfsemver-p1a",
                "id_b": "w19-bash-cfsemver-p1b",
                "argv_a": ["cfg/current.txt"],
                "argv_b": ["cfg/current.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "cf-old"},
                    "fs": {"cfg/current.txt": "1.8.0\n", "upgrade.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "cf-old"},
                    "fs": {"cfg/current.txt": "2.1.0\n", "upgrade.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/target-ver", "responses": [
                        {"status": 401, "body": "exp"},
                        {"status": 200, "body": "2.0.0"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "cf-new"},
                    {"method": "POST", "path": "/v1/upgrade-plan", "status": 200, "body": "plan-up"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/target-ver", "responses": [
                        {"status": 401, "body": "exp"},
                        {"status": 200, "body": "2.0.0"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "cf-new"},
                    {"method": "POST", "path": "/v1/upgrade-plan", "status": 200, "body": "plan-ahead"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-bash-cfsemver-p2",
                "family": "w19-bash-cfsemver",
                "entry_file": "main.sh",
                "entry_src": cf_semver_entry,
                "id_a": "w19-bash-cfsemver-p2a",
                "id_b": "w19-bash-cfsemver-p2b",
                "argv_a": ["cfg/c2.txt"],
                "argv_b": ["cfg/c2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "cf-ok"},
                    "fs": {"cfg/c2.txt": "3.2.1\n", "upgrade.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "cf-ok"},
                    "fs": {"cfg/c2.txt": "3.2.1\n", "upgrade.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/target-ver", "status": 200, "body": "3.2.1"},
                    {"method": "POST", "path": "/v1/upgrade-plan", "status": 200, "body": "noop"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/target-ver", "status": 200, "body": "3.3.0"},
                    {"method": "POST", "path": "/v1/upgrade-plan", "status": 200, "body": "bump"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 7. kward/shflags — parse CLI flags via real shflags + read sandbox file + HTTP retry + POST
    shflags_entry = r'''#!/usr/bin/env bash
set -euo pipefail
source lib/http.sh
source vendor/shflags

DEFINE_string 'env' 'dev' 'target environment' 'e'
DEFINE_integer 'scale' 2 'multiplier' 's'
DEFINE_string 'file' 'cfg/base.txt' 'input file' 'f'
FLAGS "$@" || exit $?
eval set -- "${FLAGS_ARGV}"

base_val="$(tr -d '\r\n' < "$FLAGS_file")"
http_get_retry "$API_BASE_URL" "/v1/offset?env=${FLAGS_env}" "${API_TOKEN:-sf}" 2
offset="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"
result=$(( base_val * FLAGS_scale + offset ))

printf 'env=%s scale=%s result=%s tries=%s\n' "$FLAGS_env" "$FLAGS_scale" "$result" "$HTTP_TRIES" > shflags_out.txt
ack="$(http_post_text "$API_BASE_URL" "/v1/flags-report" "${API_TOKEN:-sf}" "env=${FLAGS_env}&result=${result}")"
rm -f flags.lock
printf 'SHFLAGS:%s:%s:%s:%s\n' "$FLAGS_env" "$result" "$HTTP_TRIES" "$ack"
'''
    _run_repo_tasks(
        "kward/shflags",
        {"vendor/shflags": "shflags"},
        [
            {
                "pair_id": "w19-bash-shflags-p1",
                "family": "w19-bash-shflags",
                "entry_file": "main.sh",
                "entry_src": shflags_entry,
                "id_a": "w19-bash-shflags-p1a",
                "id_b": "w19-bash-shflags-p1b",
                "argv_a": ["--env", "prod", "--scale", "4", "--file", "cfg/base.txt"],
                "argv_b": ["--env", "staging", "--scale", "2", "--file", "cfg/base.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sf1"},
                    "fs": {"cfg/base.txt": "15\n", "flags.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sf1"},
                    "fs": {"cfg/base.txt": "15\n", "flags.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/offset", "query": {"env": "prod"}, "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "10"},
                    ]},
                    {"method": "POST", "path": "/v1/flags-report", "status": 200, "body": "ok-prod"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/offset", "query": {"env": "staging"}, "status": 200, "body": "3"},
                    {"method": "POST", "path": "/v1/flags-report", "status": 200, "body": "ok-stg"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-bash-shflags-p2",
                "family": "w19-bash-shflags",
                "entry_file": "main.sh",
                "entry_src": shflags_entry,
                "id_a": "w19-bash-shflags-p2a",
                "id_b": "w19-bash-shflags-p2b",
                "argv_a": ["-e", "eu", "-s", "3", "-f", "cfg/b2.txt"],
                "argv_b": ["-e", "eu", "-s", "5", "-f", "cfg/b2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sf2"},
                    "fs": {"cfg/b2.txt": "20\n", "flags.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sf2"},
                    "fs": {"cfg/b2.txt": "20\n", "flags.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/offset", "query": {"env": "eu"}, "status": 200, "body": "7"},
                    {"method": "POST", "path": "/v1/flags-report", "status": 200, "body": "r-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/offset", "query": {"env": "eu"}, "status": 200, "body": "7"},
                    {"method": "POST", "path": "/v1/flags-report", "status": 200, "body": "r-b"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 8. mrbaseman/parse_yaml — parse nested YAML service spec + HTTP 401 refresh + write output
    pyaml_entry = r'''#!/usr/bin/env bash
set -euo pipefail
source lib/http.sh
source vendor/parse_yaml.sh
cfg_path="${1:-cfg/cluster.yml}"
eval "$(parse_yaml "$cfg_path" "cl_")"

http_get_refresh "$API_BASE_URL" "/v1/cluster-cap?name=${cl_cluster_name}" "${API_TOKEN:-py}"
cap="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"
headroom=$(( cap - cl_cluster_nodes ))

printf 'cluster=%s nodes=%s cap=%s headroom=%s refreshed=%s\n' "$cl_cluster_name" "$cl_cluster_nodes" "$cap" "$headroom" "$HTTP_REFRESHED" > cluster_cap.txt
ack="$(http_post_text "$API_BASE_URL" "/v1/cluster-audit" "$HTTP_TOKEN" "cluster=${cl_cluster_name}&headroom=${headroom}")"
rm -f cluster.lock
printf 'PARSE_YAML:%s:%s:%s:%s\n' "$cl_cluster_name" "$headroom" "$HTTP_REFRESHED" "$ack"
'''
    _run_repo_tasks(
        "mrbaseman/parse_yaml",
        {"vendor/parse_yaml.sh": "src/parse_yaml.sh"},
        [
            {
                "pair_id": "w19-bash-parseyaml-p1",
                "family": "w19-bash-parseyaml",
                "entry_file": "main.sh",
                "entry_src": pyaml_entry,
                "id_a": "w19-bash-parseyaml-p1a",
                "id_b": "w19-bash-parseyaml-p1b",
                "argv_a": ["cfg/cluster.yml"],
                "argv_b": ["cfg/cluster.yml"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "p-old"},
                    "fs": {"cfg/cluster.yml": "cluster:\n  name: west\n  nodes: 12\n", "cluster.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "p-old"},
                    "fs": {"cfg/cluster.yml": "cluster:\n  name: west\n  nodes: 28\n", "cluster.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/cluster-cap", "query": {"name": "west"}, "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "32"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "p-new"},
                    {"method": "POST", "path": "/v1/cluster-audit", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/cluster-cap", "query": {"name": "west"}, "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "32"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "p-new"},
                    {"method": "POST", "path": "/v1/cluster-audit", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-bash-parseyaml-p2",
                "family": "w19-bash-parseyaml",
                "entry_file": "main.sh",
                "entry_src": pyaml_entry,
                "id_a": "w19-bash-parseyaml-p2a",
                "id_b": "w19-bash-parseyaml-p2b",
                "argv_a": ["cfg/c2.yml"],
                "argv_b": ["cfg/c2.yml"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "p-ok"},
                    "fs": {"cfg/c2.yml": "cluster:\n  name: east\n  nodes: 6\n", "cluster.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "p-ok"},
                    "fs": {"cfg/c2.yml": "cluster:\n  name: east\n  nodes: 6\n", "cluster.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/cluster-cap", "query": {"name": "east"}, "status": 200, "body": "10"},
                    {"method": "POST", "path": "/v1/cluster-audit", "status": 200, "body": "c-10"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/cluster-cap", "query": {"name": "east"}, "status": 200, "body": "20"},
                    {"method": "POST", "path": "/v1/cluster-audit", "status": 200, "body": "c-20"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    return rows, errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "bash.jsonl")
    args = ap.parse_args()
    rows, errors = build_all()
    write_shard(rows, args.out)
    print(f"[wave19/bash] DONE rows={len(rows)} errors={len(errors)} -> {args.out}", file=sys.stderr, flush=True)
    if errors:
        for e in errors:
            print(f"  ERR: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
