#!/usr/bin/env python3
"""Wave 54 — Track 2 (`bash_hard_bridge`): Real-OSS Hard Bash subshells,
pipelines, traps, arrays, quoting, exit-status propagation, and stateful FS/HTTP side effects.

5 brand-new disjoint permissive-licensed GitHub OSS Bash repos x 6 tasks (3 divergent pairs) = 30 rows:
  Train (4 repos, 24 rows):
    1. rudimeier/bash_ini_parser (BSD-3-Clause) - indirect-var INI parser (`read_ini.sh`)
    2. bashup/events             (CC0-1.0)      - pure-Bash pub/sub event bus (`bashup.events`)
    3. bashup/mdsh               (MIT)          - strict `set -euo pipefail` markdown block parser (`bin/mdsh`)
    4. ahmetb/kubectx            (Apache-2.0)   - `kubens` namespace switcher with `IFS=$'\n\t'` & `<(...)`
  Eval (1 repo, 6 rows):
    5. bats-core/bats-detik      (MIT)          - regex-based K8s DSL linter (`lib/linter.bash` + `lib/utils.bash`)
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
  local raw
  if [ -n "$token" ]; then
    raw="$(curl -sS -w $'\n%{http_code}' -X POST -H 'Content-Type: text/plain' -H "Authorization: Bearer ${token}" --data "$payload" "${base}${path}")"
  else
    raw="$(curl -sS -w $'\n%{http_code}' -X POST -H 'Content-Type: text/plain' --data "$payload" "${base}${path}")"
  fi
  HTTP_CODE="${raw##*$'\n'}"
  HTTP_BODY="${raw%$'\n'*}"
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
# 1. Train Repo 1: rudimeier/bash_ini_parser (BSD-3-Clause)
# =============================================================================

INI_DRIVER = r'''#!/usr/bin/env bash
set -o pipefail
source ./http_helper.sh
source ./read_ini.sh

INI_FILE="$1"
SECTION="$2"
API_BASE_URL="${API_BASE_URL:-}"
API_TOKEN="${API_TOKEN:-}"
MIN_REPLICAS="${MIN_REPLICAS:-2}"

FINAL_RC=0
on_exit() {
  mkdir -p out
  printf 'rc=%d section=%s\n' "$FINAL_RC" "$SECTION" > out/trap_exit.log
}
trap on_exit EXIT

mkdir -p out
read_ini -p CFG "$INI_FILE" "$SECTION"

# Collect parsed variable names via subshell pipeline + array
mapfile -t KEYS < <(compgen -v "CFG__" | sort)
declare -a LINES=()
for k in "${KEYS[@]}"; do
  LINES+=("${k#CFG__}=${!k}")
done

HOST_VAR="CFG__${SECTION}__host"
REP_VAR="CFG__${SECTION}__replicas"
MODE_VAR="CFG__${SECTION}__mode"
HOST_VAL="${!HOST_VAR:-unset}"
REP_VAL="${!REP_VAR:-0}"
MODE_VAL="${!MODE_VAR:-normal}"

# Subshell check for pipeline exit status
PIPE_OK=1
if printf '%s\n' "${LINES[@]}" | grep -q '^'"${SECTION}"'__host='; then
  PIPE_OK=0
fi

SUMMARY="$(printf 'section=%s host=%s replicas=%s mode=%s keys=%d pipe_ok=%d' \
  "$SECTION" "$HOST_VAL" "$REP_VAL" "$MODE_VAL" "${#KEYS[@]}" "$PIPE_OK")"

printf '%s\n' "${LINES[@]}" > out/parsed.env

if [ "$REP_VAL" -lt "$MIN_REPLICAS" ] || [ "$PIPE_OK" -ne 0 ]; then
  rm -f out/ready.flag
  printf 'blocked replicas=%s min=%s\n' "$REP_VAL" "$MIN_REPLICAS" > out/blocked.txt
  FINAL_RC=1
else
  rm -f out/blocked.txt
  printf 'ready host=%s replicas=%s\n' "$HOST_VAL" "$REP_VAL" > out/ready.flag
  FINAL_RC=0
fi

POST_CODE="000"
if [ -n "$API_BASE_URL" ]; then
  if [ "$MODE_VAL" = "refresh" ]; then
    http_get_refresh "$API_BASE_URL" "/v1/ini/policy" "$API_TOKEN"
    API_TOKEN="$HTTP_TOKEN"
    SUMMARY="${SUMMARY} policy=${HTTP_BODY} refreshed=${HTTP_REFRESHED}"
  fi
  http_post_text "$API_BASE_URL" "/v1/ini/apply" "$API_TOKEN" "$SUMMARY"
  POST_CODE="$HTTP_CODE"
fi

printf '%s post=%s rc=%d\n' "$SUMMARY" "$POST_CODE" "$FINAL_RC"
exit "$FINAL_RC"
'''


def _build_ini_parser_rows() -> list[dict[str, Any]]:
    repo = "rudimeier/bash_ini_parser"
    repo_dir, meta = ensure_oss_repo("bash", repo)
    vendored = read_oss_files(repo_dir, {"read_ini.sh": "read_ini.sh"})
    files = {**vendored, "http_helper.sh": BASH_HTTP_HELPER, "run.sh": INI_DRIVER}
    oss_files = ["read_ini.sh"]
    family = "w54-bash-ini-parser-indirect"
    feats = ["indirect-expansion", "arrays", "traps", "pipelines", "quoting"]

    ini_doc = (
        "[web]\n"
        'host = "api.internal:8443"\n'
        "replicas = 4\n"
        "mode = normal\n"
        "\n"
        "[worker]\n"
        "host = worker.local\n"
        "replicas = 1\n"
        "mode = refresh\n"
    )
    pairs = [
        # Pair 1: web section passes replicas >= 2 vs worker section fails & unlinks ready.flag
        (
            "w54-bash-ini-p1",
            _mk_bash_task(
                tid="w54-bash-ini-p1a", family=family, files=files, entry_file="run.sh",
                argv=["in/app.ini", "web"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ini-tok-1", "MIN_REPLICAS": "2"},
                    "fs": {"in/app.ini": ini_doc, "out/blocked.txt": "stale\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/ini/apply", "status": 200, "body": "applied"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-ini-p1b", family=family, files=files, entry_file="run.sh",
                argv=["in/app.ini", "worker"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ini-tok-1", "MIN_REPLICAS": "2"},
                    "fs": {"in/app.ini": ini_doc, "out/ready.flag": "old\n"},
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/ini/policy", "status": 401, "body": "expired"},
                    {"method": "POST", "url": "http://api.local/v1/auth/refresh", "status": 200, "body": "ini-fresh-2"},
                    {"method": "GET", "url": "http://api.local/v1/ini/policy", "status": 200, "body": "strict"},
                    {"method": "POST", "url": "http://api.local/v1/ini/apply", "status": 200, "body": "blocked"},
                ],
            ),
        ),
        # Pair 2: Quoted value with spaces + MIN_REPLICAS threshold flip
        (
            "w54-bash-ini-p2",
            _mk_bash_task(
                tid="w54-bash-ini-p2a", family=family, files=files, entry_file="run.sh",
                argv=["in/app.ini", "cache"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ini-tok-2", "MIN_REPLICAS": "3"},
                    "fs": {
                        "in/app.ini": '[cache]\nhost = "redis cluster A"\nreplicas = 3\nmode = normal\n',
                        "out/blocked.txt": "old\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/ini/apply", "status": 200, "body": "ok"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-ini-p2b", family=family, files=files, entry_file="run.sh",
                argv=["in/app.ini", "cache"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ini-tok-2", "MIN_REPLICAS": "5"},
                    "fs": {
                        "in/app.ini": '[cache]\nhost = "redis cluster A"\nreplicas = 3\nmode = normal\n',
                        "out/ready.flag": "stale\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/ini/apply", "status": 200, "body": "ok"},
                ],
            ),
        ),
        # Pair 3: Refresh mode 200 direct vs missing host key (pipe_ok fails)
        (
            "w54-bash-ini-p3",
            _mk_bash_task(
                tid="w54-bash-ini-p3a", family=family, files=files, entry_file="run.sh",
                argv=["in/app.ini", "db"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ini-tok-3", "MIN_REPLICAS": "2"},
                    "fs": {"in/app.ini": "[db]\nhost = pg-primary\nreplicas = 2\nmode = refresh\n"},
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/ini/policy", "status": 200, "body": "ha"},
                    {"method": "POST", "url": "http://api.local/v1/ini/apply", "status": 201, "body": "ok"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-ini-p3b", family=family, files=files, entry_file="run.sh",
                argv=["in/app.ini", "db"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ini-tok-3", "MIN_REPLICAS": "2"},
                    "fs": {"in/app.ini": "[db]\nreplicas = 4\nmode = normal\n", "out/ready.flag": "old\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/ini/apply", "status": 201, "body": "ok"},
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
# 2. Train Repo 2: bashup/events (CC0-1.0)
# =============================================================================

EVENTS_DRIVER = r'''#!/usr/bin/env bash
set -o pipefail
source ./http_helper.sh
source ./bashup.events

SCRIPT_FILE="$1"
API_BASE_URL="${API_BASE_URL:-}"
API_TOKEN="${API_TOKEN:-}"

declare -a LOG_ENTRIES=()
ERR_COUNT=0

mkdir -p out
cleanup() {
  printf 'events_logged=%d errors=%d\n' "${#LOG_ENTRIES[@]}" "$ERR_COUNT" > out/bus_trap.txt
}
trap cleanup EXIT

on_deploy() {
  local svc="$1" ver="$2"
  LOG_ENTRIES+=("deploy:${svc}@${ver}")
}

on_audit_once() {
  local tag="$1"
  LOG_ENTRIES+=("once_audit:${tag}")
}

on_alert() {
  local sev="$1" msg="$2"
  LOG_ENTRIES+=("alert:${sev}:${msg}")
  if [ "$sev" = "crit" ]; then
    ERR_COUNT=$((ERR_COUNT + 1))
  fi
}

event on deploy @2 on_deploy
event once deploy @1 on_audit_once
event on alert @2 on_alert

while IFS='|' read -r action topic a1 a2; do
  [ -z "$action" ] && continue
  case "$action" in
    EMIT)
      event emit "$topic" "$a1" "$a2"
      ;;
    OFF)
      if [ -n "$a1" ]; then
        event off "$topic" "$a1"
      else
        event off "$topic"
      fi
      ;;
    CHECK_HAS)
      if event has "$topic"; then
        LOG_ENTRIES+=("has:${topic}=1")
      else
        LOG_ENTRIES+=("has:${topic}=0")
      fi
      ;;
  esac
done < "$SCRIPT_FILE"

printf '%s\n' "${LOG_ENTRIES[@]}" > out/event_log.txt

# Subshell pipeline count of deploy lines
DEPLOY_N="$(printf '%s\n' "${LOG_ENTRIES[@]}" | grep -c '^deploy:' || true)"

if [ "$ERR_COUNT" -gt 0 ]; then
  rm -f out/healthy.flag
  printf 'crit_errors=%d\n' "$ERR_COUNT" > out/alert.flag
  RC=1
else
  rm -f out/alert.flag
  printf 'ok deploys=%d\n' "$DEPLOY_N" > out/healthy.flag
  RC=0
fi

POST_CODE="000"
if [ -n "$API_BASE_URL" ]; then
  BODY="$(printf 'logged=%d deploys=%d errors=%d' "${#LOG_ENTRIES[@]}" "$DEPLOY_N" "$ERR_COUNT")"
  http_get_retry "$API_BASE_URL" "/v1/bus/status" "$API_TOKEN" 2
  BODY="${BODY} bus=${HTTP_BODY} tries=${HTTP_TRIES}"
  http_post_text "$API_BASE_URL" "/v1/bus/flush" "$API_TOKEN" "$BODY"
  POST_CODE="$HTTP_CODE"
fi

printf 'logged=%d deploys=%d errors=%d post=%s rc=%d\n' \
  "${#LOG_ENTRIES[@]}" "$DEPLOY_N" "$ERR_COUNT" "$POST_CODE" "$RC"
exit "$RC"
'''


def _build_events_rows() -> list[dict[str, Any]]:
    repo = "bashup/events"
    repo_dir, meta = ensure_oss_repo("bash", repo)
    vendored = read_oss_files(repo_dir, {"bashup.events": "bashup.events"})
    files = {**vendored, "http_helper.sh": BASH_HTTP_HELPER, "run.sh": EVENTS_DRIVER}
    oss_files = ["bashup.events"]
    family = "w54-bash-events-pubsub-quoting"
    feats = ["quoting", "eval-callbacks", "arrays", "traps", "subshells"]

    pairs = [
        # Pair 1: `event once` fires only on 1st emit; alert crit triggers unlink healthy.flag vs warn stays healthy
        (
            "w54-bash-events-p1",
            _mk_bash_task(
                tid="w54-bash-events-p1a", family=family, files=files, entry_file="run.sh",
                argv=["in/events.pipe"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ev-tok-1"},
                    "fs": {
                        "in/events.pipe": "EMIT|deploy|api|v1.2\nEMIT|deploy|web|v2.0\nEMIT|alert|warn|high cpu\nCHECK_HAS|deploy|\n",
                        "out/alert.flag": "old\n",
                    },
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/bus/status", "status": 200, "body": "open"},
                    {"method": "POST", "url": "http://api.local/v1/bus/flush", "status": 200, "body": "ok"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-events-p1b", family=family, files=files, entry_file="run.sh",
                argv=["in/events.pipe"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ev-tok-1"},
                    "fs": {
                        "in/events.pipe": "EMIT|deploy|api|v1.2\nEMIT|alert|crit|disk full\nCHECK_HAS|alert|\n",
                        "out/healthy.flag": "old\n",
                    },
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/bus/status", "status": 200, "body": "open"},
                    {"method": "POST", "url": "http://api.local/v1/bus/flush", "status": 200, "body": "ok"},
                ],
            ),
        ),
        # Pair 2: `event off` unsubscribes listener before 2nd emit vs keeps subscribed
        (
            "w54-bash-events-p2",
            _mk_bash_task(
                tid="w54-bash-events-p2a", family=family, files=files, entry_file="run.sh",
                argv=["in/events.pipe"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ev-tok-2"},
                    "fs": {
                        "in/events.pipe": "EMIT|deploy|auth|v3\nOFF|deploy|\nCHECK_HAS|deploy|\nEMIT|deploy|auth|v4\n",
                    },
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/bus/status", "status": 503, "body": "retry"},
                    {"method": "GET", "url": "http://api.local/v1/bus/status", "status": 200, "body": "ready"},
                    {"method": "POST", "url": "http://api.local/v1/bus/flush", "status": 200, "body": "ok"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-events-p2b", family=family, files=files, entry_file="run.sh",
                argv=["in/events.pipe"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ev-tok-2"},
                    "fs": {
                        "in/events.pipe": "EMIT|deploy|auth|v3\nCHECK_HAS|deploy|\nEMIT|deploy|auth|v4\n",
                    },
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/bus/status", "status": 200, "body": "ready"},
                    {"method": "POST", "url": "http://api.local/v1/bus/flush", "status": 200, "body": "ok"},
                ],
            ),
        ),
        # Pair 3: Quoting with spaces & special chars in payloads + OFF alert vs active crit alert
        (
            "w54-bash-events-p3",
            _mk_bash_task(
                tid="w54-bash-events-p3a", family=family, files=files, entry_file="run.sh",
                argv=["in/events.pipe"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ev-tok-3"},
                    "fs": {
                        "in/events.pipe": "OFF|alert|\nEMIT|alert|crit|ignored msg\nEMIT|deploy|edge gw|v9.1\nCHECK_HAS|alert|\n",
                    },
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/bus/status", "status": 200, "body": "green"},
                    {"method": "POST", "url": "http://api.local/v1/bus/flush", "status": 201, "body": "ok"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-events-p3b", family=family, files=files, entry_file="run.sh",
                argv=["in/events.pipe"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ev-tok-3"},
                    "fs": {
                        "in/events.pipe": "EMIT|alert|crit|edge timeout\nEMIT|deploy|edge gw|v9.1\nCHECK_HAS|alert|\n",
                        "out/healthy.flag": "stale\n",
                    },
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/bus/status", "status": 200, "body": "degraded"},
                    {"method": "POST", "url": "http://api.local/v1/bus/flush", "status": 201, "body": "ok"},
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
# 3. Train Repo 3: bashup/mdsh (MIT)
# =============================================================================

MDSH_DRIVER = r'''#!/usr/bin/env bash
set -euo pipefail
source ./http_helper.sh
source ./mdsh

DOC_FILE="$1"
ALLOWED_LANG="${ALLOWED_LANG:-shell}"
API_BASE_URL="${API_BASE_URL:-}"
API_TOKEN="${API_TOKEN:-}"

mkdir -p out
declare -a FOUND_LANGS=()
declare -a FOUND_LINES=()
DISALLOWED=0

on_block() {
  local kind="$1" lang="$2" body="$3"
  local tag="${lang%% *}"
  FOUND_LANGS+=("$tag")
  local line_cnt
  line_cnt="$(printf '%s' "$body" | grep -c '' || true)"
  FOUND_LINES+=("${kind}:${tag}:${block_start:-0}:${line_cnt}")
  if [ "$tag" != "$ALLOWED_LANG" ] && [ "$tag" != "note" ]; then
    DISALLOWED=$((DISALLOWED + 1))
  fi
}

trap 'printf "blocks=%d disallowed=%d\n" "${#FOUND_LANGS[@]}" "$DISALLOWED" > out/mdsh_trap.log' EXIT

mdsh-parse on_block < "$DOC_FILE"

flatname "$DOC_FILE"
FLAT_KEY="$REPLY"

# Run compiled shell output in an isolated subshell if allowed
COMPILED_OUT=""
if [ "$DISALLOWED" -eq 0 ]; then
  COMPILED_SCRIPT="$(mdsh-source "$DOC_FILE")"
  COMPILED_OUT="$(bash -c "$COMPILED_SCRIPT" | tr '\n' '|' | sed 's/|$//')"
  printf '%s\n' "$COMPILED_OUT" > out/mdsh_exec.txt
  rm -f out/rejected.flag
  RC=0
else
  rm -f out/mdsh_exec.txt
  printf 'disallowed=%d langs=%s\n' "$DISALLOWED" "${FOUND_LANGS[*]}" > out/rejected.flag
  RC=1
fi

printf '%s\n' "${FOUND_LINES[@]}" > out/blocks.txt

POST_CODE="000"
if [ -n "$API_BASE_URL" ]; then
  PAYLOAD="$(printf 'key=%s blocks=%d disallowed=%d out=%s' "$FLAT_KEY" "${#FOUND_LANGS[@]}" "$DISALLOWED" "$COMPILED_OUT")"
  http_post_text "$API_BASE_URL" "/v1/mdsh/report" "$API_TOKEN" "$PAYLOAD"
  POST_CODE="$HTTP_CODE"
fi

printf 'key=%s blocks=%d disallowed=%d out=%s post=%s rc=%d\n' \
  "$FLAT_KEY" "${#FOUND_LANGS[@]}" "$DISALLOWED" "$COMPILED_OUT" "$POST_CODE" "$RC"
exit "$RC"
'''


def _build_mdsh_rows() -> list[dict[str, Any]]:
    repo = "bashup/mdsh"
    repo_dir, meta = ensure_oss_repo("bash", repo)
    vendored = read_oss_files(repo_dir, {"mdsh": "bin/mdsh"})
    files = {**vendored, "http_helper.sh": BASH_HTTP_HELPER, "run.sh": MDSH_DRIVER}
    oss_files = ["bin/mdsh"]
    family = "w54-bash-mdsh-fenced-parser"
    feats = ["set-euo-pipefail", "regex-arrays", "subshells", "traps"]

    md_ok = (
        "# Build Plan\n\n"
        "```shell\n"
        "echo step-one\n"
        "echo step-two\n"
        "```\n\n"
        "~~~note\n"
        "metadata line\n"
        "~~~\n"
    )
    md_bad = (
        "# Build Plan\n\n"
        "```shell\n"
        "echo step-one\n"
        "```\n\n"
        "```python\n"
        "print('untrusted')\n"
        "```\n"
    )
    pairs = [
        # Pair 1: Allowed shell+note blocks execute in subshell vs disallowed python block writes rejected.flag
        (
            "w54-bash-mdsh-p1",
            _mk_bash_task(
                tid="w54-bash-mdsh-p1a", family=family, files=files, entry_file="run.sh",
                argv=["in/plan.md"],
                initial_world={
                    "env": {"ALLOWED_LANG": "shell", "API_BASE_URL": "http://api.local", "API_TOKEN": "md-tok-1"},
                    "fs": {"in/plan.md": md_ok, "out/rejected.flag": "stale\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/mdsh/report", "status": 200, "body": "ok"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-mdsh-p1b", family=family, files=files, entry_file="run.sh",
                argv=["in/plan.md"],
                initial_world={
                    "env": {"ALLOWED_LANG": "shell", "API_BASE_URL": "http://api.local", "API_TOKEN": "md-tok-1"},
                    "fs": {"in/plan.md": md_bad, "out/mdsh_exec.txt": "stale\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/mdsh/report", "status": 200, "body": "blocked"},
                ],
            ),
        ),
        # Pair 2: Multi-block shell arithmetic & quoting vs single block with disallowed fence
        (
            "w54-bash-mdsh-p2",
            _mk_bash_task(
                tid="w54-bash-mdsh-p2a", family=family, files=files, entry_file="run.sh",
                argv=["in/calc.md"],
                initial_world={
                    "env": {"ALLOWED_LANG": "shell", "API_BASE_URL": "http://api.local", "API_TOKEN": "md-tok-2"},
                    "fs": {
                        "in/calc.md": "# Calc\n```shell\nx=7\ny=6\necho \"sum=$((x+y))\"\n```\n```shell\necho \"prod=$((x*y))\"\n```\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/mdsh/report", "status": 200, "body": "ok"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-mdsh-p2b", family=family, files=files, entry_file="run.sh",
                argv=["in/calc.md"],
                initial_world={
                    "env": {"ALLOWED_LANG": "bash", "API_BASE_URL": "http://api.local", "API_TOKEN": "md-tok-2"},
                    "fs": {
                        "in/calc.md": "# Calc\n```shell\nx=7\necho $x\n```\n",
                        "out/mdsh_exec.txt": "old\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/mdsh/report", "status": 200, "body": "ok"},
                ],
            ),
        ),
        # Pair 3: Tilde fence shell execution vs 2-block pipeline
        (
            "w54-bash-mdsh-p3",
            _mk_bash_task(
                tid="w54-bash-mdsh-p3a", family=family, files=files, entry_file="run.sh",
                argv=["in/pipe.md"],
                initial_world={
                    "env": {"ALLOWED_LANG": "shell", "API_BASE_URL": "http://api.local", "API_TOKEN": "md-tok-3"},
                    "fs": {
                        "in/pipe.md": "~~~shell\nprintf 'b\\na\\nc\\n' | sort | tr '\\n' ',' | sed 's/,$//'\necho\n~~~\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/mdsh/report", "status": 201, "body": "ok"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-mdsh-p3b", family=family, files=files, entry_file="run.sh",
                argv=["in/pipe.md"],
                initial_world={
                    "env": {"ALLOWED_LANG": "shell", "API_BASE_URL": "http://api.local", "API_TOKEN": "md-tok-3"},
                    "fs": {
                        "in/pipe.md": "~~~shell\nprintf 'z\\nm\\n' | sort -r | tr '\\n' ':' | sed 's/:$//'\necho\n~~~\n~~~ruby\nputs 1\n~~~\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/mdsh/report", "status": 201, "body": "ok"},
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
# 4. Train Repo 4: ahmetb/kubectx (`kubens`, Apache-2.0)
# =============================================================================

FAKE_KUBECTL = r'''#!/usr/bin/env bash
set -euo pipefail
STATE_FILE="state/kube_state.env"
source "$STATE_FILE"

if [ "${1:-}" = "config" ] && [ "${2:-}" = "current-context" ]; then
  printf '%s\n' "$CURRENT_CTX"
elif [ "${1:-}" = "config" ] && [ "${2:-}" = "view" ]; then
  printf '%s' "$CURRENT_NS"
elif [ "${1:-}" = "get" ] && [ "${2:-}" = "namespaces" ]; then
  printf '%s\n' $ALL_NAMESPACES
elif [ "${1:-}" = "config" ] && [ "${2:-}" = "set-context" ]; then
  NEW_NS="${4#--namespace=}"
  cat > "$STATE_FILE" <<EOF
CURRENT_CTX="${CURRENT_CTX}"
CURRENT_NS="${NEW_NS}"
ALL_NAMESPACES="${ALL_NAMESPACES}"
EOF
  printf 'Context "%s" modified.\n' "$3"
else
  printf 'unsupported kubectl args: %s\n' "$*" >&2
  exit 2
fi
'''

KUBENS_DRIVER = r'''#!/usr/bin/env bash
set -o pipefail
source ./http_helper.sh

TARGET_ARG="$1"
API_BASE_URL="${API_BASE_URL:-}"
API_TOKEN="${API_TOKEN:-}"

mkdir -p out cache
chmod +x ./fake_kubectl.sh

OUT_MSG=""
ERR_MSG=""
RC=0

# Run real OSS `kubens` in a subshell capturing stdout, stderr, and exit status
ERR_FILE="out/kubens.err"
OUT_MSG="$(KUBECTL="./fake_kubectl.sh" XDG_CACHE_HOME="cache" NO_COLOR=1 bash ./kubens "$TARGET_ARG" 2>"$ERR_FILE")" || RC=$?
ERR_MSG="$(tr '\n' '|' < "$ERR_FILE" | sed 's/|$//')"
rm -f "$ERR_FILE"

source state/kube_state.env
PREV_FILE="cache/kubens/${CURRENT_CTX//\//-}"
PREV_NS="none"
if [ -f "$PREV_FILE" ]; then
  PREV_NS="$(cat "$PREV_FILE")"
fi

if [ "$RC" -eq 0 ]; then
  rm -f out/switch.err
  printf 'ctx=%s ns=%s prev=%s\n' "$CURRENT_CTX" "$CURRENT_NS" "$PREV_NS" > out/active_ns.txt
else
  printf 'failed arg=%s rc=%d err=%s\n' "$TARGET_ARG" "$RC" "$ERR_MSG" > out/switch.err
fi

POST_CODE="000"
if [ -n "$API_BASE_URL" ]; then
  PAYLOAD="ctx=${CURRENT_CTX}&ns=${CURRENT_NS}&prev=${PREV_NS}&rc=${RC}"
  http_post_text "$API_BASE_URL" "/v1/k8s/ns" "$API_TOKEN" "$PAYLOAD"
  POST_CODE="$HTTP_CODE"
fi

printf 'ctx=%s ns=%s prev=%s rc=%d post=%s out=%s\n' \
  "$CURRENT_CTX" "$CURRENT_NS" "$PREV_NS" "$RC" "$POST_CODE" "${OUT_MSG:-none}"
exit "$RC"
'''


def _build_kubens_rows() -> list[dict[str, Any]]:
    repo = "ahmetb/kubectx"
    repo_dir, meta = ensure_oss_repo("bash", repo)
    vendored = read_oss_files(repo_dir, {"kubens": "kubens"})
    files = {
        **vendored,
        "http_helper.sh": BASH_HTTP_HELPER,
        "fake_kubectl.sh": FAKE_KUBECTL,
        "run.sh": KUBENS_DRIVER,
    }
    oss_files = ["kubens"]
    family = "w54-bash-kubens-procsub-cache"
    feats = ["process-substitution", "ifs-splitting", "subshells", "exit-codes", "stateful-cache"]

    kube_state = 'CURRENT_CTX="prod/eu-west"\nCURRENT_NS="default"\nALL_NAMESPACES="default staging payments"\n'
    pairs = [
        # Pair 1: Switch to valid namespace `payments` (writes escaped cache file `prod-eu-west`) vs nonexistent namespace (exit 1)
        (
            "w54-bash-kubens-p1",
            _mk_bash_task(
                tid="w54-bash-kubens-p1a", family=family, files=files, entry_file="run.sh",
                argv=["payments"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "kn-tok-1"},
                    "fs": {"state/kube_state.env": kube_state, "out/switch.err": "old\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/k8s/ns", "status": 200, "body": "ok"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-kubens-p1b", family=family, files=files, entry_file="run.sh",
                argv=["nonexistent"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "kn-tok-1"},
                    "fs": {"state/kube_state.env": kube_state},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/k8s/ns", "status": 200, "body": "err"},
                ],
            ),
        ),
        # Pair 2: Swap `-` with cached previous namespace vs `-` with no cached previous namespace (exit 1)
        (
            "w54-bash-kubens-p2",
            _mk_bash_task(
                tid="w54-bash-kubens-p2a", family=family, files=files, entry_file="run.sh",
                argv=["-"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "kn-tok-2"},
                    "fs": {
                        "state/kube_state.env": 'CURRENT_CTX="prod/eu-west"\nCURRENT_NS="payments"\nALL_NAMESPACES="default staging payments"\n',
                        "cache/kubens/prod-eu-west": "staging",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/k8s/ns", "status": 200, "body": "swapped"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-kubens-p2b", family=family, files=files, entry_file="run.sh",
                argv=["-"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "kn-tok-2"},
                    "fs": {
                        "state/kube_state.env": 'CURRENT_CTX="prod/eu-west"\nCURRENT_NS="payments"\nALL_NAMESPACES="default staging payments"\n',
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/k8s/ns", "status": 200, "body": "missing"},
                ],
            ),
        ),
        # Pair 3: `-c` current namespace query (empty defaults to `default`) vs switching to `staging`
        (
            "w54-bash-kubens-p3",
            _mk_bash_task(
                tid="w54-bash-kubens-p3a", family=family, files=files, entry_file="run.sh",
                argv=["-c"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "kn-tok-3"},
                    "fs": {
                        "state/kube_state.env": 'CURRENT_CTX="dev/us"\nCURRENT_NS=""\nALL_NAMESPACES="default staging"\n',
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/k8s/ns", "status": 200, "body": "ok"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-kubens-p3b", family=family, files=files, entry_file="run.sh",
                argv=["staging"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "kn-tok-3"},
                    "fs": {
                        "state/kube_state.env": 'CURRENT_CTX="dev/us"\nCURRENT_NS=""\nALL_NAMESPACES="default staging"\n',
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/k8s/ns", "status": 200, "body": "ok"},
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
# 5. Eval Repo 5: bats-core/bats-detik (MIT) — Strictly Disjoint Held-Out Eval
# =============================================================================

DETIK_DRIVER = r'''#!/usr/bin/env bash
set -o pipefail
source ./http_helper.sh
source ./lib/linter.bash

SPEC_FILE="$1"
API_BASE_URL="${API_BASE_URL:-}"
API_TOKEN="${API_TOKEN:-}"

mkdir -p out
LINT_RC=0
trap 'printf "lint_rc=%d verified=%d errors=%d\n" "$LINT_RC" "$verified_entries_count" "$errors_count" > out/lint_trap.txt' EXIT

LINT_OUT="$(lint "$SPEC_FILE" 2>&1)" || LINT_RC=$?
# Also run lint directly in parent shell to populate verified_entries_count & errors_count cleanly
errors_count=0
verified_entries_count=0
lint "$SPEC_FILE" > out/lint_raw.txt 2>&1 || LINT_RC=$?

# Pipeline to count error lines from captured output
ERR_LINES="$(grep -c '^Line ' out/lint_raw.txt || true)"

if [ "$LINT_RC" -eq 0 ]; then
  rm -f out/lint.fail
  printf 'clean verified=%d\n' "$verified_entries_count" > out/lint.ok
else
  rm -f out/lint.ok
  printf 'errors=%d verified=%d lines=%d\n' "$errors_count" "$verified_entries_count" "$ERR_LINES" > out/lint.fail
fi

POST_CODE="000"
if [ -n "$API_BASE_URL" ]; then
  if [ "${USE_REFRESH:-0}" = "1" ]; then
    http_get_refresh "$API_BASE_URL" "/v1/lint/rules" "$API_TOKEN"
    API_TOKEN="$HTTP_TOKEN"
  fi
  PAYLOAD="rc=${LINT_RC}&verified=${verified_entries_count}&errors=${errors_count}&err_lines=${ERR_LINES}"
  http_post_text "$API_BASE_URL" "/v1/lint/result" "$API_TOKEN" "$PAYLOAD"
  POST_CODE="$HTTP_CODE"
fi

printf 'rc=%d verified=%d errors=%d err_lines=%d post=%s\n' \
  "$LINT_RC" "$verified_entries_count" "$errors_count" "$ERR_LINES" "$POST_CODE"
exit "$LINT_RC"
'''


def _build_bats_detik_rows() -> list[dict[str, Any]]:
    repo = "bats-core/bats-detik"
    repo_dir, meta = ensure_oss_repo("bash", repo)
    vendored = read_oss_files(repo_dir, {
        "lib/linter.bash": "lib/linter.bash",
        "lib/utils.bash": "lib/utils.bash",
    })
    files = {**vendored, "http_helper.sh": BASH_HTTP_HELPER, "run.sh": DETIK_DRIVER}
    oss_files = ["lib/linter.bash", "lib/utils.bash"]
    family = "w54-bash-detik-regex-linter"
    feats = ["bash-regex", "quoting", "subshells", "traps", "exit-codes"]

    valid_spec = (
        '@test "check pods" {\n'
        "  verify \"there is 1 pod named 'nginx'\"\n"
        "  run verify \"'status' is 'running' for pod named 'nginx'\"\n"
        "  try \"at most 5 times every 2s to get pod named 'nginx' and verify that 'status' is 'running'\"\n"
        "}\n"
    )
    invalid_spec = (
        '@test "check pods" {\n'
        "  verify \"there is 1 pod named 'nginx'\"\n"
        "  verify \"there is 9 pods named 'nginx'\"\n"
        "  try \"at most 5 times every 2s to wait for pod 'nginx'\"\n"
        "}\n"
    )
    pairs = [
        # Pair 1: Clean DETIK spec (rc=0, creates lint.ok) vs broken syntax (rc=2, unlinks lint.ok, writes lint.fail)
        (
            "w54-bash-detik-p1",
            _mk_bash_task(
                tid="w54-bash-detik-p1a", family=family, files=files, entry_file="run.sh",
                argv=["in/spec.bats"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "dk-tok-1"},
                    "fs": {"in/spec.bats": valid_spec, "out/lint.fail": "stale\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/lint/result", "status": 200, "body": "ok"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-detik-p1b", family=family, files=files, entry_file="run.sh",
                argv=["in/spec.bats"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "dk-tok-1"},
                    "fs": {"in/spec.bats": invalid_spec, "out/lint.ok": "stale\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/lint/result", "status": 200, "body": "failed"},
                ],
            ),
        ),
        # Pair 2: `there are 3` valid vs `there is 2` invalid (`is` only accepts 0|1!)
        (
            "w54-bash-detik-p2",
            _mk_bash_task(
                tid="w54-bash-detik-p2a", family=family, files=files, entry_file="run.sh",
                argv=["in/spec.bats"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "dk-tok-2"},
                    "fs": {
                        "in/spec.bats": "verify \"there are 3 deployments named 'web'\"\nverify \"there are less than 5 pods named 'web'\"\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/lint/result", "status": 200, "body": "ok"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-detik-p2b", family=family, files=files, entry_file="run.sh",
                argv=["in/spec.bats"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "dk-tok-2"},
                    "fs": {
                        "in/spec.bats": "verify \"there is 2 deployments named 'web'\"\nverify \"there are less than 5 pods named 'web'\"\n",
                        "out/lint.ok": "old\n",
                    },
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/lint/result", "status": 200, "body": "ok"},
                ],
            ),
        ),
        # Pair 3: 401 refresh + valid CRD resource type vs missing file error
        (
            "w54-bash-detik-p3",
            _mk_bash_task(
                tid="w54-bash-detik-p3a", family=family, files=files, entry_file="run.sh",
                argv=["in/spec.bats"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "dk-old", "USE_REFRESH": "1"},
                    "fs": {
                        "in/spec.bats": "try \"at most 3 times every 1s to find 2 apps.v1.deploy named 'api' with 'phase' being 'ready'\"\n",
                    },
                },
                http_fixtures=[
                    {"method": "GET", "url": "http://api.local/v1/lint/rules", "status": 401, "body": "expired"},
                    {"method": "POST", "url": "http://api.local/v1/auth/refresh", "status": 200, "body": "dk-new-9"},
                    {"method": "GET", "url": "http://api.local/v1/lint/rules", "status": 200, "body": "v2"},
                    {"method": "POST", "url": "http://api.local/v1/lint/result", "status": 200, "body": "ok"},
                ],
            ),
            _mk_bash_task(
                tid="w54-bash-detik-p3b", family=family, files=files, entry_file="run.sh",
                argv=["in/missing.bats"],
                initial_world={
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "dk-old", "USE_REFRESH": "0"},
                    "fs": {"out/lint.ok": "old\n"},
                },
                http_fixtures=[
                    {"method": "POST", "url": "http://api.local/v1/lint/result", "status": 200, "body": "missing"},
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


def build_track_bash_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for builder in (
        _build_ini_parser_rows,
        _build_events_rows,
        _build_mdsh_rows,
        _build_kubens_rows,
        _build_bats_detik_rows,
    ):
        rows.extend(builder())
    return rows


if __name__ == "__main__":
    out = build_track_bash_rows()
    print(f"Track 2 (bash_hard_bridge): {len(out)} rows built")
