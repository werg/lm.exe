#!/usr/bin/env python3
"""Wave 55 — Track 2 (`bash_exit_pipeline_stateful`): Real-OSS Bash scripts exercising
exact final stdout/stderr/exit_code propagation across `set -euo pipefail`, subshells,
`trap`, `PIPESTATUS`, `||`/`&&`, loops, and stateful FS/HTTP side effects.

5 brand-new disjoint permissive-licensed GitHub OSS Bash repos x 6 tasks (3 divergent pairs) = 30 rows:
  Train (4 repos, 24 rows):
    1. yaacov/argparse-sh                (MIT)     - pure-Bash CLI option/flag parser (`argparse.sh`)
    2. martinburger/bash-common-helpers  (MIT)     - Bash INI/assertion/helper library (`bash-common-helpers.sh`)
    3. ztombol/bats-support              (CC0-1.0) - Bash diagnostic KV formatter (`src/output.bash`, `src/error.bash`, `src/lang.bash`)
    4. tests-always-included/wick        (MIT)     - strict-mode Bash array filter/join/search (`lib/wick-*`)
  Eval (1 repo, 6 rows):
    5. bashup/loco                       (MIT)     - pure-Bash realpath & project task dispatcher (`bin/loco`)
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

BASH_HTTP_HELPER = r'''#!/usr/bin/env bash
http_get_retry() {
  local base="$1" path="$2" token="$3" max_tries="${4:-3}"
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
# 1. Train Repo 1: yaacov/argparse-sh (MIT)
# =============================================================================

ARGPARSE_DRIVER = r'''#!/usr/bin/env bash
set -euo pipefail
source ./http_helper.sh
# argparse.sh uses unbound associative arrays during init; guard temporarily
set +u
source ./argparse.sh
define_arg "input|i" "" "Input metrics file" "string" "required"
define_arg "min_score|m" "50" "Minimum total score" "int" "optional"
define_arg "mode|o" "check" "Execution mode" "string" "optional"
define_arg "strict|s" "false" "Strict pipeline gate" "bool" "optional"
parse_args "$@"
set -u

API_BASE_URL="${API_BASE_URL:-}"
API_TOKEN="${API_TOKEN:-}"
FINAL_RC=0
STAGE="init"

on_exit() {
  mkdir -p out
  printf 'stage=%s rc=%d mode=%s strict=%s\n' "$STAGE" "$FINAL_RC" "$mode" "$strict" > out/trap_exit.log
}
trap on_exit EXIT

mkdir -p out

if [ ! -f "$input" ]; then
  STAGE="missing_input"
  FINAL_RC=3
  printf 'error=missing_input file=%s rc=%d\n' "$input" "$FINAL_RC"
  exit "$FINAL_RC"
fi

# Run strict pipeline under subshell and capture PIPESTATUS + exact count
PIPE_RC=0
VALID_LINES="$(
  set -o pipefail
  grep -v '^#' "$input" | grep -E '^[a-z0-9_]+:[0-9]+$' | sort
)" || PIPE_RC=$?

TOTAL=0
COUNT=0
while IFS=: read -r name val; do
  [ -n "${name:-}" ] || continue
  TOTAL=$((TOTAL + val))
  COUNT=$((COUNT + 1))
done <<< "$VALID_LINES"

# Subshell check for any forbidden ERROR marker in raw input
HAS_ERR=0
if ( grep -q '^ERROR:' "$input" ); then
  HAS_ERR=1
fi

POST_CODE="000"
EXTRA_NOTE="none"
if [ -n "$API_BASE_URL" ]; then
  if [ "$mode" = "refresh" ]; then
    http_get_refresh "$API_BASE_URL" "/v1/score/floor" "$API_TOKEN"
    API_TOKEN="$HTTP_TOKEN"
    if [ "$HTTP_CODE" = "200" ]; then
      min_score="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"
      EXTRA_NOTE="refreshed=${HTTP_REFRESHED}"
    fi
  fi
fi

if [ "$HAS_ERR" -eq 1 ] && [ "$strict" = "true" ]; then
  STAGE="strict_error_marker"
  rm -f out/pass.ok
  printf 'failed=error_marker total=%d count=%d\n' "$TOTAL" "$COUNT" > out/fail.reason
  FINAL_RC=2
elif [ "$PIPE_RC" -ne 0 ] || [ "$TOTAL" -lt "$min_score" ]; then
  STAGE="below_threshold"
  rm -f out/pass.ok
  printf 'failed=threshold total=%d min=%d pipe_rc=%d\n' "$TOTAL" "$min_score" "$PIPE_RC" > out/fail.reason
  FINAL_RC=1
else
  STAGE="passed"
  rm -f out/fail.reason
  printf 'ok total=%d count=%d min=%d\n' "$TOTAL" "$COUNT" "$min_score" > out/pass.ok
  FINAL_RC=0
fi

if [ -n "$API_BASE_URL" ]; then
  http_post_text "$API_BASE_URL" "/v1/score/report" "$API_TOKEN" \
    "stage=${STAGE} total=${TOTAL} count=${COUNT} min=${min_score} rc=${FINAL_RC}"
  POST_CODE="$HTTP_CODE"
fi

printf 'stage=%s count=%d total=%d min=%d has_err=%d note=%s post=%s rc=%d\n' \
  "$STAGE" "$COUNT" "$TOTAL" "$min_score" "$HAS_ERR" "$EXTRA_NOTE" "$POST_CODE" "$FINAL_RC"
exit "$FINAL_RC"
'''


def _build_argparse_rows() -> list[dict[str, Any]]:
    repo = "yaacov/argparse-sh"
    repo_dir, meta = ensure_oss_repo("bash", repo)
    vendored = read_oss_files(repo_dir, {"argparse.sh": "argparse.sh"})
    files = {**vendored, "http_helper.sh": BASH_HTTP_HELPER, "run.sh": ARGPARSE_DRIVER}
    oss_files = ["argparse.sh"]
    family = "w55-bash-argparse-pipe-exit"
    feats = ["set-euo-pipefail", "exit-trap", "subshell-exit-code", "argparse"]

    metrics_ok = "# sprint\nalpha:30\nbeta:25\ngamma:10\n"
    metrics_err = "# sprint\nalpha:40\nERROR:timeout\nbeta:30\n"

    pairs = [
        # Pair 1: Score >= min_score (rc=0, unlinks fail.reason) vs Score < min_score (rc=1, unlinks pass.ok)
        (
            "w55-bash-arg-p1",
            {
                "id": "w55-bash-arg-p1a",
                "argv": ["-i", "in/m.txt", "-m", "50"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ba_1"},
                    "fs": {"in/m.txt": metrics_ok, "out/fail.reason": "old\n"},
                },
                "http": [{"method": "POST", "path": "/v1/score/report", "status": 200, "body": "ok"}],
            },
            {
                "id": "w55-bash-arg-p1b",
                "argv": ["-i", "in/m.txt", "-m", "80"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ba_1"},
                    "fs": {"in/m.txt": metrics_ok, "out/pass.ok": "old\n"},
                },
                "http": [{"method": "POST", "path": "/v1/score/report", "status": 200, "body": "ok"}],
            },
        ),
        # Pair 2: ERROR marker with --strict (rc=2) vs ERROR marker without --strict (rc=0, total=70>=50)
        (
            "w55-bash-arg-p2",
            {
                "id": "w55-bash-arg-p2a",
                "argv": ["--input", "in/m.txt", "--min_score", "50", "--strict"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ba_2"},
                    "fs": {"in/m.txt": metrics_err, "out/pass.ok": "stale\n"},
                },
                "http": [{"method": "POST", "path": "/v1/score/report", "status": 202, "body": "logged"}],
            },
            {
                "id": "w55-bash-arg-p2b",
                "argv": ["--input", "in/m.txt", "--min_score", "50"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ba_2"},
                    "fs": {"in/m.txt": metrics_err, "out/fail.reason": "stale\n"},
                },
                "http": [{"method": "POST", "path": "/v1/score/report", "status": 200, "body": "ok"}],
            },
        ),
        # Pair 3: Refresh mode raises remote floor via 401->refresh->200 (rc=1) vs missing input file (rc=3)
        (
            "w55-bash-arg-p3",
            {
                "id": "w55-bash-arg-p3a",
                "argv": ["-i", "in/m.txt", "-o", "refresh"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ba_stale"},
                    "fs": {"in/m.txt": metrics_ok},
                },
                "http": [
                    {"method": "GET", "path": "/v1/score/floor", "status": 401, "body": "expired"},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "ba_fresh\n"},
                    {"method": "GET", "path": "/v1/score/floor", "status": 200, "body": "90\n"},
                    {"method": "POST", "path": "/v1/score/report", "status": 200, "body": "noted"},
                ],
            },
            {
                "id": "w55-bash-arg-p3b",
                "argv": ["-i", "in/absent.txt", "-o", "check"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ba_stale"},
                    "fs": {"in/m.txt": metrics_ok},
                },
                "http": [],
            },
        ),
    ]

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = export_wave55_c_or_bash_row(
            _mk_bash_task(tid=a["id"], family=family, files=files, entry_file="run.sh", argv=a["argv"], initial_world=a["world"], http_fixtures=a["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="train", tier=4, features=feats,
        )
        rb = export_wave55_c_or_bash_row(
            _mk_bash_task(tid=b["id"], family=family, files=files, entry_file="run.sh", argv=b["argv"], initial_world=b["world"], http_fixtures=b["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="train", tier=4, features=feats,
        )
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


# =============================================================================
# 2. Train Repo 2: martinburger/bash-common-helpers (MIT)
# =============================================================================

COMMON_HELPERS_DRIVER = r'''#!/usr/bin/env bash
set -euo pipefail
source ./http_helper.sh
# Disable ANSI escape color noise by avoiding TTY; source helper library
set +eu
source ./bash-common-helpers.sh
set -euo pipefail

INI_PATH="$1"
SECTION="$2"
API_BASE_URL="${API_BASE_URL:-}"
API_TOKEN="${API_TOKEN:-}"
FINAL_RC=0
STATUS="init"

on_exit() {
  mkdir -p out
  printf 'status=%s rc=%d section=%s\n' "$STATUS" "$FINAL_RC" "$SECTION" > out/cmn_trap.log
}
trap on_exit EXIT
mkdir -p out

# Check file existence inside subshell using cmn_assert_file_exists
EXISTS_RC=0
( cmn_assert_file_exists "$INI_PATH" >/dev/null 2>&1 ) || EXISTS_RC=$?
if [ "$EXISTS_RC" -ne 0 ]; then
  STATUS="missing_ini"
  FINAL_RC=3
  printf 'status=%s file=%s rc=%d\n' "$STATUS" "$INI_PATH" "$FINAL_RC"
  exit "$FINAL_RC"
fi

# Parse INI with cmn_parse_ini_file (real OSS wrapper around read_ini)
cmn_parse_ini_file "$INI_PATH" -p SVC

# Validate required INI variables in a subshell so cmn_die does not skip our reporting
REQ_HOST="SVC__${SECTION}__host"
REQ_PORT="SVC__${SECTION}__port"
ASSERT_RC=0
( cmn_assert_ini_variables_exist "$REQ_HOST" "$REQ_PORT" >/dev/null 2>&1 ) || ASSERT_RC=$?

if [ "$ASSERT_RC" -ne 0 ]; then
  STATUS="missing_keys"
  rm -f out/service.ready
  printf 'missing_required_in=%s\n' "$SECTION" > out/service.err
  FINAL_RC=2
  printf 'status=%s section=%s rc=%d\n' "$STATUS" "$SECTION" "$FINAL_RC"
  exit "$FINAL_RC"
fi

HOST="${!REQ_HOST}"
PORT="${!REQ_PORT}"
TIER_VAR="SVC__${SECTION}__tier"
TIER="${!TIER_VAR:-standard}"

# Pipeline test using PIPESTATUS on port numeric validation
set +e
printf '%s\n' "$PORT" | grep -Eq '^[0-9]+$'
PIPE_MATCH=("${PIPESTATUS[@]}")
set -e

PORT_OK="${PIPE_MATCH[1]}"
REMOTE_CODE="000"
REMOTE_TRIES=0
REMOTE_TAG="none"

if [ "$PORT_OK" -ne 0 ]; then
  STATUS="bad_port"
  rm -f out/service.ready
  printf 'bad_port=%s\n' "$PORT" > out/service.err
  FINAL_RC=4
else
  if [ -n "$API_BASE_URL" ]; then
    http_get_retry "$API_BASE_URL" "/v1/cmn/deploy-tag" "$API_TOKEN" 3
    REMOTE_CODE="$HTTP_CODE"
    REMOTE_TRIES="$HTTP_TRIES"
    REMOTE_TAG="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"
  fi
  rm -f out/service.err
  printf 'host=%s port=%s tier=%s tag=%s\n' "$HOST" "$PORT" "$TIER" "$REMOTE_TAG" > out/service.ready
  STATUS="ready"
  FINAL_RC=0
  if [ -n "$API_BASE_URL" ]; then
    http_post_text "$API_BASE_URL" "/v1/cmn/register" "$API_TOKEN" \
      "section=${SECTION} host=${HOST} port=${PORT} tag=${REMOTE_TAG}"
    REMOTE_CODE="$HTTP_CODE"
  fi
fi

printf 'status=%s host=%s port=%s tier=%s tag=%s tries=%d post=%s rc=%d\n' \
  "$STATUS" "$HOST" "$PORT" "$TIER" "$REMOTE_TAG" "$REMOTE_TRIES" "$REMOTE_CODE" "$FINAL_RC"
exit "$FINAL_RC"
'''


def _build_common_helpers_rows() -> list[dict[str, Any]]:
    repo = "martinburger/bash-common-helpers"
    repo_dir, meta = ensure_oss_repo("bash", repo)
    vendored = read_oss_files(repo_dir, {"bash-common-helpers.sh": "bash-common-helpers.sh"})
    files = {**vendored, "http_helper.sh": BASH_HTTP_HELPER, "run.sh": COMMON_HELPERS_DRIVER}
    oss_files = ["bash-common-helpers.sh"]
    family = "w55-bash-cmn-helpers-subshell"
    feats = ["set-euo-pipefail", "subshell-assert", "pipestatus", "exit-trap", "http-retry"]

    ini_doc = (
        "[api]\n"
        "host=api.cluster.local\n"
        "port=8080\n"
        "tier=gold\n"
        "\n"
        "[broken]\n"
        "host=bad.cluster.local\n"
        "port=notanumber\n"
        "\n"
        "[incomplete]\n"
        "host=onlyhost.local\n"
    )

    pairs = [
        # Pair 1: Valid [api] (503->200 retry + POST, rc=0) vs [incomplete] missing port (subshell assert fails rc=2)
        (
            "w55-bash-cmn-p1",
            {
                "id": "w55-bash-cmn-p1a",
                "argv": ["cfg/svc.ini", "api"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "cmn_1"},
                    "fs": {"cfg/svc.ini": ini_doc, "out/service.err": "old\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/cmn/deploy-tag", "status": 503, "body": "wait"},
                    {"method": "GET", "path": "/v1/cmn/deploy-tag", "status": 200, "body": "rel-44\n"},
                    {"method": "POST", "path": "/v1/cmn/register", "status": 200, "body": "ok"},
                ],
            },
            {
                "id": "w55-bash-cmn-p1b",
                "argv": ["cfg/svc.ini", "incomplete"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "cmn_1"},
                    "fs": {"cfg/svc.ini": ini_doc, "out/service.ready": "stale\n"},
                },
                "http": [],
            },
        ),
        # Pair 2: Valid [api] (rc=0) vs [broken] non-numeric port caught by PIPESTATUS (rc=4)
        (
            "w55-bash-cmn-p2",
            {
                "id": "w55-bash-cmn-p2a",
                "argv": ["cfg/svc.ini", "api"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "cmn_2"},
                    "fs": {"cfg/svc.ini": ini_doc},
                },
                "http": [
                    {"method": "GET", "path": "/v1/cmn/deploy-tag", "status": 200, "body": "rel-50\n"},
                    {"method": "POST", "path": "/v1/cmn/register", "status": 201, "body": "created"},
                ],
            },
            {
                "id": "w55-bash-cmn-p2b",
                "argv": ["cfg/svc.ini", "broken"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "cmn_2"},
                    "fs": {"cfg/svc.ini": ini_doc, "out/service.ready": "stale\n"},
                },
                "http": [],
            },
        ),
        # Pair 3: Missing INI file (subshell cmn_assert_file_exists rc=3) vs Valid minimal INI
        (
            "w55-bash-cmn-p3",
            {
                "id": "w55-bash-cmn-p3a",
                "argv": ["cfg/missing.ini", "api"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "cmn_3"},
                    "fs": {"cfg/svc.ini": ini_doc},
                },
                "http": [],
            },
            {
                "id": "w55-bash-cmn-p3b",
                "argv": ["cfg/min.ini", "worker"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "cmn_3"},
                    "fs": {"cfg/min.ini": "[worker]\nhost=w1.local\nport=9090\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/cmn/deploy-tag", "status": 200, "body": "rel-99\n"},
                    {"method": "POST", "path": "/v1/cmn/register", "status": 200, "body": "ok"},
                ],
            },
        ),
    ]

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = export_wave55_c_or_bash_row(
            _mk_bash_task(tid=a["id"], family=family, files=files, entry_file="run.sh", argv=a["argv"], initial_world=a["world"], http_fixtures=a["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="train", tier=4, features=feats,
        )
        rb = export_wave55_c_or_bash_row(
            _mk_bash_task(tid=b["id"], family=family, files=files, entry_file="run.sh", argv=b["argv"], initial_world=b["world"], http_fixtures=b["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="train", tier=4, features=feats,
        )
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


# =============================================================================
# 3. Train Repo 3: ztombol/bats-support (CC0-1.0)
# =============================================================================

BATS_SUPPORT_DRIVER = r'''#!/usr/bin/env bash
set -euo pipefail
source ./http_helper.sh
source ./src/lang.bash
source ./src/output.bash
source ./src/error.bash

EXPECTED_FILE="$1"
ACTUAL_FILE="$2"
API_BASE_URL="${API_BASE_URL:-}"
API_TOKEN="${API_TOKEN:-}"
FINAL_RC=0

on_exit() {
  mkdir -p out
  printf 'rc=%d exp=%s act=%s\n' "$FINAL_RC" "$EXPECTED_FILE" "$ACTUAL_FILE" > out/bats_trap.log
}
trap on_exit EXIT
mkdir -p out

EXPECTED="$(cat "$EXPECTED_FILE")"
ACTUAL="$(cat "$ACTUAL_FILE")"

# Use real OSS bats-support line-counting & single-line predicates
EXP_LINES="$(batslib_count_lines "$EXPECTED")"
ACT_LINES="$(batslib_count_lines "$ACTUAL")"

SINGLE=0
if batslib_is_single_line "$EXPECTED" "$ACTUAL"; then
  SINGLE=1
fi

MAX_W="$(batslib_get_max_single_line_key_width 'expected' "$EXPECTED" 'actual' "$ACTUAL")"

# Build formatted diagnostic block via pipeline into batslib_decorate
REPORT="$(
  batslib_print_kv_single_or_multi "$MAX_W" \
    'expected' "$EXPECTED" \
    'actual' "$ACTUAL" | batslib_decorate 'verification diff'
)"

POST_CODE="000"
if [ "$EXPECTED" = "$ACTUAL" ]; then
  rm -f out/failure.report
  printf 'match lines=%s single=%d\n' "$EXP_LINES" "$SINGLE" > out/match.ok
  FINAL_RC=0
  if [ -n "$API_BASE_URL" ]; then
    http_post_text "$API_BASE_URL" "/v1/verify/result" "$API_TOKEN" "match=1 lines=${EXP_LINES} single=${SINGLE}"
    POST_CODE="$HTTP_CODE"
  fi
  printf 'verdict=match lines=%s single=%d post=%s rc=%d\n' "$EXP_LINES" "$SINGLE" "$POST_CODE" "$FINAL_RC"
else
  rm -f out/match.ok
  printf '%s\n' "$REPORT" > out/failure.report
  # Verify fail() returns non-zero (1) inside subshell while capturing stderr
  FAIL_RC=0
  ( printf '%s\n' "$REPORT" | fail >/dev/null 2>&1 ) || FAIL_RC=$?
  FINAL_RC="$FAIL_RC"
  if [ -n "$API_BASE_URL" ]; then
    http_post_text "$API_BASE_URL" "/v1/verify/result" "$API_TOKEN" "match=0 exp_lines=${EXP_LINES} act_lines=${ACT_LINES} rc=${FINAL_RC}"
    POST_CODE="$HTTP_CODE"
  fi
  printf 'verdict=mismatch exp_lines=%s act_lines=%s single=%d width=%s post=%s rc=%d\n' \
    "$EXP_LINES" "$ACT_LINES" "$SINGLE" "$MAX_W" "$POST_CODE" "$FINAL_RC"
fi
exit "$FINAL_RC"
'''


def _build_bats_support_rows() -> list[dict[str, Any]]:
    repo = "ztombol/bats-support"
    repo_dir, meta = ensure_oss_repo("bash", repo)
    vendored = read_oss_files(
        repo_dir,
        {
            "src/lang.bash": "src/lang.bash",
            "src/output.bash": "src/output.bash",
            "src/error.bash": "src/error.bash",
        },
    )
    files = {**vendored, "http_helper.sh": BASH_HTTP_HELPER, "run.sh": BATS_SUPPORT_DRIVER}
    oss_files = ["src/lang.bash", "src/output.bash", "src/error.bash"]
    family = "w55-bash-bats-support-format"
    feats = ["set-euo-pipefail", "pipeline-decorate", "subshell-fail-rc", "exit-trap"]

    pairs = [
        # Pair 1: Single-line match (rc=0, unlinks failure.report) vs Single-line mismatch (rc=1, writes failure.report)
        (
            "w55-bash-bats-p1",
            {
                "id": "w55-bash-bats-p1a",
                "argv": ["in/exp.txt", "in/act.txt"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bt_1"},
                    "fs": {"in/exp.txt": "status=green\n", "in/act.txt": "status=green\n", "out/failure.report": "stale\n"},
                },
                "http": [{"method": "POST", "path": "/v1/verify/result", "status": 200, "body": "ok"}],
            },
            {
                "id": "w55-bash-bats-p1b",
                "argv": ["in/exp.txt", "in/act.txt"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bt_1"},
                    "fs": {"in/exp.txt": "status=green\n", "in/act.txt": "status=red\n", "out/match.ok": "stale\n"},
                },
                "http": [{"method": "POST", "path": "/v1/verify/result", "status": 202, "body": "recorded"}],
            },
        ),
        # Pair 2: Multi-line match (single=0, rc=0) vs Multi-line mismatch (single=0, rc=1, multi-line KV report)
        (
            "w55-bash-bats-p2",
            {
                "id": "w55-bash-bats-p2a",
                "argv": ["in/exp.txt", "in/act.txt"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bt_2"},
                    "fs": {"in/exp.txt": "line1\nline2\n", "in/act.txt": "line1\nline2\n"},
                },
                "http": [{"method": "POST", "path": "/v1/verify/result", "status": 200, "body": "ok"}],
            },
            {
                "id": "w55-bash-bats-p2b",
                "argv": ["in/exp.txt", "in/act.txt"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bt_2"},
                    "fs": {"in/exp.txt": "line1\nline2\n", "in/act.txt": "line1\nline2\nline3\n"},
                },
                "http": [{"method": "POST", "path": "/v1/verify/result", "status": 202, "body": "recorded"}],
            },
        ),
        # Pair 3: Single-line vs multi-line asymmetric mismatch vs exact 3-line match
        (
            "w55-bash-bats-p3",
            {
                "id": "w55-bash-bats-p3a",
                "argv": ["in/exp.txt", "in/act.txt"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bt_3"},
                    "fs": {"in/exp.txt": "a\nb\nc\n", "in/act.txt": "a\nb\nc\n"},
                },
                "http": [{"method": "POST", "path": "/v1/verify/result", "status": 200, "body": "ok"}],
            },
            {
                "id": "w55-bash-bats-p3b",
                "argv": ["in/exp.txt", "in/act.txt"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bt_3"},
                    "fs": {"in/exp.txt": "only-one\n", "in/act.txt": "first\nsecond\n"},
                },
                "http": [{"method": "POST", "path": "/v1/verify/result", "status": 202, "body": "recorded"}],
            },
        ),
    ]

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = export_wave55_c_or_bash_row(
            _mk_bash_task(tid=a["id"], family=family, files=files, entry_file="run.sh", argv=a["argv"], initial_world=a["world"], http_fixtures=a["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="train", tier=4, features=feats,
        )
        rb = export_wave55_c_or_bash_row(
            _mk_bash_task(tid=b["id"], family=family, files=files, entry_file="run.sh", argv=b["argv"], initial_world=b["world"], http_fixtures=b["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="train", tier=4, features=feats,
        )
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


# =============================================================================
# 4. Train Repo 4: tests-always-included/wick (MIT)
# =============================================================================

WICK_DRIVER = r'''#!/usr/bin/env bash
set -euo pipefail
source ./http_helper.sh
source ./lib/wick-indirect
source ./lib/wick-indirect-array
source ./lib/wick-strict-run
source ./lib/wick-array-filter
source ./lib/wick-array-join
source ./lib/wick-array-search
source ./lib/wick-argument-string

LIST_FILE="$1"
REQUIRED_SVC="$2"
API_BASE_URL="${API_BASE_URL:-}"
API_TOKEN="${API_TOKEN:-}"
FINAL_RC=0

on_exit() {
  mkdir -p out
  printf 'rc=%d req=%s\n' "$FINAL_RC" "$REQUIRED_SVC" > out/wick_trap.log
}
trap on_exit EXIT
mkdir -p out

is_allowed_service() {
  case "$1" in
    ""|"#"*|debug-*|deprecated-*)
      return 1
      ;;
    *)
      return 0
      ;;
  esac
}

mapfile -t RAW_ITEMS < <(grep -v '^[[:space:]]*$' "$LIST_FILE")

# Real OSS wickArrayFilter runs wickStrictRun in subshells per element!
FILTERED=()
wickArrayFilter FILTERED is_allowed_service "${RAW_ITEMS[@]}"

JOINED=""
wickArrayJoin JOINED "," ${FILTERED[@]+"${FILTERED[@]}"}

QUOTED=""
if [ "${#FILTERED[@]}" -gt 0 ]; then
  wickArgumentString QUOTED "${FILTERED[@]}"
fi

FOUND_IDX="-1"
SEARCH_OK=0
if wickArraySearch FOUND_IDX "$REQUIRED_SVC" ${FILTERED[@]+"${FILTERED[@]}"}; then
  SEARCH_OK=1
fi

REMOTE_POLICY="local"
REFRESHED=0
POST_CODE="000"
if [ -n "$API_BASE_URL" ]; then
  http_get_refresh "$API_BASE_URL" "/v1/wick/allow-empty" "$API_TOKEN"
  API_TOKEN="$HTTP_TOKEN"
  REFRESHED="$HTTP_REFRESHED"
  REMOTE_POLICY="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"
fi

if [ "$SEARCH_OK" -eq 1 ]; then
  rm -f out/missing_svc.err
  printf 'services=%s\nquoted=%s\nindex=%s\npolicy=%s\n' "$JOINED" "$QUOTED" "$FOUND_IDX" "$REMOTE_POLICY" > out/services.manifest
  FINAL_RC=0
elif [ "$REMOTE_POLICY" = "permissive" ] && [ "${#FILTERED[@]}" -gt 0 ]; then
  rm -f out/missing_svc.err
  printf 'services=%s\nwarning=missing:%s\n' "$JOINED" "$REQUIRED_SVC" > out/services.manifest
  FINAL_RC=0
else
  rm -f out/services.manifest
  printf 'missing=%s kept=%d policy=%s\n' "$REQUIRED_SVC" "${#FILTERED[@]}" "$REMOTE_POLICY" > out/missing_svc.err
  FINAL_RC=2
fi

if [ -n "$API_BASE_URL" ]; then
  http_post_text "$API_BASE_URL" "/v1/wick/sync" "$API_TOKEN" \
    "kept=${#FILTERED[@]} found=${SEARCH_OK} idx=${FOUND_IDX} rc=${FINAL_RC}"
  POST_CODE="$HTTP_CODE"
fi

printf 'kept=%d joined=%s found=%d idx=%s policy=%s refreshed=%d post=%s rc=%d\n' \
  "${#FILTERED[@]}" "$JOINED" "$SEARCH_OK" "$FOUND_IDX" "$REMOTE_POLICY" "$REFRESHED" "$POST_CODE" "$FINAL_RC"
exit "$FINAL_RC"
'''


def _build_wick_rows() -> list[dict[str, Any]]:
    repo = "tests-always-included/wick"
    repo_dir, meta = ensure_oss_repo("bash", repo)
    vendored = read_oss_files(
        repo_dir,
        {
            "lib/wick-indirect": "lib/wick-indirect",
            "lib/wick-indirect-array": "lib/wick-indirect-array",
            "lib/wick-strict-run": "lib/wick-strict-run",
            "lib/wick-array-filter": "lib/wick-array-filter",
            "lib/wick-array-join": "lib/wick-array-join",
            "lib/wick-array-search": "lib/wick-array-search",
            "lib/wick-argument-string": "lib/wick-argument-string",
        },
    )
    files = {**vendored, "http_helper.sh": BASH_HTTP_HELPER, "run.sh": WICK_DRIVER}
    oss_files = [
        "lib/wick-indirect", "lib/wick-indirect-array", "lib/wick-strict-run",
        "lib/wick-array-filter", "lib/wick-array-join", "lib/wick-array-search",
        "lib/wick-argument-string",
    ]
    family = "w55-bash-wick-strict-array"
    feats = ["set-euo-pipefail", "strict-run-subshell", "array-filter-search", "exit-trap", "http-refresh"]

    svc_list = "# services\ndebug-proxy\nauth-api\ndeprecated-v1\nbilling-core\nworker-pool\n"
    pairs = [
        # Pair 1: Required service found after filtering (rc=0) vs filtered-out debug-proxy required under strict policy (rc=2)
        (
            "w55-bash-wick-p1",
            {
                "id": "w55-bash-wick-p1a",
                "argv": ["in/svcs.txt", "billing-core"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "wk_1"},
                    "fs": {"in/svcs.txt": svc_list, "out/missing_svc.err": "old\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/wick/allow-empty", "status": 200, "body": "strict\n"},
                    {"method": "POST", "path": "/v1/wick/sync", "status": 200, "body": "ok"},
                ],
            },
            {
                "id": "w55-bash-wick-p1b",
                "argv": ["in/svcs.txt", "debug-proxy"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "wk_1"},
                    "fs": {"in/svcs.txt": svc_list, "out/services.manifest": "stale\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/wick/allow-empty", "status": 200, "body": "strict\n"},
                    {"method": "POST", "path": "/v1/wick/sync", "status": 202, "body": "logged"},
                ],
            },
        ),
        # Pair 2: Missing required service under 401->refresh->permissive (rc=0) vs strict policy (rc=2)
        (
            "w55-bash-wick-p2",
            {
                "id": "w55-bash-wick-p2a",
                "argv": ["in/svcs.txt", "metrics-gw"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "wk_expired"},
                    "fs": {"in/svcs.txt": svc_list},
                },
                "http": [
                    {"method": "GET", "path": "/v1/wick/allow-empty", "status": 401, "body": "expired"},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "wk_new\n"},
                    {"method": "GET", "path": "/v1/wick/allow-empty", "status": 200, "body": "permissive\n"},
                    {"method": "POST", "path": "/v1/wick/sync", "status": 200, "body": "ok"},
                ],
            },
            {
                "id": "w55-bash-wick-p2b",
                "argv": ["in/svcs.txt", "metrics-gw"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "wk_valid"},
                    "fs": {"in/svcs.txt": svc_list},
                },
                "http": [
                    {"method": "GET", "path": "/v1/wick/allow-empty", "status": 200, "body": "strict\n"},
                    {"method": "POST", "path": "/v1/wick/sync", "status": 202, "body": "rejected"},
                ],
            },
        ),
        # Pair 3: All items filtered out (kept=0, rc=2) vs single matching item with space (kept=1, rc=0)
        (
            "w55-bash-wick-p3",
            {
                "id": "w55-bash-wick-p3a",
                "argv": ["in/svcs.txt", "edge api"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "wk_3"},
                    "fs": {"in/svcs.txt": "debug-one\nedge api\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/wick/allow-empty", "status": 200, "body": "strict\n"},
                    {"method": "POST", "path": "/v1/wick/sync", "status": 200, "body": "ok"},
                ],
            },
            {
                "id": "w55-bash-wick-p3b",
                "argv": ["in/svcs.txt", "edge api"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "wk_3"},
                    "fs": {"in/svcs.txt": "debug-one\ndeprecated-two\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/wick/allow-empty", "status": 200, "body": "permissive\n"},
                    {"method": "POST", "path": "/v1/wick/sync", "status": 202, "body": "empty"},
                ],
            },
        ),
    ]

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = export_wave55_c_or_bash_row(
            _mk_bash_task(tid=a["id"], family=family, files=files, entry_file="run.sh", argv=a["argv"], initial_world=a["world"], http_fixtures=a["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="train", tier=4, features=feats,
        )
        rb = export_wave55_c_or_bash_row(
            _mk_bash_task(tid=b["id"], family=family, files=files, entry_file="run.sh", argv=b["argv"], initial_world=b["world"], http_fixtures=b["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="train", tier=4, features=feats,
        )
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


# =============================================================================
# 5. Eval Repo 5: bashup/loco (MIT)
# =============================================================================

LOCO_DRIVER = r'''#!/usr/bin/env bash
set -euo pipefail
source ./http_helper.sh
# Source real OSS bashup/loco (guarded so loco_main does not auto-run on source)
set +u
source ./bin/loco
set -euo pipefail

BASE_DIR="$1"
TARGET_REL="$2"
CMD_NAME="$3"
API_BASE_URL="${API_BASE_URL:-}"
API_TOKEN="${API_TOKEN:-}"
FINAL_RC=0

on_exit() {
  mkdir -p out
  printf 'cmd=%s rc=%d target=%s\n' "$CMD_NAME" "$FINAL_RC" "$TARGET_REL" > out/loco_trap.log
}
trap on_exit EXIT
mkdir -p out

# Use real OSS realpath.absolute, realpath.relative, realpath.dirname, realpath.basename
realpath.absolute "$BASE_DIR"
ABS_BASE="$REPLY"
realpath.absolute "$BASE_DIR/$TARGET_REL"
ABS_TARGET="$REPLY"
realpath.relative "$ABS_TARGET" "$ABS_BASE"
REL_NORM="$REPLY"
realpath.basename "$ABS_TARGET"
BASE_NAME="$REPLY"

# Guard against path traversal escaping BASE_DIR using subshell + pipeline
ESCAPED=0
if printf '%s\n' "$REL_NORM" | grep -Eq '^\.\.(/|$)'; then
  ESCAPED=1
fi

if [ "$ESCAPED" -eq 1 ]; then
  rm -f out/loco.applied
  printf 'escaped=%s base=%s\n' "$REL_NORM" "$BASE_NAME" > out/loco.blocked
  FINAL_RC=4
  printf 'state=blocked rel=%s base=%s rc=%d\n' "$REL_NORM" "$BASE_NAME" "$FINAL_RC"
  exit "$FINAL_RC"
fi

# Define loco task handlers and dispatch via real OSS loco_do in controlled error capture
task_build() {
  local f="$1"
  [ -f "$f" ] || return 3
  local lines
  lines="$(wc -l < "$f" | tr -d ' ')"
  printf 'built=%s lines=%s\n' "$f" "$lines" > out/loco.applied
  printf 'build_lines=%s' "$lines"
}
task_check() {
  local f="$1"
  [ -f "$f" ] || return 3
  if grep -q 'FAIL' "$f"; then
    return 1
  fi
  printf 'checked=%s ok=1\n' "$f" > out/loco.applied
  printf 'check=pass'
}

DISPATCH_OUT=""
DISPATCH_RC=0
if [ "$CMD_NAME" = "build" ]; then
  DISPATCH_OUT="$(task_build "$TARGET_REL")" || DISPATCH_RC=$?
elif [ "$CMD_NAME" = "check" ]; then
  DISPATCH_OUT="$(task_check "$TARGET_REL")" || DISPATCH_RC=$?
else
  DISPATCH_RC=2
fi

POST_CODE="000"
TRIES=0
if [ "$DISPATCH_RC" -ne 0 ]; then
  rm -f out/loco.applied
  printf 'cmd=%s target=%s rc=%d\n' "$CMD_NAME" "$REL_NORM" "$DISPATCH_RC" > out/loco.failed
  FINAL_RC="$DISPATCH_RC"
else
  rm -f out/loco.blocked out/loco.failed
  if [ -n "$API_BASE_URL" ]; then
    http_get_retry "$API_BASE_URL" "/v1/loco/stamp" "$API_TOKEN" 3
    TRIES="$HTTP_TRIES"
    STAMP="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"
    printf 'stamp=%s\n' "$STAMP" >> out/loco.applied
    http_post_text "$API_BASE_URL" "/v1/loco/done" "$API_TOKEN" \
      "cmd=${CMD_NAME} rel=${REL_NORM} out=${DISPATCH_OUT} stamp=${STAMP}"
    POST_CODE="$HTTP_CODE"
  fi
  FINAL_RC=0
fi

printf 'state=%s cmd=%s rel=%s base=%s detail=%s tries=%d post=%s rc=%d\n' \
  "$([ "$FINAL_RC" -eq 0 ] && echo ok || echo fail)" \
  "$CMD_NAME" "$REL_NORM" "$BASE_NAME" "${DISPATCH_OUT:-none}" "$TRIES" "$POST_CODE" "$FINAL_RC"
exit "$FINAL_RC"
'''


def _build_loco_eval_rows() -> list[dict[str, Any]]:
    repo = "bashup/loco"
    repo_dir, meta = ensure_oss_repo("bash", repo)
    vendored = read_oss_files(repo_dir, {"bin/loco": "bin/loco"})
    files = {**vendored, "http_helper.sh": BASH_HTTP_HELPER, "run.sh": LOCO_DRIVER}
    oss_files = ["bin/loco"]
    family = "w55-bash-loco-realpath-exit"
    feats = ["set-euo-pipefail", "realpath-traversal", "subshell-cmd-rc", "exit-trap", "http-retry"]

    pairs = [
        # Pair 1: Valid nested path build (503->200 retry + POST, rc=0) vs Path traversal escaping base (rc=4)
        (
            "w55-bash-loco-p1",
            {
                "id": "w55-bash-loco-p1a",
                "argv": [".", "proj/sub/../src/app.txt", "build"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lc_1"},
                    "fs": {"proj/src/app.txt": "line1\nline2\nline3\n", "out/loco.blocked": "old\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/loco/stamp", "status": 503, "body": "busy"},
                    {"method": "GET", "path": "/v1/loco/stamp", "status": 200, "body": "st-77\n"},
                    {"method": "POST", "path": "/v1/loco/done", "status": 200, "body": "ok"},
                ],
            },
            {
                "id": "w55-bash-loco-p1b",
                "argv": ["proj/src", "../../etc/secret.txt", "build"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lc_1"},
                    "fs": {"proj/src/app.txt": "line1\n", "out/loco.applied": "stale\n"},
                },
                "http": [],
            },
        ),
        # Pair 2: check passes (rc=0) vs check hits FAIL line in subshell (rc=1)
        (
            "w55-bash-loco-p2",
            {
                "id": "w55-bash-loco-p2a",
                "argv": [".", "proj/spec.txt", "check"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lc_2"},
                    "fs": {"proj/spec.txt": "OK test1\nOK test2\n"},
                },
                "http": [
                    {"method": "GET", "path": "/v1/loco/stamp", "status": 200, "body": "st-88\n"},
                    {"method": "POST", "path": "/v1/loco/done", "status": 200, "body": "ok"},
                ],
            },
            {
                "id": "w55-bash-loco-p2b",
                "argv": [".", "proj/spec.txt", "check"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lc_2"},
                    "fs": {"proj/spec.txt": "OK test1\nFAIL test2\n", "out/loco.applied": "stale\n"},
                },
                "http": [],
            },
        ),
        # Pair 3: missing target file (rc=3) vs unknown command (rc=2)
        (
            "w55-bash-loco-p3",
            {
                "id": "w55-bash-loco-p3a",
                "argv": [".", "proj/missing.txt", "build"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lc_3"},
                    "fs": {"proj/spec.txt": "OK\n"},
                },
                "http": [],
            },
            {
                "id": "w55-bash-loco-p3b",
                "argv": [".", "proj/spec.txt", "unknown_cmd"],
                "world": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lc_3"},
                    "fs": {"proj/spec.txt": "OK\n"},
                },
                "http": [],
            },
        ),
    ]

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = export_wave55_c_or_bash_row(
            _mk_bash_task(tid=a["id"], family=family, files=files, entry_file="run.sh", argv=a["argv"], initial_world=a["world"], http_fixtures=a["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="a", split="eval", tier=4, features=feats,
        )
        rb = export_wave55_c_or_bash_row(
            _mk_bash_task(tid=b["id"], family=family, files=files, entry_file="run.sh", argv=b["argv"], initial_world=b["world"], http_fixtures=b["http"]),
            oss_meta=meta, oss_files=oss_files, pair_id=pid, pair_role="b", split="eval", tier=4, features=feats,
        )
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


def build_track_bash_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fn in (
        _build_argparse_rows,
        _build_common_helpers_rows,
        _build_bats_support_rows,
        _build_wick_rows,
        _build_loco_eval_rows,
    ):
        rows.extend(fn())
    return rows


if __name__ == "__main__":
    rs = build_track_bash_rows()
    print(f"Track 2 (bash_exit_pipeline_stateful): {len(rs)} rows built OK")
