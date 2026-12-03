#!/usr/bin/env python3
"""Wave 48 — Track B: Real-OSS Bash subshells / quoting / pipes / exit-codes / test-harnesses.

5 brand-new disjoint permissive-licensed GitHub OSS Bash repos x 6 tasks (3 divergent pairs) = 30 rows:
  Train (4 repos, 24 rows):
    1. bats-core/bats-assert  (CC0-1.0) - test assertion library (assert_success/failure/output/equal)
    2. bats-core/bats-file    (CC0-1.0) - filesystem test-harness library (assert_file_exists/not_empty/contains/equal)
    3. torokmark/assert.sh    (MIT)     - pure-Bash test assertion harness (assert_eq/contain/array_eq/gt)
    4. shellspec/shellspec    (MIT)     - POSIX/Bash BDD test-harness semver & quoting/string utilities
  Eval (1 repo, 6 rows):
    5. ko1nksm/readlinkf      (CC0-1.0) - pure POSIX/Bash symlink & canonical path resolver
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

BATS_SHIM_HELPER = r'''#!/usr/bin/env bash
batslib_err() {
  if [ "$#" -gt 0 ]; then
    printf '%s\n' "$@" >&2
  else
    cat >&2
  fi
}

batslib_decorate() {
  local title="$1"
  printf -- '-- %s --\n' "$title"
  cat
  printf -- '--\n'
}

batslib_print_kv_single() {
  local width="$1"
  shift
  while [ "$#" -ge 2 ]; do
    printf "%-${width}s : %s\n" "$1" "$2"
    shift 2
  done
}

batslib_print_kv_single_or_multi() {
  batslib_print_kv_single "$@"
}

batslib_get_max_single_line_key_width() {
  printf '%s' '10'
}

fail() {
  if [ "$#" -gt 0 ]; then
    printf '%s\n' "$*" >&2
  else
    cat >&2
  fi
  return 1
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


# ===========================================================================
# Repo 1 (Train): bats-core/bats-assert (CC0-1.0)
# ===========================================================================

BASH_BATS_ASSERT_ENTRY = r'''#!/usr/bin/env bash
set -uo pipefail
source lib/http.sh
source lib/bats_shim.sh
source vendor/assert_equal.bash
source vendor/assert_success.bash
source vendor/assert_failure.bash
source vendor/assert_output.bash

mkdir -p out state
spec_file="$1"
base="${API_BASE_URL:-}"
token="${API_TOKEN:-}"
expected_tag="${EXPECT_TAG:-READY}"

passed=0
failed=0
report=""

while IFS='|' read -r name cmd_kind payload expect_rc expect_sub; do
  [ -z "$name" ] && continue
  if [ "$cmd_kind" = "pipe" ]; then
    output="$(set -o pipefail; printf '%s\n' "$payload" | tr 'a-z' 'A-Z' | grep -F "$expected_tag")"
    status=$?
  elif [ "$cmd_kind" = "subshell_exit" ]; then
    output="$( ( printf '%s' "$payload"; exit "${expect_rc}" ) )"
    status=$?
  else
    output="$(printf '%s' "$payload")"
    status=0
  fi

  ok=1
  if [ "$expect_rc" = "0" ]; then
    assert_success >/dev/null 2>&1 || ok=0
  else
    assert_failure "$expect_rc" >/dev/null 2>&1 || ok=0
  fi
  if [ "$ok" -eq 1 ] && [ -n "$expect_sub" ]; then
    assert_output --partial "$expect_sub" >/dev/null 2>&1 || ok=0
  fi

  if [ "$ok" -eq 1 ]; then
    passed=$((passed + 1))
    report="${report}${name}=PASS\n"
  else
    failed=$((failed + 1))
    report="${report}${name}=FAIL(rc=${status})\n"
  fi
done < "$spec_file"

printf '%b' "$report" > out/suite.txt

http_code="000"
if [ -n "$base" ]; then
  if [ "$failed" -eq 0 ]; then
    http_post_text "$base" "/v1/ci/pass" "$token" "passed=${passed}&failed=0"
    http_code="$HTTP_CODE"
    rm -f state/suite.failed
  else
    http_get_retry "$base" "/v1/ci/triage" "$token" 2
    http_code="$HTTP_CODE"
    printf 'failed=%d\n' "$failed" > state/suite.failed
  fi
fi

printf 'passed=%d failed=%d http=%s\n' "$passed" "$failed" "$http_code"
[ "$failed" -eq 0 ] || exit 1
'''


# ===========================================================================
# Repo 2 (Train): bats-core/bats-file (CC0-1.0)
# ===========================================================================

BASH_BATS_FILE_ENTRY = r'''#!/usr/bin/env bash
set -uo pipefail
source lib/http.sh
source lib/bats_shim.sh
source vendor/file.bash

mkdir -p out state
manifest="$1"
base="${API_BASE_URL:-}"
token="${API_TOKEN:-}"
strict_eq="${CHECK_GOLDEN:-0}"

ok_cnt=0
err_cnt=0
summary=""

while IFS='|' read -r kind target arg; do
  [ -z "$kind" ] && continue
  rc=0
  case "$kind" in
    exists)
      assert_file_exists "$target" >/dev/null 2>&1 || rc=$?
      ;;
    nonempty)
      assert_file_not_empty "$target" >/dev/null 2>&1 || rc=$?
      ;;
    contains)
      assert_file_contains "$target" "$arg" >/dev/null 2>&1 || rc=$?
      ;;
    equal)
      assert_files_equal "$target" "$arg" >/dev/null 2>&1 || rc=$?
      ;;
    *)
      rc=2
      ;;
  esac
  if [ "$rc" -eq 0 ]; then
    ok_cnt=$((ok_cnt + 1))
    summary="${summary}${kind}:${target}=OK\n"
  else
    err_cnt=$((err_cnt + 1))
    summary="${summary}${kind}:${target}=FAIL\n"
  fi
done < "$manifest"

if [ "$strict_eq" = "1" ] && [ -f "data/actual.cfg" ] && [ -f "data/golden.cfg" ]; then
  if ! ( assert_files_equal "data/actual.cfg" "data/golden.cfg" >/dev/null 2>&1 ); then
    err_cnt=$((err_cnt + 1))
    summary="${summary}golden=MISMATCH\n"
  else
    ok_cnt=$((ok_cnt + 1))
    summary="${summary}golden=MATCH\n"
  fi
fi

printf '%b' "$summary" > out/fs_audit.txt

http_code="000"
refreshed="0"
if [ -n "$base" ]; then
  http_get_refresh "$base" "/v1/fs-policy" "$token"
  http_code="$HTTP_CODE"
  refreshed="$HTTP_REFRESHED"
  if [ "$err_cnt" -gt 0 ]; then
    http_post_text "$base" "/v1/fs-alert" "$HTTP_TOKEN" "ok=${ok_cnt}&err=${err_cnt}"
    printf 'errors=%d\n' "$err_cnt" > state/fs.dirty
  else
    rm -f state/fs.dirty
  fi
fi

printf 'ok=%d err=%d refreshed=%s http=%s\n' "$ok_cnt" "$err_cnt" "$refreshed" "$http_code"
[ "$err_cnt" -eq 0 ] || exit 2
'''


# ===========================================================================
# Repo 3 (Train): torokmark/assert.sh (MIT)
# ===========================================================================

BASH_TOROKMARK_ASSERT_ENTRY = r'''#!/usr/bin/env bash
set -uo pipefail
source lib/http.sh
source vendor/assert.sh

mkdir -p out state
csv_file="$1"
min_score="${MIN_SCORE:-50}"
req_role="${REQ_ROLE:-admin}"
base="${API_BASE_URL:-}"
token="${API_TOKEN:-}"

# Parse CSV with strict quoting & pipes; preserve spaces in fields
names=()
scores=()
roles=()
while IFS=',' read -r nm sc rl; do
  [ -z "$nm" ] && continue
  names+=("$nm")
  scores+=("$sc")
  roles+=("$rl")
done < "$csv_file"

pass_n=0
fail_n=0
lines_out=""
for i in "${!names[@]}"; do
  nm="${names[$i]}"
  sc="${scores[$i]}"
  rl="${roles[$i]}"
  ok=1
  assert_not_empty "$nm" >/dev/null 2>&1 || ok=0
  assert_ge "$sc" "$min_score" >/dev/null 2>&1 || ok=0
  assert_contain "$rl" "$req_role" >/dev/null 2>&1 || ok=0
  if [ "$ok" -eq 1 ]; then
    pass_n=$((pass_n + 1))
    lines_out="${lines_out}${nm}|${sc}|PASS\n"
  else
    fail_n=$((fail_n + 1))
    lines_out="${lines_out}${nm}|${sc}|FAIL\n"
  fi
done

# Compare expected count via subshell pipe
total_rows="$(printf '%s\n' "${names[@]}" | wc -l | tr -d ' ')"
assert_eq "$total_rows" "$((pass_n + fail_n))" >/dev/null 2>&1
eq_rc=$?

printf '%b' "$lines_out" > out/assertions.log

http_code="000"
if [ -n "$base" ]; then
  if [ "$fail_n" -eq 0 ] && [ "$eq_rc" -eq 0 ]; then
    http_post_text "$base" "/v1/approve" "$token" "pass=${pass_n}&total=${total_rows}"
    http_code="$HTTP_CODE"
    rm -f state/review.pending
  else
    http_get_retry "$base" "/v1/policy" "$token" 2
    http_code="$HTTP_CODE"
    printf 'fail=%d\n' "$fail_n" > state/review.pending
  fi
fi

printf 'total=%s pass=%d fail=%d eq_rc=%d http=%s\n' "$total_rows" "$pass_n" "$fail_n" "$eq_rc" "$http_code"
[ "$fail_n" -eq 0 ] || exit 3
'''


# ===========================================================================
# Repo 4 (Train): shellspec/shellspec (MIT)
# ===========================================================================

BASH_SHELLSPEC_ENTRY = r'''#!/usr/bin/env bash
set -o pipefail
SHELLSPEC_PRINTF=printf
source lib/http.sh
source vendor/semver.sh
source vendor/general.sh

mkdir -p out state
rel_file="$1"
base="${API_BASE_URL:-}"
token="${API_TOKEN:-}"

min_ver="${MIN_VER:-1.0.0}"
refreshed="0"
http_code="000"
if [ -n "$base" ]; then
  http_get_refresh "$base" "/v1/min-version" "$token"
  http_code="$HTTP_CODE"
  refreshed="$HTTP_REFRESHED"
  if [ "$http_code" = "200" ] && [ -n "$HTTP_BODY" ]; then
    min_ver="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"
  fi
fi

accepted=()
rejected=()
while IFS= read -r raw_line || [ -n "$raw_line" ]; do
  ver="$raw_line"
  shellspec_trim ver "$ver"
  [ -z "$ver" ] && continue
  if check_semver "$ver" && semver "$ver" -ge "$min_ver"; then
    escaped="$ver"
    shellspec_escape_quote escaped
    accepted+=("$escaped")
  else
    rejected+=("$ver")
  fi
done < "$rel_file"

joined_ok=""
if [ "${#accepted[@]}" -gt 0 ]; then
  shellspec_join joined_ok "," "${accepted[@]}"
fi
joined_bad=""
if [ "${#rejected[@]}" -gt 0 ]; then
  shellspec_join joined_bad "," "${rejected[@]}"
fi

printf 'min=%s\naccepted=%s\nrejected=%s\n' "$min_ver" "$joined_ok" "$joined_bad" > out/release_gate.txt

if [ "${#rejected[@]}" -eq 0 ] && [ "${#accepted[@]}" -gt 0 ]; then
  if [ -n "$base" ]; then
    http_post_text "$base" "/v1/release/promote" "${HTTP_TOKEN:-$token}" "versions=${joined_ok}"
  fi
  rm -f state/release.hold
  rc=0
else
  printf 'blocked=%d\n' "${#rejected[@]}" > state/release.hold
  rc=4
fi

printf 'min=%s ok=%d bad=%d refreshed=%s http=%s\n' "$min_ver" "${#accepted[@]}" "${#rejected[@]}" "$refreshed" "$http_code"
exit "$rc"
'''


# ===========================================================================
# Repo 5 (Eval): ko1nksm/readlinkf (CC0-1.0)
# ===========================================================================

BASH_READLINKF_ENTRY = r'''#!/usr/bin/env bash
set -uo pipefail
source lib/http.sh
source vendor/readlinkf.sh

mkdir -p out state
paths_file="$1"
base="${API_BASE_URL:-}"
token="${API_TOKEN:-}"
allow_prefix="${ALLOW_PREFIX:-assets/}"
root_dir="$(pwd -P)"

safe_n=0
blocked_n=0
tsv=""

while IFS= read -r raw_path || [ -n "$raw_path" ]; do
  [ -z "$raw_path" ] && continue
  # Run readlinkf_posix inside subshell so cd -P never mutates parent shell CWD!
  resolved="$( ( readlinkf_posix "$raw_path" ) 2>/dev/null )"
  rc=$?
  if [ "$rc" -ne 0 ] || [ -z "$resolved" ]; then
    blocked_n=$((blocked_n + 1))
    tsv="${tsv}${raw_path}\tERR\tUNRESOLVED\n"
    continue
  fi
  case "$resolved" in
    "${root_dir}/"*)
      rel="${resolved#${root_dir}/}"
      ;;
    *)
      rel="OUTSIDE"
      ;;
  esac
  if [ "$rel" != "OUTSIDE" ] && [[ "$rel" == "${allow_prefix}"* ]]; then
    safe_n=$((safe_n + 1))
    tsv="${tsv}${raw_path}\tOK\t${rel}\n"
  else
    blocked_n=$((blocked_n + 1))
    tsv="${tsv}${raw_path}\tBLOCKED\t${rel}\n"
  fi
done < "$paths_file"

printf '%b' "$tsv" > out/resolved.tsv

http_code="000"
tries="0"
if [ -n "$base" ]; then
  if [ "$blocked_n" -gt 0 ]; then
    http_post_text "$base" "/v1/sec/path-violation" "$token" "safe=${safe_n}&blocked=${blocked_n}"
    http_code="$HTTP_CODE"
    tries="1"
    printf 'blocked=%d\n' "$blocked_n" > state/violation.flag
  else
    http_get_retry "$base" "/v1/sec/ack" "$token" 2
    http_code="$HTTP_CODE"
    tries="$HTTP_TRIES"
    rm -f state/violation.flag
  fi
fi

printf 'safe=%d blocked=%d http=%s tries=%s\n' "$safe_n" "$blocked_n" "$http_code" "$tries"
[ "$blocked_n" -eq 0 ] || exit 5
'''


def build_track_b_bash_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    repo_specs: list[dict[str, Any]] = [
        # ---- Train 1: bats-core/bats-assert ----
        {
            "repo": "bats-core/bats-assert",
            "split": "train",
            "file_map": {
                "vendor/assert_equal.bash": "src/assert_equal.bash",
                "vendor/assert_success.bash": "src/assert_success.bash",
                "vendor/assert_failure.bash": "src/assert_failure.bash",
                "vendor/assert_output.bash": "src/assert_output.bash",
            },
            "extra_files": {"lib/bats_shim.sh": BATS_SHIM_HELPER},
            "entry_file": "run_asserts.sh",
            "entry_src": BASH_BATS_ASSERT_ENTRY,
            "family": "w48-bash-bats-assert",
            "pairs": [
                {
                    "pair_id": "w48-bash-bassert-p1",
                    "id_a": "w48-bash-bassert-p1a",
                    "id_b": "w48-bash-bassert-p1b",
                    "argv_a": ["data/cases.psv"],
                    "argv_b": ["data/cases.psv"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ba-1", "EXPECT_TAG": "READY"},
                        "fs": {
                            "data/cases.psv": "t1|pipe|service ready now|0|READY\nt2|subshell_exit|boom msg|2|boom\n",
                            "state/suite.failed": "failed=1\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ba-1", "EXPECT_TAG": "ONLINE"},
                        "fs": {
                            "data/cases.psv": "t1|pipe|service ready now|0|READY\nt2|subshell_exit|boom msg|2|boom\n",
                            "state/suite.failed": "failed=1\n",
                        },
                    },
                    "http_a": [
                        {"method": "POST", "url": "http://api.local/v1/ci/pass", "status": 200, "body": "green"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/ci/triage", "status": 503, "body": "busy"},
                        {"method": "GET", "url": "http://api.local/v1/ci/triage", "status": 200, "body": "triaged"},
                    ],
                    "features": ["bats-assert", "pipefail", "subshell-exit", "fs-unlink"],
                },
                {
                    "pair_id": "w48-bash-bassert-p2",
                    "id_a": "w48-bash-bassert-p2a",
                    "id_b": "w48-bash-bassert-p2b",
                    "argv_a": ["data/cases.psv"],
                    "argv_b": ["data/cases.psv"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ba-2", "EXPECT_TAG": "OK"},
                        "fs": {
                            "data/cases.psv": "c1|echo|hello world ok|0|world\nc2|subshell_exit|denied|4|denied\n",
                            "state/suite.failed": "old\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ba-2", "EXPECT_TAG": "OK"},
                        "fs": {
                            "data/cases.psv": "c1|echo|hello world ok|0|missing\nc2|subshell_exit|denied|4|denied\n",
                        },
                    },
                    "http_a": [
                        {"method": "POST", "url": "http://api.local/v1/ci/pass", "status": 201, "body": "ok"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/ci/triage", "status": 200, "body": "opened"},
                    ],
                    "features": ["bats-assert", "assert-output-partial", "nonzero-exit"],
                },
                {
                    "pair_id": "w48-bash-bassert-p3",
                    "id_a": "w48-bash-bassert-p3a",
                    "id_b": "w48-bash-bassert-p3b",
                    "argv_a": ["data/cases.psv"],
                    "argv_b": ["data/cases.psv"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ba-3", "EXPECT_TAG": "PASS"},
                        "fs": {
                            "data/cases.psv": "p1|pipe|step pass done|0|PASS\np2|pipe|build pass|0|BUILD\n",
                            "state/suite.failed": "1\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ba-3", "EXPECT_TAG": "PASS"},
                        "fs": {
                            "data/cases.psv": "p1|pipe|step pass done|0|PASS\np2|pipe|build warn|0|BUILD\n",
                        },
                    },
                    "http_a": [
                        {"method": "POST", "url": "http://api.local/v1/ci/pass", "status": 200, "body": "ok"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/ci/triage", "status": 429, "body": "wait"},
                        {"method": "GET", "url": "http://api.local/v1/ci/triage", "status": 200, "body": "logged"},
                    ],
                    "features": ["bats-assert", "pipe-tr-grep", "retry-429"],
                },
            ],
        },
        # ---- Train 2: bats-core/bats-file ----
        {
            "repo": "bats-core/bats-file",
            "split": "train",
            "file_map": {"vendor/file.bash": "src/file.bash"},
            "extra_files": {"lib/bats_shim.sh": BATS_SHIM_HELPER},
            "entry_file": "audit_files.sh",
            "entry_src": BASH_BATS_FILE_ENTRY,
            "family": "w48-bash-bats-file",
            "pairs": [
                {
                    "pair_id": "w48-bash-bfile-p1",
                    "id_a": "w48-bash-bfile-p1a",
                    "id_b": "w48-bash-bfile-p1b",
                    "argv_a": ["data/checks.psv"],
                    "argv_b": ["data/checks.psv"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "old-bf", "CHECK_GOLDEN": "1"},
                        "fs": {
                            "data/checks.psv": "exists|data/app config.ini|\nnonempty|data/app config.ini|\ncontains|data/app config.ini|mode=prod\n",
                            "data/app config.ini": "mode=prod\nport=8080\n",
                            "data/actual.cfg": "k=1\n",
                            "data/golden.cfg": "k=1\n",
                            "state/fs.dirty": "old\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "live-bf", "CHECK_GOLDEN": "1"},
                        "fs": {
                            "data/checks.psv": "exists|data/app config.ini|\nnonempty|data/app config.ini|\ncontains|data/app config.ini|mode=prod\n",
                            "data/app config.ini": "mode=prod\nport=8080\n",
                            "data/actual.cfg": "k=2\n",
                            "data/golden.cfg": "k=1\n",
                        },
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/fs-policy", "status": 401, "body": "expired"},
                        {"method": "POST", "url": "http://api.local/v1/auth/refresh", "status": 200, "body": "fresh-bf\n"},
                        {"method": "GET", "url": "http://api.local/v1/fs-policy", "status": 200, "body": "strict"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/fs-policy", "status": 200, "body": "strict"},
                        {"method": "POST", "url": "http://api.local/v1/fs-alert", "status": 200, "body": "alerted"},
                    ],
                    "features": ["bats-file", "quoted-spaces-path", "auth-refresh", "fs-unlink"],
                },
                {
                    "pair_id": "w48-bash-bfile-p2",
                    "id_a": "w48-bash-bfile-p2a",
                    "id_b": "w48-bash-bfile-p2b",
                    "argv_a": ["data/checks.psv"],
                    "argv_b": ["data/checks.psv"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bf-2", "CHECK_GOLDEN": "0"},
                        "fs": {
                            "data/checks.psv": "exists|data/a.txt|\nnonempty|data/a.txt|\nequal|data/a.txt|data/b.txt\n",
                            "data/a.txt": "alpha\nbeta\n",
                            "data/b.txt": "alpha\nbeta\n",
                            "state/fs.dirty": "1\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bf-2", "CHECK_GOLDEN": "0"},
                        "fs": {
                            "data/checks.psv": "exists|data/a.txt|\nnonempty|data/a.txt|\nequal|data/a.txt|data/b.txt\n",
                            "data/a.txt": "",
                            "data/b.txt": "alpha\nbeta\n",
                        },
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/fs-policy", "status": 200, "body": "ok"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/fs-policy", "status": 200, "body": "ok"},
                        {"method": "POST", "url": "http://api.local/v1/fs-alert", "status": 202, "body": "queued"},
                    ],
                    "features": ["bats-file", "empty-file-check", "cmp-equal"],
                },
                {
                    "pair_id": "w48-bash-bfile-p3",
                    "id_a": "w48-bash-bfile-p3a",
                    "id_b": "w48-bash-bfile-p3b",
                    "argv_a": ["data/checks.psv"],
                    "argv_b": ["data/checks.psv"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bf-3", "CHECK_GOLDEN": "0"},
                        "fs": {
                            "data/checks.psv": "exists|data/missing.txt|\ncontains|data/log.txt|READY\n",
                            "data/log.txt": "READY=1\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bf-3", "CHECK_GOLDEN": "0"},
                        "fs": {
                            "data/checks.psv": "exists|data/present.txt|\ncontains|data/log.txt|READY\n",
                            "data/present.txt": "ok\n",
                            "data/log.txt": "READY=1\n",
                            "state/fs.dirty": "stale\n",
                        },
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/fs-policy", "status": 200, "body": "ok"},
                        {"method": "POST", "url": "http://api.local/v1/fs-alert", "status": 200, "body": "notified"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/fs-policy", "status": 200, "body": "ok"},
                    ],
                    "features": ["bats-file", "missing-file-fail", "grep-contains"],
                },
            ],
        },
        # ---- Train 3: torokmark/assert.sh ----
        {
            "repo": "torokmark/assert.sh",
            "split": "train",
            "file_map": {"vendor/assert.sh": "assert.sh"},
            "extra_files": {},
            "entry_file": "verify_roster.sh",
            "entry_src": BASH_TOROKMARK_ASSERT_ENTRY,
            "family": "w48-bash-assert-sh",
            "pairs": [
                {
                    "pair_id": "w48-bash-tassert-p1",
                    "id_a": "w48-bash-tassert-p1a",
                    "id_b": "w48-bash-tassert-p1b",
                    "argv_a": ["data/users.csv"],
                    "argv_b": ["data/users.csv"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ta-1", "MIN_SCORE": "50", "REQ_ROLE": "admin"},
                        "fs": {
                            "data/users.csv": "Alice Smith,80,org-admin\nBob Jones,65,super-admin\n",
                            "state/review.pending": "fail=1\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ta-1", "MIN_SCORE": "75", "REQ_ROLE": "admin"},
                        "fs": {
                            "data/users.csv": "Alice Smith,80,org-admin\nBob Jones,65,super-admin\n",
                            "state/review.pending": "fail=1\n",
                        },
                    },
                    "http_a": [
                        {"method": "POST", "url": "http://api.local/v1/approve", "status": 200, "body": "approved"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/policy", "status": 503, "body": "wait"},
                        {"method": "GET", "url": "http://api.local/v1/policy", "status": 200, "body": "hold"},
                    ],
                    "features": ["torokmark-assert", "quoted-arrays", "subshell-pipe", "fs-unlink"],
                },
                {
                    "pair_id": "w48-bash-tassert-p2",
                    "id_a": "w48-bash-tassert-p2a",
                    "id_b": "w48-bash-tassert-p2b",
                    "argv_a": ["data/users.csv"],
                    "argv_b": ["data/users.csv"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ta-2", "MIN_SCORE": "40", "REQ_ROLE": "ops"},
                        "fs": {
                            "data/users.csv": "Cara Lee,55,ops-lead\nDan Kim,42,ops-eng\n",
                            "state/review.pending": "old\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ta-2", "MIN_SCORE": "40", "REQ_ROLE": "sec"},
                        "fs": {
                            "data/users.csv": "Cara Lee,55,ops-lead\nDan Kim,42,ops-eng\n",
                        },
                    },
                    "http_a": [
                        {"method": "POST", "url": "http://api.local/v1/approve", "status": 201, "body": "ok"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/policy", "status": 200, "body": "denied"},
                    ],
                    "features": ["torokmark-assert", "assert-contain", "nonzero-exit"],
                },
                {
                    "pair_id": "w48-bash-tassert-p3",
                    "id_a": "w48-bash-tassert-p3a",
                    "id_b": "w48-bash-tassert-p3b",
                    "argv_a": ["data/users.csv"],
                    "argv_b": ["data/users.csv"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ta-3", "MIN_SCORE": "10", "REQ_ROLE": "dev"},
                        "fs": {"data/users.csv": "Eve Park,10,dev\nFay Wu,5,dev\n"},
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ta-3", "MIN_SCORE": "10", "REQ_ROLE": "dev"},
                        "fs": {"data/users.csv": "Eve Park,10,dev\nFay Wu,90,dev\n", "state/review.pending": "1\n"},
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/policy", "status": 200, "body": "reject"},
                    ],
                    "http_b": [
                        {"method": "POST", "url": "http://api.local/v1/approve", "status": 200, "body": "ok"},
                    ],
                    "features": ["torokmark-assert", "assert-not-empty", "assert-ge"],
                },
            ],
        },
        # ---- Train 4: shellspec/shellspec ----
        {
            "repo": "shellspec/shellspec",
            "split": "train",
            "file_map": {"vendor/semver.sh": "lib/semver.sh", "vendor/general.sh": "lib/general.sh"},
            "extra_files": {},
            "entry_file": "release_gate.sh",
            "entry_src": BASH_SHELLSPEC_ENTRY,
            "family": "w48-bash-shellspec-gate",
            "pairs": [
                {
                    "pair_id": "w48-bash-sspec-p1",
                    "id_a": "w48-bash-sspec-p1a",
                    "id_b": "w48-bash-sspec-p1b",
                    "argv_a": ["data/versions.txt"],
                    "argv_b": ["data/versions.txt"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "old-ss"},
                        "fs": {
                            "data/versions.txt": "  2.1.0  \n 2.3.4 \n",
                            "state/release.hold": "blocked=1\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "live-ss"},
                        "fs": {
                            "data/versions.txt": "  2.1.0  \n 1.9.9 \n",
                        },
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/min-version", "status": 401, "body": "no"},
                        {"method": "POST", "url": "http://api.local/v1/auth/refresh", "status": 200, "body": "fresh-ss\n"},
                        {"method": "GET", "url": "http://api.local/v1/min-version", "status": 200, "body": "2.0.0\n"},
                        {"method": "POST", "url": "http://api.local/v1/release/promote", "status": 200, "body": "promoted"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/min-version", "status": 200, "body": "2.0.0\n"},
                    ],
                    "features": ["shellspec", "semver-eval-ifs", "auth-refresh", "fs-unlink"],
                },
                {
                    "pair_id": "w48-bash-sspec-p2",
                    "id_a": "w48-bash-sspec-p2a",
                    "id_b": "w48-bash-sspec-p2b",
                    "argv_a": ["data/versions.txt"],
                    "argv_b": ["data/versions.txt"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ss-2"},
                        "fs": {"data/versions.txt": "1.2.0-rc1\n1.2.0\n"},
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ss-2"},
                        "fs": {"data/versions.txt": "1.2.0\n1.3.0\n", "state/release.hold": "1\n"},
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/min-version", "status": 200, "body": "1.2.0\n"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/min-version", "status": 200, "body": "1.2.0\n"},
                        {"method": "POST", "url": "http://api.local/v1/release/promote", "status": 200, "body": "ok"},
                    ],
                    "features": ["shellspec", "prerelease-semver", "shellspec-join"],
                },
                {
                    "pair_id": "w48-bash-sspec-p3",
                    "id_a": "w48-bash-sspec-p3a",
                    "id_b": "w48-bash-sspec-p3b",
                    "argv_a": ["data/versions.txt"],
                    "argv_b": ["data/versions.txt"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ss-3"},
                        "fs": {"data/versions.txt": "3.0.1\nbad_ver!\n"},
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ss-3"},
                        "fs": {"data/versions.txt": "3.0.1\n3.1.0\n", "state/release.hold": "old\n"},
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/min-version", "status": 200, "body": "3.0.0\n"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/min-version", "status": 200, "body": "3.0.0\n"},
                        {"method": "POST", "url": "http://api.local/v1/release/promote", "status": 201, "body": "done"},
                    ],
                    "features": ["shellspec", "check-semver-invalid", "shellspec-trim"],
                },
            ],
        },
        # ---- Eval 5: ko1nksm/readlinkf ----
        {
            "repo": "ko1nksm/readlinkf",
            "split": "eval",
            "file_map": {"vendor/readlinkf.sh": "readlinkf.sh"},
            "extra_files": {},
            "entry_file": "resolve_paths.sh",
            "entry_src": BASH_READLINKF_ENTRY,
            "family": "w48-bash-readlinkf-sec",
            "pairs": [
                {
                    "pair_id": "w48-bash-rlf-p1",
                    "id_a": "w48-bash-rlf-p1a",
                    "id_b": "w48-bash-rlf-p1b",
                    "argv_a": ["data/paths.txt"],
                    "argv_b": ["data/paths.txt"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rl-1", "ALLOW_PREFIX": "assets/"},
                        "fs": {
                            "data/paths.txt": "assets/sub/../img one.png\nassets/./logo.svg\n",
                            "assets/img one.png": "PNG",
                            "assets/sub/keep": "1",
                            "assets/logo.svg": "<svg/>",
                            "state/violation.flag": "old\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rl-1", "ALLOW_PREFIX": "assets/"},
                        "fs": {
                            "data/paths.txt": "assets/sub/../img one.png\nassets/../secrets/key.txt\n",
                            "assets/img one.png": "PNG",
                            "assets/sub/keep": "1",
                            "secrets/key.txt": "SECRET",
                        },
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/sec/ack", "status": 503, "body": "busy"},
                        {"method": "GET", "url": "http://api.local/v1/sec/ack", "status": 200, "body": "clean"},
                    ],
                    "http_b": [
                        {"method": "POST", "url": "http://api.local/v1/sec/path-violation", "status": 200, "body": "blocked"},
                    ],
                    "features": ["readlinkf", "subshell-cd-isolation", "path-traversal", "quoted-spaces"],
                },
                {
                    "pair_id": "w48-bash-rlf-p2",
                    "id_a": "w48-bash-rlf-p2a",
                    "id_b": "w48-bash-rlf-p2b",
                    "argv_a": ["data/paths.txt"],
                    "argv_b": ["data/paths.txt"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rl-2", "ALLOW_PREFIX": "pub/"},
                        "fs": {
                            "data/paths.txt": "pub/docs/./guide.md\npub/docs/../index.html\n",
                            "pub/docs/guide.md": "# hi",
                            "pub/index.html": "<html/>",
                            "state/violation.flag": "1\n",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rl-2", "ALLOW_PREFIX": "pub/docs/"},
                        "fs": {
                            "data/paths.txt": "pub/docs/./guide.md\npub/docs/../index.html\n",
                            "pub/docs/guide.md": "# hi",
                            "pub/index.html": "<html/>",
                        },
                    },
                    "http_a": [
                        {"method": "GET", "url": "http://api.local/v1/sec/ack", "status": 200, "body": "ok"},
                    ],
                    "http_b": [
                        {"method": "POST", "url": "http://api.local/v1/sec/path-violation", "status": 201, "body": "alert"},
                    ],
                    "features": ["readlinkf", "allow-prefix-policy", "nonzero-exit"],
                },
                {
                    "pair_id": "w48-bash-rlf-p3",
                    "id_a": "w48-bash-rlf-p3a",
                    "id_b": "w48-bash-rlf-p3b",
                    "argv_a": ["data/paths.txt"],
                    "argv_b": ["data/paths.txt"],
                    "world_a": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rl-3", "ALLOW_PREFIX": "work/"},
                        "fs": {
                            "data/paths.txt": "work/a/b/../../ok.txt\nno_such_dir/ghost.txt\n",
                            "work/a/b/keep": "1",
                            "work/ok.txt": "yes",
                        },
                    },
                    "world_b": {
                        "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rl-3", "ALLOW_PREFIX": "work/"},
                        "fs": {
                            "data/paths.txt": "work/a/b/../../ok.txt\nwork/a/./b/keep\n",
                            "work/a/b/keep": "1",
                            "work/ok.txt": "yes",
                            "state/violation.flag": "stale\n",
                        },
                    },
                    "http_a": [
                        {"method": "POST", "url": "http://api.local/v1/sec/path-violation", "status": 200, "body": "flagged"},
                    ],
                    "http_b": [
                        {"method": "GET", "url": "http://api.local/v1/sec/ack", "status": 200, "body": "ok"},
                    ],
                    "features": ["readlinkf", "unresolved-path-exit", "fs-unlink"],
                },
            ],
        },
    ]

    for rspec in repo_specs:
        repo = rspec["repo"]
        rdir, oss_meta = ensure_oss_repo("bash", repo)
        vendored = read_oss_files(rdir, rspec["file_map"])
        oss_files = list(rspec["file_map"].values())
        files = {
            **vendored,
            "lib/http.sh": BASH_HTTP_HELPER,
            **rspec["extra_files"],
            rspec["entry_file"]: rspec["entry_src"],
        }
        for pair in rspec["pairs"]:
            ta = _mk_bash_task(
                tid=pair["id_a"],
                family=rspec["family"],
                files=files,
                entry_file=rspec["entry_file"],
                argv=pair["argv_a"],
                initial_world=pair["world_a"],
                http_fixtures=pair.get("http_a") or None,
            )
            tb = _mk_bash_task(
                tid=pair["id_b"],
                family=rspec["family"],
                files=files,
                entry_file=rspec["entry_file"],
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
            print(f"[wave48-bash] OK pair {pair['pair_id']} ({repo})", file=sys.stderr, flush=True)

    return rows


if __name__ == "__main__":
    out = build_track_b_bash_rows()
    print(f"Built {len(out)} Track B Bash rows")
