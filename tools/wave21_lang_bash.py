#!/usr/bin/env python3
"""Wave 21 — Real-OSS Bash Targeted Bottleneck Builder (`strace -f` + `_RecordingHttpProxy`).

4 brand-new disjoint GitHub OSS Bash repos x 4 tasks = 16 tasks (8 divergent pairs, 4 handovers):
  1. albfan/bash-ini-parser    (pure-Bash builtin INI config parser)     [4 tasks, 2 pairs, handover on pair 1]
  2. bashup/dotenv             (pure-Bash .env file parser & editor)     [4 tasks, 2 pairs]
  3. rcrowley/json.sh          (pure-POSIX-shell JSON parser)            [4 tasks, 2 pairs, handover on pair 1]
  4. nk412/optparse            (pure-Bash CLI option parser)             [4 tasks, 2 pairs]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
_TRAINING_DIR = str(_REPO_ROOT / "training")
for _p in (_TOOLS_DIR, _TRAINING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wave19_lang_bash import BASH_HTTP_HELPER  # noqa: E402
from wave21_oss_lib import (  # noqa: E402
    DEFAULT_SHARDS_DIR,
    WAVE21_NAME,
    clone_oss_repo,
    export_real_io_pair,
    read_oss_files,
    write_shard,
)

TRACK = "bash-messy-io"


def _mk_bash_task(
    *,
    tid: str,
    family: str,
    files: dict[str, str],
    argv: list[str],
    initial_world: dict[str, Any],
    http_fixtures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    t: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": "bash",
        "executionKind": "cli",
        "worldMode": "stateful",
        "realIo": True,
        "batchCommutativeReads": True,
        "files": files,
        "entryFile": "main.sh",
        "argv": argv,
        "stdin": "",
        "initialWorld": initial_world,
    }
    if http_fixtures:
        t["httpFixtures"] = http_fixtures
    return t


ENTRY_INI = r'''#!/usr/bin/env bash
set -euo pipefail
source ./http_helper.sh
source ./vendor/bash-ini-parser

base="${API_BASE_URL:-http://api.local}"
cfg_parser cfg/app.ini
cfg_section_service

http_get_retry "$base" "/v1/ini-region?svc=${name}" "" 3
region="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"

mkdir -p out
printf 'name=%s\nport=%s\nregion=%s\n' "$name" "$port" "$region" > out/service.env
ack="$(http_post_text "$base" "/v1/ini-ack" "" "name=${name}&region=${region}")"
rm -f ini.lock
printf 'BASH_INI:%s:%s:%s:%s:%s\n' "$name" "$port" "$region" "$HTTP_TRIES" "$ack"
'''

ENTRY_DOTENV = r'''#!/usr/bin/env bash
set -euo pipefail
source ./http_helper.sh
source ./vendor/dotenv

base="${API_BASE_URL:-http://api.local}"
.env -f cfg/runtime.env get APP_MODE
mode="$REPLY"
.env -f cfg/runtime.env get WORKERS
workers="$REPLY"

http_get_retry "$base" "/v1/env-scale?mode=${mode}" "" 2
extra="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"
total=$((workers + extra))

mkdir -p out
printf 'APP_MODE=%s\nWORKERS=%s\n' "$mode" "$total" > out/resolved.env
ack="$(http_post_text "$base" "/v1/env-ack" "" "mode=${mode}&total=${total}")"
rm -f dotenv.lock
printf 'BASH_DOTENV:%s:%s:%s\n' "$mode" "$total" "$ack"
'''

ENTRY_JSON = r'''#!/usr/bin/env bash
set -euo pipefail
source ./http_helper.sh
source ./vendor/json.sh

base="${API_BASE_URL:-http://api.local}"
parsed="$(json < cfg/event.json)"
kind="$(printf '%s\n' "$parsed" | awk '$1=="/kind"{print $3}')"
score="$(printf '%s\n' "$parsed" | awk '$1=="/score"{print $3}')"

http_get_retry "$base" "/v1/score-mult?kind=${kind}" "" 3
mult="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"
final=$((score * mult))

mkdir -p out
printf 'kind=%s\nscore=%s\nfinal=%s\n' "$kind" "$score" "$final" > out/event_out.txt
ack="$(http_post_text "$base" "/v1/event-ack" "" "kind=${kind}&final=${final}")"
rm -f json.lock
printf 'BASH_JSON:%s:%s:%s:%s\n' "$kind" "$final" "$HTTP_TRIES" "$ack"
'''

ENTRY_OPTPARSE = r'''#!/usr/bin/env bash
set -euo pipefail
source ./http_helper.sh
source ./vendor/optparse.bash

optparse.define short=e long=env desc="Target env" variable=target_env default=dev
optparse.define short=r long=replicas desc="Replicas" variable=replicas default=1
optparse.define short=d long=dry desc="Dry run" variable=dry_run value=true default=false
source "$(optparse.build)"

base="${API_BASE_URL:-http://api.local}"
http_get_retry "$base" "/v1/deploy-token?env=${target_env}" "" 2
tok="$(printf '%s' "$HTTP_BODY" | tr -d '\r\n')"

mkdir -p out
printf 'env=%s\nreplicas=%s\ndry=%s\ntok=%s\n' "$target_env" "$replicas" "$dry_run" "$tok" > out/plan.txt
ack="$(http_post_text "$base" "/v1/deploy-ack" "" "env=${target_env}&replicas=${replicas}&dry=${dry_run}")"
rm -f opt.lock
printf 'BASH_OPT:%s:%s:%s:%s\n' "$target_env" "$replicas" "$dry_run" "$ack"
'''


REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo": "albfan/bash-ini-parser",
        "file_map": {"vendor/bash-ini-parser": "bash-ini-parser"},
        "entry_src": ENTRY_INI,
        "pairs": [
            {
                "pair_id": "w21-bash-ini-p1",
                "family": "w21-bash-ini-parser",
                "id_a": "w21-bash-ini-01a",
                "id_b": "w21-bash-ini-01b",
                "handover_a": True,
                "handover_b": True,
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/app.ini": "[service]\nname=api\nport=8080\n", "ini.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/app.ini": "[service]\nname=worker\nport=9090\n", "ini.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/ini-region", "query": {"svc": "api"}, "responses": [{"status": 503, "body": "busy"}, {"status": 200, "body": "eu-west"}]},
                    {"method": "POST", "path": "/v1/ini-ack", "status": 200, "body": "ack-eu"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/ini-region", "query": {"svc": "worker"}, "status": 200, "body": "us-east"},
                    {"method": "POST", "path": "/v1/ini-ack", "status": 200, "body": "ack-us"},
                ],
            },
            {
                "pair_id": "w21-bash-ini-p2",
                "family": "w21-bash-ini-parser",
                "id_a": "w21-bash-ini-02a",
                "id_b": "w21-bash-ini-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/app.ini": "[service]\nname=edge\nport=443\n", "ini.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/app.ini": "[service]\nname=core\nport=8443\n", "ini.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/ini-region", "query": {"svc": "edge"}, "status": 200, "body": "ap-1"},
                    {"method": "POST", "path": "/v1/ini-ack", "status": 200, "body": "ok-1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/ini-region", "query": {"svc": "core"}, "status": 200, "body": "eu-2"},
                    {"method": "POST", "path": "/v1/ini-ack", "status": 200, "body": "ok-2"},
                ],
            },
        ],
    },
    {
        "repo": "bashup/dotenv",
        "file_map": {"vendor/dotenv": "dotenv"},
        "entry_src": ENTRY_DOTENV,
        "pairs": [
            {
                "pair_id": "w21-bash-dotenv-p1",
                "family": "w21-bash-dotenv",
                "id_a": "w21-bash-dotenv-01a",
                "id_b": "w21-bash-dotenv-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/runtime.env": "APP_MODE=prod\nWORKERS=4\n", "dotenv.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/runtime.env": "APP_MODE=canary\nWORKERS=2\n", "dotenv.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/env-scale", "query": {"mode": "prod"}, "status": 200, "body": "2"},
                    {"method": "POST", "path": "/v1/env-ack", "status": 200, "body": "scaled-p"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/env-scale", "query": {"mode": "canary"}, "status": 200, "body": "1"},
                    {"method": "POST", "path": "/v1/env-ack", "status": 200, "body": "scaled-c"},
                ],
            },
            {
                "pair_id": "w21-bash-dotenv-p2",
                "family": "w21-bash-dotenv",
                "id_a": "w21-bash-dotenv-02a",
                "id_b": "w21-bash-dotenv-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/runtime.env": "# comment\nAPP_MODE=stage\nWORKERS=3\n", "dotenv.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/runtime.env": "# comment\nAPP_MODE=dev\nWORKERS=1\n", "dotenv.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/env-scale", "query": {"mode": "stage"}, "status": 200, "body": "3"},
                    {"method": "POST", "path": "/v1/env-ack", "status": 200, "body": "ok-s"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/env-scale", "query": {"mode": "dev"}, "status": 200, "body": "0"},
                    {"method": "POST", "path": "/v1/env-ack", "status": 200, "body": "ok-d"},
                ],
            },
        ],
    },
    {
        "repo": "rcrowley/json.sh",
        "file_map": {"vendor/json.sh": "lib/json.sh"},
        "entry_src": ENTRY_JSON,
        "pairs": [
            {
                "pair_id": "w21-bash-json-p1",
                "family": "w21-bash-jsonsh",
                "id_a": "w21-bash-json-01a",
                "id_b": "w21-bash-json-01b",
                "handover_a": True,
                "handover_b": True,
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/event.json": "{\"kind\":\"click\",\"score\":7}\n", "json.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/event.json": "{\"kind\":\"buy\",\"score\":12}\n", "json.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/score-mult", "query": {"kind": "click"}, "responses": [{"status": 503, "body": "retry"}, {"status": 200, "body": "2"}]},
                    {"method": "POST", "path": "/v1/event-ack", "status": 200, "body": "ack-click"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/score-mult", "query": {"kind": "buy"}, "status": 200, "body": "5"},
                    {"method": "POST", "path": "/v1/event-ack", "status": 200, "body": "ack-buy"},
                ],
            },
            {
                "pair_id": "w21-bash-json-p2",
                "family": "w21-bash-jsonsh",
                "id_a": "w21-bash-json-02a",
                "id_b": "w21-bash-json-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/event.json": "{\"kind\":\"view\",\"score\":3}\n", "json.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/event.json": "{\"kind\":\"share\",\"score\":9}\n", "json.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/score-mult", "query": {"kind": "view"}, "status": 200, "body": "1"},
                    {"method": "POST", "path": "/v1/event-ack", "status": 200, "body": "ok-v"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/score-mult", "query": {"kind": "share"}, "status": 200, "body": "3"},
                    {"method": "POST", "path": "/v1/event-ack", "status": 200, "body": "ok-s"},
                ],
            },
        ],
    },
    {
        "repo": "nk412/optparse",
        "file_map": {"vendor/optparse.bash": "optparse.bash"},
        "entry_src": ENTRY_OPTPARSE,
        "pairs": [
            {
                "pair_id": "w21-bash-opt-p1",
                "family": "w21-bash-optparse",
                "id_a": "w21-bash-opt-01a",
                "id_b": "w21-bash-opt-01b",
                "argv_a": ["-e", "prod", "-r", "3"],
                "argv_b": ["-e", "stage", "-r", "2", "-d"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"opt.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"opt.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/deploy-token", "query": {"env": "prod"}, "status": 200, "body": "tok-p"},
                    {"method": "POST", "path": "/v1/deploy-ack", "status": 200, "body": "done-p"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/deploy-token", "query": {"env": "stage"}, "status": 200, "body": "tok-s"},
                    {"method": "POST", "path": "/v1/deploy-ack", "status": 200, "body": "done-s"},
                ],
            },
            {
                "pair_id": "w21-bash-opt-p2",
                "family": "w21-bash-optparse",
                "id_a": "w21-bash-opt-02a",
                "id_b": "w21-bash-opt-02b",
                "argv_a": ["--env=canary", "--replicas=4"],
                "argv_b": ["--env=dev", "--dry"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"opt.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"opt.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/deploy-token", "query": {"env": "canary"}, "status": 200, "body": "tok-c"},
                    {"method": "POST", "path": "/v1/deploy-ack", "status": 200, "body": "ok-c"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/deploy-token", "query": {"env": "dev"}, "status": 200, "body": "tok-d"},
                    {"method": "POST", "path": "/v1/deploy-ack", "status": 200, "body": "ok-d"},
                ],
            },
        ],
    },
]


def build_bash_shard(out_path: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for rspec in REPO_SPECS:
        repo = rspec["repo"]
        try:
            with clone_oss_repo(repo) as (rdir, oss_meta):
                vendored = read_oss_files(rdir, rspec["file_map"])
                oss_files = list(rspec["file_map"].values())
                base_files = {
                    **vendored,
                    "http_helper.sh": BASH_HTTP_HELPER,
                    "main.sh": rspec["entry_src"],
                }
                for p in rspec["pairs"]:
                    ta = _mk_bash_task(
                        tid=p["id_a"],
                        family=p["family"],
                        files=base_files,
                        argv=p.get("argv_a", []),
                        initial_world=p["world_a"],
                        http_fixtures=p.get("http_a"),
                    )
                    tb = _mk_bash_task(
                        tid=p["id_b"],
                        family=p["family"],
                        files=base_files,
                        argv=p.get("argv_b", []),
                        initial_world=p["world_b"],
                        http_fixtures=p.get("http_b"),
                    )
                    try:
                        pair_rows = export_real_io_pair(
                            ta,
                            tb,
                            oss_meta=oss_meta,
                            oss_files=oss_files,
                            pair_id=p["pair_id"],
                            track=TRACK,
                            wave=WAVE21_NAME,
                            handover_a=bool(p.get("handover_a", False)),
                            handover_b=bool(p.get("handover_b", False)),
                        )
                        rows.extend(pair_rows)
                        print(f"[w21/bash] OK {p['pair_id']} ({repo})", file=sys.stderr, flush=True)
                    except Exception as exc:
                        errors.append({"repo": repo, "pair_id": p["pair_id"], "error": str(exc)[:400]})
                        print(f"[w21/bash] FAIL {p['pair_id']}: {exc}", file=sys.stderr, flush=True)
        except Exception as exc:
            errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:400]})
            print(f"[w21/bash] REPO FAIL {repo}: {exc}", file=sys.stderr, flush=True)

    write_shard(rows, out_path)
    return {"language": "bash", "rows": len(rows), "errors": errors, "out": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "bash.jsonl")
    args = ap.parse_args()
    res = build_bash_shard(args.out)
    print(f"[w21/bash] DONE rows={res['rows']} errors={len(res['errors'])} -> {res['out']}")
    if res["errors"]:
        for e in res["errors"]:
            print("  ERR:", e)


if __name__ == "__main__":
    main()
