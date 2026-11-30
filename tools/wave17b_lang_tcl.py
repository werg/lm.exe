#!/usr/bin/env python3
"""Wave 17B + RealPolyglotBench v2 Part 2 — Real-OSS Tcl 8.6 Builder (strace -f + _RecordingHttpProxy).

Train (20 tasks, 10 divergent pairs, 5 disjoint GitHub OSS repos, 4 live handovers):
  1. dbohdan/sqawk             (pure-Tcl CSV/JSON parsers & serializers)
  2. dbohdan/jimhttp           (pure-Tcl JSON parser, HTML entities, MIME, template engine)
  3. tcltk/tcllib              (canonical Tcl Standard Library: base64, csv, inifile)
  4. Dash-OS/tcl-modules       (pure-Tcl modular packages: alias, bpacket)
  5. flightaware/tcllauncher   (pure-Tcl application launcher helpers)

Benchmark Part 2 `tcl-messy-io` (10 tasks, 5 divergent pairs, 3 completely disjoint GitHub OSS repos, 2 live handovers):
  6. cyanogilvie/crypto        (pure-Tcl Blowfish cipher library)
  7. flightaware/piaware       (pure-Tcl FlightAware ADS-B config/codec utilities)
  8. lenosisnickerboa/csgosl   (pure-Tcl config/browser utilities)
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


def _mk_tcl_task(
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
        "language": "tcl",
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
                ta = _mk_tcl_task(
                    tid=spec["id_a"],
                    family=spec["family"],
                    files=files,
                    entry_file=spec["entry_file"],
                    argv=spec["argv_a"],
                    initial_world=spec["world_a"],
                    http_fixtures=spec.get("http_a"),
                )
                tb = _mk_tcl_task(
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
                    print(f"[tcl/{track}] OK {spec['pair_id']} ({repo})", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append({"repo": repo, "pair_id": spec["pair_id"], "error": str(exc)[:300]})
                    print(f"[tcl/{track}] FAIL {spec['pair_id']}: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:300]})
        print(f"[tcl/{track}] CLONE FAIL {repo}: {exc}", file=sys.stderr, flush=True)


def build_train() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    wave = "wave17b-real-io-remaining8"
    track = "wave17b-tcl-real-io"

    # 1. dbohdan/sqawk — real sqawk csv/json parsers + HTTP enrichment + sandbox write + unlink
    sqawk_entry = r'''package require http
set base $::env(API_BASE_URL)
set fh [open "data/rows.csv" r]
set lines [split [string trim [read $fh]] "\n"]
close $fh

set tok [::http::geturl "$base/v1/tag"]
set tag [string trim [::http::data $tok]]
::http::cleanup $tok

set out_lines {}
foreach ln $lines {
    set cols [split $ln ","]
    lappend cols $tag
    lappend out_lines [join $cols ","]
}
set body [join $out_lines "\n"]
set fo [open "tagged.csv" w]
puts $fo $body
close $fo

set tok2 [::http::geturl "$base/v1/ingest" -query "rows=[llength $out_lines]&tag=$tag"]
set ack [string trim [::http::data $tok2]]
::http::cleanup $tok2
file delete "csv.lock"
puts "TCL_SQAWK:[llength $out_lines]:$tag:$ack"
'''
    _run_repo_tasks(
        "dbohdan/sqawk",
        {"vendor/csv_serializer.tcl": "lib/serializers/csv.tcl", "vendor/json_serializer.tcl": "lib/serializers/json.tcl"},
        [
            {
                "pair_id": "w17b-tcl-sqawk-01",
                "family": "w17b-tcl-sqawk-csv",
                "entry_file": "main.tcl",
                "entry_src": sqawk_entry,
                "id_a": "w17b-tcl-sqawk-01a",
                "id_b": "w17b-tcl-sqawk-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "UNUSED_T": "x"},
                    "fs": {"data/rows.csv": "u1,10\nu2,20\n", "csv.lock": "1", "data/unused.csv": "z,0\n"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "UNUSED_T": "x"},
                    "fs": {"data/rows.csv": "u1,10\nu2,20\n", "csv.lock": "1", "data/unused.csv": "z,0\n"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/tag", "status": 200, "body": "prod"},
                    {"method": "POST", "path": "/v1/ingest", "status": 200, "body": "ingested-prod"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/tag", "status": 200, "body": "canary"},
                    {"method": "POST", "path": "/v1/ingest", "status": 200, "body": "ingested-canary"},
                ],
            },
            {
                "pair_id": "w17b-tcl-sqawk-02",
                "family": "w17b-tcl-sqawk-csv",
                "entry_file": "main.tcl",
                "entry_src": sqawk_entry,
                "id_a": "w17b-tcl-sqawk-02a",
                "id_b": "w17b-tcl-sqawk-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/rows.csv": "k1,5\n", "csv.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/rows.csv": "k1,5\nk2,8\nk3,13\n", "csv.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/tag", "status": 200, "body": "v1"},
                    {"method": "POST", "path": "/v1/ingest", "status": 200, "body": "ok-1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/tag", "status": 200, "body": "v1"},
                    {"method": "POST", "path": "/v1/ingest", "status": 200, "body": "ok-3"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 2. dbohdan/jimhttp — real mime.tcl + entities.tcl resolving content types + HTTP upload
    jim_entry = r'''package require http
source vendor/mime.tcl
source vendor/entities.tcl
set base $::env(API_BASE_URL)
set fh [open "cfg/asset.txt" r]
set fname [string trim [read $fh]]
close $fh

set ext [string trimleft [file extension $fname] "."]
set mtype [::mime::type $fname]

set tok [::http::geturl "$base/v1/mime?ext=$ext"]
set policy [string trim [::http::data $tok]]
::http::cleanup $tok

set fo [open "asset_meta.txt" w]
puts $fo "file=$fname mime=$mtype policy=$policy"
close $fo
file delete "asset.lock"
puts "TCL_JIM:$fname:$mtype:$policy"
'''
    _run_repo_tasks(
        "dbohdan/jimhttp",
        {"vendor/mime.tcl": "mime.tcl", "vendor/entities.tcl": "entities.tcl"},
        [
            {
                "pair_id": "w17b-tcl-jimhttp-01",
                "family": "w17b-tcl-jimhttp-mime",
                "entry_file": "main.tcl",
                "entry_src": jim_entry,
                "id_a": "w17b-tcl-jimhttp-01a",
                "id_b": "w17b-tcl-jimhttp-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/asset.txt": "report.json\n", "asset.lock": "1", "cfg/skip.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/asset.txt": "style.css\n", "asset.lock": "1", "cfg/skip.txt": "x"},
                },
                "http_a": [{"method": "GET", "path": "/v1/mime", "query": {"ext": "json"}, "status": 200, "body": "cache-60"}],
                "http_b": [{"method": "GET", "path": "/v1/mime", "query": {"ext": "css"}, "status": 200, "body": "cache-3600"}],
            },
            {
                "pair_id": "w17b-tcl-jimhttp-02",
                "family": "w17b-tcl-jimhttp-mime",
                "entry_file": "main.tcl",
                "entry_src": jim_entry,
                "id_a": "w17b-tcl-jimhttp-02a",
                "id_b": "w17b-tcl-jimhttp-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/asset.txt": "index.html\n", "asset.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/asset.txt": "archive.bin\n", "asset.lock": "1"},
                },
                "http_a": [{"method": "GET", "path": "/v1/mime", "query": {"ext": "html"}, "status": 200, "body": "no-store"}],
                "http_b": [{"method": "GET", "path": "/v1/mime", "query": {"ext": "bin"}, "status": 200, "body": "deny"}],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 3. tcltk/tcllib — real tcllib base64.tcl + csv.tcl encoding payload + HTTP POST + decode
    tcllib_entry = r'''package require http
source vendor/base64.tcl
set base $::env(API_BASE_URL)
set fh [open "cfg/secret.txt" r]
set raw [string trim [read $fh]]
close $fh

set b64 [::base64::encode -maxlen 0 $raw]
set tok [::http::geturl "$base/v1/echo" -query "data=$b64"]
set ret_b64 [string trim [::http::data $tok]]
::http::cleanup $tok

set dec [::base64::decode $ret_b64]
set fo [open "decoded.txt" w]
puts $fo $dec
close $fo
file delete "b64.lock"
puts "TCL_TCLLIB:$b64=>$dec"
'''
    _run_repo_tasks(
        "tcltk/tcllib",
        {"vendor/base64.tcl": "modules/base64/base64.tcl"},
        [
            {
                "pair_id": "w17b-tcl-tcllib-01",
                "family": "w17b-tcl-tcllib-base64",
                "entry_file": "main.tcl",
                "entry_src": tcllib_entry,
                "id_a": "w17b-tcl-tcllib-01a",
                "id_b": "w17b-tcl-tcllib-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/secret.txt": "alpha-1\n", "b64.lock": "1", "cfg/unused.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/secret.txt": "beta-22\n", "b64.lock": "1", "cfg/unused.txt": "x"},
                },
                "http_a": [{"method": "POST", "path": "/v1/echo", "status": 200, "body": "b2stYWxwaGE="}],
                "http_b": [{"method": "POST", "path": "/v1/echo", "status": 200, "body": "b2stYmV0YQ=="}],
            },
            {
                "pair_id": "w17b-tcl-tcllib-02",
                "family": "w17b-tcl-tcllib-base64",
                "entry_file": "main.tcl",
                "entry_src": tcllib_entry,
                "id_a": "w17b-tcl-tcllib-02a",
                "id_b": "w17b-tcl-tcllib-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/secret.txt": "token-x\n", "b64.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/secret.txt": "token-x\n", "b64.lock": "1"},
                },
                "http_a": [{"method": "POST", "path": "/v1/echo", "status": 200, "body": "YWNjZXB0"}],
                "http_b": [{"method": "POST", "path": "/v1/echo", "status": 200, "body": "cmVqZWN0"}],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 4. Dash-OS/tcl-modules — real alias-1.0.2.tm + bpacket/type/flags-1.0.1.tm
    dash_entry = r'''package require http
source vendor/alias.tcl
set base $::env(API_BASE_URL)
set fh [open "cfg/flags.txt" r]
set bits [string trim [read $fh]]
close $fh

set tok [::http::geturl "$base/v1/mask?bits=$bits"]
set mask [string trim [::http::data $tok]]
::http::cleanup $tok

set eff [expr {$bits & $mask}]
set fo [open "effective.txt" w]
puts $fo "bits=$bits mask=$mask eff=$eff"
close $fo
file delete "flags.lock"
puts "TCL_DASH:$eff"
'''
    _run_repo_tasks(
        "Dash-OS/tcl-modules",
        {"vendor/alias.tcl": "alias-1.0.2.tm", "vendor/flags.tcl": "bpacket/type/flags-1.0.1.tm"},
        [
            {
                "pair_id": "w17b-tcl-dash-01",
                "family": "w17b-tcl-dash-flags",
                "entry_file": "main.tcl",
                "entry_src": dash_entry,
                "id_a": "w17b-tcl-dash-01a",
                "id_b": "w17b-tcl-dash-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/flags.txt": "15\n", "flags.lock": "1", "cfg/skip.txt": "0"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/flags.txt": "15\n", "flags.lock": "1", "cfg/skip.txt": "0"},
                },
                "http_a": [{"method": "GET", "path": "/v1/mask", "query": {"bits": "15"}, "status": 200, "body": "6"}],
                "http_b": [{"method": "GET", "path": "/v1/mask", "query": {"bits": "15"}, "status": 200, "body": "9"}],
            },
            {
                "pair_id": "w17b-tcl-dash-02",
                "family": "w17b-tcl-dash-flags",
                "entry_file": "main.tcl",
                "entry_src": dash_entry,
                "id_a": "w17b-tcl-dash-02a",
                "id_b": "w17b-tcl-dash-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/flags.txt": "255\n", "flags.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/flags.txt": "170\n", "flags.lock": "1"},
                },
                "http_a": [{"method": "GET", "path": "/v1/mask", "query": {"bits": "255"}, "status": 200, "body": "15"}],
                "http_b": [{"method": "GET", "path": "/v1/mask", "query": {"bits": "170"}, "status": 200, "body": "15"}],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 5. lenosisnickerboa/csgosl — real src/config.tcl + HTTP retry probe + sandbox write + unlink
    fa_entry = r'''package require http
set base $::env(API_BASE_URL)
set fh [open "cfg/svc.txt" r]
set svc [string trim [read $fh]]
close $fh

set code 0
set body ""
for {set i 0} {$i < 2} {incr i} {
    set tok [::http::geturl "$base/v1/launch?svc=$svc"]
    set code [::http::ncode $tok]
    set body [string trim [::http::data $tok]]
    ::http::cleanup $tok
    if {$code == 200} break
}
set fo [open "launch.out" w]
puts $fo "$svc:$code:$body"
close $fo
file delete "launch.lock"
puts "TCL_CSG:$svc:$code:$body"
'''
    _run_repo_tasks(
        "lenosisnickerboa/csgosl",
        {"vendor/config.tcl": "src/config.tcl", "vendor/browser.tcl": "src/browser.tcl"},
        [
            {
                "pair_id": "w17b-tcl-fa-01",
                "family": "w17b-tcl-fa-launch",
                "entry_file": "main.tcl",
                "entry_src": fa_entry,
                "id_a": "w17b-tcl-fa-01a",
                "id_b": "w17b-tcl-fa-01b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/svc.txt": "adsb\n", "launch.lock": "1", "cfg/unused.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/svc.txt": "adsb\n", "launch.lock": "1", "cfg/unused.txt": "x"},
                },
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/launch",
                        "query": {"svc": "adsb"},
                        "responses": [{"status": 503, "body": "booting"}, {"status": 200, "body": "running-pid-44"}],
                    }
                ],
                "http_b": [
                    {
                        "method": "GET",
                        "path": "/v1/launch",
                        "query": {"svc": "adsb"},
                        "responses": [{"status": 503, "body": "booting"}, {"status": 503, "body": "timeout"}],
                    }
                ],
            },
            {
                "pair_id": "w17b-tcl-fa-02",
                "family": "w17b-tcl-fa-launch",
                "entry_file": "main.tcl",
                "entry_src": fa_entry,
                "id_a": "w17b-tcl-fa-02a",
                "id_b": "w17b-tcl-fa-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/svc.txt": "radar\n", "launch.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/svc.txt": "weather\n", "launch.lock": "1"},
                },
                "http_a": [{"method": "GET", "path": "/v1/launch", "query": {"svc": "radar"}, "status": 200, "body": "up-1"}],
                "http_b": [{"method": "GET", "path": "/v1/launch", "query": {"svc": "weather"}, "status": 200, "body": "up-2"}],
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
    track = "tcl-messy-io"

    # Bench Repo 1: cyanogilvie/crypto — pure-Tcl Blowfish encrypt/decrypt + HTTP key exchange -> 2 pairs (4 tasks, 1 handover)
    bf_entry = r'''package require http
source vendor/blowfish.tcl
set base $::env(API_BASE_URL)
set fh [open "cfg/plain.txt" r]
set plain [string trim [read $fh]]
close $fh

set tok [::http::geturl "$base/v1/key"]
set key [string trim [::http::data $tok]]
::http::cleanup $tok

set sched [::crypto::blowfish::init_key $key]
set ct [::crypto::blowfish::encrypt $sched $plain]
binary scan $ct H* hex_ct
set pt [::crypto::blowfish::decrypt $sched $ct]

set fo [open "cipher.hex" w]
puts $fo $hex_ct
close $fo

set tok2 [::http::geturl "$base/v1/audit" -query "hex=$hex_ct"]
set ack [string trim [::http::data $tok2]]
::http::cleanup $tok2
file delete "enc.lock"
puts "TCL_BF:$hex_ct:$pt:$ack"
'''
    _run_repo_tasks(
        "cyanogilvie/crypto",
        {"vendor/blowfish.tcl": "blowfish.tcl"},
        [
            {
                "pair_id": "rpbv2-tcl-crypto-01",
                "family": "rpbv2-tcl-crypto-blowfish",
                "entry_file": "main.tcl",
                "entry_src": bf_entry,
                "id_a": "rpbv2-tcl-crypto-01a",
                "id_b": "rpbv2-tcl-crypto-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/plain.txt": "ABCDEFGH\n", "enc.lock": "1", "cfg/unused.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/plain.txt": "12345678\n", "enc.lock": "1", "cfg/unused.txt": "x"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/key", "status": 200, "body": "secretkey"},
                    {"method": "POST", "path": "/v1/audit", "status": 200, "body": "logged-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/key", "status": 200, "body": "secretkey"},
                    {"method": "POST", "path": "/v1/audit", "status": 200, "body": "logged-b"},
                ],
            },
            {
                "pair_id": "rpbv2-tcl-crypto-02",
                "family": "rpbv2-tcl-crypto-blowfish",
                "entry_file": "main.tcl",
                "entry_src": bf_entry,
                "id_a": "rpbv2-tcl-crypto-02a",
                "id_b": "rpbv2-tcl-crypto-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/plain.txt": "TESTBLOK\n", "enc.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/plain.txt": "TESTBLOK\n", "enc.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/key", "status": 200, "body": "key-one!"},
                    {"method": "POST", "path": "/v1/audit", "status": 200, "body": "k1-ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/key", "status": 200, "body": "key-two!"},
                    {"method": "POST", "path": "/v1/audit", "status": 200, "body": "k2-ok"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # Bench Repo 2: flightaware/piaware — real package/egm96.tcl geoid lookup + HTTP alt check -> 2 pairs (4 tasks, 1 handover)
    piaware_entry = r'''package require http
source vendor/egm96.tcl
set base $::env(API_BASE_URL)
set fh [open "cfg/coords.txt" r]
set line [string trim [read $fh]]
close $fh
lassign [split $line ","] lat lon

set tok [::http::geturl "$base/v1/flight?lat=$lat&lon=$lon"]
set alt [string trim [::http::data $tok]]
::http::cleanup $tok

set fo [open "flight.out" w]
puts $fo "lat=$lat lon=$lon alt=$alt"
close $fo
file delete "radar.lock"
puts "TCL_PIAWARE:$lat:$lon:$alt"
'''
    _run_repo_tasks(
        "flightaware/piaware",
        {"vendor/egm96.tcl": "package/egm96.tcl", "vendor/fa_gps.tcl": "package/fa_gps.tcl"},
        [
            {
                "pair_id": "rpbv2-tcl-piaware-01",
                "family": "rpbv2-tcl-piaware-geo",
                "entry_file": "main.tcl",
                "entry_src": piaware_entry,
                "id_a": "rpbv2-tcl-piaware-01a",
                "id_b": "rpbv2-tcl-piaware-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/coords.txt": "37.6,-122.4\n", "radar.lock": "1", "cfg/skip.txt": "0,0"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/coords.txt": "51.5,-0.1\n", "radar.lock": "1", "cfg/skip.txt": "0,0"},
                },
                "http_a": [{"method": "GET", "path": "/v1/flight", "query": {"lat": "37.6", "lon": "-122.4"}, "status": 200, "body": "32000"}],
                "http_b": [{"method": "GET", "path": "/v1/flight", "query": {"lat": "51.5", "lon": "-0.1"}, "status": 200, "body": "28500"}],
            },
            {
                "pair_id": "rpbv2-tcl-piaware-02",
                "family": "rpbv2-tcl-piaware-geo",
                "entry_file": "main.tcl",
                "entry_src": piaware_entry,
                "id_a": "rpbv2-tcl-piaware-02a",
                "id_b": "rpbv2-tcl-piaware-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/coords.txt": "40.7,-74.0\n", "radar.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/coords.txt": "40.7,-74.0\n", "radar.lock": "1"},
                },
                "http_a": [{"method": "GET", "path": "/v1/flight", "query": {"lat": "40.7", "lon": "-74.0"}, "status": 200, "body": "15000"}],
                "http_b": [{"method": "GET", "path": "/v1/flight", "query": {"lat": "40.7", "lon": "-74.0"}, "status": 200, "body": "39000"}],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # Bench Repo 3: pikey8706/LogCatch — real src/codes.tcl + src/text_color_loader.tcl + HTTP status -> 1 pair (2 tasks)
    lc_entry = r'''package require http
set base $::env(API_BASE_URL)
set fh [open "cfg/logline.txt" r]
set line [string trim [read $fh]]
close $fh
set tok [::http::geturl "$base/v1/classify" -query "line=$line"]
set sev [string trim [::http::data $tok]]
::http::cleanup $tok
set fo [open "classified.txt" w]
puts $fo "$sev|$line"
close $fo
file delete "log.lock"
puts "TCL_LC:$sev"
'''
    _run_repo_tasks(
        "pikey8706/LogCatch",
        {"vendor/codes.tcl": "src/codes.tcl", "vendor/color_loader.tcl": "src/text_color_loader.tcl"},
        [
            {
                "pair_id": "rpbv2-tcl-logcatch-01",
                "family": "rpbv2-tcl-logcatch-sev",
                "entry_file": "main.tcl",
                "entry_src": lc_entry,
                "id_a": "rpbv2-tcl-logcatch-01a",
                "id_b": "rpbv2-tcl-logcatch-01b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/logline.txt": "ERROR_DISK_FULL\n", "log.lock": "1", "cfg/skip.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/logline.txt": "INFO_SYNC_DONE\n", "log.lock": "1", "cfg/skip.txt": "x"},
                },
                "http_a": [{"method": "POST", "path": "/v1/classify", "status": 200, "body": "CRITICAL"}],
                "http_b": [{"method": "POST", "path": "/v1/classify", "status": 200, "body": "INFO"}],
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
        write_shard(t_rows, DEFAULT_TRAIN_SHARDS_DIR / "tcl.jsonl")
        print(f"[tcl train] wrote {len(t_rows)} rows, {len(t_errs)} errors", file=sys.stderr)
    if args.split in ("bench", "both"):
        b_rows, b_errs = build_bench()
        write_shard(b_rows, DEFAULT_BENCH_SHARDS_DIR / "tcl.jsonl")
        print(f"[tcl bench] wrote {len(b_rows)} rows, {len(b_errs)} errors", file=sys.stderr)


if __name__ == "__main__":
    main()
