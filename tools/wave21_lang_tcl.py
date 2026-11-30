#!/usr/bin/env python3
"""Wave 21 — Real-OSS Tcl 8.6 Targeted Weak-Language Builder (`strace -f` + `_RecordingHttpProxy`).

6 brand-new disjoint pure-Tcl GitHub OSS repos x 4 tasks = 24 tasks (12 divergent causal pairs, 4 live handovers):
  1. jorge-leon/ton              (TON / pure-Tcl right-to-left JSON parser)       [4 tasks, 2 pairs, handover on pair 1]
  2. dbohdan/tcl-fcgi            (pure-Tcl FastCGI HTML entities + template)      [4 tasks, 2 pairs]
  3. Frostlake-DB/frostlake-tcl  (pure-Tcl DSN URL parser + SQL named binder)     [4 tasks, 2 pairs, handover on pair 1]
  4. dbohdan/ptjd                (pure-Tcl Huffman/bit/binary helpers)            [4 tasks, 2 pairs]
  5. markuskimius/getopt-tcl     (pure-Tcl POSIX getopt option parser)            [4 tasks, 2 pairs]
  6. tcler/getopt.tcl            (pure-Tcl GNU-style getOpt-2.0 option parser)    [4 tasks, 2 pairs]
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

from wave21_oss_lib import (  # noqa: E402
    DEFAULT_SHARDS_DIR,
    WAVE21_NAME,
    clone_oss_repo,
    export_real_io_pair,
    read_oss_files,
    write_shard,
)

TRACK = "tcl-messy-io"


def _mk_tcl_task(
    *,
    tid: str,
    family: str,
    files: dict[str, str],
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
        "entryFile": "main.tcl",
        "argv": argv,
        "stdin": "",
        "initialWorld": initial_world,
    }
    if http_fixtures:
        task["httpFixtures"] = http_fixtures
    return task


ENTRY_TON = r'''package require http
source [file join [file dirname [info script]] vendor ton.tcl]

set base $::env(API_BASE_URL)
set fh [open "cfg/local.json" r]
set raw [read $fh]
close $fh

set parsed [ton::json2ton $raw]
set d [namespace eval ton::2list $parsed]

set tok [::http::geturl "$base/v1/ton-override"]
set remote_raw [string trim [::http::data $tok]]
::http::cleanup $tok
set rparsed [ton::json2ton $remote_raw]
set rd [namespace eval ton::2list $rparsed]

file mkdir out
set out "local=$d\nremote=$rd\n"
set fo [open "out/ton_merged.txt" w]
puts -nonewline $fo $out
close $fo

set tok2 [::http::geturl "$base/v1/ton-ack" -query "lsize=[llength $d]&rsize=[llength $rd]"]
set ack [string trim [::http::data $tok2]]
::http::cleanup $tok2
file delete "ton.lock"
puts "TCL_TON:[llength $d]:[llength $rd]:$ack"
'''

ENTRY_FCGI = r'''package require http
source [file join [file dirname [info script]] vendor fcgi-helpers.tcl]

set base $::env(API_BASE_URL)
set fh [open "cfg/page.tmpl" r]
set tmpl [read $fh]
close $fh

set tok [::http::geturl "$base/v1/page-title"]
set raw_title [string trim [::http::data $tok]]
::http::cleanup $tok

set title [fcgi::helpers::entities $raw_title]
set script [fcgi::helpers::tmpl_parser $tmpl]
eval $script

file mkdir out
set fo [open "out/rendered.html" w]
puts -nonewline $fo $_output
close $fo

set tok2 [::http::geturl "$base/v1/render-ack" -query "bytes=[string length $_output]"]
set ack [string trim [::http::data $tok2]]
::http::cleanup $tok2
file delete "fcgi.lock"
puts "TCL_FCGI:[string length $_output]:$title:$ack"
'''

ENTRY_FROSTLAKE = r'''package require http
source [file join [file dirname [info script]] vendor errors.tcl]
source [file join [file dirname [info script]] vendor sql.tcl]
source [file join [file dirname [info script]] vendor dsn.tcl]
source [file join [file dirname [info script]] vendor binding.tcl]

set base $::env(API_BASE_URL)
set fh [open "cfg/dsn.txt" r]
set dsn_str [string trim [read $fh]]
close $fh

set cfg [::frostlake::dsn::parse $dsn_str]
set url [::frostlake::dsn::baseurl $cfg]

set tok [::http::geturl "$base/v1/sql-template"]
set sql [string trim [::http::data $tok]]
::http::cleanup $tok

set cnt [::frostlake::bind::count $sql]
set names [::frostlake::bind::names $sql]
file mkdir out
set summary "url=$url\ncount=$cnt\nnames=[join $names ,]\n"
set fo [open "out/dsn_plan.txt" w]
puts -nonewline $fo $summary
close $fo

set tok2 [::http::geturl "$base/v1/plan-ack" -query "cnt=$cnt&host=[dict get $cfg host]"]
set ack [string trim [::http::data $tok2]]
::http::cleanup $tok2
file delete "dsn.lock"
puts "TCL_FROST:[dict get $cfg host]:$cnt:[join $names ,]:$ack"
'''

ENTRY_PTJD = r'''package require http
source [file join [file dirname [info script]] vendor ptjd.tcl]

set base $::env(API_BASE_URL)
set fh [open "cfg/bytes.txt" r]
set line [string trim [read $fh]]
close $fh

set tok [::http::geturl "$base/v1/bit-width"]
set width [string trim [::http::data $tok]]
::http::cleanup $tok

set out_bits {}
foreach n [split $line ","] {
    lappend out_bits [::ptjd::int-to-binary-digits $n $width]
}
set joined [join $out_bits " "]
file mkdir out
set fo [open "out/bits.txt" w]
puts $fo $joined
close $fo

set tok2 [::http::geturl "$base/v1/bits-ack" -query "n=[llength $out_bits]&w=$width"]
set ack [string trim [::http::data $tok2]]
::http::cleanup $tok2
file delete "ptjd.lock"
puts "TCL_PTJD:[llength $out_bits]:$joined:$ack"
'''

ENTRY_GETOPT_M = r'''package require http
source [file join [file dirname [info script]] vendor getopt.tcl]

set base $::env(API_BASE_URL)
set fh [open "cfg/flags.txt" r]
set raw_args [split [string trim [read $fh]] " "]
close $fh

set spec {v: 1 m: 1 f 0}
set seen_opts {}
set rest {}
while {[set rc [getopt $raw_args $spec]] != -1} {
    if {$rc eq "-"} {
        lappend rest $optarg
    } elseif {$rc eq "?"} {
        lappend seen_opts "err:$optopt"
    } else {
        lappend seen_opts "$rc=$optarg"
    }
}

set tok [::http::geturl "$base/v1/cli-policy"]
set policy [string trim [::http::data $tok]]
::http::cleanup $tok

file mkdir out
set fo [open "out/cli_parsed.txt" w]
puts $fo "opts=[join $seen_opts ,]"
puts $fo "rest=[join $rest ,]"
puts $fo "policy=$policy"
close $fo

set tok2 [::http::geturl "$base/v1/cli-ack" -query "nrest=[llength $rest]&policy=$policy"]
set ack [string trim [::http::data $tok2]]
::http::cleanup $tok2
file delete "opt.lock"
puts "TCL_GOPT:[join $seen_opts ,]:[llength $rest]:$policy:$ack"
'''

ENTRY_GETOPT_T = r'''package require http
source [file join [file dirname [info script]] vendor getOpt.tcl]

set base $::env(API_BASE_URL)
set fh [open "cfg/argv.txt" r]
set raw_args [split [string trim [read $fh]] " "]
close $fh

set optList {
    "*Options:" {
        env   {arg y}
        dry   {arg n}
        limit {arg y}
    }
}
array set valid {}
array set invalid {}
set rest {}
::getOpt::getOptions $optList $raw_args valid invalid rest

set tok [::http::geturl "$base/v1/deploy-gate"]
set gate [string trim [::http::data $tok]]
::http::cleanup $tok

set keys [lsort [array names valid]]
file mkdir out
set fo [open "out/parsed_opts.txt" w]
puts $fo "valid=[join $keys ,]"
puts $fo "rest=[join $rest ,]"
puts $fo "gate=$gate"
close $fo

set tok2 [::http::geturl "$base/v1/gate-ack" -query "nvalid=[llength $keys]&gate=$gate"]
set ack [string trim [::http::data $tok2]]
::http::cleanup $tok2
file delete "gopt2.lock"
puts "TCL_GOPT2:[join $keys ,]:$gate:$ack"
'''


REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo": "jorge-leon/ton",
        "file_map": {"vendor/ton.tcl": "ton.tcl"},
        "entry_src": ENTRY_TON,
        "pairs": [
            {
                "pair_id": "w21-tcl-ton-p1",
                "family": "w21-tcl-ton",
                "id_a": "w21-tcl-ton-01a",
                "id_b": "w21-tcl-ton-01b",
                "handover_a": True,
                "handover_b": True,
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/local.json": "{\"a\":1,\"b\":\"ok\"}", "ton.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/local.json": "{\"a\":2,\"b\":\"hi\",\"c\":true}", "ton.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/ton-override", "status": 200, "body": "[10,20]"},
                    {"method": "POST", "path": "/v1/ton-ack", "status": 200, "body": "ack-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/ton-override", "status": 200, "body": "[10,20,30]"},
                    {"method": "POST", "path": "/v1/ton-ack", "status": 200, "body": "ack-b"},
                ],
            },
            {
                "pair_id": "w21-tcl-ton-p2",
                "family": "w21-tcl-ton",
                "id_a": "w21-tcl-ton-02a",
                "id_b": "w21-tcl-ton-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/local.json": "[\"x\",\"y\"]", "ton.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/local.json": "[\"x\",\"y\",\"z\"]", "ton.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/ton-override", "status": 200, "body": "{\"k\":5}"},
                    {"method": "POST", "path": "/v1/ton-ack", "status": 200, "body": "ok-1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/ton-override", "status": 200, "body": "{\"k\":9,\"m\":0}"},
                    {"method": "POST", "path": "/v1/ton-ack", "status": 200, "body": "ok-2"},
                ],
            },
        ],
    },
    {
        "repo": "dbohdan/tcl-fcgi",
        "file_map": {"vendor/fcgi-helpers.tcl": "tcl-src/fcgi-helpers.tcl"},
        "entry_src": ENTRY_FCGI,
        "pairs": [
            {
                "pair_id": "w21-tcl-fcgi-p1",
                "family": "w21-tcl-fcgi",
                "id_a": "w21-tcl-fcgi-01a",
                "id_b": "w21-tcl-fcgi-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/page.tmpl": "<h1><%= {$title} %></h1>", "fcgi.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/page.tmpl": "<h1><%= {$title} %></h1>", "fcgi.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/page-title", "status": 200, "body": "A & B"},
                    {"method": "POST", "path": "/v1/render-ack", "status": 200, "body": "done-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/page-title", "status": 200, "body": "<Admin>"},
                    {"method": "POST", "path": "/v1/render-ack", "status": 200, "body": "done-b"},
                ],
            },
            {
                "pair_id": "w21-tcl-fcgi-p2",
                "family": "w21-tcl-fcgi",
                "id_a": "w21-tcl-fcgi-02a",
                "id_b": "w21-tcl-fcgi-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/page.tmpl": "<p><%= {$title} %></p>", "fcgi.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/page.tmpl": "<div><%= {$title} %></div>", "fcgi.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/page-title", "status": 200, "body": "v1.0"},
                    {"method": "POST", "path": "/v1/render-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/page-title", "status": 200, "body": "v2.0 \"rc\""},
                    {"method": "POST", "path": "/v1/render-ack", "status": 200, "body": "ok-b"},
                ],
            },
        ],
    },
    {
        "repo": "Frostlake-DB/frostlake-tcl",
        "file_map": {
            "vendor/errors.tcl": "errors.tcl",
            "vendor/sql.tcl": "sql.tcl",
            "vendor/dsn.tcl": "dsn.tcl",
            "vendor/binding.tcl": "binding.tcl",
        },
        "entry_src": ENTRY_FROSTLAKE,
        "pairs": [
            {
                "pair_id": "w21-tcl-frost-p1",
                "family": "w21-tcl-frostlake",
                "id_a": "w21-tcl-frost-01a",
                "id_b": "w21-tcl-frost-01b",
                "handover_a": True,
                "handover_b": True,
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/dsn.txt": "http://db1.local:8080/prod\n", "dsn.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/dsn.txt": "https://db2.local:8443/stage\n", "dsn.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/sql-template", "status": 200, "body": "SELECT * FROM users WHERE id = :uid AND role = :role"},
                    {"method": "POST", "path": "/v1/plan-ack", "status": 200, "body": "plan-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/sql-template", "status": 200, "body": "SELECT id FROM orders WHERE tenant = :t"},
                    {"method": "POST", "path": "/v1/plan-ack", "status": 200, "body": "plan-b"},
                ],
            },
            {
                "pair_id": "w21-tcl-frost-p2",
                "family": "w21-tcl-frostlake",
                "id_a": "w21-tcl-frost-02a",
                "id_b": "w21-tcl-frost-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/dsn.txt": "http://eu.local:9000/app\n", "dsn.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/dsn.txt": "http://us.local:9001/app\n", "dsn.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/sql-template", "status": 200, "body": "DELETE FROM sessions WHERE exp < :ts"},
                    {"method": "POST", "path": "/v1/plan-ack", "status": 200, "body": "ack-eu"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/sql-template", "status": 200, "body": "UPDATE jobs SET state = :st WHERE id = :id AND owner = :own"},
                    {"method": "POST", "path": "/v1/plan-ack", "status": 200, "body": "ack-us"},
                ],
            },
        ],
    },
    {
        "repo": "dbohdan/ptjd",
        "file_map": {"vendor/ptjd.tcl": "ptjd.tcl"},
        "entry_src": ENTRY_PTJD,
        "pairs": [
            {
                "pair_id": "w21-tcl-ptjd-p1",
                "family": "w21-tcl-ptjd",
                "id_a": "w21-tcl-ptjd-01a",
                "id_b": "w21-tcl-ptjd-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/bytes.txt": "5,10\n", "ptjd.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/bytes.txt": "3,12,15\n", "ptjd.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/bit-width", "status": 200, "body": "4"},
                    {"method": "POST", "path": "/v1/bits-ack", "status": 200, "body": "ok-4"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/bit-width", "status": 200, "body": "6"},
                    {"method": "POST", "path": "/v1/bits-ack", "status": 200, "body": "ok-6"},
                ],
            },
            {
                "pair_id": "w21-tcl-ptjd-p2",
                "family": "w21-tcl-ptjd",
                "id_a": "w21-tcl-ptjd-02a",
                "id_b": "w21-tcl-ptjd-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/bytes.txt": "1,7\n", "ptjd.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/bytes.txt": "2,9\n", "ptjd.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/bit-width", "status": 200, "body": "5"},
                    {"method": "POST", "path": "/v1/bits-ack", "status": 200, "body": "ok-5"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/bit-width", "status": 200, "body": "8"},
                    {"method": "POST", "path": "/v1/bits-ack", "status": 200, "body": "ok-8"},
                ],
            },
        ],
    },
    {
        "repo": "markuskimius/getopt-tcl",
        "file_map": {"vendor/getopt.tcl": "lib/getopt.tcl"},
        "entry_src": ENTRY_GETOPT_M,
        "pairs": [
            {
                "pair_id": "w21-tcl-gopt-p1",
                "family": "w21-tcl-getopt",
                "id_a": "w21-tcl-gopt-01a",
                "id_b": "w21-tcl-gopt-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/flags.txt": "-v 2 -f target1\n", "opt.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/flags.txt": "-m fast target1 target2\n", "opt.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/cli-policy", "status": 200, "body": "strict"},
                    {"method": "POST", "path": "/v1/cli-ack", "status": 200, "body": "ok-strict"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/cli-policy", "status": 200, "body": "relaxed"},
                    {"method": "POST", "path": "/v1/cli-ack", "status": 200, "body": "ok-relaxed"},
                ],
            },
            {
                "pair_id": "w21-tcl-gopt-p2",
                "family": "w21-tcl-getopt",
                "id_a": "w21-tcl-gopt-02a",
                "id_b": "w21-tcl-gopt-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/flags.txt": "-f a b\n", "opt.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/flags.txt": "-v 9 -m safe c\n", "opt.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/cli-policy", "status": 200, "body": "audit"},
                    {"method": "POST", "path": "/v1/cli-ack", "status": 200, "body": "ok-audit"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/cli-policy", "status": 200, "body": "canary"},
                    {"method": "POST", "path": "/v1/cli-ack", "status": 200, "body": "ok-canary"},
                ],
            },
        ],
    },
    {
        "repo": "tcler/getopt.tcl",
        "file_map": {"vendor/getOpt.tcl": "getOpt-2.0/getOpt.tcl"},
        "entry_src": ENTRY_GETOPT_T,
        "pairs": [
            {
                "pair_id": "w21-tcl-gopt2-p1",
                "family": "w21-tcl-getopt2",
                "id_a": "w21-tcl-gopt2-01a",
                "id_b": "w21-tcl-gopt2-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/argv.txt": "-env prod -dry svc1\n", "gopt2.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/argv.txt": "-env dev -limit 5 svc1 svc2\n", "gopt2.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/deploy-gate", "status": 200, "body": "open"},
                    {"method": "POST", "path": "/v1/gate-ack", "status": 200, "body": "ack-open"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/deploy-gate", "status": 200, "body": "hold"},
                    {"method": "POST", "path": "/v1/gate-ack", "status": 200, "body": "ack-hold"},
                ],
            },
            {
                "pair_id": "w21-tcl-gopt2-p2",
                "family": "w21-tcl-getopt2",
                "id_a": "w21-tcl-gopt2-02a",
                "id_b": "w21-tcl-gopt2-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/argv.txt": "-env stage jobA\n", "gopt2.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/argv.txt": "-env prod -limit 20 -dry jobB\n", "gopt2.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/deploy-gate", "status": 200, "body": "auto"},
                    {"method": "POST", "path": "/v1/gate-ack", "status": 200, "body": "ack-auto"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/deploy-gate", "status": 200, "body": "manual"},
                    {"method": "POST", "path": "/v1/gate-ack", "status": 200, "body": "ack-manual"},
                ],
            },
        ],
    },
]


def build_tcl_shard(out_path: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for rspec in REPO_SPECS:
        repo = rspec["repo"]
        try:
            with clone_oss_repo(repo) as (rdir, oss_meta):
                vendored = read_oss_files(rdir, rspec["file_map"])
                oss_files = list(rspec["file_map"].values())
                base_files = {**vendored, "main.tcl": rspec["entry_src"]}
                for p in rspec["pairs"]:
                    ta = _mk_tcl_task(
                        tid=p["id_a"],
                        family=p["family"],
                        files=base_files,
                        argv=p.get("argv_a", []),
                        initial_world=p["world_a"],
                        http_fixtures=p.get("http_a"),
                    )
                    tb = _mk_tcl_task(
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
                        print(f"[w21/tcl] OK {p['pair_id']} ({repo})", file=sys.stderr, flush=True)
                    except Exception as exc:
                        errors.append({"repo": repo, "pair_id": p["pair_id"], "error": str(exc)[:400]})
                        print(f"[w21/tcl] FAIL {p['pair_id']}: {exc}", file=sys.stderr, flush=True)
        except Exception as exc:
            errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:400]})
            print(f"[w21/tcl] REPO FAIL {repo}: {exc}", file=sys.stderr, flush=True)

    write_shard(rows, out_path)
    return {"language": "tcl", "rows": len(rows), "errors": errors, "out": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "tcl.jsonl")
    args = ap.parse_args()
    res = build_tcl_shard(args.out)
    print(f"[w21/tcl] DONE rows={res['rows']} errors={len(res['errors'])} -> {res['out']}")
    if res["errors"]:
        for e in res["errors"]:
            print("  ERR:", e)


if __name__ == "__main__":
    main()
