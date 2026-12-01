#!/usr/bin/env python3
"""Wave 27B — Hard Real-OSS Tcl 8.6 Bitwise, Binary, TOML, Typed-JSON & Markdown Builder (`strace -f` + `_RecordingHttpProxy`).

5 brand-new disjoint real OSS pure-Tcl repos x 4 tasks (2 divergent causal pairs each) = 20 verified tasks
(10 divergent pairs, 4 live `context.handover` trajectories):
  1. Base32H/base32h.tcl          (bitwise Base32H human-safe encoder/decoder + base conversion)
  2. jdc8/msgpack                 (pure-Tcl TclOO MessagePack binary packer/unpacker)
  3. avohra25/tomltcl             (pure-Tcl TOML 1.0.0 parser, query & JSON serializer)
  4. rocketship88/typed-json-tcl  (multi-file `source` typed JSON parser + path mutation utilities)
  5. wduquette/tcl-markdown       (pure-Tcl Markdown parser & HTML compiler)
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

from wave27b_oss_lib import (  # noqa: E402
    DEFAULT_SHARDS_DIR,
    WAVE27B_NAME,
    export_real_io_pair,
    open_oss_repo,
    read_oss_files,
    write_shard,
)

TRACK = "wave27b-tcl-real-io"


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


ENTRY_BASE32H = r'''package require http
source [file join [file dirname [info script]] vendor base32h.tcl]

set base $::env(API_BASE_URL)
set fh [open "cfg/ids.txt" r]
set lines [split [string trim [read $fh]] "\n"]
close $fh

set tok [::http::geturl "$base/v1/id-offset"]
set offset [string trim [::http::data $tok]]
::http::cleanup $tok

set encoded {}
set sum 0
foreach n $lines {
    set n [string trim $n]
    if {$n eq ""} continue
    set shifted [expr {$n + $offset}]
    set enc [base32h::encode $shifted]
    set dec [base32h::decode $enc]
    lappend encoded "$enc=$dec"
    incr sum $dec
}

file mkdir out
set fo [open "out/b32h_table.txt" w]
puts $fo "offset=$offset"
puts $fo "items=[join $encoded ,]"
puts $fo "sum=$sum"
close $fo

set tok2 [::http::geturl "$base/v1/b32h-ack" -query "n=[llength $encoded]&sum=$sum"]
set ack [string trim [::http::data $tok2]]
::http::cleanup $tok2
file delete "b32h.lock"
puts "TCL_B32H:[llength $encoded]:$sum:[lindex $encoded 0]:$ack"
'''

ENTRY_MSGPACK = r'''package require http
source [file join [file dirname [info script]] vendor msgpack.tcl]

set base $::env(API_BASE_URL)
set fh [open "cfg/metrics.txt" r]
set raw [string trim [read $fh]]
close $fh

set tok [::http::geturl "$base/v1/metric-tag"]
set tag [string trim [::http::data $tok]]
::http::cleanup $tok

set pairs {}
foreach line [split $raw "\n"] {
    set kv [split [string trim $line] "="]
    if {[llength $kv] == 2} {
        lappend pairs [lindex $kv 0] [lindex $kv 1]
    }
}
lappend pairs "tag" $tag

set p [msgpack::packer new]
$p pack map [expr {[llength $pairs] / 2}]
foreach {k v} $pairs {
    $p pack str $k
    if {[string is integer -strict $v]} {
        $p pack int $v
    } else {
        $p pack str $v
    }
}
set bin [$p data]
$p destroy
set blen [string length $bin]
binary scan $bin H* hex_blob
set unpacked [msgpack::unpack $bin]
set d [msgpack::map2dict $unpacked]
set nkeys [dict size $d]

file mkdir out
set fo [open "out/msgpack_audit.txt" w]
puts $fo "bytes=$blen"
puts $fo "keys=$nkeys"
puts $fo "hex=$hex_blob"
close $fo

set tok2 [::http::geturl "$base/v1/mp-ack" -query "bytes=$blen&keys=$nkeys"]
set ack [string trim [::http::data $tok2]]
::http::cleanup $tok2
file delete "mp.lock"
puts "TCL_MP:$blen:$nkeys:[string range $hex_blob 0 11]:$ack"
'''

ENTRY_TOMLTCL = r'''package require http
source [file join [file dirname [info script]] vendor tomltcl.tcl]

set base $::env(API_BASE_URL)
set fh [open "cfg/app.toml" r]
set raw [read $fh]
close $fh

set doc [::tomltcl::parse $raw]
set name [::tomltcl::unwrap [::tomltcl::get $doc service.name]]
set port [::tomltcl::unwrap [::tomltcl::get $doc server.port]]
set workers [::tomltcl::unwrap [::tomltcl::get $doc server.workers]]

set tok [::http::geturl "$base/v1/toml-scale"]
set extra [string trim [::http::data $tok]]
::http::cleanup $tok
set eff_workers [expr {$workers + $extra}]
set json_repr [::tomltcl::to_json $doc]

file mkdir out
set fo [open "out/toml_resolved.txt" w]
puts $fo "name=$name"
puts $fo "port=$port"
puts $fo "workers=$eff_workers"
puts $fo "json_len=[string length $json_repr]"
close $fo

set tok2 [::http::geturl "$base/v1/toml-ack" -query "name=$name&workers=$eff_workers"]
set ack [string trim [::http::data $tok2]]
::http::cleanup $tok2
file delete "toml.lock"
puts "TCL_TOML:$name:$port:$eff_workers:[string length $json_repr]:$ack"
'''

ENTRY_TYPEDJSON = r'''package require http
set no_tests 1
source [file join [file dirname [info script]] vendor jsonparser.tcl]
source [file join [file dirname [info script]] vendor jsonutilities.tcl]

set base $::env(API_BASE_URL)
set fh [open "cfg/state.json" r]
set raw [read $fh]
close $fh

set parsed [typed_json::json2dict $raw]
set tok [::http::geturl "$base/v1/json-update"]
set patch_val [string trim [::http::data $tok]]
::http::cleanup $tok

set updated [typed_json::setJsonObjectByPath $parsed "service.replicas" $patch_val]
set found_rep [typed_json::findKey $updated "replicas"]
set rep_val [typed_json::getValue [lindex $found_rep 2]]
set rep_type [typed_json::getType [lindex $found_rep 2]]
set found_name [typed_json::findKey $updated "name"]
set svc_name [typed_json::getValue [lindex $found_name 2]]

file mkdir out
set fo [open "out/typed_state.txt" w]
puts $fo "service=$svc_name"
puts $fo "replicas=$rep_val"
puts $fo "type=$rep_type"
close $fo

set tok2 [::http::geturl "$base/v1/tjson-ack" -query "svc=$svc_name&rep=$rep_val"]
set ack [string trim [::http::data $tok2]]
::http::cleanup $tok2
file delete "tjson.lock"
puts "TCL_TJSON:$svc_name:$rep_val:$rep_type:$ack"
'''

ENTRY_MARKDOWN = r'''package require http
source [file join [file dirname [info script]] vendor caius_markdown.tcl]

set base $::env(API_BASE_URL)
set fh [open "doc/notes.md" r]
set local_md [read $fh]
close $fh

set tok [::http::geturl "$base/v1/md-footer"]
set footer [read_http_body $tok]
::http::cleanup $tok

set combined "$local_md\n\n$footer\n"
set html [Markdown::convert $combined]
set h1_cnt [llength [regexp -all -inline {<h1>} $html]]
set li_cnt [llength [regexp -all -inline {<li>} $html]]

file mkdir out
set fo [open "out/rendered.html" w]
puts -nonewline $fo $html
close $fo

set tok2 [::http::geturl "$base/v1/md-ack" -query "bytes=[string length $html]&li=$li_cnt"]
set ack [string trim [::http::data $tok2]]
::http::cleanup $tok2
file delete "md.lock"
puts "TCL_MD:$h1_cnt:$li_cnt:[string length $html]:$ack"
'''

# Fix helper proc in ENTRY_MARKDOWN so it uses ::http::data cleanly
ENTRY_MARKDOWN = ENTRY_MARKDOWN.replace("[read_http_body $tok]", "[string trim [::http::data $tok]]")


def _trim_typed_json_demo(text: str) -> str:
    """Trim only the top-level interactive demo block at the end of jsonparser.tcl (line 1005+)
    so sourcing the library does not print unrelated demo text to stdout."""
    marker = 'puts "=== tDOM-style JSON Parser with Value-Based Typing ==="'
    idx = text.find(marker)
    if idx != -1:
        return text[:idx].rstrip() + "\n"
    return text


REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo": "Base32H/base32h.tcl",
        "file_map": {"vendor/base32h.tcl": "base32h.tcl"},
        "entry_src": ENTRY_BASE32H,
        "pairs": [
            {
                "pair_id": "w27b-tcl-b32h-p1",
                "family": "w27b-tcl-b32h",
                "id_a": "w27b-tcl-b32h-01a",
                "id_b": "w27b-tcl-b32h-01b",
                "handover_a": True,
                "handover_b": True,
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/ids.txt": "100\n2048\n65535\n", "b32h.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/ids.txt": "100\n4096\n99999\n", "b32h.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/id-offset", "status": 200, "body": "17"},
                    {"method": "POST", "path": "/v1/b32h-ack", "status": 200, "body": "b32-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/id-offset", "status": 200, "body": "33"},
                    {"method": "POST", "path": "/v1/b32h-ack", "status": 200, "body": "b32-b"},
                ],
            },
            {
                "pair_id": "w27b-tcl-b32h-p2",
                "family": "w27b-tcl-b32h",
                "id_a": "w27b-tcl-b32h-02a",
                "id_b": "w27b-tcl-b32h-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/ids.txt": "31\n32\n", "b32h.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/ids.txt": "31\n32\n1024\n", "b32h.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/id-offset", "status": 200, "body": "0"},
                    {"method": "POST", "path": "/v1/b32h-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/id-offset", "status": 200, "body": "5"},
                    {"method": "POST", "path": "/v1/b32h-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "jdc8/msgpack",
        "file_map": {"vendor/msgpack.tcl": "msgpack.tcl"},
        "entry_src": ENTRY_MSGPACK,
        "pairs": [
            {
                "pair_id": "w27b-tcl-msgpack-p1",
                "family": "w27b-tcl-msgpack",
                "id_a": "w27b-tcl-msgpack-01a",
                "id_b": "w27b-tcl-msgpack-01b",
                "handover_a": True,
                "handover_b": True,
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/metrics.txt": "cpu=45\nmem=2048\n", "mp.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/metrics.txt": "cpu=88\nmem=4096\ndisk=120\n", "mp.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/metric-tag", "status": 200, "body": "east-1"},
                    {"method": "POST", "path": "/v1/mp-ack", "status": 200, "body": "mp-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/metric-tag", "status": 200, "body": "west-2"},
                    {"method": "POST", "path": "/v1/mp-ack", "status": 200, "body": "mp-b"},
                ],
            },
            {
                "pair_id": "w27b-tcl-msgpack-p2",
                "family": "w27b-tcl-msgpack",
                "id_a": "w27b-tcl-msgpack-02a",
                "id_b": "w27b-tcl-msgpack-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/metrics.txt": "jobs=3\n", "mp.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/metrics.txt": "jobs=15\nerr=0\n", "mp.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/metric-tag", "status": 200, "body": "dev"},
                    {"method": "POST", "path": "/v1/mp-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/metric-tag", "status": 200, "body": "prod"},
                    {"method": "POST", "path": "/v1/mp-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "avohra25/tomltcl",
        "file_map": {"vendor/tomltcl.tcl": "tomltcl.tcl"},
        "entry_src": ENTRY_TOMLTCL,
        "pairs": [
            {
                "pair_id": "w27b-tcl-tomltcl-p1",
                "family": "w27b-tcl-tomltcl",
                "id_a": "w27b-tcl-tomltcl-01a",
                "id_b": "w27b-tcl-tomltcl-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/app.toml": '[service]\nname = "gateway"\n[server]\nport = 8080\nworkers = 4\n', "toml.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/app.toml": '[service]\nname = "gateway"\n[server]\nport = 9090\nworkers = 8\n', "toml.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/toml-scale", "status": 200, "body": "2"},
                    {"method": "POST", "path": "/v1/toml-ack", "status": 200, "body": "tm-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/toml-scale", "status": 200, "body": "4"},
                    {"method": "POST", "path": "/v1/toml-ack", "status": 200, "body": "tm-b"},
                ],
            },
            {
                "pair_id": "w27b-tcl-tomltcl-p2",
                "family": "w27b-tcl-tomltcl",
                "id_a": "w27b-tcl-tomltcl-02a",
                "id_b": "w27b-tcl-tomltcl-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/app.toml": '[service]\nname = "auth"\n[server]\nport = 7000\nworkers = 2\n', "toml.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/app.toml": '[service]\nname = "ledger"\n[server]\nport = 7001\nworkers = 6\n', "toml.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/toml-scale", "status": 200, "body": "1"},
                    {"method": "POST", "path": "/v1/toml-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/toml-scale", "status": 200, "body": "3"},
                    {"method": "POST", "path": "/v1/toml-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "rocketship88/typed-json-tcl",
        "file_map": {
            "vendor/jsonparser.tcl": "jsonparser.tcl",
            "vendor/jsonutilities.tcl": "jsonutilities.tcl",
        },
        "entry_src": ENTRY_TYPEDJSON,
        "pairs": [
            {
                "pair_id": "w27b-tcl-tjson-p1",
                "family": "w27b-tcl-typedjson",
                "id_a": "w27b-tcl-tjson-01a",
                "id_b": "w27b-tcl-tjson-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/state.json": '{"service":{"name":"indexer","replicas":3}}', "tjson.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/state.json": '{"service":{"name":"indexer","replicas":3}}', "tjson.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/json-update", "status": 200, "body": "7"},
                    {"method": "POST", "path": "/v1/tjson-ack", "status": 200, "body": "tj-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/json-update", "status": 200, "body": "12"},
                    {"method": "POST", "path": "/v1/tjson-ack", "status": 200, "body": "tj-b"},
                ],
            },
            {
                "pair_id": "w27b-tcl-tjson-p2",
                "family": "w27b-tcl-typedjson",
                "id_a": "w27b-tcl-tjson-02a",
                "id_b": "w27b-tcl-tjson-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/state.json": '{"service":{"name":"cache","replicas":2}}', "tjson.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/state.json": '{"service":{"name":"queue","replicas":5}}', "tjson.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/json-update", "status": 200, "body": "4"},
                    {"method": "POST", "path": "/v1/tjson-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/json-update", "status": 200, "body": "9"},
                    {"method": "POST", "path": "/v1/tjson-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "wduquette/tcl-markdown",
        "file_map": {"vendor/caius_markdown.tcl": "lib/markdown/caius_markdown.tcl"},
        "entry_src": ENTRY_MARKDOWN,
        "pairs": [
            {
                "pair_id": "w27b-tcl-md-p1",
                "family": "w27b-tcl-markdown",
                "id_a": "w27b-tcl-md-01a",
                "id_b": "w27b-tcl-md-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"doc/notes.md": "# Release\n\n* item-one\n* item-two\n", "md.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"doc/notes.md": "# Release\n\n* item-one\n* item-two\n* item-three\n", "md.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/md-footer", "status": 200, "body": "Status: **green**"},
                    {"method": "POST", "path": "/v1/md-ack", "status": 200, "body": "md-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/md-footer", "status": 200, "body": "Status: **amber**\n\n* extra"},
                    {"method": "POST", "path": "/v1/md-ack", "status": 200, "body": "md-b"},
                ],
            },
            {
                "pair_id": "w27b-tcl-md-p2",
                "family": "w27b-tcl-markdown",
                "id_a": "w27b-tcl-md-02a",
                "id_b": "w27b-tcl-md-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"doc/notes.md": "# Ops\n\nHello *world*.", "md.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"doc/notes.md": "# Ops\n\n# Audit\n\n* check-1", "md.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/md-footer", "status": 200, "body": "End."},
                    {"method": "POST", "path": "/v1/md-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/md-footer", "status": 200, "body": "* check-2"},
                    {"method": "POST", "path": "/v1/md-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
]


def build_all() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for spec in REPO_SPECS:
        repo = spec["repo"]
        try:
            with open_oss_repo(repo, lang="tcl") as (rdir, oss_meta):
                oss_texts = read_oss_files(rdir, spec["file_map"])
                for k, fn in (spec.get("transform_files") or {}).items():
                    if k in oss_texts:
                        oss_texts[k] = fn(oss_texts[k])
                oss_files = sorted(spec["file_map"].values())
                files = {
                    **oss_texts,
                    "main.tcl": spec["entry_src"],
                }
                for p in spec["pairs"]:
                    ta = _mk_tcl_task(
                        tid=p["id_a"],
                        family=p["family"],
                        files=files,
                        argv=p.get("argv_a", []),
                        initial_world=p["world_a"],
                        http_fixtures=p.get("http_a"),
                    )
                    tb = _mk_tcl_task(
                        tid=p["id_b"],
                        family=p["family"],
                        files=files,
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
                            wave=WAVE27B_NAME,
                            track=TRACK,
                            handover_a=p.get("handover_a", False),
                            handover_b=p.get("handover_b", False),
                        )
                        rows.extend(pair_rows)
                        print(f"[wave27b/tcl] OK {p['pair_id']} ({repo})", file=sys.stderr, flush=True)
                    except Exception as exc:
                        errors.append({"repo": repo, "pair_id": p["pair_id"], "error": str(exc)[:400]})
                        print(f"[wave27b/tcl] FAIL {p['pair_id']}: {exc}", file=sys.stderr, flush=True)
        except Exception as exc:
            errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:400]})
            print(f"[wave27b/tcl] REPO FAIL {repo}: {exc}", file=sys.stderr, flush=True)
    return rows, errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "tcl.jsonl")
    args = ap.parse_args()
    rows, errors = build_all()
    write_shard(rows, args.out)
    print(f"[wave27b/tcl] DONE rows={len(rows)} errors={len(errors)} -> {args.out}", file=sys.stderr, flush=True)
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
