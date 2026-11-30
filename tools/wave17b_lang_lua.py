#!/usr/bin/env python3
"""Wave 17B + RealPolyglotBench v2 Part 2 — Real-OSS Lua 5.4 Builder (strace -f + _RecordingHttpProxy).

Train (20 tasks, 10 divergent pairs, 5 disjoint GitHub OSS repos, 4 live handovers):
  1. rxi/json.lua          (pure-Lua JSON encoder/decoder)
  2. rxi/lume              (pure-Lua functional/table utility library)
  3. kikito/inspect.lua    (pure-Lua value serializer)
  4. kikito/semver.lua     (pure-Lua SemVer 2.0 parser & comparator)
  5. kikito/middleclass    (pure-Lua OOP class hierarchy library)

Benchmark Part 2 `lua-messy-io` (10 tasks, 5 divergent pairs, 3 completely disjoint GitHub OSS repos, 2 live handovers):
  6. Yonaba/Moses          (pure-Lua functional programming library)
  7. kikito/router.lua     (pure-Lua URL router)
  8. mpeterv/sha1          (multi-file pure-Lua SHA-1 digest library)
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


def _mk_lua_task(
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
        "language": "lua",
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
                ta = _mk_lua_task(
                    tid=spec["id_a"],
                    family=spec["family"],
                    files=files,
                    entry_file=spec["entry_file"],
                    argv=spec["argv_a"],
                    initial_world=spec["world_a"],
                    http_fixtures=spec.get("http_a"),
                )
                tb = _mk_lua_task(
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
                    print(f"[lua/{track}] OK {spec['pair_id']} ({repo})", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append({"repo": repo, "pair_id": spec["pair_id"], "error": str(exc)[:300]})
                    print(f"[lua/{track}] FAIL {spec['pair_id']}: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:300]})
        print(f"[lua/{track}] CLONE FAIL {repo}: {exc}", file=sys.stderr, flush=True)


def build_train() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    wave = "wave17b-real-io-remaining8"
    track = "wave17b-lua-real-io"

    # 1. rxi/json.lua — decode sandbox JSON + fetch HTTP policy + write encoded result + POST + unlink
    json_entry = r'''local json = require("lib.json")
local base = assert(os.getenv("API_BASE_URL"))
local cfg_path = arg[1] or "cfg/order.json"
local fh = assert(io.open(cfg_path, "r"))
local order = json.decode(fh:read("*a"))
fh:close()

local p1 = assert(io.popen("curl -sS '" .. base .. "/v1/tax?region=" .. order.region .. "'", "r"))
local tax_obj = json.decode(p1:read("*a"))
p1:close()

local total = math.floor(order.amount * (100 + tax_obj.rate_pct) / 100)
local out_arr = { order.id, order.region, total }
local encoded = json.encode(out_arr)

local fo = assert(io.open("receipt.json", "w"))
fo:write(encoded .. "\n")
fo:close()

local p2 = assert(io.popen("curl -sS -X POST -H 'Content-Type: application/json' --data '" .. encoded .. "' '" .. base .. "/v1/receipt'", "r"))
local ack = p2:read("*a")
p2:close()

os.remove("order.lock")
print("LUA_JSON:" .. order.id .. ":" .. tostring(total) .. ":" .. ack)
'''
    _run_repo_tasks(
        "rxi/json.lua",
        {"lib/json.lua": "json.lua"},
        [
            {
                "pair_id": "w17b-lua-json-01",
                "family": "w17b-lua-json-tax",
                "entry_file": "main.lua",
                "entry_src": json_entry,
                "id_a": "w17b-lua-json-01a",
                "id_b": "w17b-lua-json-01b",
                "argv_a": ["cfg/order.json"],
                "argv_b": ["cfg/order.json"],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "UNUSED_K": "z"},
                    "fs": {"cfg/order.json": '{"id":"ord-10","region":"EU","amount":200}\n', "order.lock": "1", "unused.json": "{}"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "UNUSED_K": "z"},
                    "fs": {"cfg/order.json": '{"id":"ord-10","region":"EU","amount":200}\n', "order.lock": "1", "unused.json": "{}"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/tax", "query": {"region": "EU"}, "status": 200, "body": {"rate_pct": 20}},
                    {"method": "POST", "path": "/v1/receipt", "status": 200, "body": "ok-eu20"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/tax", "query": {"region": "EU"}, "status": 200, "body": {"rate_pct": 7}},
                    {"method": "POST", "path": "/v1/receipt", "status": 200, "body": "ok-eu7"},
                ],
            },
            {
                "pair_id": "w17b-lua-json-02",
                "family": "w17b-lua-json-tax",
                "entry_file": "main.lua",
                "entry_src": json_entry,
                "id_a": "w17b-lua-json-02a",
                "id_b": "w17b-lua-json-02b",
                "argv_a": ["cfg/a.json"],
                "argv_b": ["cfg/b.json"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/a.json": '{"id":"x1","region":"US","amount":150}\n', "cfg/b.json": '{"id":"x2","region":"JP","amount":150}\n', "order.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/a.json": '{"id":"x1","region":"US","amount":150}\n', "cfg/b.json": '{"id":"x2","region":"JP","amount":150}\n', "order.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/tax", "query": {"region": "US"}, "status": 200, "body": {"rate_pct": 8}},
                    {"method": "POST", "path": "/v1/receipt", "status": 200, "body": "saved-us"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/tax", "query": {"region": "JP"}, "status": 200, "body": {"rate_pct": 10}},
                    {"method": "POST", "path": "/v1/receipt", "status": 200, "body": "saved-jp"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 2. rxi/lume — real lume array/string helpers on sandbox CSV + HTTP threshold + write summary
    lume_entry = r'''local lume = require("lib.lume")
local base = assert(os.getenv("API_BASE_URL"))
local fh = assert(io.open("data/scores.txt", "r"))
local nums = {}
for line in fh:lines() do
  local t = lume.trim(line)
  if #t > 0 then nums[#nums + 1] = tonumber(t) end
end
fh:close()

local p = assert(io.popen("curl -sS '" .. base .. "/v1/cutoff'", "r"))
local cutoff = tonumber(lume.trim(p:read("*a")))
p:close()

local kept = lume.filter(nums, function(x) return x >= cutoff end)
local sorted = lume.sort(kept)
local sum = lume.reduce(sorted, function(a, b) return a + b end, 0)
local out_line = "cutoff=" .. cutoff .. " count=" .. #sorted .. " sum=" .. sum .. " vals=" .. table.concat(sorted, ",")

local fo = assert(io.open("summary.txt", "w"))
fo:write(out_line .. "\n")
fo:close()
os.remove("scores.lock")
print("LUA_LUME:" .. out_line)
'''
    _run_repo_tasks(
        "rxi/lume",
        {"lib/lume.lua": "lume.lua"},
        [
            {
                "pair_id": "w17b-lua-lume-01",
                "family": "w17b-lua-lume-scores",
                "entry_file": "main.lua",
                "entry_src": lume_entry,
                "id_a": "w17b-lua-lume-01a",
                "id_b": "w17b-lua-lume-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/scores.txt": " 45 \n 12 \n 88 \n 60 \n", "scores.lock": "1", "data/skip.txt": "0"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/scores.txt": " 45 \n 12 \n 88 \n 60 \n", "scores.lock": "1", "data/skip.txt": "0"},
                },
                "http_a": [{"method": "GET", "path": "/v1/cutoff", "status": 200, "body": "50"}],
                "http_b": [{"method": "GET", "path": "/v1/cutoff", "status": 200, "body": "30"}],
            },
            {
                "pair_id": "w17b-lua-lume-02",
                "family": "w17b-lua-lume-scores",
                "entry_file": "main.lua",
                "entry_src": lume_entry,
                "id_a": "w17b-lua-lume-02a",
                "id_b": "w17b-lua-lume-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/scores.txt": "10\n20\n30\n", "scores.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/scores.txt": "10\n90\n30\n", "scores.lock": "1"},
                },
                "http_a": [{"method": "GET", "path": "/v1/cutoff", "status": 200, "body": "20"}],
                "http_b": [{"method": "GET", "path": "/v1/cutoff", "status": 200, "body": "20"}],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 3. kikito/semver.lua — compare sandbox installed version vs remote latest release
    semver_entry = r'''local semver = require("lib.semver")
local base = assert(os.getenv("API_BASE_URL"))
local fh = assert(io.open("cfg/current.ver", "r"))
local cur_s = fh:read("*a"):gsub("%s+$", "")
fh:close()

local p = assert(io.popen("curl -sS '" .. base .. "/v1/latest'", "r"))
local lat_s = p:read("*a"):gsub("%s+$", "")
p:close()

local cur = semver(cur_s)
local lat = semver(lat_s)
local action = "up-to-date"
if cur < lat then
  action = (cur ^ lat) and "minor-upgrade" or "major-upgrade"
elseif cur > lat then
  action = "ahead"
end

local fo = assert(io.open("plan.txt", "w"))
fo:write("cur=" .. tostring(cur) .. " lat=" .. tostring(lat) .. " action=" .. action .. "\n")
fo:close()

local p2 = assert(io.popen("curl -sS -X POST --data 'action=" .. action .. "' '" .. base .. "/v1/plan'", "r"))
local ack = p2:read("*a")
p2:close()
os.remove("check.lock")
print("LUA_SEMVER:" .. action .. ":" .. ack)
'''
    _run_repo_tasks(
        "kikito/semver.lua",
        {"lib/semver.lua": "semver.lua"},
        [
            {
                "pair_id": "w17b-lua-semver-01",
                "family": "w17b-lua-semver-upgrade",
                "entry_file": "main.lua",
                "entry_src": semver_entry,
                "id_a": "w17b-lua-semver-01a",
                "id_b": "w17b-lua-semver-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/current.ver": "1.2.3\n", "check.lock": "1", "cfg/old.ver": "0.1.0"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/current.ver": "1.2.3\n", "check.lock": "1", "cfg/old.ver": "0.1.0"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/latest", "status": 200, "body": "1.5.0"},
                    {"method": "POST", "path": "/v1/plan", "status": 200, "body": "auto-ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/latest", "status": 200, "body": "2.0.0"},
                    {"method": "POST", "path": "/v1/plan", "status": 200, "body": "manual-review"},
                ],
            },
            {
                "pair_id": "w17b-lua-semver-02",
                "family": "w17b-lua-semver-upgrade",
                "entry_file": "main.lua",
                "entry_src": semver_entry,
                "id_a": "w17b-lua-semver-02a",
                "id_b": "w17b-lua-semver-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/current.ver": "2.1.0-alpha.1\n", "check.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/current.ver": "2.1.0\n", "check.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/latest", "status": 200, "body": "2.1.0"},
                    {"method": "POST", "path": "/v1/plan", "status": 200, "body": "promote"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/latest", "status": 200, "body": "2.1.0"},
                    {"method": "POST", "path": "/v1/plan", "status": 200, "body": "noop"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 4. kikito/inspect.lua — inspect structured KV config + remote metadata + write snapshot
    inspect_entry = r'''local inspect = require("lib.inspect")
local base = assert(os.getenv("API_BASE_URL"))
local fh = assert(io.open("cfg/env.kv", "r"))
local tbl = {}
for line in fh:lines() do
  local k, v = line:match("^([^=]+)=(.+)$")
  if k and v then tbl[k] = v end
end
fh:close()

local p = assert(io.popen("curl -sS '" .. base .. "/v1/meta?app=" .. (tbl.app or "none") .. "'", "r"))
tbl.remote_tag = p:read("*a"):gsub("%s+$", "")
p:close()

local dumped = inspect(tbl, { newline = " ", indent = "" })
local fo = assert(io.open("snapshot.lua", "w"))
fo:write(dumped .. "\n")
fo:close()
os.remove("snap.lock")
print("LUA_INSPECT:" .. dumped)
'''
    _run_repo_tasks(
        "kikito/inspect.lua",
        {"lib/inspect.lua": "inspect.lua"},
        [
            {
                "pair_id": "w17b-lua-inspect-01",
                "family": "w17b-lua-inspect-snap",
                "entry_file": "main.lua",
                "entry_src": inspect_entry,
                "id_a": "w17b-lua-inspect-01a",
                "id_b": "w17b-lua-inspect-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/env.kv": "app=gateway\ntier=gold\n", "snap.lock": "1", "cfg/extra.kv": "k=v"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/env.kv": "app=gateway\ntier=silver\n", "snap.lock": "1", "cfg/extra.kv": "k=v"},
                },
                "http_a": [{"method": "GET", "path": "/v1/meta", "query": {"app": "gateway"}, "status": 200, "body": "rev-77"}],
                "http_b": [{"method": "GET", "path": "/v1/meta", "query": {"app": "gateway"}, "status": 200, "body": "rev-78"}],
            },
            {
                "pair_id": "w17b-lua-inspect-02",
                "family": "w17b-lua-inspect-snap",
                "entry_file": "main.lua",
                "entry_src": inspect_entry,
                "id_a": "w17b-lua-inspect-02a",
                "id_b": "w17b-lua-inspect-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/env.kv": "app=worker\nmode=batch\n", "snap.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/env.kv": "app=worker\nmode=stream\n", "snap.lock": "1"},
                },
                "http_a": [{"method": "GET", "path": "/v1/meta", "query": {"app": "worker"}, "status": 200, "body": "b-1"}],
                "http_b": [{"method": "GET", "path": "/v1/meta", "query": {"app": "worker"}, "status": 200, "body": "s-2"}],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 5. kikito/middleclass — OOP ledger account hierarchy reading sandbox txns + HTTP bonus rate
    mc_entry = r'''local class = require("lib.middleclass")
local base = assert(os.getenv("API_BASE_URL"))
local Account = class("Account")
function Account:initialize(name, bal)
  self.name = name
  self.balance = bal
end
function Account:apply(delta)
  self.balance = self.balance + delta
end
local BonusAccount = class("BonusAccount", Account)
function BonusAccount:initialize(name, bal, bonus_pct)
  Account.initialize(self, name, bal)
  self.bonus_pct = bonus_pct
end
function BonusAccount:apply(delta)
  if delta > 0 then
    delta = delta + math.floor(delta * self.bonus_pct / 100)
  end
  Account.apply(self, delta)
end

local fh = assert(io.open("data/txns.txt", "r"))
local deltas = {}
for line in fh:lines() do
  local n = tonumber(line)
  if n then deltas[#deltas + 1] = n end
end
fh:close()

local p = assert(io.popen("curl -sS '" .. base .. "/v1/bonus'", "r"))
local pct = tonumber(p:read("*a")) or 0
p:close()

local acc = BonusAccount:new("treasury", 100, pct)
for _, d in ipairs(deltas) do acc:apply(d) end

local fo = assert(io.open("balance.txt", "w"))
fo:write(acc.name .. ":" .. tostring(acc.balance) .. "\n")
fo:close()
os.remove("ledger.lock")
print("LUA_MC:" .. acc.name .. ":" .. tostring(acc.balance))
'''
    _run_repo_tasks(
        "kikito/middleclass",
        {"lib/middleclass.lua": "middleclass.lua"},
        [
            {
                "pair_id": "w17b-lua-mc-01",
                "family": "w17b-lua-middleclass-ledger",
                "entry_file": "main.lua",
                "entry_src": mc_entry,
                "id_a": "w17b-lua-mc-01a",
                "id_b": "w17b-lua-mc-01b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/txns.txt": "50\n-20\n40\n", "ledger.lock": "1", "data/unused.txt": "0"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/txns.txt": "50\n-20\n40\n", "ledger.lock": "1", "data/unused.txt": "0"},
                },
                "http_a": [{"method": "GET", "path": "/v1/bonus", "status": 200, "body": "10"}],
                "http_b": [{"method": "GET", "path": "/v1/bonus", "status": 200, "body": "25"}],
            },
            {
                "pair_id": "w17b-lua-mc-02",
                "family": "w17b-lua-middleclass-ledger",
                "entry_file": "main.lua",
                "entry_src": mc_entry,
                "id_a": "w17b-lua-mc-02a",
                "id_b": "w17b-lua-mc-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/txns.txt": "100\n-30\n", "ledger.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/txns.txt": "100\n-80\n", "ledger.lock": "1"},
                },
                "http_a": [{"method": "GET", "path": "/v1/bonus", "status": 200, "body": "5"}],
                "http_b": [{"method": "GET", "path": "/v1/bonus", "status": 200, "body": "5"}],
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
    track = "lua-messy-io"

    # Bench Repo 1: Yonaba/Moses — pure Lua functional library transforming sandbox metrics + HTTP scale -> 2 pairs (4 tasks, 1 handover)
    moses_entry = r'''local M = require("lib.moses_min")
local base = assert(os.getenv("API_BASE_URL"))
local fh = assert(io.open("cfg/nums.txt", "r"))
local arr = {}
for line in fh:lines() do
  local v = tonumber(line)
  if v then arr[#arr + 1] = v end
end
fh:close()

local p1 = assert(io.popen("curl -sS '" .. base .. "/v1/factor'", "r"))
local factor = tonumber(p1:read("*a")) or 1
p1:close()

local uniq = M.sort(M.unique(arr))
local scaled = M.map(uniq, function(v) return v * factor end)
local total = M.reduce(scaled, function(a, b) return a + b end, 0)
local out_line = "factor=" .. factor .. " total=" .. total .. " vals=" .. table.concat(scaled, ",")

local fo = assert(io.open("scaled.txt", "w"))
fo:write(out_line .. "\n")
fo:close()

local p2 = assert(io.popen("curl -sS -X POST --data 'total=" .. total .. "' '" .. base .. "/v1/report'", "r"))
local ack = p2:read("*a")
p2:close()
os.remove("moses.lock")
print("LUA_MOSES:" .. out_line .. ":" .. ack)
'''
    _run_repo_tasks(
        "Yonaba/Moses",
        {"lib/moses_min.lua": "moses_min.lua"},
        [
            {
                "pair_id": "rpbv2-lua-moses-01",
                "family": "rpbv2-lua-moses-scale",
                "entry_file": "main.lua",
                "entry_src": moses_entry,
                "id_a": "rpbv2-lua-moses-01a",
                "id_b": "rpbv2-lua-moses-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/nums.txt": "5\n2\n5\n8\n", "moses.lock": "1", "cfg/unused.txt": "skip"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/nums.txt": "5\n2\n5\n8\n", "moses.lock": "1", "cfg/unused.txt": "skip"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/factor", "status": 200, "body": "3"},
                    {"method": "POST", "path": "/v1/report", "status": 200, "body": "ok-3x"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/factor", "status": 200, "body": "5"},
                    {"method": "POST", "path": "/v1/report", "status": 200, "body": "ok-5x"},
                ],
            },
            {
                "pair_id": "rpbv2-lua-moses-02",
                "family": "rpbv2-lua-moses-scale",
                "entry_file": "main.lua",
                "entry_src": moses_entry,
                "id_a": "rpbv2-lua-moses-02a",
                "id_b": "rpbv2-lua-moses-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/nums.txt": "1\n4\n4\n", "moses.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/nums.txt": "1\n4\n9\n", "moses.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/factor", "status": 200, "body": "2"},
                    {"method": "POST", "path": "/v1/report", "status": 200, "body": "rep-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/factor", "status": 200, "body": "2"},
                    {"method": "POST", "path": "/v1/report", "status": 200, "body": "rep-b"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # Bench Repo 2: mpeterv/sha1 — multi-file SHA1 library signing sandbox payload + HTTP verification -> 2 pairs (4 tasks, 1 handover)
    sha1_entry = r'''package.path = "./src/?.lua;./src/?/init.lua;" .. package.path
local sha1 = require("sha1")
local base = assert(os.getenv("API_BASE_URL"))
local fh = assert(io.open("data/payload.txt", "r"))
local payload = fh:read("*a"):gsub("%s+$", "")
fh:close()

local p1 = assert(io.popen("curl -sS '" .. base .. "/v1/secret'", "r"))
local key = p1:read("*a"):gsub("%s+$", "")
p1:close()

local mac = sha1.hmac(key, payload)
local fo = assert(io.open("sig.txt", "w"))
fo:write(mac .. "\n")
fo:close()

local p2 = assert(io.popen("curl -sS -X POST --data 'mac=" .. mac .. "' '" .. base .. "/v1/verify'", "r"))
local ack = p2:read("*a")
p2:close()
os.remove("sign.lock")
print("LUA_SHA1:" .. mac:sub(1, 12) .. ":" .. ack)
'''
    _run_repo_tasks(
        "mpeterv/sha1",
        {
            "src/sha1/init.lua": "src/sha1/init.lua",
            "src/sha1/common.lua": "src/sha1/common.lua",
            "src/sha1/lua53_ops.lua": "src/sha1/lua53_ops.lua",
            "src/sha1/pure_lua_ops.lua": "src/sha1/pure_lua_ops.lua",
        },
        [
            {
                "pair_id": "rpbv2-lua-sha1-01",
                "family": "rpbv2-lua-sha1-hmac",
                "entry_file": "main.lua",
                "entry_src": sha1_entry,
                "id_a": "rpbv2-lua-sha1-01a",
                "id_b": "rpbv2-lua-sha1-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/payload.txt": "transfer:100\n", "sign.lock": "1", "data/unused.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/payload.txt": "transfer:250\n", "sign.lock": "1", "data/unused.txt": "x"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/secret", "status": 200, "body": "k-alpha"},
                    {"method": "POST", "path": "/v1/verify", "status": 200, "body": "verified-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/secret", "status": 200, "body": "k-alpha"},
                    {"method": "POST", "path": "/v1/verify", "status": 200, "body": "verified-b"},
                ],
            },
            {
                "pair_id": "rpbv2-lua-sha1-02",
                "family": "rpbv2-lua-sha1-hmac",
                "entry_file": "main.lua",
                "entry_src": sha1_entry,
                "id_a": "rpbv2-lua-sha1-02a",
                "id_b": "rpbv2-lua-sha1-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/payload.txt": "event-sync\n", "sign.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/payload.txt": "event-sync\n", "sign.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/secret", "status": 200, "body": "secret-1"},
                    {"method": "POST", "path": "/v1/verify", "status": 200, "body": "ok-1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/secret", "status": 200, "body": "secret-2"},
                    {"method": "POST", "path": "/v1/verify", "status": 200, "body": "ok-2"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # Bench Repo 3: iskolbin/lbase64 — pure Lua base64 encoder/decoder + HTTP token decode -> 1 pair (2 tasks)
    b64_entry = r'''local base64 = require("lib.base64")
local base = assert(os.getenv("API_BASE_URL"))
local fh = assert(io.open("cfg/msg.txt", "r"))
local msg = fh:read("*a"):gsub("%s+$", "")
fh:close()

local enc = base64.encode(msg)
local p = assert(io.popen("curl -sS -X POST --data '" .. enc .. "' '" .. base .. "/v1/echo_b64'", "r"))
local ret_b64 = p:read("*a"):gsub("%s+$", "")
p:close()

local dec = base64.decode(ret_b64)
local fo = assert(io.open("decoded.txt", "w"))
fo:write(dec .. "\n")
fo:close()
os.remove("b64.lock")
print("LUA_B64:" .. enc .. "=>" .. dec)
'''
    _run_repo_tasks(
        "iskolbin/lbase64",
        {"lib/base64.lua": "base64.lua"},
        [
            {
                "pair_id": "rpbv2-lua-b64-01",
                "family": "rpbv2-lua-b64-codec",
                "entry_file": "main.lua",
                "entry_src": b64_entry,
                "id_a": "rpbv2-lua-b64-01a",
                "id_b": "rpbv2-lua-b64-01b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/msg.txt": "hello-lua\n", "b64.lock": "1", "cfg/skip.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/msg.txt": "wave-17b!\n", "b64.lock": "1", "cfg/skip.txt": "x"},
                },
                "http_a": [{"method": "POST", "path": "/v1/echo_b64", "status": 200, "body": "YWNrLWhlbGxv"}],
                "http_b": [{"method": "POST", "path": "/v1/echo_b64", "status": 200, "body": "YWNrLXdhdmUxN2I="}],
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
        write_shard(t_rows, DEFAULT_TRAIN_SHARDS_DIR / "lua.jsonl")
        print(f"[lua train] wrote {len(t_rows)} rows, {len(t_errs)} errors", file=sys.stderr)
    if args.split in ("bench", "both"):
        b_rows, b_errs = build_bench()
        write_shard(b_rows, DEFAULT_BENCH_SHARDS_DIR / "lua.jsonl")
        print(f"[lua bench] wrote {len(b_rows)} rows, {len(b_errs)} errors", file=sys.stderr)


if __name__ == "__main__":
    main()
