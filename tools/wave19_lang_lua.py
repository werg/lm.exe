#!/usr/bin/env python3
"""Wave 19 — Real-OSS Lua 5.4 Bottleneck Scaling Builder (`strace -f` + `_RecordingHttpProxy`).

8 brand-new disjoint GitHub OSS Lua repos x 4 tasks (2 divergent causal pairs) = 32 tasks,
16 divergent pairs, 8 live `context.handover` trajectories:
  1. kikito/md5.lua             (pure-Lua MD5 digest library)
  2. kikito/cron.lua            (pure-Lua timer/scheduler clock library)
  3. kikito/ansicolors.lua      (pure-Lua ANSI color/style formatter)
  4. Dynodzzo/Lua_INI_Parser    (pure-Lua INI config parser/writer)
  5. Olivine-Labs/lustache      (4-file pure-Lua Mustache template engine)
  6. golgote/neturl             (pure-Lua RFC-3986 URL parser & normalizer)
  7. FourierTransformer/ftcsv   (pure-Lua RFC-4180 CSV parser & encoder)
  8. jonstoler/lua-toml         (pure-Lua TOML config parser)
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

LUA_HTTP_HELPER = r'''local M = {}

local function run_curl(cmd)
  local p = assert(io.popen(cmd, "r"))
  local raw = p:read("*a") or ""
  p:close()
  local body, code = raw:match("^(.*)\n(%d%d%d)$")
  if not code then
    return 0, raw
  end
  return tonumber(code), body
end

function M.get_with_retry(base, path, token, max_tries)
  max_tries = max_tries or 2
  local tries = 0
  local code, body = 0, ""
  while tries < max_tries do
    tries = tries + 1
    local auth = ""
    if token and #token > 0 then
      auth = " -H 'Authorization: Bearer " .. token .. "'"
    end
    local cmd = "curl -sS -w '\\n%{http_code}'" .. auth .. " '" .. base .. path .. "'"
    code, body = run_curl(cmd)
    if code ~= 503 and code ~= 429 then
      break
    end
  end
  return code, body, tries
end

function M.get_with_refresh(base, path, token)
  local code, body = run_curl("curl -sS -w '\\n%{http_code}' -H 'Authorization: Bearer " .. token .. "' '" .. base .. path .. "'")
  local refreshed = 0
  if code == 401 then
    local rc, new_tok = run_curl("curl -sS -w '\\n%{http_code}' -X POST -H 'Content-Type: text/plain' --data 'token=" .. token .. "' '" .. base .. "/v1/auth/refresh'")
    if rc == 200 then
      token = new_tok:gsub("[\r\n]+$", "")
      refreshed = 1
      code, body = run_curl("curl -sS -w '\\n%{http_code}' -H 'Authorization: Bearer " .. token .. "' '" .. base .. path .. "'")
    end
  end
  return code, body, token, refreshed
end

function M.post_text(base, path, token, payload)
  local auth = ""
  if token and #token > 0 then
    auth = " -H 'Authorization: Bearer " .. token .. "'"
  end
  local cmd = "curl -sS -w '\\n%{http_code}' -X POST -H 'Content-Type: text/plain'" .. auth .. " --data '" .. payload .. "' '" .. base .. path .. "'"
  return run_curl(cmd)
end

return M
'''

LUA_FS_HELPER = r'''local M = {}

function M.read_all(path)
  local f = assert(io.open(path, "r"))
  local s = f:read("*a")
  f:close()
  return s
end

function M.write_all(path, content)
  local f = assert(io.open(path, "w"))
  f:write(content)
  f:close()
end

function M.unlink(path)
  os.remove(path)
end

return M
'''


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
    rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> None:
    track = "wave19-lua-real-io"
    try:
        with clone_oss_repo(repo) as (rdir, oss_meta):
            vendored = read_oss_files(rdir, file_map)
            oss_files = list(file_map.values())
            for spec in pair_specs:
                files = {
                    **vendored,
                    "app/http.lua": LUA_HTTP_HELPER,
                    "app/fs.lua": LUA_FS_HELPER,
                    spec["entry_file"]: spec["entry_src"],
                }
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
                        wave=WAVE19_NAME,
                        track=track,
                        handover_a=spec.get("handover_a", False),
                        handover_b=spec.get("handover_b", False),
                    )
                    rows.extend(pair_rows)
                    print(f"[wave19/lua] OK {spec['pair_id']} ({repo})", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append({"repo": repo, "pair_id": spec["pair_id"], "error": str(exc)[:300]})
                    print(f"[wave19/lua] FAIL {spec['pair_id']}: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:300]})
        print(f"[wave19/lua] CLONE FAIL {repo}: {exc}", file=sys.stderr, flush=True)


def build_all() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    # 1. kikito/md5.lua — digest sandbox artifact + HTTP salt retry + write manifest + POST + unlink
    md5_entry = r'''local md5 = require("lib.md5")
local http = require("app.http")
local fs = require("app.fs")

local base = assert(os.getenv("API_BASE_URL"))
local token = os.getenv("API_TOKEN") or "md5t"
local raw = fs.read_all(arg[1] or "cfg/payload.txt"):gsub("[\r\n]+$", "")

local code, salt, tries = http.get_with_retry(base, "/v1/salt", token, 3)
salt = salt:gsub("[\r\n]+$", "")
local digest = md5.sumhexa(salt .. ":" .. raw)
local short_sig = digest:sub(1, 12)

fs.write_all("checksum.txt", short_sig .. "\n")
local _, ack = http.post_text(base, "/v1/digest", token, "sig=" .. short_sig .. "&tries=" .. tostring(tries))
fs.unlink("digest.lock")
print("MD5:" .. short_sig .. ":" .. tostring(tries) .. ":" .. ack)
'''
    _run_repo_tasks(
        "kikito/md5.lua",
        {"lib/md5.lua": "md5.lua"},
        [
            {
                "pair_id": "w19-lua-md5-p1",
                "family": "w19-lua-md5",
                "entry_file": "main.lua",
                "entry_src": md5_entry,
                "id_a": "w19-lua-md5-p1a",
                "id_b": "w19-lua-md5-p1b",
                "argv_a": ["cfg/payload.txt"],
                "argv_b": ["cfg/payload.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "m1", "NOISE": "x"},
                    "fs": {"cfg/payload.txt": "release-v1.4.0\n", "digest.lock": "1", "unused.txt": "z"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "m1", "NOISE": "x"},
                    "fs": {"cfg/payload.txt": "release-v1.4.1\n", "digest.lock": "1", "unused.txt": "z"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/salt", "responses": [
                        {"status": 503, "body": "wait"},
                        {"status": 200, "body": "pepper9"},
                    ]},
                    {"method": "POST", "path": "/v1/digest", "status": 200, "body": "verified"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/salt", "responses": [
                        {"status": 503, "body": "wait"},
                        {"status": 200, "body": "pepper9"},
                    ]},
                    {"method": "POST", "path": "/v1/digest", "status": 200, "body": "verified"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-lua-md5-p2",
                "family": "w19-lua-md5",
                "entry_file": "main.lua",
                "entry_src": md5_entry,
                "id_a": "w19-lua-md5-p2a",
                "id_b": "w19-lua-md5-p2b",
                "argv_a": ["cfg/p2.txt"],
                "argv_b": ["cfg/p2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "m2"},
                    "fs": {"cfg/p2.txt": "bundle-alpha\n", "digest.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "m2"},
                    "fs": {"cfg/p2.txt": "bundle-alpha\n", "digest.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/salt", "status": 200, "body": "salt-a"},
                    {"method": "POST", "path": "/v1/digest", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/salt", "status": 200, "body": "salt-b"},
                    {"method": "POST", "path": "/v1/digest", "status": 200, "body": "ok-b"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 2. kikito/cron.lua — simulate cron timers driven by sandbox steps + HTTP interval
    cron_entry = r'''_G.unpack = _G.unpack or table.unpack
local cron = require("lib.cron")
local http = require("app.http")
local fs = require("app.fs")

local base = assert(os.getenv("API_BASE_URL"))
local token = os.getenv("API_TOKEN") or "cr"
local raw = fs.read_all(arg[1] or "cfg/ticks.txt")
local ticks = {}
for n in raw:gmatch("%d+") do
  ticks[#ticks + 1] = tonumber(n)
end

local _, iv_s, tok2, refreshed = http.get_with_refresh(base, "/v1/interval", token)
local iv = tonumber(iv_s) or 5
local fires = 0
local cl = cron.every(iv, function() fires = fires + 1 end)
for _, dt in ipairs(ticks) do
  cl:update(dt)
end

local out = string.format("iv=%d fires=%d running=%.0f refreshed=%d\n", iv, fires, cl.running, refreshed)
fs.write_all("cron_stats.txt", out)
local _, ack = http.post_text(base, "/v1/cron-report", tok2, "fires=" .. tostring(fires) .. "&iv=" .. tostring(iv))
fs.unlink("cron.lock")
print("CRON:" .. tostring(iv) .. ":" .. tostring(fires) .. ":" .. tostring(refreshed) .. ":" .. ack)
'''
    _run_repo_tasks(
        "kikito/cron.lua",
        {"lib/cron.lua": "cron.lua"},
        [
            {
                "pair_id": "w19-lua-cron-p1",
                "family": "w19-lua-cron",
                "entry_file": "main.lua",
                "entry_src": cron_entry,
                "id_a": "w19-lua-cron-p1a",
                "id_b": "w19-lua-cron-p1b",
                "argv_a": ["cfg/ticks.txt"],
                "argv_b": ["cfg/ticks.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "c-old"},
                    "fs": {"cfg/ticks.txt": "4 4 4 4\n", "cron.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "c-old"},
                    "fs": {"cfg/ticks.txt": "4 4 4 4 4 4\n", "cron.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/interval", "responses": [
                        {"status": 401, "body": "expired"},
                        {"status": 200, "body": "5"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "c-new"},
                    {"method": "POST", "path": "/v1/cron-report", "status": 200, "body": "saved"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/interval", "responses": [
                        {"status": 401, "body": "expired"},
                        {"status": 200, "body": "5"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "c-new"},
                    {"method": "POST", "path": "/v1/cron-report", "status": 200, "body": "saved"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-lua-cron-p2",
                "family": "w19-lua-cron",
                "entry_file": "main.lua",
                "entry_src": cron_entry,
                "id_a": "w19-lua-cron-p2a",
                "id_b": "w19-lua-cron-p2b",
                "argv_a": ["cfg/t2.txt"],
                "argv_b": ["cfg/t2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "c-ok"},
                    "fs": {"cfg/t2.txt": "3 3 3 3\n", "cron.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "c-ok"},
                    "fs": {"cfg/t2.txt": "3 3 3 3\n", "cron.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/interval", "status": 200, "body": "4"},
                    {"method": "POST", "path": "/v1/cron-report", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/interval", "status": 200, "body": "6"},
                    {"method": "POST", "path": "/v1/cron-report", "status": 200, "body": "ok-b"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 3. kikito/ansicolors.lua — format styled status banner + HTTP theme + FS write + unlink
    ansi_entry = r'''local ansicolors = require("lib.ansicolors")
local http = require("app.http")
local fs = require("app.fs")

local base = assert(os.getenv("API_BASE_URL"))
local token = os.getenv("API_TOKEN") or "an"
local msg = fs.read_all(arg[1] or "cfg/alert.txt"):gsub("[\r\n]+$", "")

local _, color, tries = http.get_with_retry(base, "/v1/theme", token, 2)
color = color:gsub("[\r\n]+$", "")
local styled = ansicolors("%{" .. color .. "}" .. msg)
local esc_count = 0
for _ in styled:gmatch("\27%[") do esc_count = esc_count + 1 end
local stripped = styled:gsub("\27%[[%d;]*m", "")

fs.write_all("banner.txt", string.format("color=%s esc=%d text=%s\n", color, esc_count, stripped))
local _, ack = http.post_text(base, "/v1/banner-ack", token, "color=" .. color .. "&len=" .. tostring(#styled))
fs.unlink("banner.tmp")
print("ANSI:" .. color .. ":" .. tostring(esc_count) .. ":" .. tostring(#styled) .. ":" .. ack)
'''
    _run_repo_tasks(
        "kikito/ansicolors.lua",
        {"lib/ansicolors.lua": "ansicolors.lua"},
        [
            {
                "pair_id": "w19-lua-ansi-p1",
                "family": "w19-lua-ansi",
                "entry_file": "main.lua",
                "entry_src": ansi_entry,
                "id_a": "w19-lua-ansi-p1a",
                "id_b": "w19-lua-ansi-p1b",
                "argv_a": ["cfg/alert.txt"],
                "argv_b": ["cfg/alert.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "a1"},
                    "fs": {"cfg/alert.txt": "DEPLOY OK\n", "banner.tmp": "old"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "a1"},
                    "fs": {"cfg/alert.txt": "DEPLOY FAILED\n", "banner.tmp": "old"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/theme", "status": 200, "body": "green"},
                    {"method": "POST", "path": "/v1/banner-ack", "status": 200, "body": "shown-ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/theme", "status": 200, "body": "red bright"},
                    {"method": "POST", "path": "/v1/banner-ack", "status": 200, "body": "shown-err"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-lua-ansi-p2",
                "family": "w19-lua-ansi",
                "entry_file": "main.lua",
                "entry_src": ansi_entry,
                "id_a": "w19-lua-ansi-p2a",
                "id_b": "w19-lua-ansi-p2b",
                "argv_a": ["cfg/a2.txt"],
                "argv_b": ["cfg/a2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "a2"},
                    "fs": {"cfg/a2.txt": "CANARY\n", "banner.tmp": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "a2"},
                    "fs": {"cfg/a2.txt": "CANARY\n", "banner.tmp": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/theme", "responses": [
                        {"status": 429, "body": "wait"},
                        {"status": 200, "body": "yellow"},
                    ]},
                    {"method": "POST", "path": "/v1/banner-ack", "status": 200, "body": "ack-y"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/theme", "status": 200, "body": "cyan underline"},
                    {"method": "POST", "path": "/v1/banner-ack", "status": 200, "body": "ack-c"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 4. Dynodzzo/Lua_INI_Parser — parse INI from sandbox + HTTP port override + save INI + POST
    lip_entry = r'''local LIP = require("lib.LIP")
local http = require("app.http")
local fs = require("app.fs")

local base = assert(os.getenv("API_BASE_URL"))
local token = os.getenv("API_TOKEN") or "lip"
local cfg_path = arg[1] or "cfg/app.ini"
local data = LIP.load(cfg_path)

local _, new_port, tok2, refreshed = http.get_with_refresh(base, "/v1/port?svc=" .. tostring(data.server.name), token)
data.server.port = tonumber(new_port) or data.server.port
local out_ini = string.format("[server]\nname=%s\nport=%d\nworkers=%d\n", data.server.name, data.server.port, data.server.workers)
fs.write_all("out_app.ini", out_ini)

local summary = string.format("name=%s port=%d workers=%d refreshed=%d", data.server.name, data.server.port, data.server.workers, refreshed)
local _, ack = http.post_text(base, "/v1/ini-apply", tok2, summary)
fs.unlink("ini.lock")
print("LIP:" .. summary .. ":" .. ack)
'''
    _run_repo_tasks(
        "Dynodzzo/Lua_INI_Parser",
        {"lib/LIP.lua": "LIP.lua"},
        [
            {
                "pair_id": "w19-lua-lip-p1",
                "family": "w19-lua-lip",
                "entry_file": "main.lua",
                "entry_src": lip_entry,
                "id_a": "w19-lua-lip-p1a",
                "id_b": "w19-lua-lip-p1b",
                "argv_a": ["cfg/app.ini"],
                "argv_b": ["cfg/app.ini"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "l-old"},
                    "fs": {"cfg/app.ini": "[server]\nname=edge\nport=8080\nworkers=4\n", "ini.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "l-old"},
                    "fs": {"cfg/app.ini": "[server]\nname=edge\nport=8080\nworkers=8\n", "ini.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/port", "query": {"svc": "edge"}, "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "9090"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "l-new"},
                    {"method": "POST", "path": "/v1/ini-apply", "status": 200, "body": "applied"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/port", "query": {"svc": "edge"}, "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "9090"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "l-new"},
                    {"method": "POST", "path": "/v1/ini-apply", "status": 200, "body": "applied"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-lua-lip-p2",
                "family": "w19-lua-lip",
                "entry_file": "main.lua",
                "entry_src": lip_entry,
                "id_a": "w19-lua-lip-p2a",
                "id_b": "w19-lua-lip-p2b",
                "argv_a": ["cfg/app2.ini"],
                "argv_b": ["cfg/app2.ini"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "l-ok"},
                    "fs": {"cfg/app2.ini": "[server]\nname=auth\nport=7000\nworkers=2\n", "ini.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "l-ok"},
                    "fs": {"cfg/app2.ini": "[server]\nname=auth\nport=7000\nworkers=2\n", "ini.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/port", "query": {"svc": "auth"}, "status": 200, "body": "7443"},
                    {"method": "POST", "path": "/v1/ini-apply", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/port", "query": {"svc": "auth"}, "status": 200, "body": "7001"},
                    {"method": "POST", "path": "/v1/ini-apply", "status": 200, "body": "ok-b"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 5. Olivine-Labs/lustache — 4-file real OSS Mustache renderer + HTTP context + FS write + unlink
    lustache_entry = r'''package.path = "lib/?.lua;lib/?/init.lua;" .. package.path
local lustache = require("lustache")
local http = require("app.http")
local fs = require("app.fs")

local base = assert(os.getenv("API_BASE_URL"))
local token = os.getenv("API_TOKEN") or "lu"
local region = os.getenv("REGION") or "us"
local tmpl = fs.read_all(arg[1] or "cfg/page.mustache")

local _, ver, tries = http.get_with_retry(base, "/v1/version?region=" .. region, token, 3)
ver = ver:gsub("[\r\n]+$", "")
local model = {
  region = region,
  version = ver,
  prod = (region == "prod"),
  nodes = { { name = "n1" }, { name = "n2" } },
}
local rendered = lustache:render(tmpl, model)
fs.write_all("rendered.txt", rendered)
local _, ack = http.post_text(base, "/v1/render-push", token, "region=" .. region .. "&ver=" .. ver)
fs.unlink("render.lock")
print("LUSTACHE:" .. region .. ":" .. ver .. ":" .. tostring(tries) .. ":" .. ack)
'''
    _run_repo_tasks(
        "Olivine-Labs/lustache",
        {
            "lib/lustache.lua": "src/lustache.lua",
            "lib/lustache/context.lua": "src/lustache/context.lua",
            "lib/lustache/renderer.lua": "src/lustache/renderer.lua",
            "lib/lustache/scanner.lua": "src/lustache/scanner.lua",
        },
        [
            {
                "pair_id": "w19-lua-lustache-p1",
                "family": "w19-lua-lustache",
                "entry_file": "main.lua",
                "entry_src": lustache_entry,
                "id_a": "w19-lua-lustache-p1a",
                "id_b": "w19-lua-lustache-p1b",
                "argv_a": ["cfg/page.mustache"],
                "argv_b": ["cfg/page.mustache"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lu1", "REGION": "prod"},
                    "fs": {"cfg/page.mustache": "region={{region}} ver={{version}} {{#prod}}[LIVE]{{/prod}} {{#nodes}}{{name}},{{/nodes}}\n", "render.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lu1", "REGION": "dev"},
                    "fs": {"cfg/page.mustache": "region={{region}} ver={{version}} {{#prod}}[LIVE]{{/prod}} {{#nodes}}{{name}},{{/nodes}}\n", "render.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/version", "query": {"region": "prod"}, "responses": [
                        {"status": 503, "body": "wait"},
                        {"status": 200, "body": "2.4.0"},
                    ]},
                    {"method": "POST", "path": "/v1/render-push", "status": 200, "body": "pushed-prod"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/version", "query": {"region": "dev"}, "status": 200, "body": "2.5.0-rc1"},
                    {"method": "POST", "path": "/v1/render-push", "status": 200, "body": "pushed-dev"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-lua-lustache-p2",
                "family": "w19-lua-lustache",
                "entry_file": "main.lua",
                "entry_src": lustache_entry,
                "id_a": "w19-lua-lustache-p2a",
                "id_b": "w19-lua-lustache-p2b",
                "argv_a": ["cfg/p2.mustache"],
                "argv_b": ["cfg/p2.mustache"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lu2", "REGION": "eu"},
                    "fs": {"cfg/p2.mustache": "{{region}}@{{version}}\n", "render.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lu2", "REGION": "eu"},
                    "fs": {"cfg/p2.mustache": "{{region}}@{{version}}\n", "render.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/version", "query": {"region": "eu"}, "status": 200, "body": "3.0.0"},
                    {"method": "POST", "path": "/v1/render-push", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/version", "query": {"region": "eu"}, "status": 200, "body": "3.1.2"},
                    {"method": "POST", "path": "/v1/render-push", "status": 200, "body": "ok-b"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 6. golgote/neturl — RFC-3986 URL parser/normalizer + HTTP redirect override + FS write + POST
    neturl_entry = r'''package.path = "lib/?.lua;" .. package.path
local url = require("net.url")
local http = require("app.http")
local fs = require("app.fs")

local base = assert(os.getenv("API_BASE_URL"))
local token = os.getenv("API_TOKEN") or "nu"
local raw_u = fs.read_all(arg[1] or "cfg/endpoint.txt"):gsub("[\r\n]+$", "")
local u = url.parse(raw_u):normalize()

local _, extra_q, tok2, refreshed = http.get_with_refresh(base, "/v1/query-tag?host=" .. tostring(u.host), token)
extra_q = extra_q:gsub("[\r\n]+$", "")
u.query.tag = extra_q
local final_u = tostring(u)

fs.write_all("normalized_url.txt", final_u .. "\n")
local _, ack = http.post_text(base, "/v1/url-register", tok2, final_u)
fs.unlink("url.lock")
print("NETURL:" .. final_u .. ":" .. tostring(refreshed) .. ":" .. ack)
'''
    _run_repo_tasks(
        "golgote/neturl",
        {"lib/net/url.lua": "lib/net/url.lua"},
        [
            {
                "pair_id": "w19-lua-neturl-p1",
                "family": "w19-lua-neturl",
                "entry_file": "main.lua",
                "entry_src": neturl_entry,
                "id_a": "w19-lua-neturl-p1a",
                "id_b": "w19-lua-neturl-p1b",
                "argv_a": ["cfg/endpoint.txt"],
                "argv_b": ["cfg/endpoint.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "u-old"},
                    "fs": {"cfg/endpoint.txt": "https://API.Example.com:443/v1/./items/../orders?sort=asc\n", "url.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "u-old"},
                    "fs": {"cfg/endpoint.txt": "https://API.Example.com:443/v2/./orders?sort=desc\n", "url.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/query-tag", "query": {"host": "api.example.com"}, "responses": [
                        {"status": 401, "body": "exp"},
                        {"status": 200, "body": "canary"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "u-new"},
                    {"method": "POST", "path": "/v1/url-register", "status": 200, "body": "reg-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/query-tag", "query": {"host": "api.example.com"}, "responses": [
                        {"status": 401, "body": "exp"},
                        {"status": 200, "body": "canary"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "u-new"},
                    {"method": "POST", "path": "/v1/url-register", "status": 200, "body": "reg-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-lua-neturl-p2",
                "family": "w19-lua-neturl",
                "entry_file": "main.lua",
                "entry_src": neturl_entry,
                "id_a": "w19-lua-neturl-p2a",
                "id_b": "w19-lua-neturl-p2b",
                "argv_a": ["cfg/u2.txt"],
                "argv_b": ["cfg/u2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "u-ok"},
                    "fs": {"cfg/u2.txt": "http://svc.local:80/api/v1/health\n", "url.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "u-ok"},
                    "fs": {"cfg/u2.txt": "http://svc.local:80/api/v1/health\n", "url.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/query-tag", "query": {"host": "svc.local"}, "status": 200, "body": "blue"},
                    {"method": "POST", "path": "/v1/url-register", "status": 200, "body": "ok-blue"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/query-tag", "query": {"host": "svc.local"}, "status": 200, "body": "green"},
                    {"method": "POST", "path": "/v1/url-register", "status": 200, "body": "ok-green"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 7. FourierTransformer/ftcsv — parse sandbox CSV + HTTP multiplier + encode CSV + POST + unlink
    ftcsv_entry = r'''local ftcsv = require("lib.ftcsv")
local http = require("app.http")
local fs = require("app.fs")

local base = assert(os.getenv("API_BASE_URL"))
local token = os.getenv("API_TOKEN") or "fc"
local raw_csv = fs.read_all(arg[1] or "cfg/items.csv")
local rows_tbl = ftcsv.parse(raw_csv, ",", { loadFromString = true })

local _, mult_s, tries = http.get_with_retry(base, "/v1/scale", token, 2)
local mult = tonumber(mult_s) or 1
local total = 0
local out_tbl = {}
for _, r in ipairs(rows_tbl) do
  local scaled = tonumber(r.qty) * mult
  total = total + scaled
  out_tbl[#out_tbl + 1] = { sku = r.sku, scaled = tostring(scaled) }
end

local encoded = ftcsv.encode(out_tbl, ",", { fieldsToKeep = { "sku", "scaled" } })
fs.write_all("scaled.csv", encoded)
local _, ack = http.post_text(base, "/v1/csv-sum", token, "total=" .. tostring(total) .. "&tries=" .. tostring(tries))
fs.unlink("csv.lock")
print("FTCSV:" .. tostring(total) .. ":" .. tostring(mult) .. ":" .. tostring(tries) .. ":" .. ack)
'''
    _run_repo_tasks(
        "FourierTransformer/ftcsv",
        {"lib/ftcsv.lua": "ftcsv.lua"},
        [
            {
                "pair_id": "w19-lua-ftcsv-p1",
                "family": "w19-lua-ftcsv",
                "entry_file": "main.lua",
                "entry_src": ftcsv_entry,
                "id_a": "w19-lua-ftcsv-p1a",
                "id_b": "w19-lua-ftcsv-p1b",
                "argv_a": ["cfg/items.csv"],
                "argv_b": ["cfg/items.csv"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "f1"},
                    "fs": {"cfg/items.csv": "sku,qty\n\"nut,m4\",6\nbolt,4\n", "csv.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "f1"},
                    "fs": {"cfg/items.csv": "sku,qty\n\"nut,m4\",6\nbolt,14\n", "csv.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/scale", "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "3"},
                    ]},
                    {"method": "POST", "path": "/v1/csv-sum", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/scale", "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "3"},
                    ]},
                    {"method": "POST", "path": "/v1/csv-sum", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-lua-ftcsv-p2",
                "family": "w19-lua-ftcsv",
                "entry_file": "main.lua",
                "entry_src": ftcsv_entry,
                "id_a": "w19-lua-ftcsv-p2a",
                "id_b": "w19-lua-ftcsv-p2b",
                "argv_a": ["cfg/i2.csv"],
                "argv_b": ["cfg/i2.csv"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "f2"},
                    "fs": {"cfg/i2.csv": "sku,qty\nclip,5\npin,7\n", "csv.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "f2"},
                    "fs": {"cfg/i2.csv": "sku,qty\nclip,5\npin,7\n", "csv.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/scale", "status": 200, "body": "2"},
                    {"method": "POST", "path": "/v1/csv-sum", "status": 200, "body": "s2"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/scale", "status": 200, "body": "5"},
                    {"method": "POST", "path": "/v1/csv-sum", "status": 200, "body": "s5"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 8. jonstoler/lua-toml — parse sandbox TOML + HTTP quota override + write report + POST
    toml_entry = r'''local toml = require("lib.toml")
local http = require("app.http")
local fs = require("app.fs")

local base = assert(os.getenv("API_BASE_URL"))
local token = os.getenv("API_TOKEN") or "tm"
local raw = fs.read_all(arg[1] or "cfg/service.toml")
local cfg = toml.parse(raw)

local svc = cfg.service.name
local base_q = cfg.service.quota
local _, bonus_s, tok2, refreshed = http.get_with_refresh(base, "/v1/quota-bonus?svc=" .. svc, token)
local bonus = tonumber(bonus_s) or 0
local eff = base_q + bonus
local mode = cfg.service.strict and "strict" or "relaxed"

local out = string.format("svc=%s mode=%s quota=%d refreshed=%d\n", svc, mode, eff, refreshed)
fs.write_all("quota.txt", out)
local _, ack = http.post_text(base, "/v1/quota-sync", tok2, out:gsub("\n$", ""))
fs.unlink("toml.lock")
print("TOML:" .. svc .. ":" .. mode .. ":" .. tostring(eff) .. ":" .. ack)
'''
    _run_repo_tasks(
        "jonstoler/lua-toml",
        {"lib/toml.lua": "toml.lua"},
        [
            {
                "pair_id": "w19-lua-toml-p1",
                "family": "w19-lua-toml",
                "entry_file": "main.lua",
                "entry_src": toml_entry,
                "id_a": "w19-lua-toml-p1a",
                "id_b": "w19-lua-toml-p1b",
                "argv_a": ["cfg/service.toml"],
                "argv_b": ["cfg/service.toml"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t-old"},
                    "fs": {"cfg/service.toml": "[service]\nname = \"search\"\nquota = 100\nstrict = true\n", "toml.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t-old"},
                    "fs": {"cfg/service.toml": "[service]\nname = \"search\"\nquota = 100\nstrict = false\n", "toml.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/quota-bonus", "query": {"svc": "search"}, "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "40"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "t-new"},
                    {"method": "POST", "path": "/v1/quota-sync", "status": 200, "body": "synced"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/quota-bonus", "query": {"svc": "search"}, "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "40"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "t-new"},
                    {"method": "POST", "path": "/v1/quota-sync", "status": 200, "body": "synced"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-lua-toml-p2",
                "family": "w19-lua-toml",
                "entry_file": "main.lua",
                "entry_src": toml_entry,
                "id_a": "w19-lua-toml-p2a",
                "id_b": "w19-lua-toml-p2b",
                "argv_a": ["cfg/s2.toml"],
                "argv_b": ["cfg/s2.toml"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t-ok"},
                    "fs": {"cfg/s2.toml": "[service]\nname = \"ingest\"\nquota = 50\nstrict = true\n", "toml.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t-ok"},
                    "fs": {"cfg/s2.toml": "[service]\nname = \"ingest\"\nquota = 50\nstrict = true\n", "toml.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/quota-bonus", "query": {"svc": "ingest"}, "status": 200, "body": "25"},
                    {"method": "POST", "path": "/v1/quota-sync", "status": 200, "body": "ok-75"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/quota-bonus", "query": {"svc": "ingest"}, "status": 200, "body": "100"},
                    {"method": "POST", "path": "/v1/quota-sync", "status": 200, "body": "ok-150"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    return rows, errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "lua.jsonl")
    args = ap.parse_args()
    rows, errors = build_all()
    write_shard(rows, args.out)
    print(f"[wave19/lua] DONE rows={len(rows)} errors={len(errors)} -> {args.out}", file=sys.stderr, flush=True)
    if errors:
        for e in errors:
            print(f"  ERR: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
