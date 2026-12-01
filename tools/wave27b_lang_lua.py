#!/usr/bin/env python3
"""Wave 27B — Hard Real-OSS Lua 5.4 Crypto, Binary, Parser & FSM Builder (`strace -f` + `_RecordingHttpProxy`).

6 brand-new disjoint real OSS Lua 5.4 repos x 4 tasks (2 divergent causal pairs each) = 24 verified tasks
(12 divergent pairs, 4 live `context.handover` trajectories):
  1. philanc/plc                    (multi-file `require`: SHA-256, BLAKE2b, ChaCha20, Base58, CRC32!)
  2. bakpakin/binser                (pure-Lua binary varint & tagged table serializer/deserializer)
  3. mpeterv/argparse               (full CLI option/flag/subcommand parser)
  4. kyleconroy/lua-state-machine   (finite state machine driving guarded workflow transitions)
  5. Tieske/date                    (RFC3339/ISO8601 date/time parser & SLA duration calculator)
  6. leafo/etlua                    (embedded Lua template compiler & renderer)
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

from wave19_lang_lua import LUA_FS_HELPER, LUA_HTTP_HELPER  # noqa: E402
from wave27b_oss_lib import (  # noqa: E402
    DEFAULT_SHARDS_DIR,
    WAVE27B_NAME,
    export_real_io_pair,
    open_oss_repo,
    read_oss_files,
    write_shard,
)

TRACK = "wave27b-lua-real-io"


def _mk_lua_task(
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
        "language": "lua",
        "executionKind": "cli",
        "worldMode": "stateful",
        "realIo": True,
        "batchCommutativeReads": True,
        "files": files,
        "entryFile": "main.lua",
        "argv": argv,
        "stdin": "",
        "initialWorld": initial_world,
    }
    if http_fixtures:
        task["httpFixtures"] = http_fixtures
    return task


ENTRY_PLC = r'''package.path = "./?.lua;./vendor/?.lua;" .. package.path
local sha2 = require("plc.sha2")
local blake2b = require("plc.blake2b")
local chacha = require("plc.chacha20")
local base58 = require("plc.base58")
local checksum = require("plc.checksum")
local http = require("http_helper")
local fs = require("fs_helper")

local function tohex(s)
  return (s:gsub(".", function(c) return string.format("%02x", string.byte(c)) end))
end

local base = os.getenv("API_BASE_URL") or "http://api.local"
local payload = fs.read_all("data/secret.txt")
local code, key_raw, tries = http.get_with_retry(base, "/v1/crypto-key", "", 3)
local key = (key_raw or "default-key-00000000000000000000"):gsub("%s+$", "")
if #key < 32 then key = key .. string.rep("0", 32 - #key) end
key = key:sub(1, 32)
local nonce = "nonce-27b-01"

local s256 = tohex(sha2.sha256(payload)):sub(1, 16)
local b2 = tohex(blake2b.hash(payload, 16, key:sub(1, 16))):sub(1, 16)
local ct = chacha.encrypt(key, 1, nonce, payload)
local b58_ct = base58.encode(ct)
local crc = string.format("%08x", checksum.crc32(ct))

local out = string.format("sha256=%s\nblake2b=%s\ncrc32=%s\nb58=%s\n", s256, b2, crc, b58_ct)
fs.write_all("crypto_bundle.txt", out)
local _, ack = http.post_text(base, "/v1/crypto-ack", "", crc .. ":" .. s256)
fs.unlink("plc.lock")
print(string.format("LUA_PLC:%s:%s:%s:%d:%s", s256, b2, crc, tries, ack:gsub("%s+$", "")))
'''

ENTRY_BINSER = r'''package.path = "./?.lua;./vendor/?.lua;" .. package.path
local binser = require("binser")
local http = require("http_helper")
local fs = require("fs_helper")

local base = os.getenv("API_BASE_URL") or "http://api.local"
local raw = fs.read_all("cfg/record.txt")
local rec = { tags = {} }
for line in raw:gmatch("[^\r\n]+") do
  local k, v = line:match("^([^=]+)=(.*)$")
  if k == "tag" then
    table.insert(rec.tags, v)
  elseif k then
    rec[k] = tonumber(v) or v
  end
end

local _, delta_raw, tries = http.get_with_retry(base, "/v1/score-delta", "", 2)
local delta = tonumber((delta_raw or ""):match("-?%d+")) or 0
rec.score = (rec.score or 0) + delta

local blob = binser.serialize(rec)
local decoded = binser.deserialize(blob)[1]
local ok = (decoded.name == rec.name and decoded.score == rec.score and #decoded.tags == #rec.tags) and 1 or 0

local out = string.format("name=%s\nscore=%d\ntags=%d\nbytes=%d\nok=%d\n", decoded.name or "", decoded.score, #decoded.tags, #blob, ok)
fs.write_all("binser_audit.txt", out)
local _, ack = http.post_text(base, "/v1/binser-ack", "", string.format("%d:%d", decoded.score, #blob))
fs.unlink("binser.lock")
print(string.format("LUA_BINSER:%s:%d:%d:%d:%s", decoded.name or "", decoded.score, #blob, ok, ack:gsub("%s+$", "")))
'''

ENTRY_ARGPARSE = r'''package.path = "./?.lua;./vendor/?.lua;" .. package.path
local argparse = require("argparse")
local http = require("http_helper")
local fs = require("fs_helper")

local base = os.getenv("API_BASE_URL") or "http://api.local"
local raw_line = fs.read_all("cfg/cli.txt"):gsub("%s+$", "")
local argv = {}
for tok in raw_line:gmatch("%S+") do table.insert(argv, tok) end

local parser = argparse("jobctl", "Job runner")
parser:option("-e --env", "Target env", "dev")
parser:option("-w --workers", "Worker count", "2"):convert(tonumber)
parser:flag("-d --dry-run", "Dry run")
parser:argument("targets", "Job targets"):args("+")

local parsed = parser:parse(argv)
local _, cap_raw, tries = http.get_with_retry(base, "/v1/worker-cap", "", 2)
local cap = tonumber((cap_raw or ""):match("%d+")) or 16
local eff = math.min(parsed.workers, cap)

local out = string.format("env=%s\nworkers=%d\ndry=%d\ntargets=%s\n",
  parsed.env, eff, parsed.dry_run and 1 or 0, table.concat(parsed.targets, ","))
fs.write_all("job_plan.txt", out)
local _, ack = http.post_text(base, "/v1/job-ack", "", parsed.env .. ":" .. eff)
fs.unlink("argp.lock")
print(string.format("LUA_ARGP:%s:%d:%d:%d:%s", parsed.env, eff, parsed.dry_run and 1 or 0, #parsed.targets, ack:gsub("%s+$", "")))
'''

ENTRY_FSM = r'''package.path = "./?.lua;./vendor/?.lua;" .. package.path
local machine = require("statemachine")
local http = require("http_helper")
local fs = require("fs_helper")

local base = os.getenv("API_BASE_URL") or "http://api.local"
local local_ev = fs.read_all("cfg/events.txt")
local _, remote_ev, tries = http.get_with_retry(base, "/v1/fsm-events", "", 3)

local history = {}
local fsm = machine.create({
  initial = "draft",
  events = {
    { name = "submit",   from = "draft",    to = "review" },
    { name = "approve",  from = "review",   to = "staged" },
    { name = "reject",   from = "review",   to = "draft" },
    { name = "deploy",   from = "staged",   to = "live" },
    { name = "rollback", from = "live",     to = "staged" },
  },
  callbacks = {
    onenterstate = function(self, event, from, to)
      if event ~= "startup" then
        table.insert(history, event .. ":" .. from .. "->" .. to)
      end
    end,
  },
})

local applied = 0
local skipped = 0
local all_lines = local_ev .. "\n" .. (remote_ev or "")
for ev in all_lines:gmatch("%S+") do
  if fsm:can(ev) then
    fsm[ev](fsm)
    applied = applied + 1
  else
    skipped = skipped + 1
  end
end

local out = "state=" .. fsm.current .. "\napplied=" .. applied .. "\nskipped=" .. skipped .. "\ntrace=" .. table.concat(history, ",") .. "\n"
fs.write_all("fsm_trace.txt", out)
local _, ack = http.post_text(base, "/v1/fsm-ack", "", fsm.current .. ":" .. applied)
fs.unlink("fsm.lock")
print(string.format("LUA_FSM:%s:%d:%d:%d:%s", fsm.current, applied, skipped, tries, ack:gsub("%s+$", "")))
'''

ENTRY_DATE = r'''package.path = "./?.lua;./vendor/?.lua;" .. package.path
local date = require("date")
local http = require("http_helper")
local fs = require("fs_helper")

local base = os.getenv("API_BASE_URL") or "http://api.local"
local start_s = fs.read_all("cfg/start.txt"):gsub("%s+$", "")
local _, end_s, tries = http.get_with_retry(base, "/v1/window-end", "", 2)
end_s = (end_s or ""):gsub("%s+$", "")

local d1 = date(start_s)
local d2 = date(end_s)
local span = date.diff(d2, d1)
local hours = math.floor(span:spanhours() + 0.5)
local sla_limit = tonumber(os.getenv("SLA_HOURS") or "48") or 48
local breach = hours > sla_limit and 1 or 0
local next_due = d1:copy():addhours(sla_limit):fmt("%Y-%m-%dT%H:%M:%SZ")

local out = string.format("hours=%d\nsla=%d\nbreach=%d\ndue=%s\n", hours, sla_limit, breach, next_due)
fs.write_all("sla_audit.txt", out)
local _, ack = http.post_text(base, "/v1/sla-ack", "", string.format("h=%d&breach=%d", hours, breach))
fs.unlink("date.lock")
print(string.format("LUA_DATE:%d:%d:%s:%s", hours, breach, next_due, ack:gsub("%s+$", "")))
'''

ENTRY_ETLUA = r'''package.path = "./?.lua;./vendor/?.lua;" .. package.path
local etlua = require("etlua")
local http = require("http_helper")
local fs = require("fs_helper")

local base = os.getenv("API_BASE_URL") or "http://api.local"
local tmpl = fs.read_all("cfg/report.etlua")
local _, remote_raw, tries = http.get_with_retry(base, "/v1/report-vars", "", 2)

local ctx = { env = os.getenv("APP_ENV") or "prod", items = {} }
for line in (remote_raw or ""):gmatch("[^\r\n]+") do
  local k, v = line:match("^([^=]+)=(.*)$")
  if k == "item" then
    table.insert(ctx.items, v)
  elseif k then
    ctx[k] = v
  end
end

local rendered = assert(etlua.render(tmpl, ctx))
fs.write_all("report.txt", rendered)
local _, ack = http.post_text(base, "/v1/report-ack", "", string.format("len=%d&n=%d", #rendered, #ctx.items))
fs.unlink("etlua.lock")
print(string.format("LUA_ETLUA:%s:%d:%d:%s", ctx.env, #ctx.items, #rendered, ack:gsub("%s+$", "")))
'''


REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo": "philanc/plc",
        "file_map": {
            "vendor/plc/sha2.lua": "plc/sha2.lua",
            "vendor/plc/blake2b.lua": "plc/blake2b.lua",
            "vendor/plc/chacha20.lua": "plc/chacha20.lua",
            "vendor/plc/base58.lua": "plc/base58.lua",
            "vendor/plc/checksum.lua": "plc/checksum.lua",
        },
        "entry_src": ENTRY_PLC,
        "pairs": [
            {
                "pair_id": "w27b-lua-plc-p1",
                "family": "w27b-lua-plc",
                "id_a": "w27b-lua-plc-01a",
                "id_b": "w27b-lua-plc-01b",
                "handover_a": True,
                "handover_b": True,
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/secret.txt": "vault-token-alpha", "plc.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/secret.txt": "vault-token-beta!", "plc.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/crypto-key", "responses": [{"status": 503, "body": "busy"}, {"status": 200, "body": "k-alpha-0123456789abcdef01234567"}]},
                    {"method": "POST", "path": "/v1/crypto-ack", "status": 200, "body": "plc-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/crypto-key", "status": 200, "body": "k-alpha-0123456789abcdef01234567"},
                    {"method": "POST", "path": "/v1/crypto-ack", "status": 200, "body": "plc-b"},
                ],
            },
            {
                "pair_id": "w27b-lua-plc-p2",
                "family": "w27b-lua-plc",
                "id_a": "w27b-lua-plc-02a",
                "id_b": "w27b-lua-plc-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/secret.txt": "same-payload", "plc.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/secret.txt": "same-payload", "plc.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/crypto-key", "status": 200, "body": "key-one-000000000000000000000001"},
                    {"method": "POST", "path": "/v1/crypto-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/crypto-key", "status": 200, "body": "key-two-000000000000000000000002"},
                    {"method": "POST", "path": "/v1/crypto-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "bakpakin/binser",
        "file_map": {"vendor/binser.lua": "binser.lua"},
        "entry_src": ENTRY_BINSER,
        "pairs": [
            {
                "pair_id": "w27b-lua-binser-p1",
                "family": "w27b-lua-binser",
                "id_a": "w27b-lua-binser-01a",
                "id_b": "w27b-lua-binser-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/record.txt": "name=nodeA\nscore=40\ntag=fast\ntag=ssd\n", "binser.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/record.txt": "name=nodeB\nscore=55\ntag=gpu\n", "binser.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/score-delta", "status": 200, "body": "12"},
                    {"method": "POST", "path": "/v1/binser-ack", "status": 200, "body": "bs-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/score-delta", "status": 200, "body": "-5"},
                    {"method": "POST", "path": "/v1/binser-ack", "status": 200, "body": "bs-b"},
                ],
            },
            {
                "pair_id": "w27b-lua-binser-p2",
                "family": "w27b-lua-binser",
                "id_a": "w27b-lua-binser-02a",
                "id_b": "w27b-lua-binser-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/record.txt": "name=job1\nscore=10\ntag=a\n", "binser.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/record.txt": "name=job1\nscore=10\ntag=a\ntag=b\ntag=c\n", "binser.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/score-delta", "status": 200, "body": "0"},
                    {"method": "POST", "path": "/v1/binser-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/score-delta", "status": 200, "body": "25"},
                    {"method": "POST", "path": "/v1/binser-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "mpeterv/argparse",
        "file_map": {"vendor/argparse.lua": "src/argparse.lua"},
        "entry_src": ENTRY_ARGPARSE,
        "pairs": [
            {
                "pair_id": "w27b-lua-argparse-p1",
                "family": "w27b-lua-argparse",
                "id_a": "w27b-lua-argparse-01a",
                "id_b": "w27b-lua-argparse-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/cli.txt": "-e prod -w 12 -d etl sync", "argp.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/cli.txt": "-e stage -w 4 etl", "argp.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/worker-cap", "status": 200, "body": "8"},
                    {"method": "POST", "path": "/v1/job-ack", "status": 200, "body": "ap-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/worker-cap", "status": 200, "body": "8"},
                    {"method": "POST", "path": "/v1/job-ack", "status": 200, "body": "ap-b"},
                ],
            },
            {
                "pair_id": "w27b-lua-argparse-p2",
                "family": "w27b-lua-argparse",
                "id_a": "w27b-lua-argparse-02a",
                "id_b": "w27b-lua-argparse-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/cli.txt": "--workers 6 a b c", "argp.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/cli.txt": "--env canary --dry-run --workers 6 a", "argp.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/worker-cap", "status": 200, "body": "4"},
                    {"method": "POST", "path": "/v1/job-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/worker-cap", "status": 200, "body": "10"},
                    {"method": "POST", "path": "/v1/job-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "kyleconroy/lua-state-machine",
        "file_map": {"vendor/statemachine.lua": "statemachine.lua"},
        "entry_src": ENTRY_FSM,
        "pairs": [
            {
                "pair_id": "w27b-lua-fsm-p1",
                "family": "w27b-lua-fsm",
                "id_a": "w27b-lua-fsm-01a",
                "id_b": "w27b-lua-fsm-01b",
                "handover_a": True,
                "handover_b": True,
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/events.txt": "submit\napprove\n", "fsm.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/events.txt": "submit\nreject\nsubmit\n", "fsm.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/fsm-events", "responses": [{"status": 503, "body": "retry"}, {"status": 200, "body": "deploy\nrollback\n"}]},
                    {"method": "POST", "path": "/v1/fsm-ack", "status": 200, "body": "fsm-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/fsm-events", "status": 200, "body": "approve\ndeploy\n"},
                    {"method": "POST", "path": "/v1/fsm-ack", "status": 200, "body": "fsm-b"},
                ],
            },
            {
                "pair_id": "w27b-lua-fsm-p2",
                "family": "w27b-lua-fsm",
                "id_a": "w27b-lua-fsm-02a",
                "id_b": "w27b-lua-fsm-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/events.txt": "deploy\nsubmit\n", "fsm.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/events.txt": "submit\napprove\ndeploy\n", "fsm.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/fsm-events", "status": 200, "body": "approve\n"},
                    {"method": "POST", "path": "/v1/fsm-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/fsm-events", "status": 200, "body": "deploy\n"},
                    {"method": "POST", "path": "/v1/fsm-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "Tieske/date",
        "file_map": {"vendor/date.lua": "src/date.lua"},
        "entry_src": ENTRY_DATE,
        "pairs": [
            {
                "pair_id": "w27b-lua-date-p1",
                "family": "w27b-lua-date",
                "id_a": "w27b-lua-date-01a",
                "id_b": "w27b-lua-date-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local", "SLA_HOURS": "48"}, "fs": {"cfg/start.txt": "2026-06-01T10:00:00Z", "date.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local", "SLA_HOURS": "24"}, "fs": {"cfg/start.txt": "2026-06-01T10:00:00Z", "date.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/window-end", "status": 200, "body": "2026-06-02T22:00:00Z"},
                    {"method": "POST", "path": "/v1/sla-ack", "status": 200, "body": "dt-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/window-end", "status": 200, "body": "2026-06-02T22:00:00Z"},
                    {"method": "POST", "path": "/v1/sla-ack", "status": 200, "body": "dt-b"},
                ],
            },
            {
                "pair_id": "w27b-lua-date-p2",
                "family": "w27b-lua-date",
                "id_a": "w27b-lua-date-02a",
                "id_b": "w27b-lua-date-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local", "SLA_HOURS": "72"}, "fs": {"cfg/start.txt": "2026-07-10T00:00:00Z", "date.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local", "SLA_HOURS": "72"}, "fs": {"cfg/start.txt": "2026-07-10T00:00:00Z", "date.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/window-end", "status": 200, "body": "2026-07-12T12:00:00Z"},
                    {"method": "POST", "path": "/v1/sla-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/window-end", "status": 200, "body": "2026-07-14T06:00:00Z"},
                    {"method": "POST", "path": "/v1/sla-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "leafo/etlua",
        "file_map": {"vendor/etlua.lua": "etlua.lua"},
        "entry_src": ENTRY_ETLUA,
        "pairs": [
            {
                "pair_id": "w27b-lua-etlua-p1",
                "family": "w27b-lua-etlua",
                "id_a": "w27b-lua-etlua-01a",
                "id_b": "w27b-lua-etlua-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local", "APP_ENV": "prod"}, "fs": {"cfg/report.etlua": "[<%= env %>] <%= title %>: <% for i, v in ipairs(items) do %><%= i %>=<%= v %>;<% end %>", "etlua.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local", "APP_ENV": "stage"}, "fs": {"cfg/report.etlua": "[<%= env %>] <%= title %>: <% for i, v in ipairs(items) do %><%= i %>=<%= v %>;<% end %>", "etlua.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/report-vars", "status": 200, "body": "title=deploy\nitem=api\nitem=web\n"},
                    {"method": "POST", "path": "/v1/report-ack", "status": 200, "body": "et-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/report-vars", "status": 200, "body": "title=canary\nitem=api\nitem=web\nitem=db\n"},
                    {"method": "POST", "path": "/v1/report-ack", "status": 200, "body": "et-b"},
                ],
            },
            {
                "pair_id": "w27b-lua-etlua-p2",
                "family": "w27b-lua-etlua",
                "id_a": "w27b-lua-etlua-02a",
                "id_b": "w27b-lua-etlua-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local", "APP_ENV": "dev"}, "fs": {"cfg/report.etlua": "SVC:<%= title %>(<%= #items %>)", "etlua.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local", "APP_ENV": "qa"}, "fs": {"cfg/report.etlua": "SVC:<%= title %>(<%= #items %>)", "etlua.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/report-vars", "status": 200, "body": "title=auth\nitem=x\n"},
                    {"method": "POST", "path": "/v1/report-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/report-vars", "status": 200, "body": "title=auth\nitem=x\nitem=y\n"},
                    {"method": "POST", "path": "/v1/report-ack", "status": 200, "body": "ok2"},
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
            with open_oss_repo(repo, lang="lua") as (rdir, oss_meta):
                oss_texts = read_oss_files(rdir, spec["file_map"])
                oss_files = sorted(spec["file_map"].values())
                files = {
                    **oss_texts,
                    "http_helper.lua": LUA_HTTP_HELPER,
                    "fs_helper.lua": LUA_FS_HELPER,
                    "main.lua": spec["entry_src"],
                }
                for p in spec["pairs"]:
                    ta = _mk_lua_task(
                        tid=p["id_a"],
                        family=p["family"],
                        files=files,
                        argv=p.get("argv_a", []),
                        initial_world=p["world_a"],
                        http_fixtures=p.get("http_a"),
                    )
                    tb = _mk_lua_task(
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
                        print(f"[wave27b/lua] OK {p['pair_id']} ({repo})", file=sys.stderr, flush=True)
                    except Exception as exc:
                        errors.append({"repo": repo, "pair_id": p["pair_id"], "error": str(exc)[:400]})
                        print(f"[wave27b/lua] FAIL {p['pair_id']}: {exc}", file=sys.stderr, flush=True)
        except Exception as exc:
            errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:400]})
            print(f"[wave27b/lua] REPO FAIL {repo}: {exc}", file=sys.stderr, flush=True)
    return rows, errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "lua.jsonl")
    args = ap.parse_args()
    rows, errors = build_all()
    write_shard(rows, args.out)
    print(f"[wave27b/lua] DONE rows={len(rows)} errors={len(errors)} -> {args.out}", file=sys.stderr, flush=True)
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
