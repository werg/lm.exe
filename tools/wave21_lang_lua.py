#!/usr/bin/env python3
"""Wave 21 — Compact Real-OSS Lua 5.4 Targeted Bottleneck Builder (`strace -f` + `_RecordingHttpProxy`).

6 brand-new disjoint pure-Lua GitHub OSS repos x 4 tasks = 24 compact tasks (no >20K crypto loops!):
  1. Phrogz/SLAXML                 (SAX/DOM streaming XML parser)       [4 tasks, 2 pairs, handover on pair 1]
  2. Cluain/Lua-Simple-XML-Parser  (Simple XML parser + entity codec)   [4 tasks, 2 pairs]
  3. jonathanpoelen/lua-xmlparser  (Compact Lua XML tree parser)        [4 tasks, 2 pairs]
  4. zepinglee/lua-tinyyaml        (Pure-Lua YAML 1.2 subset parser)    [4 tasks, 2 pairs, handover on pair 1]
  5. gilzoide/molde                (Zero-dep Lua template engine)       [4 tasks, 2 pairs]
  6. msva/lua-htmlparser           (Pure-Lua HTML DOM parser)           [4 tasks, 2 pairs]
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
from wave21_oss_lib import (  # noqa: E402
    DEFAULT_SHARDS_DIR,
    WAVE21_NAME,
    clone_oss_repo,
    export_real_io_pair,
    read_oss_files,
    write_shard,
)

TRACK = "lua-messy-io"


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


ENTRY_SLAXML = r'''package.path = "./?.lua;./vendor/?.lua;" .. package.path
local SLAXML = require("slaxml")
local http = require("http_helper")
local fs = require("fs_helper")

local base = os.getenv("API_BASE_URL") or "http://api.local"
local xml_local = fs.read_all("cfg/feed.xml")
local tags = {}
local texts = {}
local parser = SLAXML:parser{
  startElement = function(name) table.insert(tags, name) end,
  text = function(t)
    local tr = t:match("^%s*(.-)%s*$")
    if #tr > 0 then table.insert(texts, tr) end
  end,
}
parser:parse(xml_local, {stripWhitespace = true})

local code, remote_xml, tries = http.get_with_retry(base, "/v1/xml-patch", "", 3)
if code == 200 then
  parser:parse(remote_xml, {stripWhitespace = true})
end

local summary = "tags=" .. table.concat(tags, ",") .. "\ntexts=" .. table.concat(texts, "|") .. "\n"
fs.write_all("xml_summary.txt", summary)
local pcode, ack = http.post_text(base, "/v1/xml-ack", "", "tags=" .. #tags .. "&texts=" .. #texts)
fs.unlink("slax.lock")
print(string.format("LUA_SLAX:%d:%d:%d:%s", #tags, #texts, tries, ack:gsub("%s+$", "")))
'''

ENTRY_SIMPLEXML = r'''package.path = "./?.lua;./vendor/?.lua;" .. package.path
local xml2lua = require("xml2lua")
local handler = require("xmlhandler.tree")
local http = require("http_helper")
local fs = require("fs_helper")

local base = os.getenv("API_BASE_URL") or "http://api.local"
local raw = fs.read_all("cfg/item.xml")
local h = handler:new()
local parser = xml2lua.parser(h)
parser:parse(raw)
local title = tostring(h.root.item.title)
local count = tonumber(h.root.item.count) or 0

local code, bonus_raw, tries = http.get_with_retry(base, "/v1/item-bonus", "", 2)
local bonus = tonumber((bonus_raw or ""):match("%d+")) or 0
local total = count + bonus

local out = "title=" .. title .. "\ntotal=" .. total .. "\n"
fs.write_all("item_out.txt", out)
local _, ack = http.post_text(base, "/v1/item-ack", "", "total=" .. total)
fs.unlink("sxml.lock")
print(string.format("LUA_SXML:%s:%d:%s", title, total, ack:gsub("%s+$", "")))
'''

ENTRY_XMLPARSER = r'''package.path = "./?.lua;./vendor/?.lua;" .. package.path
local xmlparser = require("xmlparser")
local http = require("http_helper")
local fs = require("fs_helper")

local base = os.getenv("API_BASE_URL") or "http://api.local"
local raw = fs.read_all("cfg/nodes.xml")
local doc = xmlparser.parse(raw)
local root = doc.children[1]
local names = {}
for _, ch in ipairs(root.children or {}) do
  table.insert(names, ch.tag .. "=" .. (ch.text or ""))
end

local _, env_tag, tries = http.get_with_retry(base, "/v1/node-env", "", 2)
env_tag = (env_tag or ""):gsub("%s+$", "")
local out = "root=" .. root.tag .. "\nenv=" .. env_tag .. "\n" .. table.concat(names, "\n") .. "\n"
fs.write_all("nodes_out.txt", out)
local _, ack = http.post_text(base, "/v1/nodes-ack", "", "n=" .. #names .. "&env=" .. env_tag)
fs.unlink("xmlp.lock")
print(string.format("LUA_XMLP:%s:%d:%s:%s", root.tag, #names, env_tag, ack:gsub("%s+$", "")))
'''

ENTRY_TINYYAML = r'''package.path = "./?.lua;./vendor/?.lua;" .. package.path
local yaml = require("tinyyaml")
local http = require("http_helper")
local fs = require("fs_helper")

local base = os.getenv("API_BASE_URL") or "http://api.local"
local local_raw = fs.read_all("cfg/service.yaml")
local cfg = yaml.parse(local_raw)

local code, remote_raw, tries = http.get_with_retry(base, "/v1/yaml-override", "", 3)
local ov = (code == 200) and yaml.parse(remote_raw) or {}
local port = ov.port or cfg.port
local replicas = (cfg.replicas or 1) + (ov.extra_replicas or 0)
local name = cfg.name or "app"

local out = string.format("name=%s\nport=%d\nreplicas=%d\n", name, port, replicas)
fs.write_all("service_resolved.txt", out)
local _, ack = http.post_text(base, "/v1/yaml-ack", "", "name=" .. name .. "&replicas=" .. replicas)
fs.unlink("yaml.lock")
print(string.format("LUA_YAML:%s:%d:%d:%d:%s", name, port, replicas, tries, ack:gsub("%s+$", "")))
'''

ENTRY_MOLDE = r'''package.path = "./?.lua;./vendor/?.lua;" .. package.path
local molde = require("molde")
local http = require("http_helper")
local fs = require("fs_helper")

local base = os.getenv("API_BASE_URL") or "http://api.local"
local tmpl_src = fs.read_all("cfg/alert.tmpl")
local render = assert(molde.load(tmpl_src))

local _, severity, tries = http.get_with_retry(base, "/v1/alert-sev", "", 2)
severity = (severity or ""):gsub("%s+$", "")
local rendered = render({ svc = arg[1] or "api", sev = severity, count = tonumber(arg[2]) or 1 })
fs.write_all("alert_rendered.txt", rendered)
local _, ack = http.post_text(base, "/v1/alert-ack", "", "len=" .. #rendered .. "&sev=" .. severity)
fs.unlink("molde.lock")
print(string.format("LUA_MOLDE:%s:%d:%s", severity, #rendered, ack:gsub("%s+$", "")))
'''

ENTRY_HTMLPARSER = r'''package.path = "./?.lua;./vendor/?.lua;./vendor/htmlparser/?.lua;" .. package.path
local htmlparser = require("htmlparser")
local http = require("http_helper")
local fs = require("fs_helper")

local base = os.getenv("API_BASE_URL") or "http://api.local"
local html = fs.read_all("cfg/snippet.html")
local root = htmlparser.parse(html)
local items = root:select("li")
local vals = {}
for _, el in ipairs(items) do
  table.insert(vals, el:getcontent())
end

local _, badge, tries = http.get_with_retry(base, "/v1/html-badge", "", 2)
badge = (badge or ""):gsub("%s+$", "")
local out = "badge=" .. badge .. "\nitems=" .. table.concat(vals, ",") .. "\n"
fs.write_all("html_items.txt", out)
local _, ack = http.post_text(base, "/v1/html-ack", "", "count=" .. #vals .. "&badge=" .. badge)
fs.unlink("html.lock")
print(string.format("LUA_HTML:%d:%s:%s", #vals, badge, ack:gsub("%s+$", "")))
'''


REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo": "Phrogz/SLAXML",
        "file_map": {"vendor/slaxml.lua": "slaxml.lua"},
        "entry_src": ENTRY_SLAXML,
        "pairs": [
            {
                "pair_id": "w21-lua-slax-p1",
                "family": "w21-lua-slaxml",
                "id_a": "w21-lua-slax-01a",
                "id_b": "w21-lua-slax-01b",
                "handover_a": True,
                "handover_b": True,
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/feed.xml": "<feed><item>one</item></feed>", "slax.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/feed.xml": "<feed><item>one</item><item>two</item></feed>", "slax.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/xml-patch", "responses": [{"status": 503, "body": "wait"}, {"status": 200, "body": "<ext>ok</ext>"}]},
                    {"method": "POST", "path": "/v1/xml-ack", "status": 200, "body": "ack-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/xml-patch", "status": 200, "body": "<ext>go</ext>"},
                    {"method": "POST", "path": "/v1/xml-ack", "status": 200, "body": "ack-b"},
                ],
            },
            {
                "pair_id": "w21-lua-slax-p2",
                "family": "w21-lua-slaxml",
                "id_a": "w21-lua-slax-02a",
                "id_b": "w21-lua-slax-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/feed.xml": "<msg>hi</msg>", "slax.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/feed.xml": "<msg>bye</msg>", "slax.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/xml-patch", "status": 200, "body": "<tag>v1</tag>"},
                    {"method": "POST", "path": "/v1/xml-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/xml-patch", "status": 200, "body": "<tag>v2</tag><note>x</note>"},
                    {"method": "POST", "path": "/v1/xml-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "manoelcampos/xml2lua",
        "file_map": {
            "vendor/xml2lua.lua": "xml2lua.lua",
            "vendor/XmlParser.lua": "XmlParser.lua",
            "vendor/xmlhandler/tree.lua": "xmlhandler/tree.lua",
        },
        "entry_src": ENTRY_SIMPLEXML,
        "pairs": [
            {
                "pair_id": "w21-lua-sxml-p1",
                "family": "w21-lua-simplexml",
                "id_a": "w21-lua-sxml-01a",
                "id_b": "w21-lua-sxml-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/item.xml": "<item><title>bolt</title><count>12</count></item>", "sxml.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/item.xml": "<item><title>nut</title><count>25</count></item>", "sxml.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/item-bonus", "status": 200, "body": "3"},
                    {"method": "POST", "path": "/v1/item-ack", "status": 200, "body": "done-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/item-bonus", "status": 200, "body": "10"},
                    {"method": "POST", "path": "/v1/item-ack", "status": 200, "body": "done-b"},
                ],
            },
            {
                "pair_id": "w21-lua-sxml-p2",
                "family": "w21-lua-simplexml",
                "id_a": "w21-lua-sxml-02a",
                "id_b": "w21-lua-sxml-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/item.xml": "<item><title>pin</title><count>4</count></item>", "sxml.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/item.xml": "<item><title>clip</title><count>8</count></item>", "sxml.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/item-bonus", "status": 200, "body": "0"},
                    {"method": "POST", "path": "/v1/item-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/item-bonus", "status": 200, "body": "7"},
                    {"method": "POST", "path": "/v1/item-ack", "status": 200, "body": "ok-b"},
                ],
            },
        ],
    },
    {
        "repo": "jonathanpoelen/lua-xmlparser",
        "file_map": {"vendor/xmlparser.lua": "xmlparser.lua"},
        "entry_src": ENTRY_XMLPARSER,
        "pairs": [
            {
                "pair_id": "w21-lua-xmlp-p1",
                "family": "w21-lua-xmlparser",
                "id_a": "w21-lua-xmlp-01a",
                "id_b": "w21-lua-xmlp-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/nodes.xml": "<cluster><a>1</a><b>2</b></cluster>", "xmlp.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/nodes.xml": "<cluster><a>1</a><b>2</b><c>3</c></cluster>", "xmlp.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/node-env", "status": 200, "body": "prod"},
                    {"method": "POST", "path": "/v1/nodes-ack", "status": 200, "body": "ack-p"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/node-env", "status": 200, "body": "stage"},
                    {"method": "POST", "path": "/v1/nodes-ack", "status": 200, "body": "ack-s"},
                ],
            },
            {
                "pair_id": "w21-lua-xmlp-p2",
                "family": "w21-lua-xmlparser",
                "id_a": "w21-lua-xmlp-02a",
                "id_b": "w21-lua-xmlp-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/nodes.xml": "<pool><w>eu</w></pool>", "xmlp.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/nodes.xml": "<pool><w>us</w><w>ap</w></pool>", "xmlp.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/node-env", "status": 200, "body": "blue"},
                    {"method": "POST", "path": "/v1/nodes-ack", "status": 200, "body": "ok-b"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/node-env", "status": 200, "body": "green"},
                    {"method": "POST", "path": "/v1/nodes-ack", "status": 200, "body": "ok-g"},
                ],
            },
        ],
    },
    {
        "repo": "zepinglee/lua-tinyyaml",
        "file_map": {"vendor/tinyyaml.lua": "tinyyaml.lua"},
        "entry_src": ENTRY_TINYYAML,
        "pairs": [
            {
                "pair_id": "w21-lua-yaml-p1",
                "family": "w21-lua-tinyyaml",
                "id_a": "w21-lua-yaml-01a",
                "id_b": "w21-lua-yaml-01b",
                "handover_a": True,
                "handover_b": True,
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/service.yaml": "name: auth\nport: 8080\nreplicas: 2\n", "yaml.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/service.yaml": "name: billing\nport: 8090\nreplicas: 3\n", "yaml.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/yaml-override", "responses": [{"status": 503, "body": "busy"}, {"status": 200, "body": "port: 8443\nextra_replicas: 1\n"}]},
                    {"method": "POST", "path": "/v1/yaml-ack", "status": 200, "body": "ack-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/yaml-override", "status": 200, "body": "extra_replicas: 2\n"},
                    {"method": "POST", "path": "/v1/yaml-ack", "status": 200, "body": "ack-b"},
                ],
            },
            {
                "pair_id": "w21-lua-yaml-p2",
                "family": "w21-lua-tinyyaml",
                "id_a": "w21-lua-yaml-02a",
                "id_b": "w21-lua-yaml-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/service.yaml": "name: web\nport: 80\nreplicas: 1\n", "yaml.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/service.yaml": "name: api\nport: 443\nreplicas: 4\n", "yaml.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/yaml-override", "status": 200, "body": "port: 8081\nextra_replicas: 0\n"},
                    {"method": "POST", "path": "/v1/yaml-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/yaml-override", "status": 200, "body": "port: 9443\nextra_replicas: 3\n"},
                    {"method": "POST", "path": "/v1/yaml-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "gilzoide/molde",
        "file_map": {"vendor/molde.lua": "molde.lua"},
        "entry_src": ENTRY_MOLDE,
        "pairs": [
            {
                "pair_id": "w21-lua-molde-p1",
                "family": "w21-lua-molde",
                "id_a": "w21-lua-molde-01a",
                "id_b": "w21-lua-molde-01b",
                "argv_a": ["auth", "3"],
                "argv_b": ["db", "9"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/alert.tmpl": "[{{sev}}] {{svc}} errors={{count}}\n", "molde.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/alert.tmpl": "[{{sev}}] {{svc}} errors={{count}}\n", "molde.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/alert-sev", "status": 200, "body": "WARN"},
                    {"method": "POST", "path": "/v1/alert-ack", "status": 200, "body": "sent-w"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/alert-sev", "status": 200, "body": "CRIT"},
                    {"method": "POST", "path": "/v1/alert-ack", "status": 200, "body": "sent-c"},
                ],
            },
            {
                "pair_id": "w21-lua-molde-p2",
                "family": "w21-lua-molde",
                "id_a": "w21-lua-molde-02a",
                "id_b": "w21-lua-molde-02b",
                "argv_a": ["edge", "1"],
                "argv_b": ["core", "5"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/alert.tmpl": "svc={{svc}} sev={{sev}} n={{count}}\n", "molde.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/alert.tmpl": "svc={{svc}} sev={{sev}} n={{count}}\n", "molde.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/alert-sev", "status": 200, "body": "INFO"},
                    {"method": "POST", "path": "/v1/alert-ack", "status": 200, "body": "ok-i"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/alert-sev", "status": 200, "body": "ERR"},
                    {"method": "POST", "path": "/v1/alert-ack", "status": 200, "body": "ok-e"},
                ],
            },
        ],
    },
    {
        "repo": "msva/lua-htmlparser",
        "file_map": {
            "vendor/htmlparser.lua": "src/htmlparser.lua",
            "vendor/htmlparser/ElementNode.lua": "src/htmlparser/ElementNode.lua",
            "vendor/htmlparser/voidelements.lua": "src/htmlparser/voidelements.lua",
        },
        "entry_src": ENTRY_HTMLPARSER,
        "pairs": [
            {
                "pair_id": "w21-lua-html-p1",
                "family": "w21-lua-htmlparser",
                "id_a": "w21-lua-html-01a",
                "id_b": "w21-lua-html-01b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/snippet.html": "<ul><li>alpha</li><li>beta</li></ul>", "html.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/snippet.html": "<ul><li>alpha</li><li>beta</li><li>gamma</li></ul>", "html.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/html-badge", "status": 200, "body": "ok"},
                    {"method": "POST", "path": "/v1/html-ack", "status": 200, "body": "ack-1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/html-badge", "status": 200, "body": "hot"},
                    {"method": "POST", "path": "/v1/html-ack", "status": 200, "body": "ack-2"},
                ],
            },
            {
                "pair_id": "w21-lua-html-p2",
                "family": "w21-lua-htmlparser",
                "id_a": "w21-lua-html-02a",
                "id_b": "w21-lua-html-02b",
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/snippet.html": "<div><ul><li>x1</li></ul></div>", "html.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/snippet.html": "<div><ul><li>x1</li><li>x2</li></ul></div>", "html.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/html-badge", "status": 200, "body": "v1"},
                    {"method": "POST", "path": "/v1/html-ack", "status": 200, "body": "done-1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/html-badge", "status": 200, "body": "v2"},
                    {"method": "POST", "path": "/v1/html-ack", "status": 200, "body": "done-2"},
                ],
            },
        ],
    },
]


def build_lua_shard(out_path: Path) -> dict[str, Any]:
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
                    "http_helper.lua": LUA_HTTP_HELPER,
                    "fs_helper.lua": LUA_FS_HELPER,
                    "main.lua": rspec["entry_src"],
                }
                for p in rspec["pairs"]:
                    ta = _mk_lua_task(
                        tid=p["id_a"],
                        family=p["family"],
                        files=base_files,
                        argv=p.get("argv_a", []),
                        initial_world=p["world_a"],
                        http_fixtures=p.get("http_a"),
                    )
                    tb = _mk_lua_task(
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
                        print(f"[w21/lua] OK {p['pair_id']} ({repo})", file=sys.stderr, flush=True)
                    except Exception as exc:
                        errors.append({"repo": repo, "pair_id": p["pair_id"], "error": str(exc)[:400]})
                        print(f"[w21/lua] FAIL {p['pair_id']}: {exc}", file=sys.stderr, flush=True)
        except Exception as exc:
            errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:400]})
            print(f"[w21/lua] REPO FAIL {repo}: {exc}", file=sys.stderr, flush=True)

    write_shard(rows, out_path)
    return {"language": "lua", "rows": len(rows), "errors": errors, "out": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "lua.jsonl")
    args = ap.parse_args()
    res = build_lua_shard(args.out)
    print(f"[w21/lua] DONE rows={res['rows']} errors={len(res['errors'])} -> {res['out']}")
    if res["errors"]:
        for e in res["errors"]:
            print("  ERR:", e)


if __name__ == "__main__":
    main()
