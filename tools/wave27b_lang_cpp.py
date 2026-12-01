#!/usr/bin/env python3
"""Wave 27B — Broadened Real-OSS Multi-File C++20 Execution Builder (`strace -f` + `_RecordingHttpProxy`).

9 brand-new disjoint real OSS C++17/20 repos x 4 tasks (2 divergent causal pairs each) = 36 verified tasks
(18 divergent pairs, 8 live `context.handover` trajectories):
  1. dropbox/json11          (multi-file JSON DOM parser/serializer `json11.hpp` + `json11.cpp`)
  2. chmike/CxxUrl           (multi-file RFC 3986 URL parser/builder `url.hpp` + `url.cpp`)
  3. stbrumme/hash-library   (multi-file SHA-256 + HMAC-SHA256 + CRC32 `sha256.cpp` + `crc32.cpp` + `hmac.h`)
  4. d99kris/rapidcsv        (C++ template CSV table reader/aggregator `rapidcsv.h`)
  5. Neargye/semver          (C++17 constexpr SemVer 2.0 parser & range evaluator `semver.hpp`)
  6. p-ranav/argparse        (C++17 modern CLI option & subcommand parser `argparse.hpp`)
  7. Tessil/robin-map        (multi-header Robin Hood hash map `tsl/robin_{growth_policy,hash,map}.h`)
  8. d-bahr/CRCpp            (C++ template parameterized CRC-16/CRC-32/CRC-CCITT `CRC.h`)
  9. nemtrif/utfcpp          (multi-header C++20 UTF-8 validator & UTF-16/codepoint codec `utf8/*.h`)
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

from wave17a_lang_cpp import (  # noqa: E402
    CPP_FS_STORE_CPP,
    CPP_FS_STORE_HPP,
    CPP_HTTP_CLIENT_CPP,
    CPP_HTTP_CLIENT_HPP,
    CPP_POLICY_CPP,
    CPP_POLICY_HPP,
)
from wave27b_oss_lib import (  # noqa: E402
    DEFAULT_SHARDS_DIR,
    WAVE27B_NAME,
    export_real_io_pair,
    open_oss_repo,
    read_oss_files,
    write_shard,
)

TRACK = "wave27b-cpp-real-io"


def _mk_cpp_task(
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
        "language": "cpp",
        "executionKind": "cli",
        "worldMode": "stateful",
        "realIo": True,
        "batchCommutativeReads": True,
        "files": files,
        "entryFile": "src/main.cpp",
        "argv": argv,
        "stdin": "",
        "initialWorld": initial_world,
    }
    if http_fixtures:
        task["httpFixtures"] = http_fixtures
    return task


def _cpp_bundle(oss_texts: dict[str, str], main_cpp: str) -> dict[str, str]:
    return {
        **oss_texts,
        "src/http_client.hpp": CPP_HTTP_CLIENT_HPP,
        "src/http_client.cpp": CPP_HTTP_CLIENT_CPP,
        "src/fs_store.hpp": CPP_FS_STORE_HPP,
        "src/fs_store.cpp": CPP_FS_STORE_CPP,
        "src/policy.hpp": CPP_POLICY_HPP,
        "src/policy.cpp": CPP_POLICY_CPP,
        "src/main.cpp": main_cpp,
    }


MAIN_JSON11 = r"""#include "fs_store.hpp"
#include "http_client.hpp"
#include "policy.hpp"
#include "json11.hpp"

#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
    auto pol = load_runtime_policy();
    std::string cfg_path = (argc > 1) ? argv[1] : "cfg/service.json";
    std::string local_raw = fs_read_text(cfg_path);

    std::string err1;
    auto local_j = json11::Json::parse(local_raw, err1);
    if (!err1.empty()) {
        std::cerr << "json error: " << err1 << "\n";
        return 2;
    }

    int tries = 0;
    auto resp = http_get_retry(pol.api_base, "/v1/json-patch", pol.api_token, pol.max_retries, tries);
    std::string err2;
    auto patch_j = json11::Json::parse(resp.body, err2);

    std::string svc = local_j["service"].string_value();
    int replicas = local_j["replicas"].int_value() + patch_j["delta_replicas"].int_value();
    int total_weight = 0;
    for (const auto& item : local_j["weights"].array_items()) {
        total_weight += item.int_value();
    }
    std::string tier = patch_j["tier"].string_value().empty() ? pol.app_env : patch_j["tier"].string_value();

    json11::Json merged = json11::Json::object{
        {"service", svc},
        {"replicas", replicas},
        {"weight_sum", total_weight},
        {"tier", tier},
        {"tries", tries},
    };
    std::string dumped = merged.dump();
    fs_write_atomic("out/merged.json", dumped + "\n");
    auto ack = http_request(pol.api_base, "POST", "/v1/json-ack", pol.api_token, dumped);
    fs_remove_if_exists("json11.lock");
    std::cout << "CPP_JSON11:" << svc << ":" << replicas << ":" << total_weight << ":" << tier << ":" << tries << ":" << ack.body << "\n";
    return 0;
}
"""

MAIN_CXXURL = r"""#include "fs_store.hpp"
#include "http_client.hpp"
#include "policy.hpp"
#include "url.hpp"

#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
    auto pol = load_runtime_policy();
    std::string cfg_path = (argc > 1) ? argv[1] : "cfg/endpoint.txt";
    std::string raw_url = fs_read_text(cfg_path);
    while (!raw_url.empty() && (raw_url.back() == '\n' || raw_url.back() == '\r' || raw_url.back() == ' ')) {
        raw_url.pop_back();
    }

    Url u(raw_url);
    int tries = 0;
    auto resp = http_get_retry(pol.api_base, "/v1/url-rewrite", pol.api_token, pol.max_retries, tries);
    std::string new_host = resp.body;
    while (!new_host.empty() && (new_host.back() == '\n' || new_host.back() == '\r')) new_host.pop_back();
    if (!new_host.empty()) {
        u.host(new_host);
    }
    u.add_query("env", pol.app_env);
    std::string final_url = u.str();

    std::ostringstream report;
    report << "scheme=" << u.scheme() << "\n"
           << "host=" << u.host() << "\n"
           << "path=" << u.path() << "\n"
           << "qcount=" << u.query().size() << "\n"
           << "url=" << final_url << "\n";
    fs_write_atomic("out/rewritten_url.txt", report.str());
    auto ack = http_request(pol.api_base, "POST", "/v1/url-ack", pol.api_token, final_url);
    fs_remove_if_exists("url.lock");
    std::cout << "CPP_URL:" << u.scheme() << ":" << u.host() << ":" << u.query().size() << ":" << tries << ":" << ack.body << "\n";
    return 0;
}
"""

MAIN_HASHLIB = r"""#include "fs_store.hpp"
#include "http_client.hpp"
#include "policy.hpp"
#include "sha256.h"
#include "crc32.h"
#include "hmac.h"

#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
    auto pol = load_runtime_policy();
    std::string in_path = (argc > 1) ? argv[1] : "data/artifact.txt";
    std::string payload = fs_read_text(in_path);

    int tries = 0;
    auto resp = http_get_retry(pol.api_base, "/v1/hmac-key", pol.api_token, pol.max_retries, tries);
    std::string key = resp.body;
    while (!key.empty() && (key.back() == '\n' || key.back() == '\r')) key.pop_back();

    SHA256 sha;
    CRC32 crc;
    std::string sha_hex = sha(payload);
    std::string crc_hex = crc(payload);
    std::string mac_hex = hmac<SHA256>(payload, key);

    std::ostringstream out;
    out << "crc32=" << crc_hex << "\n"
        << "sha256=" << sha_hex.substr(0, 16) << "\n"
        << "hmac=" << mac_hex.substr(0, 16) << "\n";
    fs_write_atomic("out/digest.txt", out.str());
    auto ack = http_request(pol.api_base, "POST", "/v1/digest-ack", pol.api_token, crc_hex + ":" + mac_hex.substr(0, 12));
    fs_remove_if_exists("hash.lock");
    std::cout << "CPP_HASH:" << crc_hex << ":" << sha_hex.substr(0, 12) << ":" << mac_hex.substr(0, 12) << ":" << tries << ":" << ack.body << "\n";
    return 0;
}
"""

MAIN_RAPIDCSV = r"""#include "fs_store.hpp"
#include "http_client.hpp"
#include "policy.hpp"
#include "rapidcsv.h"

#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    auto pol = load_runtime_policy();
    std::string csv_path = (argc > 1) ? argv[1] : "data/orders.csv";
    std::string raw_csv = fs_read_text(csv_path);
    std::stringstream ss(raw_csv);
    rapidcsv::Document doc(ss);

    std::vector<std::string> items = doc.GetColumn<std::string>("item");
    std::vector<int> qtys = doc.GetColumn<int>("qty");
    std::vector<int> prices = doc.GetColumn<int>("price");

    int tries = 0;
    auto resp = http_get_retry(pol.api_base, "/v1/discount-pct", pol.api_token, pol.max_retries, tries);
    int discount = resp.body.empty() ? 0 : std::stoi(resp.body);

    int gross = 0;
    int total_qty = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        gross += qtys[i] * prices[i];
        total_qty += qtys[i];
    }
    int net = gross - (gross * discount) / 100;

    std::ostringstream out;
    out << "rows=" << items.size() << "\nqty=" << total_qty << "\ngross=" << gross << "\nnet=" << net << "\n";
    fs_write_atomic("out/orders_summary.txt", out.str());
    auto ack = http_request(pol.api_base, "POST", "/v1/orders-ack", pol.api_token, std::to_string(net));
    fs_remove_if_exists("csv.lock");
    std::cout << "CPP_CSV:" << items.size() << ":" << total_qty << ":" << gross << ":" << net << ":" << tries << ":" << ack.body << "\n";
    return 0;
}
"""

MAIN_SEMVER = r"""#include "fs_store.hpp"
#include "http_client.hpp"
#include "policy.hpp"
#include "semver.hpp"

#include <algorithm>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    auto pol = load_runtime_policy();
    std::string list_path = (argc > 1) ? argv[1] : "cfg/releases.txt";
    std::string raw = fs_read_text(list_path);

    int tries = 0;
    auto resp = http_get_retry(pol.api_base, "/v1/min-version", pol.api_token, pol.max_retries, tries);
    std::string min_str = resp.body;
    while (!min_str.empty() && (min_str.back() == '\n' || min_str.back() == '\r')) min_str.pop_back();
    semver::version<> floor_v;
    semver::parse(min_str, floor_v);

    std::vector<semver::version<>> eligible;
    std::istringstream iss(raw);
    std::string line;
    while (std::getline(iss, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        semver::version<> v;
        if (semver::parse(line, v) && v >= floor_v) {
            eligible.push_back(v);
        }
    }
    std::sort(eligible.begin(), eligible.end());
    std::string highest = eligible.empty() ? "none" : eligible.back().to_string();

    std::ostringstream out;
    out << "floor=" << floor_v.to_string() << "\ncount=" << eligible.size() << "\nhighest=" << highest << "\n";
    fs_write_atomic("out/semver_gate.txt", out.str());
    auto ack = http_request(pol.api_base, "POST", "/v1/semver-ack", pol.api_token, highest);
    fs_remove_if_exists("semver.lock");
    std::cout << "CPP_SEMVER:" << eligible.size() << ":" << highest << ":" << tries << ":" << ack.body << "\n";
    return 0;
}
"""

MAIN_ARGPARSE = r"""#include "fs_store.hpp"
#include "http_client.hpp"
#include "policy.hpp"
#include "argparse/argparse.hpp"

#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    auto pol = load_runtime_policy();
    argparse::ArgumentParser prog("deployctl", "1.0");
    prog.add_argument("--service").default_value(std::string("api"));
    prog.add_argument("--replicas").default_value(2).scan<'i', int>();
    prog.add_argument("--canary").default_value(false).implicit_value(true);
    prog.parse_args(argc, argv);

    std::string svc = prog.get<std::string>("--service");
    int reps = prog.get<int>("--replicas");
    bool canary = prog.get<bool>("--canary");

    std::string note = fs_read_text("cfg/note.txt");
    while (!note.empty() && (note.back() == '\n' || note.back() == '\r')) note.pop_back();

    int tries = 0;
    auto resp = http_get_retry(pol.api_base, "/v1/quota", pol.api_token, pol.max_retries, tries);
    int cap = resp.body.empty() ? 10 : std::stoi(resp.body);
    int eff = reps > cap ? cap : reps;

    std::ostringstream out;
    out << "service=" << svc << "\neffective_replicas=" << eff << "\ncanary=" << (canary ? 1 : 0) << "\nnote=" << note << "\n";
    fs_write_atomic("out/deploy_plan.txt", out.str());
    auto ack = http_request(pol.api_base, "POST", "/v1/deploy-ack", pol.api_token, svc + ":" + std::to_string(eff));
    fs_remove_if_exists("deploy.lock");
    std::cout << "CPP_ARGP:" << svc << ":" << eff << ":" << (canary ? 1 : 0) << ":" << tries << ":" << ack.body << "\n";
    return 0;
}
"""

MAIN_ROBINMAP = r"""#include "fs_store.hpp"
#include "http_client.hpp"
#include "policy.hpp"
#include "tsl/robin_map.h"

#include <algorithm>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    auto pol = load_runtime_policy();
    std::string inv_path = (argc > 1) ? argv[1] : "data/stock.txt";
    std::string raw = fs_read_text(inv_path);

    tsl::robin_map<std::string, int> ledger;
    auto apply_lines = [&](const std::string& text) {
        std::istringstream iss(text);
        std::string line;
        while (std::getline(iss, line)) {
            auto sep = line.find('=');
            if (sep == std::string::npos) continue;
            std::string k = line.substr(0, sep);
            int v = std::stoi(line.substr(sep + 1));
            ledger[k] += v;
        }
    };
    apply_lines(raw);

    int tries = 0;
    auto resp = http_get_retry(pol.api_base, "/v1/stock-delta", pol.api_token, pol.max_retries, tries);
    if (resp.status == 200) apply_lines(resp.body);

    std::vector<std::string> keys;
    keys.reserve(ledger.size());
    int grand = 0;
    for (const auto& kv : ledger) {
        keys.push_back(kv.first);
        grand += kv.second;
    }
    std::sort(keys.begin(), keys.end());
    std::ostringstream out;
    for (const auto& k : keys) out << k << "=" << ledger[k] << "\n";
    fs_write_atomic("out/stock_merged.txt", out.str());
    auto ack = http_request(pol.api_base, "POST", "/v1/stock-ack", pol.api_token, std::to_string(grand));
    fs_remove_if_exists("stock.lock");
    std::cout << "CPP_ROBIN:" << keys.size() << ":" << grand << ":" << tries << ":" << ack.body << "\n";
    return 0;
}
"""

MAIN_CRCPP = r"""#include "fs_store.hpp"
#include "http_client.hpp"
#include "policy.hpp"
#include "CRC.h"

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

template <typename T>
static std::string to_hex(T val, int width) {
    std::ostringstream os;
    os << std::hex << std::setfill('0') << std::setw(width) << static_cast<unsigned long long>(val);
    return os.str();
}

int main(int argc, char** argv) {
    auto pol = load_runtime_policy();
    std::string p = (argc > 1) ? argv[1] : "data/packet.txt";
    std::string body = fs_read_text(p);

    int tries = 0;
    auto resp = http_get_retry(pol.api_base, "/v1/packet-tail", pol.api_token, pol.max_retries, tries);
    std::string combined = body + resp.body;

    auto c16 = CRC::Calculate(combined.data(), combined.size(), CRC::CRC_16_CCITTFALSE());
    auto c32 = CRC::Calculate(combined.data(), combined.size(), CRC::CRC_32());
    std::string h16 = to_hex(c16, 4);
    std::string h32 = to_hex(c32, 8);

    std::ostringstream out;
    out << "len=" << combined.size() << "\ncrc16=" << h16 << "\ncrc32=" << h32 << "\n";
    fs_write_atomic("out/packet_crc.txt", out.str());
    auto ack = http_request(pol.api_base, "POST", "/v1/crc-ack", pol.api_token, h16 + ":" + h32);
    fs_remove_if_exists("crcpp.lock");
    std::cout << "CPP_CRCPP:" << combined.size() << ":" << h16 << ":" << h32 << ":" << tries << ":" << ack.body << "\n";
    return 0;
}
"""

MAIN_UTFCPP = r"""#include "fs_store.hpp"
#include "http_client.hpp"
#include "policy.hpp"
#include "utf8.h"

#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    auto pol = load_runtime_policy();
    std::string p = (argc > 1) ? argv[1] : "data/text.utf8";
    std::string local_txt = fs_read_text(p);

    int tries = 0;
    auto resp = http_get_retry(pol.api_base, "/v1/text-suffix", pol.api_token, pol.max_retries, tries);
    std::string full = local_txt + resp.body;

    bool valid = utf8::is_valid(full.begin(), full.end());
    size_t cp_count = utf8::distance(full.begin(), full.end());
    std::u16string u16 = utf8::utf8to16(full);
    std::string roundtrip = utf8::utf16to8(u16);
    bool rt_ok = (roundtrip == full);

    std::ostringstream out;
    out << "valid=" << (valid ? 1 : 0) << "\nbytes=" << full.size() << "\ncodepoints=" << cp_count
        << "\nu16_units=" << u16.size() << "\nroundtrip=" << (rt_ok ? 1 : 0) << "\n";
    fs_write_atomic("out/utf8_audit.txt", out.str());
    auto ack = http_request(pol.api_base, "POST", "/v1/utf8-ack", pol.api_token, std::to_string(cp_count) + ":" + std::to_string(u16.size()));
    fs_remove_if_exists("utf8.lock");
    std::cout << "CPP_UTF8:" << (valid ? 1 : 0) << ":" << cp_count << ":" << u16.size() << ":" << tries << ":" << ack.body << "\n";
    return 0;
}
"""


REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo": "dropbox/json11",
        "file_map": {"vendor/json11.hpp": "json11.hpp", "vendor/json11.cpp": "json11.cpp"},
        "main_cpp": MAIN_JSON11,
        "pairs": [
            {
                "pair_id": "w27b-cpp-json11-p1",
                "family": "w27b-cpp-json11",
                "id_a": "w27b-cpp-json11-01a",
                "id_b": "w27b-cpp-json11-01b",
                "handover_a": True,
                "handover_b": True,
                "argv_a": ["cfg/service.json"],
                "argv_b": ["cfg/service.json"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local", "APP_ENV": "prod", "MAX_RETRIES": "3"}, "fs": {"cfg/service.json": '{"service":"billing","replicas":3,"weights":[10,20,5]}', "json11.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local", "APP_ENV": "prod", "MAX_RETRIES": "3"}, "fs": {"cfg/service.json": '{"service":"billing","replicas":5,"weights":[10,20,15]}', "json11.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/json-patch", "responses": [{"status": 503, "body": "busy"}, {"status": 200, "body": '{"delta_replicas":2,"tier":"gold"}'}]},
                    {"method": "POST", "path": "/v1/json-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/json-patch", "status": 200, "body": '{"delta_replicas":1,"tier":"silver"}'},
                    {"method": "POST", "path": "/v1/json-ack", "status": 200, "body": "ok-b"},
                ],
            },
            {
                "pair_id": "w27b-cpp-json11-p2",
                "family": "w27b-cpp-json11",
                "id_a": "w27b-cpp-json11-02a",
                "id_b": "w27b-cpp-json11-02b",
                "argv_a": ["cfg/s.json"],
                "argv_b": ["cfg/s.json"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local", "APP_ENV": "stage"}, "fs": {"cfg/s.json": '{"service":"search","replicas":1,"weights":[4,6]}', "json11.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local", "APP_ENV": "canary"}, "fs": {"cfg/s.json": '{"service":"search","replicas":1,"weights":[4,6,8]}', "json11.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/json-patch", "status": 200, "body": '{"delta_replicas":0,"tier":""}'},
                    {"method": "POST", "path": "/v1/json-ack", "status": 200, "body": "ack1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/json-patch", "status": 200, "body": '{"delta_replicas":3,"tier":""}'},
                    {"method": "POST", "path": "/v1/json-ack", "status": 200, "body": "ack2"},
                ],
            },
        ],
    },
    {
        "repo": "chmike/CxxUrl",
        "file_map": {"vendor/url.hpp": "url.hpp", "vendor/url.cpp": "url.cpp", "vendor/string.hpp": "string.hpp"},
        "main_cpp": MAIN_CXXURL,
        "pairs": [
            {
                "pair_id": "w27b-cpp-cxxurl-p1",
                "family": "w27b-cpp-cxxurl",
                "id_a": "w27b-cpp-cxxurl-01a",
                "id_b": "w27b-cpp-cxxurl-01b",
                "handover_a": True,
                "handover_b": True,
                "argv_a": ["cfg/endpoint.txt"],
                "argv_b": ["cfg/endpoint.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local", "APP_ENV": "prod", "MAX_RETRIES": "3"}, "fs": {"cfg/endpoint.txt": "https://old.example.com/v2/items?sort=asc\n", "url.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local", "APP_ENV": "stage", "MAX_RETRIES": "3"}, "fs": {"cfg/endpoint.txt": "https://old.example.com/v2/items?sort=desc&limit=10\n", "url.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/url-rewrite", "responses": [{"status": 429, "body": "slow"}, {"status": 200, "body": "edge-a.internal"}]},
                    {"method": "POST", "path": "/v1/url-ack", "status": 200, "body": "rewritten-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/url-rewrite", "status": 200, "body": "edge-b.internal"},
                    {"method": "POST", "path": "/v1/url-ack", "status": 200, "body": "rewritten-b"},
                ],
            },
            {
                "pair_id": "w27b-cpp-cxxurl-p2",
                "family": "w27b-cpp-cxxurl",
                "id_a": "w27b-cpp-cxxurl-02a",
                "id_b": "w27b-cpp-cxxurl-02b",
                "argv_a": ["cfg/u.txt"],
                "argv_b": ["cfg/u.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local", "APP_ENV": "dev"}, "fs": {"cfg/u.txt": "http://svc.local:8080/health", "url.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local", "APP_ENV": "qa"}, "fs": {"cfg/u.txt": "https://svc.local:8443/metrics?fmt=prom", "url.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/url-rewrite", "status": 200, "body": ""},
                    {"method": "POST", "path": "/v1/url-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/url-rewrite", "status": 200, "body": "qa-gw.local"},
                    {"method": "POST", "path": "/v1/url-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "stbrumme/hash-library",
        "file_map": {
            "vendor/hash.h": "hash.h",
            "vendor/sha256.h": "sha256.h",
            "vendor/sha256.cpp": "sha256.cpp",
            "vendor/crc32.h": "crc32.h",
            "vendor/crc32.cpp": "crc32.cpp",
            "vendor/hmac.h": "hmac.h",
        },
        "main_cpp": MAIN_HASHLIB,
        "pairs": [
            {
                "pair_id": "w27b-cpp-hashlib-p1",
                "family": "w27b-cpp-hashlib",
                "id_a": "w27b-cpp-hashlib-01a",
                "id_b": "w27b-cpp-hashlib-01b",
                "handover_a": True,
                "handover_b": True,
                "argv_a": ["data/artifact.txt"],
                "argv_b": ["data/artifact.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}, "fs": {"data/artifact.txt": "build-release-v1", "hash.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}, "fs": {"data/artifact.txt": "build-release-v2", "hash.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/hmac-key", "responses": [{"status": 503, "body": "retry"}, {"status": 200, "body": "key-alpha"}]},
                    {"method": "POST", "path": "/v1/digest-ack", "status": 200, "body": "signed-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/hmac-key", "status": 200, "body": "key-beta"},
                    {"method": "POST", "path": "/v1/digest-ack", "status": 200, "body": "signed-b"},
                ],
            },
            {
                "pair_id": "w27b-cpp-hashlib-p2",
                "family": "w27b-cpp-hashlib",
                "id_a": "w27b-cpp-hashlib-02a",
                "id_b": "w27b-cpp-hashlib-02b",
                "argv_a": ["data/blob.txt"],
                "argv_b": ["data/blob.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/blob.txt": "ledger:100:ok", "hash.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/blob.txt": "ledger:100:ok", "hash.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/hmac-key", "status": 200, "body": "secret-1"},
                    {"method": "POST", "path": "/v1/digest-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/hmac-key", "status": 200, "body": "secret-2"},
                    {"method": "POST", "path": "/v1/digest-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "d99kris/rapidcsv",
        "file_map": {"vendor/rapidcsv.h": "src/rapidcsv.h"},
        "main_cpp": MAIN_RAPIDCSV,
        "pairs": [
            {
                "pair_id": "w27b-cpp-rapidcsv-p1",
                "family": "w27b-cpp-rapidcsv",
                "id_a": "w27b-cpp-rapidcsv-01a",
                "id_b": "w27b-cpp-rapidcsv-01b",
                "argv_a": ["data/orders.csv"],
                "argv_b": ["data/orders.csv"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/orders.csv": "item,qty,price\nbolt,4,25\nnut,10,5\n", "csv.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/orders.csv": "item,qty,price\nbolt,4,25\nnut,10,5\nwasher,8,10\n", "csv.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/discount-pct", "status": 200, "body": "10"},
                    {"method": "POST", "path": "/v1/orders-ack", "status": 200, "body": "inv-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/discount-pct", "status": 200, "body": "15"},
                    {"method": "POST", "path": "/v1/orders-ack", "status": 200, "body": "inv-b"},
                ],
            },
            {
                "pair_id": "w27b-cpp-rapidcsv-p2",
                "family": "w27b-cpp-rapidcsv",
                "id_a": "w27b-cpp-rapidcsv-02a",
                "id_b": "w27b-cpp-rapidcsv-02b",
                "argv_a": ["data/o.csv"],
                "argv_b": ["data/o.csv"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/o.csv": "item,qty,price\npen,5,20\n", "csv.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/o.csv": "item,qty,price\npen,5,20\npad,2,50\n", "csv.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/discount-pct", "status": 200, "body": "0"},
                    {"method": "POST", "path": "/v1/orders-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/discount-pct", "status": 200, "body": "20"},
                    {"method": "POST", "path": "/v1/orders-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "Neargye/semver",
        "file_map": {"vendor/semver.hpp": "include/semver.hpp"},
        "main_cpp": MAIN_SEMVER,
        "pairs": [
            {
                "pair_id": "w27b-cpp-semver-p1",
                "family": "w27b-cpp-semver",
                "id_a": "w27b-cpp-semver-01a",
                "id_b": "w27b-cpp-semver-01b",
                "argv_a": ["cfg/releases.txt"],
                "argv_b": ["cfg/releases.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/releases.txt": "1.2.0\n2.0.0-alpha.1\n2.0.0\n2.3.1\n", "semver.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/releases.txt": "1.2.0\n2.0.0-alpha.1\n2.0.0\n2.3.1\n3.0.0-rc.1\n", "semver.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/min-version", "status": 200, "body": "2.0.0"},
                    {"method": "POST", "path": "/v1/semver-ack", "status": 200, "body": "gate-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/min-version", "status": 200, "body": "2.1.0"},
                    {"method": "POST", "path": "/v1/semver-ack", "status": 200, "body": "gate-b"},
                ],
            },
            {
                "pair_id": "w27b-cpp-semver-p2",
                "family": "w27b-cpp-semver",
                "id_a": "w27b-cpp-semver-02a",
                "id_b": "w27b-cpp-semver-02b",
                "argv_a": ["cfg/r.txt"],
                "argv_b": ["cfg/r.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/r.txt": "0.9.0\n1.0.0\n1.4.2\n", "semver.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/r.txt": "0.9.0\n1.0.0\n1.4.2\n", "semver.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/min-version", "status": 200, "body": "1.0.0"},
                    {"method": "POST", "path": "/v1/semver-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/min-version", "status": 200, "body": "2.0.0"},
                    {"method": "POST", "path": "/v1/semver-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "p-ranav/argparse",
        "file_map": {"vendor/argparse/argparse.hpp": "include/argparse/argparse.hpp"},
        "main_cpp": MAIN_ARGPARSE,
        "pairs": [
            {
                "pair_id": "w27b-cpp-argparse-p1",
                "family": "w27b-cpp-argparse",
                "id_a": "w27b-cpp-argparse-01a",
                "id_b": "w27b-cpp-argparse-01b",
                "argv_a": ["--service", "payments", "--replicas", "8", "--canary"],
                "argv_b": ["--service", "payments", "--replicas", "3"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/note.txt": "hotfix-1", "deploy.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/note.txt": "regular-2", "deploy.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/quota", "status": 200, "body": "6"},
                    {"method": "POST", "path": "/v1/deploy-ack", "status": 200, "body": "capped-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/quota", "status": 200, "body": "6"},
                    {"method": "POST", "path": "/v1/deploy-ack", "status": 200, "body": "full-b"},
                ],
            },
            {
                "pair_id": "w27b-cpp-argparse-p2",
                "family": "w27b-cpp-argparse",
                "id_a": "w27b-cpp-argparse-02a",
                "id_b": "w27b-cpp-argparse-02b",
                "argv_a": ["--service", "worker", "--replicas", "4"],
                "argv_b": ["--service", "worker", "--replicas", "4", "--canary"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/note.txt": "batch", "deploy.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/note.txt": "batch", "deploy.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/quota", "status": 200, "body": "10"},
                    {"method": "POST", "path": "/v1/deploy-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/quota", "status": 200, "body": "2"},
                    {"method": "POST", "path": "/v1/deploy-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "Tessil/robin-map",
        "file_map": {
            "vendor/tsl/robin_growth_policy.h": "include/tsl/robin_growth_policy.h",
            "vendor/tsl/robin_hash.h": "include/tsl/robin_hash.h",
            "vendor/tsl/robin_map.h": "include/tsl/robin_map.h",
        },
        "main_cpp": MAIN_ROBINMAP,
        "pairs": [
            {
                "pair_id": "w27b-cpp-robinmap-p1",
                "family": "w27b-cpp-robinmap",
                "id_a": "w27b-cpp-robinmap-01a",
                "id_b": "w27b-cpp-robinmap-01b",
                "handover_a": True,
                "handover_b": True,
                "argv_a": ["data/stock.txt"],
                "argv_b": ["data/stock.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/stock.txt": "cpu=12\nram=30\n", "stock.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/stock.txt": "cpu=12\nram=30\nssd=8\n", "stock.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/stock-delta", "status": 200, "body": "cpu=4\ngpu=2\n"},
                    {"method": "POST", "path": "/v1/stock-ack", "status": 200, "body": "sync-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/stock-delta", "status": 200, "body": "ram=-5\ngpu=6\n"},
                    {"method": "POST", "path": "/v1/stock-ack", "status": 200, "body": "sync-b"},
                ],
            },
            {
                "pair_id": "w27b-cpp-robinmap-p2",
                "family": "w27b-cpp-robinmap",
                "id_a": "w27b-cpp-robinmap-02a",
                "id_b": "w27b-cpp-robinmap-02b",
                "argv_a": ["data/s.txt"],
                "argv_b": ["data/s.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/s.txt": "a=5\nb=7\n", "stock.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/s.txt": "a=5\nb=7\n", "stock.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/stock-delta", "status": 200, "body": "a=3\n"},
                    {"method": "POST", "path": "/v1/stock-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/stock-delta", "status": 200, "body": "c=9\n"},
                    {"method": "POST", "path": "/v1/stock-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "d-bahr/CRCpp",
        "file_map": {"vendor/CRC.h": "inc/CRC.h"},
        "main_cpp": MAIN_CRCPP,
        "pairs": [
            {
                "pair_id": "w27b-cpp-crcpp-p1",
                "family": "w27b-cpp-crcpp",
                "id_a": "w27b-cpp-crcpp-01a",
                "id_b": "w27b-cpp-crcpp-01b",
                "argv_a": ["data/packet.txt"],
                "argv_b": ["data/packet.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/packet.txt": "HDR:01:", "crcpp.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/packet.txt": "HDR:02:", "crcpp.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/packet-tail", "status": 200, "body": "PAYLOAD-A"},
                    {"method": "POST", "path": "/v1/crc-ack", "status": 200, "body": "crc-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/packet-tail", "status": 200, "body": "PAYLOAD-B"},
                    {"method": "POST", "path": "/v1/crc-ack", "status": 200, "body": "crc-b"},
                ],
            },
            {
                "pair_id": "w27b-cpp-crcpp-p2",
                "family": "w27b-cpp-crcpp",
                "id_a": "w27b-cpp-crcpp-02a",
                "id_b": "w27b-cpp-crcpp-02b",
                "argv_a": ["data/p.txt"],
                "argv_b": ["data/p.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/p.txt": "FRAME:", "crcpp.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/p.txt": "FRAME:", "crcpp.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/packet-tail", "status": 200, "body": "123456789"},
                    {"method": "POST", "path": "/v1/crc-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/packet-tail", "status": 200, "body": "987654321"},
                    {"method": "POST", "path": "/v1/crc-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "nemtrif/utfcpp",
        "file_map": {
            "vendor/utf8.h": "source/utf8.h",
            "vendor/utf8/checked.h": "source/utf8/checked.h",
            "vendor/utf8/core.h": "source/utf8/core.h",
            "vendor/utf8/cpp11.h": "source/utf8/cpp11.h",
            "vendor/utf8/cpp17.h": "source/utf8/cpp17.h",
            "vendor/utf8/cpp20.h": "source/utf8/cpp20.h",
            "vendor/utf8/unchecked.h": "source/utf8/unchecked.h",
        },
        "main_cpp": MAIN_UTFCPP,
        "pairs": [
            {
                "pair_id": "w27b-cpp-utfcpp-p1",
                "family": "w27b-cpp-utfcpp",
                "id_a": "w27b-cpp-utfcpp-01a",
                "id_b": "w27b-cpp-utfcpp-01b",
                "argv_a": ["data/text.utf8"],
                "argv_b": ["data/text.utf8"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/text.utf8": "café-", "utf8.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/text.utf8": "café-🚀-", "utf8.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/text-suffix", "status": 200, "body": "东京"},
                    {"method": "POST", "path": "/v1/utf8-ack", "status": 200, "body": "u-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/text-suffix", "status": 200, "body": "東京🎉"},
                    {"method": "POST", "path": "/v1/utf8-ack", "status": 200, "body": "u-b"},
                ],
            },
            {
                "pair_id": "w27b-cpp-utfcpp-p2",
                "family": "w27b-cpp-utfcpp",
                "id_a": "w27b-cpp-utfcpp-02a",
                "id_b": "w27b-cpp-utfcpp-02b",
                "argv_a": ["data/t.utf8"],
                "argv_b": ["data/t.utf8"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/t.utf8": "hello-", "utf8.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/t.utf8": "héllo-", "utf8.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/text-suffix", "status": 200, "body": "world"},
                    {"method": "POST", "path": "/v1/utf8-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/text-suffix", "status": 200, "body": "wörld🌍"},
                    {"method": "POST", "path": "/v1/utf8-ack", "status": 200, "body": "ok2"},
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
            with open_oss_repo(repo, lang="cpp") as (rdir, oss_meta):
                oss_texts = read_oss_files(rdir, spec["file_map"])
                oss_files = sorted(spec["file_map"].values())
                files = _cpp_bundle(oss_texts, spec["main_cpp"])
                for p in spec["pairs"]:
                    ta = _mk_cpp_task(
                        tid=p["id_a"],
                        family=p["family"],
                        files=files,
                        argv=p.get("argv_a", []),
                        initial_world=p["world_a"],
                        http_fixtures=p.get("http_a"),
                    )
                    tb = _mk_cpp_task(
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
                        print(f"[wave27b/cpp] OK {p['pair_id']} ({repo})", file=sys.stderr, flush=True)
                    except Exception as exc:
                        errors.append({"repo": repo, "pair_id": p["pair_id"], "error": str(exc)[:400]})
                        print(f"[wave27b/cpp] FAIL {p['pair_id']}: {exc}", file=sys.stderr, flush=True)
        except Exception as exc:
            errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:400]})
            print(f"[wave27b/cpp] REPO FAIL {repo}: {exc}", file=sys.stderr, flush=True)
    return rows, errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "cpp.jsonl")
    args = ap.parse_args()
    rows, errors = build_all()
    write_shard(rows, args.out)
    print(f"[wave27b/cpp] DONE rows={len(rows)} errors={len(errors)} -> {args.out}", file=sys.stderr, flush=True)
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
