"""Wave 17A & RealPolyglotBench v2 Part 1 — Real-OSS C++20 Messy Real-I/O Builder.

Wave 17A Training (6 real GitHub OSS repos x 4 tasks = 24 tasks, 12 causal pairs, 6 families):
  1. leethomason/tinyxml2               (XML DOM parser/serializer)     [4 tasks, 2 pairs, handover on pair 2]
  2. ben-strasser/fast-cpp-csv-parser   (Zero-copy CSV parser)          [4 tasks, 2 pairs, handover on pair 2]
  3. nlohmann/fifo_map                  (Insertion-order map)           [4 tasks, 2 pairs]
  4. adishavit/argh                     (Minimalist CLI arg parser)     [4 tasks, 2 pairs]
  5. tanakh/cmdline                     (Typed CLI option parser)       [4 tasks, 2 pairs]
  6. p-ranav/glob                       (Filesystem glob matcher)       [4 tasks, 2 pairs]

RealPolyglotBench v2 Part 1 Held-Out (`cpp-messy-io`, 3 DISJOINT real GitHub OSS repos -> 10 tasks, 5 pairs):
  1. Tessil/ordered-map                 (Insertion-order hash map)      [4 tasks, 2 pairs, handover on pair 2]
  2. jarro2783/cxxopts                  (POSIX/GNU CLI parser)          [4 tasks, 2 pairs]
  3. Neargye/magic_enum                 (Static enum reflection)        [2 tasks, 1 pair]
"""

from __future__ import annotations

import sys
from typing import Any

from wave17a_oss_lib import (
    build_and_export_oss_task,
    clone_oss_repo,
    read_oss_files,
    verify_pair_divergence,
)

CPP_HTTP_CLIENT_HPP = r"""#pragma once

#include <string>

struct HttpResp {
    int status = 0;
    std::string body;
};

HttpResp http_request(
    const std::string& base_url,
    const std::string& method,
    const std::string& path,
    const std::string& auth_header = "",
    const std::string& payload = ""
);

HttpResp http_get_retry(
    const std::string& base_url,
    const std::string& path,
    const std::string& auth_header,
    int max_attempts,
    int& attempts_used
);
"""

CPP_HTTP_CLIENT_CPP = r"""#include "http_client.hpp"

#include <arpa/inet.h>
#include <cstdio>
#include <cstring>
#include <netdb.h>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>

static void parse_host_port(const std::string& base, std::string& host, int& port) {
    std::string hp = base.rfind("http://", 0) == 0 ? base.substr(7) : base;
    auto slash = hp.find('/');
    if (slash != std::string::npos) hp = hp.substr(0, slash);
    auto colon = hp.find(':');
    if (colon != std::string::npos) {
        host = hp.substr(0, colon);
        port = std::stoi(hp.substr(colon + 1));
    } else {
        host = hp;
        port = 80;
    }
}

HttpResp http_request(
    const std::string& base_url,
    const std::string& method,
    const std::string& path,
    const std::string& auth_header,
    const std::string& payload
) {
    HttpResp out;
    std::string host;
    int port = 80;
    parse_host_port(base_url, host, port);

    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    std::string port_str = std::to_string(port);
    if (getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        return out;
    }
    int fd = -1;
    for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) continue;
        if (connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) return out;

    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n";
    if (!auth_header.empty()) {
        req << "Authorization: " << auth_header << "\r\n";
    }
    if (!payload.empty()) {
        req << "Content-Type: application/json\r\n"
            << "Content-Length: " << payload.size() << "\r\n";
    }
    req << "Connection: close\r\n\r\n" << payload;
    std::string raw_req = req.str();
    size_t sent = 0;
    while (sent < raw_req.size()) {
        ssize_t w = write(fd, raw_req.data() + sent, raw_req.size() - sent);
        if (w <= 0) break;
        sent += static_cast<size_t>(w);
    }

    std::string resp;
    char buf[2048];
    ssize_t n;
    while ((n = read(fd, buf, sizeof(buf))) > 0) {
        resp.append(buf, static_cast<size_t>(n));
    }
    close(fd);

    sscanf(resp.c_str(), "HTTP/1.%*d %d", &out.status);
    auto sep = resp.find("\r\n\r\n");
    if (sep != std::string::npos) {
        out.body = resp.substr(sep + 4);
    }
    return out;
}

HttpResp http_get_retry(
    const std::string& base_url,
    const std::string& path,
    const std::string& auth_header,
    int max_attempts,
    int& attempts_used
) {
    attempts_used = 0;
    if (max_attempts < 1) max_attempts = 1;
    HttpResp last;
    for (int i = 0; i < max_attempts; i++) {
        attempts_used++;
        last = http_request(base_url, "GET", path, auth_header, "");
        if (last.status != 503 && last.status != 429) {
            break;
        }
    }
    return last;
}
"""

CPP_FS_STORE_HPP = r"""#pragma once

#include <string>

std::string fs_read_text(const std::string& path);
void fs_write_atomic(const std::string& final_path, const std::string& content);
void fs_append_line(const std::string& path, const std::string& line);
void fs_remove_if_exists(const std::string& path);
"""

CPP_FS_STORE_CPP = r"""#include "fs_store.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

std::string fs_read_text(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("missing file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void fs_write_atomic(const std::string& final_path, const std::string& content) {
    fs::path p(final_path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }
    fs::path tmp = p.string() + ".tmp";
    {
        std::ofstream out(tmp);
        out << content;
    }
    fs::rename(tmp, p);
}

void fs_append_line(const std::string& path, const std::string& line) {
    fs::path p(path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }
    std::ofstream out(p, std::ios::app);
    out << line << "\n";
}

void fs_remove_if_exists(const std::string& path) {
    std::error_code ec;
    fs::remove(path, ec);
}
"""

CPP_POLICY_HPP = r"""#pragma once

#include <string>

struct RuntimePolicy {
    std::string api_base;
    std::string app_env;
    std::string api_token;
    int max_retries = 2;
    bool strict_mode = false;
};

RuntimePolicy load_runtime_policy();
"""

CPP_POLICY_CPP = r"""#include "policy.hpp"

#include <cstdlib>

static std::string env_or(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return (v && v[0]) ? std::string(v) : fallback;
}

RuntimePolicy load_runtime_policy() {
    RuntimePolicy p;
    p.api_base = env_or("API_BASE_URL", "http://127.0.0.1:80");
    p.app_env = env_or("APP_ENV", "dev");
    p.api_token = env_or("API_TOKEN", "");
    p.max_retries = std::max(1, std::stoi(env_or("MAX_RETRIES", "2")));
    std::string s = env_or("STRICT_MODE", "0");
    p.strict_mode = (s == "1" || s == "true");
    return p;
}
"""


def _cpp_base_files(oss_files: dict[str, str], main_cpp: str) -> dict[str, str]:
    return {
        **oss_files,
        "src/http_client.hpp": CPP_HTTP_CLIENT_HPP,
        "src/http_client.cpp": CPP_HTTP_CLIENT_CPP,
        "src/fs_store.hpp": CPP_FS_STORE_HPP,
        "src/fs_store.cpp": CPP_FS_STORE_CPP,
        "src/policy.hpp": CPP_POLICY_HPP,
        "src/policy.cpp": CPP_POLICY_CPP,
        "src/main.cpp": main_cpp,
    }


def _run_cpp_repo_specs(
    repo: str,
    oss_map: dict[str, str],
    family: str,
    main_cpp: str,
    pairs: list[dict[str, Any]],
    *,
    split: str,
    split_prefix: str,
    track: str | None = None,
    benchmark: str | None = None,
    features: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with clone_oss_repo(repo) as (repo_dir, oss_meta):
        oss_texts = read_oss_files(repo_dir, oss_map)
        files = _cpp_base_files(oss_texts, main_cpp)
        oss_file_list = sorted(oss_texts.keys())
        for pair in pairs:
            pair_rows: list[dict[str, Any]] = []
            for role, item in (("base", pair["a"]), ("counterfactual", pair["b"])):
                task: dict[str, Any] = {
                    "id": item["id"],
                    "family": family,
                    "language": "cpp",
                    "executionKind": "cli",
                    "worldMode": "stateful",
                    "realIo": True,
                    "batchCommutativeReads": True,
                    "files": files,
                    "entryFile": "src/main.cpp",
                    "entry": "main",
                    "argv": item.get("argv", []),
                    "stdin": item.get("stdin", ""),
                    "initialWorld": item["initialWorld"],
                    "httpFixtures": item.get("httpFixtures", []),
                    "timeoutMs": 25000,
                }
                row = build_and_export_oss_task(
                    task,
                    oss_meta=oss_meta,
                    oss_files=oss_file_list,
                    split=split,
                    split_component=f"{split_prefix}:cpp:{family}",
                    pair_id=pair["pair_id"],
                    pair_role=role,
                    features=[*(features or []), *(pair.get("features") or [])],
                    tier=5,
                    track=track,
                    benchmark=benchmark,
                    enable_handover=bool(pair.get("enable_handover", False)),
                    handover_summary=pair.get("handover_summary", ""),
                )
                pair_rows.append(row)
            verify_pair_divergence(pair_rows[0], pair_rows[1])
            rows.extend(pair_rows)
    return rows


# ---------------------------------------------------------------------------
# Wave 17A C++20 Training Builder (6 real OSS repos -> 24 tasks, 12 pairs)
# ---------------------------------------------------------------------------

def build_wave17a_cpp_tasks() -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. leethomason/tinyxml2 — XML catalog sync + HTTP overlay + atomic XML write
    xml_main = r"""#include "http_client.hpp"
#include "fs_store.hpp"
#include "policy.hpp"
#include "vendor/tinyxml2.h"

#include <iostream>
#include <sstream>
#include <string>

using namespace tinyxml2;

int main(int argc, char** argv) {
    RuntimePolicy pol = load_runtime_policy();
    std::string env_name = (argc > 1) ? argv[1] : pol.app_env;

    std::string local_xml = fs_read_text("config/services.xml");
    XMLDocument doc;
    if (doc.Parse(local_xml.c_str()) != XML_SUCCESS) {
        std::cerr << "invalid local xml\n";
        return 2;
    }

    int tries = 0;
    std::string auth = pol.api_token.empty() ? "" : ("Bearer " + pol.api_token);
    HttpResp resp = http_get_retry(pol.api_base, "/v1/xml-overrides?env=" + env_name, auth, pol.max_retries, tries);
    if (resp.status == 401) {
        HttpResp ref = http_request(pol.api_base, "POST", "/v1/auth/refresh", "", "{\"scope\":\"xml\"}");
        if (ref.status == 200) {
            auth = "Bearer " + ref.body;
            int t2 = 0;
            resp = http_get_retry(pol.api_base, "/v1/xml-overrides?env=" + env_name, auth, pol.max_retries, t2);
            tries += t2;
        }
    }

    int override_min_weight = 0;
    if (resp.status == 200) {
        XMLDocument ov;
        if (ov.Parse(resp.body.c_str()) == XML_SUCCESS) {
            if (auto* root = ov.FirstChildElement("override")) {
                root->QueryIntAttribute("min_weight", &override_min_weight);
            }
        }
    }

    int active = 0;
    int total_weight = 0;
    std::ostringstream out_xml;
    out_xml << "<active env=\"" << env_name << "\">\n";
    if (auto* catalog = doc.FirstChildElement("catalog")) {
        for (auto* node = catalog->FirstChildElement("node"); node; node = node->NextSiblingElement("node")) {
            const char* id = node->Attribute("id");
            int weight = 0;
            bool enabled = false;
            node->QueryIntAttribute("weight", &weight);
            node->QueryBoolAttribute("enabled", &enabled);
            if (enabled && weight >= override_min_weight) {
                active++;
                total_weight += weight;
                out_xml << "  <node id=\"" << (id ? id : "") << "\" weight=\"" << weight << "\"/>\n";
            }
        }
    }
    out_xml << "</active>\n";

    if (pol.strict_mode && active == 0) {
        fs_append_line("wal/xml.log", "EMPTY_ACTIVE");
        std::cerr << "strict mode: zero active nodes\n";
        return 6;
    }

    fs_write_atomic("out/active.xml", out_xml.str());
    fs_remove_if_exists("locks/xml.lock");
    std::cout << "TINYXML2_OK env=" << env_name << " active=" << active << " weight=" << total_weight << " tries=" << tries << "\n";
    return 0;
}
"""

    try:
        all_rows.extend(_run_cpp_repo_specs(
            "leethomason/tinyxml2",
            {"vendor/tinyxml2.h": "tinyxml2.h", "vendor/tinyxml2.cpp": "tinyxml2.cpp"},
            "w17a-cpp-tinyxml2-catalog",
            xml_main,
            [
                {
                    "pair_id": "w17a-cpp-tinyxml2-pair-retry-auth",
                    "features": ["tinyxml2", "http-retry", "auth-refresh", "lock-unlink"],
                    "a": {
                        "id": "w17a-cpp-tinyxml2-retry-a",
                        "argv": ["prod"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t1", "MAX_RETRIES": "3"},
                            "fs": {
                                "config/services.xml": "<catalog><node id=\"a\" weight=\"30\" enabled=\"true\"/><node id=\"b\" weight=\"80\" enabled=\"true\"/><node id=\"c\" weight=\"95\" enabled=\"false\"/></catalog>\n",
                                "locks/xml.lock": "1",
                            },
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/xml-overrides", "query": {"env": "prod"},
                                "headers": {"Authorization": "Bearer t1"},
                                "responses": [
                                    {"status": 503, "body": "busy"},
                                    {"status": 200, "responseHeaders": {"Content-Type": "application/xml"}, "body": "<override min_weight=\"50\"/>"},
                                ],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-cpp-tinyxml2-auth-b",
                        "argv": ["prod"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "expired", "MAX_RETRIES": "2"},
                            "fs": {
                                "config/services.xml": "<catalog><node id=\"a\" weight=\"30\" enabled=\"true\"/><node id=\"b\" weight=\"80\" enabled=\"true\"/><node id=\"c\" weight=\"95\" enabled=\"false\"/></catalog>\n",
                                "locks/xml.lock": "1",
                            },
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/xml-overrides", "query": {"env": "prod"}, "headers": {"Authorization": "Bearer expired"}, "status": 401, "body": "unauth"},
                            {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "fresh9"},
                            {"method": "GET", "path": "/v1/xml-overrides", "query": {"env": "prod"}, "headers": {"Authorization": "Bearer fresh9"}, "status": 200, "responseHeaders": {"Content-Type": "application/xml"}, "body": "<override min_weight=\"20\"/>"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-cpp-tinyxml2-pair-strict",
                    "enable_handover": True,
                    "handover_summary": "Parsed services.xml with TinyXML2 and retrieved min_weight override; evaluate active nodes under strict_mode.",
                    "features": ["strict-gate"],
                    "a": {
                        "id": "w17a-cpp-tinyxml2-strict-pass-c",
                        "argv": ["stage"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "STRICT_MODE": "1"},
                            "fs": {"config/services.xml": "<catalog><node id=\"x\" weight=\"60\" enabled=\"true\"/></catalog>\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/xml-overrides", "query": {"env": "stage"}, "status": 200, "responseHeaders": {"Content-Type": "application/xml"}, "body": "<override min_weight=\"50\"/>"},
                        ],
                    },
                    "b": {
                        "id": "w17a-cpp-tinyxml2-strict-fail-d",
                        "argv": ["stage"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "STRICT_MODE": "1"},
                            "fs": {"config/services.xml": "<catalog><node id=\"x\" weight=\"60\" enabled=\"true\"/></catalog>\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/xml-overrides", "query": {"env": "stage"}, "status": 200, "responseHeaders": {"Content-Type": "application/xml"}, "body": "<override min_weight=\"90\"/>"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["tinyxml2"],
        ))
    except Exception as exc:
        errors.append(f"cpp/tinyxml2: {exc}")

    # 2. ben-strasser/fast-cpp-csv-parser — CSV order ingestion + HTTP FX rate + atomic summary
    csv_main = r"""#define CSV_IO_NO_THREAD
#include "http_client.hpp"
#include "fs_store.hpp"
#include "policy.hpp"
#include "vendor/csv.h"

#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
    RuntimePolicy pol = load_runtime_policy();
    std::string currency = (argc > 1) ? argv[1] : "EUR";

    int tries = 0;
    HttpResp resp = http_get_retry(pol.api_base, "/v1/fx?ccy=" + currency, "", pol.max_retries, tries);
    if (resp.status != 200) {
        std::cerr << "fx unavailable status=" << resp.status << "\n";
        return 4;
    }
    int rate_bps = std::stoi(resp.body);

    io::CSVReader<3> in("data/orders.csv");
    in.read_header(io::ignore_extra_column, "sku", "qty", "unit_cents");
    std::string sku;
    int qty = 0;
    int unit_cents = 0;
    long long raw_total = 0;
    int rows = 0;
    while (in.read_row(sku, qty, unit_cents)) {
        raw_total += static_cast<long long>(qty) * unit_cents;
        rows++;
    }
    long long converted = (raw_total * rate_bps) / 10000;

    std::ostringstream out;
    out << "{\"ccy\":\"" << currency << "\",\"rows\":" << rows
        << ",\"raw_cents\":" << raw_total << ",\"converted_cents\":" << converted << "}\n";
    fs_write_atomic("out/settlement.json", out.str());
    fs_remove_if_exists("locks/fx.lock");

    HttpResp ack = http_request(pol.api_base, "POST", "/v1/settlements", "", out.str());
    std::cout << "CSV_SETTLE ccy=" << currency << " rows=" << rows << " converted=" << converted << " ack=" << ack.status << "\n";
    return 0;
}
"""

    try:
        all_rows.extend(_run_cpp_repo_specs(
            "ben-strasser/fast-cpp-csv-parser",
            {"vendor/csv.h": "csv.h"},
            "w17a-cpp-fastcsv-settlement",
            csv_main,
            [
                {
                    "pair_id": "w17a-cpp-csv-pair-fx",
                    "features": ["fast-csv", "http-retry", "http-post"],
                    "a": {
                        "id": "w17a-cpp-csv-eur-a",
                        "argv": ["EUR"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/orders.csv": "sku,qty,unit_cents\nA1,3,1500\nB2,2,2500\n", "locks/fx.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/fx", "query": {"ccy": "EUR"},
                                "responses": [{"status": 503, "body": "retry"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "9200"}],
                            },
                            {"method": "POST", "path": "/v1/settlements", "status": 201, "body": {"ok": True}},
                        ],
                    },
                    "b": {
                        "id": "w17a-cpp-csv-gbp-b",
                        "argv": ["GBP"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/orders.csv": "sku,qty,unit_cents\nA1,3,1500\nB2,2,2500\n", "locks/fx.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/fx", "query": {"ccy": "GBP"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "7900"},
                            {"method": "POST", "path": "/v1/settlements", "status": 201, "body": {"ok": True}},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-cpp-csv-pair-extra-cols",
                    "enable_handover": True,
                    "handover_summary": "Fetched FX rate in bps and parsed orders.csv via fast-cpp-csv-parser; finalize settlement JSON and POST ack.",
                    "features": ["fast-csv", "column-filtering"],
                    "a": {
                        "id": "w17a-cpp-csv-batch1-c",
                        "argv": ["JPY"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/orders.csv": "sku,note,qty,unit_cents\nK1,rush,4,500\nK2,std,1,1200\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/fx", "query": {"ccy": "JPY"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "15000"},
                            {"method": "POST", "path": "/v1/settlements", "status": 200, "body": {"ok": True}},
                        ],
                    },
                    "b": {
                        "id": "w17a-cpp-csv-batch2-d",
                        "argv": ["JPY"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/orders.csv": "sku,note,qty,unit_cents\nK1,rush,4,500\nK2,std,3,1200\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/fx", "query": {"ccy": "JPY"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "15000"},
                            {"method": "POST", "path": "/v1/settlements", "status": 200, "body": {"ok": True}},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["fast-cpp-csv-parser"],
        ))
    except Exception as exc:
        errors.append(f"cpp/fast-csv: {exc}")

    # 3. nlohmann/fifo_map — Deterministic insertion-order config merge + HTTP overrides
    fifo_main = r"""#include "http_client.hpp"
#include "fs_store.hpp"
#include "policy.hpp"
#include "vendor/fifo_map.hpp"

#include <iostream>
#include <sstream>
#include <string>

static void parse_kv(const std::string& text, nlohmann::fifo_map<std::string, std::string>& m) {
    std::istringstream ss(text);
    std::string line;
    while (std::getline(ss, line)) {
        if (line.empty() || line[0] == '#') continue;
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq);
        std::string v = line.substr(eq + 1);
        if (!v.empty() && v.back() == '\r') v.pop_back();
        m[k] = v;
    }
}

int main(int argc, char** argv) {
    RuntimePolicy pol = load_runtime_policy();
    std::string svc = (argc > 1) ? argv[1] : "api";

    nlohmann::fifo_map<std::string, std::string> cfg;
    parse_kv(fs_read_text("config/base.env"), cfg);

    int tries = 0;
    HttpResp resp = http_get_retry(pol.api_base, "/v1/env-patch?svc=" + svc, "", pol.max_retries, tries);
    if (resp.status == 200) {
        parse_kv(resp.body, cfg);
    }

    std::ostringstream out;
    for (const auto& kv : cfg) {
        out << kv.first << "=" << kv.second << "\n";
    }
    fs_write_atomic("out/merged.env", out.str());
    fs_append_line("wal/merge.log", svc + ":" + std::to_string(cfg.size()));
    std::cout << "FIFOMAP_OK svc=" << svc << " keys=" << cfg.size() << " tries=" << tries << "\n";
    return 0;
}
"""

    try:
        all_rows.extend(_run_cpp_repo_specs(
            "nlohmann/fifo_map",
            {"vendor/fifo_map.hpp": "src/fifo_map.hpp"},
            "w17a-cpp-fifomap-env-merge",
            fifo_main,
            [
                {
                    "pair_id": "w17a-cpp-fifo-pair-order",
                    "features": ["fifo-map", "insertion-order"],
                    "a": {
                        "id": "w17a-cpp-fifo-patch-a",
                        "argv": ["gateway"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/base.env": "Z_HOST=local\nA_PORT=8080\nM_LOG=info\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/env-patch", "query": {"svc": "gateway"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "A_PORT=9090\nB_TLS=1\n"},
                        ],
                    },
                    "b": {
                        "id": "w17a-cpp-fifo-nopatch-b",
                        "argv": ["gateway"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/base.env": "Z_HOST=local\nA_PORT=8080\nM_LOG=info\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/env-patch", "query": {"svc": "gateway"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "Z_HOST=prod.internal\n"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-cpp-fifo-pair-retry",
                    "features": ["http-retry"],
                    "a": {
                        "id": "w17a-cpp-fifo-retry-c",
                        "argv": ["worker"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/base.env": "K1=v1\nK2=v2\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/env-patch", "query": {"svc": "worker"},
                                "responses": [{"status": 429, "body": "slow"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "K3=v3\n"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-cpp-fifo-skip-d",
                        "argv": ["worker"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "1"},
                            "fs": {"config/base.env": "K1=v1\nK2=v2\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/env-patch", "query": {"svc": "worker"}, "status": 429, "body": "slow"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["nlohmann-fifo-map"],
        ))
    except Exception as exc:
        errors.append(f"cpp/fifo_map: {exc}")

    # 4. adishavit/argh — CLI flag parser + HTTP job trigger + lockfile cleanup
    argh_main = r"""#include "http_client.hpp"
#include "fs_store.hpp"
#include "policy.hpp"
#include "vendor/argh.h"

#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char* argv[]) {
    RuntimePolicy pol = load_runtime_policy();
    argh::parser cmdl;
    cmdl.add_params({"-q", "--queue", "-b", "--batch"});
    cmdl.parse(argc, argv);

    std::string queue = cmdl({"-q", "--queue"}, "default").str();
    int batch = 10;
    cmdl({"-b", "--batch"}, 10) >> batch;
    bool dry_run = cmdl[{"-d", "--dry-run"}];

    std::string pending = fs_read_text("data/queue.txt");
    int count = 0;
    std::istringstream ss(pending);
    std::string line;
    while (std::getline(ss, line)) {
        if (!line.empty()) count++;
    }
    int to_send = (count < batch) ? count : batch;

    int hook_status = 0;
    if (!dry_run) {
        std::string payload = "{\"queue\":\"" + queue + "\",\"count\":" + std::to_string(to_send) + "}";
        HttpResp resp = http_request(pol.api_base, "POST", "/v1/dispatch", "", payload);
        hook_status = resp.status;
        fs_remove_if_exists("locks/dispatch.lock");
    }
    std::ostringstream out;
    out << "queue=" << queue << "\nsent=" << (dry_run ? 0 : to_send) << "\ndry=" << (dry_run ? 1 : 0) << "\nstatus=" << hook_status << "\n";
    fs_write_atomic("out/dispatch.txt", out.str());
    std::cout << "ARGH_DISPATCH queue=" << queue << " sent=" << (dry_run ? 0 : to_send) << " dry=" << (dry_run ? 1 : 0) << " status=" << hook_status << "\n";
    return 0;
}
"""

    try:
        all_rows.extend(_run_cpp_repo_specs(
            "adishavit/argh",
            {"vendor/argh.h": "argh.h"},
            "w17a-cpp-argh-dispatcher",
            argh_main,
            [
                {
                    "pair_id": "w17a-cpp-argh-pair-dryrun",
                    "features": ["argh", "cli-flags", "http-post"],
                    "a": {
                        "id": "w17a-cpp-argh-live-a",
                        "argv": ["--queue", "emails", "--batch", "2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/queue.txt": "j1\nj2\nj3\n", "locks/dispatch.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "POST", "path": "/v1/dispatch", "status": 202, "body": {"queued": True}},
                        ],
                    },
                    "b": {
                        "id": "w17a-cpp-argh-dry-b",
                        "argv": ["--queue", "emails", "--batch", "2", "--dry-run"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/queue.txt": "j1\nj2\nj3\n", "locks/dispatch.lock": "1"},
                        },
                        "httpFixtures": [],
                    },
                },
                {
                    "pair_id": "w17a-cpp-argh-pair-batchcap",
                    "features": ["argh", "cli-flags"],
                    "a": {
                        "id": "w17a-cpp-argh-cap2-c",
                        "argv": ["-q", "sms", "-b", "2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/queue.txt": "m1\nm2\nm3\nm4\n"},
                        },
                        "httpFixtures": [
                            {"method": "POST", "path": "/v1/dispatch", "status": 200, "body": {"ok": True}},
                        ],
                    },
                    "b": {
                        "id": "w17a-cpp-argh-cap10-d",
                        "argv": ["-q", "sms", "-b", "10"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/queue.txt": "m1\nm2\nm3\nm4\n"},
                        },
                        "httpFixtures": [
                            {"method": "POST", "path": "/v1/dispatch", "status": 200, "body": {"ok": True}},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["adishavit-argh"],
        ))
    except Exception as exc:
        errors.append(f"cpp/argh: {exc}")

    # 5. tanakh/cmdline — Typed CLI parser + HTTP probe + WAL log
    cmdline_main = r"""#include "http_client.hpp"
#include "fs_store.hpp"
#include "policy.hpp"
#include "vendor/cmdline.h"

#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char* argv[]) {
    RuntimePolicy pol = load_runtime_policy();
    cmdline::parser p;
    p.add<std::string>("target", 't', "target service", false, "core");
    p.add<int>("threshold", 'm', "max errors", false, 5);
    p.add("strict", 's', "fail on threshold breach");
    if (!p.parse(argc, argv)) {
        std::cerr << p.error() << "\n";
        return 2;
    }

    std::string target = p.get<std::string>("target");
    int threshold = p.get<int>("threshold");
    bool strict = p.exist("strict") || pol.strict_mode;

    int tries = 0;
    HttpResp resp = http_get_retry(pol.api_base, "/v1/errors?svc=" + target, "", pol.max_retries, tries);
    int errs = (resp.status == 200) ? std::stoi(resp.body) : -1;
    std::string verdict = (errs < 0 || errs > threshold) ? "ALERT" : "OK";

    std::ostringstream out;
    out << "target=" << target << "\nerrs=" << errs << "\nthreshold=" << threshold << "\nverdict=" << verdict << "\n";
    fs_write_atomic("out/probe.txt", out.str());
    fs_append_line("wal/probes.log", target + ":" + verdict);
    std::cout << "CMDLINE_PROBE target=" << target << " errs=" << errs << " verdict=" << verdict << "\n";
    return (strict && verdict == "ALERT") ? 8 : 0;
}
"""

    try:
        all_rows.extend(_run_cpp_repo_specs(
            "tanakh/cmdline",
            {"vendor/cmdline.h": "cmdline.h"},
            "w17a-cpp-cmdline-probe",
            cmdline_main,
            [
                {
                    "pair_id": "w17a-cpp-cmdline-pair-threshold",
                    "features": ["cmdline", "strict-gate"],
                    "a": {
                        "id": "w17a-cpp-cmdline-ok-a",
                        "argv": ["--target", "auth", "--threshold", "10", "--strict"],
                        "initialWorld": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {}},
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/errors", "query": {"svc": "auth"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "4"},
                        ],
                    },
                    "b": {
                        "id": "w17a-cpp-cmdline-alert-b",
                        "argv": ["--target", "auth", "--threshold", "3", "--strict"],
                        "initialWorld": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {}},
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/errors", "query": {"svc": "auth"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "4"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-cpp-cmdline-pair-retry",
                    "features": ["cmdline", "http-retry"],
                    "a": {
                        "id": "w17a-cpp-cmdline-retry-c",
                        "argv": ["-t", "db", "-m", "2"],
                        "initialWorld": {"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}, "fs": {}},
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/errors", "query": {"svc": "db"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "1"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-cpp-cmdline-fail-d",
                        "argv": ["-t", "db", "-m", "2"],
                        "initialWorld": {"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "1"}, "fs": {}},
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/errors", "query": {"svc": "db"}, "status": 503, "body": "wait"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["tanakh-cmdline"],
        ))
    except Exception as exc:
        errors.append(f"cpp/cmdline: {exc}")

    # 6. p-ranav/glob — Real filesystem globbing on sandbox dir tree + HTTP manifest report
    glob_main = r"""#include "http_client.hpp"
#include "fs_store.hpp"
#include "policy.hpp"
#include "glob/glob.h"

#include <algorithm>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    RuntimePolicy pol = load_runtime_policy();
    std::string pattern = (argc > 1) ? argv[1] : "data/*.log";

    auto matches = glob::glob(pattern);
    std::vector<std::string> paths;
    for (const auto& p : matches) {
        paths.push_back(p.generic_string());
    }
    std::sort(paths.begin(), paths.end());

    std::ostringstream out;
    size_t total_bytes = 0;
    for (const auto& p : paths) {
        std::string text = fs_read_text(p);
        total_bytes += text.size();
        out << p << ":" << text.size() << "\n";
    }
    fs_write_atomic("out/manifest.txt", out.str());

    std::string payload = "{\"pattern\":\"" + pattern + "\",\"files\":" + std::to_string(paths.size())
        + ",\"bytes\":" + std::to_string(total_bytes) + "}";
    HttpResp ack = http_request(pol.api_base, "POST", "/v1/scan", "", payload);
    std::cout << "GLOB_SCAN files=" << paths.size() << " bytes=" << total_bytes << " ack=" << ack.status << "\n";
    return 0;
}
"""

    try:
        all_rows.extend(_run_cpp_repo_specs(
            "p-ranav/glob",
            {"include/glob/glob.h": "include/glob/glob.h", "source/glob.cpp": "source/glob.cpp"},
            "w17a-cpp-glob-scanner",
            glob_main,
            [
                {
                    "pair_id": "w17a-cpp-glob-pair-pattern",
                    "features": ["glob", "sandbox-scan", "http-post"],
                    "a": {
                        "id": "w17a-cpp-glob-logs-a",
                        "argv": ["data/*.log"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/app.log": "ok\n", "data/err.log": "fail\n", "data/readme.txt": "ignore\n"},
                        },
                        "httpFixtures": [
                            {"method": "POST", "path": "/v1/scan", "status": 200, "body": {"ok": True}},
                        ],
                    },
                    "b": {
                        "id": "w17a-cpp-glob-txt-b",
                        "argv": ["data/*.txt"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/app.log": "ok\n", "data/err.log": "fail\n", "data/readme.txt": "ignore\n"},
                        },
                        "httpFixtures": [
                            {"method": "POST", "path": "/v1/scan", "status": 200, "body": {"ok": True}},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-cpp-glob-pair-prefix",
                    "features": ["glob", "sandbox-scan"],
                    "a": {
                        "id": "w17a-cpp-glob-eu-c",
                        "argv": ["data/eu-*.cfg"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/eu-1.cfg": "a=1", "data/eu-2.cfg": "b=22", "data/us-1.cfg": "c=333"},
                        },
                        "httpFixtures": [
                            {"method": "POST", "path": "/v1/scan", "status": 202, "body": {"ok": True}},
                        ],
                    },
                    "b": {
                        "id": "w17a-cpp-glob-us-d",
                        "argv": ["data/us-*.cfg"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/eu-1.cfg": "a=1", "data/eu-2.cfg": "b=22", "data/us-1.cfg": "c=333"},
                        },
                        "httpFixtures": [
                            {"method": "POST", "path": "/v1/scan", "status": 202, "body": {"ok": True}},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["pranav-glob"],
        ))
    except Exception as exc:
        errors.append(f"cpp/glob: {exc}")

    if errors:
        print(f"[wave17a-cpp] warnings/errors: {errors}", file=sys.stderr)
    return all_rows


# ---------------------------------------------------------------------------
# RealPolyglotBench v2 Part 1 (`cpp-messy-io`, 3 DISJOINT OSS repos -> 10 tasks)
# ---------------------------------------------------------------------------

def build_bench_v2_cpp_tasks() -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. Tessil/ordered-map — Ordered WAL compaction + HTTP delta merge (4 tasks, 2 pairs)
    omap_main = r"""#include "http_client.hpp"
#include "fs_store.hpp"
#include "policy.hpp"
#include "tsl/ordered_map.h"

#include <iostream>
#include <sstream>
#include <string>

static void apply_ops(tsl::ordered_map<std::string, int>& m, const std::string& text) {
    std::istringstream ss(text);
    std::string op, k;
    int v = 0;
    while (ss >> op >> k) {
        if (op == "DEL") {
            m.erase(k);
        } else if (op == "SET" && (ss >> v)) {
            m[k] = v;
        } else if (op == "ADD" && (ss >> v)) {
            m[k] = m[k] + v;
        }
    }
}

int main(int argc, char** argv) {
    RuntimePolicy pol = load_runtime_policy();
    std::string bucket = (argc > 1) ? argv[1] : "b0";

    tsl::ordered_map<std::string, int> store;
    apply_ops(store, fs_read_text("wal/ops.txt"));

    int tries = 0;
    HttpResp resp = http_get_retry(pol.api_base, "/v1/bucket-ops?b=" + bucket, "", pol.max_retries, tries);
    if (resp.status == 200) {
        apply_ops(store, resp.body);
    }

    std::ostringstream out;
    int sum = 0;
    for (const auto& kv : store) {
        out << kv.first << "=" << kv.second << "\n";
        sum += kv.second;
    }
    fs_write_atomic("out/ordered.kv", out.str());
    fs_remove_if_exists("locks/omap.lock");
    std::cout << "ORDERED_MAP bucket=" << bucket << " size=" << store.size() << " sum=" << sum << "\n";
    return 0;
}
"""

    try:
        all_rows.extend(_run_cpp_repo_specs(
            "Tessil/ordered-map",
            {"include/tsl/ordered_hash.h": "include/tsl/ordered_hash.h", "include/tsl/ordered_map.h": "include/tsl/ordered_map.h"},
            "rpbv2-cpp-ordered-map",
            omap_main,
            [
                {
                    "pair_id": "rpbv2-cpp-omap-pair-erase",
                    "features": ["ordered-map", "wal-compaction", "lock-unlink"],
                    "a": {
                        "id": "rpbv2-cpp-omap-add-a",
                        "argv": ["b1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"wal/ops.txt": "SET z 10\nSET a 20\nSET m 30\n", "locks/omap.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/bucket-ops", "query": {"b": "b1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "ADD a 5\nSET c 40\n"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-cpp-omap-del-b",
                        "argv": ["b1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"wal/ops.txt": "SET z 10\nSET a 20\nSET m 30\n", "locks/omap.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/bucket-ops", "query": {"b": "b1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "DEL a\nSET c 40\n"},
                        ],
                    },
                },
                {
                    "pair_id": "rpbv2-cpp-omap-pair-retry",
                    "enable_handover": True,
                    "handover_summary": "Loaded Tessil/ordered-map WAL ops and fetched bucket deltas; emit insertion-order snapshot.",
                    "features": ["http-retry"],
                    "a": {
                        "id": "rpbv2-cpp-omap-retry-c",
                        "argv": ["b2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"wal/ops.txt": "SET k1 50\nSET k2 15\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/bucket-ops", "query": {"b": "b2"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "ADD k2 35\n"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "rpbv2-cpp-omap-offline-d",
                        "argv": ["b2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "1"},
                            "fs": {"wal/ops.txt": "SET k1 50\nSET k2 15\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/bucket-ops", "query": {"b": "b2"}, "status": 503, "body": "wait"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            track="cpp-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["tessil-ordered-map"],
        ))
    except Exception as exc:
        errors.append(f"bench-cpp/ordered-map: {exc}")

    # 2. jarro2783/cxxopts — CLI option parsing + HTTP auth refresh + atomic report (4 tasks, 2 pairs)
    cxxopts_main = r"""#include "http_client.hpp"
#include "fs_store.hpp"
#include "policy.hpp"
#include "cxxopts.hpp"

#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
    RuntimePolicy pol = load_runtime_policy();
    cxxopts::Options options("syncer", "Config sync tool");
    options.add_options()
        ("n,namespace", "Namespace", cxxopts::value<std::string>()->default_value("prod"))
        ("l,limit", "Max items", cxxopts::value<int>()->default_value("5"))
        ("c,commit", "Commit webhook", cxxopts::value<bool>()->default_value("false"));
    auto res = options.parse(argc, argv);

    std::string ns = res["namespace"].as<std::string>();
    int limit = res["limit"].as<int>();
    bool commit = res["commit"].as<bool>();

    std::string auth = pol.api_token.empty() ? "" : ("Bearer " + pol.api_token);
    int tries = 0;
    HttpResp r = http_get_retry(pol.api_base, "/v1/ns?name=" + ns + "&limit=" + std::to_string(limit), auth, pol.max_retries, tries);
    if (r.status == 401) {
        HttpResp ref = http_request(pol.api_base, "POST", "/v1/auth/refresh", "", "{\"ns\":\"" + ns + "\"}");
        if (ref.status == 200) {
            auth = "Bearer " + ref.body;
            int t2 = 0;
            r = http_get_retry(pol.api_base, "/v1/ns?name=" + ns + "&limit=" + std::to_string(limit), auth, pol.max_retries, t2);
            tries += t2;
        }
    }
    if (r.status != 200) {
        std::cerr << "ns fetch failed " << r.status << "\n";
        return 4;
    }

    fs_write_atomic("out/ns.txt", ns + ":" + r.body + "\n");
    int ack_status = 0;
    if (commit) {
        HttpResp ack = http_request(pol.api_base, "POST", "/v1/ns/commit", auth, r.body);
        ack_status = ack.status;
        fs_remove_if_exists("locks/ns.lock");
    }
    std::cout << "CXXOPTS_SYNC ns=" << ns << " limit=" << limit << " ack=" << ack_status << " tries=" << tries << "\n";
    return 0;
}
"""

    try:
        all_rows.extend(_run_cpp_repo_specs(
            "jarro2783/cxxopts",
            {"include/cxxopts.hpp": "include/cxxopts.hpp"},
            "rpbv2-cpp-cxxopts-sync",
            cxxopts_main,
            [
                {
                    "pair_id": "rpbv2-cpp-cxxopts-pair-auth-commit",
                    "features": ["cxxopts", "auth-refresh", "http-post"],
                    "a": {
                        "id": "rpbv2-cpp-cxxopts-commit-a",
                        "argv": ["-n", "payments", "-l", "3", "-c"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "stale"},
                            "fs": {"locks/ns.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/ns", "query": {"name": "payments", "limit": "3"}, "headers": {"Authorization": "Bearer stale"}, "status": 401, "body": "expired"},
                            {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "tok-new"},
                            {"method": "GET", "path": "/v1/ns", "query": {"name": "payments", "limit": "3"}, "headers": {"Authorization": "Bearer tok-new"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "p1,p2,p3"},
                            {"method": "POST", "path": "/v1/ns/commit", "headers": {"Authorization": "Bearer tok-new"}, "status": 200, "body": "committed"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-cpp-cxxopts-readonly-b",
                        "argv": ["-n", "payments", "-l", "3"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "tok-new"},
                            "fs": {"locks/ns.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/ns", "query": {"name": "payments", "limit": "3"}, "headers": {"Authorization": "Bearer tok-new"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "p1,p2,p3"},
                        ],
                    },
                },
                {
                    "pair_id": "rpbv2-cpp-cxxopts-pair-limit",
                    "features": ["cxxopts", "cli-flags"],
                    "a": {
                        "id": "rpbv2-cpp-cxxopts-lim2-c",
                        "argv": ["--namespace", "orders", "--limit", "2"],
                        "initialWorld": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {}},
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/ns", "query": {"name": "orders", "limit": "2"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "o1,o2"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-cpp-cxxopts-lim5-d",
                        "argv": ["--namespace", "orders", "--limit", "5"],
                        "initialWorld": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {}},
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/ns", "query": {"name": "orders", "limit": "5"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "o1,o2,o3,o4,o5"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            track="cpp-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["jarro2783-cxxopts"],
        ))
    except Exception as exc:
        errors.append(f"bench-cpp/cxxopts: {exc}")

    # 3. Neargye/magic_enum — Compile-time enum reflection state transitions + HTTP + WAL (2 tasks, 1 pair)
    enum_main = r"""#include "http_client.hpp"
#include "fs_store.hpp"
#include "policy.hpp"
#include "magic_enum/magic_enum.hpp"

#include <iostream>
#include <string>

enum class Phase { INIT, STAGING, CANARY, LIVE, ROLLBACK };

int main(int argc, char** argv) {
    RuntimePolicy pol = load_runtime_policy();
    std::string release = (argc > 1) ? argv[1] : "rel-1";

    std::string cur_raw = fs_read_text("config/phase.txt");
    while (!cur_raw.empty() && (cur_raw.back() == '\n' || cur_raw.back() == '\r')) cur_raw.pop_back();
    auto cur_opt = magic_enum::enum_cast<Phase>(cur_raw);
    if (!cur_opt.has_value()) {
        std::cerr << "invalid phase\n";
        return 2;
    }

    int tries = 0;
    HttpResp resp = http_get_retry(pol.api_base, "/v1/promote?rel=" + release, "", pol.max_retries, tries);
    auto next_opt = magic_enum::enum_cast<Phase>(resp.body);
    Phase final_phase = next_opt.has_value() ? next_opt.value() : Phase::ROLLBACK;

    std::string final_name(magic_enum::enum_name(final_phase));
    fs_write_atomic("out/phase.txt", final_name + "\n");
    fs_append_line("wal/transitions.log", cur_raw + "->" + final_name);
    std::cout << "MAGIC_ENUM rel=" << release << " from=" << cur_raw << " to=" << final_name
              << " ordinal=" << static_cast<int>(final_phase) << "\n";
    return (final_phase == Phase::ROLLBACK && pol.strict_mode) ? 9 : 0;
}
"""

    try:
        all_rows.extend(_run_cpp_repo_specs(
            "Neargye/magic_enum",
            {"include/magic_enum/magic_enum.hpp": "include/magic_enum/magic_enum.hpp"},
            "rpbv2-cpp-magic-enum-fsm",
            enum_main,
            [
                {
                    "pair_id": "rpbv2-cpp-magic-enum-pair-promote",
                    "features": ["magic-enum", "reflection", "wal-append"],
                    "a": {
                        "id": "rpbv2-cpp-magic-enum-live-a",
                        "argv": ["rel-42"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "STRICT_MODE": "1"},
                            "fs": {"config/phase.txt": "CANARY\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/promote", "query": {"rel": "rel-42"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "LIVE"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-cpp-magic-enum-rollback-b",
                        "argv": ["rel-42"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "STRICT_MODE": "1"},
                            "fs": {"config/phase.txt": "CANARY\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/promote", "query": {"rel": "rel-42"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "UNKNOWN_STATE"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            track="cpp-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["neargye-magic-enum"],
        ))
    except Exception as exc:
        errors.append(f"bench-cpp/magic_enum: {exc}")

    if errors:
        print(f"[bench-v2-cpp] warnings/errors: {errors}", file=sys.stderr)
    return all_rows
