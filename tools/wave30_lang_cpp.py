#!/usr/bin/env python3
"""Wave 30 C++ Multi-File Real-OSS Task Builder (50 train + 10 eval = 60 rows).

10 brand-new MIT/BSD/ISC/Zlib pure-stdlib C++17/20 repositories compiled natively with `g++`:
  Train (5 repos x 5 Track A + 5 Track B = 50 rows):
    1. pulzed/mINI                 (real filesystem INI parser/writer/generator)
    2. kainjow/Mustache            (Mustache template engine: sections, inverted, partials, HTML escaping)
    3. mapbox/earcut.hpp           (2D polygon & hole triangulation with winding & area checks)
    4. rigtorp/HashMap             (open-addressing linear-probing HashMap with backshift deletion)
    5. martinmoene/ring-span-lite  (bounded circular ring_span buffer & popper policies)

  Eval (5 repos x 1 Track A + 1 Track B = 10 rows):
    6. rigtorp/SPSCQueue           (lock-free single-producer single-consumer queue)
    7. progschj/ThreadPool         (multi-threaded C++ ThreadPool with std::future)
    8. Neargye/scope_guard         (RAII scope_exit / scope_fail / scope_success)
    9. tcbrindle/span              (C++20 span views: subspan, first, last, as_bytes)
   10. cameron314/readerwriterqueue (blocking SPSC circular buffer with atomicops)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from wave30_common import (  # noqa: E402
    build_track_a_row,
    build_track_b_row,
    read_repo_file,
)


def _load_cpp(repo: str, files_map: list[tuple[str, str]]) -> tuple[dict[str, str], list[str]]:
    ws: dict[str, str] = {}
    oss_files: list[str] = []
    for src_rel, dst_rel in files_map:
        ws[dst_rel] = read_repo_file("cpp", repo, src_rel)
        oss_files.append(src_rel)
    return ws, oss_files


# ---------------------------------------------------------------------------
# 1. pulzed/mINI (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_mini(split: str) -> list[dict[str, Any]]:
    repo = "pulzed/mINI"
    base_ws, oss_files = _load_cpp(repo, [("src/mini/ini.h", "include/mini/ini.h")])
    cfg = {"entry": "main.cpp", "cpp_sources": ["main.cpp"], "cpp_include_dirs": ["include"], "cpp_std": "c++17"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "read_and_query_ini",
            "Read data/config.ini using mINI::INIFile, query sections/keys case-insensitively, and output JSON summary.",
            "[server]\nhost = 127.0.0.1\nport = 8080\n\n[db]\nname = analytics\npool = 16\n",
            '''#include <iostream>
#include "mini/ini.h"

int main() {
    mINI::INIFile file("data/config.ini");
    mINI::INIStructure ini;
    bool ok = file.read(ini);
    std::cout << "{\\"exit_code\\":0,\\"read_ok\\":" << (ok ? "true" : "false")
              << ",\\"sections\\":" << ini.size()
              << ",\\"host\\":\\"" << ini["SERVER"]["HOST"] << "\\""
              << ",\\"port\\":\\"" << ini["server"]["port"] << "\\""
              << ",\\"has_db_pool\\":" << (ini["db"].has("POOL") ? "true" : "false")
              << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `read_ok` (bool), `sections` (int), `host` (string), `port` (string), `has_db_pool` (bool).',
        ),
        (
            "mutate_and_write_roundtrip",
            "Read data/app.ini, update a value, remove a key, write to data/out.ini, reload, and verify persisted state.",
            "[app]\nmode = dev\ndebug = true\nworkers = 2\n",
            '''#include <iostream>
#include "mini/ini.h"

int main() {
    mINI::INIFile fIn("data/app.ini");
    mINI::INIStructure ini;
    fIn.read(ini);
    ini["app"]["mode"] = "prod";
    bool removed = ini["app"].remove("debug");
    ini["app"]["workers"] = "8";
    mINI::INIFile fOut("data/out.ini");
    fOut.generate(ini, true);

    mINI::INIStructure reloaded;
    fOut.read(reloaded);
    std::cout << "{\\"exit_code\\":0,\\"removed\\":" << (removed ? "true" : "false")
              << ",\\"mode\\":\\"" << reloaded["app"]["mode"] << "\\""
              << ",\\"has_debug\\":" << (reloaded["app"].has("debug") ? "true" : "false")
              << ",\\"workers\\":\\"" << reloaded["app"]["workers"] << "\\""
              << ",\\"key_count\\":" << reloaded["app"].size() << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `removed` (bool), `mode` (string), `has_debug` (bool), `workers` (string), `key_count` (int).',
        ),
        (
            "remove_section_and_order",
            "Load multi-section INI, remove the middle section, and emit remaining section names in insertion order.",
            "[alpha]\nk=1\n[beta]\nk=2\n[gamma]\nk=3\n[delta]\nk=4\n",
            '''#include <iostream>
#include <vector>
#include "mini/ini.h"

int main() {
    mINI::INIFile f("data/secs.ini");
    mINI::INIStructure ini;
    f.read(ini);
    ini.remove("beta");
    std::cout << "{\\"exit_code\\":0,\\"remaining\\":[";
    bool first = true;
    for (auto const& it : ini) {
        if (!first) std::cout << ",";
        first = false;
        std::cout << "\\"" << it.first << "\\"";
    }
    std::cout << "],\\"gamma_k\\":\\"" << ini["gamma"]["k"] << "\\"}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `remaining` (list of 3 section names), `gamma_k` (string).',
        ),
        (
            "comments_and_whitespace_trim",
            "Parse an INI file with comments (`;`), blank lines, and extra whitespace around keys/values.",
            "; header comment\n\n[  cache  ]\n  ttl  =   120  \n; inline ignored\n  prefix =  v1_  \n",
            '''#include <iostream>
#include "mini/ini.h"

int main() {
    mINI::INIFile f("data/ws.ini");
    mINI::INIStructure ini;
    f.read(ini);
    std::cout << "{\\"exit_code\\":0,\\"has_cache\\":" << (ini.has("cache") ? "true" : "false")
              << ",\\"ttl\\":\\"" << ini["cache"]["ttl"] << "\\""
              << ",\\"prefix\\":\\"" << ini["cache"]["prefix"] << "\\""
              << ",\\"size\\":" << ini["cache"].size() << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `has_cache` (bool), `ttl` (string), `prefix` (string), `size` (int).',
        ),
        (
            "update_preserving_file",
            "Use `INIFile::write(ini)` to update keys in-place in data/edit.ini while preserving existing comments and structure.",
            "; keep me\n[net]\ntimeout = 10\nretries = 1\n",
            '''#include <fstream>
#include <iostream>
#include <sstream>
#include "mini/ini.h"

int main() {
    mINI::INIFile f("data/edit.ini");
    mINI::INIStructure ini;
    f.read(ini);
    ini["net"]["timeout"] = "30";
    ini["net"]["tls"] = "on";
    f.write(ini);
    std::ifstream ifs("data/edit.ini");
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string body = ss.str();
    mINI::INIStructure check;
    f.read(check);
    std::cout << "{\\"exit_code\\":0,\\"kept_comment\\":" << (body.find("; keep me") != std::string::npos ? "true" : "false")
              << ",\\"timeout\\":\\"" << check["net"]["timeout"] << "\\""
              << ",\\"retries\\":\\"" << check["net"]["retries"] << "\\""
              << ",\\"tls\\":\\"" << check["net"]["tls"] << "\\"}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `kept_comment` (bool), `timeout` (string), `retries` (string), `tls` (string).',
        ),
    ]

    data_files = ["data/config.ini", "data/app.ini", "data/secs.ini", "data/ws.ini", "data/edit.ini"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["main.cpp"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-cpp-exec-mini-{idx:02d}-{slug}",
                split=split,
                language="cpp",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "trim_right_offbyone",
            "include/mini/ini.h",
            "str.erase(str.find_last_not_of(whitespaceDelimiters) + 1);",
            "str.erase(str.find_last_not_of(whitespaceDelimiters));",
            "INIStringUtil::trim omitted `+ 1`, truncating the last non-whitespace character of every trimmed string.",
            '''#include <iostream>
#include "mini/ini.h"
int main() {
    mINI::INIStructure ini;
    ini["sec"]["key"] = "val";
    if (ini.begin()->first != "sec" || ini["sec"].begin()->first != "key") {
        std::cerr << "FAIL: section=" << ini.begin()->first << " key=" << ini["sec"].begin()->first << "\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "has_inverted",
            "include/mini/ini.h",
            "return (dataIndexMap.count(key) == 1);",
            "return (dataIndexMap.count(key) == 0);",
            "INIMap::has checked `count(key) == 0` instead of `== 1`, returning false for existing keys.",
            '''#include <iostream>
#include "mini/ini.h"
int main() {
    mINI::INIStructure ini;
    ini["app"]["host"] = "localhost";
    if (!ini.has("app") || !ini["app"].has("host") || ini["app"].has("missing")) {
        std::cerr << "FAIL: has() inverted\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "remove_reindex_skip",
            "include/mini/ini.h",
            "if (vi > index)\n\t\t\t\t\t{\n\t\t\t\t\t\tvi--;\n\t\t\t\t\t}",
            "if (vi > index)\n\t\t\t\t\t{\n\t\t\t\t\t\tvi++;\n\t\t\t\t\t}",
            "INIMap::remove incremented `vi++` instead of decrementing `vi--` when shifting subsequent indices after erase.",
            '''#include <iostream>
#include "mini/ini.h"
int main() {
    mINI::INIStructure ini;
    ini["s"]["a"] = "1";
    ini["s"]["b"] = "2";
    ini["s"]["c"] = "3";
    ini["s"].remove("a");
    if (ini["s"]["b"] != "2" || ini["s"]["c"] != "3") {
        std::cerr << "FAIL: post-remove index corrupted\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "clear_index_map",
            "include/mini/ini.h",
            "void clear()\n\t\t{\n\t\t\tdata.clear();\n\t\t\tdataIndexMap.clear();\n\t\t}",
            "void clear()\n\t\t{\n\t\t\tdata.clear();\n\t\t}",
            "INIMap::clear cleared `data` but forgot `dataIndexMap.clear()`, leaving `has()` returning true for cleared keys.",
            '''#include <iostream>
#include "mini/ini.h"
int main() {
    mINI::INIStructure ini;
    ini["s"]["a"] = "1";
    ini["s"].clear();
    if (ini["s"].has("a") || ini["s"].size() != 0) {
        std::cerr << "FAIL: has(a) still true after clear\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "tolower_uppercase",
            "include/mini/ini.h",
            "return static_cast<char>(std::tolower(c));",
            "return static_cast<char>(std::toupper(c));",
            "INIStringUtil::toLower called `std::toupper` instead of `std::tolower`.",
            '''#include <iostream>
#include "mini/ini.h"
int main() {
    mINI::INIStructure ini;
    ini["App"]["Host"] = "127.0.0.1";
    for (auto const& s : ini) {
        if (s.first != "app") {
            std::cerr << "FAIL: section stored as " << s.first << " want app\\n";
            return 1;
        }
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["main.cpp"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-cpp-bugfix-mini-{idx:02d}-{slug}",
                split=split,
                language="cpp",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["main.cpp"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 2. kainjow/Mustache (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_mustache(split: str) -> list[dict[str, Any]]:
    repo = "kainjow/Mustache"
    base_ws, oss_files = _load_cpp(repo, [("mustache.hpp", "include/mustache.hpp")])
    cfg = {"entry": "main.cpp", "cpp_sources": ["main.cpp"], "cpp_include_dirs": ["include"], "cpp_std": "c++17"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "escape_vs_unescaped",
            "Render a Mustache template from data/tpl.mustache exercising HTML escaping (`{{x}}`) vs triple-mustache raw (`{{{x}}}`).",
            "esc={{val}}|raw={{{val}}}",
            '''#include <fstream>
#include <iostream>
#include <sstream>
#include "mustache.hpp"

int main() {
    std::ifstream ifs("data/tpl.mustache");
    std::stringstream ss;
    ss << ifs.rdbuf();
    kainjow::mustache::mustache tmpl(ss.str());
    kainjow::mustache::data ctx;
    ctx.set("val", "<b>a & b</b>");
    std::string rendered = tmpl.render(ctx);
    std::cout << "{\\"exit_code\\":0,\\"valid\\":" << (tmpl.is_valid() ? "true" : "false")
              << ",\\"rendered\\":\\"" << rendered << "\\"}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `valid` (bool), `rendered` (string).',
        ),
        (
            "list_section_render",
            "Render a list section and inverted section from data/list.mustache across populated and empty data lists.",
            "{{#items}}[{{name}}:{{qty}}]{{/items}}{{^items}}EMPTY{{/items}}",
            '''#include <fstream>
#include <iostream>
#include <sstream>
#include "mustache.hpp"

int main() {
    std::ifstream ifs("data/list.mustache");
    std::stringstream ss;
    ss << ifs.rdbuf();
    kainjow::mustache::mustache tmpl(ss.str());
    kainjow::mustache::data list{kainjow::mustache::data::type::list};
    for (auto [n, q] : std::vector<std::pair<std::string,std::string>>{{"pen","2"},{"book","5"}}) {
        kainjow::mustache::data row;
        row.set("name", n);
        row.set("qty", q);
        list.push_back(row);
    }
    kainjow::mustache::data ctx1, ctx2;
    ctx1.set("items", list);
    ctx2.set("items", kainjow::mustache::data{kainjow::mustache::data::type::list});
    std::cout << "{\\"exit_code\\":0,\\"filled\\":\\"" << tmpl.render(ctx1)
              << "\\",\\"empty\\":\\"" << tmpl.render(ctx2) << "\\"}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `filled` (string), `empty` (string).',
        ),
        (
            "partials_and_comments",
            "Render a Mustache template with partials (`{{>item}}`) and ignored comments (`{{!ignored}}`).",
            "{{!header}}List: {{#xs}}{{>item}};{{/xs}}",
            '''#include <fstream>
#include <iostream>
#include <sstream>
#include "mustache.hpp"

int main() {
    std::ifstream ifs("data/p.mustache");
    std::stringstream ss;
    ss << ifs.rdbuf();
    kainjow::mustache::mustache tmpl(ss.str());
    kainjow::mustache::data ctx;
    ctx.set("item", kainjow::mustache::partial([]() { return "({{v}})"; }));
    kainjow::mustache::data xs{kainjow::mustache::data::type::list};
    for (auto s : {"x", "y", "z"}) {
        kainjow::mustache::data d;
        d.set("v", s);
        xs.push_back(d);
    }
    ctx.set("xs", xs);
    std::cout << "{\\"exit_code\\":0,\\"rendered\\":\\"" << tmpl.render(ctx) << "\\"}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `rendered` (string).',
        ),
        (
            "lambda_transform",
            "Render a Mustache section backed by a C++ lambda that uppercases the section text.",
            "{{#shout}}hello {{who}}{{/shout}}",
            '''#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include "mustache.hpp"

int main() {
    std::ifstream ifs("data/lam.mustache");
    std::stringstream ss;
    ss << ifs.rdbuf();
    kainjow::mustache::mustache tmpl(ss.str());
    kainjow::mustache::data ctx;
    ctx.set("who", "world");
    ctx.set("shout", kainjow::mustache::lambda2{[](const std::string& text, const kainjow::mustache::renderer& r) {
        std::string s = r(text);
        std::transform(s.begin(), s.end(), s.begin(), ::toupper);
        return s + "!";
    }});
    std::cout << "{\\"exit_code\\":0,\\"rendered\\":\\"" << tmpl.render(ctx) << "\\"}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `rendered` (string).',
        ),
        (
            "boolean_and_custom_delim",
            "Switch delimiters with `{{=<% %>=}}` and evaluate truthy/falsy sections.",
            "{{=<% %>=}}<%#ok%>YES<%/ok%><%^ok%>NO<%/ok%>:<%name%>",
            '''#include <fstream>
#include <iostream>
#include <sstream>
#include "mustache.hpp"

int main() {
    std::ifstream ifs("data/delim.mustache");
    std::stringstream ss;
    ss << ifs.rdbuf();
    kainjow::mustache::mustache tmpl(ss.str());
    kainjow::mustache::data c1, c2;
    c1.set("ok", true); c1.set("name", "alpha");
    c2.set("ok", false); c2.set("name", "beta");
    std::cout << "{\\"exit_code\\":0,\\"t\\":\\"" << tmpl.render(c1)
              << "\\",\\"f\\":\\"" << tmpl.render(c2) << "\\"}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `t` (string), `f` (string).',
        ),
    ]

    data_files = ["data/tpl.mustache", "data/list.mustache", "data/p.mustache", "data/lam.mustache", "data/delim.mustache"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["main.cpp"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-cpp-exec-mustache-{idx:02d}-{slug}",
                split=split,
                language="cpp",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "html_escape_lt",
            "include/mustache.hpp",
            "case '<':\n                ret.append({'&','l','t',';'});",
            "case '<':\n                ret.append({'&','g','t',';'});",
            "html_escape escaped `'<'` as `&gt;` instead of `&lt;`.",
            '''#include <iostream>
#include "mustache.hpp"
int main() {
    kainjow::mustache::mustache t("{{x}}");
    kainjow::mustache::data d; d.set("x", "a<b");
    if (t.render(d) != "a&lt;b") {
        std::cerr << "FAIL: got " << t.render(d) << "\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "html_escape_amp",
            "include/mustache.hpp",
            "case '&':\n                ret.append({'&','a','m','p',';'});",
            "case '&':\n                ret.append({'&'});",
            "html_escape left `'&'` unescaped instead of emitting `&amp;`.",
            '''#include <iostream>
#include "mustache.hpp"
int main() {
    kainjow::mustache::mustache t("{{x}}");
    kainjow::mustache::data d; d.set("x", "a&b");
    if (t.render(d) != "a&amp;b") {
        std::cerr << "FAIL: got " << t.render(d) << "\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "is_true_swapped",
            "include/mustache.hpp",
            "bool is_true() const {\n        return type_ == type::bool_true;\n    }",
            "bool is_true() const {\n        return type_ == type::bool_false;\n    }",
            "basic_data::is_true checked `type::bool_false` instead of `type::bool_true`.",
            '''#include <iostream>
#include "mustache.hpp"
int main() {
    kainjow::mustache::data d;
    d.set("flag", true);
    if (!d.get("flag")->is_true()) {
        std::cerr << "FAIL: is_true() returned false for true\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "is_false_swapped",
            "include/mustache.hpp",
            "bool is_false() const {\n        return type_ == type::bool_false;\n    }",
            "bool is_false() const {\n        return type_ == type::bool_true;\n    }",
            "basic_data::is_false checked `type::bool_true` instead of `type::bool_false`.",
            '''#include <iostream>
#include "mustache.hpp"
int main() {
    kainjow::mustache::mustache t("{{^flag}}OFF{{/flag}}");
    kainjow::mustache::data d; d.set("flag", false);
    if (t.render(d) != "OFF") {
        std::cerr << "FAIL: got " << t.render(d) << "\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "html_escape_quot",
            "include/mustache.hpp",
            "case '\\\"':\n                ret.append({'&','q','u','o','t',';'});",
            "case '\\\"':\n                ret.append({'\\\"'});",
            "html_escape failed to escape double quotes as `&quot;`.",
            '''#include <iostream>
#include "mustache.hpp"
int main() {
    kainjow::mustache::mustache t("{{x}}");
    kainjow::mustache::data d; d.set("x", "say \\"hi\\"");
    if (t.render(d) != "say &quot;hi&quot;") {
        std::cerr << "FAIL: got " << t.render(d) << "\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["main.cpp"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-cpp-bugfix-mustache-{idx:02d}-{slug}",
                split=split,
                language="cpp",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["main.cpp"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 3. martinmoene/any-lite (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_earcut(split: str) -> list[dict[str, Any]]:
    repo = "martinmoene/any-lite"
    base_ws, oss_files = _load_cpp(repo, [("include/nonstd/any.hpp", "include/nonstd/any.hpp")])
    cfg = {"entry": "main.cpp", "cpp_sources": ["main.cpp"], "cpp_include_dirs": ["include"], "cpp_std": "c++17"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "heterogeneous_kv_store",
            "Store typed values (int, string, double) from data/vals.txt into nonstd::any_lite::any entries and extract via any_cast.",
            "42\nhello\n3.5\n",
            '''#define any_CONFIG_SELECT_ANY 1
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "nonstd/any.hpp"

int main() {
    std::ifstream ifs("data/vals.txt");
    int iv; std::string sv; double dv;
    ifs >> iv >> sv >> dv;
    std::vector<nonstd::any> box;
    box.push_back(iv);
    box.push_back(sv);
    box.push_back(dv);
    int bad = 0;
    try { (void)nonstd::any_cast<int>(box[1]); } catch (const nonstd::bad_any_cast &) { bad = 1; }
    std::cout << "{\\"exit_code\\":0,\\"int_val\\":" << nonstd::any_cast<int>(box[0])
              << ",\\"str_val\\":\\"" << nonstd::any_cast<std::string>(box[1])
              << "\\",\\"dbl_x2\\":" << (int)(nonstd::any_cast<double>(box[2]) * 2)
              << ",\\"bad_cast_caught\\":" << (bad ? "true" : "false") << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `int_val` (int), `str_val` (string), `dbl_x2` (int), `bad_cast_caught` (bool).',
        ),
        (
            "copy_move_and_reset",
            "Test copy construction, move construction, swap(), has_value(), and reset() on nonstd::any.",
            "100 250\n",
            '''#define any_CONFIG_SELECT_ANY 1
#include <fstream>
#include <iostream>
#include "nonstd/any.hpp"

int main() {
    std::ifstream ifs("data/nums.txt");
    int x, y; ifs >> x >> y;
    nonstd::any a(x);
    nonstd::any b(a);
    nonstd::any c(std::move(a));
    bool a_after_move = a.has_value();
    nonstd::any d(y);
    nonstd::swap(b, d);
    int b_val = nonstd::any_cast<int>(b);
    int d_val = nonstd::any_cast<int>(d);
    c.reset();
    std::cout << "{\\"exit_code\\":0,\\"a_after_move\\":" << (a_after_move ? "true" : "false")
              << ",\\"b_after_swap\\":" << b_val
              << ",\\"d_after_swap\\":" << d_val
              << ",\\"c_after_reset\\":" << (c.has_value() ? "true" : "false") << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `a_after_move` (bool), `b_after_swap` (int), `d_after_swap` (int), `c_after_reset` (bool).',
        ),
        (
            "emplace_and_pointer_cast",
            "Use emplace<std::vector<int>> and pointer any_cast<T>(&a) to mutate and inspect a vector inside nonstd::any.",
            "3 7 11 19\n",
            '''#define any_CONFIG_SELECT_ANY 1
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>
#include "nonstd/any.hpp"

int main() {
    std::ifstream ifs("data/vec.txt");
    std::vector<int> v; int n;
    while (ifs >> n) v.push_back(n);
    nonstd::any a;
    a.emplace<std::vector<int>>(v);
    auto *p = nonstd::any_cast<std::vector<int>>(&a);
    p->push_back(10);
    auto *wrong = nonstd::any_cast<double>(&a);
    int sum = std::accumulate(p->begin(), p->end(), 0);
    std::cout << "{\\"exit_code\\":0,\\"len\\":" << p->size()
              << ",\\"sum\\":" << sum
              << ",\\"wrong_is_null\\":" << (wrong == nullptr ? "true" : "false") << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `len` (int), `sum` (int), `wrong_is_null` (bool).',
        ),
        (
            "make_any_struct",
            "Construct a custom struct via nonstd::make_any<Point>, clone it, and verify type() matching.",
            "5 12\n",
            '''#define any_CONFIG_SELECT_ANY 1
#include <fstream>
#include <iostream>
#include "nonstd/any.hpp"

struct Point { int x; int y; Point(int a, int b) : x(a), y(b) {} };

int main() {
    std::ifstream ifs("data/pt.txt");
    int x, y; ifs >> x >> y;
    auto a = nonstd::make_any<Point>(x, y);
    nonstd::any empty;
    auto p = nonstd::any_cast<Point>(a);
    std::cout << "{\\"exit_code\\":0,\\"sq_dist\\":" << (p.x * p.x + p.y * p.y)
              << ",\\"is_point\\":" << (a.type() == typeid(Point) ? "true" : "false")
              << ",\\"empty_is_void\\":" << (empty.type() == typeid(void) ? "true" : "false") << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `sq_dist` (int), `is_point` (bool), `empty_is_void` (bool).',
        ),
        (
            "reassign_different_types",
            "Reassign a single nonstd::any across int -> string -> vector<int> and track type transitions.",
            "9\nalpha\n4\n",
            '''#define any_CONFIG_SELECT_ANY 1
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "nonstd/any.hpp"

int main() {
    std::ifstream ifs("data/seq.txt");
    int a_in, cnt; std::string s_in;
    ifs >> a_in >> s_in >> cnt;
    nonstd::any slot = a_in;
    int first = nonstd::any_cast<int>(slot);
    slot = s_in;
    std::string second = nonstd::any_cast<std::string>(slot);
    slot = std::vector<int>(cnt, first);
    auto vec = nonstd::any_cast<std::vector<int>>(slot);
    std::cout << "{\\"exit_code\\":0,\\"first\\":" << first
              << ",\\"second\\":\\"" << second
              << "\\",\\"vec_size\\":" << vec.size()
              << ",\\"vec_front\\":" << vec.front() << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `first` (int), `second` (string), `vec_size` (int), `vec_front` (int).',
        ),
    ]

    data_files = ["data/vals.txt", "data/nums.txt", "data/vec.txt", "data/pt.txt", "data/seq.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["main.cpp"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-cpp-exec-anylite-{idx:02d}-{slug}",
                split=split,
                language="cpp",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "has_value_inverted",
            "include/nonstd/any.hpp",
            "bool has_value() const any_noexcept\n    {\n        return content != any_nullptr;\n    }",
            "bool has_value() const any_noexcept\n    {\n        return content == any_nullptr;\n    }",
            "any::has_value checked `content == any_nullptr` instead of `!=`, inverting emptiness.",
            '''#define any_CONFIG_SELECT_ANY 1
#include <iostream>
#include "nonstd/any.hpp"
int main() {
    nonstd::any empty;
    nonstd::any full(42);
    if (empty.has_value() || !full.has_value()) {
        std::cerr << "FAIL: empty=" << empty.has_value() << " full=" << full.has_value() << "\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "move_ctor_leaves_source",
            "include/nonstd/any.hpp",
            "any( any && other ) any_noexcept\n    : content( std::move( other.content ) )\n    {\n        other.content = any_nullptr;\n    }",
            "any( any && other ) any_noexcept\n    : content( any_nullptr )\n    {\n        other.content = any_nullptr;\n    }",
            "any move constructor initialized `content` to `any_nullptr` instead of taking `other.content`, losing the moved value.",
            '''#define any_CONFIG_SELECT_ANY 1
#include <iostream>
#include "nonstd/any.hpp"
int main() {
    nonstd::any src(99);
    nonstd::any dst(std::move(src));
    if (!dst.has_value() || nonstd::any_cast<int>(dst) != 99 || src.has_value()) {
        std::cerr << "FAIL: move ctor lost value\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "swap_noop",
            "include/nonstd/any.hpp",
            "void swap( any & other ) any_noexcept\n    {\n        std::swap( content, other.content );\n    }",
            "void swap( any & other ) any_noexcept\n    {\n        (void)other;\n    }",
            "any::swap was a no-op instead of calling `std::swap(content, other.content)`.",
            '''#define any_CONFIG_SELECT_ANY 1
#include <iostream>
#include "nonstd/any.hpp"
int main() {
    nonstd::any a(10), b(20);
    a.swap(b);
    if (nonstd::any_cast<int>(a) != 20 || nonstd::any_cast<int>(b) != 10) {
        std::cerr << "FAIL: swap did not exchange values\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "ptr_any_cast_type_check",
            "include/nonstd/any.hpp",
            "return operand != any_nullptr && operand->type() == typeid(ValueType) ? operand->to_ptr<ValueType>() : any_nullptr;\n}\n\ntemplate<class ValueType >",
            "return operand != any_nullptr && operand->type() != typeid(ValueType) ? operand->to_ptr<ValueType>() : any_nullptr;\n}\n\ntemplate<class ValueType >",
            "const-pointer `any_cast` checked `operand->type() != typeid(ValueType)` instead of `==`, returning null on matching types.",
            '''#define any_CONFIG_SELECT_ANY 1
#include <iostream>
#include "nonstd/any.hpp"
int main() {
    const nonstd::any a(77);
    const int *p = nonstd::any_cast<int>(&a);
    if (!p || *p != 77) {
        std::cerr << "FAIL: const any_cast<int>(&a) returned nullptr or wrong value\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "reset_keeps_content",
            "include/nonstd/any.hpp",
            "void reset() any_noexcept\n    {\n        delete content; content = any_nullptr;\n    }",
            "void reset() any_noexcept\n    {\n        if (false) { delete content; content = any_nullptr; }\n    }",
            "any::reset was guarded by `if (false)`, leaving the container populated after `reset()`.",
            '''#define any_CONFIG_SELECT_ANY 1
#include <iostream>
#include "nonstd/any.hpp"
int main() {
    nonstd::any a(123);
    a.reset();
    if (a.has_value()) {
        std::cerr << "FAIL: a.has_value() still true after reset()\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["main.cpp"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-cpp-bugfix-anylite-{idx:02d}-{slug}",
                split=split,
                language="cpp",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["main.cpp"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 4. rigtorp/HashMap (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_rigtorp_hashmap(split: str) -> list[dict[str, Any]]:
    repo = "rigtorp/HashMap"
    base_ws, oss_files = _load_cpp(repo, [("include/rigtorp/HashMap.h", "include/rigtorp/HashMap.h")])
    cfg = {"entry": "main.cpp", "cpp_sources": ["main.cpp"], "cpp_include_dirs": ["include"], "cpp_std": "c++20"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "insert_erase_lookup",
            "Insert key-value pairs from data/kv.txt into rigtorp::HashMap<int,int>, erase two keys, and verify lookups and size.",
            "10 100\n20 200\n30 300\n40 400\n20 999\n",
            '''#include <fstream>
#include <iostream>
#include "rigtorp/HashMap.h"

int main() {
    rigtorp::HashMap<int, int> hm(4, -1);
    std::ifstream ifs("data/kv.txt");
    int k, v, dupCount = 0;
    while (ifs >> k >> v) {
        auto [it, ins] = hm.emplace(k, v);
        if (!ins) dupCount++;
    }
    size_t er1 = hm.erase(20);
    size_t erMiss = hm.erase(99);
    std::cout << "{\\"exit_code\\":0,\\"size\\":" << hm.size()
              << ",\\"dup_count\\":" << dupCount
              << ",\\"erased_20\\":" << er1
              << ",\\"erased_99\\":" << erMiss
              << ",\\"val_30\\":" << hm.at(30) << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `size` (int), `dup_count` (int), `erased_20` (int), `erased_99` (int), `val_30` (int).',
        ),
        (
            "collision_backshift_delete",
            "Use a constant custom hash to force a linear-probing collision chain, erase middle keys, and confirm remaining keys stay reachable.",
            "1 11\n2 22\n3 33\n4 44\n5 55\n",
            '''#include <fstream>
#include <iostream>
#include "rigtorp/HashMap.h"

struct ConstHash { size_t operator()(int) const noexcept { return 0; } };

int main() {
    rigtorp::HashMap<int, int, ConstHash> hm(16, -1);
    std::ifstream ifs("data/chain.txt");
    int k, v;
    while (ifs >> k >> v) hm.emplace(k, v);
    hm.erase(2);
    hm.erase(4);
    std::cout << "{\\"exit_code\\":0,\\"size\\":" << hm.size()
              << ",\\"has_2\\":" << (hm.count(2) ? "true" : "false")
              << ",\\"v1\\":" << hm.at(1)
              << ",\\"v3\\":" << hm.at(3)
              << ",\\"v5\\":" << hm.at(5) << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `size` (int), `has_2` (bool), `v1` (int), `v3` (int), `v5` (int).',
        ),
        (
            "rehash_and_sum",
            "Start with bucket_count 2, insert 12 keys from data/many.txt forcing multiple rehashes, and sum all values via iteration.",
            "1 2 3 4 5 6 7 8 9 10 11 12",
            '''#include <fstream>
#include <iostream>
#include "rigtorp/HashMap.h"

int main() {
    rigtorp::HashMap<int, int> hm(2, 0);
    std::ifstream ifs("data/many.txt");
    int x;
    while (ifs >> x) hm.emplace(x, x * x);
    int sum = 0;
    for (auto const& kv : hm) sum += kv.second;
    std::cout << "{\\"exit_code\\":0,\\"size\\":" << hm.size()
              << ",\\"bucket_count\\":" << hm.bucket_count()
              << ",\\"sum_squares\\":" << sum << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `size` (int), `bucket_count` (int), `sum_squares` (int).',
        ),
        (
            "string_keys_and_clear",
            "Use string keys with empty sentinel \"\", verify `at()` out_of_range handling, `clear()`, and re-insertion.",
            "alpha 10\nbeta 20\ngamma 30\n",
            '''#include <fstream>
#include <iostream>
#include <string>
#include "rigtorp/HashMap.h"

int main() {
    rigtorp::HashMap<std::string, int> hm(8, "");
    std::ifstream ifs("data/strs.txt");
    std::string k; int v;
    while (ifs >> k >> v) hm[k] = v;
    bool threwMissing = false;
    try { (void)hm.at("nope"); } catch (std::out_of_range const&) { threwMissing = true; }
    size_t beforeClear = hm.size();
    hm.clear();
    bool emptyAfter = hm.empty();
    hm["delta"] = 42;
    std::cout << "{\\"exit_code\\":0,\\"threw_missing\\":" << (threwMissing ? "true" : "false")
              << ",\\"before_clear\\":" << beforeClear
              << ",\\"empty_after\\":" << (emptyAfter ? "true" : "false")
              << ",\\"delta\\":" << hm.at("delta") << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `threw_missing` (bool), `before_clear` (int), `empty_after` (bool), `delta` (int).',
        ),
        (
            "swap_and_copy",
            "Copy-construct and swap two rigtorp::HashMap instances and verify independent mutations.",
            "1 10\n2 20\n",
            '''#include <fstream>
#include <iostream>
#include "rigtorp/HashMap.h"

int main() {
    rigtorp::HashMap<int, int> a(8, -1);
    std::ifstream ifs("data/a.txt");
    int k, v;
    while (ifs >> k >> v) a.emplace(k, v);
    auto b = a;
    b[3] = 30;
    a.swap(b);
    std::cout << "{\\"exit_code\\":0,\\"a_size\\":" << a.size()
              << ",\\"b_size\\":" << b.size()
              << ",\\"a_has_3\\":" << (a.count(3) == 1 ? "true" : "false")
              << ",\\"b_has_3\\":" << (b.count(3) == 1 ? "true" : "false") << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `a_size` (int), `b_size` (int), `a_has_3` (bool), `b_has_3` (bool).',
        ),
    ]

    data_files = ["data/kv.txt", "data/chain.txt", "data/many.txt", "data/strs.txt", "data/a.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["main.cpp"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-cpp-exec-hashmap-{idx:02d}-{slug}",
                split=split,
                language="cpp",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "erase_size_dec",
            "include/rigtorp/HashMap.h",
            "buckets_[bucket].first = empty_key_;\n        size_--;",
            "buckets_[bucket].first = empty_key_;\n        size_++;",
            "HashMap::erase_at incremented `size_++` instead of decrementing `size_--`.",
            '''#include <iostream>
#include "rigtorp/HashMap.h"
int main() {
    rigtorp::HashMap<int, int> hm(8, -1);
    hm.emplace(1, 10);
    hm.emplace(2, 20);
    hm.erase(1);
    if (hm.size() != 1) {
        std::cerr << "FAIL: size=" << hm.size() << " want 1\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "backshift_comparison",
            "include/rigtorp/HashMap.h",
            "if (diff(bucket, ideal) < diff(idx, ideal)) {",
            "if (diff(bucket, ideal) > diff(idx, ideal)) {",
            "HashMap::erase_at inverted `<` to `>` in backshift deletion, breaking lookup for colliding keys after deletion.",
            '''#include <iostream>
#include "rigtorp/HashMap.h"
struct ConstHash { size_t operator()(int) const noexcept { return 0; } };
int main() {
    rigtorp::HashMap<int, int, ConstHash> hm(8, -1);
    hm.emplace(1, 10);
    hm.emplace(2, 20);
    hm.emplace(3, 30);
    hm.erase(1);
    if (hm.find(3) == hm.end() || hm.at(3) != 30) {
        std::cerr << "FAIL: colliding key 3 lost after erasing 1\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "clear_resets_size",
            "include/rigtorp/HashMap.h",
            "if (!key_equal()(b.first, empty_key_)) {\n        b.first = empty_key_;\n      }\n    }\n    size_ = 0;",
            "if (!key_equal()(b.first, empty_key_)) {\n        b.first = empty_key_;\n      }\n    }",
            "HashMap::clear forgot `size_ = 0;`, leaving `empty()` false and `size()` stale.",
            '''#include <iostream>
#include "rigtorp/HashMap.h"
int main() {
    rigtorp::HashMap<int, int> hm(8, -1);
    hm.emplace(5, 50);
    hm.clear();
    if (!hm.empty() || hm.size() != 0) {
        std::cerr << "FAIL: size after clear=" << hm.size() << "\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "count_inverted",
            "include/rigtorp/HashMap.h",
            "return find_impl(key) == end() ? 0 : 1;",
            "return find_impl(key) == end() ? 1 : 0;",
            "HashMap::count_impl inverted `0` and `1`, reporting 1 for missing keys and 0 for present keys.",
            '''#include <iostream>
#include "rigtorp/HashMap.h"
int main() {
    rigtorp::HashMap<int, int> hm(8, -1);
    hm.emplace(7, 70);
    if (hm.count(7) != 1 || hm.count(99) != 0) {
        std::cerr << "FAIL: count(7)=" << hm.count(7) << " count(99)=" << hm.count(99) << "\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "erase_return_val",
            "include/rigtorp/HashMap.h",
            "if (it != end()) {\n      erase_at(it);\n      return 1;\n    }\n    return 0;",
            "if (it != end()) {\n      erase_at(it);\n      return 0;\n    }\n    return 1;",
            "HashMap::erase_impl swapped return values `1` and `0`.",
            '''#include <iostream>
#include "rigtorp/HashMap.h"
int main() {
    rigtorp::HashMap<int, int> hm(8, -1);
    hm.emplace(1, 10);
    if (hm.erase(1) != 1 || hm.erase(1) != 0) {
        std::cerr << "FAIL: erase return count wrong\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["main.cpp"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-cpp-bugfix-hashmap-{idx:02d}-{slug}",
                split=split,
                language="cpp",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["main.cpp"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 5. martinmoene/ring-span-lite (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_ringspan(split: str) -> list[dict[str, Any]]:
    repo = "martinmoene/ring-span-lite"
    base_ws, oss_files = _load_cpp(repo, [
        ("include/nonstd/ring_span.hpp", "include/nonstd/ring_span.hpp"),
        ("include/nonstd/ring.hpp", "include/nonstd/ring.hpp"),
    ])
    cfg = {"entry": "main.cpp", "cpp_sources": ["main.cpp"], "cpp_include_dirs": ["include"], "cpp_std": "c++17"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "overwrite_wraparound",
            "Push 6 values from data/stream.txt into a capacity-4 `nonstd::ring_span<int>` and inspect wrapped contents.",
            "10 20 30 40 50 60",
            '''#include <array>
#include <fstream>
#include <iostream>
#include "nonstd/ring_span.hpp"

int main() {
    std::array<int, 4> buf{};
    nonstd::ring_span<int> rs(buf.begin(), buf.end());
    std::ifstream ifs("data/stream.txt");
    int x;
    while (ifs >> x) rs.push_back(x);
    std::cout << "{\\"exit_code\\":0,\\"size\\":" << rs.size()
              << ",\\"full\\":" << (rs.full() ? "true" : "false")
              << ",\\"front\\":" << rs.front()
              << ",\\"back\\":" << rs.back()
              << ",\\"items\\":[";
    bool first = true;
    for (int v : rs) { if (!first) std::cout << ","; first = false; std::cout << v; }
    std::cout << "]}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `size` (int), `full` (bool), `front` (int), `back` (int), `items` (list of 4 ints).',
        ),
        (
            "pop_front_and_back",
            "Push 5 items into a capacity-4 ring_span, pop_front twice, pop_back once, and inspect remaining state.",
            "1 2 3 4 5",
            '''#include <array>
#include <fstream>
#include <iostream>
#include "nonstd/ring_span.hpp"

int main() {
    std::array<int, 4> buf{};
    nonstd::ring_span<int> rs(buf.begin(), buf.end());
    std::ifstream ifs("data/s.txt");
    int x;
    while (ifs >> x) rs.push_back(x);
    int p1 = rs.pop_front();
    int p2 = rs.pop_front();
    int pb = rs.pop_back();
    std::cout << "{\\"exit_code\\":0,\\"popped_front\\":[" << p1 << "," << p2
              << "],\\"popped_back\\":" << pb
              << ",\\"remaining_size\\":" << rs.size()
              << ",\\"remaining_front\\":" << rs.front() << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `popped_front` (list of 2 ints), `popped_back` (int), `remaining_size` (int), `remaining_front` (int).',
        ),
        (
            "push_front_deque_ops",
            "Use `push_front` and `push_back` together on a capacity-4 ring_span and iterate in forward and reverse order.",
            "100 200",
            '''#include <array>
#include <fstream>
#include <iostream>
#include "nonstd/ring_span.hpp"

int main() {
    std::array<int, 4> buf{};
    nonstd::ring_span<int> rs(buf.begin(), buf.end());
    std::ifstream ifs("data/d.txt");
    int a, b; ifs >> a >> b;
    rs.push_back(a);
    rs.push_back(b);
    rs.push_front(50);
    rs.push_front(25);
    std::cout << "{\\"exit_code\\":0,\\"fwd\\":[";
    bool f = true;
    for (int v : rs) { if (!f) std::cout << ","; f = false; std::cout << v; }
    std::cout << "],\\"rev\\":[";
    f = true;
    for (auto it = rs.rbegin(); it != rs.rend(); ++it) { if (!f) std::cout << ","; f = false; std::cout << *it; }
    std::cout << "]}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `fwd` (list of 4 ints), `rev` (reversed list of 4 ints).',
        ),
        (
            "copy_popper_zero_reset",
            "Construct a ring_span with `nonstd::copy_popper<int>(0)` and verify underlying buffer slots are zeroed on `pop_front`.",
            "7 8 9",
            '''#include <array>
#include <fstream>
#include <iostream>
#include "nonstd/ring_span.hpp"

int main() {
    std::array<int, 3> buf{0, 0, 0};
    nonstd::ring_span<int, nonstd::copy_popper<int>> rs(buf.begin(), buf.end(), nonstd::copy_popper<int>(0));
    std::ifstream ifs("data/z.txt");
    int x;
    while (ifs >> x) rs.push_back(x);
    int v0 = rs.pop_front();
    std::cout << "{\\"exit_code\\":0,\\"popped\\":" << v0
              << ",\\"buf0_reset\\":" << buf[0]
              << ",\\"size\\":" << rs.size() << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `popped` (int), `buf0_reset` (int), `size` (int).',
        ),
        (
            "seeded_window_average",
            "Initialize a ring_span from a pre-populated buffer slice, push sliding samples, and compute exact window sum.",
            "4 6 8 10",
            '''#include <array>
#include <fstream>
#include <iostream>
#include "nonstd/ring_span.hpp"

int main() {
    std::array<int, 3> buf{1, 2, 0};
    nonstd::ring_span<int> rs(buf.begin(), buf.end(), buf.begin(), 2);
    std::ifstream ifs("data/win.txt");
    int x;
    while (ifs >> x) rs.push_back(x);
    int sum = 0;
    for (int v : rs) sum += v;
    std::cout << "{\\"exit_code\\":0,\\"capacity\\":" << rs.capacity()
              << ",\\"size\\":" << rs.size()
              << ",\\"window_sum\\":" << sum
              << ",\\"front\\":" << rs.front() << "}\\n";
    return 0;
}
''',
            'JSON object with keys: `exit_code` (int), `capacity` (int), `size` (int), `window_sum` (int), `front` (int).',
        ),
    ]

    data_files = ["data/stream.txt", "data/s.txt", "data/d.txt", "data/z.txt", "data/win.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["main.cpp"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-cpp-exec-ringspan-{idx:02d}-{slug}",
                split=split,
                language="cpp",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "empty_inverted",
            "include/nonstd/ring_span.hpp",
            "bool empty() const nsrs_noexcept\n    {\n        return m_size == 0;\n    }",
            "bool empty() const nsrs_noexcept\n    {\n        return m_size != 0;\n    }",
            "ring_span::empty checked `m_size != 0` instead of `== 0`.",
            '''#include <array>
#include <iostream>
#include "nonstd/ring_span.hpp"
int main() {
    std::array<int, 3> buf{};
    nonstd::ring_span<int> rs(buf.begin(), buf.end());
    if (!rs.empty()) { std::cerr << "FAIL: new ring_span must be empty\\n"; return 1; }
    rs.push_back(1);
    if (rs.empty()) { std::cerr << "FAIL: non-empty ring_span reported empty\\n"; return 1; }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "full_offbyone",
            "include/nonstd/ring_span.hpp",
            "bool full() const nsrs_noexcept\n    {\n        return m_size == m_capacity;\n    }",
            "bool full() const nsrs_noexcept\n    {\n        return m_size == m_capacity - 1;\n    }",
            "ring_span::full triggered at `m_capacity - 1`, overwriting the front element one push too early.",
            '''#include <array>
#include <iostream>
#include "nonstd/ring_span.hpp"
int main() {
    std::array<int, 3> buf{};
    nonstd::ring_span<int> rs(buf.begin(), buf.end());
    rs.push_back(10);
    rs.push_back(20);
    rs.push_back(30);
    if (rs.size() != 3 || rs.front() != 10) {
        std::cerr << "FAIL: size=" << rs.size() << " front=" << rs.front() << "\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "push_back_no_wrap",
            "include/nonstd/ring_span.hpp",
            "if ( full() )  increment_front_and_back_();\n        else           increment_back_();\n\n        back_() = value;",
            "if ( full() )  increment_back_();\n        else           increment_back_();\n\n        back_() = value;",
            "ring_span::push_back failed to advance front when full, growing size past capacity.",
            '''#include <array>
#include <iostream>
#include "nonstd/ring_span.hpp"
int main() {
    std::array<int, 3> buf{};
    nonstd::ring_span<int> rs(buf.begin(), buf.end());
    int v1 = 1, v2 = 2, v3 = 3, v4 = 4;
    rs.push_back(v1); rs.push_back(v2); rs.push_back(v3); rs.push_back(v4);
    if (rs.size() != 3 || rs.front() != 2 || rs.back() != 4) {
        std::cerr << "FAIL: size=" << rs.size() << " front=" << rs.front() << "\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "size_wrong",
            "include/nonstd/ring_span.hpp",
            "size_type size() const nsrs_noexcept\n    {\n        return m_size;\n    }",
            "size_type size() const nsrs_noexcept\n    {\n        return m_capacity;\n    }",
            "ring_span::size returned `m_capacity` instead of `m_size`.",
            '''#include <array>
#include <iostream>
#include "nonstd/ring_span.hpp"
int main() {
    std::array<int, 5> buf{};
    nonstd::ring_span<int> rs(buf.begin(), buf.end());
    rs.push_back(1);
    if (rs.size() != 1) {
        std::cerr << "FAIL: size=" << rs.size() << " want 1\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
        (
            "capacity_wrong",
            "include/nonstd/ring_span.hpp",
            "size_type capacity() const nsrs_noexcept\n    {\n        return m_capacity;\n    }",
            "size_type capacity() const nsrs_noexcept\n    {\n        return m_size;\n    }",
            "ring_span::capacity returned `m_size` instead of `m_capacity`.",
            '''#include <array>
#include <iostream>
#include "nonstd/ring_span.hpp"
int main() {
    std::array<int, 5> buf{};
    nonstd::ring_span<int> rs(buf.begin(), buf.end());
    rs.push_back(42);
    if (rs.capacity() != 5) {
        std::cerr << "FAIL: capacity=" << rs.capacity() << " want 5\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["main.cpp"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-cpp-bugfix-ringspan-{idx:02d}-{slug}",
                split=split,
                language="cpp",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["main.cpp"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# EVAL: 5 Brand-New C++ Repos (1 Track A + 1 Track B each = 10 eval rows)
# ---------------------------------------------------------------------------

def _build_cpp_eval() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Eval 1: rigtorp/SPSCQueue
    r1 = "rigtorp/SPSCQueue"
    ws1, f1 = _load_cpp(r1, [("include/rigtorp/SPSCQueue.h", "include/rigtorp/SPSCQueue.h")])
    cfg1 = {"entry": "main.cpp", "cpp_sources": ["main.cpp"], "cpp_include_dirs": ["include"], "cpp_std": "c++20"}
    ws1_a = dict(ws1)
    ws1_a["data/msgs.txt"] = "10 20 30 40"
    ws1_a["main.cpp"] = '''#include <fstream>
#include <iostream>
#include <vector>
#include "rigtorp/SPSCQueue.h"

int main() {
    rigtorp::SPSCQueue<int> q(3);
    std::ifstream ifs("data/msgs.txt");
    int x; std::vector<bool> pushed;
    while (ifs >> x) pushed.push_back(q.try_push(x));
    int first = *q.front(); q.pop();
    bool pushedAfterPop = q.try_push(99);
    std::vector<int> drained;
    while (auto* p = q.front()) { drained.push_back(*p); q.pop(); }
    std::cout << "{\\"exit_code\\":0,\\"pushed\\":[";
    for (size_t i = 0; i < pushed.size(); ++i) std::cout << (i ? "," : "") << (pushed[i] ? "true" : "false");
    std::cout << "],\\"first\\":" << first << ",\\"pushed_after_pop\\":" << (pushedAfterPop ? "true" : "false")
              << ",\\"drained\\":[";
    for (size_t i = 0; i < drained.size(); ++i) std::cout << (i ? "," : "") << drained[i];
    std::cout << "],\\"empty\\":" << (q.empty() ? "true" : "false") << "}\\n";
    return 0;
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-cpp-exec-spscqueue-01-ring",
            split="eval",
            language="cpp",
            oss_repo=r1,
            oss_files=f1,
            workspace_files=ws1_a,
            run_config=cfg1,
            schema_description='JSON object with keys: `exit_code` (int), `pushed` (list of 4 bools), `first` (int), `pushed_after_pop` (bool), `drained` (list of 3 ints), `empty` (bool).',
            scenario_summary="Exercise bounded rigtorp::SPSCQueue try_push saturation, pop wraparound, and full drain.",
        )
    )
    ws1_b = dict(ws1)
    ws1_b["main.cpp"] = '''#include <iostream>
#include "rigtorp/SPSCQueue.h"
int main() {
    rigtorp::SPSCQueue<int> q(4);
    q.try_push(1); q.try_push(2); q.try_push(3);
    (void)q.front(); q.pop();
    (void)q.front(); q.pop();
    q.try_push(4); q.try_push(5); q.try_push(6);
    if (q.size() != 4) {
        std::cerr << "FAIL: wrapped size=" << q.size() << " want 4\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-cpp-bugfix-spscqueue-01-wrapsize",
            split="eval",
            language="cpp",
            oss_repo=r1,
            oss_files=f1,
            clean_workspace_files=ws1_b,
            bug_file="include/rigtorp/SPSCQueue.h",
            bug_old="return writeIdx >= readIdx ? writeIdx - readIdx\n                               : writer_.capacity - readIdx + writeIdx;",
            bug_new="return writeIdx >= readIdx ? writeIdx - readIdx\n                               : readIdx - writeIdx;",
            bug_description="SPSCQueue::size returned `readIdx - writeIdx` instead of `capacity - readIdx + writeIdx` when wrapped around.",
            protected_files=["main.cpp"],
            run_config=cfg1,
        )
    )

    # Eval 2: progschj/ThreadPool
    r2 = "progschj/ThreadPool"
    ws2, f2 = _load_cpp(r2, [("ThreadPool.h", "include/ThreadPool.h")])
    cfg2 = {"entry": "main.cpp", "cpp_sources": ["main.cpp"], "cpp_include_dirs": ["include"], "cpp_std": "c++17"}
    ws2_a = dict(ws2)
    ws2_a["data/nums.txt"] = "2 3 4 5 6"
    ws2_a["main.cpp"] = '''#include <fstream>
#include <future>
#include <iostream>
#include <vector>
#include "ThreadPool.h"

int main() {
    ThreadPool pool(2);
    std::ifstream ifs("data/nums.txt");
    std::vector<std::future<int>> futs;
    int x;
    while (ifs >> x) {
        futs.emplace_back(pool.enqueue([x] { return x * x + x; }));
    }
    std::vector<int> res;
    int total = 0;
    for (auto& f : futs) { int v = f.get(); res.push_back(v); total += v; }
    std::cout << "{\\"exit_code\\":0,\\"results\\":[";
    for (size_t i = 0; i < res.size(); ++i) std::cout << (i ? "," : "") << res[i];
    std::cout << "],\\"sum\\":" << total << "}\\n";
    return 0;
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-cpp-exec-threadpool-01-futures",
            split="eval",
            language="cpp",
            oss_repo=r2,
            oss_files=f2,
            workspace_files=ws2_a,
            run_config=cfg2,
            schema_description='JSON object with keys: `exit_code` (int), `results` (list of 5 ints `x*x+x`), `sum` (int).',
            scenario_summary="Dispatch deterministic compute tasks through progschj/ThreadPool and collect ordered std::future results.",
        )
    )
    ws2_b = dict(ws2)
    ws2_b["main.cpp"] = '''#include <iostream>
#include "ThreadPool.h"
int main() {
    ThreadPool pool(2);
    auto f1 = pool.enqueue([] { return 10; });
    auto f2 = pool.enqueue([] { return 32; });
    if (f1.get() + f2.get() != 42) {
        std::cerr << "FAIL: sum != 42\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-cpp-bugfix-threadpool-01-stopinit",
            split="eval",
            language="cpp",
            oss_repo=r2,
            oss_files=f2,
            clean_workspace_files=ws2_b,
            bug_file="include/ThreadPool.h",
            bug_old="inline ThreadPool::ThreadPool(size_t threads)\n    :   stop(false)",
            bug_new="inline ThreadPool::ThreadPool(size_t threads)\n    :   stop(true)",
            bug_description="ThreadPool constructor initialized `stop(true)` instead of `stop(false)`, rejecting all enqueued tasks.",
            protected_files=["main.cpp"],
            run_config=cfg2,
        )
    )

    # Eval 3: Neargye/scope_guard
    r3 = "Neargye/scope_guard"
    ws3, f3 = _load_cpp(r3, [("include/scope_guard.hpp", "include/scope_guard.hpp")])
    cfg3 = {"entry": "main.cpp", "cpp_sources": ["main.cpp"], "cpp_include_dirs": ["include"], "cpp_std": "c++17"}
    ws3_a = dict(ws3)
    ws3_a["data/flags.txt"] = "1"
    ws3_a["main.cpp"] = '''#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "scope_guard.hpp"

int main() {
    std::vector<std::string> log;
    {
        auto g1 = scope_guard::make_scope_exit([&] { log.push_back("exit1"); });
        auto g2 = scope_guard::make_scope_exit([&] { log.push_back("dismissed"); });
        g2.dismiss();
        auto g3 = scope_guard::make_scope_success([&] { log.push_back("succ"); });
    }
    try {
        auto gf = scope_guard::make_scope_fail([&] { log.push_back("fail"); });
        auto gs = scope_guard::make_scope_success([&] { log.push_back("no_succ"); });
        throw std::runtime_error("err");
    } catch (...) {}
    std::cout << "{\\"exit_code\\":0,\\"events\\":[";
    for (size_t i = 0; i < log.size(); ++i) std::cout << (i ? "," : "") << "\\"" << log[i] << "\\"";
    std::cout << "]}\\n";
    return 0;
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-cpp-exec-scopeguard-01-raii",
            split="eval",
            language="cpp",
            oss_repo=r3,
            oss_files=f3,
            workspace_files=ws3_a,
            run_config=cfg3,
            schema_description='JSON object with keys: `exit_code` (int), `events` (ordered list of 3 fired guard strings).',
            scenario_summary="Trace Neargye/scope_guard make_scope_exit, dismiss(), make_scope_success, and make_scope_fail under stack unwinding.",
        )
    )
    ws3_b = dict(ws3)
    ws3_b["main.cpp"] = '''#include <iostream>
#include "scope_guard.hpp"
int main() {
    int count = 0;
    {
        auto g = scope_guard::make_scope_exit([&] { count++; });
        g.dismiss();
    }
    if (count != 0) {
        std::cerr << "FAIL: dismissed guard still executed (count=" << count << ")\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-cpp-bugfix-scopeguard-01-dismiss",
            split="eval",
            language="cpp",
            oss_repo=r3,
            oss_files=f3,
            clean_workspace_files=ws3_b,
            bug_file="include/scope_guard.hpp",
            bug_old="void dismiss() noexcept {\n    execute_ = false;\n  }",
            bug_new="void dismiss() noexcept {\n    execute_ = true;\n  }",
            bug_description="on_exit_policy::dismiss set `execute_ = true` instead of `false`, preventing scope guards from being cancelled.",
            protected_files=["main.cpp"],
            run_config=cfg3,
        )
    )

    # Eval 4: tcbrindle/span
    r4 = "tcbrindle/span"
    ws4, f4 = _load_cpp(r4, [("include/tcb/span.hpp", "include/tcb/span.hpp")])
    cfg4 = {"entry": "main.cpp", "cpp_sources": ["main.cpp"], "cpp_include_dirs": ["include"], "cpp_std": "c++17"}
    ws4_a = dict(ws4)
    ws4_a["data/arr.txt"] = "10 20 30 40 50 60"
    ws4_a["main.cpp"] = '''#include <fstream>
#include <iostream>
#include <vector>
#include "tcb/span.hpp"

int main() {
    std::vector<int> v;
    std::ifstream ifs("data/arr.txt");
    int x;
    while (ifs >> x) v.push_back(x);
    tcb::span<int> s(v);
    auto mid = s.subspan(2, 3);
    auto tail = s.last(2);
    auto head = s.first(2);
    std::cout << "{\\"exit_code\\":0,\\"mid\\":[" << mid[0] << "," << mid[1] << "," << mid[2]
              << "],\\"head_sum\\":" << (head[0] + head[1])
              << ",\\"tail_sum\\":" << (tail[0] + tail[1])
              << ",\\"size_bytes\\":" << s.size_bytes() << "}\\n";
    return 0;
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-cpp-exec-tcbspan-01-views",
            split="eval",
            language="cpp",
            oss_repo=r4,
            oss_files=f4,
            workspace_files=ws4_a,
            run_config=cfg4,
            schema_description='JSON object with keys: `exit_code` (int), `mid` (list of 3 ints), `head_sum` (int), `tail_sum` (int), `size_bytes` (int).',
            scenario_summary="Slice a vector via tcbrindle/span `subspan`, `first`, `last`, and compute `size_bytes()`.",
        )
    )
    ws4_b = dict(ws4)
    ws4_b["main.cpp"] = '''#include <iostream>
#include <vector>
#include "tcb/span.hpp"
int main() {
    std::vector<int> v{1, 2, 3, 4, 5};
    tcb::span<int> s(v);
    auto sub = s.subspan<2, 2>();
    if (sub.size() != 2 || sub[0] != 3 || sub[1] != 4) {
        std::cerr << "FAIL: subspan<2,2> mismatch\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-cpp-bugfix-tcbspan-01-subspan",
            split="eval",
            language="cpp",
            oss_repo=r4,
            oss_files=f4,
            clean_workspace_files=ws4_b,
            bug_file="include/tcb/span.hpp",
            bug_old="return {data() + Offset,\n                Count != dynamic_extent ? Count : size() - Offset};",
            bug_new="return {data() + Offset + 1,\n                Count != dynamic_extent ? Count : size() - Offset};",
            bug_description="span::subspan<Offset, Count>() shifted base pointer by `Offset + 1` instead of `Offset`.",
            protected_files=["main.cpp"],
            run_config=cfg4,
        )
    )

    # Eval 5: cameron314/readerwriterqueue
    r5 = "cameron314/readerwriterqueue"
    ws5, f5 = _load_cpp(r5, [
        ("atomicops.h", "include/atomicops.h"),
        ("readerwritercircularbuffer.h", "include/readerwritercircularbuffer.h"),
    ])
    cfg5 = {"entry": "main.cpp", "cpp_sources": ["main.cpp"], "cpp_include_dirs": ["include"], "cpp_std": "c++17"}
    ws5_a = dict(ws5)
    ws5_a["data/vals.txt"] = "5 10 15 20"
    ws5_a["main.cpp"] = '''#include <fstream>
#include <iostream>
#include <vector>
#include "readerwritercircularbuffer.h"

int main() {
    moodycamel::BlockingReaderWriterCircularBuffer<int> q(3);
    std::ifstream ifs("data/vals.txt");
    int x; std::vector<bool> enq;
    while (ifs >> x) enq.push_back(q.try_enqueue(x));
    std::vector<int> out; int v = 0;
    while (q.try_dequeue(v)) out.push_back(v);
    std::cout << "{\\"exit_code\\":0,\\"cap\\":" << q.max_capacity()
              << ",\\"enqueued\\":[";
    for (size_t i = 0; i < enq.size(); ++i) std::cout << (i ? "," : "") << (enq[i] ? "true" : "false");
    std::cout << "],\\"dequeued\\":[";
    for (size_t i = 0; i < out.size(); ++i) std::cout << (i ? "," : "") << out[i];
    std::cout << "],\\"final_size\\":" << q.size_approx() << "}\\n";
    return 0;
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-cpp-exec-rwqueue-01-circular",
            split="eval",
            language="cpp",
            oss_repo=r5,
            oss_files=f5,
            workspace_files=ws5_a,
            run_config=cfg5,
            schema_description='JSON object with keys: `exit_code` (int), `cap` (int), `enqueued` (list of 4 bools), `dequeued` (list of 3 ints), `final_size` (int).',
            scenario_summary="Exercise moodycamel::BlockingReaderWriterCircularBuffer capacity saturation, try_enqueue, and try_dequeue.",
        )
    )
    ws5_b = dict(ws5)
    ws5_b["main.cpp"] = '''#include <iostream>
#include "readerwritercircularbuffer.h"
int main() {
    moodycamel::BlockingReaderWriterCircularBuffer<int> q(2);
    if (!q.try_enqueue(11) || !q.try_enqueue(22) || q.try_enqueue(33)) {
        std::cerr << "FAIL: try_enqueue capacity check broken\\n";
        return 1;
    }
    int v = 0;
    if (!q.try_dequeue(v) || v != 11) {
        std::cerr << "FAIL: try_dequeue got " << v << "\\n";
        return 1;
    }
    std::cout << "WAVE30_ALL_TESTS_PASSED\\n";
    return 0;
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-cpp-bugfix-rwqueue-01-tryenq",
            split="eval",
            language="cpp",
            oss_repo=r5,
            oss_files=f5,
            clean_workspace_files=ws5_b,
            bug_file="include/readerwritercircularbuffer.h",
            bug_old="bool try_enqueue(T&& item)\n\t{\n\t\tif (!slots_->tryWait())\n\t\t\treturn false;\n\t\tinner_enqueue(std::move(item));\n\t\treturn true;\n\t}",
            bug_new="bool try_enqueue(T&& item)\n\t{\n\t\tif (!slots_->tryWait())\n\t\t\treturn true;\n\t\tinner_enqueue(std::move(item));\n\t\treturn true;\n\t}",
            bug_description="BlockingReaderWriterCircularBuffer::try_enqueue returned `true` instead of `false` when the buffer was full.",
            protected_files=["main.cpp"],
            run_config=cfg5,
        )
    )

    return rows


def build_cpp_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    train.extend(_build_mini("train"))
    train.extend(_build_mustache("train"))
    train.extend(_build_earcut("train"))
    train.extend(_build_rigtorp_hashmap("train"))
    train.extend(_build_ringspan("train"))
    eval_rows = _build_cpp_eval()
    return train, eval_rows


if __name__ == "__main__":
    tr, ev = build_cpp_tasks()
    print(f"CPP built successfully: train={len(tr)}, eval={len(ev)}")
    print(f"  max prompt chars: {max(r['metadata']['promptChars'] for r in tr + ev)}")
    print(f"  max gold chars:   {max(r['metadata']['goldChars'] for r in tr + ev)}")
