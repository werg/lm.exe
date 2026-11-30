#!/usr/bin/env python3
"""Wave 19 — Real-OSS AWK Bottleneck Scaling Builder (`strace -f` real FS/env capture).

7 brand-new disjoint GitHub OSS AWK repos -> 32 verified tasks (16 divergent causal pairs,
7 live `context.handover` trajectories) exercising multi-file sandbox CSV/TSV/log/env/doc
processing, FS reads/writes/redirection, ENVIRON, and exit codes under real `mawk` + `strace -f`:
  1. giucal/dsv.awk                  (RFC-4180 DSV/CSV field parser & quoter)         [2 pairs = 4 tasks]
  2. geoffroy-aubry/awk-csv-parser   (RFC-4180 CSV field & record parser)             [2 pairs = 4 tasks]
  3. tsuyoshi2/awk-csv               (CSV reader/writer/header library)               [2 pairs = 4 tasks]
  4. wernsey/d.awk                   (text wrapper & doc-comment extractor)           [2 pairs = 4 tasks]
  5. bitplane/awkdown                (multi-file CommonMark/UTF-8/HTML/AST helpers)   [3 pairs = 6 tasks]
  6. ko1nksm/shdotenv                (multi-file POSIX AWK `.env` parser & exporter)  [3 pairs = 6 tasks]
  7. benhoyt/countwords              (classic word-frequency counter in AWK)          [2 pairs = 4 tasks]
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

AWK_UTIL_HELPER = r'''function w19_trim(s) {
    sub(/^[ \t\r\n]+/, "", s)
    sub(/[ \t\r\n]+$/, "", s)
    return s
}
function w19_env(k, defv) {
    return (k in ENVIRON && ENVIRON[k] != "") ? ENVIRON[k] : defv
}
'''


def _strip_shebang(src: str) -> str:
    lines = src.splitlines(keepends=True)
    if lines and lines[0].startswith("#!"):
        return "".join(lines[1:])
    return src


def _mk_awk_task(
    *,
    tid: str,
    family: str,
    files: dict[str, str],
    entry_file: str,
    argv: list[str],
    initial_world: dict[str, Any],
    stdin: str = "",
) -> dict[str, Any]:
    return {
        "id": tid,
        "family": family,
        "language": "awk",
        "executionKind": "cli",
        "worldMode": "stateful",
        "realIo": True,
        "batchCommutativeReads": True,
        "files": files,
        "entryFile": entry_file,
        "argv": argv,
        "stdin": stdin,
        "initialWorld": initial_world,
    }


def _run_repo_tasks(
    repo: str,
    file_map: dict[str, str],
    pair_specs: list[dict[str, Any]],
    *,
    rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> None:
    track = "wave19-awk-real-io"
    try:
        with clone_oss_repo(repo) as (rdir, oss_meta):
            raw_vendored = read_oss_files(rdir, file_map)
            vendored = {k: _strip_shebang(v) for k, v in raw_vendored.items()}
            oss_files = list(file_map.values())
            for spec in pair_specs:
                files = {
                    **vendored,
                    "lib/w19_util.awk": AWK_UTIL_HELPER,
                    spec["entry_file"]: spec["entry_src"],
                }
                ta = _mk_awk_task(
                    tid=spec["id_a"],
                    family=spec["family"],
                    files=files,
                    entry_file=spec["entry_file"],
                    argv=spec["argv_a"],
                    initial_world=spec["world_a"],
                    stdin=spec.get("stdin_a", ""),
                )
                tb = _mk_awk_task(
                    tid=spec["id_b"],
                    family=spec["family"],
                    files=files,
                    entry_file=spec["entry_file"],
                    argv=spec["argv_b"],
                    initial_world=spec["world_b"],
                    stdin=spec.get("stdin_b", ""),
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
                    print(f"[wave19/awk] OK {spec['pair_id']} ({repo})", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append({"repo": repo, "pair_id": spec["pair_id"], "error": str(exc)[:300]})
                    print(f"[wave19/awk] FAIL {spec['pair_id']}: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:300]})
        print(f"[wave19/awk] CLONE FAIL {repo}: {exc}", file=sys.stderr, flush=True)


def build_all() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    # 1. giucal/dsv.awk — parse quoted CSV records, filter by ENVIRON min_amt, write TSV + summary
    dsv_entry = r'''# @include vendor/dsv.awk
# @include lib/w19_util.awk
BEGIN {
    min_amt = w19_env("MIN_AMT", "0") + 0
    out_file = "filtered.tsv"
    kept = 0
    total = 0
}
NR > 1 {
    amt = $3 + 0
    if (amt >= min_amt) {
        kept++
        total += amt
        printf("%s\t%s\t%d\n", $1, $2, amt) > out_file
    }
}
END {
    close(out_file)
    printf("DSV:kept=%d:total=%d:min=%d\n", kept, total, min_amt)
    if (kept == 0) exit 2
}
'''
    _run_repo_tasks(
        "giucal/dsv.awk",
        {"vendor/dsv.awk": "dsv.awk"},
        [
            {
                "pair_id": "w19-awk-dsv-p1",
                "family": "w19-awk-dsv",
                "entry_file": "main.awk",
                "entry_src": dsv_entry,
                "id_a": "w19-awk-dsv-p1a",
                "id_b": "w19-awk-dsv-p1b",
                "argv_a": ["data/orders.csv"],
                "argv_b": ["data/orders.csv"],
                "world_a": {
                    "env": {"MIN_AMT": "20", "IGNORED": "x"},
                    "fs": {
                        "data/orders.csv": "id,desc,amount\n101,\"Widget, Small\",15\n102,\"Bolt, Heavy\",45\n103,\"Gear, Pro\",30\n",
                        "data/unused.csv": "a,b,c\n",
                    },
                },
                "world_b": {
                    "env": {"MIN_AMT": "40", "IGNORED": "x"},
                    "fs": {
                        "data/orders.csv": "id,desc,amount\n101,\"Widget, Small\",15\n102,\"Bolt, Heavy\",45\n103,\"Gear, Pro\",30\n",
                        "data/unused.csv": "a,b,c\n",
                    },
                },
                "handover_a": True,
            },
            {
                "pair_id": "w19-awk-dsv-p2",
                "family": "w19-awk-dsv",
                "entry_file": "main.awk",
                "entry_src": dsv_entry,
                "id_a": "w19-awk-dsv-p2a",
                "id_b": "w19-awk-dsv-p2b",
                "argv_a": ["data/batch.csv"],
                "argv_b": ["data/batch.csv"],
                "world_a": {
                    "env": {"MIN_AMT": "10"},
                    "fs": {"data/batch.csv": "id,desc,amount\n1,\"Alpha, One\",12\n2,\"Beta, Two\",28\n"},
                },
                "world_b": {
                    "env": {"MIN_AMT": "100"},
                    "fs": {"data/batch.csv": "id,desc,amount\n1,\"Alpha, One\",12\n2,\"Beta, Two\",28\n"},
                },
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 2. geoffroy-aubry/awk-csv-parser — parse quoted CSV rows with csv_parse_record, aggregate by dept
    csvp_entry = r'''# @include vendor/csv-parser.awk
# @include lib/w19_util.awk
BEGIN {
    target = w19_env("TARGET_DEPT", "eng")
    out_file = "dept_report.txt"
    cnt = 0
    budget = 0
}
NR > 1 {
    n = csv_parse_record($0, ",", "\"", rec)
    if (n >= 3) {
        dept = w19_trim(rec[1])
        name = w19_trim(rec[2])
        cost = rec[3] + 0
        if (dept == target) {
            cnt++
            budget += cost
            printf("%s:%d\n", name, cost) > out_file
        }
    }
}
END {
    close(out_file)
    printf("CSVP:dept=%s:cnt=%d:budget=%d\n", target, cnt, budget)
}
'''
    _run_repo_tasks(
        "geoffroy-aubry/awk-csv-parser",
        {"vendor/csv-parser.awk": "src/csv-parser.awk"},
        [
            {
                "pair_id": "w19-awk-csvparser-p1",
                "family": "w19-awk-csvparser",
                "entry_file": "main.awk",
                "entry_src": csvp_entry,
                "id_a": "w19-awk-csvparser-p1a",
                "id_b": "w19-awk-csvparser-p1b",
                "argv_a": ["data/staff.csv"],
                "argv_b": ["data/staff.csv"],
                "world_a": {
                    "env": {"TARGET_DEPT": "eng"},
                    "fs": {"data/staff.csv": "dept,name,cost\neng,\"Ada, L\",120\nops,\"Bob, M\",80\neng,\"Grace, H\",150\n"},
                },
                "world_b": {
                    "env": {"TARGET_DEPT": "ops"},
                    "fs": {"data/staff.csv": "dept,name,cost\neng,\"Ada, L\",120\nops,\"Bob, M\",80\neng,\"Grace, H\",150\n"},
                },
                "handover_a": True,
            },
            {
                "pair_id": "w19-awk-csvparser-p2",
                "family": "w19-awk-csvparser",
                "entry_file": "main.awk",
                "entry_src": csvp_entry,
                "id_a": "w19-awk-csvparser-p2a",
                "id_b": "w19-awk-csvparser-p2b",
                "argv_a": ["data/q1.csv", "data/q2.csv"],
                "argv_b": ["data/q1.csv", "data/q2.csv"],
                "world_a": {
                    "env": {"TARGET_DEPT": "sec"},
                    "fs": {
                        "data/q1.csv": "dept,name,cost\nsec,\"Key, Rot\",40\n",
                        "data/q2.csv": "sec,\"Audit, Q2\",65\nops,\"Patch\",20\n",
                    },
                },
                "world_b": {
                    "env": {"TARGET_DEPT": "ops"},
                    "fs": {
                        "data/q1.csv": "dept,name,cost\nsec,\"Key, Rot\",40\n",
                        "data/q2.csv": "sec,\"Audit, Q2\",65\nops,\"Patch\",20\n",
                    },
                },
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 3. tsuyoshi2/awk-csv — read sandbox CSV with csv_read_file + write quoted output with csv_write_file
    tcsv_entry = r'''# @include vendor/csv.awk
# @include lib/w19_util.awk
BEGIN {
    in_path = ARGV[1]
    mult = w19_env("PRICE_MULT", "2") + 0
    out_path = "priced.csv"
    rows_n = 0
    grand = 0
    if (csv_read_file(hdr, in_path) == 0) {
        csv_write_file(hdr, out_path)
        while (csv_read_file(rec, in_path) == 0) {
            rows_n++
            rec[2] = (rec[2] + 0) * mult
            grand += rec[2]
            csv_append_file(rec, out_path)
        }
    }
    close(in_path)
    close(out_path)
    printf("AWK_CSV:rows=%d:mult=%d:grand=%d\n", rows_n, mult, grand)
    exit 0
}
'''
    _run_repo_tasks(
        "tsuyoshi2/awk-csv",
        {"vendor/csv.awk": "csv.awk"},
        [
            {
                "pair_id": "w19-awk-tcsv-p1",
                "family": "w19-awk-tcsv",
                "entry_file": "main.awk",
                "entry_src": tcsv_entry,
                "id_a": "w19-awk-tcsv-p1a",
                "id_b": "w19-awk-tcsv-p1b",
                "argv_a": ["data/catalog.csv"],
                "argv_b": ["data/catalog.csv"],
                "world_a": {
                    "env": {"PRICE_MULT": "2"},
                    "fs": {"data/catalog.csv": "sku,price\n\"bolt,m6\",15\n\"nut,m6\",5\n"},
                },
                "world_b": {
                    "env": {"PRICE_MULT": "4"},
                    "fs": {"data/catalog.csv": "sku,price\n\"bolt,m6\",15\n\"nut,m6\",5\n"},
                },
                "handover_a": True,
            },
            {
                "pair_id": "w19-awk-tcsv-p2",
                "family": "w19-awk-tcsv",
                "entry_file": "main.awk",
                "entry_src": tcsv_entry,
                "id_a": "w19-awk-tcsv-p2a",
                "id_b": "w19-awk-tcsv-p2b",
                "argv_a": ["data/c2.csv"],
                "argv_b": ["data/c2.csv"],
                "world_a": {
                    "env": {"PRICE_MULT": "3"},
                    "fs": {"data/c2.csv": "sku,price\nvalve,20\nseal,10\n"},
                },
                "world_b": {
                    "env": {"PRICE_MULT": "3"},
                    "fs": {"data/c2.csv": "sku,price\nvalve,20\nseal,10\npump,30\n"},
                },
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 4. wernsey/d.awk — wrap prose paragraphs with real wrap.awk `fmt()` + write wrapped file
    wrap_entry = r'''# @include vendor/wrap.awk
# @include lib/w19_util.awk
BEGIN {
    W = w19_env("WRAP_WIDTH", "32") + 0
    out_file = "wrapped.txt"
    total_chars = 0
    para_cnt = 0
}
{
    if (length($0) > 0) {
        para_cnt++
        w = fmt($0)
        total_chars += length(w)
        print w > out_file
    }
}
END {
    close(out_file)
    printf("WRAP:width=%d:paras=%d:chars=%d\n", W, para_cnt, total_chars)
}
'''
    _run_repo_tasks(
        "wernsey/d.awk",
        {"vendor/wrap.awk": "wrap.awk", "vendor/xtract.awk": "xtract.awk"},
        [
            {
                "pair_id": "w19-awk-wrap-p1",
                "family": "w19-awk-wrap",
                "entry_file": "main.awk",
                "entry_src": wrap_entry,
                "id_a": "w19-awk-wrap-p1a",
                "id_b": "w19-awk-wrap-p1b",
                "argv_a": ["data/notes.txt"],
                "argv_b": ["data/notes.txt"],
                "world_a": {
                    "env": {"WRAP_WIDTH": "24"},
                    "fs": {"data/notes.txt": "The release pipeline verifies every real open source repository before shipping.\n"},
                },
                "world_b": {
                    "env": {"WRAP_WIDTH": "48"},
                    "fs": {"data/notes.txt": "The release pipeline verifies every real open source repository before shipping.\n"},
                },
                "handover_a": True,
            },
            {
                "pair_id": "w19-awk-wrap-p2",
                "family": "w19-awk-wrap",
                "entry_file": "main.awk",
                "entry_src": wrap_entry,
                "id_a": "w19-awk-wrap-p2a",
                "id_b": "w19-awk-wrap-p2b",
                "argv_a": ["data/doc.txt"],
                "argv_b": ["data/doc.txt"],
                "world_a": {
                    "env": {"WRAP_WIDTH": "20"},
                    "fs": {"data/doc.txt": "Alpha beta gamma delta epsilon zeta.\n"},
                },
                "world_b": {
                    "env": {"WRAP_WIDTH": "20"},
                    "fs": {"data/doc.txt": "Alpha beta gamma delta epsilon zeta.\nSecond paragraph with extra words.\n"},
                },
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 5. bitplane/awkdown — multi-file util.awk + utf8.awk + nodes.awk AST & HTML escaping (3 pairs = 6 tasks)
    awkdown_entry = r'''# @include vendor/util.awk
# @include vendor/utf8.awk
# @include vendor/nodes.awk
# @include lib/w19_util.awk
BEGIN {
    nodes_init()
    root_id = node_new("doc")
    strict = w19_env("STRICT_HTML", "1")
    out_file = "ast_out.html"
    items = 0
}
{
    line = trim($0)
    if (!is_blank(line)) {
        items++
        nid = node_new("item")
        esc = (strict == "1") ? html_escape(line) : line
        node_append_literal(nid, esc)
        node_set_attr(nid, "ascii", is_ascii_string(line) ? "1" : "0")
        node_append_child(root_id, nid)
        printf("<p data-ascii=\"%s\">%s</p>\n", node_attr_value(nid, "ascii"), esc) > out_file
    }
}
END {
    close(out_file)
    printf("AWKDOWN:items=%d:strict=%s:root=%d\n", items, strict, root_id)
}
'''
    _run_repo_tasks(
        "bitplane/awkdown",
        {
            "vendor/util.awk": "src/util.awk",
            "vendor/utf8.awk": "src/utf8.awk",
            "vendor/nodes.awk": "src/nodes.awk",
        },
        [
            {
                "pair_id": "w19-awk-awkdown-p1",
                "family": "w19-awk-awkdown",
                "entry_file": "main.awk",
                "entry_src": awkdown_entry,
                "id_a": "w19-awk-awkdown-p1a",
                "id_b": "w19-awk-awkdown-p1b",
                "argv_a": ["data/body.txt"],
                "argv_b": ["data/body.txt"],
                "world_a": {
                    "env": {"STRICT_HTML": "1"},
                    "fs": {"data/body.txt": "  Hello <world> & \"friends\"  \n\n  Plain line  \n"},
                },
                "world_b": {
                    "env": {"STRICT_HTML": "0"},
                    "fs": {"data/body.txt": "  Hello <world> & \"friends\"  \n\n  Plain line  \n"},
                },
                "handover_a": True,
            },
            {
                "pair_id": "w19-awk-awkdown-p2",
                "family": "w19-awk-awkdown",
                "entry_file": "main.awk",
                "entry_src": awkdown_entry,
                "id_a": "w19-awk-awkdown-p2a",
                "id_b": "w19-awk-awkdown-p2b",
                "argv_a": ["data/m1.txt", "data/m2.txt"],
                "argv_b": ["data/m1.txt", "data/m2.txt"],
                "world_a": {
                    "env": {"STRICT_HTML": "1"},
                    "fs": {"data/m1.txt": "a < b\n", "data/m2.txt": "c > d\n"},
                },
                "world_b": {
                    "env": {"STRICT_HTML": "1"},
                    "fs": {"data/m1.txt": "a < b\n", "data/m2.txt": "c > d\ne & f\n"},
                },
            },
            {
                "pair_id": "w19-awk-awkdown-p3",
                "family": "w19-awk-awkdown",
                "entry_file": "main.awk",
                "entry_src": awkdown_entry,
                "id_a": "w19-awk-awkdown-p3a",
                "id_b": "w19-awk-awkdown-p3b",
                "argv_a": ["data/u1.txt"],
                "argv_b": ["data/u1.txt"],
                "world_a": {
                    "env": {"STRICT_HTML": "1"},
                    "fs": {"data/u1.txt": "ascii-only\n"},
                },
                "world_b": {
                    "env": {"STRICT_HTML": "1"},
                    "fs": {"data/u1.txt": "café-utf8\n"},
                },
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 6. ko1nksm/shdotenv — multi-file POSIX AWK `.env` parser & exporter (3 pairs = 6 tasks)
    shdotenv_entry = r'''# @include vendor/lib.awk
# @include vendor/parser.awk
# @include lib/w19_util.awk
BEGIN {
    dialect("posix")
    out_file = "exported.env"
    prefix = w19_env("KEY_PREFIX", "")
    parsed = 0
}
{
    line = rtrim($0)
    if (line == "" || substr(line, 1, 1) == "#") next
    eq = index(line, "=")
    if (eq > 1) {
        k = trim(substr(line, 1, eq - 1))
        v = unquote(trim(substr(line, eq + 1)))
        if (prefix == "" || index(k, prefix) == 1) {
            parsed++
            keys[parsed] = k
            vals[k] = v
        }
    }
}
END {
    sort(keys)
    for (i = 1; i <= parsed; i++) {
        k = keys[i]
        printf("export %s=%s\n", k, quotes(vals[k])) > out_file
    }
    close(out_file)
    printf("SHDOTENV:parsed=%d:prefix=%s\n", parsed, prefix)
}
'''
    _run_repo_tasks(
        "ko1nksm/shdotenv",
        {
            "vendor/lib.awk": "src/lib.awk",
            "vendor/parser.awk": "src/parser.awk",
            "vendor/exporter.awk": "src/exporter.awk",
        },
        [
            {
                "pair_id": "w19-awk-shdotenv-p1",
                "family": "w19-awk-shdotenv",
                "entry_file": "main.awk",
                "entry_src": shdotenv_entry,
                "id_a": "w19-awk-shdotenv-p1a",
                "id_b": "w19-awk-shdotenv-p1b",
                "argv_a": ["cfg/app.env"],
                "argv_b": ["cfg/app.env"],
                "world_a": {
                    "env": {"KEY_PREFIX": "APP_"},
                    "fs": {"cfg/app.env": "# config\nAPP_HOST=\"svc.local\"\nAPP_PORT=8080\nDB_PASS='secret'\n"},
                },
                "world_b": {
                    "env": {"KEY_PREFIX": "DB_"},
                    "fs": {"cfg/app.env": "# config\nAPP_HOST=\"svc.local\"\nAPP_PORT=8080\nDB_PASS='secret'\n"},
                },
                "handover_a": True,
            },
            {
                "pair_id": "w19-awk-shdotenv-p2",
                "family": "w19-awk-shdotenv",
                "entry_file": "main.awk",
                "entry_src": shdotenv_entry,
                "id_a": "w19-awk-shdotenv-p2a",
                "id_b": "w19-awk-shdotenv-p2b",
                "argv_a": ["cfg/base.env", "cfg/override.env"],
                "argv_b": ["cfg/base.env", "cfg/override.env"],
                "world_a": {
                    "env": {"KEY_PREFIX": ""},
                    "fs": {
                        "cfg/base.env": "Z_KEY=1\nA_KEY=\"hello world\"\n",
                        "cfg/override.env": "B_KEY='two'\n",
                    },
                },
                "world_b": {
                    "env": {"KEY_PREFIX": "A_"},
                    "fs": {
                        "cfg/base.env": "Z_KEY=1\nA_KEY=\"hello world\"\n",
                        "cfg/override.env": "B_KEY='two'\n",
                    },
                },
            },
            {
                "pair_id": "w19-awk-shdotenv-p3",
                "family": "w19-awk-shdotenv",
                "entry_file": "main.awk",
                "entry_src": shdotenv_entry,
                "id_a": "w19-awk-shdotenv-p3a",
                "id_b": "w19-awk-shdotenv-p3b",
                "argv_a": ["cfg/prod.env"],
                "argv_b": ["cfg/prod.env"],
                "world_a": {
                    "env": {"KEY_PREFIX": "API_"},
                    "fs": {"cfg/prod.env": "API_URL=\"https://prod.example\"\nAPI_RETRY=3\n"},
                },
                "world_b": {
                    "env": {"KEY_PREFIX": "API_"},
                    "fs": {"cfg/prod.env": "API_URL=\"https://stage.example\"\n"},
                },
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 7. benhoyt/countwords — word-frequency tally across multi-file sandbox logs + deterministic report
    cw_entry = r'''# @include lib/w19_util.awk
BEGIN {
    min_cnt = w19_env("MIN_COUNT", "2") + 0
    out_file = "word_freq.txt"
}
{
    line = tolower($0)
    n = split(line, toks, /[^a-z0-9]+/)
    for (i = 1; i <= n; i++) {
        if (toks[i] != "") counts[toks[i]]++
    }
}
END {
    # Deterministic lexicographical sort of qualifying words
    m = 0
    for (w in counts) {
        if (counts[w] >= min_cnt) {
            m++
            words[m] = w
        }
    }
    for (i = 1; i <= m; i++) {
        for (j = i + 1; j <= m; j++) {
            if (words[j] < words[i]) {
                tmp = words[i]; words[i] = words[j]; words[j] = tmp
            }
        }
    }
    tot = 0
    for (i = 1; i <= m; i++) {
        w = words[i]
        tot += counts[w]
        printf("%s %d\n", w, counts[w]) > out_file
    }
    close(out_file)
    printf("COUNTWORDS:qual=%d:tot=%d:min=%d\n", m, tot, min_cnt)
}
'''
    _run_repo_tasks(
        "benhoyt/countwords",
        {"vendor/simple.awk": "simple.awk", "vendor/optimized.awk": "optimized.awk"},
        [
            {
                "pair_id": "w19-awk-countwords-p1",
                "family": "w19-awk-countwords",
                "entry_file": "main.awk",
                "entry_src": cw_entry,
                "id_a": "w19-awk-countwords-p1a",
                "id_b": "w19-awk-countwords-p1b",
                "argv_a": ["data/log1.txt", "data/log2.txt"],
                "argv_b": ["data/log1.txt", "data/log2.txt"],
                "world_a": {
                    "env": {"MIN_COUNT": "2"},
                    "fs": {
                        "data/log1.txt": "WARN timeout retry\nERROR timeout db\n",
                        "data/log2.txt": "WARN retry ok\n",
                    },
                },
                "world_b": {
                    "env": {"MIN_COUNT": "1"},
                    "fs": {
                        "data/log1.txt": "WARN timeout retry\nERROR timeout db\n",
                        "data/log2.txt": "WARN retry ok\n",
                    },
                },
                "handover_a": True,
            },
            {
                "pair_id": "w19-awk-countwords-p2",
                "family": "w19-awk-countwords",
                "entry_file": "main.awk",
                "entry_src": cw_entry,
                "id_a": "w19-awk-countwords-p2a",
                "id_b": "w19-awk-countwords-p2b",
                "argv_a": ["data/a.txt"],
                "argv_b": ["data/a.txt"],
                "world_a": {
                    "env": {"MIN_COUNT": "2"},
                    "fs": {"data/a.txt": "Cache hit cache miss cache hit\n"},
                },
                "world_b": {
                    "env": {"MIN_COUNT": "3"},
                    "fs": {"data/a.txt": "Cache hit cache miss cache hit\n"},
                },
            },
        ],
        rows=rows,
        errors=errors,
    )

    return rows, errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "awk.jsonl")
    args = ap.parse_args()
    rows, errors = build_all()
    write_shard(rows, args.out)
    print(f"[wave19/awk] DONE rows={len(rows)} errors={len(errors)} -> {args.out}", file=sys.stderr, flush=True)
    if errors:
        for e in errors:
            print(f"  ERR: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
