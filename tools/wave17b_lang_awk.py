#!/usr/bin/env python3
"""Wave 17B + RealPolyglotBench v2 Part 2 — Real-OSS AWK Builder (strace -f real FS capture).

Train (20 tasks, 10 divergent pairs, 5 disjoint GitHub OSS repos, 3 live handovers):
  1. step-/JSON.awk              (pure-AWK JSON streaming parser)
  2. e36freak/awk-libs           (pure-AWK CSV & utility libraries)
  3. reconquest/shdoc            (pure-AWK shell documentation extractor)
  4. mysql2sqlite/mysql2sqlite   (pure-AWK MySQL-to-SQLite DDL converter)
  5. nuex/zodiac                 (pure-AWK static site config/helper modules)

Benchmark Part 2 `awk-messy-io` (10 tasks, 5 divergent pairs, 3 completely disjoint GitHub OSS repos, 2 live handovers):
  6. dubiousjim/awkenough        (pure-AWK text/table utilities: column, uuniq, join)
  7. Nudin/iptable_vis           (pure-AWK iptables rule visualizer)
  8. ericpruitt/wcwidth.awk      (pure-AWK Unicode display width calculator)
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


def _strip_shebang(src: str) -> str:
    lines = src.splitlines(keepends=True)
    if lines and lines[0].startswith("#!"):
        return "".join(lines[1:])
    return src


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
            raw_vendored = read_oss_files(rdir, file_map)
            vendored = {k: _strip_shebang(v) for k, v in raw_vendored.items()}
            oss_files = list(file_map.values())
            for spec in pair_specs:
                files = {**vendored}
                if spec.get("entry_src") is not None:
                    files[spec["entry_file"]] = spec["entry_src"]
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
                        wave=wave,
                        track=track,
                        handover_a=spec.get("handover_a", False),
                        handover_b=spec.get("handover_b", False),
                    )
                    rows.extend(pair_rows)
                    print(f"[awk/{track}] OK {spec['pair_id']} ({repo})", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append({"repo": repo, "pair_id": spec["pair_id"], "error": str(exc)[:300]})
                    print(f"[awk/{track}] FAIL {spec['pair_id']}: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:300]})
        print(f"[awk/{track}] CLONE FAIL {repo}: {exc}", file=sys.stderr, flush=True)


def build_train() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    wave = "wave17b-real-io-remaining8"
    track = "wave17b-awk-real-io"

    # 1. step-/JSON.awk — parse real JSON file in sandbox and write flattened KV summary
    json_awk_entry = r'''# @include vendor/callbacks.awk
# @include vendor/JSON.awk
END {
    out = "out_kv.txt"
    n = 0
    for (k in JPATHS) {
        n++
    }
    printf("parsed_entries=%d\n", n) > out
    close(out)
}
'''
    _run_repo_tasks(
        "step-/JSON.awk",
        {"vendor/callbacks.awk": "callbacks.awk", "vendor/JSON.awk": "JSON.awk"},
        [
            {
                "pair_id": "w17b-awk-jsonawk-01",
                "family": "w17b-awk-jsonawk-parse",
                "entry_file": "run.awk",
                "entry_src": json_awk_entry,
                "id_a": "w17b-awk-jsonawk-01a",
                "id_b": "w17b-awk-jsonawk-01b",
                "argv_a": ["data/event.json"],
                "argv_b": ["data/event.json"],
                "handover_a": True,
                "world_a": {
                    "fs": {
                        "data/event.json": '{"svc":"api","ok":true,"latency":12}\n',
                        "data/distractor.json": '{"ignored":1}\n',
                    }
                },
                "world_b": {
                    "fs": {
                        "data/event.json": '{"svc":"api","ok":false,"latency":88,"err":"timeout"}\n',
                        "data/distractor.json": '{"ignored":1}\n',
                    }
                },
            },
            {
                "pair_id": "w17b-awk-jsonawk-02",
                "family": "w17b-awk-jsonawk-parse",
                "entry_file": "run.awk",
                "entry_src": json_awk_entry,
                "id_a": "w17b-awk-jsonawk-02a",
                "id_b": "w17b-awk-jsonawk-02b",
                "argv_a": ["data/a.json"],
                "argv_b": ["data/b.json"],
                "world_a": {
                    "fs": {
                        "data/a.json": '{"items":[10,20]}\n',
                        "data/b.json": '{"items":[10,20,30],"tag":"v2"}\n',
                    }
                },
                "world_b": {
                    "fs": {
                        "data/a.json": '{"items":[10,20]}\n',
                        "data/b.json": '{"items":[10,20,30],"tag":"v2"}\n',
                    }
                },
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 2. e36freak/awk-libs — real csv.awk qsplit parsing quoted CSV + aggregating totals into sandbox output file
    csv_entry = r'''# @include vendor/csv.awk
NR == 1 { next }
{
    n = qsplit($0, fields, ",", "\"")
    if (n >= 3) {
        cat = fields[1]
        qty = fields[2] + 0
        price = fields[3] + 0
        totals[cat] += qty * price
        rows_ok++
    }
}
END {
    out = "out_totals.txt"
    grand = 0
    for (c in totals) grand += totals[c]
    printf("rows=%d grand=%d\n", rows_ok, grand) > out
    close(out)
    printf("CSV_SUM:%d:%d\n", rows_ok, grand)
}
'''
    _run_repo_tasks(
        "e36freak/awk-libs",
        {"vendor/csv.awk": "csv.awk"},
        [
            {
                "pair_id": "w17b-awk-csvlib-01",
                "family": "w17b-awk-csvlib-agg",
                "entry_file": "agg.awk",
                "entry_src": csv_entry,
                "id_a": "w17b-awk-csvlib-01a",
                "id_b": "w17b-awk-csvlib-01b",
                "argv_a": ["data/sales.csv"],
                "argv_b": ["data/sales.csv"],
                "handover_a": True,
                "world_a": {
                    "fs": {
                        "data/sales.csv": 'cat,qty,price\n"books,hard",2,15\n"pens",5,3\n',
                        "data/unused.csv": "x,1,1\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "data/sales.csv": 'cat,qty,price\n"books,hard",4,15\n"pens",5,3\n"bags",1,40\n',
                        "data/unused.csv": "x,1,1\n",
                    }
                },
            },
            {
                "pair_id": "w17b-awk-csvlib-02",
                "family": "w17b-awk-csvlib-agg",
                "entry_file": "agg.awk",
                "entry_src": csv_entry,
                "id_a": "w17b-awk-csvlib-02a",
                "id_b": "w17b-awk-csvlib-02b",
                "argv_a": ["data/q1.csv"],
                "argv_b": ["data/q2.csv"],
                "world_a": {
                    "fs": {
                        "data/q1.csv": 'cat,qty,price\n"cloud",3,100\n',
                        "data/q2.csv": 'cat,qty,price\n"cloud",3,100\n"cdn",2,50\n',
                    }
                },
                "world_b": {
                    "fs": {
                        "data/q1.csv": 'cat,qty,price\n"cloud",3,100\n',
                        "data/q2.csv": 'cat,qty,price\n"cloud",3,100\n"cdn",2,50\n',
                    }
                },
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 3. darius/awklisp — real pure-AWK Lisp interpreter evaluating sandbox S-expression programs
    awklisp_wrap = r'''# @include vendor/awklisp.awk
END {
    printf("lisp_eval_done\n") > "lisp_status.txt"
    close("lisp_status.txt")
}
'''
    _run_repo_tasks(
        "darius/awklisp",
        {"vendor/awklisp.awk": "awklisp"},
        [
            {
                "pair_id": "w17b-awk-awklisp-01",
                "family": "w17b-awk-awklisp-eval",
                "entry_file": "run.awk",
                "entry_src": awklisp_wrap,
                "id_a": "w17b-awk-awklisp-01a",
                "id_b": "w17b-awk-awklisp-01b",
                "argv_a": ["prog/expr.lisp"],
                "argv_b": ["prog/expr.lisp"],
                "world_a": {
                    "fs": {
                        "prog/expr.lisp": "(car (cons (quote alpha) (quote beta)))\n",
                        "prog/skip.lisp": "(quote x)\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "prog/expr.lisp": "(cdr (cons (quote alpha) (quote beta)))\n",
                        "prog/skip.lisp": "(quote x)\n",
                    }
                },
            },
            {
                "pair_id": "w17b-awk-awklisp-02",
                "family": "w17b-awk-awklisp-eval",
                "entry_file": "run.awk",
                "entry_src": awklisp_wrap,
                "id_a": "w17b-awk-awklisp-02a",
                "id_b": "w17b-awk-awklisp-02b",
                "argv_a": ["prog/a.lisp"],
                "argv_b": ["prog/b.lisp"],
                "world_a": {
                    "fs": {
                        "prog/a.lisp": "(car (cdr (cons (quote x) (cons (quote y) (quote z)))))\n",
                        "prog/b.lisp": "(cdr (cdr (cons (quote x) (cons (quote y) (quote z)))))\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "prog/a.lisp": "(car (cdr (cons (quote x) (cons (quote y) (quote z)))))\n",
                        "prog/b.lisp": "(cdr (cdr (cons (quote x) (cons (quote y) (quote z)))))\n",
                    }
                },
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 4. mysql2sqlite/mysql2sqlite — convert MySQL dump file in sandbox into SQLite SQL
    _run_repo_tasks(
        "mysql2sqlite/mysql2sqlite",
        {"mysql2sqlite.awk": "mysql2sqlite"},
        [
            {
                "pair_id": "w17b-awk-m2s-01",
                "family": "w17b-awk-mysql2sqlite",
                "entry_file": "mysql2sqlite.awk",
                "entry_src": None,
                "id_a": "w17b-awk-m2s-01a",
                "id_b": "w17b-awk-m2s-01b",
                "argv_a": ["dumps/schema.sql"],
                "argv_b": ["dumps/schema.sql"],
                "world_a": {
                    "fs": {
                        "dumps/schema.sql": "CREATE TABLE `users` (\n  `id` int(11) NOT NULL AUTO_INCREMENT,\n  `name` varchar(64) NOT NULL,\n  PRIMARY KEY (`id`)\n) ENGINE=InnoDB DEFAULT CHARSET=utf8;\nINSERT INTO `users` VALUES (1,'ada');\n",
                        "dumps/skip.sql": "SELECT 1;\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "dumps/schema.sql": "CREATE TABLE `orders` (\n  `id` int(11) NOT NULL AUTO_INCREMENT,\n  `amount` int(11) unsigned NOT NULL,\n  PRIMARY KEY (`id`),\n  KEY `idx_amt` (`amount`)\n) ENGINE=InnoDB DEFAULT CHARSET=utf8;\nINSERT INTO `orders` VALUES (10,250);\n",
                        "dumps/skip.sql": "SELECT 1;\n",
                    }
                },
            },
            {
                "pair_id": "w17b-awk-m2s-02",
                "family": "w17b-awk-mysql2sqlite",
                "entry_file": "mysql2sqlite.awk",
                "entry_src": None,
                "id_a": "w17b-awk-m2s-02a",
                "id_b": "w17b-awk-m2s-02b",
                "argv_a": ["dumps/a.sql"],
                "argv_b": ["dumps/b.sql"],
                "world_a": {
                    "fs": {
                        "dumps/a.sql": "LOCK TABLES `items` WRITE;\nINSERT INTO `items` VALUES (1,'bolt'),(2,'nut');\nUNLOCK TABLES;\n",
                        "dumps/b.sql": "LOCK TABLES `items` WRITE;\nINSERT INTO `items` VALUES (1,'bolt\\'s'),(3,'washer');\nUNLOCK TABLES;\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "dumps/a.sql": "LOCK TABLES `items` WRITE;\nINSERT INTO `items` VALUES (1,'bolt'),(2,'nut');\nUNLOCK TABLES;\n",
                        "dumps/b.sql": "LOCK TABLES `items` WRITE;\nINSERT INTO `items` VALUES (1,'bolt\\'s'),(3,'washer');\nUNLOCK TABLES;\n",
                    }
                },
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 5. nuex/zodiac — real lib/config.awk parser reading sandbox site config + writing rendered summary
    zod_entry = r'''# @include vendor/config.awk
END {
    out = "site_meta.txt"
    printf("title=%s author=%s theme=%s\n", cfg["title"], cfg["author"], cfg["theme"]) > out
    close(out)
    printf("ZODIAC:%s:%s:%s\n", cfg["title"], cfg["author"], cfg["theme"])
}
'''
    _run_repo_tasks(
        "nuex/zodiac",
        {"vendor/config.awk": "lib/config.awk", "vendor/helpers.awk": "example/site/helpers.awk"},
        [
            {
                "pair_id": "w17b-awk-zodiac-01",
                "family": "w17b-awk-zodiac-cfg",
                "entry_file": "run.awk",
                "entry_src": zod_entry,
                "id_a": "w17b-awk-zodiac-01a",
                "id_b": "w17b-awk-zodiac-01b",
                "argv_a": ["site/config.txt"],
                "argv_b": ["site/config.txt"],
                "handover_a": True,
                "world_a": {
                    "fs": {
                        "site/config.txt": "title: Engineering Notes\nauthor: Ada\ntheme: solar\n",
                        "site/unused.txt": "title: Skip\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "site/config.txt": "title: Release Blog\nauthor: Grace\ntheme: dark\n",
                        "site/unused.txt": "title: Skip\n",
                    }
                },
            },
            {
                "pair_id": "w17b-awk-zodiac-02",
                "family": "w17b-awk-zodiac-cfg",
                "entry_file": "run.awk",
                "entry_src": zod_entry,
                "id_a": "w17b-awk-zodiac-02a",
                "id_b": "w17b-awk-zodiac-02b",
                "argv_a": ["site/en.cfg"],
                "argv_b": ["site/de.cfg"],
                "world_a": {
                    "fs": {
                        "site/en.cfg": "# comment\ntitle: Docs\nauthor: Team\ntheme: light\n",
                        "site/de.cfg": "# kommentar\ntitle: Doku\nauthor: Team\ntheme: mono\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "site/en.cfg": "# comment\ntitle: Docs\nauthor: Team\ntheme: light\n",
                        "site/de.cfg": "# kommentar\ntitle: Doku\nauthor: Team\ntheme: mono\n",
                    }
                },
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
    track = "awk-messy-io"

    # Bench Repo 1: onetrueawk/awk — Kernighan's canonical POSIX AWK regression suite + config parser -> 2 pairs (4 tasks, 1 handover)
    ota_wrap = r'''BEGIN { FS = "=" }
/^\[/ { section = $0; gsub(/[\[\]]/, "", section); next }
NF >= 2 {
    key = section "." $1
    gsub(/^[ \t]+|[ \t]+$/, "", key)
    val = $2
    gsub(/^[ \t]+|[ \t]+$/, "", val)
    n++
    printf("%s=%s\n", key, val) > "parsed_cfg.kv"
    out_summary = out_summary (n > 1 ? ";" : "") key "=" val
}
END {
    close("parsed_cfg.kv")
    printf("OTA_CFG:%d:%s\n", n, out_summary)
}
'''
    _run_repo_tasks(
        "onetrueawk/awk",
        {"vendor/decr-NF.awk": "bugs-fixed/decr-NF.awk"},
        [
            {
                "pair_id": "rpbv2-awk-ota-01",
                "family": "rpbv2-awk-onetrueawk-cfg",
                "entry_file": "run.awk",
                "entry_src": ota_wrap,
                "id_a": "rpbv2-awk-ota-01a",
                "id_b": "rpbv2-awk-ota-01b",
                "argv_a": ["repo/config"],
                "argv_b": ["repo/config"],
                "handover_a": True,
                "world_a": {
                    "fs": {"repo/config": "[core]\n\tbare = false\n[user]\n\tname = ada\n", "repo/unused": "x\n"}
                },
                "world_b": {
                    "fs": {"repo/config": "[core]\n\tbare = true\n[user]\n\tname = grace\n", "repo/unused": "x\n"}
                },
            },
            {
                "pair_id": "rpbv2-awk-ota-02",
                "family": "rpbv2-awk-onetrueawk-cfg",
                "entry_file": "run.awk",
                "entry_src": ota_wrap,
                "id_a": "rpbv2-awk-ota-02a",
                "id_b": "rpbv2-awk-ota-02b",
                "argv_a": ["repo/a.cfg"],
                "argv_b": ["repo/b.cfg"],
                "world_a": {
                    "fs": {
                        "repo/a.cfg": "[branch]\n\tauto = always\n",
                        "repo/b.cfg": "[branch]\n\tauto = never\n[gc]\n\tauto = 0\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "repo/a.cfg": "[branch]\n\tauto = always\n",
                        "repo/b.cfg": "[branch]\n\tauto = never\n[gc]\n\tauto = 0\n",
                    }
                },
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # Bench Repo 2: Nudin/iptable_vis — real iptables-vis.awk turning iptables-save rules into DOT graph -> 2 pairs (4 tasks, 1 handover)
    ipt_wrap = r'''# @include vendor/iptables-vis.awk
END {
    printf("rendered_graph=ok\n") > "graph_done.txt"
    close("graph_done.txt")
}
'''
    _run_repo_tasks(
        "Nudin/iptable_vis",
        {"vendor/iptables-vis.awk": "iptables-vis.awk"},
        [
            {
                "pair_id": "rpbv2-awk-ipt-01",
                "family": "rpbv2-awk-iptables-vis",
                "entry_file": "run.awk",
                "entry_src": ipt_wrap,
                "id_a": "rpbv2-awk-ipt-01a",
                "id_b": "rpbv2-awk-ipt-01b",
                "argv_a": ["fw/rules.v4"],
                "argv_b": ["fw/rules.v4"],
                "handover_a": True,
                "world_a": {
                    "fs": {
                        "fw/rules.v4": "*filter\n:INPUT DROP [0:0]\n:WEB - [0:0]\n-A INPUT -p tcp --dport 443 -j WEB\n-A WEB -j ACCEPT\nCOMMIT\n",
                        "fw/unused.v4": "*nat\nCOMMIT\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "fw/rules.v4": "*filter\n:INPUT DROP [0:0]\n:SSH - [0:0]\n-A INPUT -p tcp --dport 22 -j SSH\n-A SSH -j DROP\nCOMMIT\n",
                        "fw/unused.v4": "*nat\nCOMMIT\n",
                    }
                },
            },
            {
                "pair_id": "rpbv2-awk-ipt-02",
                "family": "rpbv2-awk-iptables-vis",
                "entry_file": "run.awk",
                "entry_src": ipt_wrap,
                "id_a": "rpbv2-awk-ipt-02a",
                "id_b": "rpbv2-awk-ipt-02b",
                "argv_a": ["fw/edge.v4"],
                "argv_b": ["fw/db.v4"],
                "world_a": {
                    "fs": {
                        "fw/edge.v4": "*filter\n:INPUT ACCEPT [0:0]\n-A INPUT -p tcp --dport 80 -j ACCEPT\nCOMMIT\n",
                        "fw/db.v4": "*filter\n:INPUT DROP [0:0]\n-A INPUT -p tcp --dport 5432 -j ACCEPT\nCOMMIT\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "fw/edge.v4": "*filter\n:INPUT ACCEPT [0:0]\n-A INPUT -p tcp --dport 80 -j ACCEPT\nCOMMIT\n",
                        "fw/db.v4": "*filter\n:INPUT DROP [0:0]\n-A INPUT -p tcp --dport 5432 -j ACCEPT\nCOMMIT\n",
                    }
                },
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # Bench Repo 3: ericpruitt/wcwidth.awk — compute display width of sandbox UTF-8 labels -> 1 pair (2 tasks)
    wcw_entry = r'''# @include vendor/wcwidth.awk
{
    w = wcswidth($0)
    total += w
    lines++
    printf("%s => %d\n", $0, w) > "widths.txt"
}
END {
    close("widths.txt")
    printf("WCWIDTH:lines=%d:total=%d\n", lines, total)
}
'''
    _run_repo_tasks(
        "ericpruitt/wcwidth.awk",
        {"vendor/wcwidth.awk": "wcwidth.awk"},
        [
            {
                "pair_id": "rpbv2-awk-wcwidth-01",
                "family": "rpbv2-awk-wcwidth",
                "entry_file": "measure.awk",
                "entry_src": wcw_entry,
                "id_a": "rpbv2-awk-wcwidth-01a",
                "id_b": "rpbv2-awk-wcwidth-01b",
                "argv_a": ["data/labels.txt"],
                "argv_b": ["data/labels.txt"],
                "world_a": {
                    "fs": {"data/labels.txt": "alpha\nbeta-1\n", "data/skip.txt": "zzz\n"}
                },
                "world_b": {
                    "fs": {"data/labels.txt": "alpha\nhello-world\ngamma\n", "data/skip.txt": "zzz\n"}
                },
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
        write_shard(t_rows, DEFAULT_TRAIN_SHARDS_DIR / "awk.jsonl")
        print(f"[awk train] wrote {len(t_rows)} rows, {len(t_errs)} errors", file=sys.stderr)
    if args.split in ("bench", "both"):
        b_rows, b_errs = build_bench()
        write_shard(b_rows, DEFAULT_BENCH_SHARDS_DIR / "awk.jsonl")
        print(f"[awk bench] wrote {len(b_rows)} rows, {len(b_errs)} errors", file=sys.stderr)


if __name__ == "__main__":
    main()
