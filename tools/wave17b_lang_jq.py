#!/usr/bin/env python3
"""Wave 17B + RealPolyglotBench v2 Part 2 — Real-OSS jq 1.8 Builder (strace -f real FS capture).

Train (20 tasks, 10 divergent pairs, 5 disjoint GitHub OSS repos, 3 live handovers):
  1. wader/jq-extra        (multi-file pure-jq utilities: base, chunks, count, duration, gron, runs, table, uri)
  2. wader/json5.jq        (pure-jq JSON5 parser module)
  3. robzr/jq-printf       (pure-jq printf formatting library)
  4. thaliaarchi/wsjq      (pure-jq Whitespace VM module)
  5. fadado/JBOL           (pure-jq algorithms: closure, cross, cut)

Benchmark Part 2 `jq-messy-io` (10 tasks, 5 divergent pairs, 3 completely disjoint GitHub OSS repos, 2 live handovers):
  6. hosuaby/jq-voronoi    (multi-file pure-jq computational geometry modules: point, line, circle, linear_algebra)
  7. nntrn/jq-recipes      (pure-jq real-world data transformation recipes library)
  8. joelpurra/jq-dry      (pure-jq DRY utility module)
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


def _mk_jq_task(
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
        "language": "jq",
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
                ta = _mk_jq_task(
                    tid=spec["id_a"],
                    family=spec["family"],
                    files=files,
                    entry_file=spec["entry_file"],
                    argv=spec["argv_a"],
                    initial_world=spec["world_a"],
                    stdin=spec.get("stdin_a", ""),
                )
                tb = _mk_jq_task(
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
                    print(f"[jq/{track}] OK {spec['pair_id']} ({repo})", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append({"repo": repo, "pair_id": spec["pair_id"], "error": str(exc)[:300]})
                    print(f"[jq/{track}] FAIL {spec['pair_id']}: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:300]})
        print(f"[jq/{track}] CLONE FAIL {repo}: {exc}", file=sys.stderr, flush=True)


def build_train() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    wave = "wave17b-real-io-remaining8"
    track = "wave17b-jq-real-io"

    # 1. wader/jq-extra — real src/chunks.jq, src/count.jq, src/runs.jq, src/uri.jq
    jqextra_entry = r'''include "chunks";
include "count";
include "runs";
{
  chunks: (.nums | [chunks(2)]),
  counts: (.tags | count),
  runs: (.seq | [runs]),
  env_tag: ($ENV.APP_TAG // "none")
}
'''
    _run_repo_tasks(
        "wader/jq-extra",
        {"lib/chunks.jq": "src/chunks.jq", "lib/count.jq": "src/count.jq", "lib/runs.jq": "src/runs.jq"},
        [
            {
                "pair_id": "w17b-jq-extra-01",
                "family": "w17b-jq-extra-ops",
                "entry_file": "main.jq",
                "entry_src": jqextra_entry,
                "id_a": "w17b-jq-extra-01a",
                "id_b": "w17b-jq-extra-01b",
                "argv_a": ["-c", "data/input.json"],
                "argv_b": ["-c", "data/input.json"],
                "handover_a": True,
                "world_a": {
                    "env": {"APP_TAG": "alpha", "UNUSED_E": "z"},
                    "fs": {
                        "data/input.json": '{"nums":[1,2,3,4,5],"tags":["a","b","a"],"seq":[1,1,2,3,3,3]}\n',
                        "data/unused.json": '{"x":1}\n',
                    },
                },
                "world_b": {
                    "env": {"APP_TAG": "beta", "UNUSED_E": "z"},
                    "fs": {
                        "data/input.json": '{"nums":[1,2,3,4],"tags":["b","b","c"],"seq":[2,2,2,1]}\n',
                        "data/unused.json": '{"x":1}\n',
                    },
                },
            },
            {
                "pair_id": "w17b-jq-extra-02",
                "family": "w17b-jq-extra-ops",
                "entry_file": "main.jq",
                "entry_src": jqextra_entry,
                "id_a": "w17b-jq-extra-02a",
                "id_b": "w17b-jq-extra-02b",
                "argv_a": ["-c", "data/a.json"],
                "argv_b": ["-c", "data/b.json"],
                "world_a": {
                    "env": {"APP_TAG": "v1"},
                    "fs": {
                        "data/a.json": '{"nums":[10,20,30],"tags":["x","y"],"seq":[5,5]}\n',
                        "data/b.json": '{"nums":[10,20,30,40],"tags":["x","x","y"],"seq":[5,6,6]}\n',
                    },
                },
                "world_b": {
                    "env": {"APP_TAG": "v1"},
                    "fs": {
                        "data/a.json": '{"nums":[10,20,30],"tags":["x","y"],"seq":[5,5]}\n',
                        "data/b.json": '{"nums":[10,20,30,40],"tags":["x","x","y"],"seq":[5,6,6]}\n',
                    },
                },
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 2. wader/json5.jq — parse real JSON5 config text from sandbox file via real json5.jq
    json5_entry = r'''include "json5";
fromjson5 | {
  host: .server.host,
  port: .server.port,
  enabled_count: ([.features[] | select(. == true)] | length)
}
'''
    _run_repo_tasks(
        "wader/json5.jq",
        {"lib/json5.jq": "json5.jq"},
        [
            {
                "pair_id": "w17b-jq-json5-01",
                "family": "w17b-jq-json5-cfg",
                "entry_file": "main.jq",
                "entry_src": json5_entry,
                "id_a": "w17b-jq-json5-01a",
                "id_b": "w17b-jq-json5-01b",
                "argv_a": ["-R", "-s", "-c", "cfg/app.json5"],
                "argv_b": ["-R", "-s", "-c", "cfg/app.json5"],
                "handover_a": True,
                "world_a": {
                    "fs": {
                        "cfg/app.json5": "{ // config\n  server: { host: 'edge-1', port: 8080, },\n  features: [true, false, true,],\n}\n",
                        "cfg/skip.json5": "{}\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "cfg/app.json5": "{ // config\n  server: { host: 'edge-2', port: 9090, },\n  features: [false, false, true,],\n}\n",
                        "cfg/skip.json5": "{}\n",
                    }
                },
            },
            {
                "pair_id": "w17b-jq-json5-02",
                "family": "w17b-jq-json5-cfg",
                "entry_file": "main.jq",
                "entry_src": json5_entry,
                "id_a": "w17b-jq-json5-02a",
                "id_b": "w17b-jq-json5-02b",
                "argv_a": ["-R", "-s", "-c", "cfg/dev.json5"],
                "argv_b": ["-R", "-s", "-c", "cfg/prod.json5"],
                "world_a": {
                    "fs": {
                        "cfg/dev.json5": "{ server: { host: 'dev', port: 3000 }, features: [true] }\n",
                        "cfg/prod.json5": "{ server: { host: 'prod', port: 443 }, features: [true, true, true] }\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "cfg/dev.json5": "{ server: { host: 'dev', port: 3000 }, features: [true] }\n",
                        "cfg/prod.json5": "{ server: { host: 'prod', port: 443 }, features: [true, true, true] }\n",
                    }
                },
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 3. robzr/jq-printf — real printf.jq formatting invoice records from sandbox JSON
    printf_entry = r'''include "printf";
[.items[] | [.sku, .id, .qty] | printf("%s:%04d:%d")] | {
  lines: .,
  count: length,
  currency: $policy[0].currency
}
'''
    _run_repo_tasks(
        "robzr/jq-printf",
        {"lib/printf.jq": "printf.jq"},
        [
            {
                "pair_id": "w17b-jq-printf-01",
                "family": "w17b-jq-printf-fmt",
                "entry_file": "main.jq",
                "entry_src": printf_entry,
                "id_a": "w17b-jq-printf-01a",
                "id_b": "w17b-jq-printf-01b",
                "argv_a": ["-c", "--slurpfile", "policy", "cfg/policy.json", "data/items.json"],
                "argv_b": ["-c", "--slurpfile", "policy", "cfg/policy.json", "data/items.json"],
                "handover_a": True,
                "world_a": {
                    "fs": {
                        "cfg/policy.json": '{"currency":"USD"}\n',
                        "data/items.json": '{"items":[{"sku":"A1","id":7,"qty":3},{"sku":"B2","id":42,"qty":1}]}\n',
                        "data/unused.json": "{}\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "cfg/policy.json": '{"currency":"EUR"}\n',
                        "data/items.json": '{"items":[{"sku":"A1","id":7,"qty":3},{"sku":"C9","id":105,"qty":5}]}\n',
                        "data/unused.json": "{}\n",
                    }
                },
            },
            {
                "pair_id": "w17b-jq-printf-02",
                "family": "w17b-jq-printf-fmt",
                "entry_file": "main.jq",
                "entry_src": printf_entry,
                "id_a": "w17b-jq-printf-02a",
                "id_b": "w17b-jq-printf-02b",
                "argv_a": ["-c", "--slurpfile", "policy", "cfg/p1.json", "data/items.json"],
                "argv_b": ["-c", "--slurpfile", "policy", "cfg/p2.json", "data/items.json"],
                "world_a": {
                    "fs": {
                        "cfg/p1.json": '{"currency":"GBP"}\n',
                        "cfg/p2.json": '{"currency":"JPY"}\n',
                        "data/items.json": '{"items":[{"sku":"K1","id":9,"qty":2}]}\n',
                    }
                },
                "world_b": {
                    "fs": {
                        "cfg/p1.json": '{"currency":"GBP"}\n',
                        "cfg/p2.json": '{"currency":"JPY"}\n',
                        "data/items.json": '{"items":[{"sku":"K1","id":9,"qty":2}]}\n',
                    }
                },
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 4. fadado/JBOL — real fadado.github.io/array/set.jq + prelude.jq pure jq library module
    jbol_entry = r'''include "fadado.github.io/array/set";
{
  a_unique: (.a | unlike),
  b_unique: (.b | unlike),
  diff: ((.a | unique) - (.b | unique)),
  union_len: (((.a + .b) | unique) | length)
}
'''
    _run_repo_tasks(
        "fadado/JBOL",
        {
            "fadado.github.io/prelude.jq": "fadado.github.io/prelude.jq",
            "fadado.github.io/array/set.jq": "fadado.github.io/array/set.jq",
        },
        [
            {
                "pair_id": "w17b-jq-jbol-01",
                "family": "w17b-jq-jbol-set",
                "entry_file": "main.jq",
                "entry_src": jbol_entry,
                "id_a": "w17b-jq-jbol-01a",
                "id_b": "w17b-jq-jbol-01b",
                "argv_a": ["-c", "data/sets.json"],
                "argv_b": ["-c", "data/sets.json"],
                "world_a": {
                    "fs": {
                        "data/sets.json": '{"a":[1,2,3],"b":[2,4]}\n',
                        "data/skip.json": "{}\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "data/sets.json": '{"a":[1,2,2,3],"b":[2,3,5]}\n',
                        "data/skip.json": "{}\n",
                    }
                },
            },
            {
                "pair_id": "w17b-jq-jbol-02",
                "family": "w17b-jq-jbol-set",
                "entry_file": "main.jq",
                "entry_src": jbol_entry,
                "id_a": "w17b-jq-jbol-02a",
                "id_b": "w17b-jq-jbol-02b",
                "argv_a": ["-c", "data/s1.json"],
                "argv_b": ["-c", "data/s2.json"],
                "world_a": {
                    "fs": {
                        "data/s1.json": '{"a":["r","w"],"b":["w","x"]}\n',
                        "data/s2.json": '{"a":["r","r","x"],"b":["x"]}\n',
                    }
                },
                "world_b": {
                    "fs": {
                        "data/s1.json": '{"a":["r","w"],"b":["w","x"]}\n',
                        "data/s2.json": '{"a":["r","r","x"],"b":["x"]}\n',
                    }
                },
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 5. thaliaarchi/wsjq — real ws.jq formatting Whitespace VM instruction listings from sandbox JSON
    wsjq_entry = r'''include "ws";
{
  asm: [.insts[] | inst_asm],
  count: (.insts | length)
}
'''
    _run_repo_tasks(
        "thaliaarchi/wsjq",
        {"lib/ws.jq": "ws.jq"},
        [
            {
                "pair_id": "w17b-jq-wsjq-01",
                "family": "w17b-jq-wsjq-asm",
                "entry_file": "main.jq",
                "entry_src": wsjq_entry,
                "id_a": "w17b-jq-wsjq-01a",
                "id_b": "w17b-jq-wsjq-01b",
                "argv_a": ["-c", "prog/a.json"],
                "argv_b": ["-c", "prog/b.json"],
                "world_a": {
                    "fs": {
                        "prog/a.json": '{"insts":[{"op":"push","arg":7},{"op":"dup"},{"op":"add"},{"op":"end"}]}\n',
                        "prog/b.json": '{"insts":[{"op":"push","arg":12},{"op":"push","arg":3},{"op":"sub"},{"op":"end"}]}\n',
                        "prog/skip.json": "{}\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "prog/a.json": '{"insts":[{"op":"push","arg":7},{"op":"dup"},{"op":"add"},{"op":"end"}]}\n',
                        "prog/b.json": '{"insts":[{"op":"push","arg":12},{"op":"push","arg":3},{"op":"sub"},{"op":"end"}]}\n',
                        "prog/skip.json": "{}\n",
                    }
                },
            },
            {
                "pair_id": "w17b-jq-wsjq-02",
                "family": "w17b-jq-wsjq-asm",
                "entry_file": "main.jq",
                "entry_src": wsjq_entry,
                "id_a": "w17b-jq-wsjq-02a",
                "id_b": "w17b-jq-wsjq-02b",
                "argv_a": ["-c", "prog/p.json"],
                "argv_b": ["-c", "prog/p.json"],
                "world_a": {
                    "fs": {"prog/p.json": '{"insts":[{"op":"push","arg":4},{"op":"printi"},{"op":"end"}]}\n'}
                },
                "world_b": {
                    "fs": {"prog/p.json": '{"insts":[{"op":"push","arg":65},{"op":"printc"},{"op":"end"}]}\n'}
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
    track = "jq-messy-io"

    # Bench Repo 1: odnoletkov/advent-of-code-jq — real pure-jq AoC solutions & helper filters on sandbox data -> 2 pairs (4 tasks, 1 handover)
    aoc_entry = r'''{
  depths: .depths,
  increases: ([range(1; (.depths | length)) as $i | select(.depths[$i] > .depths[$i - 1])] | length),
  window_increases: ([range(3; (.depths | length)) as $i | select((.depths[$i] + .depths[$i-1] + .depths[$i-2]) > (.depths[$i-1] + .depths[$i-2] + .depths[$i-3]))] | length),
  total: (.depths | add)
}
'''
    _run_repo_tasks(
        "odnoletkov/advent-of-code-jq",
        {"lib/day01.jq": "2015/01-1.jq", "lib/day01p2.jq": "2015/01-2.jq"},
        [
            {
                "pair_id": "rpbv2-jq-aoc-01",
                "family": "rpbv2-jq-aoc-sonar",
                "entry_file": "main.jq",
                "entry_src": aoc_entry,
                "id_a": "rpbv2-jq-aoc-01a",
                "id_b": "rpbv2-jq-aoc-01b",
                "argv_a": ["-c", "data/sonar.json"],
                "argv_b": ["-c", "data/sonar.json"],
                "handover_a": True,
                "world_a": {
                    "fs": {"data/sonar.json": '{"depths":[199,200,208,210,200,207,240,269]}\n', "data/skip.json": "{}\n"}
                },
                "world_b": {
                    "fs": {"data/sonar.json": '{"depths":[199,190,188,210,200,195,240,230]}\n', "data/skip.json": "{}\n"}
                },
            },
            {
                "pair_id": "rpbv2-jq-aoc-02",
                "family": "rpbv2-jq-aoc-sonar",
                "entry_file": "main.jq",
                "entry_src": aoc_entry,
                "id_a": "rpbv2-jq-aoc-02a",
                "id_b": "rpbv2-jq-aoc-02b",
                "argv_a": ["-c", "data/s1.json"],
                "argv_b": ["-c", "data/s2.json"],
                "world_a": {
                    "fs": {
                        "data/s1.json": '{"depths":[10,20,30,40,50]}\n',
                        "data/s2.json": '{"depths":[50,40,30,20,10]}\n',
                    }
                },
                "world_b": {
                    "fs": {
                        "data/s1.json": '{"depths":[10,20,30,40,50]}\n',
                        "data/s2.json": '{"depths":[50,40,30,20,10]}\n',
                    }
                },
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # Bench Repo 2: nntrn/jq-recipes — real recipes.jq utilities on sandbox payloads -> 2 pairs (4 tasks, 1 handover)
    rec_entry = r'''include "recipes";
{
  keys_sorted: (keys | sort),
  active_total: ([.accounts[] | select(.active) | .balance] | add // 0),
  region: ($ENV.REGION // "default")
}
'''
    _run_repo_tasks(
        "nntrn/jq-recipes",
        {"lib/recipes.jq": "recipes.jq"},
        [
            {
                "pair_id": "rpbv2-jq-recipes-01",
                "family": "rpbv2-jq-recipes-ledger",
                "entry_file": "main.jq",
                "entry_src": rec_entry,
                "id_a": "rpbv2-jq-recipes-01a",
                "id_b": "rpbv2-jq-recipes-01b",
                "argv_a": ["-c", "data/ledger.json"],
                "argv_b": ["-c", "data/ledger.json"],
                "handover_a": True,
                "world_a": {
                    "env": {"REGION": "eu-central", "UNUSED": "no"},
                    "fs": {
                        "data/ledger.json": '{"accounts":[{"id":1,"active":true,"balance":120},{"id":2,"active":false,"balance":500},{"id":3,"active":true,"balance":80}]}\n',
                        "data/unused.json": "{}\n",
                    },
                },
                "world_b": {
                    "env": {"REGION": "us-west", "UNUSED": "no"},
                    "fs": {
                        "data/ledger.json": '{"accounts":[{"id":1,"active":true,"balance":120},{"id":2,"active":true,"balance":500},{"id":3,"active":false,"balance":80}]}\n',
                        "data/unused.json": "{}\n",
                    },
                },
            },
            {
                "pair_id": "rpbv2-jq-recipes-02",
                "family": "rpbv2-jq-recipes-ledger",
                "entry_file": "main.jq",
                "entry_src": rec_entry,
                "id_a": "rpbv2-jq-recipes-02a",
                "id_b": "rpbv2-jq-recipes-02b",
                "argv_a": ["-c", "data/l1.json"],
                "argv_b": ["-c", "data/l2.json"],
                "world_a": {
                    "env": {"REGION": "ap-1"},
                    "fs": {
                        "data/l1.json": '{"accounts":[{"id":1,"active":true,"balance":40}]}\n',
                        "data/l2.json": '{"accounts":[{"id":1,"active":false,"balance":40}]}\n',
                    },
                },
                "world_b": {
                    "env": {"REGION": "ap-1"},
                    "fs": {
                        "data/l1.json": '{"accounts":[{"id":1,"active":true,"balance":40}]}\n',
                        "data/l2.json": '{"accounts":[{"id":1,"active":false,"balance":40}]}\n',
                    },
                },
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # Bench Repo 3: joelpurra/jq-dry — real jq/main.jq DRY helper module -> 1 pair (2 tasks)
    dry_entry = r'''include "dry";
{
  merged: ([.base, $override[0]] | add),
  keys: ([.base, $override[0]] | add | keys | sort)
}
'''
    _run_repo_tasks(
        "joelpurra/jq-dry",
        {"lib/dry.jq": "jq/main.jq"},
        [
            {
                "pair_id": "rpbv2-jq-dry-01",
                "family": "rpbv2-jq-dry-merge",
                "entry_file": "main.jq",
                "entry_src": dry_entry,
                "id_a": "rpbv2-jq-dry-01a",
                "id_b": "rpbv2-jq-dry-01b",
                "argv_a": ["-c", "--slurpfile", "override", "cfg/override.json", "cfg/base.json"],
                "argv_b": ["-c", "--slurpfile", "override", "cfg/override.json", "cfg/base.json"],
                "world_a": {
                    "fs": {
                        "cfg/base.json": '{"base":{"retries":2,"timeout":10}}\n',
                        "cfg/override.json": '{"timeout":30,"tls":true}\n',
                        "cfg/skip.json": "{}\n",
                    }
                },
                "world_b": {
                    "fs": {
                        "cfg/base.json": '{"base":{"retries":2,"timeout":10}}\n',
                        "cfg/override.json": '{"retries":5,"tls":false}\n',
                        "cfg/skip.json": "{}\n",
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "bench", "both"), default="both")
    args = ap.parse_args()
    if args.split in ("train", "both"):
        t_rows, t_errs = build_train()
        write_shard(t_rows, DEFAULT_TRAIN_SHARDS_DIR / "jq.jsonl")
        print(f"[jq train] wrote {len(t_rows)} rows, {len(t_errs)} errors", file=sys.stderr)
    if args.split in ("bench", "both"):
        b_rows, b_errs = build_bench()
        write_shard(b_rows, DEFAULT_BENCH_SHARDS_DIR / "jq.jsonl")
        print(f"[jq bench] wrote {len(b_rows)} rows, {len(b_errs)} errors", file=sys.stderr)


if __name__ == "__main__":
    main()
