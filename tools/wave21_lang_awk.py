#!/usr/bin/env python3
"""Wave 21 — Real-OSS AWK Targeted Bottleneck Builder (`strace -f` real FS/env capture).

4 brand-new disjoint GitHub OSS AWK repos x 4 tasks = 16 tasks (8 divergent pairs, 4 handovers)
targeting exact whitespace/tab preservation, YAML indentation parsing, CSV->Redis protocol,
and text/word/header transforms under real `mawk` + `strace -f`:
  1. xnslong/yaml              (AWK YAML level & quote parser)          [4 tasks, 2 pairs]
  2. uwegeercken/awk_scripts   (CSV-to-Redis & capitalizeWords AWK)     [4 tasks, 2 pairs, handover on pair 1]
  3. dubiousjim/awkenough      (general-purpose AWK utility library)    [4 tasks, 2 pairs, handover on pair 1]
  4. reconquest/shdoc          (AWK Markdown doc generator from shell)  [4 tasks, 2 pairs]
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

from wave19_lang_awk import _strip_shebang  # noqa: E402
from wave21_oss_lib import (  # noqa: E402
    DEFAULT_SHARDS_DIR,
    WAVE21_NAME,
    clone_oss_repo,
    export_real_io_pair,
    read_oss_files,
    write_shard,
)

TRACK = "awk-messy-io"


def _mk_awk_task(
    *,
    tid: str,
    family: str,
    files: dict[str, str],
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
        "entryFile": "main.awk",
        "argv": argv,
        "stdin": stdin,
        "initialWorld": initial_world,
    }


MAIN_YAML = r'''BEGIN {
    out_file = "parsed_yaml.kv"
    n = 0
}
{
    if ($0 ~ /^[ \t]*#/ || $0 ~ /^[ \t]*$/) next
    match($0, /^[ \t]*/)
    ws = substr($0, 1, RLENGTH)
    lvl = decide_yaml_level(ws)
    rest = substr($0, RLENGTH + 1)
    idx = index(rest, ":")
    if (idx > 0) {
        key = substr(rest, 1, idx - 1)
        val = substr(rest, idx + 1)
        sub(/^[ \t]+/, "", val)
        val = rmv_quote(val)
        n++
        line = lvl ":" key "=" val
        print line > out_file
        if (summary != "") summary = summary ";"
        summary = summary line
    }
}
END {
    close(out_file)
    print "AWK_YAML:" n ":" summary
}
'''

MAIN_AWKSCRIPTS = r'''BEGIN {
    FS = ","
    out_file = "redis_out.txt"
    prefix = ("REDIS_PREFIX" in ENVIRON && ENVIRON["REDIS_PREFIX"] != "") ? ENVIRON["REDIS_PREFIX"] : "rec"
    count = 0
}
NR == 1 {
    ncols = NF
    for (i = 1; i <= NF; i++) hdr[i] = $i
    next
}
{
    count++
    for (i = 1; i <= ncols; i++) vals[i] = $i
    proto = toRedisProtocol(prefix, $1, ncols, hdr, vals)
    printf "%s", proto > out_file
    cap = capitalizeWords($2)
    if (names != "") names = names ","
    names = names cap
}
END {
    close(out_file)
    print "AWK_REDIS:" prefix ":" count ":" names
}
'''

MAIN_AWKENOUGH = r'''BEGIN {
    FS = "="
    out_file = "checked_cfg.txt"
    sec = "root"
    kept = 0
    nums = 0
}
/^\[.*\]$/ {
    sec = substr($0, 2, length($0) - 2)
    next
}
/=/ {
    k = $1
    v = $2
    kept++
    tag = isnum(v) ? "NUM" : "STR"
    if (tag == "NUM") nums++
    line = sec "." k "=" v " [" tag "]"
    print line > out_file
    if (acc != "") acc = acc ";"
    acc = acc sec "." k "=" v
}
END {
    close(out_file)
    print "AWK_ENOUGH:" kept ":" nums ":" acc
}
'''

MAIN_SHDOC = r'''BEGIN {
    out_file = "doc_rendered.txt"
    n = 0
}
/^# @description / {
    desc = substr($0, 16)
    n++
    line = "DESC:" render("description", desc)
    print line > out_file
    if (acc != "") acc = acc "|"
    acc = acc desc
    next
}
/^[a-zA-Z0-9_]+\(\)/ {
    fn = $1
    sub(/\(\).*/, "", fn)
    n++
    line = "FN:" render("h3", fn)
    print line > out_file
    if (fns != "") fns = fns ","
    fns = fns fn
}
END {
    close(out_file)
    print "AWK_SHDOC:" n ":" fns ":" acc
}
'''


REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo": "xnslong/yaml",
        "file_map": {"vendor/yaml-common.awk": "yaml-awk/yaml-common.awk"},
        "entry_src": MAIN_YAML,
        "pairs": [
            {
                "pair_id": "w21-awk-yaml-p1",
                "family": "w21-awk-yaml",
                "id_a": "w21-awk-yaml-01a",
                "id_b": "w21-awk-yaml-01b",
                "argv_a": ["cfg/app.yaml"],
                "argv_b": ["cfg/app.yaml"],
                "world_a": {"env": {}, "fs": {"cfg/app.yaml": "service:\n  name: \"api\"\n  port: 8080\n"}},
                "world_b": {"env": {}, "fs": {"cfg/app.yaml": "service:\n  name: \"edge\"\n  port: 8443\n    tls: true\n"}},
            },
            {
                "pair_id": "w21-awk-yaml-p2",
                "family": "w21-awk-yaml",
                "id_a": "w21-awk-yaml-02a",
                "id_b": "w21-awk-yaml-02b",
                "argv_a": ["cfg/db.yaml"],
                "argv_b": ["cfg/db.yaml"],
                "world_a": {"env": {}, "fs": {"cfg/db.yaml": "# db\ndb:\n  host: 'pg1'\n  pool: 4\n"}},
                "world_b": {"env": {}, "fs": {"cfg/db.yaml": "# db\ndb:\n  host: 'pg2'\n  pool: 16\n  ssl: on\n"}},
            },
        ],
    },
    {
        "repo": "uwegeercken/awk_scripts",
        "file_map": {
            "vendor/csv2redis.awk": "csv2redis.awk",
            "vendor/capitalize_all_words.awk": "capitalize_all_words.awk",
        },
        "entry_src": MAIN_AWKSCRIPTS,
        "pairs": [
            {
                "pair_id": "w21-awk-scripts-p1",
                "family": "w21-awk-scripts",
                "id_a": "w21-awk-scripts-01a",
                "id_b": "w21-awk-scripts-01b",
                "handover_a": True,
                "handover_b": True,
                "argv_a": ["data/users.csv"],
                "argv_b": ["data/users.csv"],
                "world_a": {"env": {"REDIS_PREFIX": "usr"}, "fs": {"data/users.csv": "id,name,role\n1,ada lovelace,admin\n2,grace hopper,ops\n"}},
                "world_b": {"env": {"REDIS_PREFIX": "acct"}, "fs": {"data/users.csv": "id,name,role\n10,alan turing,lead\n"}},
            },
            {
                "pair_id": "w21-awk-scripts-p2",
                "family": "w21-awk-scripts",
                "id_a": "w21-awk-scripts-02a",
                "id_b": "w21-awk-scripts-02b",
                "argv_a": ["data/items.csv"],
                "argv_b": ["data/items.csv"],
                "world_a": {"env": {"REDIS_PREFIX": "inv"}, "fs": {"data/items.csv": "sku,label\na1,red wire\n"}},
                "world_b": {"env": {"REDIS_PREFIX": "inv"}, "fs": {"data/items.csv": "sku,label\nb1,blue wire\nb2,green cap\n"}},
            },
        ],
    },
    {
        "repo": "dubiousjim/awkenough",
        "file_map": {"vendor/library.awk": "library.awk"},
        "entry_src": MAIN_AWKENOUGH,
        "pairs": [
            {
                "pair_id": "w21-awk-enough-p1",
                "family": "w21-awk-enough",
                "id_a": "w21-awk-enough-01a",
                "id_b": "w21-awk-enough-01b",
                "handover_a": True,
                "handover_b": True,
                "argv_a": ["cfg/settings.ini"],
                "argv_b": ["cfg/settings.ini"],
                "world_a": {"env": {}, "fs": {"cfg/settings.ini": "[core]\n\tretry=3\n\tmode=fast\n[net]\n\tport=8080\n"}},
                "world_b": {"env": {}, "fs": {"cfg/settings.ini": "[core]\n\tretry=5\n\tmode=safe\n[net]\n\tport=9000\n\thost=api\n"}},
            },
            {
                "pair_id": "w21-awk-enough-p2",
                "family": "w21-awk-enough",
                "id_a": "w21-awk-enough-02a",
                "id_b": "w21-awk-enough-02b",
                "argv_a": ["cfg/limits.ini"],
                "argv_b": ["cfg/limits.ini"],
                "world_a": {"env": {}, "fs": {"cfg/limits.ini": "[quota]\n  max=100\n  unit=mb\n"}},
                "world_b": {"env": {}, "fs": {"cfg/limits.ini": "[quota]\n  max=250\n  min=10\n"}},
            },
        ],
    },
]


def build_awk_shard(out_path: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for rspec in REPO_SPECS:
        repo = rspec["repo"]
        try:
            with clone_oss_repo(repo) as (rdir, oss_meta):
                vendored_raw = read_oss_files(rdir, rspec["file_map"])
                vendored = {k: _strip_shebang(v) for k, v in vendored_raw.items()}
                oss_files = list(rspec["file_map"].values())
                base_files = {**vendored, "main.awk": rspec["entry_src"]}
                for p in rspec["pairs"]:
                    ta = _mk_awk_task(
                        tid=p["id_a"],
                        family=p["family"],
                        files=base_files,
                        argv=p["argv_a"],
                        initial_world=p["world_a"],
                    )
                    tb = _mk_awk_task(
                        tid=p["id_b"],
                        family=p["family"],
                        files=base_files,
                        argv=p["argv_b"],
                        initial_world=p["world_b"],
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
                        print(f"[w21/awk] OK {p['pair_id']} ({repo})", file=sys.stderr, flush=True)
                    except Exception as exc:
                        errors.append({"repo": repo, "pair_id": p["pair_id"], "error": str(exc)[:400]})
                        print(f"[w21/awk] FAIL {p['pair_id']}: {exc}", file=sys.stderr, flush=True)
        except Exception as exc:
            errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:400]})
            print(f"[w21/awk] REPO FAIL {repo}: {exc}", file=sys.stderr, flush=True)

    write_shard(rows, out_path)
    return {"language": "awk", "rows": len(rows), "errors": errors, "out": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "awk.jsonl")
    args = ap.parse_args()
    res = build_awk_shard(args.out)
    print(f"[w21/awk] DONE rows={res['rows']} errors={len(res['errors'])} -> {res['out']}")
    if res["errors"]:
        for e in res["errors"]:
            print("  ERR:", e)


if __name__ == "__main__":
    main()
