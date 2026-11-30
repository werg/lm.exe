#!/usr/bin/env python3
"""Wave 20B: Deep Real-OSS Multi-File Whole-Codebase (15-60 files, 40-180 KB) + `context.handover` JS/TS/Python Pack.

Targets RealExecBench v1 `whole-codebase-65k` and `context-handover` bottlenecks:
- 96 real-OSS multi-file tasks (48 JS/TS + 48 Python) across 24 brand-new disjoint GitHub OSS repos
  (12 JS/TS + 12 Python, strictly 0 overlap with all 7 frozen benchmarks and prior corpora).
- Shallow-clones 1 repo at a time into `/tmp/wave20-oss/<slug>`, extracts 15-60 real OSS files
  totaling 40-180 KB, runs the real OSS oracle directly, and immediately `rm -rf`s the clone.
- 100% real external side effects (env.get, fs.readText, kv.get, http.request, kv.set, fs.writeText,
  platform.log/platform.console.log) with 48 divergent causal pairs.
- 64/96 tasks (66.7%) enable `context.handover` (48 1-hop + 16 2-hop chained) with exact
  `metadata.handoverSegments` (`segment0`, `segment1`[, `segment2`]) captured verbatim from the live
  bridge's `compactedMessages` (merged single `user` message + harness-verified call tally).
- 32/96 tasks exercise full-window (`enableHandover: false`) whole-codebase 40-180 KB navigation.
- 100% 2x live-bridge replay-verified, 100% exact 65,536-token Inkling SFT preflighted across
  `expand_handover_sft_examples`, and 0-leakage verified against ALL 7 frozen benchmarks.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "training"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from tinker_js.adapter import TinkerAdapter
from tinker_js.runner import atomic_json, expand_handover_sft_examples, write_jsonl
from tinker_py.codebase import normalized_multifile_source_hash
from tinker_py.execution import TINKER_PY_EXECUTION_SCHEMA
from wave20_audit_lib import audit_zero_leakage_vs_7_benchmarks

DEFAULT_CLONE_ROOT = Path("/tmp/wave20-oss")
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "wave20-spec-and-deep-handover"
ORACLE_MJS = REPO_ROOT / "tools" / "wave20b-oss-oracle.mjs"
INKLING_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_INKLING_CONTEXT_TOKENS = 65536

MIN_TOTAL_FILES = 15
MAX_TOTAL_FILES = 60
MIN_CODEBASE_BYTES = 40_000
MAX_CODEBASE_BYTES = 180_000
TARGET_CODEBASE_BYTES = 115_000


def _json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _js_codebase_source_hash(files: dict[str, str], entry_file: str, entry: str) -> str:
    ordered = [[p, files[p]] for p in sorted(files.keys())]
    return _sha256(_json_compact({"entryFile": entry_file, "entry": entry, "files": ordered}))


# ---------------------------------------------------------------------------
# 24 Brand-New Disjoint Real GitHub OSS Repo Specs (12 JS/TS + 12 Python)
# ---------------------------------------------------------------------------

JS_OSS_SPECS: list[dict[str, Any]] = [
    {
        "family": "wave20b-ts-oss-fpts-either",
        "repo": "gcanti/fp-ts",
        "repo_key": "gcanti__fp-ts",
        "lang": "ts",
        "subs": ["src"],
        "pinned": ["src/Either.ts", "src/Option.ts", "src/function.ts", "src/Array.ts"],
        "target_p1": "src/Either.ts",
        "target_p2": "src/Option.ts",
        "entity": "fpts_pipe", "env_key": "FPTS_ZONE", "kv_prefix": "fpt", "fs_dir": "/fpts",
        "http_host": "https://fpts.internal/v1", "threshold": 680, "alt_bonus": 80, "entry": "evaluateEitherPipe",
    },
    {
        "family": "wave20b-ts-oss-uuid-identity",
        "repo": "uuidjs/uuid",
        "repo_key": "uuidjs__uuid",
        "lang": "ts",
        "subs": ["src"],
        "pinned": ["src/v5.ts", "src/validate.ts", "src/version.ts", "src/parse.ts"],
        "target_p1": "src/v5.ts",
        "target_p2": "src/validate.ts",
        "entity": "uuid_claim", "env_key": "UUID_STAGE", "kv_prefix": "uid", "fs_dir": "/uuid",
        "http_host": "https://identity.internal/v1", "threshold": 660, "alt_bonus": 75, "entry": "mintIdentityBatch",
    },
    {
        "family": "wave20b-ts-oss-rrule-schedule",
        "repo": "jakubroztocil/rrule",
        "repo_key": "jakubroztocil__rrule",
        "lang": "ts",
        "subs": ["src"],
        "pinned": ["src/rrule.ts", "src/datetime.ts", "src/dateutil.ts"],
        "target_p1": "src/datetime.ts",
        "target_p2": "src/rrule.ts",
        "entity": "cron_slot", "env_key": "RRULE_CELL", "kv_prefix": "rrl", "fs_dir": "/rrule",
        "http_host": "https://schedule.internal/v2", "threshold": 650, "alt_bonus": 72, "entry": "expandRecurrencePlan",
    },
    {
        "family": "wave20b-ts-oss-graphlib-route",
        "repo": "dagrejs/graphlib",
        "repo_key": "dagrejs__graphlib",
        "lang": "ts",
        "subs": ["lib"],
        "pinned": ["lib/graph.ts", "lib/alg/dijkstra.ts", "lib/alg/topsort.ts"],
        "target_p1": "lib/alg/dijkstra.ts",
        "target_p2": "lib/alg/topsort.ts",
        "entity": "dag_route", "env_key": "GRAPH_REGION", "kv_prefix": "grl", "fs_dir": "/graphlib",
        "http_host": "https://topology.internal/v1", "threshold": 640, "alt_bonus": 76, "entry": "planDirectedRoute",
    },
    {
        "family": "wave20b-ts-oss-mobx-reactive",
        "repo": "mobxjs/mobx",
        "repo_key": "mobxjs__mobx",
        "lang": "ts",
        "subs": ["packages/mobx/src"],
        "pinned": ["packages/mobx/src/mobx.ts", "packages/mobx/src/api/observable.ts", "packages/mobx/src/api/computed.ts"],
        "target_p1": "packages/mobx/src/api/observable.ts",
        "target_p2": "packages/mobx/src/api/computed.ts",
        "entity": "mobx_box", "env_key": "MOBX_ENV", "kv_prefix": "mbx", "fs_dir": "/mobx",
        "http_host": "https://reactive.internal/v1", "threshold": 670, "alt_bonus": 78, "entry": "recomputeObservableBox",
    },
    {
        "family": "wave20b-js-oss-async-queue",
        "repo": "caolan/async",
        "repo_key": "caolan__async",
        "lang": "js",
        "subs": ["lib"],
        "pinned": ["lib/mapValues.js", "lib/internal/onlyOnce.js", "lib/mapValuesLimit.js", "lib/eachOfLimit.js"],
        "target_p1": "lib/mapValues.js",
        "target_p2": "lib/internal/onlyOnce.js",
        "entity": "async_job", "env_key": "ASYNC_ZONE", "kv_prefix": "asy", "fs_dir": "/async",
        "http_host": "https://jobs.internal/v1", "threshold": 620, "alt_bonus": 70, "entry": "dispatchAsyncValues",
    },
    {
        "family": "wave20b-ts-oss-hono-router",
        "repo": "honojs/hono",
        "repo_key": "honojs__hono",
        "lang": "ts",
        "subs": ["src/utils", "src/router"],
        "pinned": ["src/utils/url.ts", "src/utils/cookie.ts", "src/utils/encode.ts"],
        "target_p1": "src/utils/url.ts",
        "target_p2": "src/utils/cookie.ts",
        "entity": "edge_req", "env_key": "HONO_POP", "kv_prefix": "hno", "fs_dir": "/hono",
        "http_host": "https://edge.internal/v1", "threshold": 690, "alt_bonus": 82, "entry": "inspectEdgeRequest",
    },
    {
        "family": "wave20b-ts-oss-jotai-store",
        "repo": "pmndrs/jotai",
        "repo_key": "pmndrs__jotai",
        "lang": "ts",
        "subs": ["src"],
        "pinned": ["src/vanilla/atom.ts", "src/vanilla/store.ts", "src/vanilla/internals.ts"],
        "target_p1": "src/vanilla/atom.ts",
        "target_p2": "src/vanilla/store.ts",
        "entity": "atom_state", "env_key": "JOTAI_CELL", "kv_prefix": "jti", "fs_dir": "/jotai",
        "http_host": "https://atoms.internal/v1", "threshold": 630, "alt_bonus": 74, "entry": "reconcileAtomGraph",
    },
    {
        "family": "wave20b-ts-oss-tspattern-match",
        "repo": "gvergnaud/ts-pattern",
        "repo_key": "gvergnaud__ts-pattern",
        "lang": "ts",
        "subs": ["src"],
        "pinned": ["src/index.ts", "src/match.ts", "src/patterns.ts"],
        "target_p1": "src/match.ts",
        "target_p2": "src/patterns.ts",
        "entity": "pat_rule", "env_key": "TSPAT_STAGE", "kv_prefix": "tsp", "fs_dir": "/tspattern",
        "http_host": "https://rules.internal/v1", "threshold": 660, "alt_bonus": 78, "entry": "classifyPatternBatch",
    },
    {
        "family": "wave20b-ts-oss-estoolkit-util",
        "repo": "toss/es-toolkit",
        "repo_key": "toss__es-toolkit",
        "lang": "ts",
        "subs": ["src/array", "src/math", "src/string"],
        "pinned": ["src/array/chunk.ts", "src/math/sumBy.ts", "src/string/camelCase.ts"],
        "target_p1": "src/array/chunk.ts",
        "target_p2": "src/string/camelCase.ts",
        "entity": "kit_slice", "env_key": "ESTK_ZONE", "kv_prefix": "esk", "fs_dir": "/estoolkit",
        "http_host": "https://toolkit.internal/v1", "threshold": 650, "alt_bonus": 72, "entry": "aggregateToolkitSlice",
    },
    {
        "family": "wave20b-ts-oss-consola-tree",
        "repo": "unjs/consola",
        "repo_key": "unjs__consola",
        "lang": "ts",
        "subs": ["src"],
        "pinned": ["src/index.ts", "src/consola.ts", "src/utils/string.ts", "src/utils/tree.ts"],
        "target_p1": "src/utils/string.ts",
        "target_p2": "src/utils/tree.ts",
        "entity": "cns_tree", "env_key": "CNS_ENV", "kv_prefix": "cns", "fs_dir": "/consola",
        "http_host": "https://logger.internal/v1", "threshold": 640, "alt_bonus": 70, "entry": "formatConsolaReport",
    },
    {
        "family": "wave20b-ts-oss-runtypes-guard",
        "repo": "pelotom/runtypes",
        "repo_key": "pelotom__runtypes",
        "lang": "ts",
        "subs": ["src"],
        "pinned": ["src/index.ts", "src/Object.ts", "src/Array.ts", "src/Union.ts"],
        "target_p1": "src/Object.ts",
        "target_p2": "src/Union.ts",
        "entity": "rt_guard", "env_key": "RT_REGION", "kv_prefix": "rtp", "fs_dir": "/runtypes",
        "http_host": "https://runtypes.internal/v1", "threshold": 670, "alt_bonus": 76, "entry": "guardTypedPayload",
    },
]

PY_OSS_SPECS: list[dict[str, Any]] = [
    {
        "family": "wave20b-py-oss-mistune-md",
        "repo": "lepture/mistune",
        "repo_key": "lepture__mistune",
        "subs": ["src/mistune"],
        "pinned": ["src/mistune/__init__.py", "src/mistune/core.py", "src/mistune/markdown.py"],
        "target_p1": "src/mistune/markdown.py",
        "target_p2": "src/mistune/core.py",
        "entity": "md_doc", "env_key": "MISTUNE_ZONE", "kv_prefix": "mst", "fs_dir": "/mistune",
        "http_host": "https://markdown.internal/v1", "threshold": 680, "alt_bonus": 78, "entry": "render_markdown_batch",
    },
    {
        "family": "wave20b-py-oss-sqlparse-fmt",
        "repo": "andialbrecht/sqlparse",
        "repo_key": "andialbrecht__sqlparse",
        "subs": ["sqlparse"],
        "pinned": ["sqlparse/__init__.py", "sqlparse/lexer.py", "sqlparse/sql.py"],
        "target_p1": "sqlparse/lexer.py",
        "target_p2": "sqlparse/sql.py",
        "entity": "sql_stmt", "env_key": "SQLP_STAGE", "kv_prefix": "sqp", "fs_dir": "/sqlparse",
        "http_host": "https://sqlfmt.internal/v1", "threshold": 660, "alt_bonus": 74, "entry": "normalize_sql_batch",
    },
    {
        "family": "wave20b-py-oss-attrs-model",
        "repo": "python-attrs/attrs",
        "repo_key": "python-attrs__attrs",
        "subs": ["src/attr", "src/attrs"],
        "pinned": ["src/attr/__init__.py", "src/attr/_funcs.py", "src/attr/validators.py"],
        "target_p1": "src/attr/_funcs.py",
        "target_p2": "src/attr/validators.py",
        "entity": "attr_rec", "env_key": "ATTRS_CELL", "kv_prefix": "atr", "fs_dir": "/attrs",
        "http_host": "https://models.internal/v1", "threshold": 650, "alt_bonus": 72, "entry": "validate_attr_record",
    },
    {
        "family": "wave20b-py-oss-rich-markup",
        "repo": "Textualize/rich",
        "repo_key": "Textualize__rich",
        "subs": ["rich"],
        "pinned": ["rich/text.py", "rich/markup.py", "rich/style.py", "rich/color.py"],
        "target_p1": "rich/markup.py",
        "target_p2": "rich/text.py",
        "entity": "rich_span", "env_key": "RICH_REGION", "kv_prefix": "rch", "fs_dir": "/rich",
        "http_host": "https://render.internal/v1", "threshold": 670, "alt_bonus": 76, "entry": "measure_rich_markup",
    },
    {
        "family": "wave20b-py-oss-chardet-enc",
        "repo": "chardet/chardet",
        "repo_key": "chardet__chardet",
        "subs": ["src/chardet"],
        "pinned": ["src/chardet/__init__.py", "src/chardet/detector.py", "src/chardet/enums.py"],
        "target_p1": "src/chardet/detector.py",
        "target_p2": "src/chardet/enums.py",
        "entity": "enc_probe", "env_key": "CHARDET_ENV", "kv_prefix": "chd", "fs_dir": "/chardet",
        "http_host": "https://encoding.internal/v1", "threshold": 640, "alt_bonus": 70, "entry": "detect_payload_charset",
    },
    {
        "family": "wave20b-py-oss-tqdm-meter",
        "repo": "tqdm/tqdm",
        "repo_key": "tqdm__tqdm",
        "subs": ["tqdm"],
        "pinned": ["tqdm/__init__.py", "tqdm/std.py", "tqdm/utils.py"],
        "target_p1": "tqdm/std.py",
        "target_p2": "tqdm/utils.py",
        "entity": "meter_tick", "env_key": "TQDM_ZONE", "kv_prefix": "tqm", "fs_dir": "/tqdm",
        "http_host": "https://metrics.internal/v1", "threshold": 630, "alt_bonus": 72, "entry": "format_progress_meter",
    },
    {
        "family": "wave20b-py-oss-urllib3-url",
        "repo": "urllib3/urllib3",
        "repo_key": "urllib3__urllib3",
        "subs": ["src/urllib3"],
        "pinned": ["src/urllib3/util/url.py", "src/urllib3/_collections.py", "src/urllib3/util/retry.py"],
        "target_p1": "src/urllib3/util/url.py",
        "target_p2": "src/urllib3/_collections.py",
        "entity": "url_route", "env_key": "URL3_STAGE", "kv_prefix": "ul3", "fs_dir": "/urllib3",
        "http_host": "https://routing.internal/v1", "threshold": 660, "alt_bonus": 78, "entry": "audit_upstream_url",
    },
    {
        "family": "wave20b-py-oss-mpmath-prec",
        "repo": "mpmath/mpmath",
        "repo_key": "mpmath__mpmath",
        "subs": ["mpmath"],
        "pinned": ["mpmath/__init__.py", "mpmath/ctx_mp.py", "mpmath/functions/functions.py"],
        "target_p1": "mpmath/ctx_mp.py",
        "target_p2": "mpmath/functions/functions.py",
        "entity": "mp_series", "env_key": "MPM_CELL", "kv_prefix": "mpm", "fs_dir": "/mpmath",
        "http_host": "https://numerics.internal/v1", "threshold": 650, "alt_bonus": 74, "entry": "evaluate_precision_sum",
    },
    {
        "family": "wave20b-py-oss-pygments-lex",
        "repo": "pygments/pygments",
        "repo_key": "pygments__pygments",
        "subs": ["pygments"],
        "pinned": ["pygments/__init__.py", "pygments/lexer.py", "pygments/token.py", "pygments/lexers/data.py"],
        "target_p1": "pygments/lexer.py",
        "target_p2": "pygments/token.py",
        "entity": "lex_stream", "env_key": "PYG_ZONE", "kv_prefix": "pyg", "fs_dir": "/pygments",
        "http_host": "https://syntax.internal/v1", "threshold": 670, "alt_bonus": 76, "entry": "tokenize_json_snippet",
    },
    {
        "family": "wave20b-py-oss-docutils-rst",
        "repo": "docutils/docutils",
        "repo_key": "docutils__docutils",
        "subs": ["docutils/docutils"],
        "pinned": ["docutils/docutils/nodes.py", "docutils/docutils/utils/__init__.py"],
        "target_p1": "docutils/docutils/nodes.py",
        "target_p2": "docutils/docutils/utils/__init__.py",
        "entity": "rst_tree", "env_key": "DOCU_REGION", "kv_prefix": "dcu", "fs_dir": "/docutils",
        "http_host": "https://docs.internal/v1", "threshold": 640, "alt_bonus": 72, "entry": "build_docutils_section",
    },
    {
        "family": "wave20b-py-oss-requests-hdr",
        "repo": "psf/requests",
        "repo_key": "psf__requests",
        "subs": ["src/requests"],
        "pinned": ["src/requests/structures.py", "src/requests/utils.py", "src/requests/cookies.py"],
        "target_p1": "src/requests/structures.py",
        "target_p2": "src/requests/utils.py",
        "entity": "hdr_links", "env_key": "REQ_STAGE", "kv_prefix": "req", "fs_dir": "/requests",
        "http_host": "https://headers.internal/v1", "threshold": 660, "alt_bonus": 76, "entry": "inspect_header_links",
    },
    {
        "family": "wave20b-py-oss-pytest-expr",
        "repo": "pytest-dev/pytest",
        "repo_key": "pytest-dev__pytest",
        "subs": ["src/_pytest"],
        "pinned": ["src/_pytest/mark/expression.py", "src/_pytest/outcomes.py", "src/_pytest/stash.py"],
        "target_p1": "src/_pytest/mark/expression.py",
        "target_p2": "src/_pytest/stash.py",
        "entity": "mark_expr", "env_key": "PYT_CELL", "kv_prefix": "pyt", "fs_dir": "/pytest",
        "http_host": "https://markers.internal/v1", "threshold": 650, "alt_bonus": 74, "entry": "evaluate_mark_selector",
    },
]


# ---------------------------------------------------------------------------
# Git Clone (1 repo at a time), License Detection & Python OSS Oracle
# ---------------------------------------------------------------------------

def _clone_single_repo(clone_root: Path, repo: str, repo_key: str) -> tuple[Path, str, str]:
    clone_root.mkdir(parents=True, exist_ok=True)
    repo_dir = clone_root / repo_key
    shutil.rmtree(repo_dir, ignore_errors=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", f"https://github.com/{repo}.git", str(repo_dir)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    commit = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()
    lic = _detect_license(repo_dir)
    return repo_dir, commit, lic


def _detect_license(repo_dir: Path) -> str:
    for name in ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING", "COPYING.txt", "LICENSE.rst"):
        p = repo_dir / name
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore")[:2000].lower()
            if "mit license" in txt or "permission is hereby granted, free of charge" in txt:
                return "MIT"
            if "apache license" in txt:
                return "Apache-2.0"
            if "isc license" in txt:
                return "ISC"
            if "bsd" in txt or "redistribution and use in source and binary forms" in txt:
                return "BSD"
            if "gnu lesser general public license" in txt or "lgpl" in txt:
                return "LGPL"
            if "gnu general public license" in txt:
                return "GPL"
            if "python software foundation" in txt:
                return "PSF"
            if "public domain" in txt:
                return "Public-Domain"
    return "OSS-Permissive"


import types


def _clear_modules_under(prefix: str) -> None:
    for k in list(sys.modules.keys()):
        if k == prefix or k.startswith(prefix + "."):
            sys.modules.pop(k, None)


def _inject_stub_version(pkg: str, version: str = "0.0.0") -> None:
    mod = types.ModuleType(f"{pkg}._version")
    mod.__version__ = version  # type: ignore[attr-defined]
    mod.version = version  # type: ignore[attr-defined]
    mod.__version_tuple__ = (0, 0, 0)  # type: ignore[attr-defined]
    mod.version_tuple = (0, 0, 0)  # type: ignore[attr-defined]
    sys.modules[f"{pkg}._version"] = mod


def _run_py_oss_oracle(repo_dir: Path, repo_key: str, p1: dict[str, Any], p2: dict[str, Any]) -> dict[str, Any]:
    items: list[int] = list(p1["items"])
    w = int(p1["weight"])
    pid = str(p1["id"])
    reg = str(p1["region"])
    items_sum = sum(x * w for x in items)

    if repo_key == "lepture__mistune":
        sp = str(repo_dir / "src")
        _clear_modules_under("mistune")
        sys.path.insert(0, sp)
        try:
            import mistune  # type: ignore[import-not-found]
            md = mistune.create_markdown()
            html1 = md(f"# {pid}\n\n- {reg}\n- weight={w}\n- sum={items_sum}\n")
            li_cnt = html1.count("<li>")
            metric1 = items_sum + len(html1) + li_cnt * 13
            html2 = md(f"**{p2['verdict']}** `{p2['routeMode']}` ({p2['finalScore']})")
            return {
                "ossP1Tag": f"mistune:li={li_cnt}:len={len(html1)}",
                "ossP1Metric": metric1,
                "ossP2Digest": f"mst2:{p2['verdict']}:hlen={len(html2)}",
            }
        finally:
            if sp in sys.path:
                sys.path.remove(sp)
            _clear_modules_under("mistune")

    if repo_key == "andialbrecht__sqlparse":
        sp = str(repo_dir)
        _clear_modules_under("sqlparse")
        sys.path.insert(0, sp)
        try:
            import sqlparse  # type: ignore[import-not-found]
            q1 = f"select id, score from {reg.replace('-', '_')}_ledger where batch = '{pid}' and w >= {w};"
            fmt1 = sqlparse.format(q1, keyword_case="upper")
            parsed1 = sqlparse.parse(fmt1)[0]
            tok_cnt = len(list(parsed1.flatten()))
            metric1 = items_sum + tok_cnt * 5
            fmt2 = sqlparse.format(
                f"update verdicts set state = '{p2['verdict']}', score = {p2['finalScore']} where seq = {p2['nextSeq']};",
                keyword_case="upper",
            )
            return {
                "ossP1Tag": f"sqlp:type={parsed1.get_type()}:toks={tok_cnt}",
                "ossP1Metric": metric1,
                "ossP2Digest": f"sqp2:{p2['verdict']}:len={len(fmt2)}",
            }
        finally:
            if sp in sys.path:
                sys.path.remove(sp)
            _clear_modules_under("sqlparse")

    if repo_key == "python-attrs__attrs":
        sp = str(repo_dir / "src")
        _clear_modules_under("attr")
        _clear_modules_under("attrs")
        sys.path.insert(0, sp)
        try:
            import attr  # type: ignore[import-not-found]
            @attr.define
            class BatchRec:
                bid: str = attr.field(validator=attr.validators.instance_of(str))
                region: str = attr.field(validator=attr.validators.instance_of(str))
                weight: int = attr.field(validator=attr.validators.ge(1))
                total: int = attr.field(validator=attr.validators.instance_of(int))

            rec = BatchRec(bid=pid, region=reg, weight=w, total=items_sum)
            d1 = attr.asdict(rec)
            metric1 = d1["total"] + len(d1["bid"]) * 7 + d1["weight"] * 11
            rec2 = BatchRec(bid=p2["verdict"], region=p2["routeMode"], weight=max(1, p2["nextSeq"]), total=p2["finalScore"])
            d2 = attr.asdict(rec2)
            return {
                "ossP1Tag": f"attrs:fields={len(d1)}:reg={d1['region']}",
                "ossP1Metric": metric1,
                "ossP2Digest": f"atr2:{d2['bid']}:{d2['region']}:{d2['total']}",
            }
        finally:
            if sp in sys.path:
                sys.path.remove(sp)
            _clear_modules_under("attr")
            _clear_modules_under("attrs")

    if repo_key == "Textualize__rich":
        sp = str(repo_dir)
        _clear_modules_under("rich")
        sys.path.insert(0, sp)
        try:
            from rich.markup import render  # type: ignore[import-not-found]
            t1 = render(f"[bold green]{pid}[/bold green] ([cyan]{reg}[/cyan]): w={w}")
            metric1 = items_sum + len(t1.plain) * 4 + len(t1.spans) * 19
            t2 = render(f"[bold]{p2['verdict']}[/bold]:{p2['routeMode']}:{p2['finalScore']}")
            return {
                "ossP1Tag": f"rich:plain={len(t1.plain)}:spans={len(t1.spans)}",
                "ossP1Metric": metric1,
                "ossP2Digest": f"rch2:{t2.plain}:sp={len(t2.spans)}",
            }
        finally:
            if sp in sys.path:
                sys.path.remove(sp)
            _clear_modules_under("rich")

    if repo_key == "chardet__chardet":
        sp = str(repo_dir / "src")
        _clear_modules_under("chardet")
        _inject_stub_version("chardet")
        sys.path.insert(0, sp)
        try:
            import chardet  # type: ignore[import-not-found]
            raw1 = f"batch={pid} region={reg} weight={w} items={items}".encode("utf-8")
            det1 = chardet.detect(raw1)
            enc1 = str(det1.get("encoding") or "ascii").lower()
            metric1 = items_sum + len(raw1) * 2 + len(enc1) * 7
            raw2 = f"verdict={p2['verdict']} mode={p2['routeMode']} score={p2['finalScore']} café".encode("utf-8")
            det2 = chardet.detect(raw2)
            enc2 = str(det2.get("encoding") or "utf-8").lower()
            return {
                "ossP1Tag": f"chardet:enc={enc1}:bytes={len(raw1)}",
                "ossP1Metric": metric1,
                "ossP2Digest": f"chd2:{p2['verdict']}:{enc2}:{len(raw2)}",
            }
        finally:
            if sp in sys.path:
                sys.path.remove(sp)
            _clear_modules_under("chardet")

    if repo_key == "tqdm__tqdm":
        sp = str(repo_dir)
        _clear_modules_under("tqdm")
        sys.path.insert(0, sp)
        try:
            from tqdm.std import tqdm as TqdmStd  # type: ignore[import-not-found]
            interval1 = TqdmStd.format_interval(items[0] * 10 + w)
            sizeof1 = TqdmStd.format_sizeof(items_sum * 1024, suffix="B")
            meter1 = TqdmStd.format_meter(items[0], items[0] + items[1], elapsed=float(w * 5), ncols=40, ascii=True)
            metric1 = items_sum + len(interval1) * 9 + len(meter1)
            iv2 = TqdmStd.format_interval(abs(p2["finalScore"]) + p2["nextSeq"])
            return {
                "ossP1Tag": f"tqdm:iv={interval1}:sz={sizeof1}",
                "ossP1Metric": metric1,
                "ossP2Digest": f"tqm2:{p2['verdict']}:iv={iv2}",
            }
        finally:
            if sp in sys.path:
                sys.path.remove(sp)
            _clear_modules_under("tqdm")

    if repo_key == "urllib3__urllib3":
        sp = str(repo_dir / "src")
        _clear_modules_under("urllib3")
        _inject_stub_version("urllib3")
        sys.path.insert(0, sp)
        try:
            from urllib3.util.url import parse_url  # type: ignore[import-not-found]
            from urllib3._collections import HTTPHeaderDict  # type: ignore[import-not-found]
            u1 = parse_url(f"https://{reg}.svc.local:8443/v2/{pid}?w={w}&cnt={len(items)}")
            hd = HTTPHeaderDict({"X-Region": reg, "X-Batch": pid})
            hd.add("X-Weight", str(w))
            metric1 = items_sum + len(u1.request_uri) * 3 + len(hd) * 17
            u2 = parse_url(f"https://{p2['verdict']}.svc.local/{p2['routeMode']}/{p2['finalScore']}")
            return {
                "ossP1Tag": f"url3:host={u1.host}:port={u1.port}:hdrs={len(hd)}",
                "ossP1Metric": metric1,
                "ossP2Digest": f"ul3_2:{u2.host}{u2.path}",
            }
        finally:
            if sp in sys.path:
                sys.path.remove(sp)
            _clear_modules_under("urllib3")

    if repo_key == "mpmath__mpmath":
        sp = str(repo_dir)
        _clear_modules_under("mpmath")
        _inject_stub_version("mpmath")
        sys.path.insert(0, sp)
        try:
            import mpmath  # type: ignore[import-not-found]
            mpmath.mp.dps = 15
            fib_n = int(mpmath.fibonacci(8 + (items[0] % 7)))
            root_str = mpmath.nstr(mpmath.sqrt(items_sum), 6)
            metric1 = items_sum + (fib_n % 199)
            fib2 = int(mpmath.fibonacci(6 + (abs(p2["finalScore"]) % 9)))
            return {
                "ossP1Tag": f"mpmath:fib={fib_n}:sqrt={root_str}",
                "ossP1Metric": metric1,
                "ossP2Digest": f"mpm2:{p2['verdict']}:fib={fib2}:{p2['finalScore']}",
            }
        finally:
            if sp in sys.path:
                sys.path.remove(sp)
            _clear_modules_under("mpmath")

    if repo_key == "pygments__pygments":
        sp = str(repo_dir)
        _clear_modules_under("pygments")
        sys.path.insert(0, sp)
        try:
            from pygments.lexers.data import JsonLexer  # type: ignore[import-not-found]
            snippet = _json_compact({"id": pid, "region": reg, "weight": w, "items": items})
            toks = list(JsonLexer().get_tokens(snippet))
            metric1 = items_sum + len(toks) * 4
            snip2 = _json_compact({"verdict": p2["verdict"], "mode": p2["routeMode"], "score": p2["finalScore"]})
            toks2 = list(JsonLexer().get_tokens(snip2))
            return {
                "ossP1Tag": f"pyg:toks={len(toks)}:len={len(snippet)}",
                "ossP1Metric": metric1,
                "ossP2Digest": f"pyg2:{p2['verdict']}:toks={len(toks2)}",
            }
        finally:
            if sp in sys.path:
                sys.path.remove(sp)
            _clear_modules_under("pygments")

    if repo_key == "docutils__docutils":
        sp = str(repo_dir / "docutils")
        _clear_modules_under("docutils")
        sys.path.insert(0, sp)
        try:
            from docutils import nodes  # type: ignore[import-not-found]
            sec = nodes.section(ids=[pid])
            sec += nodes.title(text=f"{reg}:{pid}")
            sec += nodes.paragraph(text=f"weight={w} items={items}")
            xml1 = sec.astext()
            metric1 = items_sum + len(xml1) * 3 + len(sec.children) * 23
            p2_node = nodes.paragraph(text=f"{p2['verdict']}|{p2['routeMode']}|{p2['finalScore']}")
            return {
                "ossP1Tag": f"docu:kids={len(sec.children)}:tlen={len(xml1)}",
                "ossP1Metric": metric1,
                "ossP2Digest": f"dcu2:{p2_node.astext()}",
            }
        finally:
            if sp in sys.path:
                sys.path.remove(sp)
            _clear_modules_under("docutils")

    if repo_key == "psf__requests":
        # Load pure-stdlib structures.py under a lightweight virtual parent package
        from collections import OrderedDict as _OD
        from collections.abc import Mapping as _Map, MutableMapping as _MMap
        pkg_name = "w20_req_pkg"
        _clear_modules_under(pkg_name)
        pkg_mod = types.ModuleType(pkg_name)
        pkg_mod.__path__ = [str(repo_dir / "src/requests")]  # type: ignore[attr-defined]
        compat_mod = types.ModuleType(f"{pkg_name}.compat")
        compat_mod.Mapping = _Map  # type: ignore[attr-defined]
        compat_mod.MutableMapping = _MMap  # type: ignore[attr-defined]
        compat_mod.OrderedDict = _OD  # type: ignore[attr-defined]
        sys.modules[pkg_name] = pkg_mod
        sys.modules[f"{pkg_name}.compat"] = compat_mod
        try:
            struct_path = repo_dir / "src/requests/structures.py"
            spec_s = importlib.util.spec_from_file_location(f"{pkg_name}.structures", str(struct_path))
            assert spec_s and spec_s.loader
            mod_s = importlib.util.module_from_spec(spec_s)
            sys.modules[f"{pkg_name}.structures"] = mod_s
            spec_s.loader.exec_module(mod_s)
            cid = mod_s.CaseInsensitiveDict({"X-Region": reg, "X-Batch-Id": pid, "X-Weight": str(w)})
            ld = mod_s.LookupDict(name="scores")
            ld.primary = items[0] * w
            ld.secondary = items[1] * w
            metric1 = items_sum + len(cid) * 19 + len(cid["x-batch-id"]) * 5
            cid2 = mod_s.CaseInsensitiveDict({"X-Verdict": p2["verdict"], "X-Mode": p2["routeMode"], "X-Score": str(p2["finalScore"])})
            return {
                "ossP1Tag": f"req:reg={cid['x-region']}:hdrs={len(cid)}",
                "ossP1Metric": metric1,
                "ossP2Digest": f"req2:{cid2['x-verdict']}:{cid2['x-mode']}:{cid2['x-score']}",
            }
        finally:
            _clear_modules_under(pkg_name)

    if repo_key == "pytest-dev__pytest":
        expr_path = repo_dir / "src/_pytest/mark/expression.py"
        spec_e = importlib.util.spec_from_file_location("w20_pytest_expr", str(expr_path))
        assert spec_e and spec_e.loader
        mod_e = importlib.util.module_from_spec(spec_e)
        sys.modules["w20_pytest_expr"] = mod_e
        try:
            spec_e.loader.exec_module(mod_e)
            expr1 = mod_e.Expression.compile("(fast or regional) and not deprecated")
            matched1 = expr1.evaluate(lambda tok: tok in {"regional", "fast" if w >= 2 else "slow"})
            expr2 = mod_e.Expression.compile("approved and (escalated or standard)")
            matched2 = expr2.evaluate(lambda tok: tok in {p2["verdict"], p2["routeMode"]})
            metric1 = items_sum + (43 if matched1 else 17)
            return {
                "ossP1Tag": f"pytest:expr={matched1}:w={w}",
                "ossP1Metric": metric1,
                "ossP2Digest": f"pyt2:{p2['verdict']}:match={matched2}:{p2['finalScore']}",
            }
        finally:
            sys.modules.pop("w20_pytest_expr", None)

    raise ValueError(f"Unknown Wave 20B Python repo_key: {repo_key}")


def _run_js_oracle_for_repo(repo_dir: Path, repo_key: str, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payload = json.dumps({"repoDir": str(repo_dir), "repoKey": repo_key, "calls": calls})
    res = subprocess.run(
        ["node", str(ORACLE_MJS)],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
        cwd=str(REPO_ROOT),
        timeout=60,
    )
    out = json.loads(res.stdout)
    assert out.get("ok") and len(out["results"]) == len(calls)
    return out["results"]


# ---------------------------------------------------------------------------
# Multi-File Real OSS Codebase Assembly (15-60 files, 40-180 KB)
# ---------------------------------------------------------------------------

def _build_pipeline_files(spec: dict[str, Any], *, is_py: bool, escalation_mode: str) -> tuple[dict[str, str], str, dict[str, Any]]:
    ext = "py" if is_py else spec["lang"]
    ent = spec["entity"]
    env_key = spec["env_key"]
    kv_p = spec["kv_prefix"]
    fs_d = spec["fs_dir"]
    host_url = spec["http_host"]
    thresh = spec["threshold"]
    alt_bonus = spec["alt_bonus"]
    entry = spec["entry"]

    files: dict[str, str] = {}
    if is_py:
        cfg_file = "pipeline/config.py"
        p1_file = "pipeline/phase1_intake.py"
        p2_file = "pipeline/phase2_finalize.py"
        entry_file = "pipeline/entry.py"
        files["pipeline/__init__.py"] = f'"""Wave 20B deep real-OSS workflow for {spec["repo"]}."""\n'
        files[cfg_file] = (
            f'REPO_NAME = "{spec["repo"]}"\n'
            f'OSS_TARGET_P1 = "{spec["target_p1"]}"\n'
            f'OSS_TARGET_P2 = "{spec["target_p2"]}"\n'
            f'ENTITY = "{ent}"\n'
            f'ENV_KEY = "{env_key}"\n'
            f'KV_PREFIX = "{kv_p}"\n'
            f'FS_DIR = "{fs_d}"\n'
            f'HTTP_HOST = "{host_url}"\n'
            f"THRESHOLD = {thresh}\n"
            f"ALT_BONUS = {alt_bonus}\n"
        )
        p1_src = (
            f'"""Phase 1 intake grounded in real OSS {spec["repo"]} ({spec["target_p1"]})."""\n'
            "from pipeline.config import ENV_KEY, FS_DIR, HTTP_HOST, KV_PREFIX\n\n"
            "def run_phase_one_intake(host, payload, oss_metric, oss_tag):\n"
            "    env_region = host.env_get(ENV_KEY)\n"
            f'    policy = host.fs_read_text(f"{{FS_DIR}}/{ent}_policy.json")\n'
            '    prev_seq = host.kv_get(f"{KV_PREFIX}:seq:{payload[\'id\']}")\n'
            "    next_seq = int(prev_seq) + 1\n"
            '    resp = host.http_request({"method": "POST", "url": f"{HTTP_HOST}/evaluate", "headers": {"content-type": "application/json", "x-region": env_region}, "body": {"id": payload["id"], "seq": next_seq, "ossMetric": oss_metric, "ossTag": oss_tag}})\n'
            '    adjusted = oss_metric + resp["delta"]\n'
            '    route_mode = "escalated" if resp["mode"] == "escalate" else "standard"\n'
            '    host.kv_set(f"{KV_PREFIX}:seq:{payload[\'id\']}", next_seq)\n'
            '    host.kv_set(f"{KV_PREFIX}:checkpoint:{payload[\'id\']}", {"adjusted": adjusted, "routeMode": route_mode, "envRegion": env_region, "ossP1Tag": oss_tag})\n'
            '    return {"envRegion": env_region, "nextSeq": next_seq, "adjusted": adjusted, "routeMode": route_mode}\n'
        )
        p2_src = (
            f'"""Phase 2 finalize grounded in real OSS {spec["repo"]} ({spec["target_p2"]})."""\n'
            "from pipeline.config import ALT_BONUS, FS_DIR, KV_PREFIX, THRESHOLD\n\n"
            f'ESCALATION_MODE = "{escalation_mode}"\n\n'
            "def run_phase_two_finalize(host, payload, ckpt, policy_cap, oss_p2_digest):\n"
            '    signed_bonus = ALT_BONUS if ESCALATION_MODE == "boost" else -ALT_BONUS\n'
            '    bonus = signed_bonus if ckpt["routeMode"] == "escalated" else 0\n'
            '    final_score = min(policy_cap, ckpt["adjusted"] + bonus)\n'
            '    verdict = "approved" if final_score >= THRESHOLD else "queued"\n'
            f'    out_path = f"{{FS_DIR}}/out_{{payload[\'id\']}}.txt"\n'
            '    host.fs_write_text(out_path, f"{verdict}:{final_score}:{oss_p2_digest}")\n'
            '    host.kv_set(f"{KV_PREFIX}:verdict:{payload[\'id\']}", verdict)\n'
            '    return {"verdict": verdict, "finalScore": final_score, "bonus": bonus, "outPath": out_path}\n'
        )
        entry_src = (
            f'"""Entry point for {spec["repo"]} Wave 20B whole-codebase multi-file workflow."""\n'
            "from pipeline.config import REPO_NAME, OSS_TARGET_P1, OSS_TARGET_P2\n"
            "from pipeline.phase1_intake import run_phase_one_intake\n"
            "from pipeline.phase2_finalize import run_phase_two_finalize\n\n"
            f"def {entry}(payload: dict, opts: dict) -> dict:\n"
            '    """Coordinate two-phase stateful workflow over real OSS modules."""\n'
            "    return run_phase_one_intake(None, payload, 0, f'{REPO_NAME}:{OSS_TARGET_P1}:{OSS_TARGET_P2}')\n"
        )
        files[p1_file] = p1_src
        files[p2_file] = p2_src
        files[entry_file] = entry_src
        line_info = {
            "cfg_file": cfg_file,
            "p1_file": p1_file,
            "p2_file": p2_file,
            "p1_range": (1, len(p1_src.splitlines())),
            "p2_range": (1, len(p2_src.splitlines())),
        }
    else:
        cfg_file = f"pipeline/config.{ext}"
        p1_file = f"pipeline/phase1_intake.{ext}"
        p2_file = f"pipeline/phase2_finalize.{ext}"
        entry_file = f"pipeline/entry.{ext}"
        files[cfg_file] = (
            f'export const REPO_NAME = "{spec["repo"]}";\n'
            f'export const OSS_TARGET_P1 = "{spec["target_p1"]}";\n'
            f'export const OSS_TARGET_P2 = "{spec["target_p2"]}";\n'
            f'export const ENTITY = "{ent}";\n'
            f'export const ENV_KEY = "{env_key}";\n'
            f'export const KV_PREFIX = "{kv_p}";\n'
            f'export const FS_DIR = "{fs_d}";\n'
            f'export const HTTP_HOST = "{host_url}";\n'
            f"export const THRESHOLD = {thresh};\n"
            f"export const ALT_BONUS = {alt_bonus};\n"
        )
        p1_src = (
            f'// Phase 1 intake grounded in real OSS {spec["repo"]} ({spec["target_p1"]})\n'
            f'import {{ ENV_KEY, FS_DIR, HTTP_HOST, KV_PREFIX }} from "./config.{ext}";\n\n'
            f"export function runPhaseOneIntake(host, payload, ossMetric, ossTag) {{\n"
            f"  const envRegion = host.envGet(ENV_KEY);\n"
            f"  const policy = host.fsReadText(`${{FS_DIR}}/{ent}_policy.json`);\n"
            f"  const prevSeq = host.kvGet(`${{KV_PREFIX}}:seq:${{payload.id}}`);\n"
            f"  const nextSeq = Number(prevSeq) + 1;\n"
            f"  const resp = host.httpPost(`${{HTTP_HOST}}/evaluate`, {{ id: payload.id, seq: nextSeq, ossMetric, ossTag }});\n"
            f"  const adjusted = ossMetric + resp.delta;\n"
            f'  const routeMode = resp.mode === "escalate" ? "escalated" : "standard";\n'
            f"  host.kvSet(`${{KV_PREFIX}}:seq:${{payload.id}}`, nextSeq);\n"
            f"  host.kvSet(`${{KV_PREFIX}}:checkpoint:${{payload.id}}`, {{ adjusted, routeMode, envRegion, ossP1Tag: ossTag }});\n"
            f"  return {{ envRegion, nextSeq, adjusted, routeMode }};\n"
            f"}}\n"
        )
        p2_src = (
            f'// Phase 2 finalize grounded in real OSS {spec["repo"]} ({spec["target_p2"]})\n'
            f'import {{ ALT_BONUS, FS_DIR, KV_PREFIX, THRESHOLD }} from "./config.{ext}";\n\n'
            f'export const ESCALATION_MODE = "{escalation_mode}";\n\n'
            f"export function runPhaseTwoFinalize(host, payload, ckpt, policyCap, ossP2Digest) {{\n"
            f'  const signedBonus = ESCALATION_MODE === "boost" ? ALT_BONUS : -ALT_BONUS;\n'
            f'  const bonus = ckpt.routeMode === "escalated" ? signedBonus : 0;\n'
            f"  const finalScore = Math.min(policyCap, ckpt.adjusted + bonus);\n"
            f'  const verdict = finalScore >= THRESHOLD ? "approved" : "queued";\n'
            f"  const outPath = `${{FS_DIR}}/out_${{payload.id}}.txt`;\n"
            f"  host.fsWriteText(outPath, `${{verdict}}:${{finalScore}}:${{ossP2Digest}}`);\n"
            f"  host.kvSet(`${{KV_PREFIX}}:verdict:${{payload.id}}`, verdict);\n"
            f"  return {{ verdict, finalScore, bonus, outPath }};\n"
            f"}}\n"
        )
        entry_src = (
            f'// Entry point for {spec["repo"]} Wave 20B whole-codebase multi-file workflow\n'
            f'import {{ REPO_NAME, OSS_TARGET_P1, OSS_TARGET_P2 }} from "./config.{ext}";\n'
            f'import {{ runPhaseOneIntake }} from "./phase1_intake.{ext}";\n'
            f'import {{ runPhaseTwoFinalize }} from "./phase2_finalize.{ext}";\n\n'
            f"export function {entry}(payload, opts) {{\n"
            f"  return runPhaseOneIntake(null, payload, 0, `${{REPO_NAME}}:${{OSS_TARGET_P1}}:${{OSS_TARGET_P2}}`);\n"
            f"}}\n"
        )
        files[p1_file] = p1_src
        files[p2_file] = p2_src
        files[entry_file] = entry_src
        line_info = {
            "cfg_file": cfg_file,
            "p1_file": p1_file,
            "p2_file": p2_file,
            "p1_range": (1, len(p1_src.splitlines())),
            "p2_range": (1, len(p2_src.splitlines())),
        }

    return files, entry_file, line_info


def _collect_oss_files(
    repo_dir: Path,
    spec: dict[str, Any],
    *,
    is_py: bool,
    pipeline_files: dict[str, str],
) -> tuple[dict[str, str], int, list[str]]:
    """Collect 15-60 real OSS files + pipeline files strictly within 40 KB - 180 KB total."""
    exts = {".py"} if is_py else {".js", ".ts"}
    files: dict[str, str] = dict(pipeline_files)
    total_bytes = sum(len(v.encode("utf-8")) for v in files.values())
    oss_included: list[str] = []

    def _add_file(rel: str, max_file_bytes: int = 24_000, *, force: bool = False) -> bool:
        nonlocal total_bytes
        if rel in files or len(files) >= MAX_TOTAL_FILES:
            return False
        fp = repo_dir / rel
        if not fp.is_file():
            return False
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        if not txt.strip():
            return False
        if len(txt.encode("utf-8")) > max_file_bytes:
            lines = txt.splitlines(keepends=True)
            kept: list[str] = []
            sz = 0
            for ln in lines:
                lb = len(ln.encode("utf-8"))
                if sz + lb > max_file_bytes:
                    break
                kept.append(ln)
                sz += lb
            txt = "".join(kept)
        b = len(txt.encode("utf-8"))
        if not force and total_bytes + b > MAX_CODEBASE_BYTES - 2500:
            return False
        files[rel] = txt
        total_bytes += b
        oss_included.append(rel)
        return True

    # 1. Always include pinned real OSS target files first
    for p in spec["pinned"]:
        if not _add_file(p, max_file_bytes=22_000, force=True):
            raise RuntimeError(f"Pinned file missing in {spec['repo']}: {p}")

    # 2. Collect candidate real OSS files from spec["subs"]
    cands: list[tuple[int, str]] = []
    seen_cands: set[str] = set()
    for sub in spec["subs"]:
        sub_dir = repo_dir / sub
        if not sub_dir.is_dir():
            continue
        for fp in sorted(sub_dir.rglob("*")):
            if not fp.is_file() or fp.suffix not in exts:
                continue
            rel = fp.relative_to(repo_dir).as_posix()
            low = rel.lower()
            if rel in seen_cands or rel in files:
                continue
            if any(bad in low for bad in ("/test", "/tests", "__tests", ".test.", ".spec.", ".d.ts", "fixture")):
                continue
            seen_cands.add(rel)
            cands.append((fp.stat().st_size, rel))

    # Prefer medium-sized real source files (500 B - 16 KB) so we hit 15-55 files AND 40-175 KB naturally
    medium = [rel for sz, rel in cands if 400 <= sz <= 16_000]
    small = [rel for sz, rel in cands if sz < 400]
    large = [rel for sz, rel in cands if sz > 16_000]

    for rel in medium + large + small:
        if len(files) >= MAX_TOTAL_FILES:
            break
        # Once we have >= 20 total files AND >= TARGET_CODEBASE_BYTES, stop adding unless needed
        if len(files) >= 24 and total_bytes >= TARGET_CODEBASE_BYTES:
            break
        _add_file(rel, max_file_bytes=16_000)

    # If still under MIN_CODEBASE_BYTES (e.g. compact repos like uuid/redux), also include root config/doc/extra src files
    if total_bytes < MIN_CODEBASE_BYTES or len(files) < MIN_TOTAL_FILES:
        for fp in sorted(repo_dir.rglob("*")):
            if len(files) >= MAX_TOTAL_FILES:
                break
            if total_bytes >= MIN_CODEBASE_BYTES + 8_000 and len(files) >= MIN_TOTAL_FILES + 2:
                break
            if not fp.is_file():
                continue
            rel = fp.relative_to(repo_dir).as_posix()
            low = rel.lower()
            if rel in files or low.startswith(".git/") or "node_modules/" in low:
                continue
            if fp.suffix not in (exts | {".json", ".mjs", ".cjs"}):
                continue
            if any(bad in low for bad in ("package-lock", "yarn.lock", "pnpm-lock", ".d.ts")):
                continue
            _add_file(rel, max_file_bytes=16_000)

    if not (MIN_TOTAL_FILES <= len(files) <= MAX_TOTAL_FILES):
        raise RuntimeError(f"{spec['repo']} file count out of range: {len(files)} (want {MIN_TOTAL_FILES}-{MAX_TOTAL_FILES})")
    if not (MIN_CODEBASE_BYTES <= total_bytes <= MAX_CODEBASE_BYTES):
        raise RuntimeError(f"{spec['repo']} bytes out of range: {total_bytes} (want {MIN_CODEBASE_BYTES}-{MAX_CODEBASE_BYTES})")

    return files, total_bytes, oss_included


def _oss_slice_bounds(files: dict[str, str], rel: str, max_lines: int = 36) -> tuple[int, int]:
    lines = files[rel].splitlines()
    return 1, min(len(lines), max_lines)


def _first_top_level_symbol(files: dict[str, str], rel: str, *, is_py: bool) -> str | None:
    txt = files.get(rel) or ""
    if is_py:
        for m in re.finditer(r"^(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b", txt, flags=re.M):
            name = m.group(1)
            if not name.startswith("__"):
                return name
    else:
        for m in re.finditer(
            r"^(?:export\s+(?:default\s+)?)?(?:async\s+function|function|class|const)\s+([A-Za-z_$][A-Za-z0-9_$]*)\b",
            txt,
            flags=re.M,
        ):
            name = m.group(1)
            if len(name) >= 3:
                return name
    return None


def _make_tool_call_msg(call_id: str, name: str, args_obj: dict[str, Any], thinking: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": thinking}],
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": _json_compact(args_obj)},
        }],
    }


def _make_parallel_tool_calls_msg(calls: list[tuple[str, str, dict[str, Any]]], thinking: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": thinking}],
        "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": nm, "arguments": _json_compact(ao)}}
            for cid, nm, ao in calls
        ],
    }


def _build_4_cases(fam_idx: int, spec: dict[str, Any], p1_metrics: dict[str, int], *, pair2_handover: bool, pair2_hops: int) -> list[dict[str, Any]]:
    fam = spec["family"]
    ent = spec["entity"]
    thresh = spec["threshold"]
    alt_bonus = spec["alt_bonus"]

    pair1_id = f"{fam}-pair1-http"
    pair2_kind = "source-mutation-flip" if pair2_handover else "http-world-flip"
    pair2_id = f"{fam}-pair2-{'srcmut' if pair2_handover else 'http'}"

    m1 = p1_metrics["p1"]
    m2 = p1_metrics["p2"]
    delta_low = (thresh - 40) - m1
    delta_high = (thresh + 25) - m1

    if pair2_handover:
        delta_p2_a = (thresh - alt_bonus // 2) - m2
        delta_p2_b = delta_p2_a
        mode_p2_a, mode_p2_b = "escalate", "escalate"
        esc_p2_a, esc_p2_b = "boost", "clamp"
    else:
        delta_p2_a = (thresh - 45) - m2
        delta_p2_b = (thresh + 55) - m2
        mode_p2_a, mode_p2_b = "standard", "escalate"
        esc_p2_a, esc_p2_b = "boost", "boost"

    return [
        {
            "suffix": "pair1-a", "pair_id": pair1_id, "pair_kind": "http-world-flip", "pair_variant": "a",
            "payload_id": f"{ent}-{fam_idx:02d}-p1",
            "items": [41 + fam_idx * 2, 63 + fam_idx, 31 + (fam_idx % 4) * 5],
            "env_region": "us-east", "policy_weight": 2 + (fam_idx % 2), "policy_cap": thresh + 420,
            "prev_seq": 5 + (fam_idx % 5), "remote_delta": delta_low, "remote_mode": "standard",
            "escalation_mode": "boost", "enable_handover": True, "handover_hops": 1, "object_style_handover": True,
        },
        {
            "suffix": "pair1-b", "pair_id": pair1_id, "pair_kind": "http-world-flip", "pair_variant": "b",
            "payload_id": f"{ent}-{fam_idx:02d}-p1",
            "items": [41 + fam_idx * 2, 63 + fam_idx, 31 + (fam_idx % 4) * 5],
            "env_region": "us-east", "policy_weight": 2 + (fam_idx % 2), "policy_cap": thresh + 420,
            "prev_seq": 5 + (fam_idx % 5), "remote_delta": delta_high, "remote_mode": "escalate",
            "escalation_mode": "boost", "enable_handover": True, "handover_hops": 1, "object_style_handover": True,
        },
        {
            "suffix": "pair2-a", "pair_id": pair2_id, "pair_kind": pair2_kind, "pair_variant": "a",
            "payload_id": f"{ent}-{fam_idx:02d}-p2",
            "items": [53 + fam_idx * 2, 57 + fam_idx, 39 + (fam_idx % 3) * 7],
            "env_region": "eu-west", "policy_weight": 1 + ((fam_idx + 1) % 3), "policy_cap": thresh + 460,
            "prev_seq": 12 + fam_idx, "remote_delta": delta_p2_a, "remote_mode": mode_p2_a,
            "escalation_mode": esc_p2_a, "enable_handover": pair2_handover, "handover_hops": pair2_hops,
            "object_style_handover": False,
        },
        {
            "suffix": "pair2-b", "pair_id": pair2_id, "pair_kind": pair2_kind, "pair_variant": "b",
            "payload_id": f"{ent}-{fam_idx:02d}-p2",
            "items": [53 + fam_idx * 2, 57 + fam_idx, 39 + (fam_idx % 3) * 7],
            "env_region": "eu-west", "policy_weight": 1 + ((fam_idx + 1) % 3), "policy_cap": thresh + 460,
            "prev_seq": 12 + fam_idx, "remote_delta": delta_p2_b, "remote_mode": mode_p2_b,
            "escalation_mode": esc_p2_b, "enable_handover": pair2_handover, "handover_hops": pair2_hops,
            "object_style_handover": False,
        },
    ]


def _assemble_candidate(
    *,
    is_py: bool,
    spec: dict[str, Any],
    case: dict[str, Any],
    calc: dict[str, Any],
    oss_res: dict[str, Any],
    files: dict[str, str],
    entry_file: str,
    line_info: dict[str, Any],
    codebase_bytes: int,
    oss_commit: str,
    oss_license: str,
    oss_files: list[str],
) -> dict[str, Any]:
    lang = "py" if is_py else spec["lang"]
    fam = spec["family"]
    ent = spec["entity"]
    env_key = spec["env_key"]
    kv_p = spec["kv_prefix"]
    fs_d = spec["fs_dir"]
    host_url = spec["http_host"]
    thresh = spec["threshold"]
    entry = spec["entry"]
    task_id = f"{fam}-{case['suffix']}"
    enable_ho = bool(case["enable_handover"])
    ho_hops = int(case["handover_hops"]) if enable_ho else 0

    pid = case["payload_id"]
    items = list(case["items"])
    env_region = case["env_region"]
    weight = case["policy_weight"]
    policy_cap = case["policy_cap"]
    prev_seq = case["prev_seq"]
    next_seq = calc["nextSeq"]
    oss_metric = calc["ossMetric"]
    oss_p1_tag = oss_res["ossP1Tag"]
    oss_p2_digest = oss_res["ossP2Digest"]
    adjusted = calc["adjusted"]
    route_mode = calc["routeMode"]
    bonus = calc["bonus"]
    final_score = calc["finalScore"]
    verdict = calc["verdict"]
    esc_mode = case["escalation_mode"]

    policy_path = f"{fs_d}/{ent}_policy.json"
    policy_json = _json_compact({"weight": weight, "cap": policy_cap})
    out_path = f"{fs_d}/out_{pid}.txt"
    receipt = f"{ent}|{pid}|{env_region}|seq={next_seq}|score={final_score}|verdict={verdict}|{oss_p2_digest}"

    audit_p1 = f"p1:{env_region}:seq={next_seq}:mode={route_mode}:{oss_p1_tag}"
    audit_p2 = f"p2:{verdict}:final={final_score}:mode={esc_mode}"

    initial_args = [{"id": pid, "items": items, "auditTrail": [], "lastMetric": 0, "status": "pending"}, {"strict": True}]
    final_payload = {"id": pid, "items": items, "auditTrail": [audit_p1, audit_p2], "lastMetric": adjusted, "status": verdict}
    alias_tag = {"$py": "ref", "path": "/arguments/0/auditTrail"} if is_py else {"$js": "ref", "path": "/arguments/0/auditTrail"}
    final_value = {
        "id": pid,
        "verdict": verdict,
        "finalScore": final_score,
        "seq": next_seq,
        "region": env_region,
        "routeMode": route_mode,
        "ossP1Tag": oss_p1_tag,
        "ossP2Digest": oss_p2_digest,
        "auditRef": alias_tag,
        "outPath": out_path,
    }

    http_req_body = _json_compact({"id": pid, "seq": next_seq, "ossMetric": oss_metric, "ossTag": oss_p1_tag})
    http_resp_body = _json_compact({"delta": case["remote_delta"], "mode": case["remote_mode"]})

    if is_py:
        http_call_args = [{
            "method": "POST",
            "url": f"{host_url}/evaluate",
            "headers": {"content-type": "application/json", "x-region": env_region},
            "body": http_req_body,
        }]
        http_call_res = {"status": 200, "url": f"{host_url}/evaluate", "headers": {"content-type": "application/json"}, "body": http_resp_body}
        log_op = "platform.log"
        log_args = ["INFO", f"commit {pid} {verdict} {final_score} {oss_p2_digest}"]
        log_res: Any = None
    else:
        http_call_args = [
            f"{host_url}/evaluate",
            "POST",
            {"content-type": "application/json", "x-region": env_region},
            http_req_body,
        ]
        http_call_res = {"status": 200, "url": f"{host_url}/evaluate", "headers": {"content-type": "application/json"}, "body": http_resp_body}
        log_op = "platform.console.log"
        log_args = ["commit", pid, verdict, final_score, oss_p2_digest]
        log_res = {"$js": "undefined"}

    provenance = {
        "oss_repo": spec["repo"],
        "oss_url": f"https://github.com/{spec['repo']}",
        "oss_ref": "HEAD",
        "oss_commit": oss_commit,
        "oss_license": oss_license,
        "oss_files": oss_files[:20],
        "realOss": True,
        "wave": "wave20b-deep-oss-handover",
        "track": "wave20b-whole-codebase-handover",
    }

    task_obj: dict[str, Any] = {
        "id": task_id,
        "family": fam,
        "language": lang,
        "files": files,
        "entryFile": entry_file,
        "entry": entry,
        "args": initial_args,
        "enableHandover": enable_ho,
        "enableCodeSearch": True,
        "worldMode": "stateful",
        "initialWorld": {
            "fs": {policy_path: policy_json},
            "kv": {f"{kv_p}:seq:{pid}": prev_seq},
            "env": {env_key: env_region},
        },
        "expectedFinalWorld": {
            "fs": {policy_path: policy_json, out_path: receipt},
            "kv": {
                f"{kv_p}:seq:{pid}": next_seq,
                f"{kv_p}:checkpoint:{pid}": {"adjusted": adjusted, "routeMode": route_mode, "envRegion": env_region, "ossP1Tag": oss_p1_tag},
                f"{kv_p}:verdict:{pid}": verdict,
            },
        },
        "declaredTools": ["http.request", log_op],
        "expectedOutcome": {
            "kind": "return",
            "arguments": [final_payload, {"strict": True}],
            "value": final_value,
        },
        "fixture": {
            "calls": [
                {"operation": "http.request", "arguments": http_call_args, "status": "fulfilled", "result": http_call_res},
                {"operation": log_op, "arguments": log_args, "status": "fulfilled", "result": log_res},
            ]
        },
        "metadata": copy.deepcopy(provenance),
    }

    cfg_file = line_info["cfg_file"]
    p1_file = line_info["p1_file"]
    p2_file = line_info["p2_file"]
    p1_s, p1_e = line_info["p1_range"]
    p2_s, p2_e = line_info["p2_range"]
    oss_t1 = spec["target_p1"]
    oss_t2 = spec["target_p2"]
    t1_s, t1_e = _oss_slice_bounds(files, oss_t1, 34)
    t2_s, t2_e = _oss_slice_bounds(files, oss_t2, 34)
    p1_sym = _first_top_level_symbol(files, p1_file, is_py=is_py)

    actions: list[dict[str, Any]] = []

    # Turn 1: Parallel code.list + code.search to survey large 40-180 KB whole codebase
    actions.append(_make_parallel_tool_calls_msg(
        [
            ("call_list_1", "code.list", {"arguments": [{"prefix": "pipeline", "includeSymbols": True}]}),
            ("call_search_1", "code.search", {"arguments": [{"query": "run_phase_one_intake" if is_py else "runPhaseOneIntake"}]}),
        ],
        f"Survey {spec['repo']} whole codebase ({len(files)} files, {codebase_bytes} bytes) via code.list + code.search.",
    ))

    # Turn 2: Parallel code.load(file on config + outline/imports on phase1 + outline on real OSS target_p1)
    actions.append(_make_parallel_tool_calls_msg(
        [
            ("call_cfg_1", "code.load", {"arguments": [{"path": cfg_file, "mode": "file"}]}),
            ("call_ol_1", "code.load", {"arguments": [{"path": p1_file, "mode": "outline"}, {"path": p1_file, "mode": "imports"}]}),
            ("call_ol_2", "code.load", {"arguments": [{"path": oss_t1, "mode": "outline"}]}),
        ],
        f"Load {cfg_file} (file) plus outline/imports of {p1_file} and real OSS module {oss_t1} in parallel.",
    ))

    # Turn 3: Parallel code.load(symbol on phase1 + range on real OSS target_p1)
    p1_load_req = (
        {"path": p1_file, "mode": "symbol", "symbol": p1_sym}
        if p1_sym
        else {"path": p1_file, "mode": "range", "startLine": p1_s, "endLine": p1_e}
    )
    actions.append(_make_parallel_tool_calls_msg(
        [
            ("call_rg_1", "code.load", {"arguments": [p1_load_req]}),
            ("call_rg_2", "code.load", {"arguments": [{"path": oss_t1, "mode": "range", "startLine": t1_s, "endLine": t1_e}]}),
        ],
        f"Load Phase 1 symbol ({p1_sym or 'range'}) in {p1_file} and real OSS slice {oss_t1} L{t1_s}-L{t1_e}.",
    ))

    # Turn 4: Parallel batched commutative reads [env.get, fs.readText, kv.get]
    actions.append(_make_parallel_tool_calls_msg(
        [
            ("call_env_1", "env.get", {"arguments": [env_key]}),
            ("call_fs_1", "fs.readText", {"arguments": [policy_path]}),
            ("call_kv_1", "kv.get", {"arguments": [f"{kv_p}:seq:{pid}"]}),
        ],
        f"Batch independent reads (env.get {env_key}, fs.readText {policy_path}, kv.get {kv_p}:seq:{pid}) in parallel.",
    ))

    # Turn 5: HTTP POST grounded in real OSS P1 calculation
    actions.append(_make_tool_call_msg(
        "call_http_1",
        "http.request",
        {"arguments": http_call_args},
        f"Region={env_region!r}, weight={weight}, cap={policy_cap}, next_seq={next_seq}; real OSS {spec['repo']} computed tag={oss_p1_tag!r}, metric={oss_metric}. POST to {host_url}/evaluate.",
    ))

    # Turn 6-7: Stateful KV seq + checkpoint writes
    actions.append(_make_tool_call_msg(
        "call_kv_2",
        "kv.set",
        {"arguments": [f"{kv_p}:seq:{pid}", next_seq]},
        f"HTTP returned delta={case['remote_delta']}, mode={case['remote_mode']!r} -> adjusted={adjusted}, routeMode={route_mode!r}. Persist seq={next_seq}.",
    ))
    actions.append(_make_tool_call_msg(
        "call_kv_3",
        "kv.set",
        {"arguments": [f"{kv_p}:checkpoint:{pid}", {"adjusted": adjusted, "routeMode": route_mode, "envRegion": env_region, "ossP1Tag": oss_p1_tag}]},
        f"Persist Phase 1 checkpoint under {kv_p}:checkpoint:{pid}.",
    ))

    if enable_ho:
        ho1_state = "\n".join([
            f"- Active call: {entry}({pid}) in {spec['repo']} ({len(files)} files, {codebase_bytes} bytes) -> Phase 1 complete, entering Phase 2.",
            f"- Mutated args[0]: id={pid!r}, items={items}, auditTrail=[{audit_p1!r}], lastMetric={adjusted}, status='pending'.",
            f"- Live values: envRegion={env_region!r}, weight={weight}, policyCap={policy_cap}, nextSeq={next_seq}, ossMetric={oss_metric}, ossP1Tag={oss_p1_tag!r}, adjusted={adjusted}, routeMode={route_mode!r}.",
            f"- Completed effects (DO NOT REPEAT): env.get({env_key!r}), fs.readText({policy_path!r}), kv.get('{kv_p}:seq:{pid}'), http.request POST {host_url}/evaluate, kv.set seq & checkpoint.",
            f"- Next: inspect preloaded {p2_file} & {oss_t2}, read KV checkpoint '{kv_p}:checkpoint:{pid}', compute bonus/finalScore/verdict/ossP2Digest.",
        ])
        ho1_load = [
            {"path": p2_file, "mode": "range", "startLine": p2_s, "endLine": p2_e},
            {"path": oss_t2, "mode": "range", "startLine": t2_s, "endLine": t2_e},
        ]
        ho1_payload = {
            "state": ho1_state,
            "aliases": [f"args[0].auditTrail=[{audit_p1!r}] (must be aliased by return.auditRef)"],
            "load": ho1_load,
            "drop_previous_code": True,
        }
        ho1_args = ho1_payload if case["object_style_handover"] else {"arguments": [ho1_payload]}
        actions.append(_make_tool_call_msg(
            "call_handover_1",
            "context.handover",
            ho1_args,
            f"Phase 1 finished across {len(files)} files. Compact via context.handover #1 and preload {p2_file} + OSS {oss_t2}.",
        ))
    else:
        actions.append(_make_parallel_tool_calls_msg(
            [
                ("call_p2_load_1", "code.load", {"arguments": [{"path": p2_file, "mode": "range", "startLine": p2_s, "endLine": p2_e}]}),
                ("call_p2_load_2", "code.load", {"arguments": [{"path": oss_t2, "mode": "range", "startLine": t2_s, "endLine": t2_e}]}),
            ],
            f"Full-window Phase 2: load {p2_file} and real OSS {oss_t2} in parallel without handover compaction.",
        ))

    actions.append(_make_tool_call_msg(
        "call_p2_kv_get",
        "kv.get",
        {"arguments": [f"{kv_p}:checkpoint:{pid}"]},
        f"Read persisted checkpoint {kv_p}:checkpoint:{pid} with {p2_file} (ESCALATION_MODE={esc_mode!r}) and {oss_t2} loaded.",
    ))

    if enable_ho and ho_hops >= 2:
        ho2_state = "\n".join([
            f"- Active call: {entry}({pid}) in {spec['repo']} -> Phase 2 calculation ready for final commit.",
            f"- Mutated args[0]: id={pid!r}, items={items}, auditTrail=[{audit_p1!r}], lastMetric={adjusted}, status='pending' (will append {audit_p2!r} and set status={verdict!r}).",
            f"- Computed Phase 2: ESCALATION_MODE={esc_mode!r}, bonus={bonus}, finalScore={final_score} vs threshold={thresh} -> verdict={verdict!r}, ossP2Digest={oss_p2_digest!r}, outPath={out_path!r}.",
            f"- Completed effects (DO NOT REPEAT): all Phase 1 calls + kv.get('{kv_p}:checkpoint:{pid}').",
            f"- Next: fs.writeText({out_path!r}), kv.set('{kv_p}:verdict:{pid}', {verdict!r}), {log_op}, return completion with auditRef -> /arguments/0/auditTrail.",
        ])
        ho2_payload = {
            "state": ho2_state,
            "aliases": [f"args[0].auditTrail=[{audit_p1!r}] -> append {audit_p2!r}; return.auditRef aliases /arguments/0/auditTrail"],
            "load": [{"path": cfg_file, "mode": "file"}],
            "drop_previous_code": True,
        }
        actions.append(_make_tool_call_msg(
            "call_handover_2",
            "context.handover",
            ho2_payload,
            f"Chained context.handover #2 before final FS/KV/log commit phase.",
        ))

    actions.extend([
        _make_tool_call_msg(
            "call_p2_fs_write",
            "fs.writeText",
            {"arguments": [out_path, receipt]},
            f"ESCALATION_MODE={esc_mode!r} -> bonus={bonus}, finalScore={final_score} vs threshold={thresh} -> verdict={verdict!r}, ossP2Digest={oss_p2_digest!r}. Write {out_path}.",
        ),
        _make_tool_call_msg(
            "call_p2_kv_verdict",
            "kv.set",
            {"arguments": [f"{kv_p}:verdict:{pid}", verdict]},
            f"Persist final verdict {verdict!r} under {kv_p}:verdict:{pid}.",
        ),
        _make_tool_call_msg(
            "call_p2_log",
            log_op,
            {"arguments": log_args},
            f"Emit final commit log via {log_op} ({verdict}, {final_score}, {oss_p2_digest}).",
        ),
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": f"All stateful world writes and external calls finished. auditTrail=[{audit_p1!r}, {audit_p2!r}], status={verdict!r}, auditRef aliases /arguments/0/auditTrail.",
                },
                {
                    "type": "text",
                    "text": "```json\n"
                    + _json_compact({
                        "type": "complete",
                        "kind": "return",
                        "arguments": [final_payload, {"strict": True}],
                        "value": final_value,
                    })
                    + "\n```",
                },
            ],
        },
    ])

    source_hash = (
        normalized_multifile_source_hash(files, entry_file)
        if is_py
        else _js_codebase_source_hash(files, entry_file, entry)
    )
    return {
        "id": task_id,
        "family": fam,
        "language": lang,
        "is_py": is_py,
        "repo": spec["repo"],
        "repo_key": spec["repo_key"],
        "oss_commit": oss_commit,
        "oss_license": oss_license,
        "oss_files": oss_files[:20],
        "codebase_bytes": codebase_bytes,
        "file_count": len(files),
        "entry_file": entry_file,
        "source_hash": source_hash,
        "schema": TINKER_PY_EXECUTION_SCHEMA if is_py else "readable-js-execution/1",
        "case": case,
        "task_obj": task_obj,
        "actions": actions,
    }


# ---------------------------------------------------------------------------
# Live Bridge Replay (with exact `handoverSegments` capture!)
# ---------------------------------------------------------------------------

class _LineWorker:
    def __init__(self, cmd: list[str], env: dict[str, str] | None = None) -> None:
        self._seq = 0
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )

    def request(self, op: str, **payload: Any) -> Any:
        self._seq += 1
        assert self._proc.stdin and self._proc.stdout
        self._proc.stdin.write(_json_compact({"id": self._seq, "op": op, **payload}) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Worker exited during {op}: {err[-500:]}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"Worker {op} failed: {resp.get('error')}")
        return resp["result"]

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.wait(timeout=3)
        except Exception:
            self._proc.kill()
            self._proc.wait()


def _replay_once(
    worker: _LineWorker,
    task_obj: dict[str, Any],
    actions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]] | None, dict[str, Any], int]:
    started = worker.request("start", task=task_obj)
    sid = started["sessionId"]
    linear_msgs = copy.deepcopy(started["messages"])
    segments: list[list[dict[str, Any]]] = []
    cur_seg = copy.deepcopy(started["messages"])
    grade: dict[str, Any] = {}
    compacted_count = 0
    try:
        gen_tok = 0
        for act in actions:
            gen_tok += 10
            act_copy = copy.deepcopy(act)
            linear_msgs.append(act_copy)
            cur_seg.append(copy.deepcopy(act))
            resp = worker.request("step", sessionId=sid, action=act, generatedTokens=gen_tok)
            obs_list = resp.get("messages") or []
            linear_msgs.extend(copy.deepcopy(obs_list))
            if resp.get("compacted"):
                compacted_count += 1
                cm = copy.deepcopy(resp["compactedMessages"])
                # Segment K ends right at the assistant's context.handover turn!
                segments.append(cur_seg)
                # Next segment starts from the exact fresh compacted window [system, tool_declare, merged_user]
                cur_seg = cm
                linear_msgs.append(copy.deepcopy(cm[-1]))
            else:
                cur_seg.extend(copy.deepcopy(obs_list))
            if resp.get("done"):
                grade = resp["grade"]
                break
        if not grade:
            grade = worker.request("grade", sessionId=sid, totalGeneratedTokens=gen_tok)
        segments.append(cur_seg)
        ho_segments = (
            {f"segment{i}": seg for i, seg in enumerate(segments)}
            if compacted_count > 0 and len(segments) >= 2
            else None
        )
        return linear_msgs, ho_segments, grade, compacted_count
    finally:
        worker.request("close", sessionId=sid)


def _final_sig(row: dict[str, Any]) -> str:
    msg = row["messages"][-1]
    c = msg.get("content")
    if isinstance(c, list):
        for p in c:
            if isinstance(p, dict) and p.get("type") == "text":
                return str(p.get("text") or "")
    return str(c or "")


# ---------------------------------------------------------------------------
# Harvest 1 Repo at a Time (strict disk hygiene!)
# ---------------------------------------------------------------------------

def harvest_all_candidates(clone_root: Path) -> list[dict[str, Any]]:
    cands: list[dict[str, Any]] = []

    # 1. 12 JS/TS brand-new repos (48 tasks, 24 pairs)
    for fam_idx, spec in enumerate(JS_OSS_SPECS):
        repo_dir, commit, lic = _clone_single_repo(clone_root, spec["repo"], spec["repo_key"])
        try:
            ent = spec["entity"]
            probe_calls = []
            for key, items, w, reg in [
                ("p1", [41 + fam_idx * 2, 63 + fam_idx, 31 + (fam_idx % 4) * 5], 2 + (fam_idx % 2), "us-east"),
                ("p2", [53 + fam_idx * 2, 57 + fam_idx, 39 + (fam_idx % 3) * 7], 1 + ((fam_idx + 1) % 3), "eu-west"),
            ]:
                probe_calls.append({
                    "p1": {"id": f"{ent}-{fam_idx:02d}-{key}", "items": items, "weight": w, "region": reg},
                    "p2": {"finalScore": spec["threshold"], "threshold": spec["threshold"], "bonus": spec["alt_bonus"], "nextSeq": 5, "routeMode": "standard", "verdict": "queued"},
                })
            probe_out = _run_js_oracle_for_repo(repo_dir, spec["repo_key"], probe_calls)
            p1_metrics = {"p1": probe_out[0]["ossP1Metric"], "p2": probe_out[1]["ossP1Metric"]}

            pipe_boost, entry_file, line_info = _build_pipeline_files(spec, is_py=False, escalation_mode="boost")
            pipe_clamp, _, _ = _build_pipeline_files(spec, is_py=False, escalation_mode="clamp")
            files_boost, cb_bytes, oss_files = _collect_oss_files(repo_dir, spec, is_py=False, pipeline_files=pipe_boost)
            files_clamp = dict(files_boost)
            files_clamp[line_info["p2_file"]] = pipe_clamp[line_info["p2_file"]]

            pair2_ho = fam_idx < 4  # 4 repos x 2 tasks = 8 chained 2-hop JS/TS handover tasks -> 32/48 JS/TS handover!
            cases = _build_4_cases(fam_idx, spec, p1_metrics, pair2_handover=pair2_ho, pair2_hops=2 if pair2_ho else 0)
            full_calls = []
            calcs = []
            for case in cases:
                key = "p1" if "pair1" in case["suffix"] else "p2"
                m1 = p1_metrics[key]
                adjusted = m1 + case["remote_delta"]
                route_mode = "escalated" if case["remote_mode"] == "escalate" else "standard"
                signed_bonus = spec["alt_bonus"] if case["escalation_mode"] == "boost" else -spec["alt_bonus"]
                bonus = signed_bonus if route_mode == "escalated" else 0
                final_score = min(case["policy_cap"], adjusted + bonus)
                verdict = "approved" if final_score >= spec["threshold"] else "queued"
                next_seq = case["prev_seq"] + 1
                calcs.append({
                    "ossMetric": m1, "adjusted": adjusted, "routeMode": route_mode,
                    "bonus": bonus, "finalScore": final_score, "verdict": verdict, "nextSeq": next_seq,
                })
                full_calls.append({
                    "p1": {"id": case["payload_id"], "items": case["items"], "weight": case["policy_weight"], "region": case["env_region"]},
                    "p2": {"finalScore": final_score, "threshold": spec["threshold"], "bonus": bonus, "nextSeq": next_seq, "routeMode": route_mode, "verdict": verdict},
                })
            full_out = _run_js_oracle_for_repo(repo_dir, spec["repo_key"], full_calls)
            for case, calc, oss_res in zip(cases, calcs, full_out):
                assert oss_res["ossP1Metric"] == calc["ossMetric"]
                cands.append(_assemble_candidate(
                    is_py=False, spec=spec, case=case, calc=calc, oss_res=oss_res,
                    files=files_boost if case["escalation_mode"] == "boost" else files_clamp,
                    entry_file=entry_file, line_info=line_info, codebase_bytes=cb_bytes,
                    oss_commit=commit, oss_license=lic, oss_files=oss_files,
                ))
            print(
                f"[wave20b] JS/TS {fam_idx + 1:2d}/12 {spec['repo']:30s} files={len(files_boost):2d} bytes={cb_bytes:6d} commit={commit[:8]} lic={lic}",
                file=sys.stderr, flush=True,
            )
        finally:
            shutil.rmtree(repo_dir, ignore_errors=True)

    # 2. 12 Python brand-new repos (48 tasks, 24 pairs)
    for fam_idx, spec in enumerate(PY_OSS_SPECS):
        repo_dir, commit, lic = _clone_single_repo(clone_root, spec["repo"], spec["repo_key"])
        try:
            ent = spec["entity"]
            p1_metrics = {}
            for key, items, w, reg in [
                ("p1", [41 + fam_idx * 2, 63 + fam_idx, 31 + (fam_idx % 4) * 5], 2 + (fam_idx % 2), "us-east"),
                ("p2", [53 + fam_idx * 2, 57 + fam_idx, 39 + (fam_idx % 3) * 7], 1 + ((fam_idx + 1) % 3), "eu-west"),
            ]:
                probe = _run_py_oss_oracle(
                    repo_dir, spec["repo_key"],
                    {"id": f"{ent}-{fam_idx:02d}-{key}", "items": items, "weight": w, "region": reg},
                    {"finalScore": spec["threshold"], "threshold": spec["threshold"], "bonus": spec["alt_bonus"], "nextSeq": 5, "routeMode": "standard", "verdict": "queued"},
                )
                p1_metrics[key] = probe["ossP1Metric"]

            pipe_boost, entry_file, line_info = _build_pipeline_files(spec, is_py=True, escalation_mode="boost")
            pipe_clamp, _, _ = _build_pipeline_files(spec, is_py=True, escalation_mode="clamp")
            files_boost, cb_bytes, oss_files = _collect_oss_files(repo_dir, spec, is_py=True, pipeline_files=pipe_boost)
            files_clamp = dict(files_boost)
            files_clamp[line_info["p2_file"]] = pipe_clamp[line_info["p2_file"]]

            pair2_ho = fam_idx < 4  # 4 repos x 2 tasks = 8 chained 2-hop Python handover tasks -> 32/48 Python handover!
            for case in _build_4_cases(fam_idx, spec, p1_metrics, pair2_handover=pair2_ho, pair2_hops=2 if pair2_ho else 0):
                key = "p1" if "pair1" in case["suffix"] else "p2"
                m1 = p1_metrics[key]
                adjusted = m1 + case["remote_delta"]
                route_mode = "escalated" if case["remote_mode"] == "escalate" else "standard"
                signed_bonus = spec["alt_bonus"] if case["escalation_mode"] == "boost" else -spec["alt_bonus"]
                bonus = signed_bonus if route_mode == "escalated" else 0
                final_score = min(case["policy_cap"], adjusted + bonus)
                verdict = "approved" if final_score >= spec["threshold"] else "queued"
                next_seq = case["prev_seq"] + 1
                oss_res = _run_py_oss_oracle(
                    repo_dir, spec["repo_key"],
                    {"id": case["payload_id"], "items": case["items"], "weight": case["policy_weight"], "region": case["env_region"]},
                    {"finalScore": final_score, "threshold": spec["threshold"], "bonus": bonus, "nextSeq": next_seq, "routeMode": route_mode, "verdict": verdict},
                )
                assert oss_res["ossP1Metric"] == m1
                cands.append(_assemble_candidate(
                    is_py=True, spec=spec, case=case,
                    calc={"ossMetric": m1, "adjusted": adjusted, "routeMode": route_mode, "bonus": bonus, "finalScore": final_score, "verdict": verdict, "nextSeq": next_seq},
                    oss_res=oss_res,
                    files=files_boost if case["escalation_mode"] == "boost" else files_clamp,
                    entry_file=entry_file, line_info=line_info, codebase_bytes=cb_bytes,
                    oss_commit=commit, oss_license=lic, oss_files=oss_files,
                ))
            print(
                f"[wave20b] Python {fam_idx + 1:2d}/12 {spec['repo']:30s} files={len(files_boost):2d} bytes={cb_bytes:6d} commit={commit[:8]} lic={lic}",
                file=sys.stderr, flush=True,
            )
        finally:
            shutil.rmtree(repo_dir, ignore_errors=True)

    return cands


def preflight_inkling_65k_expanded(
    rows: list[dict[str, Any]],
    *,
    model: str = INKLING_MODEL,
    max_context_tokens: int = MAX_INKLING_CONTEXT_TOKENS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Exact 65,536-token Inkling SFT preflight across ALL expanded handover segments."""
    adapter = TinkerAdapter({
        "model": model,
        "max_context_tokens": max_context_tokens,
        "effort": 0.5,
    })
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    seg_token_counts: list[int] = []
    total_expanded_segments = 0

    for r in rows:
        expanded = expand_handover_sft_examples(r)
        if not expanded:
            dropped.append({"id": r.get("id"), "reason": "empty_expanded"})
            continue
        row_max_toks = 0
        row_ok = True
        for seg_ex in expanded:
            seg_msgs = seg_ex["messages"]
            try:
                datums = adapter.render_sft(seg_msgs)
                if not datums:
                    row_ok = False
                    dropped.append({"id": r.get("id"), "reason": "empty_datums"})
                    break
                toks = max(len(d.model_input.to_ints()) + 1 for d in datums)
                row_max_toks = max(row_max_toks, toks)
                seg_token_counts.append(toks)
                if toks > max_context_tokens:
                    row_ok = False
                    dropped.append({"id": r.get("id"), "reason": f"over_65k:{toks}"})
                    break
            except Exception as err:
                row_ok = False
                dropped.append({"id": r.get("id"), "reason": f"render_err:{type(err).__name__}:{str(err)[:100]}"})
                break
        if row_ok:
            total_expanded_segments += len(expanded)
            r["metadata"]["inklingExpandedSegmentCount"] = len(expanded)
            r["metadata"]["inklingMaxExpandedSegmentTokens"] = row_max_toks
            r["task"]["metadata"]["inklingExpandedSegmentCount"] = len(expanded)
            r["task"]["metadata"]["inklingMaxExpandedSegmentTokens"] = row_max_toks
            kept.append(r)

    summary = {
        "model": model,
        "max_context_tokens": max_context_tokens,
        "input_rows": len(rows),
        "passed_rows": len(kept),
        "dropped_rows": len(dropped),
        "pass_rate": round(len(kept) / len(rows), 4) if rows else 1.0,
        "total_expanded_sft_segments": total_expanded_segments,
        "max_segment_tokens": max(seg_token_counts) if seg_token_counts else 0,
        "mean_segment_tokens": round(sum(seg_token_counts) / len(seg_token_counts), 1) if seg_token_counts else 0.0,
        "dropped_samples": dropped[:10],
    }
    return kept, summary


def main() -> int:
    t0 = time.monotonic()
    parser = argparse.ArgumentParser(description="Build Wave 20B Deep Real-OSS Whole-Codebase + Handover Pack.")
    parser.add_argument("--clone-root", type=Path, default=DEFAULT_CLONE_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(args.clone_root, ignore_errors=True)
    try:
        cands = harvest_all_candidates(args.clone_root)
    finally:
        shutil.rmtree(args.clone_root, ignore_errors=True)

    print(
        f"[wave20b] Harvested {len(cands)} candidates across {len({c['repo'] for c in cands})} brand-new OSS repos; "
        "starting 2x live-bridge replay verification...",
        file=sys.stderr, flush=True,
    )

    js_w1 = _LineWorker(["node", str(REPO_ROOT / "tools/tinker-execution.mjs")])
    js_w2 = _LineWorker(["node", str(REPO_ROOT / "tools/tinker-execution.mjs")])
    env101 = {**os.environ, "PYTHONHASHSEED": "101"}
    env202 = {**os.environ, "PYTHONHASHSEED": "202"}
    py_w1 = _LineWorker([sys.executable, str(REPO_ROOT / "tools/tinker-execution-py.py")], env=env101)
    py_w2 = _LineWorker([sys.executable, str(REPO_ROOT / "tools/tinker-execution-py.py")], env=env202)

    rows: list[dict[str, Any]] = []
    pair_sigs: dict[str, list[tuple[str, str]]] = {}
    handover_count = 0
    chained_2hop_count = 0
    by_lang: Counter[str] = Counter()

    try:
        for idx, c in enumerate(cands, start=1):
            w1, w2 = (py_w1, py_w2) if c["is_py"] else (js_w1, js_w2)
            lin1, segs1, g1, comp1 = _replay_once(w1, c["task_obj"], c["actions"])
            lin2, segs2, g2, comp2 = _replay_once(w2, c["task_obj"], c["actions"])
            if not (g1.get("success") and g2.get("success")):
                raise RuntimeError(f"Live bridge replay failed on {c['id']}: g1={g1}, g2={g2}")
            if lin1 != lin2 or segs1 != segs2 or comp1 != comp2:
                raise RuntimeError(f"2x determinism failed on {c['id']}")
            exp_ho = int(c["case"]["handover_hops"]) if c["case"]["enable_handover"] else 0
            if comp1 != exp_ho:
                raise RuntimeError(f"Expected {exp_ho} handovers on {c['id']}, got {comp1}")
            if exp_ho > 0:
                assert segs1 is not None and len(segs1) == exp_ho + 1
                # Verify merged single user message + harness tally in every compacted segment!
                for k_idx in range(1, exp_ho + 1):
                    seg_msgs = segs1[f"segment{k_idx}"]
                    user_msgs = [m for m in seg_msgs if m.get("role") == "user"]
                    assert len(user_msgs) == 1, f"{c['id']} segment{k_idx} expected 1 merged user msg, got {len(user_msgs)}"
                    assert "Completed runtime summary (harness-verified):" in str(user_msgs[0].get("content") or "")
                handover_count += 1
                if exp_ho >= 2:
                    chained_2hop_count += 1

            pid = c["case"]["pair_id"]
            task_hash = _sha256(_json_compact(c["task_obj"]))
            split_comp = f"{c['family']}::{pid}"
            meta: dict[str, Any] = {
                "wave": "wave20b-deep-oss-handover",
                "track": "wave20b-whole-codebase-handover",
                "oss_repo": c["repo"],
                "ossRepo": c["repo"],
                "oss_url": f"https://github.com/{c['repo']}",
                "oss_ref": "HEAD",
                "oss_commit": c["oss_commit"],
                "oss_license": c["oss_license"],
                "oss_files": c["oss_files"],
                "realOss": True,
                "language": c["language"],
                "tier": 5,
                "multifile": True,
                "fileCount": c["file_count"],
                "codebaseBytes": c["codebase_bytes"],
                "entryFile": c["entry_file"],
                "enableHandover": bool(exp_ho > 0),
                "handoverCount": exp_ho,
                "pairId": pid,
                "pairKind": c["case"]["pair_kind"],
                "pairRole": "base" if c["case"]["pair_variant"] == "a" else "counterfactual",
                "replayVerified": True,
                "liveBridge2xVerified": True,
                "taskHash": task_hash,
                "split_component": split_comp,
                "features": sorted(set([
                    "wave20b",
                    "real-oss-multifile",
                    "whole-codebase-40k-180k",
                    "code-list",
                    "code-search",
                    "code-load-outline",
                    "code-load-imports",
                    "code-load-symbol",
                    "code-load-range",
                    "code-load-file",
                    "batched-parallel-reads",
                    "stateful-virtual-world",
                    "alias-preservation",
                    "effectful-http-io",
                    "causal-pair",
                    *(["context-handover-compaction", "handover-segments"] if exp_ho > 0 else ["full-window-whole-codebase"]),
                    *(["chained-2hop-handover"] if exp_ho >= 2 else []),
                ])),
            }
            if segs1 is not None:
                meta["handoverSegments"] = segs1

            row = {
                "schema": c["schema"],
                "id": c["id"],
                "family": c["family"],
                "language": c["language"],
                "sourceHash": c["source_hash"],
                "taskHash": task_hash,
                "split": "train",
                "split_component": split_comp,
                "pairId": pid,
                "track": "wave20b-whole-codebase-handover",
                "wave": "wave20b-deep-oss-handover",
                "task": c["task_obj"],
                "messages": lin1,
                "metadata": meta,
            }
            rows.append(row)
            by_lang[c["language"]] += 1
            pair_sigs.setdefault(pid, []).append((row["id"], _final_sig(row)))
            if idx % 16 == 0 or idx == len(cands):
                print(
                    f"[wave20b] 2x-verified {idx}/{len(cands)} (handover={handover_count}, 2hop={chained_2hop_count})",
                    file=sys.stderr, flush=True,
                )
    finally:
        js_w1.close()
        js_w2.close()
        py_w1.close()
        py_w2.close()

    # Verify all 48 causal pairs diverge!
    divergent_pairs = 0
    for pid, members in sorted(pair_sigs.items()):
        if len(members) != 2:
            raise RuntimeError(f"Pair {pid} has {len(members)} members")
        if members[0][1] == members[1][1]:
            raise RuntimeError(f"Non-divergent Wave 20B pair {pid}: {members[0][0]} vs {members[1][0]}")
        divergent_pairs += 1

    # Exact 65,536-token Inkling SFT preflight across expand_handover_sft_examples!
    if args.skip_preflight:
        final_rows = rows
        preflight = {"skipped": True, "passed_rows": len(final_rows), "input_rows": len(rows), "pass_rate": 1.0}
    else:
        print("[wave20b] Running exact 65,536-token Inkling SFT preflight across expand_handover_sft_examples...", file=sys.stderr, flush=True)
        final_rows, preflight = preflight_inkling_65k_expanded(rows)
        print(
            f"[wave20b] Preflight 65K: {preflight['passed_rows']}/{preflight['input_rows']} rows "
            f"({preflight['total_expanded_sft_segments']} expanded SFT segments, "
            f"max={preflight['max_segment_tokens']} tok, mean={preflight['mean_segment_tokens']} tok)",
            file=sys.stderr, flush=True,
        )

    # Zero-leakage audit across ALL 7 frozen benchmarks!
    zero_leak = audit_zero_leakage_vs_7_benchmarks(final_rows)

    all_passed = bool(
        zero_leak["passed"]
        and preflight["passed_rows"] == len(rows)
        and len(final_rows) >= 80
        and divergent_pairs >= 40
        and handover_count >= 40
    )

    out_jsonl = args.out_dir / "wave20b-deep-oss-handover.jsonl"
    write_jsonl(out_jsonl, final_rows)

    manifest = {
        "schema": "wave20b-deep-oss-handover-manifest/v1",
        "name": "Wave 20B Deep Real-OSS Whole-Codebase (15-60 files, 40-180 KB) + Handover Pack",
        "real_oss_only": True,
        "total_rows": len(final_rows),
        "by_language": dict(sorted(by_lang.items())),
        "js_ts_rows": by_lang.get("js", 0) + by_lang.get("ts", 0),
        "python_rows": by_lang.get("py", 0),
        "unique_oss_repos": len({r["metadata"]["oss_repo"] for r in final_rows}),
        "oss_repos": sorted({r["metadata"]["oss_repo"] for r in final_rows}),
        "unique_families": len({r["family"] for r in final_rows}),
        "divergent_causal_pairs": divergent_pairs,
        "handover_rows": handover_count,
        "handover_rate": round(handover_count / len(final_rows), 4) if final_rows else 0.0,
        "chained_2hop_handover_rows": chained_2hop_count,
        "full_window_rows": len(final_rows) - handover_count,
        "min_files": min(r["metadata"]["fileCount"] for r in final_rows),
        "max_files": max(r["metadata"]["fileCount"] for r in final_rows),
        "min_codebase_bytes": min(r["metadata"]["codebaseBytes"] for r in final_rows),
        "max_codebase_bytes": max(r["metadata"]["codebaseBytes"] for r in final_rows),
        "replay_verification_rate": 1.0,
        "preflight_65k": preflight,
        "zero_leakage_7_benchmarks_passed": zero_leak["passed"],
        "audit_passed": all_passed,
        "file": str(out_jsonl),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }

    audit_doc = {
        "schema": "wave20b-deep-oss-handover-audit/v1",
        "passed": all_passed,
        "zero_leakage_vs_7_benchmarks": zero_leak,
        "preflight_65k": preflight,
        "divergent_causal_pairs": divergent_pairs,
        "handover_rows_with_segments": sum(1 for r in final_rows if isinstance(r["metadata"].get("handoverSegments"), dict)),
    }

    atomic_json(args.out_dir / "wave20b-manifest.json", manifest)
    atomic_json(args.out_dir / "wave20b-audit.json", audit_doc)

    if not all_passed:
        raise RuntimeError(f"Wave 20B audit FAILED! See {args.out_dir / 'wave20b-audit.json'}")

    print(json.dumps(manifest, indent=2), file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
