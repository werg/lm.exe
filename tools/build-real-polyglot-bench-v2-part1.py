#!/usr/bin/env python3
"""Frozen Held-Out `RealPolyglotBench v2` (Part 1: 70 Real-OSS Hard Messy-I/O Tasks) Builder.

Builds 70 brand-new held-out 100%-real-OSS multi-file messy real-I/O benchmark tasks
(10 tasks / 5 divergent causal pairs / 3 disjoint real GitHub OSS repos per track) across:
  1. rust-messy-io   (rust)
  2. java-messy-io   (java)
  3. cpp-messy-io    (cpp)
  4. c-messy-io      (c)
  5. zig-messy-io    (zig)
  6. haskell-fp-hard (haskell)
  7. racket-fp-hard  (racket)

NEVER modifies `realexecbench-v1`, `polyglot-bench-v1`, `polyglot-bench-v1-ext`, or `polyglot-bench-v1-fp`!
Strictly sequential (`workers=1`, low RAM, immediate `/tmp/wave17a-oss/` cleanup).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Callable

_TOOLS_DIR = str(Path(__file__).resolve().parent)
_TRAINING_DIR = str(Path(__file__).resolve().parents[1] / "training")
for _p in (_TOOLS_DIR, _TRAINING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wave17a_oss_lib import cleanup_tmp_oss, json_compact  # noqa: E402
from wave17a_lang_c import build_bench_v2_c_tasks  # noqa: E402
from wave17a_lang_cpp import build_bench_v2_cpp_tasks  # noqa: E402
from wave17a_lang_haskell import build_bench_v2_haskell_tasks  # noqa: E402
from wave17a_lang_java import build_bench_v2_java_tasks  # noqa: E402
from wave17a_lang_racket import build_bench_v2_racket_tasks  # noqa: E402
from wave17a_lang_rust import build_bench_v2_rust_tasks  # noqa: E402
from wave17a_lang_zig import build_bench_v2_zig_tasks  # noqa: E402

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "runs" / "real-polyglot-bench-v2"

BENCH_BUILDERS: dict[str, Callable[[], list[dict]]] = {
    "rust": build_bench_v2_rust_tasks,
    "java": build_bench_v2_java_tasks,
    "cpp": build_bench_v2_cpp_tasks,
    "c": build_bench_v2_c_tasks,
    "zig": build_bench_v2_zig_tasks,
    "haskell": build_bench_v2_haskell_tasks,
    "racket": build_bench_v2_racket_tasks,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--languages",
        default="rust,java,cpp,c,zig,haskell,racket",
        help="Comma-separated subset of languages to build sequentially.",
    )
    args = parser.parse_args(argv)
    langs = [x.strip() for x in args.languages.split(",") if x.strip()]
    shards_dir = args.out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for lang in langs:
        if lang not in BENCH_BUILDERS:
            raise ValueError(f"Unknown language {lang!r}; valid: {sorted(BENCH_BUILDERS)}")
        print(f"[real-polyglot-bench-v2] building {lang}...", file=sys.stderr, flush=True)
        rows = BENCH_BUILDERS[lang]()
        cleanup_tmp_oss()
        out_path = shards_dir / f"{lang}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json_compact(r) + "\n")
        total += len(rows)
        repos = sorted({r["metadata"]["oss_repo"] for r in rows})
        ho = sum(1 for r in rows if r["metadata"].get("enableHandover"))
        print(
            f"[real-polyglot-bench-v2] {lang}: {len(rows)} tasks, {len(repos)} real OSS repos, {ho} handover -> {out_path}",
            file=sys.stderr,
            flush=True,
        )
    cleanup_tmp_oss()
    print(f"[real-polyglot-bench-v2] total built across {len(langs)} languages: {total}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
