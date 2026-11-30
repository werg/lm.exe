#!/usr/bin/env python3
"""Wave 17A: Real-OSS & Real-Stdlib-I/O Messy Parity Pack Builder (Part 1: 7 languages).

Builds 168 verified 100%-real-OSS multi-file messy side-effect tasks (24 per language,
42 unique real GitHub OSS repos / families, 84 divergent counterfactual causal pairs,
>= 28 live context.handover trajectories) across:
  rust, java, cpp, c, zig, haskell, racket.

Strictly sequential (`workers=1`, low RAM, shallow-cloning into `/tmp/wave17a-oss/`
with immediate cleanup after every repository).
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
from wave17a_lang_c import build_wave17a_c_tasks  # noqa: E402
from wave17a_lang_cpp import build_wave17a_cpp_tasks  # noqa: E402
from wave17a_lang_haskell import build_wave17a_haskell_tasks  # noqa: E402
from wave17a_lang_java import build_wave17a_java_tasks  # noqa: E402
from wave17a_lang_racket import build_wave17a_racket_tasks  # noqa: E402
from wave17a_lang_rust import build_wave17a_rust_tasks  # noqa: E402
from wave17a_lang_zig import build_wave17a_zig_tasks  # noqa: E402

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "runs" / "wave17a-real-io-polyglot"

LANG_BUILDERS: dict[str, Callable[[], list[dict]]] = {
    "rust": build_wave17a_rust_tasks,
    "java": build_wave17a_java_tasks,
    "cpp": build_wave17a_cpp_tasks,
    "c": build_wave17a_c_tasks,
    "zig": build_wave17a_zig_tasks,
    "haskell": build_wave17a_haskell_tasks,
    "racket": build_wave17a_racket_tasks,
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
        if lang not in LANG_BUILDERS:
            raise ValueError(f"Unknown language {lang!r}; valid: {sorted(LANG_BUILDERS)}")
        print(f"[wave17a] building {lang}...", file=sys.stderr, flush=True)
        rows = LANG_BUILDERS[lang]()
        cleanup_tmp_oss()
        out_path = shards_dir / f"{lang}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json_compact(r) + "\n")
        total += len(rows)
        repos = sorted({r["metadata"]["oss_repo"] for r in rows})
        ho = sum(1 for r in rows if r["metadata"].get("enableHandover"))
        print(
            f"[wave17a] {lang}: {len(rows)} tasks, {len(repos)} real OSS repos, {ho} handover -> {out_path}",
            file=sys.stderr,
            flush=True,
        )
    cleanup_tmp_oss()
    print(f"[wave17a] total built across {len(langs)} languages: {total}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
