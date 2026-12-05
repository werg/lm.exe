#!/usr/bin/env python3
"""Build a balanced, bounded, real-OSS Stage 5A Operator Warm-Up SFT dataset.

Curates clean multi-turn and single-turn verified teacher demonstrations from all four
audited Stage 5 operator pools (`transpile`, `pseudo`, `interpreter`, `specialize`) in
`tools/operator_portfolio/specialist-inputs.json`, specifically eliminating:
  - cold-start protocol shock (`repo.atlas`/`repo.read`/`repo.edit`/`repo.run_test`,
    `lm.pseudo/1` schema & execution, Futamura F1/F2/F3 specialization/compiler-gen),
  - oversized single-shot dumps (>16k chars in one assistant message or >48k total chars),
  - label-collapsed sources (`runs/weval-lua-held-shifts/train.jsonl`),
  - track-size lopsidedness (round-robin balances tracks within each operator, capping
    each operator to `per_operator` rows so all four pillars get equal 25% share).
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "training") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "training"))

from tinker_js.prompt_standards import enhance_messages_prompts

DEFAULT_EXCLUDE = {
    "runs/weval-lua-held-shifts/train.jsonl",
}


def _row_track_key(row: dict, fallback_file: str) -> str:
    return str(row.get("track") or row.get("language") or fallback_file)


def _msg_char_stats(messages: list[dict]) -> tuple[int, int, int]:
    total = 0
    max_asst = 0
    n_asst = 0
    for m in messages:
        c = m.get("content", "")
        ln = len(c) if isinstance(c, str) else len(json.dumps(c, ensure_ascii=False))
        total += ln
        if m.get("role") == "assistant":
            n_asst += 1
            if ln > max_asst:
                max_asst = ln
    return total, max_asst, n_asst


def build_stage5_warmup(
    *,
    manifest_path: Path,
    out_path: Path,
    per_operator: int = 64,
    max_total_chars: int = 48000,
    max_asst_chars: int = 16000,
    seed: int = 517,
) -> dict:
    spec = json.loads(manifest_path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    selected_rows: list[dict] = []
    report: dict[str, dict] = {}

    for op_name in ("transpile", "pseudo", "interpreter", "specialize"):
        sources = spec["specialists"][op_name].get("likelihood_rl_sources", [])
        by_track: dict[str, list[dict]] = collections.defaultdict(list)
        skipped_oversized = 0
        skipped_excluded = 0
        skipped_invalid = 0
        seen_ids: set[str] = set()

        for src in sources:
            rel_path = str(src["path"])
            if rel_path in DEFAULT_EXCLUDE:
                skipped_excluded += 1
                continue
            p = _REPO_ROOT / rel_path
            if not p.is_file():
                continue
            for line in p.open(encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                split = str(row.get("split") or "")
                if split and split.lower() not in ("train", "training"):
                    skipped_invalid += 1
                    continue
                msgs = row.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 2:
                    skipped_invalid += 1
                    continue
                tot_c, max_a, n_a = _msg_char_stats(msgs)
                if n_a <= 0:
                    skipped_invalid += 1
                    continue
                if tot_c > max_total_chars or max_a > max_asst_chars:
                    skipped_oversized += 1
                    continue
                rid = str(row.get("id") or row.get("task_id") or f"{rel_path}:{len(seen_ids)}")
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                trk = _row_track_key(row, p.parent.name + "/" + p.stem)
                clean = {
                    "id": f"s5a_warmup::{op_name}::{rid}",
                    "split": "train",
                    "operator": op_name,
                    "track": trk,
                    "source_file": rel_path,
                    "language": row.get("language"),
                    "oss_repo": row.get("oss_repo"),
                    "messages": enhance_messages_prompts(msgs),
                }
                by_track[trk].append(clean)

        # Deterministic track-balanced round-robin selection
        tracks = sorted(by_track.keys())
        for t in tracks:
            rng.shuffle(by_track[t])
        picked: list[dict] = []
        track_picked = collections.Counter()
        while len(picked) < per_operator:
            progressed = False
            for t in tracks:
                if by_track[t]:
                    picked.append(by_track[t].pop())
                    track_picked[t] += 1
                    progressed = True
                    if len(picked) >= per_operator:
                        break
            if not progressed:
                break

        selected_rows.extend(picked)
        report[op_name] = {
            "selected": len(picked),
            "unique_tracks": len(track_picked),
            "top_tracks": track_picked.most_common(6),
            "skipped_oversized": skipped_oversized,
            "skipped_excluded_files": skipped_excluded,
            "skipped_invalid": skipped_invalid,
        }

    rng.shuffle(selected_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in selected_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {"total_selected": len(selected_rows), "out_path": str(out_path), "operators": report}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=_REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json")
    ap.add_argument("--out", type=Path, default=_REPO_ROOT / "runs/curriculum-v17/stage5a_operator_warmup_sft.jsonl")
    ap.add_argument("--per-operator", type=int, default=64)
    ap.add_argument("--max-total-chars", type=int, default=48000)
    ap.add_argument("--max-asst-chars", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=517)
    args = ap.parse_args()
    summary = build_stage5_warmup(
        manifest_path=args.manifest,
        out_path=args.out,
        per_operator=args.per_operator,
        max_total_chars=args.max_total_chars,
        max_asst_chars=args.max_asst_chars,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
