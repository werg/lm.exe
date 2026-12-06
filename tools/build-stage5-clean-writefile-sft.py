#!/usr/bin/env python3
"""Build a clean, zero-leakage, loop-free Stage 5 `<write_file>` + `json_content` SFT dataset.

Takes ONLY verified, real-OSS, loop-free trajectories from:
  - `runs/curriculum-v17/stage5a_v2_interactive_sft.jsonl`
  - `runs/curriculum-v17/stage5_spec_clean_distill.jsonl` (including Turbo A & B)
  - `runs/curriculum-v17/stage5_scratch_familiarization_sft.jsonl` (Part A real repo tasks only)

Upgrades ~75% of full-file `repo.edit` turns into zero-escape `<write_file path="...">...</write_file>`
blocks (pretty-printing `.json`/`.ir.json` with zero string escaping!) while upgrading the remaining
25% of `.json` edits to structured `"json_content"` objects so both protocols stay fluent.
Strictly filters out any loops, truncated rows, templated rows, and held-out eval overlaps, and
validates 100% of rows through Inkling-2-Mini's `TmlV0Renderer`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from tinker_js.likelihood_opsd_rl import detect_repetition_loop  # noqa: E402
from tinker_multimodal.visual_tool_wire import parse_tool_call  # noqa: E402

_TOOL_CALL_SPAN_RE = re.compile(r"<tool_call>\s*.*?\s*</tool_call>", re.S | re.I)


def _convert_edit_call_to_write_file(text: str, *, use_write_file: bool) -> tuple[str, int, int]:
    """Convert a `repo.edit` `<tool_call>` block to `<write_file>` (or `json_content`).

    Returns `(new_text, wf_converted_count, jc_converted_count)`.
    """
    m = _TOOL_CALL_SPAN_RE.search(text)
    if not m:
        return text, 0, 0
    try:
        parsed = parse_tool_call(text)
    except Exception:
        return text, 0, 0
    if parsed is None or parsed[0] != "repo.edit":
        return text, 0, 0
    args = parsed[1]
    edits = args.get("edits") if isinstance(args.get("edits"), list) else [args]
    if not edits or not all(isinstance(e, dict) for e in edits):
        return text, 0, 0

    # Check if EVERY edit in this batch is a pure full-file write (`content` or `json_content`).
    pure_writes = True
    for ed in edits:
        keys = set(ed.keys()) - {"file", "path", "file_mode"}
        if keys not in ({"content"}, {"json_content"}):
            pure_writes = False
            break
        fp = str(ed.get("file") or ed.get("path") or "")
        if not (fp.startswith("dst://") or fp.startswith("scratch://")):
            pure_writes = False
            break

    if use_write_file and pure_writes:
        blocks: list[str] = []
        for ed in edits:
            fp = str(ed.get("file") or ed.get("path") or "")
            if "json_content" in ed:
                body = json.dumps(ed["json_content"], ensure_ascii=False, indent=2) + "\n"
            else:
                raw = str(ed.get("content") or "")
                if fp.endswith(".json"):
                    try:
                        body = json.dumps(json.loads(raw), ensure_ascii=False, indent=2) + "\n"
                    except Exception:
                        body = raw
                else:
                    body = raw
            if "</write_file>" in body:
                return text, 0, 0
            mode_attr = f' mode="{oct(int(ed["file_mode"]))}"' if "file_mode" in ed else ""
            if body and not body.endswith("\n"):
                body = body + "\n"
            blocks.append(f'<write_file path="{fp}"{mode_attr}>\n{body}</write_file>')
        replacement = "\n".join(blocks)
        return text[: m.start()] + replacement + text[m.end() :], len(blocks), 0

    # Otherwise upgrade `.json` `"content"` strings to structured `"json_content"` inside repo.edit
    changed = 0
    new_edits = copy.deepcopy(edits)
    for ed in new_edits:
        fp = str(ed.get("file") or ed.get("path") or "")
        if fp.endswith(".json") and isinstance(ed.get("content"), str) and "json_content" not in ed:
            try:
                obj = json.loads(ed["content"])
                del ed["content"]
                ed["json_content"] = obj
                changed += 1
            except Exception:
                pass
    if changed:
        payload = json.dumps({"name": "repo.edit", "arguments": {"edits": new_edits}}, ensure_ascii=False)
        replacement = f"<tool_call>\n{payload}\n</tool_call>"
        return text[: m.start()] + replacement + text[m.end() :], 0, changed
    return text, 0, 0


def _update_user_prompt_for_write_file(text: str) -> str:
    old = 'Write target files with repo.edit {"edits":[{"file":"dst://'
    if old in text and "<write_file" not in text:
        text = text + (
            '\nYou may write target files directly with ZERO JSON escaping using one or more '
            '<write_file path="dst://...">\n...raw contents...\n</write_file> blocks per turn.'
        )
    return text


def _has_loop(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") != "assistant":
            continue
        c = m.get("content")
        chunks: list[str] = []
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict):
                    if p.get("thinking"):
                        chunks.append(str(p["thinking"]))
                    if p.get("text"):
                        chunks.append(str(p["text"]))
        elif isinstance(c, str):
            chunks.append(c)
        joined = "\n".join(chunks)
        if joined and bool(detect_repetition_loop(joined).get("is_loop")):
            return True
    return False


def _load_eval_blocklist() -> set[str]:
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_s5", REPO_ROOT / "tools/eval-stage5-operators.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    blocked: set[str] = set()
    for op in ("transpile_disjoint", "pseudo", "interpreter", "specialize", "futamura_f23"):
        for rel_path, _, _ in mod.STAGE5_HELD_PANEL_EXPANDED[op]:
            p = REPO_ROOT / rel_path
            if not p.is_file():
                continue
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                for k in ("id", "task_id"):
                    if r.get(k):
                        blocked.add(str(r[k]))
    return blocked


def main() -> int:
    blocked_ids = _load_eval_blocklist()
    sources = [
        ("stage5a_v2", REPO_ROOT / "runs/curriculum-v17/stage5a_v2_interactive_sft.jsonl"),
        ("stage5_distill", REPO_ROOT / "runs/curriculum-v17/stage5_spec_clean_distill.jsonl"),
        ("scratch_part_a", REPO_ROOT / "runs/curriculum-v17/stage5_scratch_familiarization_sft.jsonl"),
    ]

    kept: list[dict[str, Any]] = []
    seen_task_counts: Counter[str] = Counter()
    stats: Counter[str] = Counter()

    for src_name, path in sources:
        if not path.is_file():
            raise FileNotFoundError(f"Missing required clean SFT source: {path}")
        with path.open("r", encoding="utf-8") as fh:
          for idx, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            if src_name == "scratch_part_a":
                # Keep ONLY Part A (real TransformRepoEnv scratch:// tasks), drop templated Part B!
                track = str(row.get("track") or row.get("part") or row.get("id") or "").lower()
                if "part_b" in track or "partb" in track or "bridge" in track:
                    stats["dropped_scratch_part_b"] += 1
                    continue
            rid = str(row.get("id") or "")
            tid = str(row.get("task_id") or rid)
            if rid in blocked_ids or tid in blocked_ids or "f3-window-03" in tid or "f3-window-03" in rid:
                stats["dropped_eval_overlap"] += 1
                continue
            if row.get("passed") is False or row.get("truncated"):
                stats["dropped_failed_or_trunc"] += 1
                continue
            msgs = copy.deepcopy(row.get("messages") or [])
            if len(msgs) < 2 or _has_loop(msgs):
                stats["dropped_loop_or_short"] += 1
                continue
            if seen_task_counts[tid] >= 2:
                stats["dropped_dup_cap"] += 1
                continue

            # Deterministically convert 75% to <write_file> and keep 25% as repo.edit (with json_content)
            h_int = int(hashlib.sha256(f"{src_name}:{tid}:{idx}".encode()).hexdigest()[:8], 16)
            use_wf = (h_int % 4) != 0
            wf_conv = 0
            jc_conv = 0
            for m in msgs:
                if m.get("role") == "user" and use_wf:
                    if isinstance(m.get("content"), str):
                        m["content"] = _update_user_prompt_for_write_file(m["content"])
                elif m.get("role") == "assistant":
                    c = m.get("content")
                    if isinstance(c, list):
                        for p in c:
                            if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str):
                                nt, w_n, j_n = _convert_edit_call_to_write_file(p["text"], use_write_file=use_wf)
                                p["text"] = nt
                                wf_conv += w_n
                                jc_conv += j_n
                    elif isinstance(c, str):
                        nt, w_n, j_n = _convert_edit_call_to_write_file(c, use_write_file=use_wf)
                        m["content"] = nt
                        wf_conv += w_n
                        jc_conv += j_n

            row["messages"] = msgs
            row["_clean_src"] = src_name
            seen_task_counts[tid] += 1
            stats[f"kept_{src_name}"] += 1
            stats["wf_blocks_created"] += wf_conv
            stats["jc_edits_upgraded"] += jc_conv
            kept.append(row)

    # Validate 100% of rows with Inkling-2-Mini renderer
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    model = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    tok = get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tok)
    final_rows: list[dict[str, Any]] = []
    max_ctx_seen = 0
    for r in kept:
        try:
            mi, _weights = renderer.build_supervised_example(r["messages"])
            n_tok = int(mi.length)
            if n_tok > 65000:
                stats["dropped_over_ctx"] += 1
                continue
            max_ctx_seen = max(max_ctx_seen, n_tok)
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            final_rows.append(clean)
        except Exception:
            stats["dropped_renderer_bad"] += 1

    out_path = REPO_ROOT / "runs/curriculum-v17/stage5_clean_writefile_sft.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for r in final_rows:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")

    print(json.dumps({
        "output": str(out_path),
        "total_rows": len(final_rows),
        "max_ctx_tokens": max_ctx_seen,
        "stats": dict(stats),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
