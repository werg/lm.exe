#!/usr/bin/env python3
"""Live Multi-Turn Visual-Feedback Loop Evaluator (Wave 25 / `VisualLoopEnv`).

Runs a Tinker model or sampler checkpoint interactively inside `VisualLoopEnv`
(`render_svg`, `render_html`, `render_3d`, `render_pose`), returning real
`TARGET | CANDIDATE | 3x DIFF` PNG observations at every tool turn, and measures:
  - Turn-1 (1-shot) pass rate & mean score
  - Multi-turn final pass rate & mean score (up to `--max-turns`)
  - Tool invocation rate, mean turns, and multi-turn refinement lift!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.multimodal_stage17 import hydrate_multimodal_messages  # noqa: E402
from tinker_multimodal.visual_loop import VisualLoopEnv  # noqa: E402


DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def _extract_response_parts(parsed_msg: dict[str, Any]) -> tuple[str | None, str]:
    """Split a renderer-parsed assistant message into `(thinking, visible_text)`."""
    content = parsed_msg.get("content")
    if isinstance(content, str):
        return None, content
    if isinstance(content, list):
        thinks: list[str] = []
        texts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "thinking":
                    thinks.append(str(part.get("thinking") or ""))
                elif part.get("type") == "text":
                    texts.append(str(part.get("text") or ""))
        thinking = "\n".join(t for t in thinks if t.strip()) or None
        return thinking, "\n".join(texts)
    return None, str(content or "")


def evaluate_visual_loop(
    *,
    model: str,
    eval_path: Path,
    output_dir: Path,
    checkpoint: str | None = None,
    label: str = "visual-loop",
    effort: float = 0.5,
    max_turns: int = 4,
    max_tokens: int = 8192,
    max_ctx: int = 65536,
    temperature: float = 0.0,
    concurrency: int = 4,
    limit: int = 0,
    resume: bool = False,
) -> dict[str, Any]:
    import tinker
    from tinker import types
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit > 0:
        rows = rows[:limit]

    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / "results.jsonl"
    artifacts_root = output_dir / "renders"
    artifacts_root.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict[str, Any]] = {}
    if resume and results_file.is_file():
        for line in results_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("id"):
                    existing[str(rec["id"])] = rec
        print(f"[eval-vloop] resuming with {len(existing)}/{len(rows)} cached tasks", flush=True)

    tok = tokenizer_utils.get_tokenizer(model)
    rname = model_info.get_recommended_renderer_name(model)
    renderer = renderers.get_renderer(rname, tok)
    stop_seqs = renderer.get_stop_sequences()

    t0 = time.monotonic()
    sc = tinker.ServiceClient()
    try:
        if checkpoint:
            sampler = sc.create_sampling_client(model_path=checkpoint).result()
        else:
            sampler = sc.create_sampling_client(base_model=model).result()

        def _run_episode(row: dict[str, Any]) -> dict[str, Any]:
            tid = str(row.get("id", "unknown"))
            track = str(row.get("track", "unknown"))
            if tid in existing:
                return existing[tid]
            st = time.monotonic()
            total_gen_tokens = 0
            turns_trace: list[dict[str, Any]] = []
            error: str | None = None

            with VisualLoopEnv(
                row,
                artifact_dir=artifacts_root / tid,
                max_turns=max_turns,
                obs_role="tool",
            ) as env:
                while not env.done:
                    hydrated = hydrate_multimodal_messages(env.messages, repo_root=_REPO_ROOT, training=False)
                    prompt_mi = renderer.build_generation_prompt(hydrated, effort=effort)
                    prompt_len = int(prompt_mi.length)
                    avail = max_ctx - prompt_len - 16
                    if avail < 256:
                        error = f"context_exhausted:{prompt_len}"
                        break
                    step_max_toks = min(max_tokens, avail)
                    try:
                        out = sampler.sample(
                            prompt=prompt_mi,
                            num_samples=1,
                            sampling_params=types.SamplingParams(
                                max_tokens=step_max_toks,
                                temperature=temperature,
                                stop=stop_seqs,
                            ),
                        ).result()
                        seq = out.sequences[0]
                        toks = list(seq.tokens)
                        total_gen_tokens += len(toks)
                        parsed_msg, _ok = renderer.parse_response(toks)
                        thinking, visible = _extract_response_parts(parsed_msg)
                    except Exception as exc:
                        error = f"sample_error:{type(exc).__name__}:{exc}"
                        break

                    step_res = env.step(visible, thinking=thinking)
                    score_here = float(
                        step_res.metrics.get("score", step_res.tool_result.get("score", step_res.reward))
                    )
                    turns_trace.append(
                        {
                            "turn": step_res.turn,
                            "is_tool_call": step_res.is_tool_call,
                            "tool_name": step_res.tool_name,
                            "passed": bool(step_res.passed),
                            "score": round(score_here, 4),
                            "gen_tokens": len(toks),
                            "error": step_res.tool_result.get("error") or step_res.metrics.get("error"),
                        }
                    )

                # Extract turn-1 and final outcomes cleanly
                turn1_score = turns_trace[0]["score"] if turns_trace else 0.0
                turn1_passed = bool(turns_trace[0]["passed"]) if turns_trace else False
                final_passed = bool(turns_trace[-1]["passed"]) if turns_trace else False
                final_score = float(turns_trace[-1]["score"]) if turns_trace else 0.0
                best_score = max((t["score"] for t in turns_trace), default=0.0)
                any_passed = any(t["passed"] for t in turns_trace)
                tool_calls = sum(1 for t in turns_trace if t["is_tool_call"])

                return {
                    "id": tid,
                    "track": track,
                    "expected_tool": env.expected_tool,
                    "turns": len(turns_trace),
                    "tool_calls": tool_calls,
                    "turn1_passed": turn1_passed,
                    "turn1_score": round(turn1_score, 4),
                    "final_passed": final_passed,
                    "final_score": round(final_score, 4),
                    "best_score": round(best_score, 4),
                    "any_passed": any_passed,
                    "lift": round(final_score - turn1_score, 4),
                    "total_gen_tokens": total_gen_tokens,
                    "error": error,
                    "trace": turns_trace,
                    "elapsed_s": round(time.monotonic() - st, 2),
                }

        results: list[dict[str, Any]] = []
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            futs = [ex.submit(_run_episode, r) for r in rows]
            for fut in as_completed(futs):
                rec = fut.result()
                results.append(rec)
                done += 1
                with results_file.open("a", encoding="utf-8") as fh:
                    if rec["id"] not in existing:
                        fh.write(json.dumps(rec) + "\n")
                print(
                    f"[eval-vloop] {done:2d}/{len(rows)} {rec['track']} {rec['id']} "
                    f"turns={rec['turns']} tools={rec['tool_calls']} "
                    f"t1={rec['turn1_score']:.3f}({int(rec['turn1_passed'])}) -> "
                    f"fin={rec['final_score']:.3f}({int(rec['final_passed'])}) "
                    f"lift={rec['lift']:+.3f} ({rec['elapsed_s']}s)",
                    flush=True,
                )

        # Deduplicate & order cleanly
        by_id = {r["id"]: r for r in results}
        ordered = [by_id[str(r["id"])] for r in rows if str(r["id"]) in by_id]
        with results_file.open("w", encoding="utf-8") as fh:
            for r in ordered:
                fh.write(json.dumps(r) + "\n")

        def _agg(rs: list[dict[str, Any]]) -> dict[str, Any]:
            n = max(1, len(rs))
            return {
                "count": len(rs),
                "turn1_passed": sum(1 for r in rs if r["turn1_passed"]),
                "turn1_pass_rate": round(sum(1 for r in rs if r["turn1_passed"]) / n, 4),
                "turn1_mean_score": round(float(np.mean([r["turn1_score"] for r in rs])), 4),
                "final_passed": sum(1 for r in rs if r["final_passed"]),
                "final_pass_rate": round(sum(1 for r in rs if r["final_passed"]) / n, 4),
                "final_mean_score": round(float(np.mean([r["final_score"] for r in rs])), 4),
                "any_passed": sum(1 for r in rs if r["any_passed"]),
                "any_pass_rate": round(sum(1 for r in rs if r["any_passed"]) / n, 4),
                "best_mean_score": round(float(np.mean([r["best_score"] for r in rs])), 4),
                "mean_lift": round(float(np.mean([r["lift"] for r in rs])), 4),
                "tool_use_rate": round(sum(1 for r in rs if r["tool_calls"] > 0) / n, 4),
                "mean_turns": round(float(np.mean([r["turns"] for r in rs])), 2),
                "mean_tokens": round(float(np.mean([r["total_gen_tokens"] for r in rs])), 1),
            }

        by_track_rows: dict[str, list[dict[str, Any]]] = {}
        for r in ordered:
            by_track_rows.setdefault(r["track"], []).append(r)

        summary = {
            "label": label,
            "model": model,
            "checkpoint": checkpoint,
            "eval_path": str(eval_path),
            "effort": effort,
            "max_turns": max_turns,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "overall": _agg(ordered),
            "by_track": {k: _agg(v) for k, v in sorted(by_track_rows.items())},
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[eval-vloop] DONE {label}: t1={summary['overall']['turn1_pass_rate']*100:.1f}% -> "
            f"final={summary['overall']['final_pass_rate']*100:.1f}% "
            f"(any={summary['overall']['any_pass_rate']*100:.1f}%, "
            f"score {summary['overall']['turn1_mean_score']:.3f} -> {summary['overall']['final_mean_score']:.3f}, "
            f"tool_use={summary['overall']['tool_use_rate']*100:.1f}%)",
            flush=True,
        )
        return summary
    finally:
        try:
            sc.close("success", f"eval-vloop-{label}").result()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--eval", type=Path, default=Path("runs/wave25-visual-loop/eval.jsonl"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--label", default="visual-loop")
    ap.add_argument("--effort", type=float, default=0.5)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    evaluate_visual_loop(
        model=args.model,
        eval_path=args.eval,
        output_dir=args.output_dir,
        checkpoint=args.checkpoint,
        label=args.label,
        effort=args.effort,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        max_ctx=args.max_ctx,
        temperature=args.temperature,
        concurrency=args.concurrency,
        limit=args.limit,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
