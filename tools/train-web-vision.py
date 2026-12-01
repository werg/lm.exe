#!/usr/bin/env python3
"""Standalone Multimodal Vision + HTML/SVG + Un-Minification SFT Trainer & `WebVisionBench v1` Evaluator.

Hydrates `{"type": "image_path", "path": "..."}` message parts into live `PIL.Image` chunks
for `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`TmlV0Renderer`), builds multimodal
`tinker.types.Datum` objects using `model_input.length` (supporting `ImageChunk`s seamlessly),
and grades predictions against all 13 deterministic Wave 23 verifiers (headless Chrome SSIM,
SVG foreground IoU, Chromium DOM event tests, Node.js `terser`/Acorn un-minification oracles,
XSS sanitization, WCAG design tokens, and image manipulation metrics).

Modes:
  --verify-dry-run : Verify 100% of train/eval rows render cleanly via `TmlV0Renderer` (no API calls).
  --eval-only      : Evaluate base model or a Tinker sampler checkpoint on `WebVisionBench v1`.
  --train-sft      : Train a LoRA adapter on `runs/wave23-web-vision/train.jsonl` + eval on `WebVisionBench v1`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.multimodal_stage17 import (  # noqa: E402
    dispatch_unified_verifier,
    extract_tml_thinking_and_text,
)


def verify_any_multimodal_prediction(row: dict[str, Any], pred_text: str) -> dict[str, Any]:
    return dispatch_unified_verifier(row, pred_text)


DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_TRAIN = _REPO_ROOT / "runs" / "wave23-web-vision" / "train.jsonl"
DEFAULT_EVAL = _REPO_ROOT / "runs" / "web-vision-bench-v1" / "benchmark.jsonl"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def hydrate_messages(
    messages: list[dict[str, Any]],
    *,
    repo_root: Path = _REPO_ROOT,
    training: bool = False,
) -> list[dict[str, Any]]:
    """Convert serialized `image_path` parts into live PIL RGB `image` parts for `TmlV0Renderer`."""
    hydrated: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        content = msg.get("content")
        if isinstance(content, list):
            new_parts: list[dict[str, Any]] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_path":
                    img_path = Path(part["path"])
                    if not img_path.is_absolute():
                        img_path = repo_root / img_path
                    with Image.open(img_path) as im:
                        rgb = im.convert("RGB")
                    new_parts.append({"type": "image", "image": rgb})
                else:
                    new_parts.append(part)
            new_content: Any = new_parts
        else:
            new_content = content
        item: dict[str, Any] = {"role": role, "content": new_content}
        if training:
            item["trainable"] = role == "assistant"
        hydrated.append(item)
    return hydrated


def _load_renderer(model: str):
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(model)
    rname = model_info.get_recommended_renderer_name(model)
    renderer = get_renderer(rname, tokenizer)
    return renderer, tokenizer, TrainOnWhat.CUSTOMIZED


def _build_sft_datum(renderer: Any, train_on_what: Any, row: dict[str, Any], *, effort: float, max_ctx: int):
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    msgs = hydrate_messages(row["messages"], training=True)
    rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=effort)
    if not rendered:
        raise ValueError(f"No supervised examples rendered for {row.get('id')}")
    datums = []
    max_len = 0
    for mi, weights in rendered:
        n_tok = int(mi.length)
        max_len = max(max_len, n_tok)
        if n_tok > max_ctx:
            raise ValueError(f"Row {row.get('id')} length {n_tok} exceeds max_ctx {max_ctx}")
        datums.append(datum_from_model_input_weights(mi, weights, max_length=None))
    return datums, max_len


def run_verify_dry_run(train_path: Path, eval_path: Path, *, model: str, effort: float, max_ctx: int) -> dict[str, Any]:
    renderer, _tok, train_on_what = _load_renderer(model)
    summary: dict[str, Any] = {"model": model, "splits": {}}
    for label, path in (("train", train_path), ("eval", eval_path)):
        rows = load_jsonl(path)
        max_len = 0
        lengths: list[int] = []
        multimodal = 0
        failed: list[dict[str, str]] = []
        for r in rows:
            try:
                if r.get("image_paths"):
                    multimodal += 1
                _datums, ln = _build_sft_datum(renderer, train_on_what, r, effort=effort, max_ctx=max_ctx)
                lengths.append(ln)
                max_len = max(max_len, ln)
            except Exception as exc:
                failed.append({"id": str(r.get("id")), "error": f"{type(exc).__name__}: {exc}"})
        summary["splits"][label] = {
            "total": len(rows),
            "ok": len(lengths),
            "failed": len(failed),
            "multimodal": multimodal,
            "max_tokens": max_len,
            "mean_tokens": round(sum(lengths) / max(1, len(lengths)), 1),
            "sample_failures": failed[:5],
        }
    return summary


def evaluate_web_vision_bench(
    *,
    eval_path: Path,
    output_dir: Path,
    model: str,
    checkpoint: str | None = None,
    label: str = "eval",
    concurrency: int = 8,
    max_tokens: int = 10240,
    effort: float = 0.5,
    temperature: float = 0.2,
    limit: int | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    import tinker
    from tinker import types

    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / "results.jsonl"
    config_file = output_dir / "run_config.json"
    rows = load_jsonl(eval_path)
    if limit is not None:
        rows = rows[:limit]

    import hashlib as _hashlib

    eval_sha = _hashlib.sha256(eval_path.read_bytes()).hexdigest()
    run_protocol = {
        "model": model,
        "checkpoint": checkpoint,
        "eval_sha256": eval_sha,
        "effort": float(effort),
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }

    done_by_id: dict[str, dict[str, Any]] = {}
    if resume and results_file.is_file():
        if config_file.is_file():
            saved_cfg = json.loads(config_file.read_text(encoding="utf-8"))
            for key, expected_val in run_protocol.items():
                if saved_cfg.get(key) != expected_val:
                    raise ValueError(
                        f"Cannot --resume in {output_dir}: saved {key}={saved_cfg.get(key)!r} != {expected_val!r}"
                    )
        else:
            raise ValueError(
                f"Cannot --resume in {output_dir}: missing run_config.json protocol metadata; run fresh without --resume."
            )
        for rec in load_jsonl(results_file):
            done_by_id[str(rec["id"])] = rec
    elif results_file.is_file() and not resume:
        results_file.unlink()
    config_file.write_text(json.dumps({**run_protocol, "label": label, "eval_path": str(eval_path)}, indent=2), encoding="utf-8")

    pending = [r for r in rows if str(r["id"]) not in done_by_id]
    renderer, _tok, _tow = _load_renderer(model)

    sc = tinker.ServiceClient()
    try:
        kwargs = {"model_path": checkpoint} if checkpoint else {"base_model": model}
        sampler = sc.create_sampling_client(**kwargs).result()
        stop_seqs = renderer.get_stop_sequences()

        def _eval_one(row: dict[str, Any]) -> dict[str, Any]:
            t0 = time.monotonic()
            prompt_msgs = hydrate_messages(row["messages"][:-1], training=False)
            prompt_mi = renderer.build_generation_prompt(prompt_msgs, effort=effort)
            # Multi-file stateful web apps emit 4 full files (~6.5-8k tokens) + thinking; ensure >=16384 ceiling.
            v_kind = str((row.get("verifier") or {}).get("kind") or "")
            eff_max_tokens = max(max_tokens, 16384) if v_kind == "multifile_web_stateful" else max_tokens
            sres = sampler.sample(
                prompt=prompt_mi,
                num_samples=1,
                sampling_params=types.SamplingParams(
                    max_tokens=eff_max_tokens,
                    temperature=temperature,
                    stop=stop_seqs,
                ),
            ).result()
            seq = sres.sequences[0]
            toks = list(seq.tokens)
            parsed_msg, _term = renderer.parse_response(toks)
            _thinking, pred_text = extract_tml_thinking_and_text(parsed_msg)

            ver = verify_any_multimodal_prediction(row, pred_text)
            details = ver.get("details") if isinstance(ver.get("details"), dict) else {
                k: val for k, val in ver.items() if k not in ("passed", "score")
            }
            return {
                "id": row["id"],
                "track": row.get("track", "unknown"),
                "oss_repo": row.get("oss_repo", ""),
                "passed": bool(ver.get("passed")),
                "score": float(ver.get("score", 0.0)),
                "details": details,
                "generated_tokens": len(toks),
                "prompt_tokens": int(prompt_mi.length),
                "latency_s": round(time.monotonic() - t0, 2),
                "prediction_preview": pred_text[:400],
            }

        if pending:
            with results_file.open("a", encoding="utf-8") as out_fh:
                with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                    futs = {pool.submit(_eval_one, r): r for r in pending}
                    for fut in as_completed(futs):
                        r = futs[fut]
                        try:
                            rec = fut.result()
                        except Exception as exc:
                            rec = {
                                "id": r["id"],
                                "track": r.get("track", "unknown"),
                                "oss_repo": r.get("oss_repo", ""),
                                "passed": False,
                                "score": 0.0,
                                "details": {"error": f"{type(exc).__name__}: {exc}"},
                                "generated_tokens": 0,
                                "prompt_tokens": 0,
                                "latency_s": 0.0,
                            }
                        done_by_id[str(rec["id"])] = rec
                        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_fh.flush()
                        n_done = len(done_by_id)
                        acc_now = sum(1 for x in done_by_id.values() if x["passed"]) / max(1, n_done)
                        print(
                            f"[{n_done}/{len(rows)}] {rec['track']}/{rec['id']}: "
                            f"ok={rec['passed']} score={rec['score']:.3f} tok={rec['generated_tokens']} "
                            f"t={rec['latency_s']}s (acc={acc_now*100:.1f}%)",
                            flush=True,
                        )
    finally:
        try:
            sc.close("success", "web-vision-eval").result()
        except Exception:
            pass

    all_recs = [done_by_id[str(r["id"])] for r in rows if str(r["id"]) in done_by_id]
    by_track: dict[str, list[dict[str, Any]]] = {}
    for rec in all_recs:
        by_track.setdefault(str(rec["track"]), []).append(rec)

    track_stats = {
        tr: {
            "count": len(rs),
            "passed": sum(1 for x in rs if x["passed"]),
            "pass_rate": round(sum(1 for x in rs if x["passed"]) / max(1, len(rs)), 4),
            "mean_score": round(sum(x["score"] for x in rs) / max(1, len(rs)), 4),
            "mean_tokens": round(sum(x["generated_tokens"] for x in rs) / max(1, len(rs)), 1),
        }
        for tr, rs in sorted(by_track.items())
    }
    overall = {
        "label": label,
        "model": model,
        "checkpoint": checkpoint,
        "total": len(all_recs),
        "passed": sum(1 for x in all_recs if x["passed"]),
        "pass_rate": round(sum(1 for x in all_recs if x["passed"]) / max(1, len(all_recs)), 4),
        "mean_score": round(sum(x["score"] for x in all_recs) / max(1, len(all_recs)), 4),
        "mean_tokens": round(sum(x["generated_tokens"] for x in all_recs) / max(1, len(all_recs)), 1),
        "by_track": track_stats,
    }
    (output_dir / "summary.json").write_text(json.dumps(overall, indent=2), encoding="utf-8")

    md = [
        f"# WebVisionBench v1 Scoreboard — {label}",
        "",
        f"- **Model**: `{model}` | **Checkpoint**: `{checkpoint or 'base'}`",
        f"- **Overall**: **{overall['passed']}/{overall['total']} ({overall['pass_rate']*100:.1f}%)** | **Mean Score**: `{overall['mean_score']:.3f}` | **Mean Tok**: `{overall['mean_tokens']}`",
        "",
        "| Track | Passed | Pass Rate | Mean Score | Mean Tok |",
        "|---|---:|---:|---:|---:|",
    ]
    for tr, st in track_stats.items():
        md.append(f"| `{tr}` | {st['passed']}/{st['count']} | {st['pass_rate']*100:.1f}% | {st['mean_score']:.3f} | {st['mean_tokens']} |")
    (output_dir / "scoreboard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return overall


def train_multimodal_sft(
    *,
    train_path: Path,
    eval_path: Path,
    output_dir: Path,
    model: str,
    initial_checkpoint: str | None,
    epochs: int,
    batch_size: int,
    lr: float,
    effort: float,
    max_ctx: int,
) -> dict[str, Any]:
    import random
    import tinker
    from tinker import types

    output_dir.mkdir(parents=True, exist_ok=True)
    renderer, _tok, train_on_what = _load_renderer(model)
    train_rows = load_jsonl(train_path)
    rng = random.Random(42)

    sc = tinker.ServiceClient()
    try:
        if initial_checkpoint:
            tc = sc.create_training_client_from_state_with_optimizer(path=initial_checkpoint, base_model=model).result()
        else:
            tc = sc.create_lora_training_client(base_model=model, rank=32, seed=42).result()

        total_batches = epochs * math.ceil(len(train_rows) / max(1, batch_size))
        step = 0
        for ep in range(1, epochs + 1):
            order = list(train_rows)
            rng.shuffle(order)
            for i in range(0, len(order), batch_size):
                step += 1
                batch_rows = order[i : i + batch_size]
                datums = []
                for r in batch_rows:
                    try:
                        ds, _ = _build_sft_datum(renderer, train_on_what, r, effort=effort, max_ctx=max_ctx)
                        datums.extend(ds)
                    except Exception as exc:
                        print(f"[warn] skipping {r.get('id')}: {exc}", flush=True)
                if not datums:
                    continue
                prog = (step - 1) / max(1, total_batches - 1)
                cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
                fb = tc.forward_backward(datums, "cross_entropy").result()
                tc.optim_step(types.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95)).result()
                print(
                    f"[web-vision-sft] ep {ep}/{epochs} step {step}/{total_batches} "
                    f"lr={cur_lr:.2e} datums={len(datums)} loss={fb.metrics.get('loss:sum', 'n/a')}",
                    flush=True,
                )

        saved = tc.save_state(name="web-vision-sft-final").result()
        sampler_saved = tc.save_weights_for_sampler(name="web-vision-sft-final").result()
        meta = {
            "model": model,
            "initial_checkpoint": initial_checkpoint,
            "training_checkpoint": saved.path,
            "sampler_checkpoint": sampler_saved.path,
            "epochs": epochs,
            "total_steps": step,
        }
        (output_dir / "sft_checkpoint.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    finally:
        try:
            sc.close("success", "web-vision-sft").result()
        except Exception:
            pass

    eval_res = evaluate_web_vision_bench(
        eval_path=eval_path,
        output_dir=output_dir / "eval-final",
        model=model,
        checkpoint=meta["sampler_checkpoint"],
        label="web-vision-sft-final",
        effort=effort,
    )
    return {**meta, "eval": eval_res}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    ap.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "runs" / "web-vision-sft")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--label", default="eval")
    ap.add_argument("--effort", type=float, default=0.5)
    ap.add_argument("--max-tokens", type=int, default=10240)
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verify-dry-run", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--train-sft", action="store_true")
    args = ap.parse_args(argv)

    if args.verify_dry_run:
        res = run_verify_dry_run(args.train, args.eval, model=args.model, effort=args.effort, max_ctx=args.max_ctx)
        print(json.dumps(res, indent=2))
        return 0 if all(v["failed"] == 0 for v in res["splits"].values()) else 1

    if args.eval_only:
        res = evaluate_web_vision_bench(
            eval_path=args.eval,
            output_dir=args.output_dir,
            model=args.model,
            checkpoint=args.checkpoint,
            label=args.label,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            effort=args.effort,
            limit=args.limit,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.train_sft:
        res = train_multimodal_sft(
            train_path=args.train,
            eval_path=args.eval,
            output_dir=args.output_dir,
            model=args.model,
            initial_checkpoint=args.checkpoint,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            effort=args.effort,
            max_ctx=args.max_ctx,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
