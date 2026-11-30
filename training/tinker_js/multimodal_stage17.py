"""Stage 17 Unified Multimodal + Differentiable Numerical Trainer & Verifier Router.

Unifies ALL `lm.exe` capabilities onto a SINGLE shared `thinkingmachines/Inkling-2-Mini:peft:65536:free`
LoRA adapter (`train_attn=True, train_mlp=True, train_unembed=True`, continuing directly from
Stage 16B RL without a cold start):
  1. 20-language real-OSS execution & formal-contract `spec_to_exec` (Waves 1-22C)
  2. Multimodal Vision, HTML/SVG, Un-minification, Multi-file Stateful Web (Waves 23/23B/23C)
  3. 3D Modeling, Editing, Native `trimesh`/`manifold3d`, & Multi-Turn Visual-Feedback Loops (Waves 24/24B/25)
  4. Differentiable Continuous Numerical Output (`tinker_num` Tracks 0 & A-F + autonomous `<|num_readout|>`
     protocol), interleaved via `forward_backward_custom` using zero-collision unused/non-ASCII tail
     vocabulary token IDs (`select_safe_candidate_pool`)!

Designed to be completely self-contained and safe to test while Stage 16B RL is running;
can be invoked directly as `training/tinker_js/multimodal_stage17.py` or imported by `runner.py`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_num.autonomous_protocol import (  # noqa: E402
    build_autonomous_sft_messages,
    format_num_readout_trigger,
)
from tinker_num.log_odds_head import (  # noqa: E402
    LogOddsReadoutSpec,
    build_multislot_datum,
    build_prompt_with_readout_slots,
    extract_multislot_log_odds,
    select_safe_candidate_pool,
)
from tinker_num.train_prototype import (  # noqa: E402
    _build_datasets as build_num_datasets,
    _compute_any_loss as compute_num_loss,
    _task_track_name as num_task_track_name,
    compute_any_rl_reward as compute_num_rl_reward,
)


# ---------------------------------------------------------------------------
# 1. Native Multimodal Message Hydration & `mi.length` Datum Builder
# ---------------------------------------------------------------------------

def hydrate_multimodal_messages(
    messages: list[dict[str, Any]],
    *,
    repo_root: Path = _REPO_ROOT,
    training: bool = False,
) -> list[dict[str, Any]]:
    """Hydrate `image_path` parts into live RGB `PIL.Image` parts for `TmlV0Renderer`.

    Supports single-turn AND multi-turn conversations (e.g. Wave 25 visual-feedback tool loops)
    as well as structured `[{"type": "thinking", ...}, {"type": "text", ...}]` assistant content.
    """
    hydrated: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg["role"])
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
            # Train on all assistant turns (supports multi-turn visual refinement loops!)
            item["trainable"] = role == "assistant"
        hydrated.append(item)
    return hydrated


def build_multimodal_sft_datums(
    renderer: Any,
    train_on_what: Any,
    row: dict[str, Any],
    *,
    effort: float = 0.5,
    max_ctx: int = 65536,
    repo_root: Path = _REPO_ROOT,
) -> tuple[list[Any], int]:
    """Render any text or multimodal JSONL row into Tinker `Datum` objects using `mi.length`."""
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    msgs = hydrate_multimodal_messages(row["messages"], repo_root=repo_root, training=True)
    rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=effort)
    if not rendered:
        raise ValueError(f"No supervised examples rendered for row {row.get('id')}")
    datums: list[Any] = []
    max_len = 0
    for mi, weights in rendered:
        n_tok = int(mi.length)  # safe for ImageChunk + EncodedTextChunk (never calls to_ints()!)
        max_len = max(max_len, n_tok)
        if n_tok > max_ctx:
            raise ValueError(f"Row {row.get('id')} length {n_tok} exceeds max_ctx {max_ctx}")
        datums.append(datum_from_model_input_weights(mi, weights, max_length=None))
    return datums, max_len


# ---------------------------------------------------------------------------
# 2. Unified Multi-Domain Verifier Router (Waves 22C / 23 / 23B / 23C / 24 / 24B / 25)
# ---------------------------------------------------------------------------

_VERIFIER_ROUTES: dict[str, tuple[str, str]] = {
    # Wave 23B
    "html_messy_debug": ("wave23b_verifiers", "verify_prediction_23b"),
    "html_rich_render_and_dom": ("wave23b_verifiers", "verify_prediction_23b"),
    "js_unminify_effectful_oracle": ("wave23b_verifiers", "verify_prediction_23b"),
    "svg_color_render_match": ("wave23b_verifiers", "verify_prediction_23b"),
    # Wave 23C multi-file stateful web
    "multifile_web_app": ("wave23c_multifile_web", "verify_multifile_web_prediction"),
    "multifile_web_build": ("wave23c_multifile_web", "verify_multifile_web_prediction"),
    "multifile_web_bugfix": ("wave23c_multifile_web", "verify_multifile_web_prediction"),
    # Wave 24 3D
    "cad_csg_multiview": ("wave24_3d_lib", "verify_3d_prediction"),
    "cad_edit_multiview": ("wave24_3d_lib", "verify_3d_prediction"),
    "mesh_pose_rerender": ("wave24_3d_lib", "verify_3d_prediction"),
    "mesh_script_invariants": ("wave24_3d_lib", "verify_3d_prediction"),
    "sdf_program_multiview": ("wave24_3d_lib", "verify_3d_prediction"),
    "svg_extrude_3d_multiview": ("wave24_3d_lib", "verify_3d_prediction"),
    # Wave 24B native trimesh/manifold3d/shapely
    "native_trimesh_boolean_csg": ("wave24b_native_3d", "verify_native_3d_prediction"),
    "native_mesh_repair_export": ("wave24b_native_3d", "verify_native_3d_prediction"),
    "native_svg_shapely_extrude": ("wave24b_native_3d", "verify_native_3d_prediction"),
    # Wave 22C native formal proof/contract repair
    "lean4_proof_repair": ("wave22c_formal_native", "verify_formal_repair_prediction"),
    "dafny_verify_repair": ("wave22c_formal_native", "verify_formal_repair_prediction"),
}


def dispatch_unified_verifier(row: dict[str, Any], pred_text: str) -> dict[str, Any]:
    """Deterministically verify any Wave 22C / 23 / 23B / 23C / 24 / 24B / 25 row."""
    verifier = row.get("verifier") or {}
    kind = str(verifier.get("kind") or "")
    # Wave 25 visual-loop trajectories wrap an inner target verifier under `final_verifier` or `verifier`
    if kind.startswith("visual_loop_") and isinstance(verifier.get("inner_verifier"), dict):
        inner_row = {**row, "verifier": verifier["inner_verifier"]}
        return dispatch_unified_verifier(inner_row, pred_text)
    if kind in _VERIFIER_ROUTES:
        mod_name, fn_name = _VERIFIER_ROUTES[kind]
        mod = importlib.import_module(mod_name)
        return getattr(mod, fn_name)(row, pred_text)
    mod = importlib.import_module("wave23_web_vision_lib")
    return mod.verify_prediction(row, pred_text)


# ---------------------------------------------------------------------------
# 3. Safe Tail-Vocab Numerical Datum Preparation + Autonomous Trigger Mixing
# ---------------------------------------------------------------------------

def bind_safe_candidate_pool(spec: LogOddsReadoutSpec, candidate_pool: tuple[int, ...]) -> LogOddsReadoutSpec:
    """Bind a tokenizer-verified zero-collision tail candidate pool onto a `LogOddsReadoutSpec`."""
    return LogOddsReadoutSpec(
        num_slots=spec.num_slots,
        floats_per_slot=spec.floats_per_slot,
        base_token_id=spec.base_token_id,
        output_dim=spec.output_dim,
        candidate_pool=candidate_pool,
    )


def prepare_num_task_datum(
    renderer: Any,
    task: Any,
    candidate_pool: tuple[int, ...],
    *,
    effort: float = 0.0,
    include_autonomous_trigger_prefix: bool = True,
) -> tuple[Any, list[int], LogOddsReadoutSpec, Any]:
    """Prepare a multimodal/text `tinker_num` task datum with safe zero-collision tail token IDs."""
    from tinker import types

    safe_spec = bind_safe_candidate_pool(task.readout_spec, candidate_pool)
    img = getattr(task, "input_image", None)
    imgs = [img] if img is not None else None
    kind_name = num_task_track_name(task).replace("/", "_")

    if include_autonomous_trigger_prefix:
        # Train continuous readout immediately following the autonomous `<|num_readout ...|>` tag!
        trig = format_num_readout_trigger(kind_name, safe_spec.effective_dim, safe_spec.num_slots)
        prompt_with_hint = (
            f"{task.prompt}\n"
            f"Emit `{trig}` followed by the continuous readout slots."
        )
        base_mi, base_pos = build_prompt_with_readout_slots(
            renderer, prompt_with_hint, safe_spec, images=imgs, effort=effort
        )
        # Insert trigger text tokens immediately BEFORE the M `<|unused_*|>` marker tokens
        trig_toks = renderer.tokenizer.encode(trig, add_special_tokens=False)
        chunks = list(base_mi.chunks)
        marker_chunk = chunks.pop()
        chunks.append(types.EncodedTextChunk(tokens=list(trig_toks) + list(marker_chunk.tokens)))
        mi = types.ModelInput(chunks=chunks)
        shift = len(trig_toks)
        pos = [p + shift for p in base_pos]
    else:
        mi, pos = build_prompt_with_readout_slots(renderer, task.prompt, safe_spec, images=imgs, effort=effort)

    datum = build_multislot_datum(mi, pos, safe_spec)
    return mi, pos, safe_spec, datum


# ---------------------------------------------------------------------------
# 4. Unified Stage 17 Interleaved SFT + Differentiable Numerical Runner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Stage17MixConfig:
    model: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    initial_checkpoint: str | None = None
    output_dir: str = "runs/inkling-v15-stage17-unified"
    max_ctx: int = 65536
    effort: float = 0.5
    total_steps: int = 120
    sft_batch_size: int = 12
    num_batch_size: int = 8
    num_every_n_steps: int = 2       # interleave differentiable numerical batch every N steps!
    calib_warmup_steps: int = 12     # start with Track 0 visual/q10 calibration warmstart!
    lr: float = 1.5e-5
    num_lr: float = 1.2e-4           # higher LR for fresh rare-vocab unembed readout rows
    num_tracks: tuple[str, ...] = ("0", "a", "b", "c", "d", "e", "f")
    sft_sources: tuple[dict[str, Any], ...] = ()


def load_weighted_sft_pool(
    sources: list[dict[str, Any]],
    *,
    repo_root: Path = _REPO_ROOT,
) -> list[dict[str, Any]]:
    """Load and deterministically interleave existing JSONL sources with per-source weights."""
    rows: list[dict[str, Any]] = []
    for src in sources:
        p = Path(src["path"])
        if not p.is_absolute():
            p = repo_root / p
        if not p.is_file():
            continue
        weight = max(1, int(src.get("repeat", 1)))
        with p.open("r", encoding="utf-8") as fh:
            loaded = [json.loads(ln) for ln in fh if ln.strip()]
        for _ in range(weight):
            for r in loaded:
                rows.append({**r, "_source_name": src.get("name", p.stem)})
    return rows


def run_stage17_unified_sft(cfg: Stage17MixConfig, *, dry_run: bool = False) -> dict[str, Any]:
    """Run Stage 17 Unified Interleaved SFT (Text + Multimodal + Visual-Loop + `tinker_num`)."""
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(cfg.model)
    rname = model_info.get_recommended_renderer_name(cfg.model)
    renderer = get_renderer(rname, tokenizer)
    candidate_pool = select_safe_candidate_pool(tokenizer, num_slots=24, floats_per_slot=16)

    sft_pool = load_weighted_sft_pool(list(cfg.sft_sources))
    num_train, num_eval = build_num_datasets(
        set(cfg.num_tracks),
        num_train=36,
        num_eval=12,
        allow_fallback_images=dry_run,
    )
    calib_tasks = [t for t in num_train if num_task_track_name(t).startswith("track_0/")]

    if dry_run:
        # Verify multimodal datum construction + safe tail-vocab numerical datum construction locally!
        sft_checked = 0
        max_sft_len = 0
        for row in sft_pool[:16]:
            if "messages" in row:
                datums, ln = build_multimodal_sft_datums(
                    renderer, TrainOnWhat.CUSTOMIZED, row, effort=cfg.effort, max_ctx=cfg.max_ctx
                )
                assert datums
                max_sft_len = max(max_sft_len, ln)
                sft_checked += 1
        num_checked = 0
        for task in num_train[:12]:
            mi, pos, safe_spec, datum = prepare_num_task_datum(renderer, task, candidate_pool)
            assert int(mi.length) <= cfg.max_ctx
            assert len(pos) == safe_spec.num_slots
            assert datum is not None
            num_checked += 1
        return {
            "mode": "dry_run",
            "sft_pool_size": len(sft_pool),
            "sft_checked": sft_checked,
            "max_sft_len": max_sft_len,
            "num_train_size": len(num_train),
            "num_eval_size": len(num_eval),
            "num_checked": num_checked,
            "calib_tasks": len(calib_tasks),
            "candidate_pool_size": len(candidate_pool),
            "candidate_pool_min_id": min(candidate_pool),
            "candidate_pool_max_id": max(candidate_pool),
        }

    # Live Tinker unified training loop
    import tinker
    from tinker import types

    out_dir = Path(cfg.output_dir)
    if not out_dir.is_absolute():
        out_dir = _REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    sc = tinker.ServiceClient()
    try:
        if cfg.initial_checkpoint:
            tc = sc.create_training_client_from_state(cfg.initial_checkpoint).result()
        else:
            tc = sc.create_lora_training_client(
                base_model=cfg.model,
                rank=32,
                seed=42,
                train_mlp=True,
                train_attn=True,
                train_unembed=True,
            ).result()

        rng = np.random.default_rng(17)
        prepared_num = [
            (t, *prepare_num_task_datum(renderer, t, candidate_pool))
            for t in num_train
        ]
        prepared_calib = [
            item for item in prepared_num if num_task_track_name(item[0]).startswith("track_0/")
        ] or prepared_num

        history: list[dict[str, Any]] = []
        sft_cursor = 0
        sft_order = list(rng.permutation(len(sft_pool))) if sft_pool else []

        for step in range(1, cfg.total_steps + 1):
            step_rec: dict[str, Any] = {"step": step}
            prog = (step - 1) / max(1, cfg.total_steps - 1)
            cos_mult = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))

            # 1) Differentiable numerical batch (calibration warmstart first, then interleaved!)
            do_num = (step <= cfg.calib_warmup_steps) or (step % max(1, cfg.num_every_n_steps) == 0)
            if do_num and prepared_num:
                pool_src = prepared_calib if step <= cfg.calib_warmup_steps else prepared_num
                idxs = rng.choice(len(pool_src), size=min(cfg.num_batch_size, len(pool_src)), replace=False)
                batch_items = [pool_src[int(i)] for i in idxs]
                datums = [item[4] for item in batch_items]
                num_losses: list[float] = []

                def _num_loss_fn(_data: list[Any], logprobs_list: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
                    losses = []
                    for (task, _mi, pos, safe_spec, _d), lp in zip(batch_items, logprobs_list):
                        z = extract_multislot_log_odds(lp, pos, safe_spec)
                        lv, _m = compute_num_loss(z, task)
                        losses.append(lv)
                        num_losses.append(float(lv.detach().item()))
                    tot = torch.stack(losses).mean()
                    return tot, {"num_loss": float(tot.detach().item())}

                tc.forward_backward_custom(datums, _num_loss_fn).result()
                tc.optim_step(types.AdamParams(learning_rate=cfg.num_lr * cos_mult, grad_clip_norm=1.0)).result()
                step_rec["num_loss"] = round(float(np.mean(num_losses)), 5)

            # 2) Unified multimodal + text SFT batch (after initial calibration warmup)
            if step > cfg.calib_warmup_steps and sft_pool:
                batch_datums: list[Any] = []
                for _ in range(cfg.sft_batch_size):
                    if sft_cursor >= len(sft_order):
                        sft_order = list(rng.permutation(len(sft_pool)))
                        sft_cursor = 0
                    row = sft_pool[int(sft_order[sft_cursor])]
                    sft_cursor += 1
                    try:
                        ds, _ln = build_multimodal_sft_datums(
                            renderer, TrainOnWhat.CUSTOMIZED, row, effort=cfg.effort, max_ctx=cfg.max_ctx
                        )
                        batch_datums.extend(ds)
                    except Exception:
                        continue
                if batch_datums:
                    fb = tc.forward_backward(batch_datums, loss_fn="cross_entropy").result()
                    tc.optim_step(types.AdamParams(learning_rate=cfg.lr * cos_mult, grad_clip_norm=1.0)).result()
                    step_rec["sft_loss"] = round(float(fb.metrics.get("loss:sum", 0.0)), 5)

            history.append(step_rec)
            if step % 10 == 0 or step == cfg.total_steps:
                print(f"[stage17] step {step}/{cfg.total_steps}: {step_rec}", flush=True)

        saved = tc.save_state(name=f"stage17-sft-{cfg.total_steps:06d}").result()
        sampler_saved = tc.save_weights_for_sampler(name=f"stage17-sft-{cfg.total_steps:06d}").result()
        summary = {
            "model": cfg.model,
            "initial_checkpoint": cfg.initial_checkpoint,
            "training_checkpoint": saved.path,
            "sampler_checkpoint": sampler_saved.path,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "history": history,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        try:
            sc.close("success", "stage17-unified").result()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    cfg = Stage17MixConfig(
        model=str(raw.get("model", Stage17MixConfig.model)),
        initial_checkpoint=raw.get("initial_checkpoint"),
        output_dir=str(raw.get("output_dir", Stage17MixConfig.output_dir)),
        max_ctx=int(raw.get("max_ctx", 65536)),
        effort=float(raw.get("effort", 0.5)),
        total_steps=int(raw.get("total_steps", 120)),
        sft_batch_size=int(raw.get("sft_batch_size", 12)),
        num_batch_size=int(raw.get("num_batch_size", 8)),
        num_every_n_steps=int(raw.get("num_every_n_steps", 2)),
        calib_warmup_steps=int(raw.get("calib_warmup_steps", 12)),
        lr=float(raw.get("lr", 1.5e-5)),
        num_lr=float(raw.get("num_lr", 1.2e-4)),
        num_tracks=tuple(raw.get("num_tracks", ("0", "a", "b", "c", "d", "e", "f"))),
        sft_sources=tuple(raw.get("sft_sources", ())),
    )
    res = run_stage17_unified_sft(cfg, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
