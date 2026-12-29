#!/usr/bin/env python3
"""Generate or update the Stage 24 ReST-EM + 6-Family Replay Shield RL config.

Produces `training/configs/inkling-v17-stage24-wave30-restem-6fam-rl.json` cleanly branched off
the Stage 23f Champion (`cae132d7`), using sequential `stage24` naming and enabling:
  1. Online Verified-Win Self-Distillation (ReST-EM / Filtered Best-of-N SFT Buffer)
  2. Family-Stratified Replay Shield (explicit `family` tags + per-family quotas + source cap)
  3. Adaptive Trust-Region KL Controller + Symmetric Advantage Clipping + Tight Grad Clipping

Can be re-run with `--wave30-dir <dir>` (or explicit `--wave30-*` flags) as soon as Wave 30
JSONLs finish building to wire them into the config and validate all paths & schema keys.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "training") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "training"))

from tinker_js.stage17b_unified_rl import (  # noqa: E402
    classify_training_family,
    validate_stage17b_config_keys,
)

STAGE23F_TRAIN_CKPT = "tinker://cae132d7-a0d0-569f-a037-3902932456fd:train:0/weights/stage17b-rl-final-000002"
STAGE23F_SAMPLER_CKPT = "tinker://cae132d7-a0d0-569f-a037-3902932456fd:train:0/sampler_weights/stage17b-rl-final-000002"
STAGE17_ANCHOR_SAMPLER = "tinker://ee80cf83-9083-59be-81c8-07ff4185ca6e:train:0/sampler_weights/stage17-final-000024"

DEFAULT_BASE_CONFIG = REPO_ROOT / "training/configs/inkling-v17-stage48-from23f-strong-fresh0-replay-rl.json"
DEFAULT_OUTPUT_CONFIG = REPO_ROOT / "training/configs/inkling-v17-stage24-wave30-restem-6fam-rl.json"


# Explicit family-tagged replay shield covering all 6 external promotion families + base retention.
# Notice `bugres_no_overheal` is explicitly isolated in its own family and capped by `replay_family_quotas`
# (`0.08` -> <= 2/24 slots), while `bugres_patch`, `polyglot`, `stage8a_num`, `lean4_1shot`, `psb`,
# and `specialize` each receive guaranteed balanced slots on EVERY single step.
STAGE24_FAMILY_TAGGED_REPLAY_SOURCES: list[dict[str, Any]] = [
    # 1) BugRes multi-turn exec_and_patch (exact-snippet patching + self-healing)
    {
        "name": "bug_resilience_heal_patch_top1",
        "path": "runs/stage16-regression-killer-polish/bug_resilience_heal_patch_top1.jsonl",
        "family": "bugres_patch",
        "repeat": 24,
    },
    # 2) BugRes no-overheal (explicitly capped at <= 8% via replay_family_quotas!)
    {
        "name": "wave25a_bugres_no_overheal_ll",
        "path": "runs/stage23-wave25-nooverheal-specialize/wave25a_bugres_no_overheal_ll.jsonl",
        "family": "bugres_no_overheal",
        "repeat": 12,
    },
    # 3) Polyglot & External450 core execution retention
    {
        "name": "tier12_top1",
        "path": "runs/stage12-ultra-concise-pools/strict_top1/tier12_top1.jsonl",
        "family": "polyglot",
        "repeat": 32,
    },
    {
        "name": "wave30b_34_31_top1",
        "path": "runs/stage12-ultra-concise-pools/strict_top1/wave30b_34_31_top1.jsonl",
        "family": "polyglot",
        "repeat": 32,
    },
    {
        "name": "wave31_frontier_top1",
        "path": "runs/stage16-regression-killer-polish/wave31_frontier_top1.jsonl",
        "family": "polyglot",
        "repeat": 16,
    },
    {
        "name": "wave24c_cbw_concise_ll",
        "path": "runs/stage22-wave24-specialize-bugres-cbw/wave24c_cbw_concise_ll.jsonl",
        "family": "polyglot",
        "repeat": 12,
    },
    # 4) Stage 8A/8B Numerical & Engine1
    {
        "name": "stage8a_distill_top1",
        "path": "runs/stage8a-ultra-concise-pools/stage8a_distill_top1.jsonl",
        "family": "stage8a_num",
        "repeat": 24,
    },
    {
        "name": "stage8a_distill_zl",
        "path": "runs/stage8a-zero-loop-polish-pools/stage8a_distill_zl.jsonl",
        "family": "stage8a_num",
        "repeat": 14,
    },
    {
        "name": "stage8b_distill_top1",
        "path": "runs/stage8b-ultra-concise-pools/stage8b_distill_top1.jsonl",
        "family": "stage8a_num",
        "repeat": 10,
    },
    # 5) Lean4 / miniF2F 1-shot & proof repair
    {
        "name": "fenced_lean_contract_masked_top1",
        "path": "runs/stage16-regression-killer-polish/fenced_lean_contract_masked_top1.jsonl",
        "family": "lean4_1shot",
        "repeat": 20,
    },
    {
        "name": "wave20a_lean4_teacher_masked_ll",
        "path": "runs/stage17-wave20-frontier-stretch/wave20a_lean4_teacher_masked_ll.jsonl",
        "family": "lean4_1shot",
        "repeat": 18,
    },
    {
        "name": "wave21a_lean4_repair_masked_ll",
        "path": "runs/stage18-wave21-multiturn-stretch/wave21a_lean4_repair_masked_ll.jsonl",
        "family": "lean4_1shot",
        "repeat": 14,
    },
    {
        "name": "wave19_proof_assistant_teacher_ll",
        "path": "runs/stage14-wave19-proof-assistant-traces/teacher_ll.jsonl",
        "family": "lean4_1shot",
        "repeat": 8,
    },
    # 6) Promptable Software Bench (PSB)
    {
        "name": "wave22a_psb_teacher_ll",
        "path": "runs/stage20-wave22-psb-and-bold-inline/wave22a_psb_teacher_ll.jsonl",
        "family": "psb",
        "repeat": 24,
    },
    # 7) Engine1 / Specialize / Futamura
    {
        "name": "wave25b_specialize_entry_clean_ll",
        "path": "runs/stage23-wave25-nooverheal-specialize/wave25b_specialize_entry_clean_ll.jsonl",
        "family": "specialize",
        "repeat": 18,
    },
    {
        "name": "wave20c_futamura_fast_distill_ll",
        "path": "runs/stage17-wave20-frontier-stretch/wave20c_futamura_fast_distill_ll.jsonl",
        "family": "specialize",
        "repeat": 14,
    },
    {
        "name": "wave16_breakthrough_3pillar_teacher_ll",
        "path": "runs/stage12-wave16-breakthrough-3pillar/teacher_ll.jsonl",
        "family": "specialize",
        "repeat": 12,
    },
    # 8) General ultra-concise base retention
    {
        "name": "stage12_top1",
        "path": "runs/stage12-ultra-concise-pools/strict_top1/stage12_top1.jsonl",
        "family": "base_retention",
        "repeat": 10,
    },
    {
        "name": "stage19b_distill_ultra_short",
        "path": "runs/stage19-ultra-concise-pools/stage19b_distill_ultra_short.jsonl",
        "family": "base_retention",
        "repeat": 10,
    },
    {
        "name": "stage18_weakness_saturation_teacher_ll",
        "path": "runs/stage14-wave18-weakness-saturation-stretch/teacher_ll.jsonl",
        "family": "base_retention",
        "repeat": 6,
    },
    {
        "name": "stage7_top1",
        "path": "runs/stage12-ultra-concise-pools/strict_top1/stage7_top1.jsonl",
        "family": "base_retention",
        "repeat": 6,
    },
    {
        "name": "stage16_distill_top1",
        "path": "runs/stage16-ultra-concise-pools/stage16_distill_top1.jsonl",
        "family": "base_retention",
        "repeat": 4,
    },
    {
        "name": "stage17_distill_concise_top1",
        "path": "runs/stage17-ultra-concise-pools/stage17_distill_concise_top1.jsonl",
        "family": "base_retention",
        "repeat": 4,
    },
]

STAGE24_REPLAY_FAMILY_QUOTAS: dict[str, float] = {
    "bugres_patch": 0.17,
    "bugres_no_overheal": 0.08,
    "polyglot": 0.17,
    "stage8a_num": 0.13,
    "lean4_1shot": 0.17,
    "psb": 0.12,
    "specialize": 0.12,
    "base_retention": 0.04,
}


def _to_repo_rel(path: Path, repo_root: Path = REPO_ROOT) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(repo_root.resolve()))
    except ValueError:
        return str(resolved)


def _classify_wave30_stream(path: Path) -> str:
    stem = path.stem.lower()
    if "bridge" in stem:
        return "bridge"
    if any(tok in stem for tok in ("_ll", "teacher", "replay", "distill", "sft")):
        return "ll_and_replay"
    if "single" in stem or "1shot" in stem:
        return "single"
    return "vloop"


def _upsert_source(
    sources: list[dict[str, Any]],
    entry: dict[str, Any],
    *,
    prepend: bool = True,
) -> list[dict[str, Any]]:
    norm_path = str(entry["path"])
    filtered = [s for s in sources if str(s.get("path", "")) != norm_path]
    return ([entry] + filtered) if prepend else (filtered + [entry])


def build_stage24_config(
    *,
    base_config_path: Path = DEFAULT_BASE_CONFIG,
    wave30_dir: Path | None = None,
    wave30_bridge: list[Path] | None = None,
    wave30_single: list[Path] | None = None,
    wave30_vloop: list[Path] | None = None,
    wave30_ll: list[Path] | None = None,
    wave30_replay: list[Path] | None = None,
    rl_steps: int = 4,
    seed: int = 2401,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Build the complete Stage 24 ReST-EM + 6-Family Replay Shield RL config dict."""
    base = json.loads(base_config_path.read_text(encoding="utf-8"))
    cfg = copy.deepcopy(base)

    # Clean sequential Stage 24 naming & Stage 23f champion anchor
    cfg["initial_checkpoint"] = STAGE23F_TRAIN_CKPT
    cfg["reference_checkpoint"] = STAGE23F_SAMPLER_CKPT
    cfg["downstream_executor_checkpoint"] = STAGE23F_SAMPLER_CKPT
    cfg["downstream_anchor_checkpoint"] = STAGE17_ANCHOR_SAMPLER
    cfg["output_dir"] = "runs/inkling-v17-stage24-wave30-restem-6fam-rl"
    cfg["rl_steps"] = int(rl_steps)
    cfg["checkpoint_every"] = 2
    cfg["seed"] = int(seed)

    # Balanced learning rates (fix Stage 48/51 5x replay-over-RL imbalance!)
    cfg["rl_lr"] = 8.0e-8
    cfg["replay_lr"] = 6.0e-8
    cfg["num_lr"] = 8.0e-8
    cfg["lr_min_mult"] = 0.5
    cfg["rl_grad_clip_norm"] = 0.35
    cfg["replay_grad_clip_norm"] = 0.35

    # Give multi-turn online RL genuine gradient voice vs likelihood_rl/ll_opsd
    cfg["vloop_tasks_per_step"] = 4
    cfg["bridge_tasks_per_step"] = 4
    cfg["single_tasks_per_step"] = 3
    cfg["likelihood_rl_tasks_per_step"] = 4
    cfg["stream_grad_weights"] = {
        "bridge": 1.0,
        "vloop": 1.4,
        "single": 1.0,
        "ll_opsd": 0.45,
        "state_note": 0.35,
    }

    # Upgrade 1: Online Verified-Win Self-Distillation (ReST-EM / Filtered Best-of-N SFT Buffer)
    cfg["online_win_sft_enabled"] = True
    cfg["online_win_sft_lr"] = 6.0e-8
    cfg["online_win_sft_batch_size"] = 8
    cfg["online_win_sft_min_score"] = 0.99
    cfg["online_win_sft_every_n_steps"] = 1
    cfg["online_win_sft_max_buffer_per_family"] = 64
    cfg["online_win_sft_mask_thinking_tokens"] = False

    # Upgrade 2: Family-Stratified Replay Shield (6 promotion families + capped bugres_no_overheal)
    cfg["replay_batch_size"] = 24
    cfg["replay_every_n_steps"] = 1
    cfg["replay_family_stratified"] = True
    cfg["replay_source_max_frac"] = 0.20
    cfg["replay_family_quotas"] = dict(STAGE24_REPLAY_FAMILY_QUOTAS)
    cfg["replay_sources"] = copy.deepcopy(STAGE24_FAMILY_TAGGED_REPLAY_SOURCES)

    # Keep RL rollouts 100% strict single-epoch fresh, but DO NOT zero out retention replay anchors!
    cfg["strict_single_epoch_rl"] = True
    cfg["seen_task_ledger_path"] = "runs/seen_task_ledger_23f_lineage.json"
    cfg["seen_task_ledger_write_mode"] = "delta"
    cfg["max_replay_task_exposures"] = 0

    # Upgrade 3: Adaptive Trust-Region KL Controller + Advantage Variance Guard
    cfg["reference_kl_coef"] = 0.75
    cfg["reference_kl_clip"] = 20.0
    cfg["adaptive_kl_target"] = 0.008
    cfg["adaptive_kl_min_scale"] = 0.25
    cfg["adaptive_kl_max_coef_mult"] = 3.0
    cfg["advantage_clip"] = 2.0

    # Reduce timid `wave25a_bugres_no_overheal` dominance in LL/vloop relative to Stage 48/51
    for src in cfg.get("likelihood_rl_sources", []):
        if src.get("name") == "wave25a_bugres_no_overheal_ll":
            src["repeat"] = 32
    for src in cfg.get("visual_loop_sources", []):
        if src.get("name") == "wave25a_bugres_no_overheal_vloop":
            src["repeat"] = 64

    # Wire in any Wave 30 JSONLs if provided
    discovered_bridge = list(wave30_bridge or [])
    discovered_single = list(wave30_single or [])
    discovered_vloop = list(wave30_vloop or [])
    discovered_ll = list(wave30_ll or [])
    discovered_replay = list(wave30_replay or [])

    if wave30_dir is not None:
        wdir = wave30_dir if wave30_dir.is_absolute() else (repo_root / wave30_dir)
        if not wdir.is_dir():
            raise FileNotFoundError(f"Wave 30 directory not found: {wdir}")
        for jf in sorted(wdir.glob("*.jsonl")):
            kind = _classify_wave30_stream(jf)
            if kind == "bridge":
                discovered_bridge.append(jf)
            elif kind == "single":
                discovered_single.append(jf)
            elif kind == "ll_and_replay":
                discovered_ll.append(jf)
                discovered_replay.append(jf)
            else:
                discovered_vloop.append(jf)

    spec_teachers = dict(cfg.get("specialist_teacher_checkpoints") or {})
    for p in discovered_bridge:
        name = p.stem
        rel = _to_repo_rel(p, repo_root)
        cfg["bridge_sources"] = _upsert_source(
            cfg.get("bridge_sources", []),
            {"name": name, "path": rel, "repeat": 96},
        )
        spec_teachers[f"source:{name}"] = STAGE23F_SAMPLER_CKPT

    for p in discovered_single:
        name = p.stem
        rel = _to_repo_rel(p, repo_root)
        cfg["single_turn_sources"] = _upsert_source(
            cfg.get("single_turn_sources", []),
            {"name": name, "path": rel, "repeat": 96},
        )
        spec_teachers[f"source:{name}"] = STAGE23F_SAMPLER_CKPT

    for p in discovered_vloop:
        name = p.stem
        rel = _to_repo_rel(p, repo_root)
        cfg["visual_loop_sources"] = _upsert_source(
            cfg.get("visual_loop_sources", []),
            {"name": name, "path": rel, "repeat": 160},
        )
        spec_teachers[f"source:{name}"] = STAGE23F_SAMPLER_CKPT

    for p in discovered_ll:
        name = p.stem
        rel = _to_repo_rel(p, repo_root)
        cfg["likelihood_rl_sources"] = _upsert_source(
            cfg.get("likelihood_rl_sources", []),
            {"name": name, "path": rel, "repeat": 64},
        )

    for p in discovered_replay:
        name = p.stem
        rel = _to_repo_rel(p, repo_root)
        fam = classify_training_family({"_source_name": name})
        cfg["replay_sources"] = _upsert_source(
            cfg.get("replay_sources", []),
            {"name": name, "path": rel, "family": fam, "repeat": 20},
        )

    cfg["specialist_teacher_checkpoints"] = spec_teachers

    unknown = validate_stage17b_config_keys(cfg)
    if unknown:
        raise ValueError(f"Generated Stage 24 config has unknown keys: {unknown}")
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-config", type=Path, default=DEFAULT_BASE_CONFIG)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CONFIG)
    ap.add_argument("--wave30-dir", type=Path, default=None, help="Directory of Wave 30 JSONLs to auto-wire.")
    ap.add_argument("--wave30-bridge", type=Path, action="append", default=[])
    ap.add_argument("--wave30-single", type=Path, action="append", default=[])
    ap.add_argument("--wave30-vloop", type=Path, action="append", default=[])
    ap.add_argument("--wave30-ll", type=Path, action="append", default=[])
    ap.add_argument("--wave30-replay", type=Path, action="append", default=[])
    ap.add_argument("--rl-steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2401)
    ap.add_argument("--verify-paths", action="store_true", help="Fail if any referenced JSONL path does not exist.")
    args = ap.parse_args(argv)

    cfg = build_stage24_config(
        base_config_path=args.base_config,
        wave30_dir=args.wave30_dir,
        wave30_bridge=args.wave30_bridge,
        wave30_single=args.wave30_single,
        wave30_vloop=args.wave30_vloop,
        wave30_ll=args.wave30_ll,
        wave30_replay=args.wave30_replay,
        rl_steps=args.rl_steps,
        seed=args.seed,
    )
    if args.verify_paths:
        missing = []
        for key in ("bridge_sources", "single_turn_sources", "visual_loop_sources", "likelihood_rl_sources", "replay_sources"):
            for src in cfg.get(key, []):
                p = Path(src["path"])
                if not p.is_absolute():
                    p = REPO_ROOT / p
                if not p.is_file():
                    missing.append(f"{key}:{src['path']}")
        if missing:
            raise FileNotFoundError(f"Missing JSONL source(s): {missing[:10]}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"[build_stage24_wave30_config] wrote {args.output} (replay_sources={len(cfg['replay_sources'])}, rl_steps={cfg['rl_steps']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
