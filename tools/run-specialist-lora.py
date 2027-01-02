#!/usr/bin/env python3
"""Per-Task Specialist LoRA Builder & Hill-Climbing Config Generator for `lm.exe`.

Builds strictly single-epoch (<=1.00x), zero-leakage per-task specialist RL+OPSD configs
anchored to a FROZEN generalist checkpoint (e.g. Futamura-26B Stage 23f `cae132d7` or
promoted successor) — leaving the generalist untouched while letting each specialist
hill-climb its own target task family on fresh real-world OSS data!

After each specialist finishes hill-climbing on Tinker, use `tools/merge-lora-adapters.py
--extract-residual --spec-rank 16` to factor `ΔW_spec = W_spec - W_gen` into a compact
rank-8/16 specialist adapter that stacks additively on top of the frozen generalist
(`W_eff = W_0 + ΔW_gen + ΔW_spec`) for local multi-LoRA serving, or distill its newly
solved verified trajectories via `tools/distill-specialist-trajectories.py`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_GEN_WEIGHTS = (
    "tinker://cae132d7-a0d0-569f-a037-3902932456fd:train:0/weights/stage17b-rl-final-000002"
)
DEFAULT_GEN_SAMPLER = (
    "tinker://cae132d7-a0d0-569f-a037-3902932456fd:train:0/sampler_weights/stage17b-rl-final-000002"
)

SPECIALIST_RECIPES: dict[str, dict[str, Any]] = {
    "bugres": {
        "description": "Bug-Resilient Execution & Execute-and-Patch specialist (BugResilienceBench v2)",
        "default_files": {
            "vloop": ["wave30a_bugres_patch_repoedit_vloop.jsonl"],
        },
        "rl_lr": 3.0e-7,
        "reference_kl_coef": 0.15,
        "rl_steps": 8,
        "vloop_tasks_per_step": 6,
        "bridge_tasks_per_step": 0,
        "single_tasks_per_step": 0,
        "vloop_max_turns": 8,
        "eval_cmd": [
            "tools/eval-bug-resilience-v2.py",
            "--mode",
            "both",
            "--concurrency",
            "6",
            "--resume",
        ],
    },
    "psb": {
        "description": "Promptable Software (17A/17C/17D pseudocode execution & lowering) specialist",
        "default_files": {
            "vloop": ["wave30b_psb_specialize_vloop.jsonl"],
            "ll": ["wave30b_psb_specialize_ll.jsonl"],
        },
        "rl_lr": 3.0e-7,
        "reference_kl_coef": 0.15,
        "rl_steps": 8,
        "vloop_tasks_per_step": 6,
        "bridge_tasks_per_step": 0,
        "single_tasks_per_step": 0,
        "vloop_max_turns": 8,
        "eval_cmd": [
            "tools/eval-promptable-software-bench.py",
            "--concurrency",
            "6",
            "--resume",
        ],
    },
    "minif2f": {
        "description": "Formal Proof Search (miniF2F-Lean4 direct 1-shot & formal loop) specialist",
        "default_files": {
            "vloop": ["wave30c_mathlib4_vloop.jsonl"],
            "single": ["wave30c_mathlib4_single.jsonl"],
        },
        "rl_lr": 3.0e-7,
        "reference_kl_coef": 0.15,
        "rl_steps": 8,
        "vloop_tasks_per_step": 4,
        "bridge_tasks_per_step": 0,
        "single_tasks_per_step": 4,
        "vloop_max_turns": 4,
        "formal_loop_max_tokens": 4096,
        "eval_cmd": [
            "tools/eval-minif2f-time-to-proof.py",
            "--mode",
            "all",
            "--k",
            "4",
            "--max-turns",
            "4",
            "--concurrency",
            "6",
            "--resume",
        ],
    },
    "engine1_specialize": {
        "description": "Meta-Computation & Optimization (Engine-1 Numerical / Specialize / Futamura F2-F3) specialist",
        "default_files": {
            "vloop": ["wave30b_psb_specialize_vloop.jsonl"],
        },
        "rl_lr": 3.0e-7,
        "reference_kl_coef": 0.15,
        "rl_steps": 8,
        "vloop_tasks_per_step": 6,
        "bridge_tasks_per_step": 0,
        "single_tasks_per_step": 0,
        "vloop_max_turns": 12,
        "eval_cmd": [
            "tools/eval-stage5-operators.py",
            "--operators",
            "stage8a_numerical,specialize,futamura_f23",
            "--expanded",
            "--max-tokens",
            "6144",
            "--max-turns",
            "24",
            "--concurrency",
            "6",
            "--resume",
        ],
    },
    "alien_polyglot": {
        "description": "Unfamiliar / Exotic Language Execution (AlienLangBench + Polyglot) specialist",
        "default_files": {
            "single": ["wave30d_alien_oss_manual_single.jsonl"],
        },
        "rl_lr": 3.0e-7,
        "reference_kl_coef": 0.15,
        "rl_steps": 6,
        "vloop_tasks_per_step": 0,
        "bridge_tasks_per_step": 0,
        "single_tasks_per_step": 5,
        "vloop_max_turns": 4,
        "eval_cmd": [
            "tools/eval-alien-lang-bench.py",
            "--pillars",
            "esoteric_oss",
            "--with-lang-spec",
            "--concurrency",
            "6",
            "--resume",
        ],
    },
}


def _count_jsonl(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for ln in path.open(encoding="utf-8") if ln.strip())


def build_specialist_config(
    family: str,
    *,
    oss_pool_dir: Path,
    output_dir: Path,
    generalist_weights: str = DEFAULT_GEN_WEIGHTS,
    generalist_sampler: str = DEFAULT_GEN_SAMPLER,
    model: str = DEFAULT_MODEL,
    rl_steps: int | None = None,
    rl_lr: float | None = None,
    kl_coef: float | None = None,
    seed: int = 4100,
) -> dict[str, Any]:
    if family not in SPECIALIST_RECIPES:
        raise ValueError(f"Unknown specialist family `{family}`; expected one of {sorted(SPECIALIST_RECIPES)}")
    recipe = SPECIALIST_RECIPES[family]

    def _sources(kind: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for fname in recipe["default_files"].get(kind, []):
            fpath = oss_pool_dir / fname
            if fpath.is_file() and _count_jsonl(fpath) > 0:
                out.append({"name": f"spec_{family}_{fpath.stem}", "path": str(fpath), "repeat": 1})
        return out

    vloop_srcs = _sources("vloop")
    single_srcs = _sources("single")
    ll_srcs = _sources("ll")

    vloop_rows = sum(_count_jsonl(Path(s["path"])) for s in vloop_srcs)
    single_rows = sum(_count_jsonl(Path(s["path"])) for s in single_srcs)

    v_per_step = int(recipe["vloop_tasks_per_step"]) if vloop_srcs else 0
    s_per_step = int(recipe["single_tasks_per_step"]) if single_srcs else 0
    max_single_epoch_steps = 1
    if v_per_step > 0 and vloop_rows > 0:
        max_single_epoch_steps = max(max_single_epoch_steps, vloop_rows // v_per_step)
    if s_per_step > 0 and single_rows > 0:
        max_single_epoch_steps = max(max_single_epoch_steps, single_rows // s_per_step)
    steps = int(rl_steps) if rl_steps is not None else min(int(recipe["rl_steps"]), max_single_epoch_steps)
    steps = max(1, min(steps, max_single_epoch_steps))

    cfg: dict[str, Any] = {
        "model": model,
        "initial_checkpoint": generalist_weights,
        "reference_checkpoint": generalist_sampler,
        "output_dir": str(output_dir),
        "seed": int(seed),
        "max_ctx": 65536,
        "effort": 0.5,
        "rl_steps": steps,
        "group_size": 4,
        "max_tokens": 8192,
        "bridge_max_tokens": 4096,
        "bridge_max_generated_tokens": 14336,
        "bridge_max_turns": 20,
        "bridge_timeout_seconds": 60.0,
        "vloop_max_turns": int(recipe.get("vloop_max_turns", 8)),
        "formal_loop_max_tokens": int(recipe.get("formal_loop_max_tokens", 4096)),
        "temperature": 0.8,
        "rl_lr": float(rl_lr if rl_lr is not None else recipe["rl_lr"]),
        "replay_lr": 0.0,
        "replay_batch_size": 0,
        "replay_every_n_steps": 0,
        "num_lr": 0.0,
        "num_batch_size": 0,
        "num_every_n_steps": 0,
        "reference_kl_coef": float(kl_coef if kl_coef is not None else recipe["reference_kl_coef"]),
        "reference_kl_clip": 20.0,
        "opsd_coef": 0.25,
        "opsd_clip": 5.0,
        "failure_opsd_enabled": True,
        "loop_penalty": 0.60,
        "datum_length_norm_power": 1.0,
        "clamp_fail_positive_adv": True,
        "strict_single_epoch": True,
        "max_task_exposures": 1,
        "seen_task_ledger": str(REPO_ROOT / "runs" / "seen_task_ledger_23f_lineage.json"),
        "enhance_prompts": True,
        "single_allow_state_note": True,
        "bridge_tasks_per_step": int(recipe["bridge_tasks_per_step"]),
        "single_tasks_per_step": s_per_step,
        "vloop_tasks_per_step": v_per_step,
        "likelihood_rl_tasks_per_step": 2 if ll_srcs else 0,
        "record_trajectories": True,
        "checkpoint_every": max(1, steps // 2),
        "rpc_timeout_s": 600.0,
        "concurrency": 6,
        "bridge_sources": [],
        "single_turn_sources": single_srcs,
        "visual_loop_sources": vloop_srcs,
        "likelihood_rl_sources": ll_srcs,
        "replay_sources": [],
        "_specialist_meta": {
            "family": family,
            "description": recipe["description"],
            "frozen_generalist_weights": generalist_weights,
            "frozen_generalist_sampler": generalist_sampler,
            "vloop_rows_available": vloop_rows,
            "single_rows_available": single_rows,
            "strict_single_epoch_steps": steps,
            "eval_cmd": recipe["eval_cmd"],
        },
    }
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", choices=sorted(SPECIALIST_RECIPES), required=True)
    ap.add_argument("--oss-pool-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--config-out", type=Path, required=True)
    ap.add_argument("--generalist-weights", type=str, default=DEFAULT_GEN_WEIGHTS)
    ap.add_argument("--generalist-sampler", type=str, default=DEFAULT_GEN_SAMPLER)
    ap.add_argument("--rl-steps", type=int, default=None)
    ap.add_argument("--rl-lr", type=float, default=None)
    ap.add_argument("--kl-coef", type=float, default=None)
    ap.add_argument("--seed", type=int, default=4100)
    args = ap.parse_args(argv)

    cfg = build_specialist_config(
        args.family,
        oss_pool_dir=args.oss_pool_dir,
        output_dir=args.output_dir,
        generalist_weights=args.generalist_weights,
        generalist_sampler=args.generalist_sampler,
        rl_steps=args.rl_steps,
        rl_lr=args.rl_lr,
        kl_coef=args.kl_coef,
        seed=args.seed,
    )
    args.config_out.parent.mkdir(parents=True, exist_ok=True)
    args.config_out.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cfg["_specialist_meta"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
