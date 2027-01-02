#!/usr/bin/env python3
"""Per-Task & Per-Language Specialist LoRA Builder for `lm.exe` (Futamura-26B).

Supports a 2-axis specialist matrix anchored to a FROZEN rank-64 generalist checkpoint
(e.g. Stage 23f `cae132d7` or any promoted successor):

  Axis 1 — Per-Language Execution Specialists (12):
    `lang_c`, `lang_bash`, `lang_rust`, `lang_cpp`, `lang_go`, `lang_java`,
    `lang_python`, `lang_js_ts`, `lang_sql_jq`, `lang_ruby_perl`,
    `lang_tcl_awk`, `lang_wasm_asm`

  Axis 2 — Per-Capability / Higher-Order Specialists (9):
    `bugres`, `psb`, `minif2f`, `engine1_specialize`, `alien_polyglot`,
    `tinker_num`, `transpile`, `reactive_coro`, `hardware_formal_sim`

Every specialist trains strictly single-epoch (<=1.00x) on freshly harvested 100%
real-world zero-contamination OSS data with KL anchoring to the frozen generalist,
evaluates head-to-head on its target held-out suite, and factors out a compact
rank-8/16 residual adapter `ΔW_spec = W_spec - W_gen` via `tools/merge-lora-adapters.py
--extract-residual --spec-rank 16` for local multi-LoRA stacking.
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


def _lang_recipe(
    lang: str,
    desc: str,
    polyglot_tracks: str,
    extra_single_files: list[str] | None = None,
    extra_bridge_files: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "axis": "language",
        "description": desc,
        "default_files": {
            "single": [f"lang_{lang}_single.jsonl", *(extra_single_files or [])],
            "bridge": [f"lang_{lang}_bridge.jsonl", *(extra_bridge_files or [])],
        },
        "rl_lr": 3.0e-7,
        "reference_kl_coef": 0.12,
        "rl_steps": 12,
        "vloop_tasks_per_step": 0,
        "bridge_tasks_per_step": 4,
        "single_tasks_per_step": 6,
        "vloop_max_turns": 4,
        "eval_cmd": [
            "tools/eval-polyglot-bench.py",
            "run",
            "--benchmark",
            "runs/real-polyglot-bench-v2/benchmark_full_15lang.jsonl",
            "--tracks",
            polyglot_tracks,
            "--concurrency",
            "4",
            "--resume",
        ],
    }


SPECIALIST_RECIPES: dict[str, dict[str, Any]] = {
    # ---------------- Axis 1: Per-Language Specialists ----------------
    "lang_c": _lang_recipe("c", "C systems execution specialist (pointers, binary I/O, POSIX)", "c-messy-io"),
    "lang_bash": _lang_recipe("bash", "POSIX Bash shell & pipeline execution specialist", "bash-messy-io"),
    "lang_rust": _lang_recipe("rust", "Rust ownership, iterators & systems execution specialist", "rust-messy-io"),
    "lang_cpp": _lang_recipe("cpp", "C++ STL, templates & memory execution specialist", "cpp-messy-io"),
    "lang_go": {
        **_lang_recipe("go", "Go concurrency, slices/maps & stdlib execution specialist", ""),
        "eval_cmd": None,  # Go is not in real-polyglot-bench-v2 15-lang tracks
    },
    "lang_java": _lang_recipe("java", "Java JVM collections, streams & I/O execution specialist", "java-messy-io"),
    "lang_python": {
        **_lang_recipe("python", "Python dynamic semantics & stdlib execution specialist", ""),
        "eval_cmd": [
            "tools/eval-external-benchmarks.py",
            "--suites",
            "cruxeval_o,lcb_exec",
            "--limit",
            "50",
            "--concurrency",
            "4",
        ],
    },
    "lang_js_ts": {
        **_lang_recipe("js_ts", "JavaScript/TypeScript async & Node execution specialist", ""),
        "eval_cmd": None,  # JS/TS is not in real-polyglot-bench-v2 15-lang tracks
    },
    "lang_haskell": _lang_recipe("haskell", "Haskell functional types & laziness specialist", "haskell-fp-hard"),
    "lang_lua": _lang_recipe("lua", "Lua tables, metatables & scripting specialist", "lua-messy-io"),
    "lang_zig": _lang_recipe("zig", "Zig comptime, slices & systems execution specialist", "zig-messy-io"),
    "lang_racket": _lang_recipe("racket", "Racket/Scheme recursion & macros specialist", "racket-fp-hard"),
    "lang_sql_jq": _lang_recipe(
        "sql_jq",
        "SQLite relational schema & jq JSON pipeline specialist",
        "sql-oss-schema,jq-messy-io",
        extra_single_files=["lang_sql_sqlite_single.jsonl", "lang_jq_single.jsonl"],
    ),
    "lang_ruby_perl": _lang_recipe(
        "ruby_perl",
        "Ruby & Perl scripting/regex execution specialist",
        "perl-messy-io",
        extra_single_files=["lang_ruby_single.jsonl", "lang_perl_single.jsonl"],
    ),
    "lang_tcl_awk": _lang_recipe(
        "tcl_awk",
        "Tcl & AWK record/text-processing execution specialist",
        "tcl-messy-io,awk-messy-io",
        extra_single_files=["lang_tcl_single.jsonl", "lang_awk_single.jsonl"],
    ),
    "lang_wasm_asm": _lang_recipe("wasm_asm", "WebAssembly & x86-64 low-level VM execution specialist", "wasm-oss-real"),
    # ---------------- Axis 2: Per-Capability Specialists ----------------
    "bugres": {
        "axis": "capability",
        "description": "Bug-Resilient Execution & Execute-and-Patch specialist (BugResilienceBench v2)",
        "default_files": {
            "vloop": ["wave30a_bugres_patch_repoedit_vloop.jsonl"],
        },
        "rl_lr": 3.0e-7,
        "reference_kl_coef": 0.12,
        "rl_steps": 12,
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
        "axis": "capability",
        "description": "Promptable Software (17A/17C/17D pseudocode execution & lowering) specialist",
        "default_files": {
            "vloop": ["wave30b_psb_specialize_vloop.jsonl"],
            "ll": ["wave30b_psb_specialize_ll.jsonl"],
        },
        "rl_lr": 3.0e-7,
        "reference_kl_coef": 0.12,
        "rl_steps": 12,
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
        "axis": "capability",
        "description": "Formal Proof Search (miniF2F-Lean4 direct 1-shot & formal loop) specialist",
        "default_files": {
            "vloop": ["wave30c_mathlib4_vloop.jsonl"],
            "single": ["wave30c_mathlib4_single.jsonl"],
        },
        "rl_lr": 3.0e-7,
        "reference_kl_coef": 0.12,
        "rl_steps": 12,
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
        "axis": "capability",
        "description": "Meta-Computation & Optimization (Engine-1 Numerical / Specialize / Futamura F2-F3) specialist",
        "default_files": {
            "vloop": ["wave30b_psb_specialize_vloop.jsonl"],
        },
        "rl_lr": 3.0e-7,
        "reference_kl_coef": 0.12,
        "rl_steps": 12,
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
        "axis": "capability",
        "description": "Unfamiliar / Exotic Language Execution (AlienLangBench) specialist",
        "default_files": {
            "single": ["wave30d_alien_oss_manual_single.jsonl"],
        },
        "rl_lr": 3.0e-7,
        "reference_kl_coef": 0.12,
        "rl_steps": 10,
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
    "tinker_num": {
        "axis": "capability",
        "description": "Single-prefill Differentiable Continuous Solver (QP/ODE/2DGS/3DGS/ML/Hypernet) specialist",
        "default_files": {},
        "rl_lr": 0.0,
        "reference_kl_coef": 0.0,
        "rl_steps": 100,
        "vloop_tasks_per_step": 0,
        "bridge_tasks_per_step": 0,
        "single_tasks_per_step": 0,
        "vloop_max_turns": 1,
        "eval_cmd": [
            "tools/eval-tinker-num.py",
            "--config",
            "training/configs/inkling-v16-clean-slate-phase1-bootstrap.json",
        ],
    },
    "transpile": {
        "axis": "capability",
        "description": "Whole-Package Multi-File Cross-Language Transpilation specialist",
        "default_files": {
            "vloop": ["transpile_vloop.jsonl"],
        },
        "rl_lr": 3.0e-7,
        "reference_kl_coef": 0.12,
        "rl_steps": 12,
        "vloop_tasks_per_step": 6,
        "bridge_tasks_per_step": 0,
        "single_tasks_per_step": 0,
        "vloop_max_turns": 16,
        "eval_cmd": [
            "tools/eval-stage5-operators.py",
            "--operators",
            "transpile,transpile_disjoint",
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
    "reactive_coro": {
        "axis": "capability",
        "description": "Stateful Reactive I/O, Browser DOM & Resumable Coroutines (`coro.*`) specialist",
        "default_files": {
            "bridge": ["reactive_coro_bridge.jsonl"],
            "vloop": ["reactive_coro_vloop.jsonl"],
        },
        "rl_lr": 3.0e-7,
        "reference_kl_coef": 0.12,
        "rl_steps": 12,
        "vloop_tasks_per_step": 4,
        "bridge_tasks_per_step": 4,
        "single_tasks_per_step": 0,
        "vloop_max_turns": 12,
        "eval_cmd": [
            "tools/eval-stage5-operators.py",
            "--operators",
            "stage6_canary",
            "--max-tokens",
            "6144",
            "--max-turns",
            "20",
            "--concurrency",
            "6",
            "--resume",
        ],
    },
    "hardware_formal_sim": {
        "axis": "capability",
        "description": "Verilog RTL, Z3 SMT-LIB2, GLSL Shaders & Spectral DSP/ffmpeg specialist",
        "default_files": {
            "single": ["hardware_formal_sim_single.jsonl"],
            "vloop": ["hardware_formal_sim_vloop.jsonl"],
        },
        "rl_lr": 3.0e-7,
        "reference_kl_coef": 0.12,
        "rl_steps": 12,
        "vloop_tasks_per_step": 4,
        "bridge_tasks_per_step": 0,
        "single_tasks_per_step": 4,
        "vloop_max_turns": 6,
        "eval_cmd": [
            "tools/eval-wave26-29-suite.py",
            "--suites",
            "wave28b,wave28c,wave28e,wave28f",
            "--limit-per-suite",
            "12",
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
        seen_paths: set[str] = set()
        for fname in recipe["default_files"].get(kind, []):
            fpath = oss_pool_dir / fname
            key = str(fpath.resolve())
            if fpath.is_file() and _count_jsonl(fpath) > 0 and key not in seen_paths:
                seen_paths.add(key)
                out.append({"name": f"spec_{family}_{fpath.stem}", "path": str(fpath), "repeat": 1})
        return out

    vloop_srcs = _sources("vloop")
    bridge_srcs = _sources("bridge")
    single_srcs = _sources("single")
    ll_srcs = _sources("ll")

    vloop_rows = sum(_count_jsonl(Path(s["path"])) for s in vloop_srcs)
    bridge_rows = sum(_count_jsonl(Path(s["path"])) for s in bridge_srcs)
    single_rows = sum(_count_jsonl(Path(s["path"])) for s in single_srcs)

    v_per_step = int(recipe["vloop_tasks_per_step"]) if vloop_srcs else 0
    b_per_step = int(recipe["bridge_tasks_per_step"]) if bridge_srcs else 0
    s_per_step = int(recipe["single_tasks_per_step"]) if single_srcs else 0

    max_single_epoch_steps = 1
    if v_per_step > 0 and vloop_rows > 0:
        max_single_epoch_steps = max(max_single_epoch_steps, vloop_rows // v_per_step)
    if b_per_step > 0 and bridge_rows > 0:
        max_single_epoch_steps = max(max_single_epoch_steps, bridge_rows // b_per_step)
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
        "skip_all_fail_neg_groups": True,
        "strict_single_epoch_rl": True,
        "enhance_prompts": True,
        "single_allow_state_note": True,
        "bridge_tasks_per_step": b_per_step,
        "single_tasks_per_step": s_per_step,
        "vloop_tasks_per_step": v_per_step,
        "likelihood_rl_tasks_per_step": 2 if ll_srcs else 0,
        "record_trajectories": True,
        "checkpoint_every": 999,
        "rpc_timeout_s": 600.0,
        "concurrency": 6,
        "bridge_sources": bridge_srcs,
        "single_turn_sources": single_srcs,
        "visual_loop_sources": vloop_srcs,
        "likelihood_rl_sources": ll_srcs,
        "replay_sources": [],
        "_specialist_meta": {
            "family": family,
            "axis": recipe["axis"],
            "description": recipe["description"],
            "frozen_generalist_weights": generalist_weights,
            "frozen_generalist_sampler": generalist_sampler,
            "vloop_rows_available": vloop_rows,
            "bridge_rows_available": bridge_rows,
            "single_rows_available": single_rows,
            "strict_single_epoch_steps": steps,
            "eval_cmd": recipe["eval_cmd"],
        },
    }
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true", help="List all supported language & capability specialist families")
    ap.add_argument("--family", choices=sorted(SPECIALIST_RECIPES))
    ap.add_argument("--oss-pool-dir", type=Path)
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--config-out", type=Path)
    ap.add_argument("--generalist-weights", type=str, default=DEFAULT_GEN_WEIGHTS)
    ap.add_argument("--generalist-sampler", type=str, default=DEFAULT_GEN_SAMPLER)
    ap.add_argument("--rl-steps", type=int, default=None)
    ap.add_argument("--rl-lr", type=float, default=None)
    ap.add_argument("--kl-coef", type=float, default=None)
    ap.add_argument("--seed", type=int, default=4100)
    args = ap.parse_args(argv)

    if args.list:
        by_axis = {"language": [], "capability": []}
        for name, rec in sorted(SPECIALIST_RECIPES.items()):
            by_axis[rec["axis"]].append({"family": name, "description": rec["description"]})
        print(json.dumps(by_axis, indent=2))
        return 0

    if not (args.family and args.oss_pool_dir and args.output_dir and args.config_out):
        ap.error("--family, --oss-pool-dir, --output-dir, and --config-out are required (or pass --list)")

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
