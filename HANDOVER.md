# `lm.exe` — Session Handover & Next-Stage Plan

*Updated: 2026-11-30 · Repo: `/home/werg/lm.exe` (`https://github.com/werg/lm.exe`)*

> **New session quickstart**: Read this file and [AGENTS.md](AGENTS.md), then jump straight to [Section 5: Active Runs & Next Steps](#5-active-runs--next-steps).

---

## 1. North Star & Non-Negotiable Constraints

Train and benchmark **`thinkingmachines/Inkling-2-Mini:peft:65536:free`** (strictly free Tinker tier, `65,536`-token context ceiling) across:
1. **20-Language Real-OSS Polyglot & Formal Execution**: 18 core languages + **Lean 4 (`v4.36.0`)** & **Dafny (`v4.11.0`)**, with real native stdlib/OS side-effect capture (`strace -f` + `_RecordingHttpProxy`), multi-file `code.load`, parallel tool calls, `context.handover`, and natural-language `spec_to_exec`.
2. **Multimodal Vision + HTML/SVG + Code Un-Minification + Image Manipulation**: `image -> SVG`, `image -> HTML/CSS`, visual layout bug fixing, accessible HTML5/ARIA refactoring, XSS sanitization, interactive DOM widgets, `terser`/Acorn semantically verified code un-minification, color-grade recovery, visual diff localization, design tokens, and chart-to-JSON.
3. **Separate Differentiable Numerical Computing, ML & Weight-Space Programming Prototype (`training/tinker_num/`)**: Exact Log-Odds Cancellation Head (`z_j = logp(v_j|h) - logp(v_0|h)`, `K <= 20` dense → `16` unbounded floats per readout token, `<= 5e-6` train-vs-inference parity) with **Stage 1 Differentiable SFT + Stage 2 Antithetic Continuous-Action GRPO RL** across Tracks A–E (merge into main model only once proven strong).

- **Real OSS programs/assets ONLY**: never fabricate synthetic toy programs for training or evaluation.
- **100% semantic verification**: flat semantic values, real final OS world state, Chrome SSIM/IoU/DOM execution, mathematical/physics/ML residuals.
- **Tinker API key**: `TINKER_API_KEY="$(tr -d '[:space:]' < "$HOME/tinker")"` (never print, log, or commit).
- **Python env**: `.venv-tinker/bin/python` with `PYTHONPATH=training` (Node deps in `node_modules/`).
- **Scheduled timers**: ALWAYS **`<= 45 minutes` (`<= 2700s`)** for prompt-cache reasons.
- **Safety**: never mutate tracked runtime files while a training run is reading them; prune superseded remote Tinker checkpoints (100 GB free storage cap!); keep commits small and push promptly.

---

## 2. Current Best Checkpoints & Benchmark Leaderboard

| Checkpoint | Tinker Path | `core_260` | `RealPolyglotBench v2` (15 langs, 150) | `SpecExecBench v2` (18 langs, 208) | `FormalExecBench v1` (Lean+Dafny, 24) | `WebVisionBench v1` (13 tracks, 143) |
|---|---|---:|---:|---:|---:|---:|
| **`Stage16A-SFT50`** *(current best)* | `tinker://9779a2f8-11c2-5cb5-9eb8-70637a0534fe:train:0/{weights,sampler_weights}/sft-final-000050` | `199/260` (`76.5%`) | **`95/150` (`63.3%`)** ★ (`+6.0 pts`, pairs `54.3%`) | **`54/208` (`26.0%`)** ★ (`+7.2 pts`, `-28.9%` tok/ok) | **`19/24` (`79.2%`)** ★ *(zero-shot: Dafny `91.7%`, Lean `66.7%`)* | **`56/143` (`39.2%`)** *(zero-shot; mean score `0.736`)* |
| `Stage15B-RL60` *(sampler kept)* | `tinker://04caaddc-17b9-5a3e-a6ff-56a88f65c726:train:0/sampler_weights/rl-000060` | **`206/260` (`79.2%`)** ★ | `86/150` (`57.3%`) | — | — | — |
| `Stage14B-RL15` *(pruned)* | — | — | — | `39/208` (`18.8%`) | — | — |

### `RealPolyglotBench v2` Per-Language Breakdown (`Stage16A-SFT50`, `95/150 = 63.3%`, `7,868` tok/ok)
- **100% Perfect**: `cpp` **`100%`** (+20), `jq` **`100%`** (+10), `sql` **`100%`**
- **Strong (`70–90%`)**: `racket` `90%`, `java` `80%` (+10), `perl` `80%`, `haskell` **`70%`** (**+50 pts!**)
- **Mid (`50–60%`)**: `zig` **`60%`** (**+40 pts!**), `awk` `60%` (+20), `rust` `60%`, `bash` `50%` (+10)
- **Remaining Targets (`10–40%`)**: `tcl` `40%`, `lua` `30%`, `c` `20%`, `wasm` `10%` (truncation)

### `WebVisionBench v1` Zero-Shot Breakdown (`Stage16A-SFT50`, `56/143 = 39.2%`)
- **Strong zero-shot**: `html-interactive-widget` `100%` (8/8), `unminify-html-css` `83.3%` (5/6), `html-a11y-semantic-refactor` `80%` (8/10), `html-visual-bugfix` `70%` (7/10), `html-xss-sanitize` `70%` (7/10), `unminify-js` `69.2%` (9/13), `html-to-json-extract` `60%` (6/10).
- **High-headroom vision tracks**: `image-color-grade-recovery` `30%`, `image-visual-diff` `25%`, `image-to-html` `8.3%`, `image-to-svg` `0%` (`0.628` score), `image-design-tokens` `0%` (`0.794` score), `image-chart-to-json` `0%`.

---

## 3. Completed Infrastructure & Verified Data Packs (2026-11-30)

1. **Wave 21 Targeted Weak-Language OSS Pack** (`22d5d11`):
   - `runs/wave21-targeted-oss/wave21-targeted-oss.jsonl`: **100** `strace -f` tasks across **25 disjoint repos** (Haskell 24, Lua 24, Tcl 20, Bash 12, AWK 12, Zig 8; 24 handovers; 100/100 replay; 0 leaks).
   - `runs/wave21-targeted-oss/spec-to-exec/wave20a-wave19-spec-to-exec.jsonl`: **100** stateful `spec_to_exec` v2 tasks (100/100 replay; 0 leaks).
   - `runs/messy-v14-stage16/stage16b-rl-w21.jsonl`: **`8,953` train + `300` val** (feeding active Stage 16B RL).
2. **Lean 4 (`v4.36.0`) & Dafny (`v4.11.0`) Native Runtimes + Wave 22 + `FormalExecBench v1`** (`0fdb1b0`, `95bd27b`):
   - Wired into `training/tinker_multilang/{execution,codebase,tracers}.py`, `training/tinker_js/{metrics,runner}.py`, `tools/tinker-execution-py.py` (`npm test`: all JS + `412/412` Python tests OK).
   - `runs/wave22-formal-oss/wave22-formal-oss.jsonl`: **48** real-OSS tasks (`24` Lean 4 + `24` Dafny, `12` repos, `8` handovers, `24/24` Dafny `dafny verify` verified, `48/48` Bridge replay, 0 leaks).
   - `runs/formal-exec-bench-v1/benchmark.jsonl`: **24** strictly repo-disjoint frozen eval tasks (`12` Lean 4 + `12` Dafny, `6` repos, `12/12` Dafny verified, `24/24` replay).
3. **Wave 23 Vision + HTML/SVG + Code Un-Minification + Image Ops + `WebVisionBench v1`** (`d5d6f51`, `85824dd`):
   - `runs/wave23-web-vision/train.jsonl`: **408** rows (`351` multimodal + `57` text-only, `32` real MIT/ISC/BSD OSS repos, `258` Chrome PNGs, `408/408` self-verified & `TmlV0Renderer`-verified).
   - `runs/web-vision-bench-v1/benchmark.jsonl`: **143** strictly repo-disjoint frozen eval rows (`120` multimodal, `14` repos, `87` PNGs, `143/143` verified).
   - Standalone multimodal trainer & evaluator: `tools/train-web-vision.py` (supports `--verify-dry-run`, `--eval-only`, `--train-sft`).
4. **Separate Differentiable Numerical Computing, ML & Weight-Space Programming Prototype (`training/tinker_num/`)** (`0fdb1b0`, `5c56f64`, `7226e54`, `44ba7b0`):
   - Phase 0 empirical probe (`tools/probe-tinker-diff-head.py`) passed on Tinker free tier (`K=9/17/20` dense, `train_unembed=True`, server-side `create_custom_loss`, `5e-6` train-vs-inference parity).
   - **9/9 unit tests passing** (`training/tests/test_tinker_num.py`) across all **5 Tracks (14 subtracks)** + **Stage 1 Differentiable SFT (`train_prototype.py`)** + **Stage 2 Antithetic Continuous-Action GRPO RL (`rl_optimize.py`)**:
     - **Track A**: Linear systems (`Ax=b`) & Box-Constrained Convex QP (`1` readout token)
     - **Track B**: 6 Strogatz / `ODEBench` physical ODEs → 8-mode Chebyshev spectral trajectory + collocation residual (`1` readout token)
     - **Track C**: Multimodal `image + description -> compressed numerical image output` (`1`-token 3×4 RGB grade + 2D warp, `4`-token YCbCr 2D DCT RGB, `4`-token 8× 2D Gaussian Splatting)
     - **Track D**: Real-dataset (`mwaskom/seaborn-data`, strictly dataset-disjoint!) differentiable ML (`ml_logreg`, `ml_mlp_hypernet` 1-shot 43-param 2-layer MLP, `ml_gp_kernel` exact Cholesky NLML, `ml_gmm_cluster` `logsumexp` NLL)
     - **Track E**: Differentiable Weight-Space Programming & Large-Step Semantic/Visual Adaptation (`wsp_semantic_patch_cls`, `wsp_lora_adapt`, `wsp_visual_feedback_inr` rendered SIREN PNG → `Δθ` → pixel L1+SSIM, `wsp_visual_boundary_patch` rendered decision-boundary plot → `Δθ`)

---

## 4. Tinker Storage Hygiene (Free Tier 100 GB Cap)

- Pruned 19 obsolete `lm.exe` historical checkpoints (freed `57.62 GB`; currently `25.12 GB` used across account).
- **DO NOT touch** `a5684b3b-f3cf-5ac3-8aba-5057bf7229b3` (user's separate training run).
- Kept `lm.exe` checkpoints: `Stage16B-RL` latest recovery (`b73b2d52`), `Stage16A-SFT50` (`9779a2f8`), and `Stage15B-RL60` sampler (`04caaddc`).

---

## 5. Active Runs & Next Steps

1. **Monitor Stage 16B RL (`runs/inkling-v14-stage16b-rl`)**: Resumed cleanly from `recovery-rl-000003` (`rl_steps_completed = 3` / `90`). Check Step 15 validation (`core_260`, `spec_40`, `tool_call_schema_error`), benchmark Stage 16B RL checkpoints on `RealPolyglotBench v2` + `SpecExecBench v2`, and auto-prune superseded checkpoints.
2. **Train Separate Differentiable Numerical / ML / Weight-Space Programming Prototype (`training/tinker_num/`)** once a training window opens:
   ```bash
   TINKER_API_KEY="$(tr -d '[:space:]' < "$HOME/tinker")" PYTHONPATH=training \
     .venv-tinker/bin/python training/tinker_num/train_prototype.py --tracks a,b,c,d,e --steps 60 --batch-size 8 --lr 2e-4 --live
   ```
   Followed by Stage 2 Antithetic Continuous-Action GRPO RL (`training/tinker_num/rl_optimize.py --checkpoint <stage1_ckpt> --tracks a,b,c,d,e --steps 30 --live`) and comparison vs text-token baseline (`eval_compare.py`).
3. **Train Multimodal Vision + HTML/SVG + Unminify Adapter (`tools/train-web-vision.py --train-sft`)** on Wave 23 (`408` rows) and measure gain on `WebVisionBench v1` (`143` tasks, baseline `39.2%`).
4. **Stage 17 Unified Polyglot + Formal + Multimodal Merge**: Combine Wave 22 (Lean 4 + Dafny + formal-contract `spec_to_exec`) + Wave 23 (Vision/HTML/SVG/Unminify) + best Stage 16B RL checkpoint (plus any promising `tinker_num` capabilities).
