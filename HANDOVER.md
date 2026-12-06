# `lm.exe` — Session Handover & Active Stage 5/6 Plan

*Updated: 2026-12-06 · Repo: `/home/werg/lm.exe` (`https://github.com/werg/lm.exe`)*

> **New session quickstart**: Read this file and [AGENTS.md](AGENTS.md), then check active detached runs under `runs/inkling-v17-stage5b-v2-turbo-*` and jump straight to [Section 5: Immediate Priorities & Stage 5 Consolidation](#5-immediate-priorities--stage-5-consolidation).

The Stage 5 operator courses have a [data registry, recovery instructions, and local preflight](tools/operator_portfolio/README.md#registered-specialist-inputs). Historical specialist checkpoints and main-model promotion have independent records.

---

## 1. North Star & Non-Negotiable Constraints

Train and benchmark a **single unified LoRA adapter** on **`thinkingmachines/Inkling-2-Mini:peft:65536:free`** (Tinker free tier, `65,536`-token context ceiling) across ALL unified execution, transformation, multimodal, and continuous-numeric worlds simultaneously:
1. **Polyglot Real-OSS Execution (Bridge + `code.load` + `context.handover` + `scratch.mem`)**: 20+ languages including C, C++, Rust, Go, Java, Python, JS/TS, Bash, WASM, SQL, JQ, Prolog, Forth, OCaml, Erlang, Lean 4 (`v4.36.0`), and Dafny (`v4.11.0`), graded 100% semantically against native OS/FS/Env/HTTP/SQLite/socket captures.
2. **Stage 5 Higher-Order Program Operators (`TransformRepoEnv` + `FrontierS1Env` + `FreePseudoSpecEnv` + `StreamingScratchEnv`)**:
   - **`transpile`**: whole-package & stateful real-OSS cross-language translation (`src:// -> dst://`),
   - **`pseudo`**: real codebase ↔ `lm.pseudo/1` shared IR & `lm.pseudo/free` executable pseudocode,
   - **`specialize` & Futamura F1/F2/F3**: real-OSS partial evaluation, staging, compiler generators (`lm.mix`, Hogan, Jed Gettext, C-Mix, property-projections, speedup-gated compositional specialization),
   - **`interpreter`**: real-OSS language/DSL runtime synthesis + guest execution (`Apply`).
3. **Multimodal, Visual/UI Loops, Formal/RTL/Solver Loops**: Waves 23–52 (`VisualLoopEnv`, `WebRepoEnv`, `MeshCadEnv`, `BrowserUiLoopEnv`, `DesktopUiLoopEnv`, `FormalLoopEnv`, `RtlLoopEnv`, `SolverLoopEnv`).
4. **Hybrid External Scratch Memory (Option 4)**: Private, passive, untracked `scratch://` files in `TransformRepoEnv` + batched `scratch.mem` (`training/tinker_js/scratch_memory.py`) in Bridge, persisted across `context.handover`, excluded from task grading, with 2-phase RL reward shaping (`compute_scratch_reward_delta`: Phase 1 pass-gated encourage bonus → Phase 2 resource discipline cost).
5. **Continuous Numerical Computing (`training/tinker_num/`)**: Softly maintained via interleaved `num_every_n_steps: 2` (`>= 12/21` subtracks beating zero on Canary Gate) + soft `<|num_readout|>` prep (`tools/frontier_s3/soft_num_bridge.py`); heavier direct continuous I/O optimization deferred to a dedicated later stage.

- **Real OSS programs/assets ONLY**: never fabricate synthetic toy programs for training or evaluation.
- **100% semantic verification & honest empirical gating**: never promote a checkpoint without passing the 7/7 Mandatory Canary Gate and verified held-out benchmarks.
- **Environment**: `TINKER_API_KEY="$(tr -d '[:space:]' < "$HOME/tinker")"` (overflow account in `$HOME/tinker2`; never print/commit), `.venv-tinker/bin/python`, `PYTHONPATH=training:tools`, `OMP_NUM_THREADS=1`, `export PATH="$HOME/.local/bin:$HOME/.local/go/bin:$HOME/.nix-profile/bin:$PATH"`.
- **Scheduled timers**: ALWAYS **`<= 45 minutes` (`<= 2700s`)** for prompt-cache reasons.

---

## 2. Current Gated Champion & Active Runs

### Current 7/7 Gated Champion: `Stage 5A-v3` (`fa9e18ba`)
- **Weights**: `tinker://fa9e18ba-84c6-5c60-a56f-b947018ffb43:train:0/weights/stage17-final-000028`
- **Sampler**: `tinker://fa9e18ba-84c6-5c60-a56f-b947018ffb43:train:0/sampler_weights/stage17-final-000028`
- **Mandatory Canary Gate (`runs/eval-v17-stage5a-v3-canary-gate/canary_gate.json` — 7/7 PASS)**:
  - Pillar 1 Polyglot Bridge: **`10/16 (62.5%)`** (`PASS`)
  - Pillar 2 Base Retention: **`21/24 (87.5%)`** (`wave30b 11/12 = 91.7%`, `PASS`)
  - Pillar 4 Wave 31 Frontier: **`7/12 (58.3%)`** *(tied all-time high, `PASS`)*
  - Pillar 5 `tinker_num`: **`12/21`** (`PASS`)
  - CoT Health (36-task core): `0.0%` empty thinking, `16.7%` trunc (`6/36`), `5.6%` loops (`2/36`), **`93.3%` finished precision (`28/30`, all-time high!)**, median tokens **`2,427.5`** (pass median **`2,119.0`**).
  - AlienLangBench control (`11/50 = 22.0%`, diagnostic): loops dropped `52% -> 46%`, cap-trunc `66%` (`33/50`).
- **Zero-Overlap 62-Task Stage 5 Benchmark (`runs/eval-v17-stage5a-v3-stage5-eval/scoreboard.md`, `0` ID/workspace/message overlaps)**:
  - **`pseudo`**: **`5/16 (31.2%)`** *(all-time high; 4 passes in 620–700 tokens via `<write_file>`)*
  - **`transpile_disjoint`**: **`2/9 (22.2%)`** *(strictly repo-disjoint)*
  - **`interpreter`**: **`4/16 (25.0%)`** *(`trunc 37.5%`, `loops 25.0%`)*
  - **`specialize`**: `0/16` *(under-represented in 28-step SFT; explicitly upweighted + routed to promoted Turbo A sampler `73630a82` in Consolidation RL)*
  - **`futamura_f23`** (`5` clean): `0/5`
  - **JSON-escaping failures slashed `45% -> 3.9%`** via zero-escape `<write_file>` blocks!

### Active Detached Run
- **Stage 5 Unified Multi-Teacher OPSD Consolidation RL** (`runs/inkling-v17-stage5-joint-opsd-consolidate/`, `24` steps anchored to `fa9e18ba` with ALL P0 fixes, `<write_file>`, UTF-8 previews, full `stderr` tracebacks, Phase-2 scratch discipline, Bridge recoverable truncation, promoted Turbo A `73630a82` teacher, and ZERO quarantined Frontier/Stage 6 data). Auto-chains the **zero-overlap expanded Stage 5 benchmark** + **Mandatory 7/7 Canary Gate**.

---

## 3. Core System & Harness Upgrades Shipped (Dec 5–6)

1. **Protocol & Ergonomics Fixes (`249a626`, `d363f47`, `eef914c`, `b97f870`, `2a6b135`)**:
   - Auto-stage `required_source_copies` (`LICENSE`/`COPYING`) into `dst://` on `TransformRepoEnv.reset()` while keeping tamper/deletion integrity checks active in `_grade()`.
   - Auto-grade materialized `dst://` artifacts on turn-budget expiry (`AUTO_GRADE_ON_TURN_LIMIT = True` on `TransformRepoEnv`) whenever valid edits were applied (eliminating discarded valid solutions from `ended_on_tool_call`).
   - **Recoverable Truncation Turns** in both `LargeRepoExecLoopEnv.step(..., truncated=True)` (`eef914c`) and Bridge `runner.rollout()` (`recoverable_truncation_turns`, `2a6b135`).
   - `repo.edit` `"json_content"` support (eliminating `.ir.json` double-escaping errors) + normalized `repo.read` range aliases (`f8de53b`) + explicit parallel tool-batching discipline in `prompt_standards.py` (`b97f870`).
   - Wilson 95% confidence intervals + `--expanded` (`162`-task core / `169` with F2/F3) panel in `tools/eval-stage5-operators.py`.
2. **Hybrid External Scratch Memory (`6facd9f`, `b7e65e8`, `db80745`)**:
   - `scratch://` private untracked namespace in `TransformRepoEnv` + passive batched `scratch.mem` (`training/tinker_js/scratch_memory.py`) locally intercepted in `runner.py` with `[Scratch Memory Manifest]` handover persistence and 2-phase RL reward shaping.
3. **True Reference-Solution Teacher OPSD (`9c96138`, `ac8b84e`)**:
   - `612` strictly train-only reference outlines indexed in `runs/curriculum-v17/stage5_reference_oracles.json` (zero dev/eval overlap).
4. **Unified Frontier Environments & Causal Concurrency Grader (`effa944`, `8b74eaa`, `ac40068`, `74f69ed`, `c63f72b`, `4f91be3`)**:
   - `FrontierS1Env` (`training/tinker_multimodal/frontier_s1_env.py`), `FreePseudoSpecEnv` (`free_pseudo_spec_env.py`), `StreamingScratchEnv` (`streaming_scratch_env.py`) wired in `multi_env.py`, plus `causal_concurrency_grader.py` (`12/12` pytest).

---

## 4. Harvested Real-OSS Corpus Ready for Stage 5 Consolidation & Stage 6 *(Harvesting Frozen Until Model Beats `57e807ae`)*

Over **300+ brand-new strictly permissive, 100% live-verified, zero-leakage OSS repos** are already harvested and staged via `tools/build-stage5-consolidation-data.py`:
- **Live Interactive Futamura F2/F3**: `runs/stage5-futamura-f23-interactive/` (`22` train / `7` dev)
- **Wave 54 & Wave 55 Hard C/Bash/WASM + Concurrent/Stateful**: `runs/wave54-hard-c-bash-wasm-compressed/` (`96/24`), `runs/wave55-stateful-concurrent-cbw/` (`96/24`)
- **Stage 6 Frontier Higher-Order**: `runs/stage6-frontier-higher-order/` (`30/9`)
- **Frontier Sections 1–5**: `runs/frontier-s1-compositional-futamura/` (`28/8`), `runs/frontier-s2-executable-pseudocode/` (`52/16`), `runs/frontier-s3-unified-revival/` (`40/12` + `parallel_batch_demos.jsonl`), `runs/frontier-s4-untouched-frontiers/` (`50/15`), `runs/frontier-s5-stretch-streaming/` (`33/9` + `80` handover-segmented teachers)
- **On-Policy Data Flywheel**: `runs/stage5-onpolicy-flywheel/` (`94` masked prefix-repair continuations + `160` Encoder↔Executor co-training Apply rows)

---

## 5. Immediate Priorities & Stage 5 Consolidation

1. **DO NOT build new data harvesters** until our unified model decisively beats `57e807ae` on both the expanded Stage 5 benchmark (with Wilson 95% CIs) and the 7/7 Mandatory Canary Gate (with AlienLang trunc/loops sharply reduced).
2. **Analyze `57e807ae` post-ergonomics Stage 5 baseline** (`runs/eval-v17-stage5a-v2c-postergo-stage5-eval/scoreboard.md`) + **Turbo A & B held-out scoreboards** as they finish. Prune superseded/unpromoted Tinker `/weights/` immediately.
3. **Refresh clean distill & flywheel** via `tools/build-stage5-consolidation-data.py` and `tools/build-stage5-onpolicy-flywheel.py` using Turbo A & B's final rollouts.
4. **Launch Stage 5 Unified Multi-Teacher OPSD Consolidation** (`training/configs/inkling-v17-stage5-joint-opsd-consolidate.json`, anchored to `57e807ae`):
   - **Primary focus: eliminate truncation & repetition loops** — tighter per-turn `max_tokens: 4096–5120`, `bridge_recoverable_truncation_turns: 2`, `loop_penalty: 0.70`, `truncation_penalty: 0.65`, `stage4c_clean_antiloop_sft` + `wasm_lift_then_exec_sft` + `parallel_batch_demos` + strictly loop-free specialist distill replay, and Phase-2 scratch discipline (`scratch_cost_per_call: 0.015`).
   - Mix ~50% Stage 5/6 operators & Frontier S1–S5 routed to promoted Turbo A/B teachers + `612` Reference-Solution oracles, and ~50% Tiers 1–4 + Waves 52/54/55 + `tinker_num` (`num_every_n_steps: 2`).
5. **Promotion Gate**: Must pass **7/7 Mandatory Canary Gate** (checking AlienLang trunc/loops!) AND show a statistically clean gain on the **`--expanded` 169-task Stage 5 benchmark** before unlocking extended Stage 6 training.
