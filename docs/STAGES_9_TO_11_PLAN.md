# Futamura-26B (`lm.exe`) — Stages 8B → 9 → 10 → 11 Master Stretch Plan

> **Goal:** Push **Futamura-26B** (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, unified rank-32 LoRA) past current bottlenecks (`48.8%` overall across the 168-task held-out frontier scoreboard; `85.0%` on numerical; `20–23%` on Futamura F2/F3, specialization, disjoint transpilation, and native interpreters; `22%` on unseen `AlienLangBench`) toward **`70–85%+` held-out mastery** across all operators while preserving **`0.0%` empty CoT**, **`<= 12%` loops**, **`< 2,000` median pass tokens**, continuous **`tinker_num` (`16–21/21`)**, and continuously feeding verified + clean imperfect trajectories into **`~/chunky`** (`gdrive:chunky-lm-exe-transfer/`).

---

## 1. Non-Negotiable Release, Safety & Resource Guardrails

Every stage (8B, 9, 10, 11) enforces the exact same invariant loop:

1. **Real Permissive OSS Only (`0` synthetic toys, `0` eval leaks):**
   - Every new mining wave harvests unique pinned-SHA permissive OSS repositories (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Unlicense`, `Zlib`), verified by global zero-leakage scans against ALL `runs/*` pools, `100%` `GOLD PASS`, and `100%` `NEG REJECT` through the live runtime/verifiers.
   - Temporary git clones are purged immediately after each repository (keeping `/` well above `35 GiB` free).
2. **Hard Kernel RAM Guardrails (Zero OOM Risk):**
   - All RL trainers & evals run inside `systemd-run --user --scope -p MemoryHigh=3G -p MemoryMax=4.5G` with `oom_score_adj=+500`, `MALLOC_ARENA_MAX=2`, `OMP_NUM_THREADS=1`, lazy `tinker_num` datum preparation, `gc.collect() + malloc_trim(0)` per step, `concurrency: 3`, and `checkpoint_every: 1`.
   - Local CPU miners run strictly sequentially (`--workers 1`, single-threaded compilers) inside `systemd-run --user --scope -p MemoryHigh=2G -p MemoryMax=3G` (never run two miners simultaneously).
3. **Zero-Loop `<thinking>`-Unpacked SFT Discipline:**
   - Never polish on raw `distill_trajectories.jsonl` or legacy `stage4c` pools.
   - Always pass fresh distill pools through `tools/filter-zero-loop-sft.py --max-top-line 3 --max-chars 10000` (unpacking structured `[{"type": "thinking", ...}]` blocks) before Zero-Loop Champion Polish.
4. **Mandatory 9/9 Canary Gate v2 → Continuous Publish → Chunky Sync:**
   - Only a checkpoint clearing **all 9/9 Canary Gate v2 checks** AND advancing held-out evals may overwrite `https://huggingface.co/gabrielpickard/futamura-26b` and publish on Tinker via `tools/publish-champion-release.py`.
   - Every published champion triggers an updated [README.md](file:///home/werg/lm.exe/README.md) + HF model card (with training `weights` URI first and public `sampler_weights` URI second for `tinker checkpoint push-hf`) and a refreshed Chunky bundle (manifest-last 3-pass `rclone copy` to `gdrive:chunky-lm-exe-transfer/`).

---

## 2. Stage-by-Stage Execution Blueprint

### Stage 8B — Frontier Stretch Completion & Zero-Loop Champion Polish *(Active Now)*
- **Status:** `lm-exe-stage8b-rl.scope` running Steps `9–24/24` (`training/configs/inkling-v17-stage8b-frontier-stretch-rl.json`).
- **End-of-Stage Automation (`tools/prepare-next-stage.py --stage stage8b`):**
  1. Run mandatory **Canary Gate v2** + **180-task Operator Scoreboard** (including `stage8b_wave8_frontier_stretch` + newly aligned single-turn `<state_note>` eval support).
  2. Filter `runs/inkling-v17-stage8b-frontier-stretch-rl/distill_trajectories.jsonl` via `tools/filter-zero-loop-sft.py --max-top-line 3 --max-chars 10000` → `runs/stage8b-ultra-concise-pools/stage8b_distill_uc.jsonl`.
  3. Run **Stage 8B Zero-Loop Champion Polish** (`6–8` steps, `lr=2.0e-6`, `num_lr=1.5e-5`, `z=0`-normalized `tinker_num`, `training/configs/inkling-v17-stage8b-champion-polish.json`).
  4. Verify **9/9 Canary Gate v2 PASS** → publish via `tools/publish-champion-release.py` (Tinker + HF overwrite + Chunky Drive sync).

---

### Stage 9 — Hard-Frontier `Pass@k=0%` Breakthrough (Wave 9 + Stage 8B Flywheel)
- **Target Weakspots:**
  - `stage8a_wave5b_frontier`: `16.7% → 50%+` (`interval_roots_ad`, stiff/symplectic PDEs, sparse eigen/SVD, MCMC/SMC)
  - `futamura_f23`: `20.0% → 55%+` & `specialize`: `21.9% → 45%+` & `transpile_disjoint`: `11% → 40%+`
  - `interpreter`: `22.9% → 50%+` & `wasm_lazy_multifunc_bridge`: `0% → 40%+`
  - `deep_causal_state_note` / `compact_state_note`: `0% → 45%+`
- **Data Additions:**
  - **Wave 9 (`runs/stage9-wave9-hard-frontier/`, `40` new OSS repos: `28` train / `12` dev, mining now):**
    - **9A (`10`)**: Unhinted interval/AD root-finding, stiff/symplectic ODE-PDE, sparse eigen/SVD & MCMC/SMC (`NumericalOptLoopEnv`).
    - **9B (`10`)**: Futamura F2/F3 partial evaluation, binding-time specialization & disjoint cross-language transpilation (`TransformRepoEnv`).
    - **9C (`10`)**: Multi-file native interpreters, stripped/lazy WASM multi-func bridge & `coro.*` host callbacks (`ReactiveSession`).
    - **9D (`10`)**: Deep causal `<state_note>` & multi-window OOC `context.handover` tasks (`dispatch_unified_verifier`).
  - **Fresh `Pass@k=0%` Prefix-Repair Flywheel (`runs/stage9-onpolicy-prefix-repair/prefix_repair_ll.jsonl`, `<= 800` rows):**
    - Rebuilt by `tools/build-onpolicy-prefix-repair-ll.py` ingesting ALL 24 steps of Stage 8B RL rollouts (`Pass@k=0%` groups strictly prioritized first, `max_top_line <= 4` tails, `0` eval leaks).
- **Harness Upgrade Shipped:**
  - Exact single-turn `<state_note>` multi-segment continuation parity in `tools/eval-stage5-operators.py` (`--allow-state-note`, default ON) matching `stage17b_unified_rl.py`.
- **Training Recipe:**
  - `training/configs/inkling-v17-stage9-hard-frontier-rl.json` (`24` steps, `rl_lr=5.5e-6`, `opsd_coef=0.32`, `num_lr=1.2e-5`, `loop_penalty=0.90`, `single_allow_state_note=true`, Wave 9 `repeat=14`, Wave 8 `repeat=8`, Stage 9 prefix-repair `repeat=5`)
  - Followed by `training/configs/inkling-v17-stage9-champion-polish.json` (`6` steps ultra-concise zero-loop polish including `stage9_distill_uc.jsonl`) → **9/9 Canary Gate v2 → Publish & Chunky Sync**.

---

### Stage 10 — Deep Compositional Systems, Nested `coro.*` Orchestration & Mega-Repo Self-Specialization (Wave 10)
- **Target Stretches:**
  - Push horizon, repo size (`50–200+` files), and multi-subagent compositional coupling well past Stage 9.
  - Directly mirror Chunky's `EmbeddedHarnessEngine` (`coro.spawn` / `coro.fork` / `coro.resume` / `coro.yield` / `coro.close`) across live multi-subsystem worlds.
- **Harness Upgrades Shipped:**
  - **Nested `CoroutineHost` Lineage (`training/tinker_multilang/coro_host.py`)**: full ancestor `parentId` chain resolution for 2–4 level `coro.fork`/`coro.spawn` subagent trees, `kbFamily` fallback, `depth`/`children` tracking, and read-only `coro.list` inspection.
  - Chained multi-window `context.handover` (`handover_pressure_tokens: 4096`, `bridge_reactive_max_turns: 112`) for 2–3 window OOC mega-repos.
- **Data Additions — Wave 10 (`runs/stage10-wave10-compositional-coro/`, `42` new OSS repos: `30` train / `12` dev, mined during Stage 9 RL):**
  - **10A (`14`)**: Nested 3–4 subagent `coro.spawn`/`coro.fork` pipelines driving live SQLite + FS + HTTP + Browser DOM + `proc.exec` (`ReactiveSession`).
  - **10B (`14`)**: Mega-repo (`50–200+` files, chained 2–3 window `context.handover`) cross-language porting, multi-module refactoring & Futamura F2/F3 self-specialization (`TransformRepoEnv` / `ReactiveSession`).
  - **10C (`14`)**: Coupled multi-physics / 3D CAD + formal-proof & RTL co-verification (Lean 4 / Dafny / Z3 / Verilator + visual-diff + numerical convergence loops).
  - **Fresh `Pass@k=0%` Prefix-Repair Flywheel** rebuilt from Stage 9 RL rollouts (`runs/stage10-onpolicy-prefix-repair/prefix_repair_ll.jsonl`).
- **Training Recipe:**
  - `training/configs/inkling-v17-stage10-compositional-coro-rl.json` (`24` steps, `rl_lr=5.0e-6`, `vloop_max_turns=32`, `bridge_reactive_max_turns=112`, `state_note_max_segments=8`, Wave 10 `repeat=14`, Wave 9 `repeat=8`)
  - Followed by Stage 10 Zero-Loop Champion Polish (`6` steps) → **9/9 Canary Gate v2 → Publish & Chunky Sync**.

---

### Stage 11 — Extreme Stretch, Zero-Shot Unseen Languages, Adversarial Chaos & Distillation-Ready Conciseness (Wave 11)
- **Target Stretches:**
  - **`AlienLangBench` OOD zero-shot transfer**: `22% → 40%+` via diverse non-mainstream real-OSS language specs/interpreters + compact `<state_note>` discipline.
  - **Adversarial & chaotic real-world I/O**: concurrent multi-fault HTTP/TCP/DB rollback/retry, stripped `-O3 -flto` C/Rust/Go/WASM binaries, ill-conditioned / ULP-extreme numerical problems.
  - **Continuous `tinker_num` high-DOF push (`18–21/21` beating `z=0`)**: dedicated pressure on `linear_system 48D`, `box_qp`, `3dgs_hd`, `ode_cheb` via `z=0`-normalized loss + stepped `num_lr` schedule (`1.8e-5` RL → `1.4e-5` polish).
  - **Distillation-Ready Conciseness**: tighten `concise_bonus=0.28`, `loop_penalty=0.95`, target `< 1,900` median pass tokens & `< 8%` loop rate to maximize downstream Chunky recurrent-planner speed.
- **Data Additions — Wave 11 (`runs/stage11-wave11-extreme-stretch/`, `42` new OSS repos: `30` train / `12` dev, mined during Stage 10 RL):**
  - **11A (`14`)**: Unseen / non-mainstream real-OSS language specs, esoteric/functional/logic VMs & spec-to-exec interpreters (`single_train` / `bridge_train`).
  - **11B (`14`)**: Chaotic multi-fault I/O & stripped `-O3 -flto` multi-arch/WASM binaries (`bridge_train` / `vloop_train`).
  - **11C (`14`)**: Ill-conditioned / high-DOF unhinted numerical optimization & multi-stage differentiable-compute E2E pipelines (`vloop_train`, `NumericalOptLoopEnv`).
  - **Fresh `Pass@k=0%` Prefix-Repair Flywheel** rebuilt from Stage 10 RL rollouts (`runs/stage11-onpolicy-prefix-repair/prefix_repair_ll.jsonl`).
- **Capacity Decision Gate (Pre-Stage 11):**
  - Default config targets free `thinkingmachines/Inkling-2-Mini:peft:65536:free` for direct continuity; optionally switch `"model"` to `thinkingmachines/Inkling-2-Mini:peft:262144` (262K context for mega-repos) or `thinkingmachines/Inkling-2-Small` if approved before Stage 11 launch.
- **Training Recipe:**
  - `training/configs/inkling-v17-stage11-extreme-stretch-rl.json` (`24` steps, `rl_lr=4.5e-6`, `num_lr=1.6e-5`, `num_every_n_steps=1`, `concise_bonus=0.28`, `loop_penalty=0.95`, Wave 11 `repeat=14`, Wave 10 `repeat=8`, Wave 9 `repeat=6`)
  - Followed by final Stage 11 Zero-Loop Champion Polish (`8` steps, `max_top_line <= 3`, `<= 9k` chars) → **9/9 Canary Gate v2 + full 450+ task benchmark → Public HF/Tinker Release + Final Chunky Drive Bundle Sync**.
