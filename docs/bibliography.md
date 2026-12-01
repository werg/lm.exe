# `lm.exe` Related Work, Bibliography, & Actionable Lessons

BibTeX database: [references.bib](file:///home/werg/lm.exe/docs/references.bib)

---

## 1. Position Relative to Closest Prior Work

| Work | Venue / Year | Supervision Target | Reasoning Supervision | Scope / Languages | Execution Mode |
|---|---|---|---|---|---|
| **StepCodeReasoner** (`wang2026stepcodereasoner`) | ICML 2026 (`arXiv:2605.11922`) | Artificially injected `print()` checkpoint outputs | Unconstrained between checkpoints; **Bi-Level / Dual-Granularity GRPO (`DG-GRPO`)** | Python single-function benchmarks (CRUXEval, LiveCodeBench, REval) | Pure output/trace prediction |
| **SYREN** (`ferreira2025syren`) | PLDI 2025 (`arXiv:2504.14480`) | Naturally occurring side-effecting calls only (pure ops unobserved) | Symbolic SyGuS + program rewrites (no LLM) | Short API / syscall-composing scripts | Symbolic synthesis |
| **PyINE** (`stcharles2026pyine`) | arXiv Oct 2026 (`arXiv:2610.04737`) | Instrumented Python outcomes, exceptions, side effects, & counterfactual cues | Outcome RL + oversight probes/judges | Python (~1M traces, 500K code variants) | Oversight & shortcut-vulnerability benchmark |
| **NExT** (`ni2024next`) | ICML 2024 (`arXiv:2404.14662`) | Inline line-by-line variable traces + program repair | Weak-supervision CoT self-training | Python / repair | Trace-imitation SFT |
| **CWM** (`fair2025cwm`) | Meta FAIR 2025 | Python execution traces + Bash environment trajectories | Trace pretraining/mid-training + RL | Python + Bash world modeling | Open-weights 32B code world model |
| **CRUXEval / CRUXEval-X / REval** | ICML 2024 / 2025 / ICSE 2025 | Compact pure function I/O & intermediate state queries | Evaluation benchmarks only | Python (`1` lang) / `19` langs (translated snippets) | Eval only (no stateful OS/network/DB/multi-file OSS) |
| **`lm.exe` (Ours)** | Pre-release | **Naturally occurring causal side effects (`fs`, `http`, `env`, `kv`, `db`), multi-turn tool/compiler/waveform/visual-diff feedback, & differentiable continuous outputs (`tinker_num`)** — **zero artificial `print()` injection** | **Unconstrained `<\|content_thinking\|>` between observable events; warm-start SFT + Difficulty-Weighted Specialist RL + Verified Distillation** | **20+ real multi-file OSS languages + compiled `WASM`/`x86-64` + `Lean 4`/`Dafny 4` + `Z3`/`Clingo` + `Verilog` RTL + `GLSL` WebGL2 + 2D/3D CAD/Pose + Spectral DSP/`ffmpeg` + continuous floats** | **Unified single LoRA adapter** executing & reasoning across real OSS worlds |

---

## 2. Where `lm.exe` Already Goes Further

1. **Zero artificial source instrumentation**: Unlike `StepCodeReasoner` (which rewrites Python ASTs to inject `print()` statements) and `PyINE` (instrumented Python interpreter), `lm.exe` supervises **only genuine, naturally occurring observable semantics** — real POSIX/HTTP/KV/SQLite side effects, real compiler errors (`lean`, `dafny`), real solver cores (`z3`, `clingo`), real cycle-accurate VCD waveforms (`iverilog`/`vvp`), and real rendered pixels (`Chrome`/`WebGL2`/`trimesh`).
2. **Real multi-file OSS repos & messy stateful I/O vs. isolated snippets**: Rather than compact 10-line pure Python functions (`CRUXEval`, `StepCodeReasoner`, `PyINE`), `lm.exe` harvests real multi-file OSS repositories (up to 49 files / 238 KB) with causal HTTP retries, filesystem mutations, database transactions/triggers, and compiled binaries.
3. **True cross-paradigm unification in one adapter**: Bridges imperative/functional execution, compiled stack/register ISAs (`WASM`, `x86-64`), declarative constraint/logic solving (`Z3`, `Clingo`), cycle-accurate parallel hardware (`Verilog`), SIMT GPU shaders (`GLSL`), visual-feedback 2D/3D CAD/Web loops, and exact differentiable continuous vector readouts (`tinker_num`).

---

## 3. Concrete Lessons to Adopt from These Papers into `lm.exe`

### Lesson 1: Dual-Granularity / Stepwise Per-Turn Credit Assignment (`DG-GRPO` from `StepCodeReasoner`)
- **Evidence**: `StepCodeReasoner` gained **`+8.1%`** (`77.7% -> 85.8%`) simply by upgrading outcome-only GRPO to **Bi-Level / Dual-Granularity GRPO** (assigning intra-trajectory credit to intermediate checkpoints alongside inter-trajectory group normalization).
- **Current gap in `lm.exe`**: [stage17b_unified_rl.py](file:///home/werg/lm.exe/training/tinker_js/stage17b_unified_rl.py) currently spreads one final scalar advantage uniformly across every turn (`per_turn_adv = adv / len(samples)`). When a rollout nails Turns 1–4 (matching 4 real OS side effects or raising `VisualLoopEnv` SSIM from `0.55 -> 0.88`) and slips on Turn 5, Turns 1–4 currently get punished with negative advantage!
- **Actionable upgrade**: Compute **turn-localized advantage** combining:
  - *Inter-trajectory final advantage* $A_{\text{final}}$ (group-normalized), PLUS
  - *Intra-trajectory stepwise delta credit* $A_{\text{step}, t}$:
    - In **Bridge execution**: `+` credit for each turn whose external side-effect call matches the causal oracle prefix; localized `-` credit on the exact turn that issues an `incorrect-external-request`, `malformed-action`, or wrong final completion.
    - In **Multi-turn envs (`VisualLoopEnv`, `FormalLoopEnv`, `SolverLoopEnv`, `RtlLoopEnv`, `WebRepoEnv`, `MeshCadEnv`, `ShaderLoopEnv`, `DspLoopEnv`)**: per-turn score lift $\Delta s_t = s_t - s_{t-1}$ (rewarding monotonic progress and directly penalizing Turn-4 overshoot without punishing earlier productive turns!).

### Lesson 2: Counterfactual / Misleading-Cue Anti-Shortcut Evaluation (`PyINE`)
- **Evidence**: St-Charles, Bengio et al. (`PyINE`) proved that execution-RL models still quietly fall back to surface shortcuts (misleading docstrings, comments, or function names that contradict the actual code), and aggregate benchmark averages hide these failures.
- **Connection to `lm.exe`**: We already observed this exact failure mode on mutated real-OSS repos (e.g., `pallets/cachelib` `--mut-L47`, where the docstring described `>` while the mutated code executed `<`).
- **Actionable upgrade**: Build a dedicated **Counterfactual Cue Stress Eval & Training Slice** (pairing identical real-OSS executions with deceptive docstrings/comments/renamed identifiers across multiple languages) and report both clean accuracy and counterfactual-cue accuracy in our paper.

### Lesson 3: Natural Function-Boundary Return Checkpoints for Pure-Compute Bottlenecks (`SYREN` + `StepCodeReasoner`)
- **Evidence**: `StepCodeReasoner`'s ablation shows stepwise RL *without* SFT (`74.0%`) beats SFT-only (`70.0%`), and SFT + stepwise RL reaches `85.8%`, because intermediate checkpoints densify sparse reward without dictating internal reasoning.
- **Actionable upgrade**: On pure-compute low-side-effect bottlenecks (`WASM`, `x86-64 -O2`, `lua-sha1`, `cpp`), allow optional **natural function-boundary return checkpoints** (`RETURN fn(args) -> val` captured natively via `gdb`/WASM harness without modifying source code) + prefix/edit-distance partial rewards so the model gets dense signal *and* stays free to discover algebraic/loop shortcuts rather than burning 10k tokens simulating every instruction.

### Lesson 4: Clean Paper Ablation Matrix
To make our paper's empirical claims airtight against `StepCodeReasoner` and `PyINE`, record a crisp 4-row ablation on identical held-out benchmarks:
1. **Base model** (`Inkling-2-Mini`)
2. **Unified SFT only** (`Stage 17 v3`)
3. **SFT + Outcome-Only Unified GRPO** (`Stage 17B-RL40` / `Stage 18 Full-Stack`)
4. **SFT + Dual-Granularity Stepwise Cluster-Specialist RL + Verified Distillation** (`Stage 18+` with `DG-GRPO` + `DifficultyWeightedSampler` + `Wave 26–28`)
