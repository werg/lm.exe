# `lm.exe` — Session Handover & Next-Stage Plan

*Updated: 2026-12-01 · Repo: `/home/werg/lm.exe` (`https://github.com/werg/lm.exe`)*

> **New session quickstart**: Read this file and [AGENTS.md](AGENTS.md), then jump straight to [Section 5: Next Steps (Stage 18)](#5-next-steps-stage-18).

The future Stage 5 operator courses have a [data registry, recovery instructions, and local preflight](tools/operator_portfolio/README.md#registered-specialist-inputs). The current input receipt covers 669 public training tasks. Historical specialist checkpoints and main-model promotion have independent records.

---

## 1. North Star & Non-Negotiable Constraints

Train and benchmark a **single unified LoRA adapter** on **`thinkingmachines/Inkling-2-Mini:peft:65536:free`** (strictly free Tinker tier, `65,536`-token context ceiling) across ALL 4 capability worlds simultaneously:
1. **20-Language Real-OSS Polyglot & Formal Execution**: 18 core languages + **Lean 4 (`v4.36.0`)** & **Dafny (`v4.11.0`)**, with real native stdlib/OS side-effect capture (`strace -f` + `_RecordingHttpProxy`), multi-file `code.load`, parallel tool calls, `context.handover`, natural-language `spec_to_exec`, and native compiler-verified proof/contract repair (Wave 22C).
2. **Multimodal Vision + HTML/SVG + Multi-File Stateful Web + Code Un-Minification**: Waves 23 / 23B / 23C (`image -> SVG/color-SVG`, `image -> HTML/rich-HTML`, 4-file stateful SPAs over `http.server` + Chromium DOM tests, visual bug fixing, a11y/ARIA, XSS sanitization, interactive widgets, `terser`/Acorn effectful un-minification, color-grade recovery, visual diff, design tokens, chart-to-JSON).
3. **3D Modeling, Native `trimesh`/`manifold3d`/`shapely` CAD, & Live Multi-Turn Visual-Feedback Loops**: Waves 24 / 24B / 25 (`image -> 3D CAD/SDF`, 3D editing, mesh script ops, 3D pose from image, SVG-to-3D extrude, native `trimesh` + `manifold3d` boolean CSG / mesh repair / `shapely` extrusion, and live multi-turn `VisualLoopEnv` with `render_svg`/`render_html`/`render_3d`/`render_pose` returning `TARGET | CANDIDATE | 3x DIFF` PNGs).
4. **Unified Differentiable Continuous Numerical Computing (`training/tinker_num/`)**: Exact Log-Odds Cancellation Head using **17 pure `<|unused_*|>` shared unembedding IDs** (`SAFE_UNUSED_SPECIAL_IDS[25:42]`, zero non-unused vocab touch, 1-prefill readout for arbitrary `num_slots` up to 20 slots = 320 continuous floats!), `1.00` token/float `q10(...)` scalar input codec, autonomous `<|num_readout|>` trigger protocol, and Tracks 0 & A–F (linear/QP `n=24..48` + iterative refinement, ODEBench Chebyshev, 2DGS/DCT/affine warp, real-data ML, weight-space programming, and real OSS-mesh 3D pose/SDF/`3dgs`/`3dgs_hd`).

- **Real OSS programs/assets ONLY**: never fabricate synthetic toy programs for training or evaluation.
- **100% semantic verification**: flat semantic values, real final OS world state, Chrome SSIM/IoU/DOM execution, real `lean`/`dafny` verifiers, `trimesh`/`manifold3d` geometry invariants, mathematical/physics/ML residuals.
- **Tinker API key**: `TINKER_API_KEY="$(tr -d '[:space:]' < "$HOME/tinker")"` (never print, log, or commit).
- **Python env**: `.venv-tinker/bin/python` with `PYTHONPATH=training` and `OMP_NUM_THREADS=1`.
- **Scheduled timers**: ALWAYS **`<= 45 minutes` (`<= 2700s`)** for prompt-cache reasons.

---

## 2. Unified Multi-Domain Benchmark Leaderboard (All Frozen Real-OSS Suites)

| Frozen Real-OSS Benchmark | `Stage16A-SFT50` | `Stage17-v3 Final` (`90` SFT+Num) | **`Stage17B-RL40 Final`** (`40` GRPO RL) | Key Highlights |
|---|---:|---:|---:|---|
| **`RealPolyglotBench v2`** (`150`, 15 langs) | **`63.3%`** (`95/150`) | `61.3%` (`92/150`) | **`62.0%` (`93/150`)** | **`wasm 20%`** ★ (2× Stage16A!), `jq`/`sql` **`100%`**, `java` `90%`, `zig` `70%`, `tok/ok 9,796 → 8,560`, `0` malformed |
| **`FormalExecBench v1` full** (`24`) | **`79.2%`** (`19/24`) | `62.5%` (`15/24`) | **`62.5%` (`15/24`)** | Lean 4 `58.3% → 66.7%`, `tok/ok 9,475 → 8,872`, `0` truncations / `0` malformed |
| **`FormalExecBench` spec-to-exec** (`16`) | `31.25%` (`5/16`) | **`50.0%` (`8/16`)** ★ | `37.5%` (`6/16`) | Stage 17 v3: **`+18.75 pts`** vs Stage16A (Dafny **`75.0%`**) |
| **Wave 22C Native Proof-Repair** (`20`) | — | **`65.0%` (`13/20`)** | **`65.0%` (`13/20`)** ★ | Dafny **`80.0%` (`8/10`)** ★, Lean 4 `50–60%`, mean tok `6,265 → 5,227` (zero `sorry`/`assume`) |
| **`WebVisionBench v1`** (`143`, 13 tracks) | `55.2%` (`0.822`) | `56.6%` (`81/143`) | **`58.0%` (`83/143`)** ★ | **6 tracks at `100%`** (`a11y`, `widget`, `bugfix`, `xss`, `chart-to-json`, `unminify-html-css`); `image-to-html` **`41.7%`** ★ |
| **`3DModelBench v1`** (`102`, 6 tracks) | `52.0%` (`0.774`) | **`57.8%` (`59/102`, `0.803`)** ★ | `55.9%` (`57/102`, `0.794`) | `mesh-ops`/`model-edit` **`100%`**, `cad` `75%` (`0.856`), `sdf` **`40%`**, **first `3d-pose` pass** (`6.25%`), `2,898` tok |
| **Wave 24B Native `trimesh`/`manifold3d`** (`38`) | — | **`28.9%` (`0.537`)** | **`28.9%` (`0.515`)** | `native-trimesh-boolean-csg`: **`71.4%` (`mean_score 0.971`)** at `656` tok; `shapely-extrude` `mean_ssim 0.996` |
| **Wave 25 Live `VisualLoopEnv`** (`40`, 4 turns) | — | `0.446` (`87.5%` tool) | **`0.467` (`95.0%` tool)** ★ | **`100%` tool use** on 3D/Pose/SVG; `3d` **`20% → 30%`** (+10 pts multi-turn pass), `pose` best **`0.706`**, `svg` best **`0.571`** |
| **`tinker_num` 1-Prefill Multi-Slot** (`92/92`) | `2dgs 0.370`, `3dgs_hd 0.403` | `2dgs 0.599`, `3dgs_hd 0.485` | **`2dgs 0.634`, `3dgs_hd 0.490`** ★ | 17 pure `<|unused_*|>` shared IDs; 1-prefill for 320-float / 20-tok `3dgs_hd`; `wsp_lora` MSE `142.8 → 25.45` (`5.6×`) |

### Active Checkpoints on Tinker (`19.21 GB / 100 GB` — ultra-clean!)
- **`Stage17B-RL40 Final`** *(best overall unified multimodal + RL + continuous numeric)*:
  `tinker://9fda88fe-e7f2-504c-b179-f0935b725511:train:0/{weights,sampler_weights}/stage17b-rl-final-000040`
- **`Stage17-v3 Final`** *(best unified SFT baseline: 3DModelBench `57.8%`, formal-spec `50.0%`)*:
  `tinker://40f95ae2-6538-5100-b88a-56880baf63f2:train:0/{weights,sampler_weights}/stage17-final-000090`
- **`Stage16A-SFT50`** *(pure code-exec anchor)*:
  `tinker://9779a2f8-11c2-5cb5-9eb8-70637a0534fe:train:0/{weights,sampler_weights}/sft-final-000050`
- **`Stage15B-RL60`** *(sampler reference)*:
  `tinker://04caaddc-17b9-5a3e-a6ff-56a88f65c726:train:0/sampler_weights/rl-000060`

---

## 3. All 6 Expansion Pillars Shipped & Verified

1. **Unified Stage 17 SFT+Num & Stage 17B Multi-Domain GRPO RL (`training/tinker_js/multimodal_stage17.py`, `stage17b_unified_rl.py`)**:
   - Safe pure-`<|unused_*|>` shared 17-ID Log-Odds Head (`SAFE_UNUSED_SPECIAL_IDS[25:42]`), `1.00` tok/float `q10(...)` scalar input codec (`scalar_token_codec.py`), real-data visual/spectral readback calibration (`track_0_calibration.py`), autonomous `<|num_readout|>` trigger protocol (`autonomous_protocol.py`), split-TmlV0 thinking/text parser (`extract_tml_thinking_and_text`), and standalone evaluators (`tools/eval-tinker-num.py`, `tools/eval-visual-loop.py`).
2. **Wave 25 Live Multi-Turn Visual-Feedback Tool Loop (`training/tinker_multimodal/visual_loop.py`)**:
   - `120` train (`20` OSS repos) + `40` disjoint eval (`10` OSS repos) with live `render_svg`, `render_html`, `render_3d`, `render_pose` returning `TARGET | CANDIDATE | 3x DIFF` PNG observations.
3. **Scaled Real-Data `tinker_num` (`track_a_linalg_qp.py`, `track_f_3d.py`)**:
   - Multi-slot real empirical `n=24..48` SPD systems + 2-step iterative residual refinement (`x0, r0 -> Δx`); 100% real Wave 24 OSS `.obj` meshes (`32` train / `26` eval) + `3dgs_hd` (`32` Gaussians = `320` floats = `20` tokens in 1 prefill).
4. **Wave 24B Native `trimesh`/`manifold3d`/`shapely` CAD (`tools/wave24b_native_3d.py`)**:
   - `96` train + `38` disjoint eval (`native-trimesh-boolean-csg`, `native-mesh-repair-export`, `native-svg-shapely-extrude`), fixed sandbox exception builtins (`6f2797f`).
5. **Wave 23C Multi-File Stateful Web Apps (`tools/wave23c_multifile_web.py`)**:
   - `72` train + `28` disjoint eval (`index.html`/`styles.css`/`api.js`/`app.js` verified over ephemeral `http.server` in headless Chromium; note eval requires `--max-tokens 16384`).
6. **Wave 22C Native Lean 4 / Dafny 4 Proof-Repair (`tools/wave22c_formal_native.py`)**:
   - `48` train + `20` disjoint eval verified natively by `lean v4.36.0` and `dafny verify 4.11.0` with 100% `sorry`/`assume`/spec-tamper rejection.

---

## 4. Key Lessons Learned (Preserve for Stage 18!)

- **Never exceed `sft_lr` with `num_lr` on shared `attn/mlp` LoRA**: Stage 17 v2 (`num_lr = 1.5e-5 = 2.5× sft_lr`, `28.8%` core replay, `150` steps) caused `<|content_thinking|>` runaway loops starting between steps 50 and 75. Switching to **`shared_candidate_ids: true` (17 pure `<|unused_*|>` IDs)**, **`54.5%` `stage16a_core_replay`**, **`num_lr <= sft_lr` (`5e-6`)**, and **`num_grad_clip_norm = 0.25`** completely cured it!
- **`shared_candidate_ids: true` unlocks multi-slot transfer + 1-prefill**: Reusing the same 17 `<|unused_*|>` unembed rows across all slots (differentiated by distinct `<|unused_*|>` input markers) immediately boosted all multi-slot tracks (`2dgs 0.538 → 0.634`, `3dgs_hd 0.452 → 0.490`) and stays under Tinker's `distinct target_prompt_logprobs <= 20` limit in ONE prefill!
- **Split TmlV0 `<|content_thinking|><|end_message|><|message_model|><|content_text|>`**: Always parse responses with `extract_tml_thinking_and_text()` (Tinker's `TmlV0Renderer.parse_response` returns `ok=malformed` on split message blocks).

---

## 5. Next Steps (Stage 18)

1. **Compact Wave 23C 4-File Web Responses & Add to RL**: Serve the real OSS CSS framework as static `vendor.css` so the model emits compact `index.html`/`styles.css`/`api.js`/`app.js` (`~2–3K` tokens instead of `10.3K`), rebuild Wave 23C train/eval, and add Wave 23C into Stage 18 RL.
2. **Fix Remaining Wave 24B Bottlenecks**:
   - `native-mesh-repair-export`: add explicit `trimesh 5.2.2` in-place API hints (`merge_vertices()` returns `None`, `trimesh.repair.fill_holes(mesh)` returns `bool`) to training/eval prompts and run targeted RL.
   - `native-svg-shapely-extrude`: already achieving `mean_ssim = 0.996 / mean_iou = 0.998`; calibrate `vol_ok` tolerance or give exact stroke-buffer cap/join convention in prompt.
3. **Stage 18 Full Joint Bridge + Multimodal + VisualLoop + `tinker_num` RL**:
   - Add live `Bridge` 20-language + formal `spec_to_exec` GRPO rollouts directly alongside `Stage 17B`'s multimodal/visual-loop/`tinker_num` GRPO (replacing pure SFT replay anchor with active `Bridge` RL + replay) to push `RealPolyglotBench v2` past **`68%+`**, `FormalExecBench` back to **`80%+`**, `formal-spec-bench` past **`65%+`**, `WebVisionBench v1` past **`65%+`**, and `3DModelBench v1` past **`65%+`**!
4. **Evaluate `SpecExecBench v2` (`208` tasks)** on `Stage17B-RL40 Final` vs `Stage16A-SFT50` (`26.0%`) as the baseline before Stage 18.
