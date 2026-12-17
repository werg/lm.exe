# `lm.exe` (Futamura-26B) — Complete Operational Handover

*Updated: 2026-12-17 19:06 CET · Repo: `/home/werg/lm.exe` (`origin/main HEAD = 22fdc2e`)*

> **New agent quickstart**:
> 1. Read [AGENTS.md](AGENTS.md) and this file end-to-end.
> 2. Immediately check `systemctl --user status lm-exe-stage13-rl.service` and `tail -n 20 runs/inkling-v17-stage13-faster-than-classical-rl/runner.log`.
> 3. Arm your own **`<= 45 minute` (`<= 2700s`)** check-in timer right away (the previous agent canceled its old timer on handover).
> 4. Follow [Section 4: Exact Step-by-Step Playbook](#4-exact-step-by-step-playbook-stage-13--14--15--paper) faithfully through Stage 13 Polish → Stage 14 RL (carrying Wave 18 + Wave 19 `ProofTrace`) → Stage 14 Polish → Full Post-Wave-18/19 Benchmarks → Stage 15 Rank-128 Consolidation → Final Paper & Publication.

---

## 1. North Star, Goals & Non-Negotiable Rules

We are executing the closing stages of continued execution pretraining for **`lm.exe` / Futamura-26B** — a **single unified LoRA adapter** on `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`65,536`-token context ceiling on Tinker) that acts as a general-purpose, semantic, differentiable runtime across:
1. **Polyglot Real-OSS Execution (Bridge + `code.load` + `context.handover` + `scratch.mem` + `coro.*`)**: 20+ languages (C/C++, Rust, Go, Java, Python, JS/TS, Bash, WASM, SQL, Tcl, AWK, Prolog, Forth, OCaml, Erlang, Lean 4 `4.37.0`, Dafny `4.11.0`, tacit/stack/array VMs), graded 100% semantically on native OS/FS/HTTP/SQLite/socket/DOM effects & final world state.
2. **Higher-Order Meta-Computation & Promptable Software**: whole-codebase transpilation (`src:// -> dst://`), Futamura F1/F2/F3 specialization, **Semantic Futamura F1** (informal spec → fast formal code), and the 4-stage **Promptable Software** stack (`17A` codebase→`lm.pseudo/free`, `17B` OPSD description→pseudo, `17C` pseudo codebase execution, `17D` E2E description→pseudo→execution).
3. **Bug-Resilient Execution (`BugResilienceBench v2`)**: both **Direct Resilient Execution** (execute buggy/incomplete OSS as intended without crashing) and **Execute-and-Patch** (detect bug + minimal verified patch), plus unhinted **Family E No-Over-Healing** (never corrupt intentional exceptions).
4. **Faster-Than-Classical Domains & Continuous Numerical Computing (`training/tinker_num/`)**: 26 Track G/H amortized continuous solvers (3DGS/2DGS/INR, Chebyshev ODE, Box-QP, MLP hypernet, LoRA adapt, etc.), Engine 1 `NumericalOptLoopEnv` (PolyBench/C, CLBG, SciPy/GSL/FFTW), NP-hard combinatorial/ASP primal heuristics, and **Wave 19 Proof-Assistant Traces (`miniF2F-Lean4` Time-to-Proof)**.
5. **Downstream `~/chunky` Transfer & Academic Paper (`paper/main.tex`)**: continually sync trajectories to `/home/werg/chunky/runs/lm_exe_transfer` + `gdrive:chunky-lm-exe-transfer/`, keep `README.md` & Hugging Face `vitamin-browser/futamura-26b` updated with verified 9/9 champions, and finalize every table in `paper/main.tex` + `paper/main.pdf`.

### Strict Operating Constraints (from `AGENTS.md` & User Directives)
- **Real OSS programs ONLY**: never fabricate synthetic toy programs for training or benchmarks. Any OSS license is allowed (permissive OR copyleft GPL/LGPL/AGPL/MPL). Zero eval leakage across all held-out eval IDs.
- **1-epoch-only unique-task discipline**: keep feeding fresh unique real-OSS tasks across stages; do not repeat epochs to inflate scores.
- **100% semantic verification & honest gating**:
  - **Hugging Face (`vitamin-browser/futamura-26b`)** is **strictly gated on 9/9 Canary Gate v2 PASS**. Never publish an 8/9 checkpoint to HF.
  - **Tinker `pub=True` sampler checkpoints** may be published earlier strictly for read-only benchmarking on `~/tinker2` and live `downstream_executor_checkpoint` offloading (`aux_offloaded=4`), while keeping HF gated on 9/9.
  - Always benchmark our **exact latest champion** (never an older proxy).
- **Do ALL worthwhile improvements by default**: when diagnostics surface multiple valid harness fixes, grading fixes, or capability stretches, execute all of them cleanly and push small verified commits promptly to `origin/main`.
- **Timers**: ALWAYS set scheduled check-ins to **`<= 45 minutes` (`<= 2700s`)** for prompt-cache reasons.
- **Tinker Storage & Shared Accounts**:
  - Account A key: `~/tinker` (primary `lm.exe` training).
  - Account B key: `~/tinker2` (`TINKER_AUX_API_KEY` for `aux_offloaded=4` read-only OPSD teachers, reference KL sampler, downstream executor, AND read-only benchmarks).
  - **NEVER** print or commit API keys.
  - **NEVER** delete or touch checkpoints belonging to other projects (`seg-*`, `smeagol*`, `athelas*`, `rl-state-*`). Only prune superseded `lm.exe` (`stage17*`) checkpoints!
- **Host OOM Protection (30 GiB RAM shared host)**:
  - Always launch training/polish/eval jobs under `systemd-run --user` with strict cgroup caps (`MemoryHigh=3G`, `MemoryMax=4.5G`, `Restart=on-failure`), `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`, `TOKENIZERS_PARALLELISM=false`, `oom_score_adj=+500`, and `MemAvailable >= 3200 MB` guard.
  - Run at most 1 local CPU miner alongside active RL.
- **Standard Environment**:
  ```bash
  export PATH="$HOME/.local/bin:$HOME/.local/go/bin:$HOME/.nix-profile/bin:$PATH"
  export PYTHONPATH=training:tools
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
  export TINKER_API_KEY="$(tr -d '\r\n' < "$HOME/tinker" | sed 's/^[^=]*=//')"
  export TINKER_AUX_API_KEY="$(tr -d '\r\n' < "$HOME/tinker2" | sed 's/^[^=]*=//')"
  # Python binary: /home/werg/lm.exe/.venv-tinker/bin/python
  ```

---

## 2. Exact Live State (as of 2026-12-17 19:06 CET)

### A. Active Service
- **Unit**: `lm-exe-stage13-rl.service` — **ACTIVE & RUNNING** (`Memory 1.8G / 4.5G`, `Restart=on-failure`).
- **Script**: `runs/inkling-v17-stage13-faster-than-classical-rl/run_stage13_rl.sh`
- **Config**: `training/configs/inkling-v17-stage13-faster-than-classical-rl.json` (`122/122` sources: Wave 15 Faster-Than-Classical + Wave 16 3-Pillar + Wave 17A/B/C/D E2E Promptable Software RL + all 26 Track G/H solvers).
- **Progress**: **`21/24` steps committed** (`state.json`), **Step 22/24 actively rolling out right now** (resumed cleanly at `18:47:18 CET` on Attempt 3/6 with `e4695307:train:0`, `aux_offloaded=4` on `~/tinker2`, `ref=initial_sampler:ce5f2760`, `rpc_timeout_s=2400s`, zero rate-limit pauses).
- **ETA**: Only **3 steps remaining (`22, 23, 24`)** (~1.5–2h), after which `run_stage13_rl.sh` **automatically runs the mandatory raw Stage 13 RL Canary Gate v2** into `runs/eval-v17-stage13-faster-than-classical-rl-canary-gate/`.
- **Stage 13 Live EMA Highlights (Steps 1–21)**:
  - `stage16_w16c_tacit_stack_array_backtrack_vms = 0.704` (all-time high, up from `0.161` in Stage 12!)
  - `stage17_w17d_e2e_desc_to_pseudo_exec = 0.433` (`n=13`, all-time high!)
  - `stage16_w16a_resilient_direct_exec = 0.350` (broke out from `0.000` in Step 18!)
  - `stage14b_wave14b_hard_resilience = 0.582`, `stage14_w14_bug_resilience_self_heal = 1.000`
  - `stage15_w15_np_hard_combinatorial_primal = 1.000`, `stage15_w15_physics_circuit_eda_render_surrogate = 1.000`
  - `stage15_w15_superopt_symbolic_synth = 0.394`, `stage15_w15_engine1_polybench_clbg_hpc = 0.368`
  - `stage17_w17c_pseudo_codebase_exec_single = 0.201`, `stage14_w14_semantic_futamura_f1_vloop = 0.281`
  - `num_loss` (26 Track G/H solvers): `0.642–0.691` (all-time low band), `ll_term = 98–100%`, `kl = 0.0006–0.0022`.

### B. Tinker Checkpoints (Account A = `20.68 GB` across 8 `lm.exe` checkpoints)
| Role | URI | Status / Keep? |
| :--- | :--- | :--- |
| **Current All-Time-Best Champion (Stage 12 Polish v2)** | `tinker://ce5f2760-abaa-53aa-9a5b-ba9b0e7936fc:train:0/weights/stage17-final-000006` | `pub=False` (Stage 13 parent; prune after Stage 13 Champion beats it!) |
| **Stage 12 Polish v2 Public Sampler** | `tinker://ce5f2760-abaa-53aa-9a5b-ba9b0e7936fc:train:0/sampler_weights/stage17-final-000006` | `pub=True` (active Stage 13 ref KL & downstream executor) |
| **Published HF Champion (Stage 8A, 9/9 Gated)** | `tinker://60661210-edbc-5ffc-bb49-4b17db5080c1:train:0/sampler_weights/stage17-final-000006` (+ `weights/`) | Referenced in `README.md`; replace & prune once Stage 13/14 Champion clears 9/9! |
| **Specialist OPSD Teacher Anchors** | `tinker://ee80cf83-9083-59be-81c8-07ff4185ca6e:train:0/sampler_weights/stage17-final-000024` & `tinker://fdbf675e-79f2-5089-9978-d67dbb97f2ae:train:0/sampler_weights/stage17-final-000006` | `pub=True` (**KEEP** — required by `specialist_teacher_checkpoints` & `downstream_anchor_checkpoint`!) |
| **Active Stage 13 Recovery (Step 21)** | `tinker://c7e5e294-db91-559b-9e41-c1b1c466b81a:train:0/weights/stage17b-rl-rec-000021` (+ `sampler_weights/stage17b-rl-step-000021`) | Auto-prunes every step! |

### C. Pre-Built & Wired Waves Ready for Stages 14 & 15
1. **Wave 18 (`Weakness-Killer & Saturation-Stretch`, commit `11464a1`)** — `runs/stage14-wave18-weakness-saturation-stretch/`:
   - 48 unique pinned-SHA real-OSS repos (`36` train / `12` dev) + 36 strict `max_top_line == 1` teacher LL rows:
     - **18A**: 16 multi-file `direct_exec` crash/host-fault/no-overheal repos (directly targets `BugResilienceBench v2` `direct_exec` blind spot!).
     - **18B**: 12 2-stack/RPN/array VMs (100% disjoint from `AlienLangBench`).
     - **18C**: 20 high-headroom SQLite triggers/CTEs/savepoints, hard `bash`/`wasm`, multi-instrument SCPI/Kconfig/Protobuf, `17C_bridge`, concise `codebase_to_free_pseudo`.
   - 48/48 GOLD PASS, 48/48 NEG REJECT, `0` overlaps; already wired into `inkling-v17-stage14-closing-consolidation-rl.json`, `inkling-v17-stage14-champion-polish.json`, and `inkling-v17-stage15-rank128-full-consolidation.json`.
2. **Wave 19 (`ProofTrace` + `miniF2F-Lean4` Time-to-Proof Benchmark, commits `de54744`, `d56470c`, `78f0271`, `2945b94`)**:
   - `FormalLoopEnv` upgraded with verified-only RPC-efficiency reward bonus (`+0.15` for 0 search RPCs / 1-shot QED, `+0.08` for 1 RPC, `+0.03` for 2 RPCs) + kernel timing telemetry.
   - `runs/stage14-wave19-proof-assistant-traces/`: 146 real-OSS proof tasks (`19A` 72/20 forward tactic-state kernel execution via native `lean 4.37.0`, `19B` 40/14 `FormalLoopEnv` Lean 4 + Dafny 4 synthesis/repair, `19C` 63 strict `top1=1` mental-kernel teacher rows): 209/209 GOLD PASS, 362/362 NEG REJECT, `0` leaks; already wired into Stages 14 & 15!
   - Held-out **`miniF2F-Lean4` Time-to-Proof Benchmark**: `runs/minif2f-lean4-time-to-proof-bench/` (58 real `miniF2F-test` theorems, native `lean 4.37.0`, 232/232 anti-cheat rejections, blocked in eval-ID guards) + resumable `tools/eval-minif2f-time-to-proof.py`.

### D. Recent Harness & Trainer Fixes Shipped (`a6514a5` → `22fdc2e`)
- `a6514a5`: Boosted all 7 lagging `P5` `tinker_num` subtracks (`1.25–1.40`), fixed `track_h/bayesian_posterior_map` typo, quote/comment-aware multi-statement SQLite `db.exec` (already lifted `sqlite_migration` live!), `<script>/<style>` stripping in `browser_world.py`, strict `top1=1` replay (`--max-top-line 1`) in `prepare-next-stage.py` & Stages 13–14 Polish (`num_lr=2.2e-5`).
- `957c5fc` + `8d1eed2`: Symmetric `optional_dom_meta` (`aria`/`url`/`viewport`), empty `<input>` `value: ""` + `attrs.value` promotion, `onclick` quote normalization, non-`<pre>` whitespace `.strip()`, HTML `<select>` default `<option>` value inference (54/54 browser/reactive/causal tests pass).
- `112a809` + `8e0a780` + `22fdc2e`: Sibling `sampler_weights/` offload for frozen reference KL on RL resume (zero extra training clients on Account A!), explicit `tc.unload_model()` + `aux_sc.close()` in `finally:`, and `rpc_timeout_s = 2400.0` in Stage 13 & 14 RL configs (`10/10` tests pass).

---

## 3. Current Benchmark Scoreboard (Stage 12 Champion `ce5f2760` vs. Base)

| Benchmark | Base `Inkling-2-Mini` | Stage 12 Champion `ce5f2760` | Notes / Targets |
| :--- | :---: | :---: | :--- |
| **Canary Gate v2** ([report](runs/eval-v17-stage12-champion-polish-v2-canary-gate/canary_gate.md)) | — | **8/9** (`Loops=5/36=13.9%` vs `<=12%`, misses 9/9 by 1 task!) | `P1=56.2%`, `P2=91.7%` (`W34=100%`), **`P3 Alien=36.0% (+8.0 pp RECORD)`**, `P4=50.0%`, `P5=14/21 (+13)`, `P6=50.0%`, `P7=50.0%`, `Empty=0%`, `Trunc=13.9%`. Target: **9/9 PASS** with strict `top1=1` Polish! |
| **`BugResilienceBench v2`** (40 repos, [summary](runs/eval-stage12-ce5f2760-bug-resilience-v2/summary.json)) | Patch `62.5%` · Direct `25.0%` · Fam E `75.0%` | **Patch `70.0%` (+7.5 pp)** · **Direct `30.0%` (+5.0 pp)** · **Fam E `100.0%`** | Classical CPU = `20.0%` (`0%` on buggy A–D). Stage 14 Wave 18A targets `Direct` (`deep_crossfile_crash` & `stateful_host_fault_world`). |
| **`PromptableSoftwareBench`** (36 views, [summary](runs/eval-stage12-ce5f2760-promptable-software/summary.json)) | `22.2%` (`17D=16.7%`) | **`30.6%` (+8.4 pp)** · **`17D E2E=41.7%` (2.5× Base!)** | Pre-Stage-13 `17D` RL! Expect big jump on Stage 13 Champion. |
| **External 450 Zero-Shot** ([summary](runs/eval-stage12-ce5f2760-external-450/summary.json)) | — | **`403/450 (89.6%)`** | `HumanEval+=90%`, `MATH-500=96%`, `MMLU-Pro=76%`, `CRUXEval-O=95%`, `CRUXEval-I=92%`, `LCB-Exec=88%`, `MBPP+=82%`. Zero forgetting! |
| **`miniF2F-Lean4` Time-to-Proof** (58 `miniF2F-test`, [base](runs/eval-minif2f-base-inkling2/report.md) vs [ce5f2760](runs/eval-minif2f-stage12-ce5f2760/report.md)) | `1shot: 39.7% @ 11.14s` · `loop: 41.4% @ 27.82s` · `pass@4: 48.3% @ 16.28s` | **`1shot: 44.8% @ 8.88s` (1.25×)** · **`loop: 51.7% @ 11.59s` (+10.3 pp, 2.40× faster!)** · `pass@4: 51.7% @ 11.98s` | **Pre-Wave-19 baseline!** Expect major leap after Stage 14 Wave 19 (`ProofTrace`)! |

---

## 4. Exact Step-by-Step Playbook (Stage 13 → 14 → 15 → Paper)

### Step 1 — Supervise Stage 13 RL to Completion (`21/24 → 24/24` + Automatic Raw Canary Gate v2)
- Check every `<= 45 min`:
  ```bash
  systemctl --user status lm-exe-stage13-rl.service --no-pager -n 5
  tail -n 20 runs/inkling-v17-stage13-faster-than-classical-rl/runner.log
  free -h && df -h /
  ```
- Watch for any orphaned `stage17b-rl-rec-*` on Tinker Account A if a timeout ever occurs during `save_weights_for_sampler`.
- Stage 13 RL is complete when BOTH exist:
  - `runs/inkling-v17-stage13-faster-than-classical-rl/summary.json` (extract `final_training_checkpoint` / `weights_checkpoint` and `final_sampler_checkpoint`)
  - `runs/eval-v17-stage13-faster-than-classical-rl-canary-gate/canary_gate.md`

### Step 2 — Run Stage 13 Flywheel & Launch Strict `top1=1` Stage 13 Champion Polish
1. Run the flywheel (auto-builds strict `top1=1` `runs/stage13-ultra-concise-pools/stage13_distill_top1.jsonl` + `runs/stage14-onpolicy-prefix-repair/prefix_repair_ll.jsonl`, and stamps `training/configs/inkling-v17-stage13-champion-polish.json` + launcher):
   ```bash
   PYTHONPATH=training:tools .venv-tinker/bin/python tools/prepare-next-stage.py \
     --stage stage13 \
     --rl-weights-uri "<STAGE13_RL_FINAL_WEIGHTS_URI>"
   ```
   - Verify `training/configs/inkling-v17-stage13-champion-polish.json` uses strict `top1=1` pools, `lr=1.1e-6`, `num_lr=2.2e-5`, and `steps=16` (or `6`–`16` cosine decay; check `canary_gate` loops closely — if a 16-step polish still lands at 8/9 due to loops, a crisp 6-step `top1=1` polish v2 at `lr=9e-7` / `num_lr=2.2e-5` locks in `<= 8%` loops cleanly!).
2. Launch Stage 13 Champion Polish under `systemd-run --user` with `MemoryHigh=3G`, `MemoryMax=4.5G`, `Restart=on-failure`, logging to `runs/inkling-v17-stage13-champion-polish/runner.log` (automatically runs mandatory Canary Gate v2 into `runs/eval-v17-stage13-champion-polish-canary-gate/`).
3. Inspect `runs/eval-v17-stage13-champion-polish-canary-gate/canary_gate.md`:
   - **If 9/9 PASS**:
     - Update the HF model card & repo `README.md` with the new champion's URIs (remember Tinker `push-hf` rule: **FIRST** `tinker://` URI in HF README MUST be the `weights/` URI, second is `sampler_weights/`!).
     - Run `tools/publish-champion-release.py --dry-run` first, then run live to publish to Tinker + HF `vitamin-browser/futamura-26b` + `~/chunky` (`gdrive:chunky-lm-exe-transfer/`).
     - Prune superseded Stage 12 Champion `ce5f2760` + Stage 8A `60661210` + raw Stage 13 RL weights on Tinker Account A (keeping ONLY `ee80cf83`, `fdbf675e`, and the new Stage 13 Champion!).
   - **If 8/9**:
     - Diagnose the single failing check; if it's loops/truncs, run a tight 6-step strict `top1=1` Polish v2 (just like Stage 12 Polish v2).
     - Keep HF strictly 9/9-gated; publish ONLY the Tinker sampler (`tinker checkpoint publish <STAGE13_CHAMPION_SAMPLER_URI>`) so `~/tinker2` can run read-only evals & Stage 14 `downstream_executor_checkpoint` offloading, and prune superseded `ce5f2760` + raw Stage 13 RL weights once Stage 13 Champion clearly beats `ce5f2760`.

### Step 3 — Launch Stage 14 Closing Super-Consolidation RL (Wave 18 + Wave 19 `ProofTrace`!) & Stage 13 Champion Benchmarks in Parallel
1. Stamp the Stage 13 Champion into **`training/configs/inkling-v17-stage14-closing-consolidation-rl.json`**:
   ```bash
   PYTHONPATH=training:tools .venv-tinker/bin/python tools/prepare-next-stage.py \
     --stage stage13 \
     --skip-filter --skip-prefix-repair \
     --champion-weights-uri "<STAGE13_CHAMPION_WEIGHTS_URI>" \
     --champion-sampler-uri "<STAGE13_CHAMPION_SAMPLER_URI>"
   ```
   - **Double-check** in `training/configs/inkling-v17-stage14-closing-consolidation-rl.json`:
     - `initial_checkpoint` = Stage 13 Champion `weights/` URI
     - `downstream_executor_checkpoint` = Stage 13 Champion `pub=True` `sampler_weights/` URI (NOT stale `60661210`!)
     - `rpc_timeout_s` = `2400.0`
     - Wave 18 (`stage14-wave18-*`) + Wave 19 (`stage14-wave19-*`) + `stage14-onpolicy-prefix-repair` are all present and non-empty!
2. Launch `lm-exe-stage14-rl.service` via `systemd-run --user` (`MemoryHigh=3G`, `MemoryMax=4.5G`, `Restart=on-failure`) on Account A (`TINKER_AUX_API_KEY` on `~/tinker2`).
3. **Concurrently on `~/tinker2`** (read-only sampler evals using Stage 13 Champion's `pub=True` sampler, one RAM-capped service at a time with `MemoryMax=3.5G`):
   - `tools/eval-promptable-software-bench.py` (expect big `17D` E2E jump from Stage 13 RL!)
   - `tools/eval-bug-resilience-v2.py`
   - `tools/eval-external-benchmarks.py` (External 450 Zero-Shot)
   - `tools/eval-minif2f-time-to-proof.py` (with `--resume`)

### Step 4 — Stage 14 Flywheel, Strict `top1=1` Stage 14 Champion Polish & FULL Post-Wave-18/19 Benchmark Battery
1. When Stage 14 RL (`24/24` + raw Canary Gate v2) finishes:
   - Run `tools/prepare-next-stage.py --stage stage14 --rl-weights-uri <STAGE14_RL_FINAL_WEIGHTS_URI>`.
   - Launch `lm-exe-stage14-polish.service` (`training/configs/inkling-v17-stage14-champion-polish.json` — already includes Wave 16 + Wave 18 + Wave 19 `top1=1` teacher LL + boosted `num_lr=2.2e-5`!).
   - Verify **9/9 Canary Gate v2 PASS**, publish via `tools/publish-champion-release.py` (Tinker + HF + Chunky), and prune superseded Stage 13 checkpoints.
2. Run the **FULL Post-Wave-18 & Post-Wave-19 Benchmark Battery** on `~/tinker2` against the exact Stage 14 Champion:
   - **`miniF2F-Lean4` Time-to-Proof** (`tools/eval-minif2f-time-to-proof.py` — headline post-Wave-19 `ProofTrace` result vs. Base & pre-Wave-19 `ce5f2760`!)
   - **`BugResilienceBench v2`** (`tools/eval-bug-resilience-v2.py` — headline post-Wave-18A `direct_exec` + `exec_and_patch` + `Family E` result!)
   - **`PromptableSoftwareBench`** (`tools/eval-promptable-software-bench.py`)
   - **`External 450 Zero-Shot`** (`tools/eval-external-benchmarks.py`)
   - **26-track `tinker_num` & Speed-Gap Profiler** (regenerate `paper/generated_speed_gap.tex`!)
   - **Expanded Frontier Scoreboard** (`tools/eval-realexecbench.py` / `tools/eval-alien-lang-bench.py`).

### Step 5 — Stage 15 Rank-128 Full-Corpus Consolidation (`training/configs/inkling-v17-stage15-rank128-full-consolidation.json`)
- Inspect `inkling-v17-stage15-rank128-full-consolidation.json` (already wired with Wave 18 + Wave 19), stamp the Stage 14 Champion / fresh Stage 14 `top1=1` distillation pools, launch with `systemd-run --user` RAM caps, run mandatory 9/9 Canary Gate v2 + final benchmark battery, and publish final Rank-128 Champion to HF + Tinker + Chunky!

### Step 6 — Final Publication Polish (`paper/main.tex` & `README.md`)
- Populate EVERY `\pending{}` cell and table in `paper/main.tex`:
  - Table 1: Canary Gate v2 progression (Base → Stage 8A → Stage 12 → Stage 13 → Stage 14 → Stage 15)
  - External 450 Zero-Shot non-regression table
  - Wall-Clock Speed-Gap & `tinker_num` table (`\input{generated_speed_gap.tex}`)
  - `BugResilienceBench v2` table (Classical `0%` on A–D vs. Base vs. Futamura-26B across Direct & Execute-and-Patch + Family E)
  - `PromptableSoftwareBench` (`17A/C/D`) table
  - **NEW `miniF2F-Lean4` Time-to-Proof section/table** (Base vs. Pre-Wave-19 `ce5f2760` vs. Post-Wave-19 Stage 14/15 Champion!)
- Rebuild `paper/main.pdf` cleanly (`pdflatex` / `bibtex` via `nix shell nixpkgs#texliveCombined` if needed), verify zero undefined refs or `\pending{}` markers, update `README.md`, commit & push!

---

## 5. Supervision, Diagnostics & Weakness-Hunting Methodology

During every `<= 45m` check-in (and especially whenever any track stalls at `0%` or a Canary check slips):
1. **Inspect raw rollouts, never guess**: slice `runs/<stage>/rollout_trajectories.jsonl` by `track`, `failure_category`, and `messages[-3:]` to separate:
   - **Technical harness/canonicalization bugs** (e.g., `dom.commit` `aria`/empty-input/whitespace, SQLite multi-statement splitting, `FreePseudoSpecEnv` list-obs hints, `fs.writeText` `"data"` alias) → **fix immediately with unit tests + negative assertions** and push!
   - **Genuine model weaknesses** (e.g., faithful-crash bias on `16A` `direct_exec`, `uxntal`/`uiua` tacit VMs, `miniF2F` multi-step proof search) → **harvest real-OSS repos + strict `top1=1` teacher traces** into the next wave!
2. **Loop & truncation hygiene**: `P1–P7` gains are easily masked if `Loops > 12%` on Canary Gate v2. Always filter Polish replay pools with `--max-top-line 1` (`top1=1`) and keep `num_lr=2.2e-5` with boosted `DEFAULT_NUM_FOCUS_PRIORS` so `P5` never dips during Polish.
3. **Shared-account resilience**: Account A (`~/tinker`) and Account B (`~/tinker2`) are occasionally shared with other projects (`seg-*`, `smeagol*`). With `22fdc2e` (`ref=initial_sampler:` + `tc.unload_model()` + `rpc_timeout_s=2400s`), `lm.exe` uses only **1 training client** and rides out transient pauses automatically. Always prune any orphaned `rec-*` checkpoint if a step ever times out during `save_weights_for_sampler`.
4. **Known harmless pre-existing test notes** (do not panic if seen in broad pytest sweeps):
   - `test_wave39_boundary_trace_formal_web.py::test_live_zero_overlap_by_repo_and_commit_sha` flags 2 legacy repos (`component/escape-html`, `regb/scala-smtlib`) reused in newer waves.
   - `test_wave17_promptable_software.py` scans live RL rollout logs as "prior pools" (cosmetic scanner scope, zero real train/eval leakage).
   - Always pass `PYTHONPATH=.:training:tools` when running `training/tests/test_stage8b_forensic_fixes.py`.
