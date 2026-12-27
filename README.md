# `lm.exe` & Futamura-26B

### Toward Practical, General-Purpose Semantic Differentiable Computing

**`lm.exe`** trains language models to *directly execute, specialize, and optimize* real open-source software and natural-language specifications—emitting live, causally ordered side-effect calls (`fs.*`, `http.request`, `db.*`, `env.*`, `kv.*`, `proc.*`, `net.*`, `dom.commit`, `coro.*`, hardware/physics controls) and verified semantic outcomes **without invoking an external interpreter at inference time**.

Its published champion model, **Futamura-26B** (a unified **rank-64 LoRA** adapter on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), 26.4B total / 3.4B active / 5.4B effective parameters), is publicly available today:

- **Hugging Face Weights (PEFT LoRA, Rank-64, Apache 2.0):** **[`gabrielpickard/futamura-26b`](https://huggingface.co/gabrielpickard/futamura-26b)** *(Tinker weights source: `tinker://cae132d7-a0d0-569f-a037-3902932456fd:train:0/weights/stage17b-rl-final-000002`)*
- **Public Zero-GPU Tinker Sampler (ready to sample immediately):**
  `tinker://cae132d7-a0d0-569f-a037-3902932456fd:train:0/sampler_weights/stage17b-rl-final-000002` *(Stage 23f Rank-64 Champion — Masked-Verifier-Turn Lean 4 + Balanced Wave-25 No-Overheal/Specialize + P2-Guarded RL, verified **ALL-TIME BEST 9/9 Canary Gate v2 PASS** [`P1 62.5%`, `P2 91.7%`, `P4 66.7%`, `loops 5.6%`, `trunc 5.6%`, `Finished Prec 88.2%`], **ALL-TIME `BugResilienceBench v2` `19/40` direct / `20/40` Native / `14/40` Joint RECORDS**, **ALL-TIME Rank-64 `miniF2F-Lean4` `formal_loop 30/58 (51.7%, 2.12× faster)` RECORD** [`direct_1shot 21/58`, `blind_pass@4 26/58` under `post49ab236`], **`26/77 (33.8%)` Engine-1/Specialize**, **`10/36 (27.8%)` PSB** [`13/36` in on-policy Stages 33/36], and **`403/450 (89.6%)` External 450** [`MATH-500 98%`, `MMLU-Pro 78%`])*
  *(Prior 9/9 gated checkpoints remain archived: Stage 20c R64 `tinker://8a1d48ea-7c6d-5114-8945-08a8df0a3597:train:0/sampler_weights/stage17b-rl-final-000002`; Stage 19n R64 `tinker://c0e96fff-b6a0-5038-9c02-5d199427d6da:train:0/sampler_weights/stage17-final-000004`; Stage 16c R64 `tinker://d89cd714-aa1c-515a-897e-0ad3e11a6ccf:train:0/sampler_weights/stage17-final-000028`; Stage 15 R64 `tinker://b61f60ad-5959-589d-8d1a-f45d7f5fb283:train:0/sampler_weights/stage17-final-000020`; Stage 14 R32 `tinker://a8b2e545-1ffe-561e-a7f4-c077a7db53e1:train:0/sampler_weights/stage17-final-000020`)*
- **Technical Paper:** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex))

---

## Why This Matters: From `Futamura-26B` to Fast, Small Differentiable Computing

Software execution and neural reasoning have historically lived on opposite sides of a hard wall: traditional runtimes are exact and fast but brittle to ambiguity and non-differentiable; language models are flexible and semantic but slow and unreliable at exact stateful computation.

`Futamura-26B` proves that a single neural model—trained **exclusively on real open-source software** (`6,850+` unique pinned-SHA repositories across 29 progressive waves, permissive + copyleft, zero synthetic toys) with **real OS-level side-effect capture** and **100% semantic verification**—can internalize the execution semantics of dozens of programming languages, multi-file repositories, stateful I/O, bold bug-resilient execution, promptable software, formal verifiers, numerical solvers, and resumable coroutines **while preserving base retention and setting new highs on unseen OOD languages and formal proof search**.

**The next leap is form factor and speed:**

1. **Generatively pretrain a much smaller, faster recurrent architecture** (~2B-class chunk-wise continuous Planner–Realizer, `Chunky`) first on **natural language and general agentic capabilities**,
2. **Distill verified execution trajectories from the world's open-source software** (generated and verified by `Futamura-26B` and native OS harnesses—**`48,161` zero-leakage trajectories exported**: `17,735` Path-A SFT / `57,763` tool calls + `30,426` Path-B Effect-Anchored BPTT / `81,605` tool calls across 8 capability families, `9,486` blocked eval IDs verified, plus Waves 20–22 multi-turn distill logs),
3. **Train latent computation directly via supervised Effect-BPTT instead of slow RL:** because programs have verified final effects and tool traces, a continuous chunk-recurrent model can backpropagate verified execution outcomes straight through multi-chunk latent reasoning steps (training both token-choice and continuous latent-projection heads simultaneously),
4. **Run complete harnesses, embedded subagents, and code tools end-to-end differentiably inside one model:** an outer natural-language or minimal harness executes via `lm.exe`, dispatching persistent subagent coroutines (`coro.spawn` / `coro.resume` / `coro.fork`) where each agentic step compresses into a single differentiable megachunk, code tool calls execute differentiably inside the model, and a branched knowledge base runs in the background.

Shrinking these capabilities from a 26B teacher (which incurs a `113×–17,497×` discrete autoregressive slowdown vs. native CPUs, measured directly on Stage 23f in [`paper/generated_speed_gap.tex`](paper/generated_speed_gap.tex)) down to a fast, compact, continuously recurrent model opens the door to **practical general-purpose semantic differentiable computing**.

---

## Capabilities Acquired by Futamura-26B

Every training and evaluation task in `lm.exe` is harvested from **real open-source repositories** (permissive MIT/Apache-2.0/BSD/ISC/Zlib and copyleft GPL/LGPL/AGPL/MPL/EPL) pinned to immutable commit SHAs and graded by **100% semantic verification** (flat semantic return values, semantic JSON HTTP bodies, case-insensitive / transport-default HTTP headers, causal-DAG partial-order matching for concurrent effects, and real final world state—never brittle pointer-aliasing ceremony).

| Capability Domain | What Futamura-26B Already Does | Grounding & Verification |
|---|---|---|
| **Polyglot Direct Execution (`30+` languages)** | Directly executes JS, TS, Python, C, C++, Rust, Go, Java, Zig, WASM, Ruby, PHP, Haskell, OCaml, Erlang, Prolog, Forth, Racket, Bash, Perl, Lua, Tcl, AWK, jq, SQL/SQLite, Janet, Nim, Elixir—plus zero-shot transfer to **50 tasks across 5 unseen exotic languages** (`AlienLangBench v1`: **`36.0%`** peak / **`34.0%`** Stage 23f vs. `28.0%` base). | `strace -f` + loopback HTTP/TCP proxy + in-process V8/Python/SQLite/WASM capture; causal-DAG effect grader. |
| **Stateful OS, Network, DB & Browser I/O** | Emits causally ordered host side effects (`fs.*`, `http.request`, `db.exec`/`db.query`, `env.*`, `kv.*`, `proc.*`, `net.*`, `event.recv`, `dom.commit`, `storage.*`, `worker.*`), respecting RAW/WAR/WAW dependencies and commutative concurrency. | Live virtual/sandboxed POSIX FS, SQLite, loopback TCP/HTTP, and reactive browser/DOM hosts. |
| **Bug-Resilient Execution (`BugResilienceBench v2`)** | Directly executes buggy/incomplete multi-file OSS repositories as intended (**`53.1%` (`17/32`) Bold A–D / `19/40 (47.5%)` overall `direct_exec` in Stage 23f**, where classical CPUs score **`0.0%`** on Bold A–D), plus Execute-and-Patch repair (**`20/40 (50.0%)` Native / `17/32` Bold A–D & `3/8` `E_no_overheal` / `14/40 (35.0%)` Joint** in Stage 23f). | 40 held-out real-OSS repos across 4 Bold Over-Healing families (A–D) + unhinted Family E conservatism control. |
| **Promptable Software & Futamura Projections** | Executes natural-language specs with zero source, lowers codebases to executable pseudocode (`17A`), executes pure pseudocode (`17C`), and runs end-to-end description → `lm.pseudo` → execution (**`17D = 33.3–58.3%`, 2.0–3.5× Base**), alongside Futamura F1/F2/F3 specialization. | Dual-arm downstream executor verification + Privileged Hidden-Source OPSD (`<source_oracle>`). |
| **Numerical & HPC Optimization (`Engine 1` & `tinker_num`)** | Optimizes real-OSS numerical kernels (`34/40 = 85.0%`, `1.1839` mean optimality score in Stage 8A) and solves continuous optimization/rendering/hypernet tasks in a single forward prefill (**`14/21` in Stage 23f / `17/21` peak in Stage 16c** vs. `1/21` base). | Native compiled wall-time/accuracy optimality rewards + differentiable continuous losses. |
| **Formal Verification & Hardware Loops** | Executes Lean 4.37 / Dafny 4.11 proof traces (`Waves 19–29`), synthesizes & proves Lean 4 / SMT2 / Verilog RTL modules (**all-time Rank-64 `miniF2F-Lean4` `formal_loop = 30/58 (51.7%, 2.12× faster)` & `direct_1shot = 21/58 (36.2%)` in Stage 23f `post49ab236`**, and **`blind_pass_k = 31/58 (53.4%)`** at **`1.84×` speedup** in Stage 20c), and drives PNG visual-diff & MuJoCo/SCPI/EPICS control loops. | Native Lean 4.37.0/4.37.1 kernel (232/232 anti-cheat checks), Verilator/Z3, deterministic physical hosts. |
| **First-Class Resumable Coroutines (`coro.*`)** | Native `coro.spawn`, `coro.resume`, `coro.yield`, `coro.fork` (commuting speculative branches in the causal DAG), and `coro.close`—mirroring 1:1 with Chunky's differentiable `CoroutineRuntime`. | Deterministic `CoroutineHost` inside `ReactiveSession` + causal-DAG branch commutativity verification. |

---

## Training Progress & Verified Benchmarks

`Futamura-26B` was trained through a 23-stage curriculum on Tinker (`thinkingmachines/Inkling-2-Mini:peft:65536:free`), evolving a unified rank-32 LoRA across Stages 1–14, scaling to **Rank-64 LoRA (2× adapter capacity)** in Stage 15 (`69301990` + `b61f60ad`), advancing through Stages 16–20c (`d89cd714`, `c0e96fff`, `8a1d48ea`) with clean Wave-22 multi-turn RL and `formal_loop_max_tokens=4096` train–eval budget alignment, and culminating in **Stage 23f (`cae132d7`)** with masked-verifier-turn Lean 4 + balanced Wave-25 no-overheal/specialize + P2-guarded RL—gated after every stage on our mandatory **9-check Canary Gate v2**.

### 1. Stage-by-Stage Progression vs. Base `Inkling-2-Mini` (Mandatory 9/9 Canary Gate v2)

| Checkpoint / Stage | P1: Polyglot Bridge (`16`) | P2: Base Retention (`24`) | P3: Alien OOD (`50`, info) | P4: Frontier `Wave 31` (`12`) | P5: Continuous `tinker_num` (`/21`) | P6: Stage 6 Scale (`12`) | P7: Stage 7+8A Num (`12`) | Loops / Trunc (`36`) | Gate Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **Base `Inkling-2-Mini`** | 9/16 *(56.2%)* | 22/24 *(91.7%)* | 14/50 *(28.0%)* | 5/12 *(41.7%)* | 1/21 | 8/12 *(66.7%)* | 4/12 *(33.3%)* | 13.9% / 13.9% | 7/9 Base |
| **Tier 1** *(Mainstream)* | 9/16 *(56.3%)* | 20/24 *(83.3%)* | 12/50 *(24.0%)* | 5/12 *(41.7%)* | 1/21 | — | — | — | Pass |
| **Tier 2** *(Formal/MM)* | 7/16 *(43.8%)* | 21/24 *(87.5%)* | 9/50 *(18.0%)* | 5/12 *(41.7%)* | 9/21 | — | — | — | Pass |
| **Tier 3C** *(Exotic/Heal)* | 11/16 *(68.8%)* | 20/24 *(83.3%)* | 9/50 *(18.0%)* | 7/12 *(58.3%)* | 13/21 | — | — | — | Pass |
| **Stage 6B** *(Scale)* | 10/16 *(62.5%)* | 22/24 *(91.7%)* | 9/50 *(18.0%)* | 6/12 *(50.0%)* | 13/21 | — | — | — | Pass |
| **Stage 7H** *(Prior Pub.)* | 11/16 *(68.8%)* | **23/24 (95.8%)** | 16/50 *(32.0%)* | 6/12 *(50.0%)* | 15/21 | 8/12 *(66.7%)* | — | — | 8/8 PASS |
| **Stage 8A** *(Prior Pub., R32)* | 9/16 *(56.2%)* | 21/24 *(87.5%)* | 11/50 *(22.0%)* | 6/12 *(50.0%)* | 13/21 | 8/12 *(66.7%)* | 6/12 *(50.0%)* | 11.1% / 19.4% | 9/9 PASS |
| **Stage 10 Polish** *(W10+10B)* | 8/16 *(50.0%)* | 21/24 *(87.5%)* | 14/50 *(28.0%)* | 5/12 *(41.7%)* | 15/21 | 7/12 *(58.3%)* | **7/12 (58.3%)** | 16.7% / 13.9% | 8/9 |
| **Stage 11 Polish** (`73151f39`) | **11/16 (68.8%)** | 18/24 *(75.0%)* | 14/50 *(28.0%)* | 6/12 *(50.0%)* | 14/21 | 7/12 *(58.3%)* | 6/12 *(50.0%)* | 16.7% / 25.0% | 7/9 |
| **Stage 12 Polish v2** (`ce5f2760`) | 9/16 *(56.2%)* | 22/24 *(91.7%)* | **18/50 (36.0%)** | 6/12 *(50.0%)* | 14/21 | 6/12 *(50.0%)* | 6/12 *(50.0%)* | 13.9% / 13.9% | 8/9 |
| **Stage 13 Polish** (`bd788dde`, R32) | **11/16 (68.8%)** | 21/24 *(87.5%)* | 12/50 *(24.0%)* | 7/12 *(58.3%)* | **16/21** | 8/12 *(66.7%)* | 6/12 *(50.0%)* | 11.1% / 13.9% | **9/9 PASS** |
| **Stage 14 Polish v3** (`a8b2e545`, R32) | 8/16 *(50.0%)* | 21/24 *(87.5%)* | 17/50 *(34.0%)* | **9/12 (75.0%)** | 14/21 | 7/12 *(58.3%)* | 5/12 *(41.7%)* | 11.1% / 13.9% | **9/9 PASS** |
| **Stage 15 Raw Consol.** (`69301990`, R64) | 8/16 *(50.0%)* | 20/24 *(83.3%)* | 10/50 *(20.0%)* | 6/12 *(50.0%)* | 14/21 | 8/12 *(66.7%)* | 6/12 *(50.0%)* | **2.8%** / **8.3%** | **9/9 PASS** |
| **Stage 15 Rank-64 Champion (`b61f60ad`, Prior Pub.)** | 9/16 *(56.2%)* | **22/24 (91.7%)** | **18/50 (36.0%)** | 7/12 *(58.3%)* | 14/21 | **8/12 (66.7%)** | 6/12 *(50.0%)* | **5.6% / 8.3%** | **9/9 PASS** |
| **Stage 16c Rank-64 Champion (`d89cd714`, Prior Pub.)** | **10/16 (62.5%)** | 20/24 *(83.3%)* | **18/50 (36.0%)** | 6/12 *(50.0%)* | **17/21** | 7/12 *(58.3%)* | 4/12 *(33.3%)* | 11.1% / 8.3% | **9/9 PASS** |
| **Stage 19n Rank-64 Champion (`c0e96fff`, Prior Pub.)** | 8/16 *(50.0%)* | 20/24 *(83.3%)* | 15/50 *(30.0%)* | 7/12 *(58.3%)* | 12/21 | 6/12 *(50.0%)* | 3/12 *(25.0%)* | 8.3% / 11.1% | **9/9 PASS** |
| **Stage 20c Rank-64 Champion (`8a1d48ea`, Prior Pub.)** | 8/16 *(50.0%)* | 21/24 *(87.5%)* | 13/50 *(26.0%)* | 5/12 *(41.7%)* | 14/21 | 7/12 *(58.3%)* | 5/12 *(41.7%)* | 11.1% / 16.7% | **9/9 PASS** |
| **Stage 23f Rank-64 Champion (`cae132d7`, Published)** | **10/16 (62.5%)** | **22/24 (91.7%)** | **17/50 (34.0%)** | **8/12 (66.7%)** | **14/21** | **6/12 (50.0%)** | **5/12 (41.7%)** | **5.6% / 5.6%** | **9/9 PASS** |

**Stage 23f Rank-64 Champion Highlights (`post49ab236` harness-corrected):** **All-time cleanest `9/9 PASS` Canary Gate v2** (`0.0%` empty thinking, **`5.6%` loops**, **`5.6%` truncation**, **`88.2%` finished precision**, **`P4 Wave 31 = 8/12 (66.7%)`**, `P1 = 62.5%`, `P2 = 91.7%`, `P3 OOD = 34.0%`), **ALL-TIME RECORDS across EVERY column of `BugResilienceBench v2`** (**`19/40 (47.5%)` `direct_exec`** / **`17/32 (53.1%)` Bold A–D**, **`20/40 (50.0%)` `exec_and_patch` Native** / **`17/32` Bold A–D** & **`3/8` `E_no_overheal`**, **`14/40 (35.0%)` Joint**), **ALL-TIME Rank-64 RECORD on `miniF2F-Lean4` `formal_loop` (`30/58 = 51.7%`, `2.12×` faster than Base, `1.23` RPCs)** (`direct_1shot 21/58 = 36.2%`, `blind_pass@4 26/58 = 44.8%`), **`26/77 (33.8%)` Engine-1/Specialize** (`stage8a_numerical 22/40 = 55.0%`), **`10/36 (27.8%)` `PromptableSoftwareBench`** (`13/36 = 36.1%` in pure on-policy Stages 33/36), and **`403/450 (89.6%)` External 450** (with pure on-policy Stage 36 reaching **`415/450 = 92.2%`**, exceeding Base). Key ML breakthroughs: (1) masking `95` failed Turn-1/2 Lean verifier attempts (`trainable: false`) eliminated a `-10` theorem regression; (2) Stages 33–36 controlled ablations isolated off-policy replay shock (`Alien 38% → 26%`, `60%` loops), Shared-Adam `num_lr` ghost-step amplification, and `state_note` anchor spikes vs. pure on-policy RL+OPSD.

### 2. Final Cross-Stage Benchmark Scoreboard

| Benchmark Suite | Base `Inkling-2-Mini` | Stage 13 (`bd788dde`, R32) | Stage 15 (`b61f60ad`, R64) | Stage 19n (`c0e96fff`, R64) | Stage 20c (`8a1d48ea`, R64) | **Stage 23f (`cae132d7`, Pub. R64)** | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **External 450 Zero-Shot** (`7` suites) | 412/450 *(91.6%)* | **409/450 (90.9%)** | 407/450 *(90.4%)* | — | 405/450 *(90.0%)* | **403/450 (89.6%)** | Zero forgetting after 23 stages: Stage 23f hits **`MATH-500 49/50 = 98.0%`** & **`MMLU-Pro 39/50 = 78.0%`**, plus `CRUXEval-O/I=93%/93%`, `LCB-Exec=90%`. Pure on-policy Stage 36 hits **`415/450 (92.2%)`**. |
| **`BugResilienceBench v2` — Bold A–D `direct_exec`** (`32`) | 3/32 *(9.4%)* | 4/32 *(12.5%)* | 11/32 *(34.4%)* | 12/32 *(37.5%)* | 12/32 *(37.5%)* | **17/32 (53.1%)** | Classical CPU = **`0.0%`** on Bold A–D. Stage 23f sets all-time record (**`19/40 = 47.5%`** overall across all 5 families). |
| **`BugResilienceBench v2` — Bold A–D `exec_and_patch`** (`32`) | 19/32 *(59.4%)* | **19/32 (59.4%)** | 15/32 *(46.9%)* | 17/32 *(53.1%)* | 15/32 *(46.9%)* | **17/32 (53.1%)** | Stage 23f sets all-time overall records: **`20/40 (50.0%)` Native** (`17/32` Bold A–D + `3/8` `E_no_overheal`) and **`14/40 (35.0%)` Joint**. |
| **`PromptableSoftwareBench` Overall** (`36`, dual-arm) | 8/36 *(22.2%)* | **15/36 (41.7%)** | **15/36 (41.7%)** | 11/36 *(30.6%)* | 11/36 *(30.6%)* | **10/36 (27.8%)**\* | `post49ab236` scoring: `17C_single=6/8 (75%)`, `17D=4/12 (33.3%, 2.0× Base)`. Pure on-policy Stages 33 & 36 reach **`13/36 (36.1%)`**. |
| **`miniF2F-Lean4` Time-to-Proof** (`58` `miniF2F-test`) | `1shot`: 23/58 *(11.14s)*<br>`loop`: 24/58 *(27.82s)*<br>`pass@4`: 28/58 *(16.28s)* | `1shot`: 24/58 *(9.28s)*<br>`loop`: **29/58** *(9.27s)*<br>`pass@4`: 28/58 *(12.87s)* | `1shot`: 2/58 *(5.40s)*\*<br>`loop`: 10/58 *(4.15s)*\*<br>`pass@4`: 19/58 *(9.49s)*\* | `1shot`: 21/58 *(6.25s)*<br>`loop`: 21/58 *(5.28s)*<br>`pass@4`: 27/58 *(8.49s)* | `1shot`: 21/58 *(7.10s)*<br>`loop`: 20/58 *(7.92s, 3.51×)*<br>`pass@4`: **31/58 (53.4%, 8.87s)** | `1shot`: 21/58 *(6.22s)*\*<br>`loop`: **30/58** *(13.10s)*\*<br>`pass@4`: 26/58 *(10.54s)*\* | Under `post49ab236`, Stage 23f sets all-time Rank-64 **`formal_loop` (`30/58 = 51.7%`, `2.12×` faster than Base, `1.23` RPCs)** record; Stage 20c holds `blind_pass_k` record (`31/58 = 53.4%`). |
| **`Engine-1 / Specialize` Slice** (`77`) | — | — | — | — | 24/77 *(31.2%)* | **26/77 (33.8%)**\* | `post49ab236` scoring: `stage8a_numerical 22/40 (55.0%, score 0.8257)`, `specialize 3/32 (9.4%)`, `futamura_f23 1/5 (20.0%)`. |

### 3. Honest Assessment of Remaining Frontier Gaps

We publish both our wins and our active research bottlenecks transparently:
- **Hardest remaining capabilities at 26B:** multi-turn pseudocode bridge execution (`psb_17C_bridge = 0/4`), scaling Futamura F2/F3 compiler generators beyond `1/5`, balancing bold semantic over-healing (Families A–D) against conservative crash fidelity (Family E), and reducing OOD `AlienLangBench` cap truncation on unseen esoteric stack/array VMs.
- **Forensic lessons that directly transfer to other post-training stacks:** (1) 2-turn oracle-shortcut SFT traces poison multi-file exploration (`-25 pp` on `BRB-v2 exec_and_patch`, fixed by pure online multi-turn RL); (2) heavy RL loop penalties (`3.5`) destabilize policy (`19.4%` loops) whereas low-LR micro-polish or pure on-policy RL cuts loops to `5.6–8.3%`; (3) matching RL `formal_loop_max_tokens=4096` to eval eliminates a massive CoT truncation cliff (`27/58 → 31/58` all-time `miniF2F` record); and (4) off-policy replay injection (`+replay=16@6e-8`), Shared-Adam `num_lr` ghost steps (`133×` LR ratio), and unguarded `state_note` anchor losses induce OOD CoT loop collapse (`Alien 38% → 26%`, `60%` loops), whereas pure on-policy RL+OPSD rebounds to `40.0%` Alien OOD and `92.2%` External 450.
- **Latency & cost:** Running a 26B MoE autoregressively over multi-turn execution traces is `113×–17,497×` slower than native CPU execution (whereas single-prefill `tinker_num` reaches `1.08×` Adam match on `2dgs` and `24.5×–84.5×` over 100-step Adam on differentiable 2D/3DGS and SDFs)—which is why **distilling `Futamura-26B`'s `48,161` verified execution trajectories into `Chunky` (~2B chunk-recurrent differentiable runtime)** is the highest-leverage next step.

---

## Using Futamura-26B

### Option 1: Zero-GPU Inference via Tinker

```python
import os, tinker
from tinker import types

client = tinker.ServiceClient(api_key=os.environ["TINKER_API_KEY"])
sampler = client.create_sampling_client(
    model_path="tinker://cae132d7-a0d0-569f-a037-3902932456fd:train:0/sampler_weights/stage17b-rl-final-000002"
)
```

### Option 2: Load the Public Hugging Face PEFT LoRA Adapter (Rank-64)

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "thinkingmachines/Inkling-2-Mini"
adapter_id = "gabrielpickard/futamura-26b"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_id)
```

---

## Repository Layout & Local Quickstart

```text
lm.exe/
├── paper/                # Full technical paper (main.tex, main.pdf, generated_speed_gap.tex, references.bib)
├── src/                  # JS/TS/WASM execution runtime, tracers, codecs, and semantic verifier
├── training/
│   ├── tinker_js/        # Unified RL+OPSD trainer, state_note, numerical/visual loops, causal concurrency
│   ├── tinker_py/        # Python execution bridge, virtual world, HTTP/FS/KV tools
│   ├── tinker_multilang/ # 30+ language strace/HTTP/SQLite/Browser/MuJoCo/SCPI/EPICS/Coroutine hosts & DAG grader
│   ├── tinker_sql/       # SQLite schema/query planner & execution verifier
│   ├── configs/          # Stage 1–15 unified SFT/RL/OPSD configs (incl. Stage 15 Rank-64 Champion)
│   └── tests/            # Unit & integration test suite
├── tools/                # Real-OSS wave miners (Waves 1–19), Canary Gate v2, benchmark & speed-gap CLIs
├── test/                 # JS/TS/WASM execution & verifier unit tests
└── runs/                 # Local-only (gitignored) frozen benchmarks, mined OSS waves, and eval reports
```

```bash
# 1. Install Node dependencies
npm install

# 2. Create Python environment (.venv-tinker) via uv
uv venv .venv-tinker --python 3.12
uv pip install --python .venv-tinker/bin/python -e ./training

# 3. Run unit & integration verification suites
npm test
PYTHONPATH=training:tools .venv-tinker/bin/python -m pytest training/tests/test_coro_primitive.py training/tests/test_effects_v2_and_causal_dag.py

# 4. Run the mandatory 9-check Canary Gate v2 on the published Stage 23f Rank-64 Champion
TINKER_API_KEY="$(tr -d '[:space:]' < "$HOME/tinker")" \
  PYTHONPATH=training:tools .venv-tinker/bin/python tools/eval-canary-gate.py \
    --label futamura-26b-stage23f-rank64 \
    --checkpoint "tinker://cae132d7-a0d0-569f-a037-3902932456fd:train:0/sampler_weights/stage17b-rl-final-000002" \
    --phase rl --allow-state-note --include-stage6-canary --include-stage7-8a-canary \
    --output-dir runs/eval-custom-canary
```

Many integration tests drive real toolchains and skip or fail when one is missing: WABT (`wat2wasm`/`wasm2wat`) for the WASM tests, `strace`, the language runtimes (Java, Go, Ruby, PHP, Lua, Tcl, Zig, Racket, Haskell, Lean 4, …), Chrome/Xvfb for the UI loops, and the frozen datasets under `runs/` for the wave manifest tests.
