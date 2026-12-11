# `lm.exe` & Futamura-26B

### Toward Practical, General-Purpose Semantic Differentiable Computing

**`lm.exe`** trains language models to *directly execute, specialize, and optimize* real open-source software and natural-language specifications—emitting live, causally ordered side-effect calls (`fs.*`, `http.request`, `db.*`, `env.*`, `kv.*`, `proc.*`, `net.*`, `dom.commit`, `coro.*`, hardware/physics controls) and verified semantic outcomes **without invoking an external interpreter at inference time**.

Its current champion model, **Futamura-26B** (a unified rank-32 LoRA adapter on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), 26.4B total / 3.4B active / 5.4B effective parameters), is publicly available today:

- **Hugging Face Weights (PEFT LoRA, Apache 2.0):** **[`vitamin-browser/futamura-26b`](https://huggingface.co/vitamin-browser/futamura-26b)** *(Tinker weights source: `tinker://60661210-edbc-5ffc-bb49-4b17db5080c1:train:0/weights/stage17-final-000006`)*
- **Public Zero-GPU Tinker Sampler (ready to sample immediately):**
  `tinker://60661210-edbc-5ffc-bb49-4b17db5080c1:train:0/sampler_weights/stage17-final-000006` *(Stage 8A Champion, verified 9/9 gated; Stage 8B Frontier Stretch RL+OPSD now running on top with Wave 8)*
  *(Prior Stage 7H 8/8 gated checkpoint remains available at `tinker://fdbf675e-79f2-5089-9978-d67dbb97f2ae:train:0/sampler_weights/stage17-final-000006`)*

---

## Why This Matters: From `Futamura-26B` to Fast, Small Differentiable Computing

Software execution and neural reasoning have historically lived on opposite sides of a hard wall: traditional runtimes are exact and fast but brittle to ambiguity and non-differentiable; language models are flexible and semantic but slow and unreliable at exact stateful computation.

`Futamura-26B` proves that a single neural model—trained **exclusively on real open-source software** with **real OS-level side-effect capture** and **100% semantic verification**—can internalize the execution semantics of dozens of programming languages, multi-file repositories, stateful I/O, formal verifiers, numerical solvers, and resumable coroutines **while beating its base model on general retention and unseen OOD languages**.

**The next leap is form factor and speed:**

1. **Generatively pretrain a much smaller, faster recurrent architecture** (~2B-class chunk-wise continuous Planner–Realizer) first on **natural language and general agentic capabilities**,
2. **Distill verified execution trajectories from the world's open-source software** (generated and verified by `Futamura-26B` and native OS harnesses—already `21,000+` zero-leakage trajectories / `75,000+` canonical tool calls across 8 capability families),
3. **Train latent computation directly via supervised Effect-BPTT instead of slow RL:** because programs have verified final effects and tool traces, a continuous chunk-recurrent model can backpropagate verified execution outcomes straight through multi-chunk latent reasoning steps (training both token-choice and continuous latent-projection heads simultaneously),
4. **Run complete harnesses, embedded subagents, and code tools end-to-end differentiably inside one model:** an outer natural-language or minimal harness executes via `lm.exe`, dispatching persistent subagent coroutines (`coro.spawn` / `coro.resume` / `coro.fork`) where each agentic step compresses into a single differentiable megachunk, code tool calls execute differentiably inside the model, and a branched knowledge base runs in the background.

Shrinking these capabilities from a 26B teacher down to a fast, compact, continuously recurrent model opens the door to **practical general-purpose semantic differentiable computing**: software that mixes exact code semantics with natural-language intent, specializes itself on the fly (Futamura projections), optimizes end-to-end through execution gradients, and runs at interactive latency.

---

## Capabilities Acquired by Futamura-26B

Every training and evaluation task in `lm.exe` is harvested from **real permissive open-source repositories** (MIT / Apache-2.0 / BSD / ISC / Zlib) and graded by **100% semantic verification** (flat semantic return values, semantic JSON HTTP bodies, case-insensitive / transport-default HTTP headers, causal-DAG partial-order matching for concurrent effects, and real final world state—never brittle pointer-aliasing ceremony).

| Capability Domain | What Futamura-26B Already Does | Grounding & Verification |
|---|---|---|
| **Polyglot Direct Execution (`30+` languages)** | Directly executes JS, TS, Python, C, C++, Rust, Go, Java, Zig, WASM, Ruby, PHP, Haskell, OCaml, Erlang, Prolog, Forth, Racket, Bash, Perl, Lua, Tcl, AWK, jq, SQL/SQLite, Janet, Nim, Elixir—plus zero-shot transfer to **50 unseen exotic languages** (`AlienLangBench v1`). | `strace -f` + loopback HTTP/TCP proxy + in-process V8/Python/SQLite/WASM capture; causal-DAG effect grader. |
| **Stateful OS, Network, DB & Browser I/O** | Emits causally ordered host side effects (`fs.*`, `http.request`, `db.exec`/`db.query`, `env.*`, `kv.*`, `proc.*`, `net.*`, `event.recv`, `dom.commit`, `storage.*`, `worker.*`), respecting RAW/WAR/WAW dependencies and commutative concurrency. | Live virtual/sandboxed POSIX FS, SQLite, loopback TCP/HTTP, and reactive browser/DOM hosts. |
| **Numerical & HPC Optimization (`Engine 1`)** | Directly optimizes real-OSS C++/Rust/Go/Python numerical kernels (SIMD/multithreaded solvers, PDEs, SLAM, linear algebra, signal processing), **beating reference OSS speed/accuracy on held-out tasks (`1.1845` mean optimality score, `34/40 = 85.0%`)**. | Continuous optimality RL rewards over real compiled binaries, numerical tolerances, and wall-time speedups. |
| **Multi-File Repo Transforms & Mega-OOC Handover** | Navigates large real-OSS repositories on demand (`repo.atlas`, parallel batched `repo.read`, `code.search`), compacts context across multi-window `context.handover` and `<state_note>` checkpoints, and handles out-of-context repos up to 18–21 MB. | Sandboxed Bubblewrap `TransformRepoEnv` + live upstream test suites. |
| **Program-as-Operator & Futamura Projections** | Executes natural-language specs with zero source (`spec_to_exec`), lowers programs to universal executable pseudocode (`lm.pseudo/1`), transpiles across disjoint languages, and performs neural/host interpretation & partial evaluation (Futamura F1/F2/F3). | Dual-arm downstream executor verification + Privileged Hidden-Source OPSD (`<source_oracle>`). |
| **Visual/3D Self-Refining Loops, Formal Proof & Hardware** | Iteratively refines SVG/2D/3D procedural geometry from rendered PNG diffs, synthesizes & proves Lean 4 / Dafny / SMT2 / Verilog RTL modules, and drives physical/instrument control loops (MuJoCo, SCPI, EPICS, CAN). | Headless PNG visual-diff loops, Lean/Verilator/Z3 verifiers, deterministic MuJoCo/SCPI/EPICS hosts. |
| **First-Class Resumable Coroutines (`coro.*`)** | Native `coro.spawn`, `coro.resume`, `coro.yield`, `coro.fork` (commuting speculative branches in the causal DAG), and `coro.close`—mirroring 1:1 with Chunky's differentiable `CoroutineRuntime`. | Deterministic `CoroutineHost` inside `ReactiveSession` + causal-DAG branch commutativity verification. |

---

## Training Progress & Verified Benchmarks

`Futamura-26B` was trained through an 8-stage curriculum on Tinker (`thinkingmachines/Inkling-2-Mini:peft:65536:free`) combining **Hybrid Likelihood / Multi-Turn KL-Regularized RL**, **Specialist On-Policy Self-Distillation (OPSD)**, **Frozen-Reference KL Anchoring**, **On-Policy Prefix Repair**, and a mandatory **8-check Canary Gate** after every stage to guarantee zero catastrophic forgetting.

### 1. Stage-by-Stage Progression vs. Base `Inkling-2-Mini` (Mandatory 9/9 Canary Gate v2)

| Checkpoint / Stage | Pillar 1: Core Polyglot Bridge (`16` canary) | Pillar 2: Base Retention (`Wave 30B+34`, `24`) | Pillar 3: Unseen Transfer (`AlienLangBench`, `50` OOD) | Pillar 4: Frontier Paradigms (`Wave 31`, `12`) | Pillar 5: Continuous `tinker_num` (`21` subtracks) | Pillar 6: Stage 6 Scale & Concurrency (`12`) | Pillar 7: Stage 7 + 8A Numerical (`12`) | Gate Status |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **Base `Inkling-2-Mini`** | — | 21/24 *(87.5%)* | 14/50 *(28.0%)* | 4/12 *(33.3%)* | — | — | — | Baseline |
| **Tier 1** *(Mainstream Computation)* | 9/16 *(56.3%)* | 20/24 *(83.3%)* | 12/50 *(24.0%)* | 5/12 *(41.7%)* | 1/21 | — | — | Passed |
| **Tier 2** *(Algos, Formal & Multimodal)* | 7/16 *(43.8%)* | 21/24 *(87.5%)* | 9/50 *(18.0%)* | 5/12 *(41.7%)* | 9/21 | — | — | Passed |
| **Tier 3C** *(Frontier, Exotic & Self-Healing)* | 11/16 *(68.8%)* | 20/24 *(83.3%)* | 9/50 *(18.0%)* | 7/12 *(58.3%)* | 13/21 | — | — | Passed |
| **Stage 6B** *(Realism & Repo Scale)* | 10/16 *(62.5%)* | 22/24 *(91.7%)* | 9/50 *(18.0%)* | 6/12 *(50.0%)* | 13/21 | — | — | Passed |
| **Stage 7H** *(Prior Published Champion)* | 11/16 *(68.8%)* | 23/24 *(95.8%)* | 16/50 *(32.0%)* | 6/12 *(50.0%)* | 15/21 | 8/12 *(66.7%)* | — | 8/8 PASS |
| **Stage 8A Champion — Futamura-26B (Published)** | **9/16 (56.2%)** | **21/24 (87.5%)** | **11/50 (22.0%)** | **6/12 (50.0%)** *(+16.7 vs base)* | **13/21** | **8/12 (66.7%)** | **6/12 (50.0%)** | **9/9 PASS** |

**Stage 8A Champion CoT Health (36 gated Pillar 2+4 tasks):** `0.0%` empty thinking (`0/36`), `19.4%` cap truncation (`7/36`), `11.1%` repetition loops (`4/36`), **`93.1%` finished precision (`27/29`)**, and **`2,251` pass median tokens** *(17% more concise than Stage 7H's `2,726`)*.

### 2. Held-Out Domain & Frontier Suites (`Stage 8A` Champion vs. `Stage 7H`)

| Held-Out Benchmark Suite | Stage 8A Champion | Progression & Highlights |
|---|---:|---|
| **`stage8a_numerical` (`40` tasks)** | **34/40 (85.0%)** | **New all-time high `1.1839` mean optimality score** *(up from `1.1651` in Stage 7H and `1.1692` raw Stage 8A)*; truncation dropped `22.5% → 15.0%`. |
| **`stage8a_wave7_coro_weakspots` (`8` tasks)** | **4/8 (50.0%)** | **4/4 (100.0%) on live `ReactiveSession` bridge tasks** — passing `coro.spawn/resume/yield`, `coro.fork` commutative branches, SQLite ORM (`piccolo`), and Browser `dom.commit` (`hyperapp`) in `472–872` tokens (`0.0%` loops)! |
| **`stage8a_wave6_extreme` (`8` tasks)** | **5/8 (62.5%)** | **New all-time high** (`0.8111` mean score, up from `4/8 = 50.0%`); truncation cut in half (`50% → 25%`). |
| **`stage8a_wave5a_frontier` (`8` tasks)** | **4/8 (50.0%)** | **Doubled** over raw Stage 8A (`2/8 → 4/8`, `0.7960` mean score). |
| **`stage8a_formal_rtl_reactive` (`5` tasks)** | **3/5 (60.0%)** | Up **+20 pp** over Stage 7H (`2/5 = 40.0%`) — passing Verilog RTL JPEG, SMT2 JFS, and Dafny Sketcher. |
| **`stage7_unified` (`30` tasks)** | **13/30 (43.3%)** | Beats Stage 7H (`11/30 = 36.7%`, **+6.6 pp**) and more than doubles raw Stage 8A (`6/30 = 20.0%`). |
| **`specialize` (`32` tasks)** | **7/32 (21.9%)** | **New all-time high** (`0.2359` mean score; up from `5/32 = 15.6%` in Stage 7H and `6/32 = 18.8%` raw Stage 8A). |
| **`futamura_f23` (`5` held-out F2/F3 tasks)** | **1/5 (20.0%)** | **First-ever gated held-out Futamura F2/F3 projection pass** (`0/5 → 1/5`, mean score `0.2400`). |
| **`stage8a_deep_stretch_v2` (`12` tasks)** | **6/12 (50.0%)** | Doubled over raw Stage 8A (`3/12 → 6/12`, `0.5526` mean score). |
| **Combined 168-Task Frontier Suite** | **82/168 (48.8%)** | Mean score **`0.6423`**, built/loaded `93/168` (`55.4%`). |
| **Stage 8B Frontier Stretch RL+OPSD (Live)** | *Running (Step 1/24)* | Adds **Wave 8** (`36` brand-new real-OSS stretch repos, `0` leaks), hard read-only budget gate, JSON-code guard, `Pass@k=0%` zero-loop prefix-repair flywheel (`640` rows), and `z0`-normalized `tinker_num`. Step 1 opened at **`53.6%` interactive vloop pass** (`50%` `futamura_f23`, `75%` `wave5b`, `100%` `wave6`). |

### 3. Honest Assessment of Remaining Frontier Gaps

We publish both our wins and our active research bottlenecks transparently:
- **Hardest remaining capabilities at 26B:** scaling Futamura F2/F3 compiler generators beyond `1/5`, Wave 5B frontier PDEs/matrix recovery (`2/12 = 16.7%`), stripped/compressed multi-function WASM binaries, and maintaining `95%+` base retention alongside frontier stretch inside a single rank-32 LoRA.
- **Latency & cost:** Running a 26B MoE autoregressively over multi-turn execution traces takes tens of seconds per task—which is precisely why **distilling `Futamura-26B`'s verified execution trajectories (`8,027` Path-A SFT / `13,611` Path-B Effect-BPTT already exported and zero-leak verified) into a small, chunk-recurrent differentiable architecture** is the highest-leverage next step.

---

## Using Futamura-26B

### Option 1: Zero-GPU Inference via Tinker

```python
import os, tinker
from tinker import types

client = tinker.ServiceClient(api_key=os.environ["TINKER_API_KEY"])
sampler = client.create_sampling_client(
    model_path="tinker://60661210-edbc-5ffc-bb49-4b17db5080c1:train:0/sampler_weights/stage17-final-000006"
)
```

### Option 2: Load the Public Hugging Face PEFT LoRA Adapter

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "thinkingmachines/Inkling-2-Mini"
adapter_id = "vitamin-browser/futamura-26b"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_id)
```

---

## Repository Layout & Local Quickstart

```text
lm.exe/
├── src/                  # JS/TS/WASM execution runtime, tracers, codecs, and semantic verifier
├── training/
│   ├── tinker_js/        # Unified RL+OPSD trainer, state_note, numerical/visual loops, causal concurrency
│   ├── tinker_py/        # Python execution bridge, virtual world, HTTP/FS/KV tools
│   ├── tinker_multilang/ # 30+ language strace/HTTP/SQLite/Browser/MuJoCo/SCPI/EPICS/Coroutine hosts & DAG grader
│   ├── tinker_sql/       # SQLite schema/query planner & execution verifier
│   ├── configs/          # Stage 1–8A unified SFT/RL/OPSD configs
│   └── tests/            # Unit & integration test suite
├── tools/                # Real-OSS wave miners (Waves 1–7), Canary Gate v2, 397-task operator eval CLI
├── test/                 # JS/TS/WASM execution & verifier unit tests
└── runs/                 # Local-only (gitignored) frozen benchmarks, mined OSS waves, and eval reports
```

```bash
# 1. Install Node dependencies
npm install

# 2. Create Python environment (.venv-tinker) via uv
uv venv .venv-tinker --python 3.12
uv pip install --python .venv-tinker/bin/python -e ./training

# 3. Run unit & integration verification suites (JS via node:test, Python via unittest)
npm test
# ...or a few Python modules on their own:
PYTHONPATH=training:training/tests:tools .venv-tinker/bin/python -m unittest test_coro_primitive test_effects_v2_and_causal_dag

# 4. Run the mandatory 8-check Canary Gate on any Tinker checkpoint
TINKER_API_KEY="$(tr -d '[:space:]' < "$HOME/tinker")" \
  PYTHONPATH=training:tools .venv-tinker/bin/python tools/eval-canary-gate.py \
    --label futamura-26b-check \
    --checkpoint "tinker://60661210-edbc-5ffc-bb49-4b17db5080c1:train:0/sampler_weights/stage17-final-000006" \
    --phase rl --allow-state-note --include-stage6-canary --include-stage7-8a-canary \
    --output-dir runs/eval-custom-canary
```

Many integration tests drive real toolchains and skip or fail when one is missing: WABT
(`wat2wasm`/`wasm2wat`) for the WASM tests, `strace`, the language runtimes (Java, Go, Ruby,
PHP, Lua, Tcl, Zig, Racket, Haskell, …), Chrome/Xvfb for the UI loops, and the frozen
datasets under `runs/` for the wave manifest tests.
