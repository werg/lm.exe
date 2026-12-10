# `lm.exe` & Futamura-26B

### Toward Practical, General-Purpose Semantic Differentiable Computing

**`lm.exe`** trains language models to *directly execute, specialize, and optimize* real open-source software and natural-language specifications—emitting live, causally ordered side-effect calls (`fs.*`, `http.request`, `db.*`, `env.*`, `kv.*`, `proc.*`, `net.*`, `dom.commit`, `coro.*`, hardware/physics controls) and verified semantic outcomes **without invoking an external interpreter at inference time**.

Its current champion model, **Futamura-26B** (a unified rank-32 LoRA adapter on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), 26.4B total / 3.4B active / 5.4B effective parameters), is publicly available today:

- **Hugging Face Weights (PEFT LoRA, Apache 2.0):** **[`vitamin-browser/futamura-26b`](https://huggingface.co/vitamin-browser/futamura-26b)**
- **Public Zero-GPU Tinker Checkpoint (ready to sample immediately):**
  `tinker://fdbf675e-79f2-5089-9978-d67dbb97f2ae:train:0/sampler_weights/stage17-final-000006` *(Stage 7H verified 8/8 gated champion; Stage 8A RL+OPSD currently in progress at Step 20/24)*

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
| **Numerical & HPC Optimization (`Engine 1`)** | Directly optimizes real-OSS C++/Rust/Go/Python numerical kernels (SIMD/multithreaded solvers, PDEs, SLAM, linear algebra, signal processing), **beating reference OSS speed/accuracy on held-out tasks (`1.1651` mean optimality score)**. | Continuous optimality RL rewards over real compiled binaries, numerical tolerances, and wall-time speedups. |
| **Multi-File Repo Transforms & Mega-OOC Handover** | Navigates large real-OSS repositories on demand (`repo.atlas`, parallel batched `repo.read`, `code.search`), compacts context across multi-window `context.handover` and `<state_note>` checkpoints, and handles out-of-context repos up to 18–21 MB. | Sandboxed Bubblewrap `TransformRepoEnv` + live upstream test suites. |
| **Program-as-Operator & Futamura Projections** | Executes natural-language specs with zero source (`spec_to_exec`), lowers programs to universal executable pseudocode (`lm.pseudo/1`), transpiles across disjoint languages, and performs neural/host interpretation & partial evaluation (Futamura F1/F2/F3). | Dual-arm downstream executor verification + Privileged Hidden-Source OPSD (`<source_oracle>`). |
| **Visual/3D Self-Refining Loops, Formal Proof & Hardware** | Iteratively refines SVG/2D/3D procedural geometry from rendered PNG diffs, synthesizes & proves Lean 4 / Dafny / SMT2 / Verilog RTL modules, and drives physical/instrument control loops (MuJoCo, SCPI, EPICS, CAN). | Headless PNG visual-diff loops, Lean/Verilator/Z3 verifiers, deterministic MuJoCo/SCPI/EPICS hosts. |
| **First-Class Resumable Coroutines (`coro.*`)** | Native `coro.spawn`, `coro.resume`, `coro.yield`, `coro.fork` (commuting speculative branches in the causal DAG), and `coro.close`—mirroring 1:1 with Chunky's differentiable `CoroutineRuntime`. | Deterministic `CoroutineHost` inside `ReactiveSession` + causal-DAG branch commutativity verification. |

---

## Training Progress & Verified Benchmarks

`Futamura-26B` was trained through an 8-stage curriculum on Tinker (`thinkingmachines/Inkling-2-Mini:peft:65536:free`) combining **Hybrid Likelihood / Multi-Turn KL-Regularized RL**, **Specialist On-Policy Self-Distillation (OPSD)**, **Frozen-Reference KL Anchoring**, **On-Policy Prefix Repair**, and a mandatory **8-check Canary Gate** after every stage to guarantee zero catastrophic forgetting.

### 1. Stage-by-Stage Progression vs. Base `Inkling-2-Mini` (Mandatory 8/8 Canary Gate v2)

| Checkpoint / Stage | Pillar 1: Core Polyglot Bridge (`16` canary) | Pillar 2: Base Retention (`Wave 30B+34`, `24`) | Pillar 3: Unseen Transfer (`AlienLangBench`, `50` OOD) | Pillar 4: Frontier Paradigms (`Wave 31`, `12`) | Pillar 5: Continuous `tinker_num` (`21` subtracks) | Pillar 6: Stage 6 Scale & Concurrency (`12`) | Gate Status |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **Base `Inkling-2-Mini`** | — | 21/24 *(87.5%)* | 14/50 *(28.0%)* | 4/12 *(33.3%)* | — | — | Baseline |
| **Tier 1** *(Mainstream Computation)* | 9/16 *(56.3%)* | 20/24 *(83.3%)* | 12/50 *(24.0%)* | 5/12 *(41.7%)* | 1/21 | — | Passed |
| **Tier 2** *(Algos, Formal & Multimodal)* | 7/16 *(43.8%)* | 21/24 *(87.5%)* | 9/50 *(18.0%)* | 5/12 *(41.7%)* | 9/21 | — | Passed |
| **Tier 3C** *(Frontier, Exotic & Self-Healing)* | 11/16 *(68.8%)* | 20/24 *(83.3%)* | 9/50 *(18.0%)* | 7/12 *(58.3%)* | 13/21 | — | Passed |
| **Stage 6B** *(Realism & Repo Scale)* | 10/16 *(62.5%)* | 22/24 *(91.7%)* | 9/50 *(18.0%)* | 6/12 *(50.0%)* | 13/21 | — | Passed |
| **Stage 7H — Futamura-26B (Published)** | **11/16 (68.8%)** | **23/24 (95.8%)** *(Wave 34: **100%**)* | **16/50 (32.0%)** *(+4.0 vs base)* | **6/12 (50.0%)** *(+16.7 vs base)* | **15/21** | **8/12 (66.7%)** | **8/8 PASS** |

**Stage 7H CoT Health (36 gated Pillar 2+4 tasks):** `0.0%` empty thinking (`0/36`), `13.9%` cap truncation (`5/36`), `11.1%` repetition loops (`4/36`), **`93.5%` finished precision (`29/31`)**.

### 2. Held-Out Domain & Frontier Suites (`Stage 7H` Champion)

| Held-Out Benchmark Suite | Pass Rate | Highlights & Notes |
|---|---:|---|
| **Stage 8A Numerical & Stretch Baseline (`57` tasks)** | **44/57 (77.2%)** | **`stage8a_numerical`: 34/40 (85.0%)** with **`1.1651` mean optimality score** (surpassing reference OSS baselines); **`stage8a_deep_stretch_v2`: 8/12 (66.7%)**; **`stage8a_formal_rtl_reactive`: 2/5 (40.0%)**. |
| **Stateful Systems Bridge (`Wave 55`, `24` tasks)** | **9/24 (37.5%)** | **`c_syscall_stateful`: 5/6 (83.3%)** (`66.7%` causal pairs); **`bash_exit_pipeline_stateful`: 4/6 (66.7%)**; hard concurrent reactive & lazy WASM remain active frontier targets. |
| **Stage 5–7 Multi-File Operator Suite (`296` tasks)** | **95/296 (32.1%)** | **`pseudo`: 14/32 (43.8%)**, **`stage6_unified`: 52/140 (37.1%)**, **`stage7_unified`: 11/30 (36.7%)**, **`interpreter`: 11/48 (22.9%)**, **`transpile_disjoint`: 2/9 (22.2%)**, **`specialize`: 5/32 (15.6%)**; **`futamura_f23`: 0/5** (active frontier target). |
| **Stage 8A Live RL+OPSD (In Progress — Step 20/24)** | *Live* | Adds **Waves 4–7** (extreme MT/SIMD numerical, stripped `-O3 -flto` binaries, 18–21 MB mega-OOC repos, compact `<state_note>`, `coro.*` subagent/fork harnesses, 3D visual-loop). Live training has reached `50.0%` interactive vloop pass, `68.8%–75.0%` single-turn pass, `304+` clean on-policy distill trajectories, and will be evaluated on the expanded **397-task** held-out suite + Canary Gate v2 upon Step 24 completion. |

### 3. Honest Assessment of Remaining Frontier Gaps

We publish both our wins and our active research bottlenecks transparently:
- **Hardest remaining capabilities at 26B:** self-applying Futamura F2/F3 compiler generators (`0/5` held-out), stripped/compressed multi-function WASM binaries, long-horizon concurrent browser workers/OPFS, and multi-phase `<state_note>` compaction without over-thinking.
- **Latency & cost:** Running a 26B MoE autoregressively over multi-turn execution traces takes tens of seconds per task—which is precisely why **distilling `Futamura-26B`'s verified execution trajectories into a small, chunk-recurrent differentiable architecture** is the highest-leverage next step.

---

## Using Futamura-26B

### Option 1: Zero-GPU Inference via Tinker

```python
import os, tinker
from tinker import types

client = tinker.ServiceClient(api_key=os.environ["TINKER_API_KEY"])
sampler = client.create_sampling_client(
    model_path="tinker://fdbf675e-79f2-5089-9978-d67dbb97f2ae:train:0/sampler_weights/stage17-final-000006"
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

# 3. Run unit & integration verification suites
npm test
PYTHONPATH=training:tools .venv-tinker/bin/python -m pytest training/tests/test_coro_primitive.py training/tests/test_effects_v2_and_causal_dag.py

# 4. Run the mandatory 8-check Canary Gate on any Tinker checkpoint
TINKER_API_KEY="$(tr -d '[:space:]' < "$HOME/tinker")" \
  PYTHONPATH=training:tools .venv-tinker/bin/python tools/eval-canary-gate.py \
    --label futamura-26b-check \
    --checkpoint "tinker://fdbf675e-79f2-5089-9978-d67dbb97f2ae:train:0/sampler_weights/stage17-final-000006" \
    --phase rl --allow-state-note --include-stage6-canary \
    --output-dir runs/eval-custom-canary
```
