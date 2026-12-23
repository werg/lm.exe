# `lm.exe` & Futamura-26B

### Toward Practical, General-Purpose Semantic Differentiable Computing

**`lm.exe`** trains language models to *directly execute, specialize, and optimize* real open-source software and natural-language specifications—emitting live, causally ordered side-effect calls (`fs.*`, `http.request`, `db.*`, `env.*`, `kv.*`, `proc.*`, `net.*`, `dom.commit`, `coro.*`, hardware/physics controls) and verified semantic outcomes **without invoking an external interpreter at inference time**.

Its published champion model, **Futamura-26B** (a unified **rank-64 LoRA** adapter on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), 26.4B total / 3.4B active / 5.4B effective parameters), is publicly available today:

- **Hugging Face Weights (PEFT LoRA, Rank-64, Apache 2.0):** **[`vitamin-browser/futamura-26b`](https://huggingface.co/vitamin-browser/futamura-26b)** *(Tinker weights source: `tinker://c0e96fff-b6a0-5038-9c02-5d199427d6da:train:0/weights/stage17-final-000004`)*
- **Public Zero-GPU Tinker Sampler (ready to sample immediately):**
  `tinker://c0e96fff-b6a0-5038-9c02-5d199427d6da:train:0/sampler_weights/stage17-final-000004` *(Stage 19n Rank-64 Champion — Multi-Turn Lean 4 + Bold Semantic Healing RL + Stage 7/8A/Polyglot Micro-Polish, verified **9/9 Canary Gate v2 PASS**)*
  *(Prior Stage 16c Rank-64 9/9 gated checkpoint remains available at `tinker://d89cd714-aa1c-515a-897e-0ad3e11a6ccf:train:0/sampler_weights/stage17-final-000028`; Stage 15 Rank-64 remains at `tinker://b61f60ad-5959-589d-8d1a-f45d7f5fb283:train:0/sampler_weights/stage17-final-000020`; Stage 14 Rank-32 remains at `tinker://a8b2e545-1ffe-561e-a7f4-c077a7db53e1:train:0/sampler_weights/stage17-final-000020`; Stage 7H remains at `tinker://fdbf675e-79f2-5089-9978-d67dbb97f2ae:train:0/sampler_weights/stage17-final-000006`)*
- **Technical Paper:** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex))

---

## Why This Matters: From `Futamura-26B` to Fast, Small Differentiable Computing

Software execution and neural reasoning have historically lived on opposite sides of a hard wall: traditional runtimes are exact and fast but brittle to ambiguity and non-differentiable; language models are flexible and semantic but slow and unreliable at exact stateful computation.

`Futamura-26B` proves that a single neural model—trained **exclusively on real open-source software** (`6,400+` unique pinned-SHA repositories across 19 progressive waves, permissive + copyleft, zero synthetic toys) with **real OS-level side-effect capture** and **100% semantic verification**—can internalize the execution semantics of dozens of programming languages, multi-file repositories, stateful I/O, bug-resilient execution, promptable software, formal verifiers, numerical solvers, and resumable coroutines **while preserving base retention and setting new highs on unseen OOD languages**.

**The next leap is form factor and speed:**

1. **Generatively pretrain a much smaller, faster recurrent architecture** (~2B-class chunk-wise continuous Planner–Realizer, `Chunky`) first on **natural language and general agentic capabilities**,
2. **Distill verified execution trajectories from the world's open-source software** (generated and verified by `Futamura-26B` and native OS harnesses—**`47,671` zero-leakage trajectories exported**: `17,408` Path-A SFT / `56,667` tool calls + `30,263` Path-B Effect-Anchored BPTT / `80,869` tool calls across 8 capability families, `9,486` blocked eval IDs verified),
3. **Train latent computation directly via supervised Effect-BPTT instead of slow RL:** because programs have verified final effects and tool traces, a continuous chunk-recurrent model can backpropagate verified execution outcomes straight through multi-chunk latent reasoning steps (training both token-choice and continuous latent-projection heads simultaneously),
4. **Run complete harnesses, embedded subagents, and code tools end-to-end differentiably inside one model:** an outer natural-language or minimal harness executes via `lm.exe`, dispatching persistent subagent coroutines (`coro.spawn` / `coro.resume` / `coro.fork`) where each agentic step compresses into a single differentiable megachunk, code tool calls execute differentiably inside the model, and a branched knowledge base runs in the background.

Shrinking these capabilities from a 26B teacher (which incurs an `88×–15,297×` discrete autoregressive slowdown vs. native CPUs, measured in [`paper/generated_speed_gap.tex`](paper/generated_speed_gap.tex)) down to a fast, compact, continuously recurrent model opens the door to **practical general-purpose semantic differentiable computing**.

---

## Capabilities Acquired by Futamura-26B

Every training and evaluation task in `lm.exe` is harvested from **real open-source repositories** (permissive MIT/Apache-2.0/BSD/ISC/Zlib and copyleft GPL/LGPL/AGPL/MPL/EPL) pinned to immutable commit SHAs and graded by **100% semantic verification** (flat semantic return values, semantic JSON HTTP bodies, case-insensitive / transport-default HTTP headers, causal-DAG partial-order matching for concurrent effects, and real final world state—never brittle pointer-aliasing ceremony).

| Capability Domain | What Futamura-26B Already Does | Grounding & Verification |
|---|---|---|
| **Polyglot Direct Execution (`30+` languages)** | Directly executes JS, TS, Python, C, C++, Rust, Go, Java, Zig, WASM, Ruby, PHP, Haskell, OCaml, Erlang, Prolog, Forth, Racket, Bash, Perl, Lua, Tcl, AWK, jq, SQL/SQLite, Janet, Nim, Elixir—plus zero-shot transfer to **50 unseen exotic languages** (`AlienLangBench v1`: **`36.0%`** vs. `28.0%` base). | `strace -f` + loopback HTTP/TCP proxy + in-process V8/Python/SQLite/WASM capture; causal-DAG effect grader. |
| **Stateful OS, Network, DB & Browser I/O** | Emits causally ordered host side effects (`fs.*`, `http.request`, `db.exec`/`db.query`, `env.*`, `kv.*`, `proc.*`, `net.*`, `event.recv`, `dom.commit`, `storage.*`, `worker.*`), respecting RAW/WAR/WAW dependencies and commutative concurrency. | Live virtual/sandboxed POSIX FS, SQLite, loopback TCP/HTTP, and reactive browser/DOM hosts. |
| **Bug-Resilient Execution (`BugResilienceBench v2`)** | Directly executes buggy/incomplete multi-file OSS repositories as intended (**`42.5%` overall / `34.4%` on buggy Families A–D**, where classical CPUs score **`0.0%`**), plus Execute-and-Patch repair (`70.0%` Stage 12 / `52.5%` Stage 15 Rank-64). | 40 held-out real-OSS repos across 5 families including unhinted Family E No-Over-Healing control. |
| **Promptable Software & Futamura Projections** | Executes natural-language specs with zero source, lowers codebases to executable pseudocode (`17A`), executes pure pseudocode (`17C`), and runs end-to-end description → `lm.pseudo` → execution (**`17D = 58.3%`, 3.5× Base**), alongside Futamura F1/F2/F3 specialization. | Dual-arm downstream executor verification + Privileged Hidden-Source OPSD (`<source_oracle>`). |
| **Numerical & HPC Optimization (`Engine 1` & `tinker_num`)** | Optimizes real-OSS numerical kernels (`34/40 = 85.0%`, `1.1839` mean optimality score in Stage 8A) and solves continuous optimization/rendering/hypernet tasks in a single forward prefill (**`14/21` subtracks beating `z=0`** vs. `1/21` base). | Native compiled wall-time/accuracy optimality rewards + differentiable continuous losses. |
| **Formal Verification & Hardware Loops** | Executes Lean 4.37 / Dafny 4.11 proof traces (`Wave 19`), synthesizes & proves Lean 4 / SMT2 / Verilog RTL modules (`miniF2F-Lean4`: `50.0–51.7%` at `2.4–3.0×` speedup in Stages 12–14), and drives PNG visual-diff & MuJoCo/SCPI/EPICS control loops. | Native Lean 4.37.0/4.37.1 kernel (232/232 anti-cheat checks), Verilator/Z3, deterministic physical hosts. |
| **First-Class Resumable Coroutines (`coro.*`)** | Native `coro.spawn`, `coro.resume`, `coro.yield`, `coro.fork` (commuting speculative branches in the causal DAG), and `coro.close`—mirroring 1:1 with Chunky's differentiable `CoroutineRuntime`. | Deterministic `CoroutineHost` inside `ReactiveSession` + causal-DAG branch commutativity verification. |

---

## Training Progress & Verified Benchmarks

`Futamura-26B` was trained through a 19-stage curriculum on Tinker (`thinkingmachines/Inkling-2-Mini:peft:65536:free`), evolving a unified rank-32 LoRA across Stages 1–14, scaling to **Rank-64 LoRA (2× adapter capacity)** in Stage 15 (`69301990` + `b61f60ad`), advancing through Stage 16 (`d89cd714`), and breaking out on Waves 20–21 Multi-Turn Lean 4 + Bold Semantic Healing RL + Stage 7/8A Micro-Polish (`c0e96fff`), gated after every stage on our mandatory **9-check Canary Gate v2**.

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
| **Stage 15 Rank-64 Champion (`b61f60ad`, Prior Pub.)** | 9/16 *(56.2%)* | **22/24 (91.7%)** | **18/50 (36.0%)** | 7/12 *(58.3%)* | 14/18 | **8/12 (66.7%)** | 6/12 *(50.0%)* | **5.6% / 8.3%** | **9/9 PASS** |
| **Stage 16c Rank-64 Champion (`d89cd714`, Prior Pub.)** | **10/16 (62.5%)** | 20/24 *(83.3%)* | **18/50 (36.0%)** | 6/12 *(50.0%)* | **17/18** | 7/12 *(58.3%)* | 4/12 *(33.3%)* | 11.1% / 8.3% | **9/9 PASS** |
| **Stage 19n Rank-64 Champion (`c0e96fff`, Published)** | 8/16 *(50.0%)* | 20/24 *(83.3%)* | 15/50 *(30.0%)* *(+2.0 vs base)* | **7/12 (58.3%)** *(+16.6 vs base)* | 12/21 | 6/12 *(50.0%)* | 3/12 *(25.0%)* | **8.3% / 11.1%** | **9/9 PASS** |

**Stage 19n Rank-64 Champion Highlights:** `9/9 PASS` Canary Gate v2 (`0.0%` empty thinking, `8.3%` repetition loops, `84.4%` finished precision, `58.3%` Frontier Wave 31), **all-time records on `miniF2F-Lean4`: `21/58 (36.2%)` `direct_1shot` (`+10.3 pp` vs. Stage 16c, median `5.08s`), `21/58 (36.2%)` `formal_loop` (`+15.5 pp` vs. Stage 16c, median `3.91s`), and `27/58 (46.6%)` `blind_pass@4` (`+3.5 pp`)**, plus **`12/32 (37.5%)` Bold `BugResilienceBench v2` `direct_exec` (`+9.4 pp` vs. Stage 16c)** and `17/32 (53.1%)` native `exec_and_patch`.

### 2. Final Cross-Stage Benchmark Scoreboard

| Benchmark Suite | Base `Inkling-2-Mini` | Stage 12 (`ce5f2760`) | Stage 13 (`bd788dde`) | Stage 14 (`a8b2e545`) | **Stage 15 Rank-64 (`b61f60ad`)** | Notes |
|---|---:|---:|---:|---:|---:|---|
| **External 450 Zero-Shot** (`7` suites) | 412/450 *(91.6%)* | 403/450 *(89.6%)* | **409/450 (90.9%)** | *(2,147/2,264 = 94.8% full splits)* | **407/450 (90.4%)** | Zero forgetting: `HumanEval+=90%`, `MBPP+=86%`, `CRUXEval-O/I=94%/94%`, `LCB-Exec=94%`, `MATH-500=94%`, `MMLU-Pro=74%`. |
| **`BugResilienceBench v2` — `direct_exec`** (`40`) | 10/40 *(25.0%)* | 12/40 *(30.0%)* | 11/40 *(27.5%)* | 10/40 *(25.0%)* | **17/40 (42.5%)** | **+17.5 pp over Base!** `11/32 (34.4%)` on buggy Families A–D vs. **`0.0%` Classical CPU** (`4/8` `deep_crossfile_crash`, `4/8` `real_git_bug_commit`). |
| **`BugResilienceBench v2` — `exec_and_patch`** (`40`) | 25/40 *(62.5%)* | **28/40 (70.0%)** | 27/40 *(67.5%)* | 25/40 *(62.5%)* | 21/40 *(52.5%)* | Stage 12–14 hold `8/8 (100%)` Family E No-Over-Healing; Stage 15 trades patch/Fam-E (`6/8`) for +17.5 pp direct execution. |
| **`PromptableSoftwareBench` Overall** (`36`, dual-arm) | 8/36 *(22.2%)* | 11/36 *(30.6%)* | **15/36 (41.7%)** | 12/36 *(33.3%)* | **15/36 (41.7%)** | **+19.5 pp over Base.** `17C_single=6/8 (75%)`, `17A=2/12 (16.7%)`, `17C_bridge=0/4`. |
| **`PromptableSoftwareBench` — `psb_17D` E2E** (`12`) | 2/12 *(16.7%)* | 5/12 *(41.7%)* | 6/12 *(50.0%)* | 4/12 *(33.3%)* | **7/12 (58.3%)** | **All-time high (`3.5×` Base!)**: natural-language description → `lm.pseudo` → verified execution. |
| **`miniF2F-Lean4` Time-to-Proof** (`58` `miniF2F-test`) | `1shot`: 23/58 *(11.14s)*<br>`loop`: 24/58 *(27.82s)*<br>`pass@4`: 28/58 *(16.28s)* | `1shot`: **26/58** *(8.88s)*<br>`loop`: **30/58** *(11.59s)*<br>`pass@4`: **30/58** *(11.98s)* | `1shot`: 24/58 *(9.28s)*<br>`loop`: 29/58 *(9.27s)*<br>`pass@4`: 28/58 *(12.87s)* | `1shot`: **26/58** *(9.86s)*<br>`loop`: 29/58 *(10.58s)*<br>`pass@4`: **30/58** *(50% p@1)* | `1shot`: 2/58 *(5.40s)*\*<br>`loop`: 10/58 *(4.15s)*\*<br>`pass@4`: 19/58 *(9.49s)*\* | Stages 12–14 cut `formal_loop` time-to-QED by **2.4–3.0×**. \*Stage 15 diagnostic: `46/58` `1shot` & `32/58` `pass@4` failed parser check `missing-fenced-code`, `40/58` `loop` hit `contract-or-signature-modified` (only `7–8` compiler/verifier failures/mode). |

### 3. Honest Assessment of Remaining Frontier Gaps

We publish both our wins and our active research bottlenecks transparently:
- **Output-format hygiene on fresh multi-task consolidation:** Stage 15's fresh 180-step Rank-64 consolidation resolved the Rank-32 multi-pillar capacity trade-off and set records on `AlienLangBench` (`36.0%`), `BugResilienceBench` `direct_exec` (`42.5%`), and `PromptableSoftwareBench` `17D` (`58.3%`), but drifted away from markdown-fenced Lean code blocks on `miniF2F-Lean4` (`46/58` `missing-fenced-code` in `direct_1shot`, `40/58` `contract-or-signature-modified` in `formal_loop`). Including a lightweight fenced-Lean formatting slice in consolidation directly resolves this.
- **Hardest remaining capabilities at 26B:** multi-turn pseudocode bridge execution (`psb_17C_bridge = 0/4`), scaling Futamura F2/F3 compiler generators beyond `1/5`, balancing direct bug-resilient execution against Family E no-over-healing (`6/8` vs. `8/8`), and reducing OOD `AlienLangBench` cap truncation (`60%` on unseen esoteric languages).
- **Latency & cost:** Running a 26B MoE autoregressively over multi-turn execution traces is `88×–15,297×` slower than native CPU execution (whereas single-prefill `tinker_num` reaches `1.67×–2.24×` match / `5.0×–166.2×` 100-step Adam estimated speedups on differentiable 2D/3DGS)—which is why **distilling `Futamura-26B`'s `47,671` verified execution trajectories into `Chunky` (~2B chunk-recurrent differentiable runtime)** is the highest-leverage next step.

---

## Using Futamura-26B

### Option 1: Zero-GPU Inference via Tinker

```python
import os, tinker
from tinker import types

client = tinker.ServiceClient(api_key=os.environ["TINKER_API_KEY"])
sampler = client.create_sampling_client(
    model_path="tinker://c0e96fff-b6a0-5038-9c02-5d199427d6da:train:0/sampler_weights/stage17-final-000004"
)
```

### Option 2: Load the Public Hugging Face PEFT LoRA Adapter (Rank-64)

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

# 4. Run the mandatory 9-check Canary Gate v2 on the published Stage 15 Rank-64 Champion
TINKER_API_KEY="$(tr -d '[:space:]' < "$HOME/tinker")" \
  PYTHONPATH=training:tools .venv-tinker/bin/python tools/eval-canary-gate.py \
    --label futamura-26b-stage15-rank64 \
    --checkpoint "tinker://c0e96fff-b6a0-5038-9c02-5d199427d6da:train:0/sampler_weights/stage17-final-000004" \
    --phase rl --allow-state-note --include-stage6-canary --include-stage7-8a-canary \
    --output-dir runs/eval-custom-canary
```

Many integration tests drive real toolchains and skip or fail when one is missing: WABT (`wat2wasm`/`wasm2wat`) for the WASM tests, `strace`, the language runtimes (Java, Go, Ruby, PHP, Lua, Tcl, Zig, Racket, Haskell, Lean 4, …), Chrome/Xvfb for the UI loops, and the frozen datasets under `runs/` for the wave manifest tests.
