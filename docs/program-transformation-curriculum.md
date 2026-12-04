# Universal Program Transformation, Interpreter Synthesis & Futamura Projections

> **Mission**: Upgrade `lm.exe` from a polyglot program executor into a **Universal Computational Metaprogrammer** — a single unified model that can read and encode entire repositories, transpile real-world codebases across arbitrary languages and paradigms, compile whole codebases into ultra-compact executable pseudocode and run them neurally, synthesize executable and pseudocode interpreters for **400+ programming languages** from specs and examples, partially evaluate arbitrary stateful programs for speed and compactness, and execute **all three Futamura projections** end-to-end.

**Current dataset release.** The four Stage 5 specialist recipes use the ordinary Stage17B trainer. The portable course contains 35,227 verified training rows across 121 sources and 239 pinned upstream repositories. The full pools contain 164 transpilation, 8,487 pseudocode, 22,033 interpreter and 4,543 specialization rows. Deterministic source caps and balancing select 3,978 rows per complete set of four recipes. The capability review reports native execution, teacher provenance, frozen model results and remaining collection targets for each operator. [Course verification](../tools/operator_portfolio/README.md#registered-specialist-inputs) · [Capability and collection review](operator-training-course-review.md)


This document replaces the earlier conservative draft with an ambitious, high-volume, zero-shortcut engineering and training architecture grounded in `lm.exe`'s real infrastructure and disciplined training standards: **real open-source programs only, 100% semantic verification, clean-room anti-cheat grading, isolated specialist RL distilled back into a single KL-anchored unified generalist, and strict Canary Gate promotion**.

---

## 0. The Grand Unifying Paradigm: Computations That Emit & Run Runnable Repositories

Every capability in this curriculum shares **one unified computational primitive** inside `lm.exe`:

1. **A *Runnable Repository* (`RepoArtifact`) is a first-class computational value.**
   - Just as existing `lm.exe` tasks emit filesystem/HTTP/DB side effects and return a semantic value, a **transformation episode** operates on an immutable source tree `src://` and mutates a target workspace `dst://` through `repo.edit` writes and `repo.run_test` public checks, terminating with a typed artifact handle:
     ```json
     {
       "kind": "runnable_repo",
       "artifact_id": "sha256:...",
       "language": "rust | python | lm.pseudo | wasm | ...",
       "entry": "src/main.rs",
       "build_cmd": ["cargo", "build", "--release"],
       "run_interface": { "kind": "cli | library | http_service | wasm_abi | pseudo_apply", "exports": [...] }
     }
     ```
2. **Every emitted artifact is executed in a clean downstream episode on unseen inputs.**
   - A separate, clean-room episode mounts `dst://` (with the source runtime **physically absent** for native transpilation!), feeds **unseen dynamic inputs and fresh initial world states**, observes public semantic outputs + fuzzy causal side-effects + latency/footprint, and grades the composition end-to-end against native source execution.
3. **All four pillars compose into one closed loop — The Grand Composition:**
   $$\underbrace{\text{Spec}(L) + \text{Examples}(L)}_{\text{400+ Real Languages}} \xrightarrow{\text{Interpreter Encoder}} I_L \xrightarrow{\text{Futamura 3 Cogen } G} C_L \xrightarrow{\text{Compile}(P)} T_P \xrightarrow{\text{Run}(D)} \text{Verified Output + Effects}$$
   and in parallel through our **Learned Semantic IR (`lm.pseudo`)**:
   $$\text{SourceRepo}_{L_1} \xrightarrow{\text{EncodePseudo}} \text{PseudoRepo} \xrightarrow{\text{ApplyPseudo}(D) \text{ or } \text{Emit}_{L_2}} \text{Verified Execution or TargetRepo}_{L_2}.$$

**Implementation checkpoint.** A transformation episode writes real files under `dst://`. The final `runnable_repo` descriptor binds the tree, target entry, language, build arguments and run interface. Public and concealed verifiers build fresh checkouts. In the Ruby CSV to Go pilot an ordinary-shell teacher produced two required Go files, a module manifest and the exact upstream license. Both incremental student edits and a one-response edit object restored the same tree and passed the independent fixtures. The model's ability to produce either independently is measured separately. [Writing evidence](../tools/transform_curriculum/shell_teacher/README.md) · [Audit of the four operators and collection priorities](operator-training-course-review.md)

---

## 1. Whole-Codebase Encoding: Deep Audit & Redesign (`Repo Atlas v2`)

Everything in this plan — multi-module transpilation, whole-codebase pseudocode, multi-file interpreter synthesis, and whole-program specialization — hinges on whether the model can **ingest, reason over, edit, and hand over a 50-to-1,000-file repository cleanly inside 65K-token windows without thrashing, re-reading, or losing interface invariants**.

### 1.1 Honest Audit of Current `lm.exe` Codebase Infrastructure (~8,050 LOC)

We audited all four existing loaders and environments in this repository:
- [training/tinker_py/codebase.py](../training/tinker_py/codebase.py) (`1,948` LOC)
- [training/tinker_multilang/codebase.py](../training/tinker_multilang/codebase.py) (`1,971` LOC)
- [src/training/tinker-codebase.js](../src/training/tinker-codebase.js) (`2,178` LOC)
- [training/tinker_multimodal/large_repo_env.py](../training/tinker_multimodal/large_repo_env.py) (`1,960` LOC)
- Plus [training/tinker_py/repo_pages.py](../training/tinker_py/repo_pages.py), [training/tinker_multilang/artifact_handles.py](../training/tinker_multilang/artifact_handles.py), and [tools/ast-to-pseudocode.mjs](../tools/ast-to-pseudocode.mjs).

**What already works well:**
- `code.load` supports `mode: "file" | "range" | "symbol" | "outline" | "imports"` with parallel batching and UTF-8 cursor paging (`repo_pages.py` binds cursors to content+mode SHA-256 revisions).
- `artifact_handles.py` provides typed non-destructive inspection (`artifact.inspect` / `artifact.slice`) for SQLite, WASM, ELF, GeoTIFF, MatrixMarket, MILP, VCD, and media binaries without blowing up the context window.
- `LargeRepoExecLoopEnv` already exposes `repo.list`, `repo.search`, `repo.read`, `repo.edit`, `repo.run_test`, and `context.handover` on 50–428-file real OSS repos (Wave 41).

**Five structural bottlenecks that MUST be fixed to make whole-codebase transformation world-class:**

| Bottleneck | What Exists Today | Why It Hurts Transformation & Scale |
|---|---|---|
| **1. Fragmented single-tree tool surfaces** | Bridge uses parallel-batched read-only `code.*`; `LargeRepoExecLoopEnv` uses single-call-per-turn `repo.*` (`format_large_repo_contract` literally restricts to *"emit ONLY ONE tool call block per turn"*). | Translating a 40-file repo one tool call per turn wastes 80+ turns; transformation inherently needs **two live trees** (`src://` immutable + `dst://` mutable) with **parallel batched reads & writes**. |
| **2. Flat file trees with zero dependency/call/SCC topology** | `build_compact_repo_tree` prints only `filename (lines, bytes)`. `render_repo_manifest` lists raw symbol names without types, callers, callees, or build/import edges. | The model has to guess which files are leaves vs orchestrators, repeatedly opening files to chase imports, and frequently writes target modules in the wrong order, causing cascading signature mismatches. |
| **3. No interface/effect signatures or dynamic reachability** | Outlines show declarations only — no inferred/declared parameter/return types, no host-effect annotations (`fs`/`http`/`db`/`proc`/`ffi`), and no dynamic coverage trace showing hot paths vs dead code. | In transpilation & partial evaluation, knowing *which modules perform external I/O* vs *pure computation* is the #1 piece of semantic information! |
| **4. Unstructured `context.handover` across windows** | `context.handover` passes free-text `{state: ...}` without an enforced machine-checked ledger of emitted target files, exported target interfaces, or remaining SCC queue. | When translating a 120-file repo across 3 context windows, Window 2 forgets exact struct/function signatures emitted in Window 1 and wastes turns re-reading `dst://`. |
| **5. Lossy pseudocode synopsis** | [tools/ast-to-pseudocode.mjs](../tools/ast-to-pseudocode.mjs) hard-truncates expressions (`compactText(..., 80/90)`, `slice(0, 6)` object keys, `maxChars=3500`). | Useful only for Wave 18 navigation hints — completely unexecutable as a whole-codebase semantic IR. |

### 1.2 The Upgrade: Model-Native Whole-Codebase Encoding (`Repo Atlas v2`)

We unify all loaders (`tinker_py`, `tinker_multilang`, `tinker-codebase.js`, `large_repo_env.py`) around a single **Dual-Tree Computational Workspace (`src://` + `dst://`)** and a **4-Tier Progressive Repo Atlas** designed explicitly for LLM attention and 65K context budgets:

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ L0 — Repo Atlas (~800–2,000 tokens, ALWAYS in Turn-1 prompt)                 │
│  • Build targets, entry points, CLI/HTTP/ABI public boundary, test commands  │
│  • Strongly Connected Components (SCC) Condensation DAG in topological order │
│    (Leaves → Mid-tier → Orchestrators → Entry points, with LOC & file counts)│
│  • Effect Profile per subsystem (PURE vs FS / HTTP / DB / PROC / FFI / SIMD) │
│  • Dynamic Coverage Heat Overlay (reachable files & hot functions from       │
│    captured real runs, clearly separated from static-only paths)             │
│  • Non-code asset table (schemas, SQL, proto, grammars, fixtures, binaries)  │
├──────────────────────────────────────────────────────────────────────────────┤
│ L1 — Module Interface & Effect Cards (on-demand via `repo.atlas`)            │
│  • Per-file compact contract: imports (resolved paths), exports + signatures │
│    + types (Tree-sitter + compiler metadata where available), mutability &   │
│    host effects, callers/callees (`graph.callers`, `graph.callees`),         │
│    and data-structure layouts (~40–120 tokens/module — 100 files fit in 8K!) │
├──────────────────────────────────────────────────────────────────────────────┤
│ L2 — Batched Structural Slices (`repo.load` parallel multi-request)          │
│  • Full parallel batching (`<= 12` requests/turn) across `src://` & `dst://` │
│  • Modes: `file`, `range`, `symbol`, `outline`, `imports`, `call_slice`      │
│    (transitive k-hop symbol closure!), `diff`, `search` (`rg` + AST-grep)    │
├──────────────────────────────────────────────────────────────────────────────┤
│ L3 — Exact Paged Bytes & Binary Artifacts (`repo_pages.py` + `artifact.*`)   │
│  • Hard-bounded byte paging with SHA-256 revision cursors (Python/JS/Polyglot│
│    conformance parity — handles minified 1-liners, Unicode, binary assets)   │
│  • Typed `artifact.inspect` / `artifact.slice` for SQLite/WASM/ELF/media     │
└──────────────────────────────────────────────────────────────────────────────┘
```

**Three game-changing model-friendly ergonomics baked directly into the workspace:**

1. **Bottom-Up SCC Translation & Live `dst://.lmexe_contracts.json` Registry**:
   - Whenever the model writes or updates a module in `dst://`, the workspace automatically extracts its lightweight **Target Interface Card** (exported types, function signatures, module paths, and latest compile/unit-test status) into a live contract index.
   - Across `context.handover` boundaries, the new window automatically receives: (a) the L0 Repo Atlas with `[DONE/VERIFIED]`, `[IN_PROGRESS]`, `[TODO]` badges on every SCC node, (b) the compact Target Interface Cards for all already-emitted dependencies, (c) the last compiler/test/semantic-diff errors, and (d) the exact working `dst://` revision digest.
   - **Result**: Window 3 translating `src/server.rs` NEVER needs to re-read the full body of already-verified leaf modules `src/codec.rs` or `src/storage.rs` — it sees their exact verified Rust signatures in 150 tokens!
2. **Parallel Batched Read + Atomic Multi-File Write/Patch (`repo.write_batch` / `repo.edit_batch`)**:
   - Lift `LargeRepoExecLoopEnv`'s 1-tool-call-per-turn ceiling to match Bridge's parallel tool calling: read 6 source modules in parallel, write 4 target modules in one atomic turn, then trigger `repo.build_and_test` in the next turn!
3. **Quantitative Ablation Harness (Prove Every Token Earned Its Keep)**:
   - On Wave 41 (32 repos, 50–428 files) + our new multi-file transpilation dev split, benchmark at equal model & token budget: (a) raw inline source (where it fits), (b) legacy flat manifest + 1-call `repo.*`, vs (c) **Repo Atlas v2 + parallel batching + typed handover**. Track complete-task pass rate, tokens read, redundant reads, cross-module signature-mismatch errors, and multi-window completion rate.

---

### 1.3 Evidence from the preliminary implementation

The editable workspace now supports batched structural reads, exact byte pages, test commands, manual handover, automatic context compaction and content-addressed restoration. On the existing eight-repository Wave 41 split, the Tier 3C checkpoint passed 16/16 repairs with the stored opening prompt and the new tools. An expanded opening prompt scored 14/16 and 15/16 across two runs at the same budget. All inline checkouts exceeded 65,536 tokens. Scripted recovery passed 8/8 coordinated repairs in fresh workspaces. At 6,144 tokens a revised automatic recovery policy passed 15/16, including six of seven episodes that compacted. This split informed the revision. The separate training partition yielded 48 verified pre- and post-handover windows from 24 OSS repositories. Keep the stored prompt as the control. Native Ninja target, dependent and compiler-recorded header queries are available on demand. Cross-language symbol and call graphs, a writable target tree alongside an immutable source, and model-driven multi-window translation are subsequent deliverables. [Protocol and per-arm costs](repository-context.md)

The transformation environment now mounts a protected source tree and a writable target. A published result names its immutable content-addressed repository. Students can write it incrementally or in one final response, including directory changes, modes, links and binary assets. A shell teacher's observed mutations replay through the same interface. The YAML reference exercises dependency-ordered writing across 19 windows. Held Ramda exercises reading a 344-module package over 14 windows, with a restore halfway through. The references measure recovery and behavioral equivalence. Neural use of this context has its own held-out evaluation. [Normal-shell projection](../tools/transform_curriculum/shell_teacher/README.md) · [Large repository reconstruction](../tools/transform_curriculum/window_teacher/README.md) · [Held Ramda](../tools/universal_ir/ramda/README.md)

Test the atlas on four independently scored tasks per eligible upstream family. Locate and explain an exported behavior with correct file spans, predict an observable effect across modules, repair a failing downstream build, then finish a partially translated subsystem after rollover. Sample cold and warm starts, generated-source ambiguities, cyclic imports, conditional compilation, renames and opaque binary assets from actual upstream builds. At a fixed model, tool and output budget, compare the stored map, retrieved evidence, batched structural reads, and each map plus saved state. Record relevant files retrieved, repeat bytes, rendered tokens, stale interfaces, turns to first correct edit and final hidden behavior. Hold out entire repository families for the promotion decision. Keep history preceding each rollover for training alongside the new window.

## 2. Pillar I — Whole-Codebase Polyglot Transpilation (Small → Massive Real OSS Repos)

### 2.1 Fitting Transpilation Natively into `lm.exe`

Transpilation is not "paste code in, hope text comes out." It is an **effectful, verifiable `lm.exe` computation** over a dual-tree workspace:
- **Inputs**: Source repository snapshot `src://` (presented via Repo Atlas v2), public contract (CLI flags / library API / HTTP endpoints / DB schema / WASM exports), target language + toolchain spec (e.g. `rust-1.84`, `go-1.24`, `python-3.12`, `ts-node`, `c11`, `zig-0.14`, `ocaml-5`, `elixir`, `java-21`), and an empty or scaffolded `dst://` workspace.
- **Execution**: The model inspects `src://` on demand, emits the target repository into `dst://` (source modules, build manifest `Cargo.toml`/`go.mod`/`Makefile`/`package.json`/`pyproject.toml`, migrated assets/schemas, entry point), and returns a `RunnableRepo` artifact handle.
- **Clean-Room Authoritative Verification**:
  1. Mount `dst://` inside a **fresh target-only hermetic sandbox** (`bwrap`/container) where the **source language runtime/compiler is physically absent** (and static AST/import checks ban shelling out to source interpreters or wrapping source binaries).
  2. Build `dst://` offline from scratch (`cargo build --release`, `go build`, `gcc -O2`, `tsc`, etc.).
  3. Execute `dst://` against **both public dev workloads AND held-out unseen real workloads** (new files, edge-case inputs, error paths, concurrent requests, crash/restart scenarios, independent downstream callers!).
  4. Compare target behavior vs native source behavior using our **Boundary-Level Fuzzy Causal Equivalence Grader** + randomized paired performance benchmarking.

### 2.2 Fuzzy Causal Side-Effect Equivalence & Quality-First Performance Rewards

Extend [training/tinker_multilang/causal_dag.py](../training/tinker_multilang/causal_dag.py) from strict host-call replay to **Cross-Language Boundary Equivalence (`causal_dag_v3`)**:

- **Why strict trace equality fails for transpilation**: Translating Python to Rust or C to Go legitimately changes internal syscall granularity (e.g., 1 buffered 8 KB `write()` vs 16 line-buffered `write()` calls, reading config files in hash-map order, using internal tempfiles cleaned up before exit, different memory/GC allocation patterns, parallelizing independent HTTP `GET`s or independent file reads).
- **What IS allowed (Fuzzy Equivalence)**:
  - Any topological ordering of operations whose contract and trusted observer establish independence. Different paths can alias the same inode, account, trigger or queue. An HTTP method or table name alone supplies insufficient evidence. Preserve order when the observer cannot establish independence.
  - Buffered I/O re-chunking / coalescing (same logical byte stream / final file bytes & permissions).
  - Private temporary scratch files created and unlinked before termination.
  - Semantic JSON/CSV/SQL/HTTP-header canonicalization (case-insensitive headers, transport defaults, floating-point tolerances anchored to the native numerical spec, unordered set/map keys unless order is contractual).
- **What is STRICTLY enforced (Never Fuzzy!)**:
  - **Same-resource causal order**: RAW / WAR / WAW on the same file, append stream order, directory create-before-write, rename/unlink ordering.
  - **Transaction & durability boundaries**: SQLite/Postgres committed rows, constraints, triggers, rollbacks after injected failures, state after restart.
  - **External protocol & multiplicity contracts**: Exact HTTP/TCP/queue message count (no duplicate POST/charge!), idempotency keys, error/exit status semantics, traps on invalid inputs.
  - **Observer-backed cross-resource edges**: Declared or observed triggers/locks/accounts (e.g. two HTTP endpoints mutating one ledger, or SQL table A triggering table B) add conservative causal barriers!

**Quality-First Continuous Transpilation Reward** (following our proven Wave 50 anti-reversal reward design — **zero speed/size bonus for non-equivalent code**):
- **Hard failure tiers** (bounded dense shaping for Phase A & failure OPSD, strictly `< 0.50`):
  - `0.00`: build/compile failure or clean-room cheat violation
  - `0.15`: builds cleanly, crashes or times out on public tests
  - `0.30`: passes public dev tests, fails hidden semantic/causal equivalence
- **Verified Semantic Success (`passed == True` on ALL hidden workloads & causal DAG checks)**:
  $$R_{\text{transpile}} = 1.00 + \underbrace{0.35 \cdot \operatorname{clip}\!\left(\frac{\log_2(t_{\text{src}} / t_{\text{dst}})}{4.0},\; -0.3,\; 1.0\right)}_{\text{Measured Speedup (paired randomized warm/cold)}} + \underbrace{0.10 \cdot \operatorname{clip}\!\left(\frac{\log_2(m_{\text{src}} / m_{\text{dst}})}{3.0},\; -0.2,\; 0.5\right)}_{\text{Peak RSS / Footprint}} + \underbrace{0.05 \cdot \text{cleanliness}}_{\text{zero warnings, idiomatic target}}$$
  - On randomized paired runs (A/B & B/A interleaved on identical CPU pin, separating cold startup from steady-state throughput; plus hardware instruction counts / CPU cycles via `perf stat` / `rusage` to eliminate wall-clock noise!).

### 2.3 Solving Agentic Degradation: Teacher-Student & Dual-Mode Distillation

Measure agentic retention directly. Run the base agentic teacher, the gated execution checkpoint and the distilled student on identical held-out repairs and transformations at matched inference budgets. Stratify by repository size and separate tool-use failure, invalid build, semantic mismatch and exhaustion before final submission. Use the following three training tiers.

1. **Tier A — Massive Natural Real-OSS Parallel & Port Corpus ("Rosetta-Scale Real Repos", Zero Teacher Cost!)**:
   - Open-source software ALREADY contains **hundreds of real, battle-tested, idiomatic multi-file rewrites and parallel implementations** across languages! We systematically harvest and cross-verify pairs where BOTH upstream projects pass identical real-world test vectors & CLI/protocol/library contracts:
     - **CLI & Systems Utilities**: `jq` ↔ `gojq` ↔ `jaq` (C/Go/Rust); `onetrueawk` ↔ `goawk` ↔ `gawk`; GNU `coreutils` ↔ `uutils/coreutils` ↔ `toybox` ↔ `busybox` (C ↔ Rust); `grep`/`ag` ↔ `ripgrep`; `find` ↔ `fd`; `sed`/`diff`/`patch`/`tar`/`gzip`/`bzip2`/`lz4`/`zstd` across C/Rust/Go/Python/JS; `zlib` ↔ `miniz` ↔ `flate2` ↔ `pako` ↔ `compress/flate`.
     - **Parsers, Formats & Codecs**: Real-OSS `json`/`json5`/`toml`/`yaml`/`csv`/`ini`/`hjson`/`xml`/`markdown`/`semver`/`cron`/`glob`/`url`/`uri`/`uuid`/`ulid`/`base64`/`msgpack`/`cbor`/`protobuf`/`bencode`/`dns`/`http1`/`websocket`/`jwt`/`pem`/`asn1`/`elf`/`png`/`qoi`/`bmp`/`wav`/`midi` libraries across C, C++, Rust, Go, Python, JS/TS, Java, Ruby, PHP, Lua, OCaml, Haskell, Zig, Erlang!
     - **Compilers, Linters, Formatters & Tooling**: `esbuild` ↔ `swc` ↔ `oxc` subcomponents; `prettier` ↔ `biome` formatters; `tree-sitter` language bindings; `sqlite` SQL engines & `duckdb`/`libsql` components; `git` plumbing (`libgit2` ↔ `go-git` ↔ `gitoxide`); `redis` ↔ `valkey` data structures (`hyperloglog`, `skiplist`, `rax`, `sds`, `listpack`).
     - **Scientific, Graph, Crypto & Geometry**: `SuiteSparse` / `BLAS` / `Eigen` / `nalgebra` / `gonum`; `blake3`/`sha2`/`chacha20`/`ed25519`/`argon2` reference C ↔ Rust ↔ Go ↔ Python ↔ JS ↔ Zig; `earcut`/`clipper`/`shapely`/`geos`/`trimesh` geometry kernels.
   - Before admitting a pair, write a shared behavioral contract and a distinguishing workload for each known divergence. Record the supported flags, dialect, error behavior, input domain and downstream consumer. A tool with a similar purpose is a lead. Count a port pair only after both upstreams independently pass the declared contract. Group forks, bindings backed by a shared implementation, and independently implemented ports separately.

2. **Tier B — Tool-Feedback Base-Model Agentic Teacher (Iterative Build/Debug/Profile Loops)**:
   - Use **`Inkling-2-Mini` Base** (whose general agentic coding & refactoring fluency is unnarrowed) — plus deterministic compilers/translators (`c2rust`, `cxgo`, `wasm2c`, `emscripten`, `mypyc`, `cython`, `js_of_ocaml`, `gleam`, `haxe`, `nim`) as structural reference seeds where helpful — equipped with full iterative tools inside `Repo Atlas v2`:
     - `repo.atlas`, `repo.load`, `repo.write_batch`, `repo.edit_batch`, `repo.build`, `repo.run_test`, **`repo.trace_diff`** (live semantic & causal-DAG diff between source and target runs!), and **`repo.profile`** (CPU/alloc hotspot feedback for optimization!).
   - Run the teacher until **100% build + public test + trace-diff pass**, then verify on **private training verifiers** on unseen inputs. Reserve separate promotion families and a sealed final assessment outside teacher sampling and candidate selection. Save **BOTH**:
     - The **verified final `dst://` target repository + compact architectural plan**, AND
     - The **authentic multi-turn edit/compile/debug/optimize trajectory** (filtered cleanly for zero loops/bloat).

3. **Tier C — Empirical One-Shot / Module-Shot vs Interactive Distillation (Best of Both Worlds!)**:
   - **Test one-shot feasibility systematically across every scale band** (Band 0 through Band 4) on matched held-out repos:
     - **Mode 1 — Direct One-Shot Transpilation** (`src://` → complete `dst://` in 1 generation, using Segmented OPSD + verified artifact SFT from the Tier B teacher!). Hypothesis: dominates Band 0–1 (`<= 15` files / `<= 3K` LOC) at **5x–10x lower latency & token cost** than interactive tool loops!
     - **Mode 2 — SCC Module-Shot Pipeline** (one clean generation per topological SCC cluster using `dst://.lmexe_contracts.json`, zero back-and-forth debugging unless a build error occurs!). Hypothesis: scales cleanly to Band 2–4 (`15–250` files)!
     - **Mode 3 — Full Interactive Agentic Transpilation** (parallel `repo.*` + `repo.build` + `repo.trace_diff` + `context.handover` — distilled from Tier B Base-teacher trajectories!). Essential for Band 3–5 complex FFI/concurrency/stateful repos **AND directly restores + upgrades `lm.exe`'s general agentic software engineering capability**!
   - **We train ALL THREE modes** inside the dedicated **Transpilation Specialist**, empirically measure the accuracy-vs-token frontier per size band, and distill the best-of-run verified artifacts and trajectories back into the unified generalist!

### 2.4 Six-Band Transpilation Curriculum (5,000–15,000+ Real-OSS Tasks, 40+ Language Pairs)

We explicitly ban stopping at LeetCode/algorithmic snippets. Every scale band is populated with real OSS repositories across diverse domains:

| Band | Repository Scale | Representative Real-OSS Workloads | Language Pair Matrix (40+ Pairs) | Modes Tested |
|---|---|---|---|---|
| **Band 0** | 1 file (`100–600` LOC) | Real OSS CLI filters, AWK/Perl/Bash/Tcl/Lua/Ruby/Python tools, binary codecs, config parsers with real FS/env/stdin/exit effects | Python↔Rust, C↔Rust, C↔Go, JS/TS↔Rust, Bash↔Go, AWK↔Python, Perl↔Python, Lua↔Zig, Ruby↔Go, PHP↔TS | One-shot + Interactive |
| **Band 1** | 3–15 files (`600–3.5K` LOC) | Multi-module OSS libraries (parsers, diff, markdown, semver, cron, compression, crypto, graph, image/audio codecs) tested by independent downstream callers | C→Rust/Zig/Go, Java→Rust/Go/TS, Python→Rust/Go/C++, TS→Rust/Go, OCaml/Haskell→Rust/TS, Erlang→Go/Rust | One-shot + SCC Module-shot + Interactive |
| **Band 2** | 10–40 files (`2K–12K` LOC) | Stateful I/O services: SQLite-backed apps + migrations, HTTP/WebSocket servers, caching proxies (VCL/Go/Rust), job queues, crash-recovery tools | Python/Node/Ruby/PHP→Rust/Go, Go→Rust, Java→Go/Rust, C→Rust | SCC Module-shot + Interactive |
| **Band 3** | 15–60 files (`3K–25K` LOC) | Compilers, interpreters, VMs, binary dissectors (`fq`), numerical/SuiteSparse/graph/CAD/DSP/FFmpeg kernels, RTL-to-C++/Rust simulators | C/C++→Rust/Zig, Fortran→Rust/NumPy/C, Prolog/Datalog→Rust/Python, Verilog→C++/Rust, WASM→C/Rust, COBOL/Ada/Pascal→Go/Rust | SCC Module-shot + Interactive + Handover |
| **Band 4** | 50–250 files (`10K–70K` LOC) | Full OSS packages & mixed-language repos (Wave 41 scale + real CLI/DB/web/compiler repos) spanning **2–5 `context.handover` windows** via SCC topological queue + `dst://.lmexe_contracts.json` | Python→Rust/Go, JS/TS→Rust/Go, C→Rust, Java→Go/Kotlin/Rust | SCC Handover + Interactive |
| **Band 5** | 250–1,000+ files (Strangler-Fig Subsystem Migration) | Real large OSS repos where the model translates an entire coherent subsystem (e.g., storage engine, query planner, HTTP parser, codec module) while preserving an exact FFI/C-ABI/IPC seam against the unmodified upstream host! | C/C++ subsystem→Rust (C-ABI), Python hot subsystem→Rust (`PyO3`/C-ABI), JS subsystem→WASM/Rust | Hierarchical Repo Atlas + FFI Boundary Verification |

---

## 3. Pillar II — Whole-Codebase Pseudocode Transpilation & Neural Execution (`lm.pseudo`)

### 3.1 The Conceptual Breakthrough: Pseudocode as a Learned, Model-Native Semantic IR

Why translate an entire 50-file C++, Java, Rust, COBOL, or TypeScript repository into **pseudocode** and execute that pseudocode inside `lm.exe`?

Measure whether an executable pseudocode repository can preserve behavior at 3×, 5× and 10× compression on each semantic domain. Preserve data layout, overflow, evaluation order, aliasing and resource lifetimes wherever the observation boundary exposes them. Count imported modules, retrieval, tokenizer choice, literal assets and the cost of the apply function. Compare direct translation with the source → pseudocode → target path on precisely the same contract. Incompressible workloads and losses on less familiar semantics belong in the reported distribution.

### 3.2 Two-Stage Pseudocode Evolution: Deterministic Core → Model-Optimized Free Pseudocode

We avoid the trap of either (a) restricting pseudocode to ugly disguised Python, OR (b) letting unconstrained RL invent cryptic uncheckable gibberish:

- **Stage 2A — `lm.pseudo/v1` (Lossless Multi-Module Executable Core + Deterministic Reference Executor)**:
  - A super-clean, ultra-concise, indentation-based multi-module pseudocode notation supporting:
    - `module <name>` / `use <mod>::{...}` (clean module graph matching the source SCC topology),
    - Rich values (exact ints/floats/bytes/UTF-8/records/ADTs/maps/sets/arrays/refs/mutable cells),
    - Explicit control flow (`match`, `loop`, `try/trap`, generators, `async/chan`),
    - **First-class `lm.exe` host effects**: `effect fs.read(p)`, `effect fs.write(p, b)`, `effect db.tx { ... }`, `effect http.req(...)`, `effect proc.exec(...)`, `effect env.get(k)`, `effect clock.now()`,
    - Inline semantic annotations (`@inv`, `@pure`, `@order(causal)`).
  - Backed by a **fast deterministic reference `lm.pseudo/v1` interpreter (`tools/lm_pseudo_vm.py`)** wired directly into our `lm.exe` host-effect bridge!
  - **Why this unlocks massive scale immediately**: We can bootstrap **5,000+ multi-file real-OSS `SourceRepo → PseudoRepo` pairs** (via deterministic front-ends for JS/TS/Python/C/Go/Rust/Lua/SQL/AWK + Base-teacher multi-file authoring) and **deterministically verify 100% execution fidelity** before a single RL step runs!

- **Stage 2B — `lm.pseudo/free` (Emergent Model-Optimized Semantic Pseudocode)**:
  - Once both the **Pseudocode Transpiler** (`EncodePseudo: SourceRepo → PseudoRepo`) and the **Neural Pseudocode Executor** (`ApplyPseudo: (PseudoRepo, Entry, Input, World) → Value + Effects`) master `lm.pseudo/v1` across small-to-large codebases, we **relax syntax constraints**!
  - The Encoder is now free to invent **ultra-succinct, high-level semantic pseudocode** — algebraic equations, relational/SQL comprehensions, state-machine transition tables, grammar/regex rules, mathematical vector/matrix expressions, compact protocol frame layouts — anything that **makes whole-codebase neural execution dramatically shorter, faster, and more accurate**!
  - **Whole-Codebase Navigation for Large `PseudoRepo`s**: Large `PseudoRepo` trees (10–200+ pseudocode modules!) mount natively in **Repo Atlas v2**, so `ApplyPseudo` loads ONLY the reachable pseudocode modules on demand via `code.load` and uses `context.handover` / `<state_note>` across long executions!

### 3.3 Co-Evolution, Multi-Objective Rewards & Anti-Collusion Protocol

When training `EncodePseudo` and `ApplyPseudo` together, two classic failure modes must be prevented by design: (1) *trivial pass-through* (copying source code verbatim instead of compressing), and (2) *private cipher collusion* (Encoder + Executor drifting into unreadable steganography).

We solve both cleanly with **Alternating Frozen-Counterpart RL + Cross-Model Legibility**:
1. **Strict Alternating Co-Evolution Schedule**:
   - **Round 1**: Freeze deterministic `lm.pseudo/v1` + Base-teacher `PseudoRepo`s → train **`ApplyPseudo` Executor** to `>= 90%` semantic + fuzzy-causal-effect accuracy across 1-file → 50-file pseudocode codebases!
   - **Round 2**: Freeze the Round-1 **`ApplyPseudo` Executor** (anchor!) → train **`EncodePseudo` Transpiler** via Two-Phase RL (OPSD warmup → Pure Outcome GRPO) on:
     - **Hard gate (`passed == True`)**: Must pass ALL hidden unseen inputs & fuzzy causal host effects under **BOTH** the learned `ApplyPseudo` AND a **frozen anchor Executor** (record cross-executor transfer), plus a **cross-language legibility check** (a frozen Base model can answer behavioral questions / execute a held-out trace from `PseudoRepo` alone!).
     - **Succinctness / Compression Bonus** (ONLY when `passed == True`):
       $$R_{\text{succinct}} = 0.25 \cdot \operatorname{clip}\!\left(1.0 - \frac{\text{tokens}(\text{PseudoRepo})}{\text{tokens}(\text{SourceRepo})},\; 0.0,\; 0.90\right)$$
     - **Neural Execution Speed Bonus** (ONLY when `passed == True`):
       $$R_{\text{speed}} = 0.25 \cdot \operatorname{clip}\!\left(1.0 - \frac{\text{exec\_tokens}(\text{PseudoRepo}, D)}{\text{exec\_tokens}(\text{SourceRepo}, D)},\; -0.2,\; 0.85\right)$$
       *(rewards pseudocode that lets `ApplyPseudo` finish in **fewer reasoning tokens, fewer `code.load` turns, and lower wall-clock latency** than executing raw source code!)*
   - **Round 3**: Freeze the compressed Round-2 `PseudoRepo`s + mix in textbook/RFC/independently-authored pseudocode → train **`ApplyPseudo` v2** to execute ultra-compressed & diverse whole-codebase pseudocode even faster and more accurately!
   - **Evaluation Matrix (Always 2×2)**: Report separately `(Oracle/Ref Pseudo + Student Exec)`, `(Student Pseudo + Frozen Anchor Exec)`, `(Student Pseudo + Student Exec)`, and `(Raw Source + Student Exec)` on identical held-out repos — proving that **whole-codebase pseudocode genuinely compresses code AND accelerates accurate neural execution**!

### 3.4 Unified Mental IR: Aligning Existing No-Code, `spec-to-exec`, Optimality & Code-as-Reasoning Tasks with `lm.pseudo`

`lm.exe` already contains **~1,100+ real-OSS computational tasks where NO source code is provided to the model** — only a problem statement, behavioral specification, constraints, or raw data:
- **Wave 51 (`Code-as-a-Reasoning-Step`, `128` train / `32` eval)**: Analytics, algorithms/graphs, scientific/signal computation, protocol/binary parsing from spec, and `51E` Bridge spec-to-exec.
- **Wave 50 (`End-to-End Optimality RL`, `96` train / `24` eval)**: 8 compact-output optimization domains (`OR`, `SQLite`, `Algo Perf`, `CSE/RTL`, `MDL`, `2D Packing`, `Control/DSP`, `MaxSMT`).
- **Legacy `spec-to-exec` Bridge (`~300` rows across Waves 18, 20A, 22B, 27B)**: Behavioral specs with hidden real-OSS `<source_oracle>` code executed directly through real Bridge host effects.
- **Specification-driven synthesis & formal tasks**: Wave 32 (`wave32-spec-guided-dsl`, `84` train), Waves 28C–F (`smt2`, `clingo-asp`, `einsum`, `sparse-linalg`, `verilog-synth`, `dsp-synth`, `410` train), and Wave 39 (`formal-contracts-smt`, `56` train).

Aligning all of these with `lm.pseudo` turns **Source Execution**, **Pseudocode Execution**, and **No-Code Problem Solving** into **one unified computational muscle**:
$$\text{Spec / Problem} + \text{Data} \;\xrightarrow[\text{inside }\langle\text{thinking}\rangle]{\text{Synthesize }\texttt{lm.pseudo}}\; P_{\text{pseudo}} \;\xrightarrow[\text{same executor!}]{\texttt{ApplyPseudo}(P_{\text{pseudo}},\,\text{Data})}\; \text{Verified Answer + Host Effects}.$$

- **Concrete Alignment Actions**:
  1. **Upgrade `<mechanistic_trace>` OPSD Scaffolds to VM-Verified `lm.pseudo/v1`**: Alongside existing Python code hints on Waves 50 & 51, add deterministic `tools/lm_pseudo_vm.py`-verified `lm.pseudo/v1` teacher traces — especially where Python is awkward or verbose (effectful Bridge `spec-to-exec` with `effect fs.*`/`db.tx`, constraint/logic/ASP modeling, protocol/RTL state machines, and 3-point `naive → intermediate → optimal` checkpoints with `@inv`).
  2. **Upgrade Legacy `spec-to-exec` (`Waves 18/20A/22B/27B/51E`) into Lossless `lm.pseudo/v1` Triplets**: Every existing `spec-to-exec` row already pairs a hidden real-OSS `<source_oracle>` with a live-verified Bridge effect trajectory. Replacing lossy `ast-to-pseudocode.mjs` synopses with lossless `lm.pseudo/v1` immediately yields **300+ verified effectful `(Source ↔ lm.pseudo ↔ Bridge Execution)` triplets** for Wave 54.
  3. **Close the Loop Across Pillars II & IV**: Verified `lm.pseudo` programs synthesized to solve Wave 50/51/32 tasks feed straight back into `ApplyPseudo` training AND serve as fresh real-world partial-evaluation targets (`Specialize(P_pseudo, S)`).
- **Essential Anti-Overcoupling Guardrail (Scaffold, Never Straitjacket)**:
  - Use `lm.pseudo/v1` as a **Phase A OPSD teacher & warmup scaffold only** — **never** as a mandatory syntax requirement during Phase B Pure Outcome GRPO or on frozen no-code evaluation splits (`Waves 50, 51, 28C–F, 32`).
  - Keep all frozen no-code eval prompts untouched (pure problem/spec statements), and A/B test **Direct No-Code** vs **Explicit `Spec → lm.pseudo → ApplyPseudo`** on held-out Waves 50 & 51 so the model adopts `lm.pseudo` inside `<thinking>` strictly when it improves verified accuracy, optimality, and token speed.

### 3.5 Executed transformation routes and measured baselines

The shared executable format is `lm.pseudo/1`. Its compact positional spelling is accepted as a repository artifact, restored through a content-addressed handle, and consumed by the VM or a qualified native backend. When an episode asks the model to read or emit IR, the workspace supplies a public ABI and opcode reference. Reference actions read every source page they depend on. The production SFT renderer accepted all 41 compact transformation replays. The longest spans 11 source pages and 16,740 tokens. [Builders and corpus boundaries](../tools/universal_ir/README.md)

| Transformation | Native evidence and boundary |
|---|---|
| gettext catalog → IR → C | Five Django training catalogs and five held-out Git catalogs, with 140 count observations. The same source and native observations also grade direct catalog → C. On the initial interactive comparison both base and gated Tier3C passed 3/15 held-out episodes, all on the direct C route. |
| Kaitai schema → IR → Go | Eleven fixed-header projections and 33 whole-file native parser observations. Go consumes the restored IR. These 22 transformation episodes share one schema registry. |
| CommonJS package → IR repository | Six complete packages with 45 scenarios. The independent observer grades returns, errors, working files, modes and symlink targets. Four package families supply training replays and two supply development problems. |
| Sampled interpreter → IR → static binding → standalone target | Two production Twilio pointers on three document revisions/resources, through a sampled interpreter and a reference. All 12 comparisons agree at each stage. The specialization and backend support the qualified pointer subset. [Pointer composition](grand-pointer-composition.md) |
| Lua → IR → edited timing function → C | Two real Flux easing curves exercise an intentional playback transformation. Native Lua and compiled C agree at 17 points per curve. A different upstream curve agrees at the three public knots but diverges at every hidden point. [Flux composition](grand-flux-composition.md) |
| Native HTTP and SQLite transformations | Four pinned source workloads across 16 twice-observed cases. Two train-only Go targets pass eight public/private cases. Independent reordering passes, while repeated, missing, same-resource reordered and rollback-altered effects fail. [Effect evidence](../tools/transform_curriculum/effectful/README.md) |

On the four-case frozen no-code comparison, the direct model passed three and the initial explicit-IR path passed two. Adding the missing standard `String` binding to the shared VM allowed the **same archived candidate** to pass the PNG case. With the updated runtime both arms pass three. Neural inference and the original evaluation prompts were unchanged for this regrade. The size of this panel limits conclusions about using explicit IR as a reasoning step. [Frozen experiment](operator-no-code-ab.md)

The original base and gated whole-codebase translation comparison passed 0/4 on the larger native C development closures. A separate visible-channel base teacher produced compilable candidates and received actual diagnostics but qualified 0/8 train programs, including a libyaml closure that exceeded the one-shot input budget. Two live libyaml agentic runs navigated within a 12,288-token window. The build-first run edited the target and obtained a genuine Go compiler diagnostic. Neither run yielded a verified distillation target. [Repository teacher](../tools/transform_curriculum/agent_teacher.py)

---

## 4. Pillar III — The Generalized Interpreter Encoder & The 400-Language Execution Farm

### 4.1 The 400-Language Polyglot Execution Farm (`tools/polyglot_farm/`)

We already verified on this machine that **`nix`, `nix-shell`, `docker`, `bwrap`, and 28 native compilers/interpreters** are installed locally. Rather than creeping cautiously from 12 → 50 languages, we engineer a **scalable, reproducible Nix-Flake + Container/Bubblewrap Execution Farm** from Day 1 targeting **350–500+ distinct real executable programming languages, dialects, VMs, ISAs, and embedded OSS DSLs**!

#### How We Run 400+ Languages Reproducibly & Capture Effects Automatically (Zero Per-Language Mocks!)

1. **Pinned Multi-Tier Toolchain Registry (`tools/polyglot_farm/registry.toml` + `flake.nix`)**:
   - **Tier 1 — Native `nixpkgs` Compilers & Interpreters (~250+ languages)**: Pinned Nix flake derivations cached locally on NVMe (zero host pollution, exact compiler versions & hashes, offline replay).
   - **Tier 2 — Cross-Runtime, Emulator & Archived Toolchains (~150+ languages)**:
     - JVM languages (Java, Kotlin, Scala, Clojure, Groovy, Ceylon, Frege, Eta, Flix, JRuby, Jython, Rhino, ABCL),
     - BEAM languages (Erlang, Elixir, Gleam, LFE, Caramel, Cure),
     - .NET/Mono languages (C#, F#, VB.NET, Boo, Nemerle),
     - WASM / QEMU / Vintage & Research VMs (WASM/WAT, eBPF, RISC-V, ARM64, x86-64, 6502, Z80, CHIP-8, JVM bytecode, Python/Lua bytecode, Uxntal-style stack VMs, Smalltalk/Squeak/Pharo/GNU Smalltalk, Algol 68 Genie, Simula `cim`, GNU COBOL, GFortran, GNAT Ada, FreePascal, Modula-2 `gm2`, Oberon, SNOBOL/Spitbol, Icon/Unicon, Regina REXX, YottaDB/MUMPS, PL/I, Forth/Gforth/Retro, Factor, Joy, J, GNU APL, CBQN, Kona/K, Uiua, Chapel, Futhark, Faust, SuperCollider, ChucK, Csound, OpenSCAD, Typst, TeX/LaTeX/Metafont, Groff/Troff, PostScript/Ghostscript, Gnuplot, Graphviz, LilyPond).
     - Embedded OSS DSLs & Config/Query/Build Languages (Nix, Dhall, CUE, Jsonnet, Starlark, Rego/OPA, Cedar, Varnish VCL, Nginx/HAProxy configs, jq, fq, yq, sed, AWK, m4, Make, CMake, Ninja, Meson, Bazel, XSLT, XQuery, XPath, JSONata, JMESPath, PromQL, SQLite/DuckDB/Postgres SQL, Cypher, SPARQL, GraphQL, Kaitai Struct, PEG/ANTLR/Yacc/Bison, Tree-sitter, Solidity, Move, Cairo, Clarity, Bitcoin Script, TLA+, Alloy, MiniZinc, SMT-LIB2, Clingo ASP, Soufflé Datalog, SWI/Scryer Prolog, Mercury, Curry, CLIPS, Idris 2, Agda, Coq/Rocq, Lean 4, Dafny, Koka, Roc, Odin, Hare, Nim, Crystal, V, D, Zig, Pony, Janet, Fennel, Hy, Shen, PicoLisp, Wren, Gravity, Squirrel, Io, Red/Rebol, Nushell, Oil/YSH, Fish, Zsh, Ksh, Dash, PowerShell, Vimscript, Emacs Lisp, R, Julia, Octave, Maxima, GAP, PARI/GP, Stan, Modelica).
2. **Native execution and workload-specific observation**. Run the unchanged upstream program in an isolated offline world and retain raw stdout, stderr, status, filesystem snapshots and available syscall records. Attach a protocol observer for the workload, such as a fixture HTTP server, transaction-aware database, language runtime event stream, HDL simulator or accessibility tree. Kernel traces alone cannot recover SQL transaction semantics, in-process environment reads or device state. Declare each effect channel as observed, inapplicable or unsupported. Admit a workload once all contractually observable channels have a positive replay and a discriminating failure. Determine purity for the particular invocation and host capabilities. Keep dialects, alternate runtimes, instruction sets and compiler backends as separate inventory dimensions. The 400-language target counts distinct evidenced source languages.

3. **Real-OSS Program & Spec Harvesting Pipeline (Target: 25,000–50,000+ Verified Programs Across 400+ Languages!)**:
   - **Never synthetic toys.** Harvest real programs, libraries, scripts, and upstream package registries from:
     - Language package registries (CPAN, Raku.land, Crates.io, Hackage, OPAM, Hex, Quicklisp, Racket Catalog, Factor Vocabs, Nimble, JuliaHub, CRAN, LuaRocks, Tcllib, CTAN, PyPI, npm, Maven, RubyGems, Go modules, Nixpkgs derivations),
     - Linux distro source repositories (Debian/Fedora/Arch/Nixpkgs/FreeBSD ports — huge troves of real AWK, m4, sed, Perl, Tcl, Ada, Fortran, COBOL, Pascal, Scheme, Prolog, TeX, PostScript, Makefiles, VCL, SQL!),
     - Upstream GitHub OSS repos cross-indexed via Linguist + Repology + Try-It-Online recipes,
     - Official language manuals, RFCs, EBNF grammars, reference docs, and stdlib documentation paired with **strictly disjoint** real programs!
   - **Strict Contamination & Split Discipline**:
     - Keep all 5 **`AlienLangBench v1`** languages (`uxntal`, `uiua`, `icon`, `rexx`, `snobol4`) **100% quarantined** (zero training rows, zero leaked repos/manuals) so `AlienLangBench v1` remains our historical OOD yardstick!
     - Create **`HyperPolyglot-50`** (50 completely held-out languages spanning **entire held-out language families**, frozen BEFORE any teacher sampling or training!) + within-language **program-lineage holdouts** for all 350+ training languages!

### 4.2 The Generalized Dual-Form Interpreter Encoder (`EncodeInterp` + `ApplyInterp`)

Given whatever evidence is available about a programming language $L$ — across **5 realistic information regimes**:
1. **Spec-Only**: Supply operational rules from a language reference or reference implementation, with optional syntax information. A grammar-only trial is a separate ablation measuring what the model can infer from syntax and prior knowledge. Score it by executing the emitted interpreter.
2. **Inductive Examples-Only**: 10–30 real OSS programs in $L$ with captured `(input, world) → (output, effects)` traces (zero prose manual — **pure semantic induction from behavior!**).
3. **Spec + Examples (Standard)**: Concise manual + stdlib/host contract + 5–15 disjoint public programs & traces.
4. **Dialect-Delta**: Known base language + 5–10 behavioral diffs specifying a new dialect/version (e.g., `jq` → `gojq`, `gawk` → `mawk`, `SQLite` → `DuckDB`, `Lua 5.1` → `Lua 5.4`, `R5RS` → `Racket`).
5. **Active Probe Mode (Interactive Language Discovery!)**: Before finalizing the interpreter, the encoder may choose up to $K$ pinned upstream programs, subcommands or conformance cases and vary permitted inputs or world state on the native oracle to pin down ambiguous edge cases (operator precedence, division/modulo sign, lexical vs dynamic scope, truthiness, integer overflow, short-circuit evaluation, UTF-8 vs byte indexing, error/trap codes)!

A learner-facing **language evidence packet** identifies the dialect and runtime and links each rule to its upstream revision. Start with a small public witness that distinguishes plausible interpretations. For a stream language, an empty stream, one null, and one empty array demand three different answers. For a store, an intermediate write, a rollback, and a durable write can differ even when the last statement returns the same value. Include initialization, inputs, emitted values in order, terminal status, and the observable world where relevant. Supply bounded evaluator transitions, reference-interpreter clauses or a language manual to explain how the state changes. A syntax source is independently selectable. Keep complete query programs, query worlds and query traces outside encoder inputs until the interpreter is frozen.

The first jq evidence bank has 242 verified public examples covering 110 manual entries in eight broad topics. Public native VM traces show binding slots, operand stacks, emissions and backtracking. Both native jq and gojq agree with the upstream expected ordered stream on the admitted cases. A different project's conformance suite supplies 444 blind cases with public filter overlap removed. This measures within-language program transfer. The 414 distinct acquired syntax grammars supply structural exercises on separate accounting. The initial 33-language native farm and its two expansions reached 51 witnessed guest languages. Project-disjoint SMT-LIB workloads and the native Racket textual Datalog suite subsequently brought the deduplicated count to 53. A further 21 independent guest languages qualified from the pinned esoteric execution family with complete native streams and status, bringing the union to 74. Language-level footholds and training-ready examples have separate counts. A witnessed workload establishes a runtime foothold. Each new language needs its own semantic support and independent query cases before entering encoder evaluation. [Operational semantics implementation](../tools/operational_semantics/jq_packets.py) [Native program inventory](../tools/polyglot_farm/README.md)

The latest receipt union records 107 normalized native source labels, with 104 outside the AlienLangBench reserve. The package registry records 400 leads across eight ecosystems. The native additions include CUE configuration unification, Futhark arrays, Koka effects, and XQuery. The Stage 5 scan covers the declared languages of every registered row. [Native breadth and quarantine audit](../tools/polyglot_farm/breadth/README.md)

The model learns to emit **TWO complementary interpreter forms**, both frozen BEFORE any query program is revealed:

| Output Form | Artifact Produced | How It Executes Unseen Query Programs $P_{\text{new}} \in L$ | Strengths & Evaluation |
|---|---|---|---|
| **Form A — Runnable Host Interpreter (`I_host`)** | Complete runnable **Python or JavaScript (or Rust/WASM)** multi-file interpreter package (`lexer`, `parser`, `ast/ir`, `evaluator`, `stdlib`, `lm.exe` host-effect bridge, error diagnostics) | Mounted in a clean host runtime (`python3` or `node` — native $L$ runtime physically absent!) and run directly on **10–50 held-out real OSS programs** $P_1, \dots, P_m \in L$ across unseen inputs & worlds! | Deterministic, fast native speed, zero per-query LLM inference cost, directly feeds **Futamura Projections 1–3**! |
| **Form B — Shared pseudocode interpreter** | A frozen, executable `lm.pseudo/1` module or repository. The encoder can write its instructions directly, edit subtrees, or lower a verified source representation into the same tree. | Give a separate model the serialized interpreter, an unseen source program and its initial inputs/world. The model predicts the observable result. A stateful episode may expose the declared host-effect interface. | Record the IR runtime's agreement with the native implementation, the downstream model's agreement with native execution, and the model's fidelity to the specific supplied artifact. The frozen tree is also an input to transformation, specialization and projection tasks. |

A pure neural Apply trial gives the model no native runtime, IR evaluator, answer trace or verifier feedback. Record the serialization, source size, prompt tokens, generated tokens and truncations. Match the direct, full-instructions and interpreter-substitution trials on source, inputs, checkpoint and decoding policy. Use two authentic sampled interpreters that make different predictions on a common program to test whether changing the supplied semantics changes the neural answer. Report the two-sided fidelity rate on that subset. For stateful trials declare which host actions are allowed and compare the entire observable world and causal ordering.

### 4.3 Training Protocol for the Interpreter Encoder & Apply Function

1. **Teacher Distillation (Base Agentic Teacher with Native Oracle Feedback)**:
   - For each of the 350+ training languages, the Base agentic teacher receives the public evidence bundle (Spec / Examples / Active Probes) and iterates against the public training programs (receiving parse/runtime/trace-diff feedback from the Polyglot Farm) until `I_host` AND `I_pseudo` achieve high pass rates on the public programs.
   - Select and repair artifacts using public support and inner training queries. Freeze them before opening development programs. Keep every attempt in evaluation denominators. Reserve an independent sealed set for promotion and subsequent curriculum revisions.
   - Distill verified `(Evidence → I_host)` and `(Evidence → I_pseudo)` into **one-shot/chunk-shot** AND **interactive probe-assisted** student encoders via Segmented OPSD + SFT.
2. **End-to-End Bi-Level RL (Encoder ↔ Apply)**:
   - **Stage A (`ApplyInterp` Mastery)**: Train `ApplyInterp(I_pseudo, P, D)` across **350+ languages × 20,000+ real programs** (mixing teacher-authored `I_pseudo`, official compact specs, and student-synthesized `I_pseudo`s) — including **negative controls** (mismatched interpreter, no interpreter, and **real dialect/version contrasts** with documented differences in indexing, arithmetic or scoping, exercised by the same upstream caller; injected semantic defects belong in verifier unit tests).
   - **Stage B (`EncodeInterp` Outcome RL)**: Freeze `ApplyInterp` + native sandbox → optimize `EncodeInterp` directly on **held-out unseen program accuracy** across `m` fresh programs in $L$, plus **interpreter succinctness** (tokens of `I_pseudo` / bytes of `I_host`) and **execution speed** (native speed for `I_host`, reasoning tokens for `ApplyInterp(I_pseudo, P, D)`!).
   - **Decisive Proof of True Generalization**: On **`HyperPolyglot-50`** (50 unseen languages / held-out families) AND quarantined **`AlienLangBench v1`**, compare:
     1. Zero-shot direct model (no interpreter),
     2. Direct spec-in-prompt model (no encoding step),
     3. **Encoded `I_pseudo` → `ApplyInterp(I_pseudo, P, D)`**, and
     4. **Encoded `I_host` → Native execution of `I_host(P, D)`**!

### 4.4 Attainable induction into the shared IR

Teach two skills independently. In **Encode**, the learner turns operational rules, disjoint examples and optional public probes into reusable instructions. In **Apply**, a separate learner reads the frozen instructions and executes a new guest program. Parser reconstruction, IR serialization, operational semantics, context navigation and state tracking each have measurable failure modes. Evaluate the joint chain on a fresh program only after freezing the encoder output.

| Rung | Learner action | Native evidence and graduation criterion |
|---|---|---|
| Execute one transition | Identify the next binding, stream emission, backtrack, store update or trap at an observed upstream execution point | Score only observable state and recorded transitions. Group splits by source program. |
| Edit an operand, then an expression | Supply a typed operator or a complete shared IR subtree in a visible scaffold. Public feedback names the first differing observation. | Grade inputs that actually distinguish the replaced component. Check all unaffected cases for regressions. |
| Reconstruct independent components | Supply a semantic kernel with parsing available, or reconstruct precedence with execution available. Then remove both supports. | Use the same query programs across levels and disclose every supplied component. Report first attempts and public-feedback attempts separately. |
| Compose and freeze | Install the sampled instructions, verify with public native execution, and hash the complete module | An independent worker restores and executes the module in isolation. Keep machine qualification, end-to-end native correctness, and downstream artifact fidelity as three distinct scores. |
| Execute with the artifact | Read shared IR as positional JSON, reversible compact text, or via bounded static navigation. Progress from one call through nested calls to whole repositories. | Pair with direct execution at the same model and budget. Include same-input dialect contrasts, source-family holdouts, and prompt-plus-generation costs. |
| Graduate to unscaffolded work | Encode the entire interpreter for a declared fragment, then enlarge the fragment, add standard libraries and host effects, and transfer to new guest languages | Report unsupported constructs, compilation failures, truncated generations, full program/world pass rates, and the scaffold-free score separately. |

The initial jq reconstruction ladder has seven rungs, two artifact formats and disjoint public/query programs. Its lowest stream-kernel rung contains 13 held-out programs that reach the removed behavior. The sampled kernel passed 8/13 with the interface alone, 12/13 with examples, and 13/13 with rules and examples. A one-operand direct shared-IR repair reconstructed the publicly verified jq interpreter exactly after one round of feedback. The bare full-module JSON attempt exhausted 4,096 generated tokens. These results concern a jq fragment; each additional language needs its own native anchor and composition tests. [Execution protocols and measurements](../tools/operational_semantics/README.md)

A frozen sampled gettext interpreter gave identical 95/95 native results from both decoded representations. On a matched neural comparison, both rendered forms also got 95/95, and compact text cut prompt tokens from 31,218 to 16,653. A separate jq panel exposes how far neural Apply still has to go. The machine scored 19/19, while the gated model with the same serialized instructions scored 3/19. On five cases where two authentic artifacts yielded different machine outputs the model followed both on zero cases. Preserve these controls in every checkpoint comparison. [Matched representation trial](../tools/operational_semantics/ir_surface/README.md)

The whole-repository transform interface now reads a module by function or instruction path, returns lossless subtree text with a digest and accepts atomic, digest-checked subtree replacements. A reference navigation trajectory used a real sampled jq repair, copied its source module into a target repository, checked the initial native mismatch, edited one operand, and restored the final target from its content-addressed repository. It passed two public and 26 inner query observations. In a separate downstream trial, models could choose named subtrees to inspect without executing them. Active reads scored 3/8 for 11,655 total tokens, full compact IR scored 2/8 for 37,017, and direct execution scored 4/8 for 1,074. This reused development panel establishes a measurable cost/accuracy tradeoff. [Static navigation protocol](../tools/operational_semantics/ir_navigation/README.md)

---

## 5. Pillar IV — Arbitrary Partial Evaluation & Full Futamura Projections 1 → 2 → 3

### 5.1 Stage 4A — General Partial Application / Program Specialization (`Specialize(P, S) → R(D)`)

Given ANY eligible multi-file real-OSS program $P$, a binding interface declaring **static inputs $S$** (known now) and **dynamic inputs $D$** (arriving later at runtime), emit a standalone residual codebase $R(D)$ such that for all unseen dynamic inputs & worlds $D$:
$$R(D) \equiv_{\text{sem+causal}} P(S, D),$$
while **dramatically shrinking codebase size and accelerating execution** by folding static data, eliminating static control flow/dispatch/abstractions, precomputing tables/indexes/automata, and pruning unreachable modules!

#### 12 Real-World Partial Evaluation Domains (Target: 3,000–5,000+ Real OSS Tasks!)

| # | Domain | Real-OSS Source Program $P$ | Static Binding $S$ (Bind Now) | Dynamic Input $D$ (Vary Later) | What True Specialization Eliminates |
|---|---|---|---|---|---|
| 1 | **Regex / Glob / Lexer** | Real regex/glob/lexer engines (`re`, `picomatch`, `minimatch`, `glob`, `lexer`) | Specific regex/glob/token spec | Arbitrary input strings/paths | Eliminates AST/NFA parsing & dispatch → direct specialized DFA/scanner code! |
| 2 | **Parser Generators / Grammars** | PEG / Earley / recursive-descent / Tree-sitter / JSON-Schema validators | Concrete grammar / JSON Schema | Unseen documents / source strings | Eliminates grammar interpreter & rule table lookups → direct recursive parser! |
| 3 | **SQL / Query Engines** | Embedded SQL / relational / DataFrame / DuckDB / SQLite evaluators | Fixed schema + query + indexes | Varying tables / row batches / params | Eliminates SQL parser, planner, dynamic column lookups → fused scan/join/agg loop! |
| 4 | **Policy / Routing / Proxy** | Varnish VCL, Nginx/HTTP routers, OPA/Rego, Cedar, RBAC, firewall/ACL engines | Static route table / policy rules | Live HTTP requests, principals, expiry | Eliminates rule-matching loop → flat compiled decision tree / trie! |
| 5 | **Templates & Build Systems** | Jinja/Mustache/Handlebars/XSLT/Nix/Helm/Make/e2fsprogs generators | Template tree / build graph / target arch | Context variables / data records / source tables | Eliminates template AST walk & conditionals → direct streaming writer! |
| 6 | **Binary & Protocol Codecs** | Kaitai Struct / Protobuf / ASN.1 / CBOR / DNS / ELF / `fq` decoders | Protocol/message schema definition | Raw binary packets / files | Eliminates schema-driven tag dispatch → flat zero-copy struct reader! |
| 7 | **Numerical, Sparse & ODE** | Matrix/graph/FEM/ODE/QP/ML-graph interpreters (`SuiteSparse`, `tinker_num` kernels) | Sparsity pattern, matrix shape, ODE/model graph | Dynamic numeric entries / boundary conditions | Eliminates symbolic indexing & shape dispatch → unrolled vectorized kernel! |
| 8 | **Media, DSP & CAD** | FFmpeg filtergraphs, audio DSP graphs, OpenSCAD parameterized assemblies | Filter topology / parameters / CAD assembly | Audio buffers / video frames / dimensions | Eliminates graph interpreter & dynamic node dispatch → fused inner loop! |
| 9 | **Logic & Constraint Engines** | Datalog/Prolog/CLIPS/MiniZinc/SAT evaluators | Fixed rulebase / constraint structure | Dynamic facts / queries / objective weights | Eliminates unification/rule-index overhead → specialized semi-naive evaluator! |
| 10 | **Configuration & Feature Flags** | Real OSS apps with heavy runtime config/plugin/feature-flag layers | Production config / enabled plugin set | Live CLI/API workloads | Prunes dead branches, unused plugins, and config-parsing startup overhead! |
| 11 | **Interpreters & Bytecode VMs** | Real AWK, jq, Forth, Lua, Scheme, WASM, eBPF, RISC-V, CHIP-8, SQLite-VDBE interpreters | Concrete real-OSS guest program $P_{\text{guest}}$ | Unseen guest inputs & worlds | **Futamura Projection 1!** Eliminates fetch-decode-dispatch loop completely! |
| 12 | **Whole-Repo Pseudocode Specialization** | Any `PseudoRepo` in `lm.pseudo` | Static config / schema / guest program | Dynamic inputs executed by `ApplyPseudo` | Eliminates static reasoning steps → drastically shorter `PseudoRepo` & faster neural execution! |

#### Anti-Cheat & Pareto Specialization Reward
- **Strict correctness & purity gates**:
  1. $R(D) \equiv_{\text{sem+causal}} P(S, D)$ across **all unseen dynamic inputs $D$**, including invalid/error paths and host side effects.
  2. **Zero premature effects**: Specialization MUST NOT execute dynamic host side effects (`fs.write`, `http.post`, `db.exec`, `proc.exec`) owed to $R(D)$ — verified by running specialization inside a read-only/effect-trapping sandbox!
  3. **Anti-closure-wrapper check**: Explicitly reject trivial wrappers like `def R(D): return P(S, D)` or bundling the intact interpreter/engine + $S$ untouched! Verified by **both** (a) static AST/call-graph residualization checks (e.g., dispatch loop / parser / static config loader eliminated) and (b) held-out dynamic-input execution with the original interpreter and static inputs unavailable. Report speed and size as separate Pareto axes; a speed gain can cost code size and a compact residual can run more slowly.
- **Continuous Specialization Reward** (ONLY when `passed == True` and non-trivial):
  $$R_{\text{spec}} = 1.00 + \underbrace{0.40 \cdot \operatorname{clip}\!\left(\frac{\log_2(t_{P(S,D)} / t_{R(D)})}{4.0},\; 0.0,\; 1.2\right)}_{\text{Speedup (wall-clock / instructions / reasoning-tokens)}} + \underbrace{0.25 \cdot \operatorname{clip}\!\left(\frac{\log_2(\text{bytes}(P, S) / \text{bytes}(R))}{3.0},\; -0.15,\; 0.8\right)}_{\text{Residual Codebase Compactness}}$$
  - For a positive measured saving per use, log the break-even reuse count $\lceil T_{\text{spec}}/(t_{P(S,D)}-t_{R(D)})\rceil$. Report no finite break-even otherwise. Calculate native time and generation cost in their own units.

---

### 5.2 Stage 4B — Full Futamura Projections 1 → 2 → 3 Across FOUR Self-Applicable Substrates!

Build four partial-evaluation tracks, with self-application qualification on three and a native F1 reference on WASM — spanning functional, imperative/effectful, production WASM, AND **our own executable pseudocode (`lm.mix`)** — so `lm.exe` learns the **true, substrate-independent mathematics of all three Futamura projections**:

| Substrate | Representation | Key Capability | Projections Supported |
|---|---|---|---|
| **1. `Lambda-Mix` (Functional Self-Applicable PE)** | Clean Scheme / R7RS-subset (Similix/Schism-class: Binding-Time Analysis `BTA`, polyvariant memoization, residual AST emission) | Textbook-clean self-application on functional interpreters (Scheme, ML-subset, Prolog-subset, Regex, Lambda-calculus, SQL-algebra) | **F1, F2, F3** (100% deterministic reference ground truth!) |
| **2. `PyMix` & `JSMix` (Imperative Effect-Aware Self-Applicable PE)** | Executable Python/JS core with explicit static/dynamic binding annotations (`@static`/`@dyn`), symbolic store, polyvariant block specialization, and **staged host effects** (static pure ops fold; dynamic `fs`/`http`/`db` calls emit residual code in exact causal order!) | Specializes real imperative interpreters (AWK-core, jq-core, Forth, StackVM/WASM-core, Tiny-C, Template/VCL/Rule engines) AND specializes **itself** cleanly! | **F1, F2, F3** (deterministic reference + real imperative/effectful OSS workloads!) |
| **3. `weval` / Native WASM Specialization** | Production WebAssembly ([Bytecode Alliance `weval`](https://github.com/bytecodealliance/weval)) + real compiled OSS WASM interpreters (Lua, QuickJS, Forth, jq, TinyPy, RegexVM) | Real industrial-grade Futamura 1 on compiled OSS bytecode VMs with massive real native speedups! | **F1** (real production native binaries!) |
| **4. `lm.mix` — Self-Applicable Pseudocode Specializer (THE CROWN JEWEL!)** | Written IN **`lm.pseudo`** itself (explicitly inspectable, deterministically executable on `lm.pseudo/v1`, AND neurally executable by `lm.exe`'s `ApplyPseudo`!) | **Solves the "opaque neural specializer" barrier completely!** Because `lm.mix` has an explicit executable representation in `lm.pseudo`, `lm.mix` CAN legally take **`lm.mix` itself** as input — enabling **true, inspectable, verifiable Futamura 1, 2, AND 3** directly on **neural pseudocode interpreters synthesized by Pillar III**! | **F1, F2, F3 + Grand Composition with Pillar III!** |

#### Exact Artifact Chain & Verification Protocol for All Three Projections

1. **Futamura Projection 1 — Compilation by Specializing an Interpreter**:
   $$T = M(I, P)$$
   - Input: Specializer $M$, interpreter $I$ for language $L$ (hand-written, deterministic, OR **synthesized by Pillar III's Interpreter Encoder from a manual!**), and real OSS source program $P \in L$.
   - Output: Compiled target program $T$ (with the interpreter's fetch-decode-dispatch loop eliminated!).
   - Decisive test: Run $T(D)$ on unseen dynamic inputs $D$ and verify $T(D) \equiv I(P, D) \equiv \text{Native}_L(P, D)$ + measure speedup & code size vs $I(P, D)$!

2. **Futamura Projection 2 — Compiler Generation by Specializing the Specializer**:
   $$C = M(M, I)$$
   - Input: Outer specializer $M$, inner specializer $M$ (its actual executable representation + BTA/static-binding convention), and interpreter $I$ for language $L$.
   - Output: Standalone **compiler $C$** for language $L$!
   - Decisive test: **Freeze $C$** (no access to $M$ or $I$ at compile time!). Feed **10–30 completely unseen real OSS programs** $P_1, \dots, P_k \in L$ (plus malformed programs that must error cleanly!) through $C(P_i) \mapsto T_i$, then execute every $T_i(D)$ against $\text{Native}_L(P_i, D)$! Measure compile time, $T_i$ runtime speedup, and $C$/$T_i$ footprint!

3. **Futamura Projection 3 — Compiler-Generator (`cogen`) Synthesis by Self-Application**:
   $$G = M(M, M)$$
   - Input: Specializer $M$ applied to itself ($M_{\text{outer}}(M_{\text{inner}}, M_{\text{static}})$).
   - Output: Standalone **Compiler Generator (`cogen`) $G$**!
   - Decisive test: **Freeze $G$**! Feed **completely unseen interpreters** $I_{\text{new},1}, \dots, I_{\text{new},r}$ (including interpreters for **held-out languages freshly emitted by Pillar III's Interpreter Encoder!**) into:
     $$G(I_{\text{new}}) \xrightarrow{\text{verify}} C_{\text{new}} \xrightarrow{\text{compile unseen } P} T_{\text{new}} \xrightarrow{\text{run unseen } D} \text{Verified against } \text{Native}_{L_{\text{new}}}(P, D)!$$

#### Dual Track + Substitutability Matrix (Honest Science + Supercompilation Ambition!)

We explicitly separate and train **TWO** distinct tracks for Projections 1–3:
- **Track A — Faithful Self-Application**: First verify every deterministic chain `(M_det, I_det → T_det → C_det → G_det)` end-to-end across `Lambda-Mix`, `PyMix`, `JSMix`, and `lm.mix`. Then train `lm.exe` to **faithfully execute and emit each projection artifact** (`T_model`, `C_model`, `G_model`) against deterministic + teacher-verified targets!
- **Track B — Neural Supercompilation (Beating Textbook Symbolic BTA!)**: Once `lm.exe` masters exact self-application, unleash **Outcome Optimality RL** rewarding `lm.exe` for emitting **even tighter, faster residual programs $T$, cleaner compilers $C$, and smaller cogens $G$** than textbook deterministic BTA (e.g., algebraic simplification, loop fusion, deforestation, dead-store elimination across interpreter state!), strictly gated by 100% downstream execution equivalence on unseen programs & inputs!
- **Full Substitutability Matrix**: Swap **one artifact at a time** between deterministic and model-generated `(I, M, T, C, G, Apply)` — measuring exact per-stage accuracy, compounding error, and supercompilation lift over deterministic baselines!

---

The independent cogen interpreter has now passed the full Similix F1/F2/F3 chain with three upstream guest programs and 17 native inputs. The resulting residuals lower to the shared IR and execute on all 51 route/input comparisons. Native runtime, shared IR runtime, and neural use of that same IR have separate receipts. [Futamura execution and transformation](futamura-projections.md)

## 6. Training Architecture, Specialist Separation & Anti-Degradation Standards

We do **NOT** cut a single corner on the engineering and training principles that produced our gated v17 champion (`11/16` Bridge, `83–96%` Retention, `58%` Wave 31 Frontier, `13–14/21` `tinker_num`, `0%` empty think, `5.6%` loops):

### 6.1 Strict Specialist-First → Generalist Consolidation Architecture

Because optimization RL (speedup, compactness, compression, supercompilation) pushes aggressive policy shifts that can distort general execution and numerical calibration if trained jointly too early, we **strictly separate specialist training from the shared generalist weights**:

```
                     ┌────────────────────────────────────────┐
                     │ Gated Unified Generalist Champion      │
                     │ (Stage 4 Consolidated — Canary Gated)  │
                     └──────────┬─────────────────────────────┘
         ┌──────────────────────┼──────────────────────┬──────────────────────┐
         ▼                      ▼                      ▼                      ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ SPEC-TRANSPILE  │    │ SPEC-PSEUDO     │    │ SPEC-INTERP-400 │    │ SPEC-PE-FUTAMURA│
│ • 40+ lang pairs│    │ • lm.pseudo/v1  │    │ • 400+ languages│    │ • 12 PE domains │
│ • Bands 0→5     │    │ • lm.pseudo/free│    │ • I_host+I_pseud│    │ • Lambda/Py/JS/ │
│ • Base-Teacher  │    │ • Alternating   │    │ • 5 info regimes│    │   weval/lm.mix  │
│   OPSD Warmup   │    │   Enc↔Exec CoEvo│    │ • Bi-level RL   │    │ • F1 → F2 → F3  │
│ • Speed+Equiv   │    │ • Compress×Speed│    │ • Active Probes │    │ • Supercompile  │
│   Pure GRPO     │    │   Pure GRPO     │    │                 │    │   Pure GRPO     │
└────────┬────────┘    └────────┬────────┘    └────────┬────────┘    └────────┬────────┘
         │                      │                      │                      │
         └──────────────────────┴──────────┬───────────┴──────────────────────┘
                                           ▼
              ┌────────────────────────────────────────────────────────┐
              │ Filter Best-of-Run Verified Optimal Trajectories       │
              │ (`tools/filter-best-optimality-distill.py`) +          │
              │ Exact Typed `specialist_teacher_checkpoints` Routing   │
              └────────────────────────────┬───────────────────────────┘
                                           ▼
              ┌────────────────────────────────────────────────────────┐
              │ Stage 5 Unified Generalist Consolidation               │
              │ • Starts from Gated Generalist (KL-anchored `ref_kl`)  │
              │ • On-policy Specialist-Teacher OPSD (all 4 specs!)     │
              │ • Best-of-run optimal trajectory replay + Base-Agent   │
              │   repo-engineering replay (zero agentic degradation!)  │
              │ • Stratified `21/21` `tinker_num` + Bridge + Visual    │
              │ • Promoted ONLY upon passing Expanded 8-Pillar Gate!   │
              └────────────────────────────────────────────────────────┘
```

Every single specialist uses our proven **Two-Phase Specialist Recipe**:
- **Phase A (Segmented OPSD + Verified Artifact Warmup, `~12–20` steps)**: Stabilizes schema/build/equivalence feasibility from deterministic references + Base-teacher trajectories (with live `prefix_messages` failure OPSD and `restore_optimizer=True` on same-run recovery).
- **Phase B (Pure Outcome Optimality GRPO, `~20–30` steps)**: `likelihood_rl_tasks_per_step=0`, larger `group_size=6`, `temperature=0.90`, `concise_bonus=0.02` (quality-first continuous reward — never reversing feasible ranking!), pushing speedup, pseudocode compression, held-out interpreter accuracy, and supercompilation beyond deterministic baselines!

### 6.2 Expanded 8-Pillar Canary Gate (Zero Silent Regression!)

Keep the existing promotion gates and add the three transformation panels below. Keep AlienLangBench informational. Within HyperPolyglot-50 reserve a sealed language-family partition for the final assessment; use a separate development and promotion panel for repeated checkpoint decisions.

The prospective HyperPolyglot registry currently reserves five language families with pinned sources and seven native-verified public witness programs. No reserved family overlaps the current Stage 5 corpus by declared language, family, repository, or known fixture digest. The 50-language scored panel and claims about historical exposure remain unestablished. [Reservation registry and audit](../tools/operator_portfolio/hyperpolyglot/README.md)

| Pillar | Benchmark | What It Guards Against |
|---|---|---|
| **P1** | `RealPolyglotBench v2` (16-task 8-lang canary + full 50-task final) | Core Bridge execution & side-effect regression |
| **P2** | `Wave 30B + Wave 34` Retention (`>= 83%`) | Mainstream multi-file & systems execution regression |
| **P3** | `AlienLangBench v1` (50 tasks, **quarantined**) — INFO + tracked | True OOD zero-shot transfer (never trained on!) |
| **P4** | `Wave 31` Frontier Paradigms (`>= 50%`) | Prolog/Forth/OCaml/Erlang reasoning regression |
| **P5** | `tinker_num` 92-task (`>= 13/21` beating `z=0`, + 2-step + autonomous readout) | Continuous numerical head regression |
| **P6 (NEW)** | **Whole-Repo Navigation & Base-Agentic Coding Probe** (Wave 41 held-out + edit/build/test) | Catches agentic software-engineering degradation! |
| **P7 (NEW)** | **Transpilation + Whole-Repo Pseudocode Canary** (held-out Bands 0–3, clean-room verified) | Measures build rate, hidden semantic equivalence, speedup, and pseudocode compression × execution fidelity |
| **P8 (NEW)** | **`HyperPolyglot-50` + Futamura Chain Probe** (unseen language families + F1/F2/F3 end-to-end) | Proves genuine interpreter synthesis & self-application rather than memorization |
| **CoT Health** | `empty <= 5%`, `trunc <= 25%`, `loops <= 12%` | Prevents CoT collapse, bloat, and repetition loops |

### 6.3 Non-Negotiable Data & Engineering Hygiene
- **Real OSS programs only**: Every single task traces to pinned real upstream commits, verified licenses, and real native execution — zero synthetic toy loops.
- **Lineage & Family Disjointness Audits**: Group forks, ports, translations, shared fixtures, and language families BEFORE splitting; run automated hash + syntax-normalized similarity + repo/commit overlap scans against ALL frozen benchmarks (`RealPolyglotBench v2`, `AlienLangBench v1`, `HyperPolyglot-50`, SWE-bench, Waves 1–51).
- **Adversarial Hard-Negative Verifier Tests**: Every new wave ships with unit tests verifying that (a) gold passes, (b) semantically equivalent reorderings pass, AND (c) broken/cheating/closure-wrapper/wrong-effect hard negatives **fail 100%**!
- **Continuous Local CPU Data Factory**: While Tinker executes remote specialist RL runs, local CPUs continuously build Nix language packs, capture real OSS execution traces, run Base-teacher tool loops, and mine hard dev failures into the next wave. All remote check-in timers remain `<= 45 minutes`, checkpoints are pruned atomically after replacement verification, and remote storage stays lean.

### 6.4 A portfolio of upstream consumers and independently checkable behaviors

Build a coverage ledger keyed by upstream lineage, source language, host runtime, guest language, workload, effect boundary, repository size band, information regime and meta-task. Count each lineage once per cell. Preserve the underlying counts when publishing macro averages. For the first deep slice, target **three independent consuming projects per semantic domain**, two distinct input or world-state families per consumer, and one independently reproduced disagreement or upstream regression per contract. Expand toward **six qualifying consumers per domain** across at least 18 domains. Include previously listed CLI, database, HTTP, DOM, numerical, constraint, parser and binary workloads alongside the acquisition leads below. Record license and redistribution terms for fixtures, fonts, language data and binary assets separately from source. These are acquisition targets. Qualification requires a pinned native replay.

| Semantic domain and primary sources | Runnable unit to acquire | Observable contract and static/dynamic split |
|---|---|---|
| Assistive technology and language-specific rewriting. [Liblouis](https://github.com/liblouis/liblouis), [BRLTTY](https://github.com/brltty/brltty) | Braille translation tables with includes, a real caller and upstream multilingual cases | Verify output cells, position mappings, contractions and back-translation where specified. Freeze the table and direction, vary text, cursor and emphasis. |
| Multilingual grammar and morphology. [Apertium English–Spanish](https://github.com/apertium/apertium-eng-spa), [GF resource grammars](https://github.com/GrammaticalFramework/gf-rgl) | Package a transfer pipeline or an actual grammar module with its lexicon and independent consumer | Preserve ambiguity sets, permitted ordering and unknown-word behavior. Fix grammar and direction, vary sentences and lexical coverage. Hold out grammar lineages and writing systems. |
| Typesetting and complex text layout. [Typst packages](https://github.com/typst/packages), [HarfBuzz](https://github.com/harfbuzz/harfbuzz) | An independently authored template and real document with a redistributable pinned font | Observe page boundaries, glyph runs, clusters and advances at the applicable interface. Freeze style and script, vary content, bidirectional runs and page breaks. Account for font assets in artifact size. |
| Bidirectional configuration editing. [Augeas](https://github.com/augeas/augeas) | A real lens package and configuration corpus with upstream get/put tests | Check the parsed tree, a second read after edit, preserved untouched text and parse failures. Specialize the lens while keeping file contents and requested edits dynamic. |
| Interactive fiction and persistent VMs. [Counterfeit Monkey](https://github.com/i7/counterfeit-monkey), [Glulxe](https://github.com/erkyrath/glulxe) | Build a redistributable upstream story revision and replay transcripts through a pinned VM and I/O frontend | Grade responses, legal actions, world state and save/restore across fresh processes. Hold story bytecode static for F1. Hold out entire other stories for F2. Verify rights to story assets before distribution. |
| Geospatial transformations. [PROJ](https://github.com/OSGeo/PROJ), [datum grids](https://github.com/OSGeo/PROJ-data), [GDAL](https://github.com/OSGeo/gdal) | A real consuming geospatial command with a pinned, offline coordinate pipeline and grid subset | Observe axis order, coordinate errors, nodata and out-of-grid behavior. Fix the projection pipeline and grid, vary inputs near discontinuities and grid boundaries. Derive error envelopes from the reference and units. |
| Clocked hardware and waveform consumers. [Ibex](https://github.com/lowRISC/ibex), [GTKWave](https://github.com/gtkwave/gtkwave) | A real RTL block with upstream testbench and a waveform-reading consumer | Check clock/reset edges, externally visible transitions and unknown-state semantics under a named simulator. Freeze parameters, vary stimuli and reset timing. Track event order inside a time step where observable. |
| Differential equations and discontinuous dynamics. [Modelica Standard Library](https://github.com/modelica/ModelicaStandardLibrary), [OpenModelica](https://github.com/OpenModelica/OpenModelica) | A composite model instantiated by a separately maintained upstream application | Compare dimensioned outputs, event ordering, zero crossings, initialization errors and solver tolerances. Freeze topology, vary parameters and trajectories. Record solver/version and numerical envelope. |
| Streaming DSP. [Faust libraries](https://github.com/FAUST-compiler/faustlibraries), [Faust](https://github.com/FAUST-compiler/faust) | An upstream effect or instrument that imports library modules, with real control and audio fixtures | Compare samples within the reference envelope, channel order, latency and persistent state across block sizes. Freeze signal graph and sample rate, vary controls and input streams. |
| Actors, replication and recovery. [RabbitMQ](https://github.com/rabbitmq/rabbitmq-server), [Automerge](https://github.com/automerge/automerge), [Automerge Repo](https://github.com/automerge/automerge-repo) | Acquire messaging and collaborative-document workloads as distinct contracts, each with a real consuming application | For queues, observe acknowledgments, redelivery and ordering under the selected mode. For replicated documents, observe heads, conflicts and convergence under saved delivery schedules. Freeze topology or schema, vary schedules and restarts. |
| Proof elaboration and executable mathematics. [Mathlib](https://github.com/leanprover-community/mathlib4) | A downstream Lean package that imports a theorem family, its actual build graph and executable declarations where available | Use the pinned kernel to check the statement and allowed axioms. Separately execute computational content and compare results. Track elaborator and kernel time separately. Hold out theorem families and dependencies. |

For each row, derive four related but independently verified assignments. **Transpile** the consuming package or a declared subsystem and run a downstream caller. **Encode and apply pseudocode** across its module boundary on new inputs and worlds. **Encode an interpreter** for a language actually used by that workload, exposing only a disjoint support set, then run the original upstream guest through both interpreter forms. **Specialize** on the table's static component and vary every declared dynamic component. Record a gap where an assignment lacks an independent oracle or reusable interpreter. For F2 and F3, require the frozen compiler or compiler generator to work on additional, unrelated downstream programs or interpreters. An upstream application reused at four stages supplies one lineage.

**Balance target languages as well as source languages.** Expand the 40-pair milestone into directed, contract-qualified routes through at least eight target execution models. Include actor/message passing (Erlang or Elixir), functional (OCaml or Haskell), relational (SQL or Datalog), array (BQN or Futhark), streaming signal flow (Faust), stack machine (Forth or WASM), native imperative and managed-host targets. Select OSS subsystems whose public contract each target can express. Preserve host glue, codecs and state adapters in the submitted tree and charge them to size and time. Test multiple incoming source families per target, reverse directions where meaningful, and a held-out source–target pairing with both constituent languages seen in different pairs. Publish route-level and target-model macro scores. This makes high-volume C/Python/Rust routes compete on the same ledger as less common destination paradigms.

### 6.5 Evaluation that distinguishes coverage, transfer and reuse

1. **Freeze four partitions before collection.** Training has public exploration cases and private selection cases. Development has disjoint lineages for ablations. The promotion panel is used at declared milestones. A sealed final panel is opened after the checkpoint, tools and reward are fixed. Any failure inspected for curriculum design belongs to development thereafter. Split templates, generated translations, copies of manuals, shared fixture packs and vendor trees as lineage groups. Report pretraining exposure as unknown where it cannot be audited.
2. **Cross at least two novelty axes at once.** Hold out familiar language × unfamiliar domain, unfamiliar language family × familiar domain, and both unfamiliar. Add a temporal slice from independently released upstream behavior changes, and a composition slice with familiar component languages meeting across an unseen FFI, build or persistence seam. Run matched one-shot, module-shot and interactive arms with the same evidence, including compilation and output budgets. Report infeasible inputs and outputs separately from wrong submissions.
3. **Choose oracles appropriate to the computation.** Multiple legal answers need a checker (proof, solver witness, parser ambiguity). Concurrency needs a schedule or an independent history checker, with native schedules and restart points recorded. Stochastic workflows need fixed native seeds for replay and independently sampled runs for distributional claims. Pin locale, clock, time zone, floating-point mode and relevant architecture. For C and FFI, characterize implementation-defined behavior on each named ABI and exclude undefined observations from equivalence claims. Report inconsistent oracles and unsupported surfaces in the inventory.
4. **Count outcomes across the entire funnel.** Publish discovered, licensed, buildable, reproducible, contract-qualified, sampled, submitted and verified counts. Break failures down by build, tool availability, timeout, context exhaustion, semantic mismatch and invalid oracle. Report macro accuracy by language family and domain, worst occupied cells with sample sizes, and paired uncertainty clustered by upstream project. Track total cost per verified downstream behavior, including failed attempts, generated artifacts, retrieval, specialization and subsequent reuse. Declare no finite break-even when per-use savings are zero or negative.
5. **Collect the next data from development failures.** Pick the largest under-covered domain or recurring failure, acquire a new consuming lineage, replay native behavior twice and run an independently sourced negative or documented upstream regression. Publish counts of new contracts separately from additional seeds, wrappers, ports and repeated examples. Keep sealed programs, transcripts and verifier diagnostics outside teacher retrieval, caches and reward.

### 6.6 Existing-Corpus Transformation Matrix (`7,431` Verified Train Rows Across Waves 18–51)

Before harvesting net-new upstream repos for Waves 52–62, `lm.exe` already holds **`7,431` pinned, live-verified real-OSS training rows** across Waves 18–51 on local disk. Transforming **training splits only** (`train.jsonl`, strictly excluding every frozen eval repo/commit and counting reused lineages explicitly in the coverage ledger so fresh Waves 52–62 supply all held-out evaluation lineages) provides immediate, zero-friction scale across all four pillars:

| Existing Training Waves (Train Split Only) | Verified Rows & Languages | Immediate Transformation Target |
|---|---:|---|
| **`wave35-compilers-interpreters-vms`** | `170` (Rust, Go, Py, TS, C) | **Pillar IV (Futamura 1 & PE)**: Real OSS parsers, AST evaluators, bytecode VMs, and typecheckers specialized to fixed guest programs/grammars. |
| **`wave32-long-horizon-dsl` + `wave29b-active-inspection`** | `357` (SQLite, Lua, Tcl, Kaitai, Protobuf, Py, Go, C) | **Pillar IV (PE) & Pillar III (DSL Interp)**: Bind fixed DSL scripts, binary schemas (`kaitai`/`protobuf`), or SQL schemas; vary packets/rows. |
| **`wave28b` + `wave28f` + `wave36` + `wave37` + `wave45`** | `830` (GLSL, DSP/FFmpeg, C++/Rust/Go/Py/TS codecs & B-trees/LSM, Verilog/SPICE/MuJoCo) | **Pillar IV (PE)**: Bind filtergraph, shader/codec config, DB schema, or circuit/control topology; vary live streams, frames, rows, or waveforms. |
| **`wave41-large-repos`** | `56` (50–428 file repos across 8 langs, Bubblewrap public+hidden tests) | **Pillar I (Bands 3–4 Transpilation) & Pillar II (`PseudoRepo`)**: Ready-made multi-window repo/subsystem transpilation & pseudocode workloads. |
| **`wave30`, `wave30b`, `wave33`, `wave34`, `wave43`, `wave44`, `wave48`** | `1,006` (Go, Java, Rust, TS, C++, Ruby, PHP, C, Bash, WASM, SQLite, Shell) | **Pillar I (Bands 0–3 Transpilation) & Pillar II (`lm.pseudo`)**: Already-sandboxed multi-file stateful OSS programs with native oracles and host-effect traces. |
| **`wave28a-asm-binary`** | `240` (`x86_64` O2 asm, C, Py, binary hex) | **Pillar I (Cross-Abstraction Transpilation)**: Low-level `x86_64` → C / Rust / `lm.pseudo` decompilation & semantic equivalence. |
| **`wave29b-boundary-checkpoints` + `wave39`** | `296` (C, Lua, Py, JS, Lean, Dafny, SMT2, Clingo) | **Pillar II (`lm.pseudo` Step-Level Fidelity)**: Existing intermediate state checkpoints verify that `PseudoRepo` preserves mid-run transitions, not just final return values. |
| **`wave29a-counterfactual-triplets` + `wave46` + `wave49`** | `416` (Polyglot counterfactual & buggy-vs-clean / Strict-vs-DWIM pairs) | **Pillars I & II (Anti-Shortcut Pair Verification)**: Translating *both* sides of a counterfactual or bugfix pair catches any lossy translation that collapses subtle 1-line semantic differences. |
| **`wave31` + `wave38` + `wave27b` + `wave28c` + `wave22c/27d`** | `944` (Prolog, Forth, OCaml, Erlang, Haskell, Verilog, jq, WASM, Lua, Tcl, SMT2, ASP, Lean 4, Dafny 4) | **Pillar III (Non-Mainstream & DSL Interpreter Packs)**: Immediate verified non-mainstream & formal language packs already executing natively on this machine. |
| **`waves 18/20A/22B/27B spec-to-exec` + `wave50` + `wave51`** | `~524` + `48` multi-window repo-repair traces (`runs/prelim-context/train-reference.jsonl`) | **Section 3.4 Mental-IR Alignment & Base-Agentic Replay**: Lossless `lm.pseudo/v1` triplets, VM-verified `<mechanistic_trace>` OPSD scaffolds, and batched-navigation / handover replay. |

---

## 7. High-Velocity Execution Roadmap (Waves 52–62 & Stage 5)

The table below gives the target scale and promotion criteria. The implementation review records the distinct source repositories, independent pairs, native programs, verified artifacts and actual model outcomes available for each pillar. [Release and outstanding coverage](operator-training-course-review.md) · [Reproducible counts](../tools/operator_portfolio/scale-observed.json)

| Wave / Phase | Concrete Deliverable | Target Scale & Real-OSS Coverage | Verification & Promotion Criterion |
|---|---|---|---|
| **Infra Sprint (`Repo Atlas v2` + `Polyglot Farm` + `causal_dag_v3`)** | 1. Unified Dual-Tree Workspace (`src://` + `dst://`), 4-Tier Repo Atlas (SCC DAG + L1 Interface/Effect Cards + parallel batched `repo.*` + typed-contract `context.handover`)<br>2. `causal_dag_v3` Boundary Equivalence Grader + Clean-Room Target Sandbox<br>3. `tools/polyglot_farm/` Nix-Flake + `bwrap` + `strace`/proxy universal capture<br>4. `tools/lm_pseudo_vm.py` deterministic `lm.pseudo/v1` reference VM | Unified across Python, JS/TS, Polyglot, and LargeRepoEnv; first **100 Nix language packs** live-tested in Sprint 1 | Conformance tests pass across all 4 loaders; Repo Atlas v2 beats legacy manifest on Wave 41 ablation; `causal_dag_v3` passes equivalent reorderings & rejects corrupted states/lost updates/cheats |
| **Wave 52 — Natural Parallel OSS Rosetta Corpus** | Harvest & cross-verify real upstream multi-file OSS ports (`jq`/`gojq`/`jaq`, `awk`/`goawk`, `coreutils`/`uutils`, `zlib`/`flate2`/`pako`, parsers/codecs/CLI/crypto/DB tools across 20+ languages) | **1,500–3,000** verified parallel repo pairs (Bands 0–3) | 100% clean-room native dual-run verification on real inputs + zero frozen-eval overlap |
| **Waves 52A–52C — Reactive Outside-Process I/O & Inverted-Playwright Browser Execution** | Execute [reactive-environment-and-browser-io-brief.md](reactive-environment-and-browser-io-brief.md): activate `effects_v2` (`proc.exec`, `db.*`, `net.*`, `fs.*Bytes`, `time.*`, `rand.*`) in live multi-turn Bridge; add reactive `io.readLine`/`event.recv`/`proc.spawn`/signals/concurrent peer mutations; harvest real-OSS web apps via Playwright+CDP where the model *executes the page codebase* against DOM/ARIA, Storage (incl. IndexedDB/Cookies/CacheAPI), Workers (Web/Shared/Service/BroadcastChannel), Network (`fetch`/WS/SSE/Beacon), History & Downloads; wire 7-class interaction-surface tracking | **2,900–5,100+** live reactive & inverted-browser episodes (`500–800` `effects_v2` Bridge, `600–1,000` streams/daemons/signals/pipes, `1,500–3,000` Inverted-Playwright browser exec + `300+` UI/hardware) | 100% `causal_dag_v3` equivalence + adversarial hard-negative rejection + 7-class `interaction_surface_ledger.json` + zero leaked Chrome/server processes |
| **Wave 53 — Base-Teacher Agentic Transpilation (Bands 0–5)** | Run `Inkling-2-Mini` Base teacher with full `Repo Atlas v2` + `repo.build` + `repo.trace_diff` + `repo.profile` tools across 40+ language pairs (including C→Rust, COBOL/Fortran/Perl/Bash→Go/Rust/Py, stateful SQLite/HTTP services, & 50–500 file repos!) | **4,000–10,000** verified target repos + authentic multi-turn repair trajectories (Bands 0–5) | Frozen hidden-test pass + empirical One-Shot vs SCC Module-Shot vs Interactive comparison table per Band |
| **Wave 54 — Whole-Codebase Pseudocode (`lm.pseudo/v1` + `free`) & No-Code Mental-IR Alignment** | Bootstrap `lm.pseudo/v1` multi-file repos across Bands 0–4 via deterministic front-ends + Base teacher; upgrade the `~300` legacy `spec-to-exec` rows (`Waves 18/20A/22B/27B/51E`) to lossless `lm.pseudo/v1` triplets and add VM-verified `lm.pseudo/v1` `<mechanistic_trace>` OPSD scaffolds for existing no-code tasks (`Waves 50, 51, 28C–F, 32, 39`) | **3,000–6,000** whole-codebase pseudocode repos (1 to 200+ files) + **15,000+** `(PseudoRepo, D)` execution traces + **~1,100** aligned no-code mental-IR tasks | 100% reference-VM & native-oracle equivalence; adversarial wrong-pseudocode hard negatives rejected; A/B comparison of Direct vs `Spec → lm.pseudo → ApplyPseudo` on frozen Waves 50/51 |
| **Waves 55–57 — The 400-Language Polyglot Corpus & `HyperPolyglot-50`** | Scale Nix + Emulator Polyglot Farm: **100 → 250 → 400+ executable languages** across all 14 paradigm families; mine real OSS packages/scripts + manuals + stdlib docs + universal syscall/proxy traces | **350–500 languages**, **25,000–50,000+** verified real OSS programs & traces; **50 family-held-out languages** frozen in `HyperPolyglot-50`; `AlienLangBench v1` strictly quarantined | Reproducible offline Nix/container replay per language; lineage-disjoint support vs query splits; 5 info regimes populated |
| **Wave 58 — Generalized Interpreter Synthesis (`I_host` + `I_pseudo`)** | Teacher-distilled & verified Python/JS runnable interpreters (`I_host`) + compact pseudocode operational semantics (`I_pseudo`) across 350+ training languages and all 5 info regimes (incl. Active Probe trajectories!) | **2,000–4,000** verified frozen interpreter artifacts (`I_host` & `I_pseudo`) tested on **10–50 unseen programs each** | Every artifact frozen before query reveal; beats direct spec-in-prompt & mismatched-interpreter controls |
| **Wave 59 — Arbitrary Partial Evaluation Across 12 Domains** | Harvest & verify real-OSS specialization tasks across all 12 domains (regex, parser, SQL, VCL/policy, templates, binary codecs, numerical/sparse, DSP/CAD, logic, config, VMs, `lm.pseudo`) + `weval` WASM traces | **3,000–5,000** verified `(P, S) → R(D)` specialization tasks with unseen dynamic inputs & randomized speed/size benchmarks | Anti-closure-wrapper & zero-premature-effect gates pass 100%; measured speedup & break-even logged |
| **Wave 60 — Full Futamura Projections 1 → 2 → 3 (4 Substrates)** | Implement & verify deterministic reference self-application chains on `Lambda-Mix`, `PyMix`/`JSMix`, `weval` (F1), and **`lm.mix`** (`lm.pseudo` self-applicable PE!), plus cross-domain interpreters from Wave 58 | **1,500–3,000** F1 tasks, **300–600** F2 compiler-synthesis chains (each compiling 10–30 unseen OSS programs!), **50–100** F3 `cogen` chains (each generating compilers for unseen interpreters!) | Every intermediate artifact archived & independently verified; full `(I, M, C, G, Apply)` substitutability matrix green |
| **Wave 61 — Cross-domain downstream consumers** | Qualify the portfolio in §6.4 with independent callers, licenses and executing observers. Build four assignments per eligible lineage and archive the complete dependency and asset closure. | First milestone of three independent consumers per domain, expanding to six across 18 or more semantic domains. Count qualified cells and publish gaps. | Each claimed cell has fresh native worlds, passing equivalence and a discriminating failure. |
| **Wave 62 — Unseen compositions and release changes** | Freeze the crossed, temporal and composition panels in §6.5. Run direct, pseudocode-pivot and interpreter → compiler → target pipelines on matching downstream contracts. | Include generated-source, mixed-language, stateful restart and multi-window episodes across the size bands. | One frozen checkpoint per arm, sealed family splits, stage-wise substitution and project-clustered comparisons. |
| **Stage 5A — Four Isolated Specialist Runs (Two-Phase RL)** | Train **Spec-Transpile**, **Spec-Pseudo-CoEvo** (3 alternating rounds!), **Spec-Interp-400** (bi-level Encoder/Apply RL), and **Spec-PE-Futamura** (Faithful Self-App → Neural Supercompilation!) independently off gated Stage 4 Champion | Dedicated 30–60 step two-phase RL per specialist + `filter-best-optimality-distill.py` | Each specialist demonstrates decisive held-out gains over Base & Stage 4 Champion on its own benchmark suite |
| **Stage 5B — Unified Generalist Consolidation & 8-Pillar Gate** | Distill all 4 specialists via exact typed `specialist_teacher_checkpoints` + best-of-run optimal trajectories + Base-agentic repo replay + stratified `21/21` `tinker_num` into the single unified `lm.exe` model | 40–60 step KL-anchored joint OPSD + replay consolidation | **Passes ALL 8 Pillars + CoT Health on the Expanded Canary Gate**, including held-out measurements on **`HyperPolyglot-50`**, whole-repo transpilation, pseudocode compression×speed, and end-to-end **Grand Composition (`Spec → I → C → T → Verified Execution`)**! |

The reactive specialist uses the [Wave 52 training configuration](../training/configs/inkling-wave52-reactive.json). The [joint OPSD configuration](../training/configs/inkling-v17-stage4-joint-opsd-consolidate.json) draws its live Bridge, visual-loop, and teacher trajectories from the same splits. See the [collection commands and verification record](wave52-reactive-collection.md) for source pins, observed coverage, and reproduction.
