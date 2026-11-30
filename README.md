# lm.exe

**`lm.exe`** trains and evaluates language models to *directly execute* real open-source programs and natural-language specifications across **18 programming languages**—emitting live, causally ordered side-effect tool calls (`fs.*`, `http.request`, `env.*`, `kv.*`, `sqlite3.*`, `browser.*`, `code.load`, `context.handover`) and verified semantic outcomes without running an external interpreter at inference time.

## Supported Languages (18)

- **Dynamic & Web**: JavaScript, TypeScript, Python
- **Systems & Compiled**: C, C++, Rust, Java, Zig, WebAssembly (WASM)
- **Functional**: Haskell, Racket
- **Scripting & Data**: Bash, Perl, Lua, Tcl, AWK, jq, SQL (SQLite)

## Core Capabilities

- **Clean OS-level side-effect capture**: `strace -f` + `_RecordingHttpProxy` chronological capture for all 13 native/scripting languages, plus in-process Node/V8, Python, SQLite, and WASM execution hooks.
- **100% Semantic Verifier**: flat semantic value comparison, semantic JSON HTTP body matching, case-insensitive & transport-default HTTP header matching, causal-epoch commutative-read reordering, and mutable virtual world grading (`worldMode: "stateful"`).
- **Multi-file on-demand code browsing & context compaction**: `code.list` / `code.search` / `code.load` (whole file, outline, imports, symbols) + parallel batched `tool_calls` + multi-window `context.handover`.
- **`spec_to_exec` (NL Spec → Pseudocode Plan → Live Execution)**: executes real-OSS behavioral specifications with zero source code in the student prompt, planning via structured pseudocode inside `<thinking>` and distilling with Privileged Hidden-Source OPSD (`<source_oracle>`).
- **Tinker SFT + Hybrid Likelihood/Multiturn KL-RL + OPSD**: clamped trajectory length normalization, capped difficulty sampling, centered OPSD token deltas, and durable checkpoint/update recovery.

## Repository Layout

```text
lm.exe/
├── src/                  # Active JS/TS/WASM execution runtime, tracers, codecs, and semantic verifier
├── training/
│   ├── tinker_js/        # SFT/RL/OPSD runner, Tinker adapter, spec_to_exec, benchmark harnesses
│   ├── tinker_py/        # Python execution bridge, tracer, virtual world, HTTP/FS/KV tools
│   ├── tinker_multilang/ # 15-language strace -f + HTTP proxy execution runtime & codebase loader
│   ├── tinker_sql/       # SQLite schema/query planner & execution verifier
│   ├── configs/          # Active Stage 13–15 SFT/RL configs + smoke config
│   ├── fixtures/         # Lightweight regression & smoke fixtures
│   └── tests/            # Unit & integration test suite
├── tools/                # Execution bridges, AST-to-pseudocode helper, benchmark eval CLIs, Wave 14–20 OSS builders
├── test/                 # JS/TS/WASM execution & verifier unit tests
└── runs/                 # Local-only (gitignored) frozen benchmarks, real-OSS waves, and eval artifacts
```

## Quickstart

```bash
# 1. Install Node dependencies (acorn + typescript)
npm install

# 2. Create Python environment (.venv-tinker) via uv
uv venv .venv-tinker --python 3.12
uv pip install --python .venv-tinker/bin/python -e ./training

# 3. Run full JS + Python verification suite
npm test

# 4. Evaluate a Tinker checkpoint on RealPolyglotBench v2 (15 non-JS/TS/Py langs)
TINKER_API_KEY="$(tr -d '[:space:]' < "$HOME/tinker")" \
  npm run eval:polyglot -- run \
    --model thinkingmachines/Inkling-2-Mini:peft:65536:free \
    --benchmark runs/real-polyglot-bench-v2/benchmark_full_15lang.jsonl \
    --checkpoint <tinker_sampler_path> \
    --output-dir runs/real-polyglot-bench-v2/eval-custom
```

## Current Checkpoints & Benchmarks (2026-11-30)

- **Latest RL checkpoint (`Stage15B-RL60`)**: `core_260 = 206/260 (79.2%)` (all-time high), **`RealPolyglotBench v2` (15 real-OSS languages) = `86/150 (57.3%)`** (`sql 100%`, `jq 90%`, `racket 90%`, `perl 80%`, `cpp 80%`, `rust 80%`, `java 70%`, `c 50%`; causal pairs `48.6%`).
- **Frozen benchmarks (`runs/`)**: `RealPolyglotBench v2` (150 tasks, 15 langs), `SpecExecBench v2` (208 tasks, 18 langs), `SpecExecBench v1` (89 tasks), `RealExecBench v1` (146 tasks), `PolyglotExecBench v1` (+ ext & fp).
