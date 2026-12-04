# Operational semantics support cases

This pack adds executable support for GNU Make, Vimscript, WebAssembly and DOT. Each example gives a learner the pinned upstream program, an invocation or editor action, a scoped semantic contract, and an exact JSON observation shape. Every case ran twice in independent Linux sandboxes.

| Language | Public upstream family | Blind upstream family | Observed behavior |
| --- | --- | --- | --- |
| GNU Make | GNU Make's conformance fixtures | Fennel's Makefile | Target-specific inheritance and overrides, order-only prerequisites, ignored versus fatal recipe errors, and mtime-based invalidation of the real executable |
| Vimscript | Vim Commentary | Vim Surround | Mapping execution, paired delimiters, precise in-memory buffer changes, and unchanged on-disk input |
| WebAssembly | WABT's host-memory example | WebAssembly spec's memory conformance | Imported memory, ordered host calls, byte stores and loads, out-of-bounds traps, and failed growth |
| DOT | Graphviz's DOT guide programs | Ruby-Graphviz example programs | Scoped defaults, expanded directed and undirected endpoints, edge multiplicity, endpoint routing attributes, and subgraph membership |

The pinned [source and license manifest](pins.json) identifies the upstream versions. A second execution confirms every observation. The Make fixtures check their upstream expected output, Vim Surround verifies the documented resulting lines, and the WebAssembly trap cases agree between the native WABT conformance interpreter and a separate V8 execution. The DOT view omits layout coordinates and keeps semantic attributes and repeated edges.

## Replay

Run from the repository root with Git, Bubblewrap, prlimit, Python, GNU Make, Lua, Vim, Graphviz, Node 22+, and WABT.

```sh
python3 tools/operational_semantics/farm/build.py
python3 tools/operational_semantics/farm/grade.py --predictions model-predictions.jsonl
```

The scorer accepts one JSONL object with `id` and `result` per selected case. It compares strict semantic JSON, preserving Boolean versus number types and action order. It defaults to the blind split. Use `--split train` only for the public checks. Each observed case appears once in an explicitly selected split, and repositories and program-file digests are disjoint between splits.

The build emits `train.jsonl` with eight complete learner examples and `blind.jsonl` with six prompts whose assistant answers are withheld. The native grading observations live in separate local per-case files under `runs/operational-semantics-farm/rows`. The [execution receipt](observed-2026-12-04.json) records the source identities and hashes without exposing blind answers.

## Public probes and live held-out evaluation

`probe.py` runs the allowlisted public programs with narrowly bounded inputs. List a language's probes or supply one JSON request.

```sh
python3 tools/operational_semantics/farm/probe.py --language gnu-make
python3 tools/operational_semantics/farm/probe.py --language webassembly \
  --request '{"probe":"wasm.rotate","args":{"text":"Hello","fill":61}}'
```

The public tool can vary Make's targets, command-line variables, and existing targets, Vim's buffer-local comment formatting and toggle count, WebAssembly's imported memory and data bytes, and DOT's initial defaults. Every request starts a new native sandbox. It accepts neither source code nor file paths or commands from the model. The probe catalog only selects the four public repositories.

`live.py` compares the same six blind prompts and the same operational prose in three conditions. Prose-only supplies no examples. Fixed supplies two preselected public native observations. Active gives the model two tries to choose public native probes and requires at least one successful probe before accepting a prediction. The sampler reads the blind prompts but never opens the expected outcomes or executes a blind program. `active_report.py` grades the captured answers afterward, in a separate process.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/farm/live.py \
  --gate runs/eval-v17-tier3c-final-canary-gate/canary_gate.json
python3 tools/operational_semantics/farm/active_report.py
```

The [live run receipt](live-observed-2026-12-04.json) covers all 18 episodes for the gated Inkling checkpoint. The independent replay reproduced all eight fixed observations and six active observations.

| Condition | Native observations per episode | Parseable final answers | Exact blind passes |
| --- | ---: | ---: | ---: |
| Prose | 0 | 3/6 | 1/6 |
| Fixed | 2 | 4/6 | 1/6 |
| Active | 1 | 4/6 | 1/6 |

Every active episode used one successful probe. All three conditions passed the same WebAssembly memory-trap case. Five episodes hit the generation length limit and two more stopped without a parseable final answer. This run provides no evidence of improved exact accuracy from either example condition. The active and fixed conditions received different numbers of native examples.
