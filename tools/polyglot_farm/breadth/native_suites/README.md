# Native guest suite replay

This collector turns published language tests into semantic Apply rows. It verifies
the authored stdout, status, assertion or return contract and then reobserves
the same guest in a fresh network-isolated world. It records stdout precisely,
JSON-compatible Starlark globals, native Luau return values, and changes to
the initial working tree. Successful Lox rows additionally require agreement
between the upstream C bytecode VM and the independently implemented Java
tree walker. Wren CLI supplies the actual filesystem and stdin observations.
Each retained case keeps its repository, revision, archive checksum, original
fixture location and program checksum.

| Runtime | Workload and boundary |
| --- | --- |
| Wren | Core and language conformance suites plus the separate CLI I/O test repository |
| Lox | Authored syntax, runtime error and observable execution tests from Crafting Interpreters |
| Starlark | Chunks from the Go implementation's evaluator tests, with its native assertion library and JSON conversion |
| Luau | Small, assertion-bearing Luau conformance modules, including Luau-specific constructs. These share Lua lineage. |

The observed sweep yielded 1,112 qualified native cases, including 522 error
controls, and 1,073 Stage17 rows from 1,071 distinct source hashes. The Lox
cross-check covered 123 successful cases. The trainer rendered all rows
and rejected a corrupted stdout for each. The largest context was 6,521
tokens. The checked-in report binds the generated shards to the replay.
[Native receipt](observed.json) · [Trainer source manifest](source-manifest.json)

The fixture files remain pinned in `sources.json`. The bridge only observes
execution and loads the upstream test modules. Lox and Wren fixture markers
are removed from prompts before execution, keeping original line numbers.
The Starlark and Luau sources retain executable assertions. Starlark rows use
observable globals or stdout, and Luau rows use the full module return and
stdout. A Luau conformance module reaching its common `OK` return is one
verified module, regardless of how many assertions it exercises. The scope
is conformance workloads from five fixture repositories and four language
labels. Wren and Wren CLI share a language family, and the two Lox implementations
come from one source repository.

## Wren CLI descriptions and held file programs

The existing interpreter specialist already includes direct source Apply,
typed IR Apply and a Thue description-to-Apply shard. The Thue rows teach
rewrite behavior from operational semantics. The Wren comparison brings
operational rules and worked examples to file lifecycle and byte
overwrites in a separate guest and runtime.

Two public programs provide the demonstrations. The collector withholds the
rest of the Wren CLI file family from bulk training. Four held programs
exercise explicit-offset overwrite, truncation and scoped closure, writing
after close, and unlinking an open file. The unlink case starts with a file
seeded from upstream's own text fixture and requires the actual final deletion
as well as stdout. The same held source and initial world appear in direct,
examples-only and rules-plus-examples conditions. The rules cite the Wren
manual in a different repository from the guest fixtures. A fourth condition
for the offset query changes one rule to insertion, which would produce
different bytes with the same authored offsets. Its verifier still grades
against the native overwrite observation.

The gated Stage17 sampler returned valid complete JSON in all four overwrite
conditions. Direct, examples-only and rules-plus-examples each missed the
native stdout. Direct also predicted a deletion from the initially empty
world. The altered-rule arm missed both native overwrite and the independent
insertion calculation. Each condition used one response on the same held
query at temperature zero. [Checkpoint and predictions](overwrite-observed.json)

Use `compare.py --sample` to collect the four frozen responses and
`compare.py` to rescore the local receipts.

## Reproduce

From the repository root, use the Stage17 Python environment and local
`bwrap`, C/C++ and Java toolchains, make, CMake and Go. Go may fetch the
toolchain and upstream dependencies identified by the pinned checkout's
`go.mod` and `go.sum` on a clean build.

```bash
.venv-tinker/bin/python tools/polyglot_farm/breadth/native_suites/collect.py
```

The default output is `runs/polyglot-breadth/native-suites/`. Use an independent
`--out` for focused `--only` replays. The cache preserves immutable archives,
completed builds and per-case receipts. Omitted cases remain visible in
`native.jsonl`. `report.json` binds the outputs and runtime binaries by SHA-256.
`train.jsonl` is the Stage17 source with `neural_interpreter_apply` verifiers.
`native-controls.jsonl` records authored negative executions, including held
cases where applicable. Keep `transfer.dev.jsonl` and `transfer.json` outside
training. The collector makes no model calls.

## Paired Lox Encode and Apply

The Lox expression lane compiles the handwritten JavaScript-shaped frontend
in `lox-expressions.js` into two executable `lm.pseudo/1` artifacts before
replaying any guest. They share tokenization, expression precedence, binding,
lazy logical operations and observation handling. Their equality instruction
models the different numeric equality used by the upstream C bytecode VM and
Java tree walker. Those two compiled native hosts run the original Lox guest
separately. The frontend is a bounded reference for the expression fragment
and runs in the shared IR evaluator.

The learner encodes the complete positional instruction tree from the rules
and two public native examples. Its paired Apply tasks take the same frozen
artifact plus a different guest. They supervise exact stdout, integer process
status and final world delta. Training guests come from Crafting Interpreters.
The three held fixtures come from the separate MIT-licensed SafraNako
interpreter project. Its division test supplies an authored standalone NaN
comparison. The collector preserves that exact statement and uses both
original native hosts to grade it. This isolates equality from the other
statements that print nonfinite numbers using host-specific spellings. The
public suite independently exercises NaN equality and inequality through a
variable. Stage17 rejects a swapped native answer on both contrasting guests
and rejects mismatches between an artifact digest and its structured prompt.

```bash
PYTHONPATH=training .venv-tinker/bin/python tools/polyglot_farm/breadth/native_suites/lox_pair.py
PYTHONPATH=training .venv-tinker/bin/python tools/polyglot_farm/breadth/native_suites/lox_compare.py --sample
```

The train-only export has 78 Stage17 datums, comprising two complete
interpreter encodings and 76 Apply rows. Two native hosts and two shared IR modules
agreed on their respective full observations for all 41 programs. The
six held prompts have separately stored answers. The frozen sampler
matched neither complete observation when given the artifact or the named
dialect. Both artifact responses reported a runtime error. One direct
response recovered the native stdout but used a different status field.
[Native receipt](lox-observed.json) · [Frozen sampler receipt](lox-comparison-observed.json)

The train-only export is `runs/lox-expression-interpreter/train.jsonl`.
The downstream sampler receives only the frozen artifact and guest, or the
same guest and the named host rule. Both arms receive the integer status and
stdout contract. The grader opens the separate held oracle after sampling.
