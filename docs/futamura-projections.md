# Futamura projections with Similix

The verifier runs Anders Bondorf’s Similix 5.0 from the upstream mirror at
[`44ac2d70fbb1367bb6029d1267a7adc282b5415a`](https://github.com/shih-liang/Similix/tree/44ac2d70fbb1367bb6029d1267a7adc282b5415a).
The checkout includes the project’s GPL-2.0-or-later license and copyright
notices. The Racket host adapter supplies the platform procedures described by
the upstream installation guide. All three interpreters and guest programs
come from the upstream distribution.

| Interpreter | Static program input | Dynamic inputs checked |
| --- | --- | --- |
| Mixwell | `examples/app.mw` | Four pairs of lists spanning empty and nonempty lists |
| Lazy combinators | `examples/evens.com` and the entry symbol `goal` | Four prefix lengths of the lazy even stream |
| MP | `examples/power.MP` | Four pairs of input lists, with return value and complete final MP store compared |

1. **F1** applies the upstream specializer to an interpreter with its guest
   program fixed and emits the target.
2. **F2** specializes `spec.sim` with the binding-time-annotated interpreter
   fixed. The resulting compiler receives the guest program and emits a target.
3. **F3** preprocesses `spec.sim` with binding times `(s d s d)` and passes
   that representation as static input to the same specializer. The resulting
   generator receives each annotated interpreter and emits its compiler. Each
   compiler then emits a target for its corresponding guest program.

Each stage runs in a fresh Racket process. The host rejects attempts to load
the bundled compiler generator and suppresses generic specialization in the
generated compiler and target stages. The verifier checks residual arity and
compares Scheme values across F1, F2 and F3 against direct interpretation.
For MP it checks the identity and contents of the store before runtime, after
artifact generation and after loading the residual. Each dynamic case then
compares the runtime return value and final store. This tests early changes to
the MP store and the tested final mutations. The inputs measure the three
projections and their semantics on the listed cases.

## Run and replay

Use Python 3, Git, and Racket with the `r5rs-lib` package. The verifier has
been exercised with Racket 8.15 CS. Choose a new output directory.

```bash
raco pkg install --auto r5rs-lib
python3 tools/futamura/run.py verify runs/futamura-similix
```

The bundle retains the pinned checkout and license, compiler generator,
compilers, residuals, observations, per-stage logs, and a manifest with
artifact SHA-256 digests and compiler/target byte-equality observations. To
replay particular emitted stages in separate directories without fetching
upstream again, run:

```bash
python3 tools/futamura/run.py replay runs/futamura-similix derived-compiler \
  --subject mp --output runs/futamura-replay-cogen
python3 tools/futamura/run.py replay runs/futamura-similix compile-f3 \
  --subject mp --output runs/futamura-replay-compiler
python3 tools/futamura/run.py replay runs/futamura-similix run-f3 \
  --subject mp --output runs/futamura-replay-residual
```

Replay copies the selected stage’s inputs from the bundle. Target replay
includes the saved residual, its primitive declarations, the host runtime,
and the saved interpretation oracle. It runs with the guest source,
interpreter and generic specializer physically absent.

The bundle can also be published through the repository artifact store. Run
this in the training Python environment.

```bash
python tools/repo-artifact.py --store runs/futamura-artifacts publish \
  runs/futamura-similix tools/futamura/repo-contract.json
```

From a restored checkout, `python3 run.py replay .` takes the same stage,
subject and output arguments.

## Stage17 supervision and held-out projection

Use the training Python environment to export complete artifacts. The exporter
checks artifact digests and measures the exact Inkling renderer context and
trainable token counts. It rejects over-budget rows before writing the dataset.

```bash
python tools/futamura/export_supervision.py runs/futamura-similix \
  runs/futamura-supervision
```

Add the resulting `train.jsonl` as a Stage17 SFT source. It contains four
full-file completions covering the Mixwell and lazy-combinator F1 targets and
F2 compilers. The byte-identical F3 compilers remain available in the evidence
bundle. The separate `eval.jsonl` contains user prompts for MP F1, MP F2
and construction of the F3 generator. It omits target text, runtime cases
and observations. This split measures transfer between interpreters from
the same upstream repository. The Similix implementation is shared context
across the splits.

The learned F1 comparison samples a gated checkpoint on the held-out MP
prompt and runs its emitted file alongside the exact Similix F1 artifact.
The sandboxed candidate receives the support runtime and primitive declarations.
The trusted comparison matches the observed return values and complete MP store
against the locally recorded interpreted reference across all four inputs.
With `TINKER_API_KEY` set in the training environment, run:

```bash
python tools/futamura/sample_mp.py runs/futamura-supervision/eval.jsonl \
  runs/eval-v17-tier3c-final-canary-gate/canary_gate.json runs/futamura-mp-sample
python tools/futamura/grade_mp.py runs/futamura-similix runs/futamura-mp-sample
```

## Independent interpreter through the shared IR

The cogen integration supplies a second upstream project's complete first-order Scheme interpreter and real programs for factor tests, powers and repeated-prefix pattern search. Both Similix-generated compilers processed all three programs. Each projection matched all 17 native inputs, and a second independent build reproduced the compilers and residuals byte for byte. The emitted Scheme residuals were then translated to shared `lm.pseudo/1`, restored, and executed in isolation. All 51 route/input comparisons matched. On six KMP queries, downstream Tier3C got 3/6 with the shared IR and 2/6 directly. The direct arm produced three parseable responses, and the IR arm produced six. [Projection chain and timings](../tools/futamura/cross_cogen/README.md) · [Shared IR lowering and neural comparison](../tools/futamura/cross_ir/README.md)

The Larceny guest panel adds Ackermann, Fibonacci, and Takeuchi with integer and list counters. Fresh Racket runs agree with 180 target executions, from three projection routes on 60 dynamic cases. The substitution grader accepts executable replacements for the generator, compiler, target, or upstream Scheme interpreter, and rejects wrong-result controls for the first three. Its interpreter slot also accepts source emitted by the gated encoder. The first encoder sample failed the Scheme reader, while replacing that slot with the authentic cogen source reached and passed final native verification. [Larceny verification and artifact substitution](../tools/futamura/blind/README.md)

## WebAssembly projection with weval

The separate weval substrate implements F1 over three Lua bitwise kernels from PUC-Rio's source tree. Standalone specialized WebAssembly modules reproduced 384 native Lua results. The verifier checks actual dispatch to each emitted VM function and rejects a runnable module generated for the wrong guest. Warmed V8 runs were 1.26–1.43× faster than generic snapshots in the recorded run. [WebAssembly replay and evidence](../tools/futamura/weval/README.md)

## Shared IR self-application

`lm.mix` executes as a shared IR module and accepts that same executable representation as its subject. One archived shared-IR compiler generator produced compilers for the original cogen Scheme interpreter port, the independent Mixwell interpreter port, and the previously sampled Stage58 JSON Pointer interpreter. Across 46 native observations, the three projection routes produced 138 matching target executions. The Pointer continuation uses two Twilio references and three complete upstream documents. [Shared IR replay, exact artifacts, and coverage boundary](../tools/futamura/lm_mix/README.md)

Memoized shared-IR lowering reproduces the same 180 native observations at a 4,096-call budget. The imported cogen List Takeuchi residual reaches all 15 native results, up from 12 at the same higher budget. [Shared-IR replay and budgets](../tools/futamura/blind/README.md#bounded-memoization-in-the-shared-ir)

## Frozen macro libraries and native shell worlds

GNU M4 freezes the pinned Autoconf M4sugar and M4sh library closures. The five authored M4sugar cases preserve stdout and diagnostics, and the five M4sh guests emit the identical shell bytes. Running those scripts preserves eight native filesystem worlds. The wrong runnable shell control returns success while omitting the required directories. [Macro expansion, size, timing, and course receipts](../tools/futamura/m4_frozen/README.md)
