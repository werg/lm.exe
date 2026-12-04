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
