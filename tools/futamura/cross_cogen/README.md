# Cross-project Futamura projections

The independently pinned cogen project provides a complete first-order Scheme interpreter and upstream tests for prime detection, exponentiation and Knuth–Morris–Pratt search. Similix supplies the self-applicable specializer. An ADT declaration file binds primitive names absent from the default Similix library. The interpreter implementation and all guest definitions remain byte-for-byte upstream code. [Interpreter and fixtures](https://github.com/darius/cogen/tree/8aef5822bb49b22b840a8f7ac0f9b27d7112e1cf) · [Similix](https://github.com/shih-liang/Similix/tree/44ac2d70fbb1367bb6029d1267a7adc282b5415a)

F1 specializes the interpreter to each guest. F2 specializes the specializer to the interpreter and runs that compiler on each guest. F3 applies the specializer to its own annotated definition to produce a compiler generator, then applies this generator to the newly acquired interpreter and uses the resulting compiler on each guest. Separate sandbox invocations run each stage. The generated compiler receives the guest source and its entry name. A residual receives the dynamic arguments, with the original guest, interpreter, specializer and compiler absent from its sandbox.

All three routes reproduced the 17 upstream observations, including repeated-prefix matching failures. Two independent builds produced identical compiler and residual hashes. Both generated compilers had the same bytes and all three residuals matched per program. The 51 native residual executions establish behavior on 17 distinct inputs. The report includes warmed, in-process timings using the median of five batch durations per workload (100 repetitions of its full case set per timed batch). Results are in milliseconds per original case on this host. [Machine receipt](observed.json) · [Residual-to-shared-IR transformation and downstream neural Apply](../cross_ir/README.md)

Run from the root with Git, Bubblewrap, a Racket distribution with R5RS and JSON support, and the project's Python environment. The builder fetches the pinned revisions on first use, preserves both licenses and reuses a completed stage after validating its dependencies and outputs. A different output directory performs a fresh build.

```bash
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/cross_cogen/build.py
```

## Stage 5 direct projection supervision

`stage5.py` exports the generated power and factor F1 targets plus the F2
compiler for the pinned cogen interpreter. The F3 route produced the same
compiler bytes. Its compiler generator is shared with the existing Similix
supervision, so the exporter records that artifact without adding another
training row. The three training rows and one prompt-only KMP row pass the
Stage17 renderer. The largest context is 33,462 tokens.

The KMP verification runs the original generated target and a runnable version
that inverts its result against the six upstream tests in separate residual
worlds. The reference passes six tests and the inverted artifact fails all six.
KMP is a workload holdout within the same interpreter and specializer lineage.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/cross_cogen/build.py
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/cross_cogen/stage5.py
```

[Stage 5 fragment](../../../runs/inkling-v17-stage5-projection-diversity/fragment.json) · [Native and renderer receipt](../../../runs/inkling-v17-stage5-projection-diversity/receipt.json)

## Held list-return guest

The held run adds the unmodified upstream `programs/append.scm`. It reuses six authentic pairs of list arguments from the upstream KMP tests and computes the expected concatenations with Racket's native `append`. The original Scheme interpreter and the F1, F2 and F3 targets match all six flat semantic list returns. All three residuals are byte-identical. The compiler and compiler-generator digests match the earlier three-guest run. [Native receipt](held-append-observed.json)

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/cross_cogen/build.py --held-append --out runs/futamura-similix-held-append
```
