# Cross-project Futamura projections

The independently pinned cogen project provides a complete first-order Scheme interpreter and upstream tests for prime detection, exponentiation and Knuth–Morris–Pratt search. Similix supplies the self-applicable specializer. An ADT declaration file binds primitive names absent from the default Similix library. The interpreter implementation and all guest definitions remain byte-for-byte upstream code. [Interpreter and fixtures](https://github.com/darius/cogen/tree/8aef5822bb49b22b840a8f7ac0f9b27d7112e1cf) · [Similix](https://github.com/shih-liang/Similix/tree/44ac2d70fbb1367bb6029d1267a7adc282b5415a)

F1 specializes the interpreter to each guest. F2 specializes the specializer to the interpreter and runs that compiler on each guest. F3 applies the specializer to its own annotated definition to produce a compiler generator, then applies this generator to the newly acquired interpreter and uses the resulting compiler on each guest. Separate sandbox invocations run each stage. The generated compiler receives the guest source and its entry name. A residual receives the dynamic arguments, with the original guest, interpreter, specializer and compiler absent from its sandbox.

All three routes reproduced the 17 upstream observations, including repeated-prefix matching failures. Two independent builds produced identical compiler and residual hashes. Both generated compilers had the same bytes and all three residuals matched per program. The 51 native residual executions establish behavior on 17 distinct inputs. The report includes warmed, in-process timings using the median of five batch durations per workload (100 repetitions of its full case set per timed batch). Results are in milliseconds per original case on this host. [Machine receipt](observed.json) · [Residual-to-shared-IR transformation and downstream neural Apply](../cross_ir/README.md)

Run from the root with Git, Bubblewrap, a Racket distribution with R5RS and JSON support, and the project's Python environment. The builder fetches the pinned revisions on first use, preserves both licenses and reuses a completed stage after validating its dependencies and outputs. A different output directory performs a fresh build.

```bash
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/cross_cogen/build.py
```
