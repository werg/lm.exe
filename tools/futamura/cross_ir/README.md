# Scheme residuals as shared executable instructions

This path lowers the verified Similix F1, F2, and F3 residuals for the independent darius/cogen factor, power, and KMP workloads. Racket reads datums without evaluating the residual. It disables reader extensions, graph notation, and compiled input. The lowerer recognizes the exact generated `(loadt "extra.adt")` preamble and never executes it.

The admitted language has proper lists, exact integers within the JavaScript safe-integer range, Booleans, and quoted symbol atoms over the restricted ABI alphabet. It supports lexical fixed-arity procedures, conditionals, `let` and `let*`, short-circuit logic, sequencing, and enumerated list and exact-integer operations. An explicit arity check packs positional arguments for the unary residual entry. JSON strings at this boundary denote Scheme symbols. The compiled interpreter checks the list structure, types, integer intermediate results, and call budget. All other syntax, foreign calls, unspecified nonempty pair identity, and inexact or overflowing operations are outside the admitted subset.

The lowerer constructs shared `lm.pseudo/1` nodes directly and statically retains only used runtime primitives. It verifies an exact compact-text round trip and runs every residual through the existing fresh-worker Apply boundary. Byte hashes bind each residual to the native execution receipt. Identical artifacts across projections remain identified as identical.

## Replay

The input directory is the output of the native cross-project Futamura pipeline. Each workload directory contains the three residual files and native `cases.json`. The top-level native receipt binds the residual DAG, original guest files, and case counts.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/cross_ir/lower.py
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/cross_ir/supervision.py freeze
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/cross_ir/supervision.py sample
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/cross_ir/supervision.py grade
```

Set `--racket` on the lowerer if the executable is outside the standard location. The supervised export contains two deterministic residual encoding references and eleven neural Apply examples for factor and power. Identical F1/F2/F3 texts produce one supervised artifact per workload. KMP is held out of supervision. These workloads share a residual interpreter family, so this split tests a held-out workload within that family. The downstream sampler compares compact shared-IR instructions against direct execution on the same six archived KMP cases. Only the local scorer loads their expected outcomes.

## Observed results

The shared machine reproduced all 51 comparisons. Each projection matched six KMP, six power, and five factor inputs. There are 17 distinct workload inputs across the three projection routes, which yield byte-identical residuals per workload. The reader and lowerer rejected reader extensions, unknown operators, dotted pairs, and unsafe numeric literals in separate rejection controls.

In neural Apply, direct execution got 2/6 exact with three parseable responses. The compact instruction arm got 3/6 exact with six parseable responses. On the three jointly parseable rows, direct got two correct and shared IR got one. The compact instruction arm consumed 38,424 prompt tokens and 18 generated tokens across the six queries. Direct consumed 852 prompt tokens and 942 generated tokens. These results use the archived native KMP tests and the same gated checkpoint in both arms. [Execution receipt](observed.json).
