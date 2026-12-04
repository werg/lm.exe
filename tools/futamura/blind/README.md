# Futamura projections on separate Larceny guest programs

Similix specialized the pinned cogen Scheme interpreter to four kernels from Larceny's R7RS benchmark suite. The extractor retains the corresponding upstream procedure definitions and runs their original Scheme syntax directly in Racket for an independent oracle. The first-order interpreter receives the same definitions with `cond` and the Boolean `and` and `or` in these kernels lowered to `if`. Benchmark drivers, timing loops and unrelated definitions are outside this comparison. [Larceny source](https://github.com/larcenists/larceny/tree/b3dd3b78cc2d55dc4a4b7087044b5538f4d57ab7/test/Benchmarking/R7RS) · [License notice](evidence/Larceny-COPYRIGHT)

| Kernel | Racket agrees with cogen interpretation | F1, F2 and F3 agree with Racket |
| --- | ---: | ---: |
| Ackermann | 15/15 | 45/45 |
| Fibonacci | 15/15 | 45/45 |
| Integer Takeuchi | 15/15 | 45/45 |
| List Takeuchi | 15/15 | 45/45 |

Inside separate Bubblewrap worlds, Similix produces the F1 targets and specializes its own specializer to generate the F2 compiler and the F3 compiler generator. Binding-time analysis serializes the interpreter separately. The F3 generator only receives the annotated representation and its runtime support. After each compiler is frozen, it receives the applicable guest definitions, entry name and `***` dynamic marker. The target runs in a fresh Racket process with positional arguments on stdin and without the source guest, interpreter, compiler, generator or Similix runtime. Those arguments are generated after the targets are frozen. Complete proper-list results are compared, including element values and order. The pinned references are pure kernels. The 60 cases exercise integer and list computation and measure no external effect fidelity. [Native receipt](evidence/reference.json) · [Similix](https://github.com/shih-liang/Similix/tree/44ac2d70fbb1367bb6029d1267a7adc282b5415a) · [cogen interpreter](https://github.com/darius/cogen/blob/8aef5822bb49b22b840a8f7ac0f9b27d7112e1cf/terp.scm)

## Artifact substitution

A submission can replace exactly one generator, compiler, target, or Scheme interpreter. Imported generator and compiler controls were byte-different from the reference and passed all 60 fresh native cases each. The equivalent target passed 15/15. Each of three deliberately wrong but executable G, C and T files completed its stage and was rejected on the final List Takeuchi observations. The tests grade behavior and do not require candidates to reproduce the reference bytes. The deterministic pipeline demonstrates self-application by production lineage. A behavioral pass on a submitted file alone cannot establish that the submission was constructed through self-application. [Substitution receipt](evidence/substitution.json)

The interpreter substitution ran the authentic upstream cogen source supplied as a standalone file through fresh G → C → T and passed 15/15 List Takeuchi cases. Lowering its verified T to shared `lm.pseudo/1` and restoring it through the production Apply worker reproduced 12 of those 15 cases using a 65,536-call cap. The other three returned a worker error. This receipt is for deterministic shared IR execution. The gated interpreter encoder inference returned a single 3,784-token response containing prose and multiple incompatible Scheme drafts. The unedited artifact failed before compiler production in Similix's reader. No model-emitted interpreter completed the projection chain in this pilot. [Imported interpreter receipt](evidence/interpreter-substitution.json) · [Shared IR receipt](evidence/shared-ir.json) · [Encoder receipt](evidence/encoder.json)

## Bounded memoization in the shared IR

The optional lowerer caches pure local recursive procedure calls within each defining activation. Each call still consumes fuel. Tables hold at most 4,096 completed results each. The admitted Scheme subset uses value semantics on exact bounded integers, booleans, symbols and immutable proper lists. With the same imported upstream interpreter and 65,536-call budget, memoizing its List Takeuchi residual changes the shared-IR result from 12/15 to 15/15. On the full four-guest panel, 4,096 calls reproduce 180/180 native observations across three routes. At 640 calls the count falls to 174/180. A fresh comparison against the previous lowerer on the current toolchain reproduced byte-identical IR for the nine factor, power and KMP residuals and passed all 51 comparisons. These runs measure call-budget feasibility. [Per-route hashes and counts](evidence/memoized-shared-ir.json)

## Replay and export

Pass `--memoize --max-calls 4096` to `apply_ir.py` with the full verified reference directory to reproduce the memoized panel.

Use Git, Racket with R5RS and JSON support, Bubblewrap, and the project's Python environment. Shared IR replay also requires Node.js and the installed JavaScript dependencies.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/blind/verify.py \
  --out runs/futamura-blind-reference
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/blind/controls.py \
  runs/futamura-blind-reference runs/futamura-blind-controls
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/blind/verify.py \
  --interpreter runs/transform-sources/cogen/terp.scm --guest takl \
  --out runs/futamura-blind-imported
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/blind/apply_ir.py \
  runs/futamura-blind-imported runs/futamura-blind-imported-ir --max-calls 65536
```

Use `--generator FILE`, `--compiler FILE`, or `--target FILE --guest NAME` to grade an independent artifact. A bounded encoder pilot can run `encode.py --gate GATE --out DIRECTORY`. The interpreter must export `(run definitions entry arguments)` with static definitions and entry. The generator must export `generated-cogen` with the Similix pattern and compiler entry signature. The compiler must export `generated-compiler` with the static guest pattern and residual entry signature. Targets export unary `compiled-entry`. Raw dynamic inputs and native answers stay in the local run directory. Only the prompt, exact F1 completion and provenance enter the four train-only artifacts. The Stage17 renderer validated all four rows with a maximum length of 812 tokens. [Training shard](evidence/train.jsonl) · [Renderer receipt](evidence/renderer.json)
