# Independent native Flowchart Futamura projections

The BSD-3-Clause Flowchart specializer is itself a Flowchart program.
The unmodified upstream command produces the compiler generator through
self-application. Separate workers load that generated program with the
Turing interpreter definition and its binding-time division, load the
resulting compiler with the upstream `replaceFirstOne` machine, and load
the emitted target with the dynamic tape. Each worker receives only
the artifact, its arguments, and the original Flowchart evaluation
runtime. A `Read` instance on the upstream AST enables exact loading
of native `Show` records. [Pinned upstream project](https://github.com/enotvtapke/partial-evaluator/tree/6eace521a7f6542c6718225547857a485bb42e8d) · [Upstream projection checks](https://github.com/enotvtapke/partial-evaluator/blob/6eace521a7f6542c6718225547857a485bb42e8d/test/Flowchart/MixSpec.hs)

F3 emits the exact same compiler as F2. Both emitted compilers produce
the F1 target, which matches the upstream golden artifact. The three
routes match the authored tape plus four additional tapes against the
original interpreter and an independent tape calculation. The valid F2
compiler produces an unresolved-expression error when supplied as the
F3 artifact. An unrelated upstream search residual runs on the authored
input and produces a scalar instead of the required output tape.

Training contains the complete F1 and F2 artifacts, three contiguous F3
construction windows, and one Apply row with the authored tape. The F3
windows reconstruct all 42,192 emitted bytes and the assembled artifact
reproduces the verified compiler. The F3 answer windows have at most
6,950 action tokens in the tested renderer. The four additional tape
inputs occur only in the native receipt.

Replay on Linux with Bubblewrap and GHC, using compatible `hashable` and
`unordered-containers` packages. The defaults point to the Nix toolchain
used for this receipt. Supply `--ghc` and one `--package-closure` per
dependency to select a different compatible Nix toolchain.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/flowchart_f3/export.py
```

[Registry fragment](../../../runs/inkling-v17-stage5-flowchart-f3/registry.json) · [Native and renderer receipt](../../../runs/inkling-v17-stage5-flowchart-f3/receipt.json)
