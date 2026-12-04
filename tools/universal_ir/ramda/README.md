# Ramda 0.28.0 whole-package shared IR reference

The complete published CommonJS `src` directory compiles to 344 shared-IR modules. Loading the package entry initializes 342 modules and exposes 261 names. The archive retains the two dormant internals, `_functionsWith.js` and `_pipeP.js`, as well. Loading and transfer claims cover the complete published directory. Behavioral observations exercise 101 distinct exported methods.

The collector parses the exact upstream Git tests associated with the npm publication. It selects direct `eq(R.method(...), expected)` assertions with NUL-free portable literal argument and expected-result trees. That includes exact tagged inputs and results for `undefined`, `NaN`, infinity, and signed zero. Constructors, computed expressions, closures, test-local references, literal regular expressions, and cases asserting reference identity are outside this panel. The 518 assertions represent 515 distinct calls. All 518 cases agree with the authored expectations, native Node, the shared-IR package loaded directly by entry, and the same package reconstructed from paged IR. The observable checks the entire JSON return and final empty working filesystem.

The paged caller reads production `pseudo_workspace.read` text views for every module. It produces 361 views in 14 windows capped at 24 KiB of serialized view data each. At 172 complete modules it restores a content-addressed workspace checkpoint into a fresh directory, checks the next module and existing tree, and continues. The paged and direct semantic module maps match exactly before the standard package runner evaluates the full native panel. Removing `src/add.js` from the paged closure fails package loading. These measurements cover deterministic paged Apply, including cursor continuation and recoverable workspace state.

The shared VM supplies the host's actual `Date`, `Set`, `Symbol`, and `isNaN` globals for normal JavaScript semantics. The full entry initializes Ramda's check of `Date.prototype.toISOString`. The admitted assertions do not read wall time. The initial comparison exposed two `R.repeat` failures from the missing standard `isNaN` binding. The final replay matches both cases. [Initial discrepancies](evidence/initial-discrepancies.jsonl) · [Final machine receipt](evidence/observed.json)

The portable archive contains the content-addressed runnable target, the full JavaScript source and shared-IR maps, the native assertion bank, and one complete development-only row. Every bank row includes a fixture, its flat native observation, exact provenance and module initialization counts. The assertion literal and expected result are outside the dynamic fixture. This reference is reserved for evaluation. The runs measure deterministic package execution and use no model calls.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/universal_ir/ramda/restore.py runs/ramda-restored
PYTHONPATH=training .venv-tinker/bin/python tools/universal_ir/ramda/qualify.py
```

The first command requires no source download and invokes every native fixture batch on the restored artifact. The second rebuilds and independently qualifies the package with Node, Git, and Bubblewrap from the pinned npm archive and exact Git test checkout.

[Portable reference and held development row](evidence/ramda-0.28.0.tar.xz) · [Pinned upstream tests](https://github.com/ramda/ramda/tree/c207cf1be650e8373bef85a77198ba23647c9165/test)
