# Large CommonJS training closures

This collection uses the complete published package entry points of date-fns
2.29.3 and Remeda 1.27.0. The source closures come from SHA-512-pinned npm
releases. The authored tests come from exact Git revisions and separately
pinned archives. Both projects are outside the reserved whole-package and
shared-vocabulary development lineages.

The static collector follows literal imports from the published entry, lowers
every reachable module, and rejects incomplete closures. Fresh sandboxed
native and shared IR imports must initialize the same complete module list
and expose the same public keys. Tests are read as TypeScript syntax. The
collector evaluates only literal authored inputs and supported assertion
forms, including date constructors in UTC. It skips harness setup, callbacks,
currying, and unrecognized expectations. Date fixtures carry epoch
milliseconds with a distinct Date type tag, including invalid dates. Exact observation preserves nested Dates in arrays and
objects, along with ordinary scalar values.

An admitted invocation must match its authored expectation in two independent
native runs and two independent shared-IR runs, with unchanged observed
filesystem effects. The public and concealed cases use disjoint upstream test
files. The published target is checked again after restore, and removing one
initialized dependency must prevent the full entry from loading.

Run the complete collection from the repository root:

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/universal_ir/large_train/qualify.py
```

The train-only task export and report are under `runs/large-ir-train/release-typed`.
Each deterministic capsule contains the exact source closure and source license,
the certified target tree, the task packet and the authored test sources for
the verified corpus. The artifact and capsule restores reproduce the same
descriptor. The Stage17 qualification also submits each exact reference
through its normal final repository edit path. No model is sampled.
