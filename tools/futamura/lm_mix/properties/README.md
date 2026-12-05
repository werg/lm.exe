# Property-path projections

The archived `lm.mix` compiler generator produces compilers for two new JavaScript interpreter implementations. The runner lifts the `property-expr` safe getter and the `dlv` getter with its default result left undefined. Both first-order lifts receive normalized path segments. Each lift retains the original traversal and missing-value behavior over the observed JSON inputs. The native oracle loads the exact upstream implementation and reads unmodified package manifests from disk in a separate Bubblewrap process.

Four fixed selectors cover nested object reads, quoted names, array indexing and missing paths. F1, F2 and F3 each match all 32 interpreter/selector/manifest observations, for 96 isolated target executions. F2 and F3 emit identical compiler bytes for each interpreter. All three routes emit identical residual bytes for each selector and interpreter pair. The two held selectors are absent from the supervised rows. The `dlv` implementation is wholly held from the property-path training sources. Yup and Acorn manifests serve as concealed dynamic inputs, alongside publicly visible `property-expr` and Semver manifests. When a compiler is supplied at the generator stage, it rejects the unexpected binding in both lineages. The wrong target for `scripts.build` runs on both concealed manifests and fails on one in each lineage.

The course provides two F1 training rows, two corresponding Stage17 teacher trajectories and six development rows. The exact targets passed repository Apply verification on the public and concealed inputs. The largest rendered teacher has 3,966 context tokens. The F2 and F3 artifacts are native qualification evidence. The two getters cover the safe no-custom-default case over JSON package manifests. The other getter and setter modes and JavaScript prototype behavior are outside this panel.

```sh
node tools/futamura/lm_mix/properties/replay.mjs
.venv-tinker/bin/python tools/futamura/lm_mix/properties/course.py
```

[Course receipt](observed.json) · [Pinned property-expr implementation](https://github.com/jquense/expr/blob/de7d4aa0bcb98209780e5b6a750820e7352604c6/index.js) · [Pinned dlv implementation](https://github.com/developit/dlv/blob/3212139c05647ffe3f1b095acd46afa2f5f635dd/index.js)

## Compiler and generator construction

Three full-answer tasks teach F2 compiler generation, F2 compiler application and F3 generator application. The two compiler answers take 21,519 action tokens in the 65,536-token Stage17 renderer. Eleven bounded F2 construction windows supply the same compiler within the specialist response cap. The largest window uses 2,648 action tokens and 9,350 context tokens. The assembler rejects missing windows and executes the assembled compiler on both concealed selectors and their concealed documents. Its four native results match. The whole `dlv` interpreter stays in the development split. The regenerated F3 artifact matches the archived generator byte for byte and grades on four held observations through fresh compiler and target workers. [Dependent-stage and renderer receipt](dependent-observed.json)

```sh
.venv-tinker/bin/python tools/futamura/lm_mix/properties/dependent.py
.venv-tinker/bin/python tools/futamura/lm_mix/properties/dependent.py --assemble responses.json compiler.json
```

The assembler expects arrays of values in window order. Its output is a complete executable module in the same compact notation accepted by the dependent grader.
