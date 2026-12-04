# Graduated native Apply exercises

The package lane uses three public scenarios from the existing shared
vocabulary course. Each has the same frozen shared-IR artifact and input as
its full Apply example. The additional six prompts ask for ordered call
outcomes or sparse filesystem changes and the root mode. On the common
`finalEOL: false` input, the two pinned node-jsonfile releases agree on the
call result. Their file contents differ by the final newline, and either
release's filesystem answer fails on the other release.

The specialization lane uses two real Autoconf 2.72 M4sh programs and their
frozen shell residuals. On each seeded world it asks for exit status and
streams, sparse filesystem changes, and the complete observation in separate
prompts. The exporter replays both residuals in the normal isolated shell
worker. On the separately held `AS_EXECUTABLE_P` fixture, its reference
residual passes both worlds. Substituting the real directory-cleanup residual
preserves the exit status and stderr but changes stdout and the final tree in
both worlds. The Stage 5 wrong-mode control also preserves the full streams
and status while changing the executable bit in both worlds.
[Native M4sh artifacts and control](../futamura/m4_frozen/README.md)

Both lanes use the normal Stage 17 verifier. The sparse exercises apply the
proposed changes to the given initial tree, then compare the reconstructed
tree with the complete captured final tree. Mode strings carry native
permission bits and any file body uses its actual text. Redundant entries
are rejected. The added rows are supervised tasks on existing observations.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/operator_portfolio/graduated.py
```

## Held model handoffs

The ordinary path-root handoff verifier replayed the captured model-produced
package and the supplied altered artifact on one project-held source case.
The captured package lowers to shared IR that matches the native case, and
the wrong artifact matches its changed native oracle. Both captured
downstream replies truncate. They do not establish learned Apply fidelity.
The four replies from an earlier prompt revision are incompatible with the
current prompt hashes. [Matching replay receipt](graduated-held-pseudo.json)

The Pointer projection panel starts from a separate captured model-produced
interpreter. The ordinary held checker reconstructs the executable chain and
runs candidate replacements in the interpreter, generator, compiler, or
target slot. The final target runs on full held OpenAPI documents. Exact
schema values and the subsequent native consumer's complete validation
observations are graded separately. [Held projection substitution results](../futamura/lm_mix/held/README.md)
