# Lua Flux easing through editable shared IR and standalone C

This verifier runs the original Lua Flux animation library, lowers its easing factory to `lm.pseudo/1`, changes the playback interval in the restored IR, and emits a standalone C target. The two lineages use Flux's quadratic and oscillatory elastic in-out curves. The pinned source and its MIT notice are vendored together. [Upstream source](https://github.com/rxi/flux/blob/bb330231b87eabf84fbd68322f13a6320db30a41/flux.lua), [MIT notice](../tools/universal_ir/fixtures/flux/LICENSE)

| Stage | Consumes | Produces |
| --- | --- | --- |
| Lua frontend | The pinned easing formula and in-out function template selected from the full module | Unary shared IR for the original curve |
| Transform | The original IR restored from disk and playback bounds 0.2 and 0.76 | Unary shared IR with each progress read replaced by the corresponding affine expression |
| Emit | Edited IR restored from disk | C17 source |
| Compile and execute | Emitted source, then the statically linked ELF in a fresh sandbox | One decimal result per progress value |

Each original IR matched its native Lua curve on 17 progress values. Each restored edited IR and standalone C backend matched an independent native call to the original Lua library on the retimed progress, also on 17 values. The maximum absolute error on the original IR was approximately `1.1e-19`; edited IR and C matched the retimed Lua oracle exactly at the recorded points. The edit changed both curves at all 17 points.

The real sibling cubic curve agrees with the quadratic curve at every public knot and disagrees at all 14 hidden progress values. A changed interval in restored IR disagreed at 16 of 17 values. Negating the compiled backend's result disagreed at all 17. The emitter explicitly rejected an unknown IR operation. The receipt includes progress values, raw native observations, stage hashes and mutation differences.

This frontend is scoped to the arithmetic, branch and math-call subset in the Lua easing factory. The Lua oracle loads the complete vendored library in isolation. The standalone runtime has the C executable and a scratch filesystem.

```bash
.venv-tinker/bin/python tools/universal_ir/flux-compose.py
```

[Verification receipt](../runs/grand-flux-composition/report.json), [edited quadratic IR](../runs/grand-flux-composition/quadinout-retimed.pseudo.json), [emitted quadratic C](../runs/grand-flux-composition/quadinout-retimed.c)
