# Dotenv parser and preload cohort

This cohort uses the pinned four-module dotenv 8.6.0 CommonJS graph, including both preload option modules. The ten continuations exercise Buffer parsing, mixed newlines and quoting, environment preservation, CLI precedence, fallback paths, repeated configuration, debug text, and a typed missing-file result. Native CommonJS runs in an isolated worker, and the same inputs run through generic and specialized `lm.pseudo/1`. Comparisons include return values, the observed process environment and its changes, debug output, and the full final filesystem.

The four public continuations use original dotenv test data. The six held-out continuations use distinct Vite and dotenv-expand fixtures and identifiers. Vite and dotenv-expand supply fixture data only. The dotenv 8.6.0 parser keeps variable references literal. This profile covers synchronous CommonJS, isolated filesystem reads, UTF-8 Buffers, and the process fields used by these modules. It does not cover shell expansion or asynchronous module execution.

All ten continuations passed both interpreter profiles. The verifier rejected an implementation that overwrote a pre-existing empty environment variable and one that removed CLI options. The conversational export has four source-to-IR rows and one public Apply row. Its one held-out Apply message has six cases and omits the answers. The Stage17 renderer accepted all five training rows within a 24,576-token context cap. Its largest training row was 13,199 tokens and the held-out prompt was 11,719. The original pilot's train, dev, and verification files reproduced byte-for-byte.

The existing universal IR package route built and restored the four-module repository from its content-addressed artifacts. Its independent native check passed the public preload case and all nine remaining continuations before emitting the public transformation replay. The audit lists the exact cases and artifact identity. Fixture sources are pinned and original license notices are preserved in the vendored fixture tree and package artifact.

```sh
node tools/lm_pseudo/dotenv/corpus.mjs export runs/lm-pseudo-parsers
node tools/lm_pseudo/dotenv/corpus.mjs grade candidate.json
python tools/universal_ir/dotenv_route.py
```

[Dotenv](https://github.com/motdotla/dotenv/tree/f7f7df4ff2de97f39d22de8170e33666bdb69338) · [Dotenv-expand fixtures](https://github.com/motdotla/dotenv-expand/tree/ddb73d02322fe8522b4e05b73e1c1ad24ea7c14a) · [Vite fixtures](https://github.com/vitejs/vite/tree/cf50e548d4ae7f6ed9ade507d70acbd39b4e0b93)
