# Sampled Hogan scanner and parser audit

The base teacher's sampled `modules/hogan.py` imports in isolation. Its standalone scanner and combined scanner/parser both fail exact comparison with the pinned Hogan compiler. The original task reached its 8,000-token budget without submitting the whole application.

The audit ran the unchanged Python file and pinned JavaScript in separate network-isolated sandboxes. It compared each `scan(text)` return value and each `parse(scan(text), text, {})` return value as JSON, including token offsets, nested nodes and flags. Parsing used a fresh token list because Hogan mutates it. The audit used all 169 templates in the established pinned workload and all 18 associated partial occurrences.

| Workload | Templates or partials | Exact tokens | Exact AST | Both |
|---|---:|---:|---:|---:|
| Mustache specification templates | 130 | 16 | 12 | 12 |
| Held Mustache.js templates | 39 | 6 | 2 | 2 |
| Mustache specification partials | 14 | 10 | 7 | 7 |
| Held Mustache.js partials | 4 | 3 | 1 | 1 |

Native Hogan returned tokens and an AST for every input. The Python scanner raised on 74 inputs and the parser call raised on 165. The sampled scanner assigns numeric tag codes where Hogan emits characters, and the sampled parser treats some text and newline tokens as section openers. The independent wrong-module control called pinned Mustache.js `parse` successfully on all 187 inputs and matched both Hogan returns for one empty partial. The sampled module is excluded from training.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/mustache/sampled_component.py
```

The audit uses the original campaign session and the pinned repository objects from the Mustache workload. The aggregate receipt records the input digests and sample provenance. Per-fixture disagreements stay in `runs/mustache-course/sampled-component/differences.private.json`.
