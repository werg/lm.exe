# Matched neural Apply on held-out Lua Flux progress

The gated Tier3C checkpoint received the same 14 held-out progress values for each of the quadratic and elastic Flux curves. Eight calls compare four representations. The generic shared IR receives the affine retiming as an input rule. The edited IR embeds the retiming. The Lua interpreter-conditioned arm receives the original executable Flux module and its easing factory. The concise no-IR arm receives the numeric behavior in prose. Each call returns the same ordered JSON array contract.

The verifier reran the original Lua library on the edited progress interval and checked the archived shared IR against that rerun before sampling. The comparison uses the same absolute and relative tolerances of `2e-13` as the deterministic Flux lineage. Prompt counts include the complete representation supplied to the model. All eight replies finished with valid arrays and no sampled request retries.

| Representation | Native values matched | Prompt tokens | Completion tokens | Quadratic mean absolute error | Elastic mean absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Generic shared IR | 0/28 | 3,070 | 249 | 0.305 | 0.485 |
| Edited shared IR | 0/28 | 3,908 | 154 | 0.151 | 0.485 |
| Lua interpreter-conditioned | 0/28 | 4,440 | 214 | 0.481 | 0.413 |
| Concise no-IR | 0/28 | 465 | 266 | 0.055 | 0.485 |

These measurements use visible-channel zero-temperature sampling at the same checkpoint and completion cap. The deterministic Lua, restored IR and compiled C executions agree on the same inputs. The language model's misses were numerical.

```bash
.venv-tinker/bin/python tools/universal_ir/flux-neural-apply.py
```

[Protocol](../runs/flux-neural-apply/protocol.json), [neural results](../runs/flux-neural-apply/report.json), [deterministic lineage](grand-flux-composition.md)
