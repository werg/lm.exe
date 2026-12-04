# Reward for executing generated pseudocode

A base-model teacher supplied the JSON formatting function in the real two-module node-jsonfile package. Its answer reproduced the original function body after trimming boundary whitespace. This artifact contributes executor evidence and zero novel producer implementations. The other functions are upstream. The collector lowered the resulting package to shared IR, froze its digest, and passed the complete IR and an input world to a separately frozen Stage17 executor. The executor received neither the JavaScript source nor the native answer. An external filesystem observer separately ran the source and the shared IR on fresh worlds.

| Unseen training query | Generated IR on reference VM | Neural call outcomes | Neural final filesystem | End-to-end reward |
| --- | --- | --- | --- | ---: |
| Callback and promise reads after writing JSON | Agreed with native | Incorrect read returns | Correct bytes and modes | 0 |
| Append and overwrite the same file | Agreed with native | Invalid JSON observation | Unscorable | 0 |
| Same callback query with an intentionally incorrect formatting artifact | Differed from native | Incorrect | Incorrect | 0 |

The exact correctness reward is 1 only when the executable artifact and the downstream model both agree with native behavior. Per-channel metrics locate failures. The grader preserves call order and JSON types. Final filesystem entries are indexed by unique path, so their serialization order may vary. File bytes, modes, symlink targets and root mode are observable. The pilot measures final state and ordered call results. It has no syscall trace, socket peer, or database observer. Two queries on one package measure the pipeline, not population accuracy. [Native and model receipt](observed.json) · [Generated component and upstream provenance](teacher.json)

One public example with an independently verified target is eligible for executor training. Neither blind diagnostic query is present in that export. The pilot used inference only. To reproduce the two sampled arms, run the following in a restored workspace with the original Stage17 sampler and Tinker credentials. The release step can independently grade cached samples offline.

```bash
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/downstream_rl/paired.py --out runs/diverse-teacher-pilot/observable-apply
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/downstream_rl/release.py --pilot runs/diverse-teacher-pilot/observable-apply
```
