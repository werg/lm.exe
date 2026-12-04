# Operational observation tasks from the Similix MP interpreter

This task asks for the next observed event of the pinned MP interpreter on the actual upstream `power.MP` program. The prompt includes the original guest, exact interpreter clauses, a fresh dynamic input and the preceding observations. The answer preserves the event kind, typed Scheme value and complete ordered store. Assignments record the destination index and value. Tests record the tested value and its truth decision, including the final false decision in a loop. A two-list input with empty `x` and nonempty `y` is rejected by the upstream program when it attempts `cdr` on the empty list. [Pinned Similix interpreter](https://github.com/shih-liang/Similix/blob/44ac2d70fbb1367bb6029d1267a7adc282b5415a/examples/MP-int.sim)

The verifier inserts observation hooks at three exact MP primitive definitions. A fresh Racket process executes the actual interpreter and writes intermediate records as they occur. Separate processes restore and execute the three saved projection targets with the same hooks, and reproduce all 310 records across ten new dynamic inputs. The uninstrumented interpreter and targets agree on each final return and store. A small independent evaluator of the pinned MP command and expression clauses also reproduces every intermediate observation. The negative control corrupts an earlier store but preserves the final outcome, and the trace comparison detects the corruption.

The exported train split has 24 conversations over six dynamic inputs. The dev split has 16 answer-free prompts over four distinct dynamic inputs to the same guest. Each case contributes observations from writes, guards or completion. This evaluates operational reasoning within one upstream imperative guest and its Scheme interpreter. Local gold and raw traces are private, and the verifier regenerates them before grading.

```bash
.venv-tinker/bin/python tools/operational_semantics/scheme/build.py
.venv-tinker/bin/python tools/operational_semantics/scheme/build.py --grade candidate.json
.venv-tinker/bin/python tools/operational_semantics/scheme/sample.py
```

The commands require Racket with `r5rs-lib` and the verified Similix projection bundle. The sample command uses the recorded Tier3C control checkpoint and sends one answer-free dev prompt.

[Train JSONL](../runs/operational-scheme-mp/train.jsonl), [dev JSONL](../runs/operational-scheme-mp/dev.jsonl), [verification receipt](../runs/operational-scheme-mp/verification.json), [upstream license](../runs/operational-scheme-mp/SIMILIX-COPYING)

The live control returned valid JSON in 173 completion tokens. It identified the correct event kind and store location but predicted an incorrect assigned value and resulting store. [Tier3C control receipt](../runs/operational-scheme-mp/tier3c/sample.json)
