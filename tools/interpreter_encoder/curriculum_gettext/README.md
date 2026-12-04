# Progressive gettext interpreter reconstruction and neural Apply

The reconstruction data withdraws parts of the verified gettext
`lm.pseudo/1` interpreter in order. The first rung hides conditional
evaluation. The next also hides binary evaluation. The parser rung also
hides operands and precedence handling, while the lexer and output loop
remain visible. The final rung asks for the entire module. Masked answers
supply function expressions. The harness parses each fragment and inserts it
at its named slot in the immutable scaffold.

The native labels originate from five public Django catalogs and five blind
Git catalogs. The evaluator checks that their repositories, source digests
and observed plural-rule fingerprints do not overlap. Every exact reference
passes public and blind native observations. Each altered interpreter fails
at least one blind observation. Supervised targets use only the verified
reference and public program evidence.

From the repository root:

```bash
.venv-tinker/bin/python tools/interpreter_encoder/curriculum_gettext/run.py
.venv-tinker/bin/python tools/interpreter_encoder/curriculum_gettext/run.py --sample
.venv-tinker/bin/python tools/interpreter_encoder/curriculum_gettext/instructions.py
```

Sampling requires the configured Tinker credential. The first command builds
the verified training targets without sampling. The second runs the four
encoder prompts under a common 6,144-token prompt-plus-generation cap.
Their final instruction comes after the public examples. In the preliminary
prompt order, the model sometimes repeated the public example format
instead of emitting an answer. Samples and protocols are retained for
replay.

The third command selects the least assisted sampled artifact with full
public verification, compiles it into the existing positional
`lm.pseudo/1` notation and freezes it before loading blind query programs.
The downstream model gets the exact shared IR, its opcode reference,
and the query expression and counts. It returns indices without running
tools. The direct control gets the same specification and query without
IR. Both downstream arms use an 8,192-token prompt-plus-generation cap.
Executable IR verification is recorded separately from neural Apply.

## Tier3C results

| Encoder rung | Public programs | Blind programs | Blind native counts | Generated tokens |
| --- | ---: | ---: | ---: | ---: |
| Conditional only | 5/5 | 5/5 | 95/95 | 89 |
| Conditional and binary semantics | 5/5 | 5/5 | 95/95 | 575 |
| Parser and semantics | 0/5 | 0/5 | 0/95 | 785 |
| Full encoder | 0/5 | 0/5 | 0/95 | 5,075 |

The public verifier selected the semantics rung. Its frozen 9,013-byte
positional IR passed machine execution on 5/5 blind catalogs and 95/95
native counts. The downstream model using that IR passed 4/5 catalogs and
76/95 counts. Its Bulgarian query used the remaining generation budget
without exposing an answer. The matched no-IR model passed 5/5 catalogs
and 95/95 counts. The IR arm used 31,203 prompt and 4,924 generated tokens,
and the direct arm used 1,718 prompt and 2,948 generated tokens.

Machine execution and staged encoder evidence are in
`runs/interpreter-encoder-progressive-v2/report.json`. Neural Apply
evidence and the frozen positional artifact are in
`runs/interpreter-encoder-neural-ir/`.
