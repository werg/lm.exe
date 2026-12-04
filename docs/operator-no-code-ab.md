# Frozen no-code and explicit lm.pseudo assessment

The assessment uses four held-out specifications from Waves 50 and 51.
JSPLIB `ft06` and the Jooken two-dimensional knapsack use the original Wave 50
feasibility checks and objective functions. The Wave 51 cases are a Makridakis
shampoo sales window and the IHDR header of Vega's `ffox.png`. Python's
CSV and statistics library and the existing native binary parser independently
recompute the Wave 51 answers before sampling.

```bash
.venv-tinker/bin/python tools/eval-operator-no-code.py --output runs/operator-no-code-ab
```

With `TINKER_API_KEY` configured, the command samples both arms from the same
passed Tier3C checkpoint at the same effort and temperature. The direct arm
receives the original system and user messages byte for byte. The explicit
arm receives the original user specification and a system message requesting
an `lm.pseudo/1` module. It receives JSON arguments extracted from the same
public specification. The sampler cap plus the rendered prompt length equals
8,192 tokens in either arm. Compilation and execution run in the shared
sandbox and have their own bounded wall time, recorded separately from
sampling.

Before sampling, the original Wave 50 graders must accept the reference
solutions and reject known infeasible mutations. The Wave 51 graders must
accept independently recomputed native outputs and reject semantically
different values. A real gettext catalog expression confirms the shared
runtime's argument binding against native outputs. The original task input
also fails each answer check when submitted unchanged.

The output includes prompt and frozen-file digests, controls, private sample
texts, stop reasons, generated and total token counts, per-pair results,
Wave 50 feasibility and objective metrics, and the spot-check totals.
Append `--check` to run the preflight without sampling. Runs reuse cached
responses for matching protocols. Scores apply to these four frozen input
instances. Outputs stay in the evaluation-only run directory.

## Tier3C results

| Held-out case | Direct result | Explicit shared-IR result | Total tokens, direct / IR |
| --- | --- | --- | ---: |
| JSPLIB `ft06` | Reached token cap without valid JSON | Feasible makespan 74, with reference 55 and serial baseline 152 | 8,192 / 7,869 |
| Jooken knapsack | Matched reference profit of 5,400,786 | Execution reached the sandbox time limit | 2,453 / 3,697 |
| Shampoo rolling window | Passed | Passed | 3,050 / 2,776 |
| PNG IHDR | Passed | Runtime rejected an unavailable `String` binding | 820 / 2,622 |

Direct passed 3 of 4 and explicit shared IR passed 2 of 4. Across the four
inputs, direct used 14,515 total prompt and generation tokens and explicit
IR used 16,964. The explicit arm improved the result on `ft06` and reduced
token use on the shampoo task. Detailed evidence is in
`runs/operator-no-code-ab/report.json`.

The shared runtime subsequently gained native `String` conversion. Re-executing the identical eight archived model responses recovered the explicit PNG result. The direct and explicit arms each passed 3/4 with unchanged inference token counts. The explicit knapsack attempt still reached the execution limit. The earlier report retains its original runtime hashes. The regrade records its own in `runs/operator-no-code-ab-core2/report.json`.
