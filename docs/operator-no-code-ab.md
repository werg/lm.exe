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
different values. A shared-runtime round trip verifies the argument ABI
and confirms that returning the input itself fails each task.

The output includes prompt and frozen-file digests, controls, private sample
texts, stop reasons, generated and total token counts, per-pair results,
Wave 50 feasibility and objective metrics, and the spot-check totals.
Append `--check` to run the preflight without sampling. Runs reuse cached
responses for matching protocols. These four pairs measure performance on
their frozen inputs. They provide no independent generalization test of the
emitted modules. The assessment emits no training rows.
