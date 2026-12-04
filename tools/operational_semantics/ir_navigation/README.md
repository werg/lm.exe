# Active static IR navigation during Apply

The ablation freezes a previously sampled jq interpreter and JSON Pointer interpreter. It selects six jq cases by source feature and two JSON Pointer cases by document size from the existing blind panels. All three conditions use the same eight source programs, inputs, checkpoint, and exact JSON grading.

| Condition | Information available to the downstream model |
| --- | --- |
| No IR | Source program and input |
| Whole compact IR | Source, input, and the complete shared compact interpreter |
| Active static reads | Source and input, a function-name index, then the exact compact trees for two or three distinct model-selected names |

The active arm uses two sampled calls, one to select names and one to answer. Neither call can execute an interpreter, request a native observation, or query the expected outputs. The shared structural workspace supplies the requested text. The runner compares each response to the frozen tree, verifies the IR round trip, and records the node digest, rendered UTF-8 digest, and byte count. The grader independently repeats the structural reads and applies the complete interpreter locally to check its agreement with the original native observations.

Each episode has the same 8,192-token aggregate prompt-plus-generation cap. The active arm pays for both rendered prompts and both completions, including conversation text replayed in the second call. The selector has a 256-token generation sublimit. Token totals are realized costs under the common cap. These are reused interpreters and prior blind program families, so this is a matched development ablation.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/ir_navigation/run.py freeze
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/ir_navigation/run.py sample
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/ir_navigation/run.py grade
```

Sampling uses the configured Tinker credentials and the passing Tier3C checkpoint gate. The freeze phase writes expected observations into a separate private file. The sample phase opens only the checksum-bound input panel and already-frozen IR, and never opens that private file. The local grader opens the private outcomes only after sampling.
