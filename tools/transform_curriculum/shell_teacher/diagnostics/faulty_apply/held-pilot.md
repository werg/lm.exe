# Frozen held Apply pilot

The evaluator selected the first lexicographic full-observation pair in each
held repository with differing native answers and both answers within the
768-token cap. It checked the native answers and rejected their reciprocal
swaps before sampling. The gated Inkling checkpoint received each original
public request with its opaque identity bound in the local receipt. Four
calls completed with no transport errors.

| Held fixture | Artifact | Gold tokens | Unchanged-world baseline tokens | Generated tokens | Result |
| --- | --- | ---: | ---: | ---: | --- |
| docformatter `test_end_to_end_no_wrapping_period` | Faulty | 99 | 103 | 100 | Stopped with an unclosed JSON object |
| docformatter `test_end_to_end_no_wrapping_period` | Corrected | 102 | 103 | 104 | Full native observation matched |
| pyjson5 `test_invalid_input-0` | Faulty | 234 | 32 | 768 | Truncated while listing implementation paths in the final world |
| pyjson5 `test_invalid_input-0` | Corrected | 48 | 32 | 768 | Truncated while listing implementation paths in the final world |

The normal verifier accepted one of four raw replies and zero of two
both-member pairs. Excluding truncated and malformed replies gives the same
score. The unchanged-world and reciprocal answer-swap baselines each score
zero of four rows and zero of two pairs. The pyjson5 guesses filled the
response budget even though both complete native answers fit. This is a
two-repository development diagnostic. [Frozen protocol and per-request results](held-pilot-observed.json)

Run the command below with the original held panel and captures under
`runs/faulty-apply-curriculum`. Replay checks the panel, public request,
checkpoint gate, rendered prompts, and reserved calls before
grading the original visible replies and recording the capture hashes.

```sh
PYTHONPATH=training .venv-tinker/bin/python \
  tools/transform_curriculum/shell_teacher/diagnostics/faulty_apply/held_pilot.py
```
