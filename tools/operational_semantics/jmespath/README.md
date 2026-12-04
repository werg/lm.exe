# JMESPath collection semantics with syntax provided

This cohort uses separate pinned JMESPath Python and JavaScript runtimes, launched in the existing offline isolated CLI sandbox. A case qualifies only when the two runtimes agree and match the original fixture expectation where one is present. The learner receives the parsed syntax and must write an executable `lm.pseudo/1` component that maps a projection, applies a filter, and flattens one array level. The supplied independent evaluator handles parsing, field access, ordering, Boolean tests, and callback dispatch. The component and scaffold compile into one shared instruction tree and run in the standard fresh Apply worker.

The public cases use the compliance tests vendored under the pinned JavaScript repository's Apache license. The separate pinned standalone suite is checked for file lineage. Its repository provides no license file, so its copies are used only for hash comparison. Both runtime licenses and the consumer notices are retained in the local build output. [JMESPath specification](https://jmespath.org/specification.html), [Python implementation](https://github.com/jmespath/jmespath.py), [JavaScript implementation](https://github.com/jmespath/jmespath.js).

The held-out corpus derives 12 page queries from four Botocore paginator tests and three page queries from two AWS CLI output tests. The builder extracts literal responses, JMESPath queries, and expected values from the actual pinned test files. It executes each query against the original response and checks the four aggregated paginator assertions. The consumer programs and data are separate from conformance training. The 15 held-out rows cover five distinct JMESPath expressions. [Botocore paginator tests](https://github.com/boto/botocore/blob/50f1047c9b84c8dcbc43441dc52c58250acafa79/tests/unit/test_paginate.py), [AWS CLI output tests](https://github.com/aws/aws-cli/blob/dc5bac441d88ec3ea1e9717c23b7f957dbf9210c/tests/functional/test_output.py).

## Replay

Place Git repositories at the pinned locations in `runs/transform-sources`. The builder reads exact Git objects, so the checkout contents do not affect the result. Shared Apply requires Node, Bubblewrap, and the repository's normal interpreter dependencies.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/jmespath/build.py
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/jmespath/induce.py encode
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/jmespath/induce.py apply
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/jmespath/induce.py grade
```

Sampling uses the configured Tinker credentials and the passing Tier3C gate. Encode opens only public examples. The downstream sampler reads the same frozen held-out syntax and inputs in both arms. One arm additionally sees the exact compact shared module. A separate local grader loads the native expected values. The evaluation is scoped to the supported syntax fragment and does not execute the surrounding AWS service or CLI.

Native validation considered 393 positive upstream observations. It retained 191 public conformance cases and all 15 independent consumer cases. The other 187 lie outside the selected fragment. No compared case had a Python/JavaScript outcome disagreement. The 191 public cases include 73 filter, 95 array projection, 30 object value projection, and 45 flatten cases, with overlap. The consumer queries exercise projection and flattening, with filter coverage supplied by conformance fixtures.

The staged encoder passed 101/191, 155/191, then 163/191 public cases before a final retry passed 191/191. Public feedback addressed callback misuse during flattening, preservation of scalar and null entries at the flatten step, and an array guard for every collection branch. The [frozen sampled artifact](observed-interpreter.ir.txt) combines the final component with the supplied evaluator. Only the public-qualified artifact became a train reference.

Both the reference and the sampled artifact matched 15/15 held-out consumer results when run by the shared interpreter. The downstream model got 6/15 exact with syntax alone and 3/15 with syntax plus the compact module. The arms returned usable batches covering nine and six cases respectively. On the six cases covered in both arms, syntax alone got 6/6 and compact-module conditioning got 3/6. The compact arm used 18,519 prompt tokens across five batches, versus 1,384 with syntax alone. [Live execution receipt](live-observed.json).
