# Compiler and compiler-generator supervision

The course trains the stages that produce compilers and a compiler generator, along with applications of those artifacts. Each prompt provides the input artifacts for its stage. The expected output is a complete executable module. The prompt omits dynamic inputs and native answers.

| Task | Artifact returned | Training rows |
|---|---|---:|
| F2 generation | Compiler for the supplied interpreter | 2 |
| F2 application | Residual for the supplied guest binding | 6 |
| F3 generation | Compiler generator | 1 |
| F3 application | Compiler emitted by the supplied generator | 2 |

The verifier loads each generated stage in a fresh Bubblewrap worker. F2 and F3 produce byte-identical compilers for both interpreter lineages, and the F1, F2 and F3 routes produce byte-identical residuals per workload. The learner-facing module representation shares repeated instruction trees within each artifact. Expansion is lossless and each expanded artifact runs on its own.

The new JSON Logic subject uses a first-order interpreter for the selected rule shapes. It specializes four previously unselected rules from the pinned diegoholiveira test suite, crosses them with nine genuine contexts from that suite, and checks all 36 results against the pinned jwadhams JavaScript interpreter. These rules exercise dynamic dotted lookup and defaults, a lazy conditional with an array result, and a short-circuit comparison. The other subject specializes pinned Jed plural rules and checks 2,070 decisions and translated strings against libintl. Django provides the training catalog prompts. Git provides the whole-project-held cases for dependent execution.

All 11 Stage17 rows rendered within 65,536 tokens. The largest uses 60,870 tokens. Each exact completion passed the corresponding native dependent verifier. In each task a supplied artifact from another stage, interpreter lineage or guest binding failed. These are native reference trajectories.

## Replay

The runner uses the repository Node dependencies, Bubblewrap, the pinned JSON Logic Git objects in `runs/jsonlogic-paired/cache`, and the completed [Jed replay](../gettext/README.md) with its local pinned catalog inputs.

```sh
node tools/futamura/lm_mix/transfer/replay.mjs
.venv-tinker/bin/python tools/futamura/lm_mix/transfer/course.py
.venv-tinker/bin/python tools/futamura/lm_mix/transfer/course.py grade lm-mix-transfer/generate-f3 candidate.json
```

The exporter writes its train shard, registry and public course receipt under `runs/lm-mix-transfer`. The native report and private case file stay with the evaluator. Candidate artifacts export the recorded `entry` with `bindings` for generator and compiler stages, `n` for a Jed residual or `scope` for a JSON Logic residual. The grader expands the compact module and evaluates dependent stages against native observations.

## Bounded generator construction

The canonical Stage17 loader retained the full F3 generation row at 57,782 context tokens. SFT assigned positive weight to the complete 35,732-token response through its closing brace. OPSD extracted the same 35,732 token IDs as its fixed action and retained a 4,096-token thought budget in the 65,536-token unified configuration. The 8,192-token free-response limit and the specialist pilot's 24,576-token context make full single-response construction unsuitable for that pilot budget.

The supplemental shard provides 18 construction windows. Each prompt contains the exact historical mixer source and an assembly layout with the designated values omitted. The largest window uses 10,201 context tokens and 3,633 response tokens. The canonical loader, SFT final-token checks and OPSD extraction passed for every window. The assembler reproduced the full generator byte for byte, failed closed on a missing window, and the assembled generator passed all 2,106 native dependent observations.

```sh
.venv-tinker/bin/python tools/futamura/lm_mix/transfer/windows.py
.venv-tinker/bin/python tools/futamura/lm_mix/transfer/windows.py assemble responses.json generator.json
```

The exporter saves the alternate shard, registry and assembler layout under `runs/lm-mix-transfer`. For assembly, `responses.json` contains one answer array per window in window order. The windows are for the Stage17 portfolio specialist source. The historical standalone pilot retains its original Similix input contract.
