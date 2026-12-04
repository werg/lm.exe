# Tier3C operator training pilots

Both pilots branch from the training state paired with the passing Tier3C
sampler. Each runs two full passes through a small, execution-verified corpus
using the Stage17 text SFT learner. Each produces a separate specialist
checkpoint and a paired comparison under the same decoding settings.
Generalist promotion requires separate evidence.

| Pilot | Supervision | Paired execution assessment |
| --- | --- | --- |
| Interpreter encoder | 12 Django gettext Encode and artifact-conditioned Apply examples | Run emitted host JS and `lm.pseudo/1` artifacts on five Git gettext catalogs. Compare artifact-conditioned Apply predictions on the same catalogs as a separate score. |
| Futamura projections | Four complete Similix F1 and F2 artifacts from the Mixwell and lazy-combinator interpreters | Run the emitted F1 residual for the withheld MP interpreter across four inputs. Compare each return value and complete final MP store with interpretation. |

Encoder preflight checks repository-level split separation and reruns the
official gettext-derived examples against the checked-in reference interpreters.
Projection preflight checks pinned upstream provenance and reproduces the four
exported training rows from the manifest and artifact digests. The Similix
split withholds the MP interpreter and its target. The Similix runtime is
shared. This pilot measures learned F1 transfer to one held-out interpreter.
F2 and F3 execution evidence comes from the exact Similix projections.

With the training Python environment and `TINKER_API_KEY` configured, run:

```bash
python tools/train-operator-pilot.py training/configs/inkling-v17-operator-encoder.json
python tools/train-operator-pilot.py training/configs/inkling-v17-operator-projection.json
```

Append `--check` to validate the local inputs and render every training row
without requesting Tinker training or samples. The configs use the local
`runs/` evidence bundles from the interpreter encoder corpus and the
[Futamura projections verifier](futamura-projections.md). Set `--gate` and
`--base` to override the paths to the passing canary report and its
corresponding Stage17 training summary.

Re-running a config reuses matching sampler responses and resumes from any
recorded training recovery state. The runner writes its input protocol, private
samples, phase scores, training metrics, checkpoint paths and completed
comparison to the configured output directory. Reports count rendered training
tokens and prompt and completion tokens returned by successful sampling
requests. Dollar billing and tokens from failed requests are unavailable in
the per-run report.

## Recorded pilots and main-course state

Four isolated pilot checkpoints completed. The eight-step repository translation pilot remained at 0/4 on the frozen whole-port panel. The four-step pseudocode specialist improved from 0/6 to 1/6 by specializing `mkdirp`. The interpreter encoder and projection pilots each ran two steps. The separate shared-IR reinforcement-learning pilot recorded three updates and has a step-two recovery checkpoint. Its first step lost the interactive verifier rollouts. The neural interpreter Apply pilot was stopped before an optimizer step. The Stage 5 ledger has admitted none of these checkpoints as the main model or a specialist teacher. [Pilot checkpoint identities](../tools/operator_portfolio/pilot-checkpoints.json) · [Stage 5 training data](../tools/operator_portfolio/README.md#registered-specialist-inputs)
