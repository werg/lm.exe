# Round 1 deterministic IR executor

This project-held development panel tests whether a frozen executor can apply the exact shared IR to unseen calls before it supplies an optimization signal for the free-form producer. It contains 205 fresh native/VM agreements from 20 package projects. Of those, 66 initialize one module, four initialize two through nine, 34 initialize ten through 49, and 101 initialize 342. The large cohort has one canonical literal fixture per exercised Ramda export. The archive with all 518 assertions preserves the broader reference. Module counts come from each actual execution. One large project supplies all cases in the top band. The 34 intermediate cases exercise ordinary Ramda per-function imports documented in its upstream README, each with a closed tree of statically required source modules. Their native assertions also appear in the full-package arm. [Qualification](observed.json) · [Ramda source archive and MIT notice](../../../universal_ir/ramda/README.md) · [Notices for the small packages](notices.json)

The sampler receives only the frozen module texts, entry path, notation guide, inputs and initial filesystem. Case labels, authored answers, evaluator traces and provenance stay with the grader. Large prompts switch to bounded file listings, search with matching byte-range cursors, paginated reads and explicit handovers. Both the free-pseudocode trainer and this evaluator use the same paged reader. The grader checks every ordered call and final filesystem entry. Missing or truncated answers earn zero. The primary metric reports each observed size band and each project separately. A live free-form producer run requires the configured frozen downstream executor to reach 90% in every represented size band, including single-module and 50+ modules. The independent cross-play anchor remains separately configured.

Before adding the intermediate subpaths, a diagnostic sampled one case from each of the three original bands at a cap of 450 output tokens per turn and three paged turns. The Tier 3C checkpoint returned valid observations and the correct final filesystem in all three. It missed all three return values. On Ramda it requested a file page and predicted JavaScript remainder `-2` for `mathMod(-17,5)`. The upstream function and native Node return `3`. On path-root it returned the complete input path instead of its root. The other 202 cases have no prediction in this pilot. The receipt retains the original frozen panel fingerprint. [Frozen predictions and charged turns](pilot-observed.json)

Reproduce the native panel into a fresh output directory from the two committed source archives.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/universal_ir/ramda/restore.py runs/ramda-round1-source
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/downstream_rl/round1/freeze.py \
    --ramda runs/ramda-round1-source --out runs/round1-rebuilt
```

Sampling is opt-in. The command below saves raw visible predictions after each case and can resume the same checkpoint and budget. Omitting `--sample` scores the entire frozen denominator offline with previously saved predictions. Pass that same prediction file to `free_course.py --round1-predictions` to configure the producer. Dry runs validate its course independently of model skill.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/downstream_rl/round1/evaluate.py \
    --model "$SAMPLER_MODEL" --checkpoint "$FROZEN_SAMPLER" --sample 3 \
    --predictions runs/round1/predictions.private.json
```
