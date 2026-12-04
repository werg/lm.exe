# Stage 5 operator portfolio and promotion ledger

Run from the repository root:

```bash
.venv-tinker/bin/python tools/operator_portfolio/ledger.py --output runs/operator-portfolio
```

The command writes three fingerprinted reports. `coverage.json` inventories
source manifests and splits and deduplicates upstream lineages within each
coverage cell. `promotion.json` reports checkpoint-bound gate decisions.
`curriculum.json` records the four isolated specialists, typed teacher
selectors, audited training references and the missing consolidation inputs.
Use `--require promotion` or `--require sealed` for a nonzero exit when that
decision is blocked.

The policy implements §6.2 of the [program transformation curriculum](../../docs/program-transformation-curriculum.md).
It reruns the existing RL canary evidence checks and applies the Stage 5
retention floor of 83%, frontier floor of 50%, numerical floor of 13 of 21,
and complete 92-task numerical evidence. Empty thinking, truncation and
loops retain the 5%, 25% and 12% ceilings. AlienLangBench remains
informational. Independent two-step and autonomous numerical evaluation,
Wave 41 navigation and hidden edit/build/test, clean-room transpilation and
pseudocode, HyperPolyglot-50 and the full Futamura chain need their own
native scored cases. The full 50-task RealPolyglot panel and sealed
HyperPolyglot families are required for the sealed decision.

Reference executions, developmental model samples and grammar structure have
separate evidence labels. The native farm archive supplies its 33 verified
language suites and their underlying pins. The operational jq entry covers
242 training and 444 blind examples checked against native JSON stream
semantics. That entry measures semantic Apply. Interpreter synthesis has
its own evidence sources. Compact v2 package and Kaitai routes and the
positional gettext routes are the registered training references. Their
expanded predecessor files are recorded as matching parent tasks by ID,
split and upstream identity, and do not increase the coverage counts.
Coverage cells retain unknown dimensions as null and report repository
reuse across existing splits.

## Frozen panel inputs

Pass the candidate's legacy canary with `--candidate-gate`. The current
Tier3C canary provides the default historical input. Expanded scoring uses
`--frozen-plan` and `--panel-results`. The policy declares required panels
and metric names. Where the curriculum supplies no numeric cutoff, the
frozen plan must supply that cutoff before model evaluation.

The frozen plan uses schema `lm.exe/operator-frozen-plan/1` and a timezone-aware
`frozen_at` timestamp. Its `lineages` map records `repo`, `revision`,
`lineage_group` and `partition` for each ID. HyperPolyglot requires
`guest_language` and `language_family`, with 50 languages split among the
development, promotion and sealed panels. Each `panels` entry contains a
fixed partition, a `cases` map with lineage, input and verifier SHA-256
digests, and `checks` with reducer, operator and numeric threshold. Cases
in P7 additionally identify their repository size band. P1 full and P6
declare the datasets named in the policy.

Each result file is named after its panel. It supplies the same checkpoint,
model, partition and frozen plan digest, an `evaluated_at` timestamp and
`evidence: native_model`. Its cases reproduce the frozen IDs, lineages and
digests, carry graded numeric metrics, and reference relative native
execution receipts by path and digest. A receipt ties its native metrics
to the exact case, input, verifier and checkpoint. The ledger reads the
receipts and reduces the per-case metrics itself. Missing, invalid or
cross-partition evidence stays unscored.

## Consolidation inputs

A runnable config requires an explicit `--stage4-gate`, `--frozen-plan`,
`--specialist-results` and `--curriculum-inputs`. For each of the four
specialists, the results directory contains paired Phase A and Phase B
trainer summaries and their saved configs, plus matched `base.json`,
`stage4.json` and `specialist.json` panel reports and their native receipts.
The frozen specialist panel declares a comparison metric and minimum gain.
Both baseline arms use the same frozen cases and renderer-independent
grading evidence as the specialist.

The consolidation-input manifest uses schema
`lm.exe/operator-consolidation-inputs/1` and the frozen plan digest. It lists
pinned train-only JSONL pools for Bridge, visual, Base-agentic and best-of-run
replay from each of the four qualified specialists. Best-of-run evidence
names the qualified sampler and the existing optimum-trajectory filter.
The builder checks actual source pins, split and frozen lineage overlap.
The emitted configuration uses the gated Stage 4 weights and sampler for
training and the KL reference, requires all four exact typed source
selectors, and uses 50 consolidation steps by default within the plan's
40–60 range. `--emit-config` writes a content-addressed trainer config only
when every input qualifies. The ledger never starts training.

## Current receipt

In the December 4 inventory, 20 manifests yielded 920 cells. The source
counts include 76 native-reference, two native semantic-Apply, 398 native
structural-query and 409 structural acquisition repository lineages.
These categories can overlap. Tier3C satisfies the documented core checks.
Expanded reports and specialist qualification receipts remain unscored,
so the promotion, sealed and consolidation decisions are all blocked.
