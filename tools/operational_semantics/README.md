# Encoding a language into shared pseudocode

The encoder emits a reusable `lm.pseudo/1` interpreter. A downstream model reads those instructions, a new guest program and its input, then predicts the native observation. The source program and query gold stay outside encoder selection. The reference interpreter, a native guest implementation and the downstream model run separately.

## Executed experiments

| Experiment | Observation |
| --- | --- |
| jq operational evidence | The pinned jq manual yielded 242 public examples across 110 rules. A disjoint gojq suite supplied 444 blind examples. Both native engines agreed with the upstream ordered stream. A separate bank retained 7 public and 54 blind reproducible implementation differences. |
| jq induction | With the parser and primitive operations supplied, the learner reconstructed a stream combinator. It passed 8/13 behavior-reaching queries with interface information, 12/13 with examples, 13/13 with rules and examples, and 13/13 with additional native transitions. Full unscaffolded encoders failed the original panel. |
| Direct instruction emission | Full positional module and block attempts exhausted their token budgets. The predicate attempt produced invalid JSON. In the typed-edit protocol a model selected the wrong operator, then repaired it after one public native mismatch. The resulting shared module passed 28/28 public and 19/19 blind programs. The full expression remained incorrect in the same protocol. |
| Frozen artifact substitution | The gated downstream model scored 1/8 on JSON Pointer and 3/19 on jq with the qualified positional IR, compared with 4/8 and 8/19 direct. The ungated base scored 3/8 and 5/19 with IR, and 3/8 and 8/19 direct. The independent IR worker passed 8/8 and 19/19. Both downstream samplers followed both jq interpreters on 0/5 queries where the machine answers differed. |
| Representation | Reversible shared text used 3,469 tokens for the qualified jq module, compared with 7,215 positional. The same change on a five-catalog gettext panel reduced prompt tokens by 46.7% at the same 95/95 neural count accuracy. [Codec and matched protocol](ir_surface/README.md) |
| Attainability in other semantics | Gradually remove support when reconstructing gettext, JSON Schema and Scheme components. SQLite exercises transaction states and consumer effects. Each has its own ABI, native runtime and held-out scope. [gettext](../interpreter_encoder/curriculum_gettext/README.md) · [JSON Schema](json_schema/README.md) · [Scheme](../../docs/scheme-mp-operational-semantics.md) · [SQLite](sqlite/README.md) |

A direct shared-IR JSON Schema guard passed 21/21 public differential cases after a public-only correction. It raised machine accuracy from 7/17 to 17/17 on previously inspected cross-draft regressions, while retaining 86/86 original cases and 15/15 full consumer outcomes. The unaided model given the repaired compact IR scored 64/86, compared with 73/86 direct. [Traceable guard repair](json_schema/direct-ir-observed.json)

The repository implementation exposes `repo.read` in IR mode with a symbol index, immediate child outline, and exact paged text. An atomic `repo.edit` checks the digest of each subtree it replaces. The jq repair replay qualifies an entire restored repository on 28 native examples. Its training demonstration includes reference-authored navigation and the actual sampled semantic edit. A separate static navigation trial measured 23 model-selected subtree reads on eight cases. [Repository replay](repo_ir_repair.py) · [Navigation comparison](ir_navigation/README.md)

The qualified jq artifact and its alternate were both model-produced within the same parser scaffold. The JSON Pointer artifact was produced as a complete interpreter. Their original executable source was lowered to shared IR. The separately sampled direct operand edit produces the byte-identical qualified jq module. Native scores refer to losslessly representable inputs in the declared jq fragment and eight size-bounded local-pointer queries. Selection by public evidence, infrastructure errors, and instruction fidelity are recorded in the individual receipts. The development cases in this directory have been inspected and require a fresh panel for promotion.

A dialect substitution experiment binds the same sampled JSON Schema interpreter to two real native drafts and removes their names from the resulting modules. On ten identical schema/input pairs with divergent native outcomes, the gated model followed both specialized modules on two pairs. The named-dialect direct control got both answers on zero. Training receives 14 verified public-only rows for this operation. [Two-dialect substitution](dialect_apply/README.md)

## Replay

Run from the root with the training environment active and `PYTHONPATH=training`. Native jq/gojq, Bubblewrap, the pinned OSS checkouts and the earlier encoder outputs are dependencies. The paths in the commands use the default local run layout. Sampler commands reuse matching responses. Fresh sampling requires the configured gated checkpoint and Tinker credentials.

```bash
python tools/operational_semantics/jq_packets.py --gojq "$GOJQ"
python tools/operational_semantics/jq_traces.py
python tools/operational_semantics/jq_dialects.py --gojq "$GOJQ"
python tools/operational_semantics/jq_ladder.py
python tools/operational_semantics/neural_interpreter.py --sample
python tools/operational_semantics/neural_interpreter.py --base --sample
python tools/operational_semantics/encode_shared_ir.py --out runs/direct-ir-encoder-staged --sample
python tools/operational_semantics/edit_shared_ir.py --sample
```

The ladder publishes 14 public-training reference trajectories. Its development records contain verifier-private outcomes and cannot be loaded as training. Neural Apply produces 37 public jq and JSON Pointer rows whose target must match both native and frozen-IR execution. Its Stage17 verifier preserves JSON type, array order, duplicate-key rejection and decimal equality. The specialist pilot balances real programs, guest languages and renderings. [Pilot](neural_pilot/README.md)

The [recorded measurements](observed.json) store protocol and artifact identities, source and report digests, and grade counts without publishing blind programs or targets.

To build the next Stage17 curriculum, run `python tools/operational_semantics/freeze.py --curriculum shared-ir` after generating the referenced native evidence. The `inkling-v17-operator-shared-ir.json` configuration samples single-turn neural Apply, interactive interpreter reconstruction, direct instruction targets, and publicly verified editing trajectories. Its dry run found 37 single-turn, 16 weighted interactive, 18 likelihood and 19 weighted replay entries. The counts include configured repeats.
