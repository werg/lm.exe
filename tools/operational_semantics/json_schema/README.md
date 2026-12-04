# JSON Schema operational semantics

This curriculum teaches two executable validity operations across draft-07, 2019-09, and 2020-12. For `contains`, the learner combines the native child-applicability results and the draft's cardinality constraints. For `dependentRequired`, the learner maps trigger properties to required peers using the draft's vocabulary. The full-fragment baseline consumes the original schema and instance and implements all recursion and sibling constraints. Both encoders produce the shared `lm.pseudo/1` format and are scored over the same validity judgements. The component receives an explicit host state, including Boolean child judgments for `contains`.

Public examples come from the JSON Schema Test Suite's published cases. The blind split combines disjoint schema groups from that suite with actual Microsoft Library Manager and JSON-e schemas and fixtures from SchemaStore. Schema identity plus draft is disjoint across the splits. The consumer exercise substitutes the learner's verdict into the original schema at the affected keyword location, then validates the complete unmodified instance. Both native oracles reproduce the original complete and substituted validity. In LibMan this operation occurs inside an `if` condition that controls the manifest version requirement. In JSON-e it enforces an `in` property when `$let` is used. Formatting assertions are disabled in both validators. The panel covers validity, without annotation production.

Upstream licenses and the notice are preserved verbatim in the local build output alongside the data. Source identity, paths, and content hashes appear in the generated native receipt. Only local document fragments are accepted as schema references. Ajv uses its built-in draft schemas and Python's referencing registry supplies no retrieval. [JSON Schema validation vocabulary](https://json-schema.org/draft/2020-12/json-schema-validation), [JSON Schema Test Suite](https://github.com/json-schema-org/JSON-Schema-Test-Suite), [SchemaStore](https://github.com/SchemaStore/schemastore).

## Replay

Populate `runs/transform-sources/json-schema-suite` and `runs/transform-sources/schemastore` with Git repositories that contain the pinned objects in `build.py`. The builds read the pins via `git show`. The native verifier uses distro Python with `jsonschema`, `referencing`, and PyYAML, plus Node with Ajv 8. Shared interpreter replay uses the repository's normal Bubblewrap Apply worker.

```sh
/usr/bin/python3 tools/operational_semantics/json_schema/build.py
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/json_schema/induce.py encode
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/json_schema/induce.py apply-pseudo
/usr/bin/python3 tools/operational_semantics/json_schema/induce.py grade
```

Sampling uses the configured Tinker credentials and passed checkpoint gate. The encode phase reads the public results only. The downstream sampler receives only held-out schemas, instances, and drafts, and the same panel is evaluated with and without the source form of the compiled `lm.pseudo/1` instruction artifact. The instruction source combines the sampled component with the fixed recursive dispatcher. The scorer loads private native outcomes in a separate process. Both sampling phases support `--replay` for cached receipts.

The separate cross-draft stress replays 17 unchanged upstream schema/instance pairs under draft-07. Their original test declarations target a newer draft. Both validators agree on the new observations, so this panel checks whether the implementation correctly ignores newer cardinality bounds when applying an older dialect. The public feedback retry identifies the omitted-bounds failure without supplying held-out schemas, predictions, or observations.

The sampled [instruction artifact source](observed-instructor.lm.pseudo.js) is the text supplied to the downstream model. Its compiled shared IR and digest are rebuilt by the Apply phase. The traceable composition uses the component from the feedback retry and the fixed dispatcher in `compose.js`.

In downstream model execution, the unaided arm got 73/86 correct and the shared-IR arm got 61/86. The shared-IR arm returned nine answers to one ten-case batch, invalidating that batch. On the 76 slots scored in both arms, unaided execution got 64 correct and shared-IR execution got 61. Each arm got 12/15 on projected consumer cases. The artifact's correctness under machine execution and the downstream model's ability to follow it are separate measurements.

The initial component got 131/151 public and 74/86 blind, with 11/15 complete consumer outcomes. The feedback-retried component and its composition each got 151/151 public, 86/86 blind, and 15/15 full consumer outcomes. The single-pass sampled full fragment got 145/151 public, 80/86 blind, and 15/15 full consumer outcomes. The comparison gives the component an extra feedback stage, and the full-fragment baseline handles recursion from raw inputs.

On the cross-draft stress, both reference artifacts got 17/17, the sampled component and its composition got 7/17, and the sampled full fragment got 9/17. The sampled component read modern cardinality fields in draft-07, where both native runtimes ignored them. The [live receipt](live-observed.json) preserves the separate scores and artifact identities.

## Direct shared-IR dialect repair

`direct_ir.py` elicits one compact reversible `lm.pseudo/1` expression. Its validated edit inserts the expression into both existing bound checks in the previously sampled instructor. The model generates the shared tree expression itself. The edit accepts only Boolean expressions that compare the supplied dialect with one of the supported dialect identifiers. The full patched tree round-trips through the shared text codec and runs in the isolated interpreter worker.

The public repair uses disjoint upstream Suite groups 11 and 15 and replays each case in all three dialects with both native validators. The earlier failed cross-draft aggregate informed the repair topic. The previous 86-case panel and the previous 17-case cross-draft panel are reused regression checks. Their individual programs, inputs, and outcomes were withheld during encoding.

```sh
PYTHONPATH="$PWD/training:/usr/lib/python3/dist-packages" .venv-tinker/bin/python tools/operational_semantics/json_schema/direct_ir.py prepare
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/json_schema/direct_ir.py encode
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/json_schema/direct_ir.py apply
PYTHONPATH="$PWD/training:/usr/lib/python3/dist-packages" .venv-tinker/bin/python tools/operational_semantics/json_schema/direct_ir.py grade
```

The Apply phase reuses the saved unaided predictions only when every prompt digest and generation bound matches. The new arm interprets the compact text of the patched tree, without running it. The machine comparison runs the previous artifact, the sampled edit, and a hand-written guard.

The first generated edit read keyword state outside the guard interface. A retry using that public checker error produced the observed 44-token guard. It tested the two modern dialect identifiers and passed 21/21 public cases. The assembled [compact instruction artifact](observed-direct-guard.ir.txt) is the text supplied to the downstream model. The downstream model matched 64/86 with the artifact and 73/86 unaided. Both arms supplied all 86 Booleans.

Exact machine execution improved from 17/21 to 21/21 on the public differential and from 7/17 to 17/17 on the reused cross-draft panel. It preserved 86/86 on the original validity panel and 15/15 full consumer outcomes. The sampled guard and hand guard agreed on all three panels. The [direct IR receipt](direct-ir-observed.json) records the initial rejection, repaired artifact identity, machine controls, and downstream results.
