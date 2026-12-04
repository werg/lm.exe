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
