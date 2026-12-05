# CEL list macros and policy activations

The profile parses and evaluates CEL list macros with lexical binders in
JavaScript and executable positional `lm.pseudo/1`. Its native reference
uses CEL-Go and CEL-Python pinned to the same revisions as the scalar course.
The profile covers `all`, `exists`, `exists_one`, `map` and `filter` on
lists and string-keyed maps. It includes nested and chained macros, arithmetic,
field and index selection, membership, Boolean operators, and string predicates.
The evaluator preserves list order and the defined suppression of predicate errors
by a decisive quantifier result.

The 53 cases come from authored CEL macros, Go tests and policy fixtures,
and the CEL-Python resource demo. The four routes agree on 45 semantic values
and seven checked evaluation errors. One heterogeneous comparison produced
different native outcomes and remains in the receipt. Five complete programs
supply encoder support, three serve as concealed encoder queries, nineteen
supply supervised application queries, and eighteen with semantic values are
held. The deliberate universal-quantifier mutation changes a concealed query
and six cases overall. [Conformance source](https://github.com/cel-expr/cel-spec/blob/7f03cb5d0c005689a4bac8abb6818172b97f1f4b/tests/simple/testdata/macros.textproto) · [Qualification receipt](observed.json)

Nine held value observations have nonempty upstream activations. These use
the missing-label expression, the prebound admission validation, the nested
JWT claim check, the tag-filter query, and two map/filter chains evaluated over
the original collection sizes. A second upstream resource checks evaluation
failure when its tag collection is absent. The policy scope is each complete
expression with its declared variables. The surrounding policy loader and
admission controller are outside this scope. [CEL-Go policies and codelab](https://github.com/google/cel-go/tree/1bf2472a30a005c3c3f37c6b58d0576ecfd5e478) · [CEL-Python demo](https://github.com/cloud-custodian/cel-python/tree/d304c0a3f0d38875dcc73ec265e2de01838ee61f/demo)

The production renderer verified 40 supervised rows. The fit shards contain two
encoder references and 38 application queries across both forms. The held
prompts, answer key and four-route observations remain outside those shards.

From the repository root, reuse the pinned lineage checkouts and CEL-Python
environment and run the offline capture. The default verifies the frozen
receipt and writes the artifacts, registry, notices and shards under
`runs/cel-macro-pairs`. Set `--repos` and `--python` to use an equivalent
local setup.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training \
  .venv-tinker/bin/python tools/polyglot_farm/breadth/cel_macros/build.py
```
