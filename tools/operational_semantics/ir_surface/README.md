# Compact shared IR text

`training/tinker_multimodal/pseudo_text.py` renders the existing
`lm.pseudo/1` tree as compact text and parses it back. Opcode names and
operand order come from the positional codec's shared field table.
For example, the following declaration is an excerpt from the frozen
gettext interpreter:

```text
declare(const,[{binding:&state,value:call(member($source,@split),[])}])
```

`$source` is an identifier lookup, `@split` is a literal string, and
`&state` is a binding object. Named objects and lists preserve their JSON
shape. Unknown or extended opcode objects retain their named fields.
Reserved primitive spellings in string values are quoted, and strings
that contain punctuation or whitespace use JSON quoting. The renderer
and parser do not execute the IR.

Run the exact round-trip tests and measure the actual sampled artifacts:

```bash
.venv-tinker/bin/python tools/operational_semantics/ir_surface/test_codec.py
.venv-tinker/bin/python tools/operational_semantics/ir_surface/measure.py
```

The tests cover every shared opcode, reserved identifiers, Unicode,
ordinary lists starting with opcode names, extended objects, and
malformed text. The measurement independently restores the original
positional artifact and checks canonical tree identity before tokenizing
it using Inkling-2-Mini. The tokenizer counts below exclude the separately
measured codec reference and prompt framing.

| Sampled artifact | Expanded JSON | Positional JSON | Shared text |
| --- | ---: | ---: | ---: |
| jq operational rules and public witnesses | 14,640 | 7,215 | 3,469 |
| jq interface-only alternate | 14,251 | 7,032 | 3,376 |
| JSON Pointer interpreter | 2,707 | 1,370 | 638 |
| gettext semantics reconstruction | 10,944 | 5,397 | 2,630 |

The short text reference takes 315 tokens. The existing positional JSON
reference takes 461. The actual matched sampler records include complete
rendered prompts.

```bash
.venv-tinker/bin/python tools/operational_semantics/ir_surface/compare.py
```

The comparison freezes the same sampled gettext interpreter in both
representations before opening five blind Git catalogs. Both arms use the
same gated Tier3C checkpoint, task specification, effort and 8,192-token
prompt-plus-generation cap. The model receives one representation and
returns the index array without tool execution. Independent machine
controls confirm both decoded artifacts on every native count.
`--check` runs the controls without sampling. Results are saved under
`runs/ir-surface/gettext-apply/`.

## Matched gettext Apply result

Both representations passed 5/5 blind catalogs and matched 95/95 native
counts. Both independent machine controls also passed every count.

| Representation | Prompt tokens | Generated tokens | Total tokens |
| --- | ---: | ---: | ---: |
| Positional JSON | 31,218 | 3,172 | 34,390 |
| Shared text | 16,653 | 3,274 | 19,927 |

The text arm used 46.7% fewer prompt tokens and 42.1% fewer total tokens
on this panel. There were no sampler failures. The result is scoped to
one frozen interpreter and five real Git catalogs.
