# Does a downstream model follow the dialect in the IR?

The starting artifact is the sampled and publicly repaired JSON Schema interpreter. The transformer fixes its draft argument, folds constant comparisons and removes unreachable branches. It produces two ordinary `lm.pseudo/1` modules exposing the same two-argument validator. The serialized modules contain no explicit dialect name. During sampling the source schema, instance, instruction reference, model and decoding parameters are identical between the two artifact conditions. A separate direct baseline receives the actual dialect name.

The seven public schema/instance pairs yield 14 training rows. The 24 development pairs share no schema with the public set. For all 62 dialect-specific observations, both the original and the specialized IR matched the previously recorded native validator outputs. Ten development pairs have different native answers solely because the dialect changed.

| Gated neural Apply | Correct | Valid Boolean | Both correct on the 10 differing pairs | Prompt tokens |
|---|---:|---:|---:|---:|
| Specialized shared IR | 29/48 | 48/48 | 2/10 | 124,350 |
| Direct, named dialect | 27/48 | 47/48 | 0/10 | 3,846 |

This is a fixed development comparison on the previously inspected JSON Schema corpus. It provides two examples of this model changing its answer correctly when only the artifact changes, at substantial input-token cost. It does not establish transfer to new languages.

```bash
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/dialect_apply/run.py --sample
```

The runner restores each serialized module and verifies its native results before sampling. The same command reuses saved completions. Add `--checkpoint` with a specialist sampler path for a separate, matched run. [Frozen measurement](observed.json)
