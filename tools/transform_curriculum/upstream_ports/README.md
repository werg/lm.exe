# Upstream TOML decoder ports

This curriculum uses independent Python and Go implementations of a complete TOML decoder. The source closure contains Tomli's actual parser and type helpers. The target closure uses BurntSushi/toml's parser and upstream typed-value tagger. The target repository contains 16 files, including its 13 Go files and three preserved notices. The source and target adapters connect the same decoder boundary to the verifier. Their design follows the typed JSON interface in the upstream compliance suite. [Tomli](https://github.com/hukkin/tomli), [BurntSushi/toml](https://github.com/BurntSushi/toml), [TOML compliance suite](https://github.com/toml-lang/toml-test).

Both sides run in the existing isolated CLI verifier. Valid documents produce strict typed semantic JSON. Rejected documents produce exit status 2 and empty streams. The verifier checks stderr, status, and final world state on every case. The bridge canonicalizes finite binary64 values and UTC offsets so differences in text rendering do not obscure different values. The test corpus includes nested tables, arrays of tables, strings, numbers, dates, and invalid input. Native qualification requires agreement with the pinned TOML 1.0 compliance fixtures. It ran 140 selected cases across feature groups and qualified 135. Five acceptance disagreements are recorded as exclusions from the shared behavior panel.

| Rung | Learner task |
| --- | --- |
| Complete closure | Produce the offline Go executable and all implementation files from the Python source workspace |
| Supplied parser | Implement the CLI and canonicalization bridge over the pinned Go parser and type tagger already in the target workspace |

The same cases and static target build apply at both rungs. The full and bridge demonstrations use the upstream Go target as a reference teacher. The tool traces record source reads, target edits, public execution, and final submission through the normal `TransformRepoEnv`. The bridge record includes its starter files so the seed step can be reconstructed. Source and target package notices are preserved verbatim. These train-lineage references do not establish a model's ability to reconstruct the complete Go closure.

## Replay

Place Git objects for the pinned repositories in `runs/transform-sources/upstream-ports/{tomli,go-toml,toml-test}`. The builder reads exact commits with `git show`; the normal execution runner builds the target without network access.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/upstream_ports/toml_port.py build
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/upstream_ports/toml_port.py capture
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/upstream_ports/toml_port.py sample
```

The optional model episode uses the passed Tinker checkpoint and supplied-parser rung. The model sees only the source adapter, contract, and permitted static repository views. The sample phase allows up to four turns with 8,192 generated tokens across the episode. It accepts a direct source response or a sole edit to `dst://main.go`. Only the normal public and final verifiers can certify the generated artifact.

Both reference demonstrations passed 25 public and 110 private cases. The single gated bridge episode used all four allowed turns and generated 260 tokens. It requested the atlas and source views and never submitted complete target code. No generated port passed verification. [Execution receipt](observed.json).
