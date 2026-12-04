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

## Graduated reconstruction

The current task builder supplies the starter checkout when the episode opens. All six rungs use the same Python source, Go build, 25 public cases and 110 private cases. File reads, edits, handovers, builds, execution and artifact restoration use the ordinary training environment. Only the files selected for the rung are editable.

| Learner supplies | Editable files | Supplied files |
| --- | ---: | ---: |
| Binary64 canonicalization expression | 1 | 16 |
| CLI adapter | 1 | 15 |
| Adapter and typed-value tagger | 2 | 14 |
| Adapter, tagger and parser | 3 | 13 |
| Adapter, tagger, lexer and parser | 4 | 12 |
| Entire target workspace, including notices | 16 | 0 |

All six upstream reference replays produced the same independently restored executable repository and passed all 135 cases. These are six scaffolds for one port. In the first one-shot comparison the gated model filled the binary64 expression and passed 135/135. The base model failed to compile its expression. Neither produced a compiling adapter in one shot. One retry with public compiler feedback let the gated adapter compile, then it rejected a valid table document. The other sampled repairs failed to compile. Generation tokens, compiler errors and the first public mismatch are preserved with the results. [Native and model receipts](ladder-observed.json)

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/upstream_ports/curriculum.py
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/upstream_ports/sample_ladder.py
```
