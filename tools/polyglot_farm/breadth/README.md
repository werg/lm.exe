# Native source breadth

The runner uses prebuilt Nix runtimes and the existing network-isolated, resource-bounded worker. It stages the upstream source text, normalizing line endings in the CUE archive parser and Koka text reader. It keeps published expectations outside the staged source workspace and records the exact source revision and runtime digest. The qualified scopes exercise CLI outputs under fixed inputs.

| Source language | Attempted | Matched upstream output | Distinct qualified upstream files | Boundary |
| --- | ---: | ---: | ---: | --- |
| CUE | 19 | 18 | 18 | First self-contained CLI command with an explicit stdout comparison in the upstream script fixture |
| Futhark | 80 | 72 | 61 | Literal upstream typed input/output stanzas checked through both the interpreter and compiled C |
| Koka | 12 | 5 | 5 | Native compiled execution compared to the output section of each published fixture, repeated in isolated processes |

The CUE mismatch, Futhark diagnostics, and Koka timeouts/output difference remain in the receipts. These counts describe the selected executable profiles. The CUE and Futhark results exercise configuration unification and array transformations. The Koka set adds native execution for an effect-typed functional language. [CUE upstream](https://github.com/cue-lang/cue) · [Futhark test fixture format](https://futhark.readthedocs.io/en/latest/man/futhark-test.html) · [Koka upstream](https://github.com/koka-lang/koka)

For XQuery, BaseX matched 35 of 48 selected literal assertions from the pinned W3C QT3 suite in two isolated invocations. The adapter removes the terminal newline added by the BaseX CLI before comparing the value against the authored assertion. This release publishes query hashes and fixture IDs as census evidence. Its QT3 source text stays outside the Stage 5 archives. [W3C QT3 suite](https://github.com/w3c/qt3tests)

`audit.py` unions declared source-language labels from distinct native receipt families with explicit aliases. It separately counts the package metadata registry and scans the registered Stage 5 language fields for reserved AlienLangBench languages. The receipt union records 106 normalized native source labels, including three reserved labels. The package registry records 400 leads across eight ecosystem categories. A native witness is a runtime foothold. Individual corpus rows, runtime implementations, package leads, and held-out labels have separate accounting.

Use the upstream checkouts matching `PINS` under `runs/polyglot-breadth/sources/{cue,futhark,koka}` and the referenced versioned Nix binaries. The first 80 eligible authored cases run by default. Per-case receipts support restart after interruption.

```sh
.venv-tinker/bin/python tools/polyglot_farm/breadth/native.py --guest CUE
.venv-tinker/bin/python tools/polyglot_farm/breadth/native.py --guest Futhark
.venv-tinker/bin/python tools/polyglot_farm/breadth/native.py --guest Koka --limit 12
python3 tools/polyglot_farm/breadth/quarantine.py
python3 tools/polyglot_farm/breadth/audit.py
```

The train-only PLE projection retains 36 exact rows from the 37-row native release. The reserved Uiua case remains historical evidence and is excluded from canonical training. The ledger rejects new entries labeled with a reserved language at admission and bundle packing.
