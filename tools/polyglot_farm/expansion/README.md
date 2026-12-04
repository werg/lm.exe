# Additional pinned native guest languages

This panel verified sixteen named guest languages. GNU Make and Graphviz DOT overlap the separate four-language operational farm. The other fourteen extend the current 33-language native and four-language operational ledgers to 51 distinct named guests.

| Guest | Executed upstream artifact and discriminating observation |
| --- | --- |
| GNU M4 | GNU loop checks expand a numeric range and distinguish list traversal |
| bc | Gavin Howard's array program matches its upstream numeric output under GNU bc |
| dc | Gavin Howard's stack arithmetic programs match upstream addition and subtraction outputs under GNU dc |
| sed | GNU sed computes the upstream binary-script network and broadcast octets when supplied the complete pinned input |
| GNU Make | Two exact Makefile blocks extracted from GNU Make's upstream suite produce different variable expansion results |
| CMake | The upstream JSON assertion script verifies extracted values and invalid member diagnostics under CMake 4.2.3 |
| Device Tree Source | dtc compiles the upstream tree and fdtget reads two distinguishable properties from its real DTB |
| Graphviz DOT | The upstream clustered graph preserves named subgraphs, attributes and edges under native canonicalization |
| GVPR | Graphviz's upstream degree histogram script checks a pinned graph and distinguishes a different upstream graph |
| SNOBOL4 | CSNOBOL4's native function-dispatch and arbitrary-size power suites match distinct upstream outputs |
| Icon | The native compiler and runtime match upstream prime-generator output and distinguish a separate arithmetic program |
| roff | Groff renders the upstream GNU Make manual's section structure with its man macros |
| XSLT | libxslt resolves stylesheet-local data through document lookup and matches the upstream result |
| Djot | Pandoc's native Djot reader reproduces the section and heading structure in its upstream fixture |
| Ninja | Ninja runs a pinned workflow target and emits its native log, which the dry-run control omits |
| Nix | The native evaluator matches complete upstream sort and list expression outputs in an offline dummy store |

Every counted case ran twice in independent Bubblewrap worlds and passed a distinct negative control. The verifier retains source and license hashes, executable hashes, stream digests, semantic checks and resulting file changes. The Ninja witness compares the generated target and command hash while ignoring log timing fields. The dc comparison joins wrapped numeric lines and checks stderr against the observed GNU dc overflow-fallback diagnostic. Document entries measure their native render or parse semantics.

The installed Dafny program answered its version probe in isolation but failed initialization under the bounded regression runner. Its attempted proof case is recorded with exit status 153 and excluded from the count. The receipt also identifies the missing native toolchains.

```bash
.venv-tinker/bin/python tools/polyglot_farm/expansion/run.py
.venv-tinker/bin/python tools/polyglot_farm/expansion/run.py --case dts-tree --case gvpr-node-degrees --fresh
```

The runner fetches immutable, hash-checked upstream files and preserves individual results. It reuses matching successful case records after checking the registry, runner and executable identities. The complete invocation reports a nonzero exit for the failed Dafny probe and still saves the verified observations from every other case. Native executables come from the system or the installed Nix toolchains. The XSLT case uses the system Python libxslt binding, and the runner uses the repository's training Python environment.

[Case registry](cases.json), [observed receipts](observed-2026-12-04.json), [upstream notices](notices/)

## Project-disjoint semantic supervision

The declarative corpus attempted 79 real upstream programs and retained 55 rows. Twenty are train conversations and 35 are answer-free dev prompts. Native verification rejected 23 programs, and one additional verified program duplicated an existing visible prompt.

| Guest | Train | Dev | Distinct native outcomes | Upstream split |
| --- | ---: | ---: | ---: | --- |
| SMT-LIB 2 | 6 | 13 | 4 decision streams | cvc5 / Z3 regression suites |
| Nix | 7 | 16 | 19 JSON values | Nix language examples / Nixpkgs library tests |
| bc | 7 | 6 | 13 decimal streams | Gavin Howard bc / BusyBox |

SMT decision streams agree between two installed Z3 versions and the original source's expected results. The prompt removes answer comments and status metadata, and the stripped program still yields the same stream. The Nix cases compare actual values against upstream expected expressions or library test fields. The bc cases use GNU bc with its math library and preserve decimal output as text. Both train and dev are program-level semantic tasks. The 20 train rows render successfully with the Stage17 text prompt renderer, with a maximum length of 5,004 tokens.

```bash
.venv-tinker/bin/python tools/polyglot_farm/expansion/diversify.py
.venv-tinker/bin/python tools/polyglot_farm/expansion/diversify.py --grade candidate.json
```

[Training rows](declarative-corpus/train.jsonl), [dev prompts](declarative-corpus/dev.jsonl), [verification receipt](declarative-corpus/verification.json)

## Native textual Datalog

The installed Racket 8.15 process ran 15 programs in the separate `#lang datalog` guest language. The pinned release collection includes its parser and logic engine. Every program ran twice in independent namespaces and reproduced the upstream expected relation literals, compared as sorted lines with multiplicity retained. The examples produced 13 distinct outcomes across recursive reachability, ancestry, constraints, retraction and external arithmetic queries. The Stage17 renderer accepted all 15 training rows and used at most 563 tokens per row.

These examples share the Racket Datalog upstream distribution. The pack remains train-only because an independently licensed, disjoint project using the same textual dialect did not qualify. Across the two corpus packs, 35 train and 35 sealed dev rows are available. SMT-LIB 2 and textual Datalog add two independently executed guest languages to the previous native inventory, bringing its deduplicated total to 53.

```bash
.venv-tinker/bin/python tools/polyglot_farm/expansion/datalog.py
```

[Datalog training rows](datalog-corpus/train.jsonl), [Datalog execution receipt](datalog-corpus/verification.json), [upstream Datalog license](datalog-corpus/DATALOG-LICENSE)

## Published esoteric programs

A pinned open-source interpreter family adds 21 independently named guest languages, bringing this inventory to 74. The runner attempted 69 revision-cited upstream regression cases and reproduced 57 complete output streams with the expected termination or input-exhaustion status. Nine additional runs matched a published prefix within their specified instruction limit. The prefix-only runs do not qualify a guest. Three cases remained unqualified and their observations are in the receipt.

The 21 counted guests have 49 exact cases. They include FRACTRAN multiplication, FALSE recursion and stack operations, Underload factorial, Thue and Sonata rewriting, Stisp term evaluation, Befunge grid control, SUBLEQ execution, and Shakespeare Programming Language input. Controls include the same Sonata rule accepting a whole-string match and preserving a substring. FRACTRAN's unmodified upstream program computes three different products from three upstream inputs. This panel retains separately executed Brainfuck derivatives without increasing the count. It also excludes cases supported only by an interpreter-specific state print or an implementation-authored surrogate program.

Each case runs twice from a fresh isolated filesystem with no network. The runner uses the repository's transcription and expected streams cited to immutable Esolang Wiki revisions. It checks full streams and exit semantics, and records bounded prefix matches separately. It fetches the complete interpreter closure under a pinned archive SHA-256 and retains source, input, and fixture hashes. This is native execution evidence for the public inputs. The panel provides no held-out split or neural evaluation.

```sh
.venv-tinker/bin/python tools/polyglot_farm/expansion/esoteric.py
.venv-tinker/bin/python tools/polyglot_farm/expansion/esoteric.py --language fractran --language sonata
```

[Case receipts](esoteric-observed-2026-12-04.json) · [Pinned interpreter family and program fixtures](https://github.com/bangyen/esolangs/tree/203bf6fcd8f1bea0f73b2fba61d17aee0086aae6) · [GPL notice](notices/esolangs-GPL-3.0.txt)

## Operational supervision and independent development programs

The public operational shard has 49 conversations across the 21 qualified guests. Each combines an unchanged program and input from the preceding panel with up to eight actual pre-output VM states and a verified terminal observation. The receipt pins the interpreter entry point used for each trace. Each state includes the instruction position and the applicable tape or stack view. Thue states include the current rewrite string. State snapshots stop before visible output or termination. Stage17 rendered all 49 rows under a 24,576-token limit. The largest used 19,764 tokens.

The independent development panel has eight exact cases from separate projects. BrainFuck Compiler Challenge contributes factorization, Fibonacci and FizzBuzz programs with its existing expected files. The original C Befunge-93 runtime independently verifies the two pangram inputs and the playfield wrapping program. The original C Thue runtime independently verifies binary increment and decrement. The Thue comparison projects away line breaks at the boundaries of final rewrite strings because the two native parsers differ in how they retain input framing. The original C Thue interpreter crashed on the upstream binary addition script, which is recorded and excluded. The other 18 guests have training evidence only.

The two development files contain matching prompts with and without the native prefix. They omit the reference answers. Source hashes and Brainfuck command streams were compared against the public sources before admitting the separate programs. The native receipt carries outcome digests and keeps literal oracle answers in the local rebuild. The two pangram inputs exercise opposite branches of the same upstream source.

```sh
.venv-tinker/bin/python tools/polyglot_farm/expansion/esoteric_semantics.py
PYTHONPATH=training .venv-tinker/bin/python tools/polyglot_farm/expansion/esoteric_semantics.py --sample
```

[Training shard](esoteric-corpus/train.jsonl) · [Input-only dev](esoteric-corpus/input-only.dev.jsonl) · [Native-prefix dev](esoteric-corpus/native-prefix.dev.jsonl) · [Native receipt](esoteric-corpus/native.json) · [Stage17 renderer receipt](esoteric-corpus/renderer.json)

The gated Tier3C comparison held the model, eight cases, output schema, temperature, and completion budget fixed. In the first run, all 16 calls exhausted their 768-token budgets without a visible answer. A follow-up used the repository's visible assistant framing with the same prompts and settings. All 16 calls returned JSON objects. Both arms passed the pangram's positive case and missed the other seven. The prefix added 3,560 prompt tokens and left aggregate completion length and exact accuracy unchanged on this panel.

| Visible-channel arm | Exact cases | Prompt tokens | Completion tokens |
| --- | ---: | ---: | ---: |
| Input only | 1/8 | 4,251 | 201 |
| Native prefix | 1/8 | 7,811 | 201 |

[Matched gated results and initial truncation diagnostic](esoteric-corpus/neural.json)
