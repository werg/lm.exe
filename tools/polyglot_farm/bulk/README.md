# Wave55–57 native program collection

The first durable increment has **3,652 verified source-and-input pairs over 19 guest languages**. Counts distinguish programs, upstream source files, fixtures and observed answers.

| Lane | Verified pairs | Source files | Distinct observations | Source lineage |
| --- | ---: | ---: | ---: | --- |
| PHP PHPT | 3,613 | 3,613 | 2,681 | php-src 8.5.13 |
| PLE breadth | 31 | 30 | 6 | MIT-licensed Programming Language Explorations |
| PHP held-out | 8 | 8 | See package receipts | PEAR Archive_Tar and Console_Getopt |

The PHP train set has 3,611 distinct PHP bodies. The official PHP 8.5.13 PHPT harness independently checked each selected file in two isolated worlds. Only literal upstream expected outputs qualify. The harness's own CRLF and outer ASCII whitespace normalization defines the output contract. Selected rows carry the original source directory and companion-file requirement. The PHP sweep is ongoing. The first release attempted 4,096 of 13,539 eligible source-and-input pairs from the 22,500-file upstream suite.

The breadth lane verified 18 named guests from pinned native Nix closures. Its non-greeting workloads include clock-hand arithmetic, word counts, anagrams, permutations, and a real WNBA scoring table. The runner compares exact output against the original shared test fixtures in two fresh worlds. Reused workload fixtures contribute to runtime breadth without increasing the count of distinct outputs. Four hardware CPUs are selected from the current affinity mask. Packages that fail acquisition, compilation or exact semantic comparison are excluded and recorded. TIO installation smoke tests did not qualify because their reference tests only print greetings.

The held-out lane uses separate pinned PEAR projects under permissive licenses. Six archive programs exercise real tar creation, compression, file permission or archive-format semantics. Two Console_Getopt programs exercise actual short or long flag parsing. Both native runs matched the original upstream output assertions and agreed on the final file changes. Held-out prompts contain no answers, and the oracle file stays local.

```sh
.venv-tinker/bin/python tools/polyglot_farm/bulk/acquire_toolchains.py
.venv-tinker/bin/python tools/polyglot_farm/bulk/phpt.py
.venv-tinker/bin/python tools/polyglot_farm/bulk/ple.py
.venv-tinker/bin/python tools/polyglot_farm/bulk/pear.py
.venv-tinker/bin/python tools/polyglot_farm/bulk/snapshot.py runs/polyglot-bulk/releases/wave55-first
```

PHPT status receipts persist after each batch. A restart reuses completed statuses and retries missing entries in smaller chunks. The snapshot command publishes a new immutable local directory after checking native receipt counts and dataset hashes. Release names must be distinct. The 3,652-pair increment is staged under `runs/polyglot-bulk/releases/wave55-first/`. No training job was started or release registry updated.

[Release manifest](evidence/wave55-first.json) · [Native breadth observations](evidence/report.json) · [Verified breadth programs and inputs](evidence/programs.jsonl) · [Independent held-out PHP prompts](evidence/dev.jsonl) · [PEAR native receipt](evidence/pear-report.json)

## Self-contained PHP course shard

The portable collector additionally checks cases in bare native worlds containing only the selected original PHPT files and upstream harness. It excludes cases with declared ambient dependencies, harness-expanded inputs or path-dependent diagnostics. All 512 selected cases passed both replays without the php-src companion tree. The Stage17 renderer accepted all 512 rows, with a maximum length of 2,311 tokens. The existing strict JSON verifier accepted each native answer and rejected a changed string.

Use `runs/polyglot-bulk/releases/wave55-portable-512/train.jsonl` for the self-contained train-only task source. It is a verified subset of the earlier PHP shard. Its cases are included in the earlier counts.

```sh
.venv-tinker/bin/python tools/polyglot_farm/bulk/portable_php.py --limit 512
```

[Portable native receipt](evidence/wave55-portable-512.json) · [Stage17 renderer receipt](evidence/wave55-portable-renderer.json)

## Completed Wave57 sweep

The full sweep produced **29,299 verified source-and-input or query-and-context pairs** in 24 guest languages. The release includes 11,484 PHP source-and-input pairs from 11,484 upstream files, of which 11,443 PHP bodies and 8,670 expected streams are distinct. The entire 13,539-pair eligible PHP sweep completed in 1,676.004 seconds of wall time. Nonmatching, skipped, and incomplete statuses remain outside the verified count.

The SQL lane contributes 17,770 independently verified **queries in nine upstream files**, using eight committed setup contexts and producing 10,740 distinct typed observations. This includes 7,399 queries from the five SELECT suites and 10,371 from four original randomized fixture families. The latter are deterministically sampled by query structure. A SQL template contributes at most twelve released cases. No query programs or expected values were generated locally. Both SQLite builds reproduce the original literal or hash assertion and agree on the typed rows and committed schema/data digest. Their combined native work used 8,736,881,105 and 9,858,388,709 process CPU nanoseconds respectively. The compact SQL representation resolves each program's context digest through a separate JSONL table.

The bare-source polyglot lane adds 37 checked input cases from 36 files in 22 guest languages. Squirrel uses the pinned official MIT interpreter built locally in a separate sandbox, and three upstream programs match the original fixtures. The 3,299-case portable PHP shard passed both bare-world runs and the shared semantic JSON grader. Its maximum Stage17 length was 8,247 tokens. It is an overlapping subset of the PHP collection and is counted once.

```sh
.venv-tinker/bin/python tools/polyglot_farm/bulk/sqllogic.py --extended
.venv-tinker/bin/python tools/polyglot_farm/bulk/squirrel.py
.venv-tinker/bin/python tools/polyglot_farm/bulk/ple.py --bare --out runs/polyglot-bulk/portable-ple
.venv-tinker/bin/python tools/polyglot_farm/bulk/portable_php.py
.venv-tinker/bin/python tools/polyglot_farm/bulk/snapshot.py --breadth runs/polyglot-bulk/releases/wave56-portable-ple runs/polyglot-bulk/releases/wave57-sweep
```

[Wave57 release manifest](evidence/wave57-sweep.json) · [SQL provenance and exclusions](evidence/sqllogic-report.json) · [SQLLogicTest notice](evidence/SQLLOGICTEST-NOTICE.md) · [Portable polyglot manifest](evidence/wave56-portable-ple.json) · [Portable PHP manifest](evidence/wave56-portable-php.json)

## Wave58 independent guest suites

The guest-suite collector uses a separate pinned source project for each language. It compares with original upstream conformance observations. Jsonnet uses its C++ and Go implementations against the same upstream golden values. WebAssembly uses WABT and Wasmtime against the original spec assertions. Dhall compares normal forms against the companion files, MiniZinc matches declared solver values, Nickel reproduces CLI snapshots, Raku requires complete TAP passes, Rego matches typed expected policy results, and Nu compares scalar types and values with its Rust harness assertions. Each case runs in a bounded Bubblewrap workspace without network access.

```sh
.venv-tinker/bin/python tools/polyglot_farm/bulk/acquire_toolchains.py \
  --package jsonnet --package go-jsonnet --package dhall --package open-policy-agent \
  --package wabt --package wasmtime --package nickel --package rakudo --package minizinc --package nushell
.venv-tinker/bin/python tools/polyglot_farm/bulk/guest_suites.py \
  --out runs/polyglot-bulk/releases/wave58-native-guests
```

The observation JSONL records original paths and case locators, source hashes and exact verified values. The native receipt records per-case exclusions, binary hashes and wall times. These source-context receipts use the upstream archives to resolve imports and project resources. They provide native census evidence and are outside the self-contained Stage17 training shards. This panel has no lineage-disjoint held-out split.

The completed run checked **102 of 110** upstream cases, covering **92 distinct source files** and **82 distinct exact observations**. Verified case counts were Dhall 25, Jsonnet 10, MiniZinc 17, Nickel 2, Nu 7, Raku 2, Rego 32 and WebAssembly 7. The WebAssembly suite adds a second native implementation and new cases for an already observed language. The seven other guests add separate language implementations. The eight rejected cases are preserved in the receipt, including expectation mismatches, Raku test failures or diagnostic output, and a Jsonnet process failure.

[Native receipt](evidence/wave58/report.json) · [Verified observations](evidence/wave58/programs.jsonl) · [Upstream notices](evidence/wave58/)
